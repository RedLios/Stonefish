"""Tests for the placement transformer v2 hidden stack, checkpoint compatibility and portfolio decode."""

from __future__ import annotations

from pathlib import Path

import torch

from src.core.config import ARTIFACTS_DIR
from src.ml.active_learner import RecommendedSquadMember, can_place_loadout_on_cell
from src.ml.placement_transformer import (
    PlacementModelManager,
    PlacementPolicyValueTransformer,
    load_placement_examples,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def _sample_members(engine: LoadoutSimilarityEngine) -> list[RecommendedSquadMember]:
    picks = [
        ("이네스", 3, "뱅가드"),
        ("사리아", 2, "탱커"),
        ("엑시아", 3, "대공/원딜"),
    ]
    return [
        RecommendedSquadMember(
            loadout=engine.resolve_loadout(name, skill_slot=sk)[1],
            phase=2,
            level=90,
            spec_cost=8.0,
            primary_gate_idx=0,
            primary_gate_name="화력",
            synergy_scale=1.0,
            role_tag=role,
        )
        for name, sk, role in picks
    ]


def test_io_module_shapes_preserved_and_legacy_checkpoint_loads(tmp_path: Path) -> None:
    model = PlacementPolicyValueTransformer()
    sd = model.state_dict()
    expected_io = {
        "tile_in.0.weight": (48, 22),
        "tile_in.0.bias": (48,),
        "tile_in.1.weight": (48,),
        "op_in.0.weight": (48, 18),
        "op_in.1.weight": (48,),
        "board_proj.weight": (48, 6),
        "action_proj.0.weight": (48, 10),
        "action_proj.1.weight": (48,),
        "dir_embed.weight": (4, 48),
        "policy_out.weight": (1, 48),
        "policy_out.bias": (1,),
        "value_head.0.weight": (96, 144),
        "value_head.3.weight": (2, 96),
    }
    for key, shape in expected_io.items():
        assert tuple(sd[key].shape) == shape, key
    # Cold-start / warm-start residual adapters are zero initialized.
    assert torch.all(sd["policy_out.weight"] == 0)
    assert torch.all(sd["grid_encoder.out.weight"] == 0)
    assert torch.all(sd["policy_mlp_v2.3.weight"] == 0)
    assert len(sd) > 92

    # Simulate a legacy 92-key checkpoint by dropping all v2 hidden keys.
    v2_prefixes = (
        "grid_encoder.",
        "lane_",
        "rel_bias_mlp_v2.",
        "map_layers_v2.",
        "squad_map_attn.",
        "map_squad_attn.",
        "squad_refine_",
        "board_grid_encoder.",
        "joint_",
        "cand_squad_attn.",
        "policy_mlp_v2.",
        "value_map_extra.",
        "value_layout_extra.",
    )
    legacy_sd = {k: v.clone() for k, v in sd.items() if not k.startswith(v2_prefixes)}
    legacy_sd["tile_in.0.weight"] = legacy_sd["tile_in.0.weight"] + 0.123
    ckpt_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "state_dict": legacy_sd,
            "trained_examples": 12,
            "expert_examples": 7,
            "trained_stage_ids": ["legacy_stage"],
            "last_loss": 1.5,
            "last_top1_acc": 0.25,
        },
        ckpt_path,
    )
    mgr = PlacementModelManager(model_path=ckpt_path)
    assert mgr.is_trained is True
    assert mgr.trained_examples == 12
    assert mgr.trained_stage_ids == {"legacy_stage"}
    assert torch.allclose(mgr.model.tile_in[0].weight, legacy_sd["tile_in.0.weight"])
    # v2 residual adapters stay at zero after loading a legacy checkpoint.
    assert torch.all(mgr.model.grid_encoder.out.weight == 0)


def test_sim_grounded_training_updates_new_hidden_modules(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    examples = [e for e in load_placement_examples() if e.stage_id == "tr_07"][:6]
    assert len(examples) >= 2
    stage_lookup = {}
    for ex in examples:
        st = repo.load_stage(ex.stage_id)
        stage_lookup[st.stage_id] = st
        stage_lookup[st.code.lower()] = st
    lo_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}

    mgr = PlacementModelManager(model_path=tmp_path / "warm.pt")
    # Pretend a broad prior checkpoint supplied stage coverage; warm-start must preserve it.
    mgr.trained_stage_ids = {f"prior_stage_{i}" for i in range(60)}
    before = {
        k: v.detach().clone()
        for k, v in mgr.model.state_dict().items()
        if k.startswith(("grid_encoder.", "lane_out.", "policy_mlp_v2.", "value_map_extra."))
    }
    summary = mgr.train_from_examples(
        examples,
        stage_lookup,
        lo_by_id,
        epochs=2,
        lr=1e-3,
        batch_size=4,
        reset_before_train=False,
        save_checkpoint=False,
        objective="sim_grounded",
    )
    assert summary.objective == "sim_grounded"
    assert summary.total_examples >= 2
    assert summary.final_loss <= summary.initial_loss + 1e-6
    assert len(mgr.trained_stage_ids) > 60
    after = mgr.model.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_freeze_v2_hidden_ablation_keeps_adapters_zero(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    examples = [e for e in load_placement_examples() if e.stage_id == "tr_07"][:2]
    stage_lookup = {}
    for ex in examples:
        st = repo.load_stage(ex.stage_id)
        stage_lookup[st.stage_id] = st
        stage_lookup[st.code.lower()] = st
    lo_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
    mgr = PlacementModelManager(model_path=tmp_path / "frozen.pt")
    summary = mgr.train_from_examples(
        examples,
        stage_lookup,
        lo_by_id,
        epochs=1,
        lr=1e-3,
        batch_size=2,
        reset_before_train=True,
        save_checkpoint=False,
        objective="sim_grounded",
        freeze_v2_hidden=True,
    )
    assert summary.total_examples == len(examples)
    sd = mgr.model.state_dict()
    assert torch.all(sd["grid_encoder.out.weight"] == 0)
    assert torch.all(sd["lane_out.weight"] == 0)
    assert torch.all(sd["policy_mlp_v2.3.weight"] == 0)
    assert torch.all(sd["value_map_extra.2.weight"] == 0)


def test_portfolio_decode_returns_sorted_legal_beams(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("1-7")
    members = _sample_members(engine)
    mgr = PlacementModelManager(model_path=tmp_path / "cold_portfolio.pt")
    beams = mgr.generate_portfolio_operator_placements(st, members, beam_width=2)
    assert len(beams) >= 1
    scores = [b.combined_rank_score for b in beams]
    assert scores == sorted(scores, reverse=True)
    seen_tiles: set[tuple[int, int]] = set()
    for b in beams:
        assert len(b.hints) == len(members)
        assert 0.0 <= b.predicted_clear_prob <= 1.0
        assert 0.0 <= b.predicted_sim_score <= 130.0
        tiles = set()
        for h in b.hints:
            assert 0 <= h.direction <= 3
            tiles.add((h.row, h.col))
            ok, msg = can_place_loadout_on_cell(h.loadout, st.tile_grid[h.row][h.col])
            assert ok, msg
        assert len(tiles) == len(b.hints)
        seen_tiles.update(tiles)
    assert seen_tiles
