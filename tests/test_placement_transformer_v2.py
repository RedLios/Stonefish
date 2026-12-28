"""Tests for the compact placement transformer v2.5 hidden stack, compatibility, objective, and portfolio decode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.core.config import ARTIFACTS_DIR, PLACEMENT_MODEL_FILE
from src.ml.active_learner import RecommendedSquadMember, can_place_loadout_on_cell
from src.ml.placement_transformer import (
    V2_HIDDEN_PARAM_PREFIXES,
    PlacementExample,
    PlacementModelManager,
    PlacementPolicyValueTransformer,
    PlacementSampleUnit,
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


def test_io_shapes_preserved_compact_param_budget_and_exact_legacy_equivalence(tmp_path: Path) -> None:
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

    v1_keys = [k for k in sd if not k.startswith(V2_HIDDEN_PARAM_PREFIXES)]
    v2_keys = [k for k in sd if k.startswith(V2_HIDDEN_PARAM_PREFIXES)]
    assert len(v1_keys) == 92
    assert len(v2_keys) == 37
    assert len(sd) == 129
    assert sum(v.numel() for v in sd.values()) == 177_977
    assert sum(sd[k].numel() for k in v2_keys) == 42_010

    # All 4 compact modules attach through single zero-initialized LayerScale gates.
    assert torch.all(sd["policy_out.weight"] == 0)
    for gate_key in (
        "map_spatial_refiner.gate",
        "squad_map_film.gate_t",
        "squad_map_film.gate_s",
        "policy_ctx_refiner.gate",
        "value_ctx_refiner.gate",
        "structure_refiner.gate",
        "structure_refiner.skill_gate",
        "structure_refiner.seq_gate",
    ):
        assert torch.all(sd[gate_key] == 0), gate_key

    # Build a synthetic legacy 92-key checkpoint with non-zero weights and verify exact equivalence.
    torch.manual_seed(7)
    legacy_sd = {k: v.clone() for k, v in sd.items() if not k.startswith(V2_HIDDEN_PARAM_PREFIXES)}
    legacy_sd["tile_in.0.weight"] = legacy_sd["tile_in.0.weight"] + 0.123
    legacy_sd["policy_out.weight"] = torch.randn_like(legacy_sd["policy_out.weight"]) * 0.05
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

    # Exact numerical equivalence between v2.5 (zero gates) and pure legacy forward pass.
    m = mgr.model
    m.eval()
    tf = torch.randn(1, 5, 20)
    tcn = torch.rand(1, 5, 2)
    tc = torch.tensor([[[0, 0], [0, 1], [1, 0], [1, 1], [1, 2]]])
    op = torch.randn(1, 3, 18)
    bs = torch.zeros(5, 6)
    bs[0, 0] = 1.0
    bs[1, 4] = 0.7
    cand_ti = torch.tensor([1, 2, 3])
    cand_d = torch.tensor([0, 1, 2])
    cand_af = torch.randn(3, 10)
    cand_pr = torch.randn(3)
    with torch.no_grad():
        ht_v25, aux = m.encode_map_with_aux(tf, tcn, tc)
        hs_v25 = m.encode_squad(op)
        ht_f, hs_f = m.fuse_squad_map(ht_v25.squeeze(0), hs_v25.squeeze(0))
        lg_v25, dl_v25 = m.score_step_candidates(
            ht_f, hs_f[0], bs, cand_ti, cand_d, cand_af, cand_pr, h_squad_all=hs_f, op_idx=0
        )
        cl_v25, ns_v25 = m.predict_layout_value(
            ht_f, hs_f, bs, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([0, 1]),
            map_aux={k: v.squeeze(0) for k, v in aux.items()},
        )

        # Pure legacy path (skipping all 4 v2.5 refiners).
        x = m.tile_in(torch.cat([tf, tcn], dim=-1))
        rb = m._compute_rel_bias(tc)
        for layer in m.map_layers:
            x = layer(x, rb)
        ht_leg = m.map_out_norm(x).squeeze(0)
        hs_leg = m.encode_squad(op).squeeze(0)
        h_dyn = m.tile_dyn_norm(ht_leg + m.board_proj(bs))
        q = hs_leg[0].view(1, 1, -1)
        ao, _ = m.cross_attn(q, h_dyn.unsqueeze(0), h_dyn.unsqueeze(0), need_weights=False)
        q_ctx = m.cross_norm(q + ao).squeeze(0).squeeze(0)
        h_c = h_dyn[cand_ti] + m.dir_embed(cand_d)
        q_exp = q_ctx.unsqueeze(0).expand(3, -1)
        leg_h = m.policy_mlp(torch.cat([h_c, q_exp, h_c * q_exp, m.action_proj(cand_af)], dim=-1))
        dl_leg = torch.tanh(m.policy_out(leg_h).squeeze(-1)) * 12.0
        lg_leg = cand_pr + dl_leg
        mp, _ = m.value_map_attn(m.value_map_query, h_dyn.unsqueeze(0), h_dyn.unsqueeze(0), need_weights=False)
        h_pl = hs_leg[torch.tensor([0, 1])] + h_dyn[torch.tensor([0, 1])] + m.dir_embed(torch.tensor([0, 1]))
        v_out = m.value_head(torch.cat([mp.squeeze(0).squeeze(0), h_pl.mean(0), h_pl.max(0).values], dim=-1))
        cl_leg, ns_leg = v_out[0], torch.sigmoid(v_out[1])

    assert torch.allclose(lg_v25, lg_leg, atol=1e-6)
    assert torch.allclose(dl_v25, dl_leg, atol=1e-6)
    assert torch.allclose(cl_v25, cl_leg, atol=1e-6)
    assert torch.allclose(ns_v25, ns_leg, atol=1e-6)


def test_step1_nonzero_gradients_reach_all_four_v25_modules() -> None:
    torch.manual_seed(0)
    m = PlacementPolicyValueTransformer()
    with torch.no_grad():
        m.policy_out.weight.fill_(0.02)
    tf = torch.randn(1, 6, 20)
    tf[0, :, 14] = torch.tensor([0.5, 1.0, 0.5, 0.0, 0.5, 0.0])
    tf[0, :, 18] = torch.tensor([0.8, 0.5, 0.2, 0.7, 0.4, 0.1])
    tcn = torch.rand(1, 6, 2)
    tc = torch.tensor([[[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]])
    op = torch.randn(1, 10, 18)
    bs = torch.zeros(6, 6)
    bs[0, 0] = 1.0
    bs[1, 4] = 0.7

    ht_b, aux = m.encode_map_with_aux(tf, tcn, tc)
    hs_b = m.encode_squad(op, skill_ids=torch.arange(10) % 4)
    ht, hs = m.fuse_squad_map(ht_b.squeeze(0), hs_b.squeeze(0))
    logits, _ = m.score_step_candidates(
        ht, hs[0], bs, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]),
        torch.randn(3, 10), torch.randn(3), tile_coords=tc.squeeze(0),
        h_squad_all=hs, op_idx=0,
    )
    cl, ns = m.predict_layout_value(
        ht, hs, bs, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([0, 1]),
        map_aux={k: v.squeeze(0) for k, v in aux.items()},
    )
    (logits.sum() + cl + ns).backward()
    for prefix in V2_HIDDEN_PARAM_PREFIXES:
        gate_grads = [
            float(p.grad.norm())
            for n, p in m.named_parameters()
            if n.startswith(prefix) and "gate" in n and p.grad is not None
        ]
        assert gate_grads and all(g > 0.0 for g in gate_grads), (prefix, gate_grads)


def test_freeze_modes_and_stage_coverage_preservation(tmp_path: Path) -> None:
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

    # 1) freeze_v2_hidden keeps all v2.5 LayerScale gates strictly at zero.
    mgr_frozen = PlacementModelManager(model_path=tmp_path / "frozen_v2.pt")
    mgr_frozen.train_from_examples(
        examples[:2], stage_lookup, lo_by_id,
        epochs=1, lr=1e-3, batch_size=2, reset_before_train=True,
        save_checkpoint=False, objective="sim_grounded", freeze_v2_hidden=True,
    )
    sd_f = mgr_frozen.model.state_dict()
    for k in sd_f:
        if k.startswith(V2_HIDDEN_PARAM_PREFIXES) and "gate" in k:
            assert torch.all(sd_f[k] == 0), k

    # 2) freeze_v1_backbone keeps all 92 legacy v1 tensors byte-identical while updating v2.5 adapters.
    mgr_ad = PlacementModelManager(model_path=tmp_path / "adapter_only.pt")
    with torch.no_grad():
        mgr_ad.model.policy_out.weight.fill_(0.02)
    mgr_ad.trained_stage_ids = {f"prior_stage_{i}" for i in range(60)}
    before_v1 = {
        k: v.detach().clone()
        for k, v in mgr_ad.model.state_dict().items()
        if not k.startswith(V2_HIDDEN_PARAM_PREFIXES)
    }
    before_v2 = {
        k: v.detach().clone()
        for k, v in mgr_ad.model.state_dict().items()
        if k.startswith(V2_HIDDEN_PARAM_PREFIXES)
    }
    summary = mgr_ad.train_from_examples(
        examples, stage_lookup, lo_by_id,
        epochs=2, lr=2e-3, batch_size=4, reset_before_train=False,
        save_checkpoint=False, objective="sim_grounded", freeze_v1_backbone=True,
    )
    assert summary.objective == "sim_grounded"
    assert len(mgr_ad.trained_stage_ids) > 60
    after = mgr_ad.model.state_dict()
    assert all(torch.equal(before_v1[k], after[k]) for k in before_v1)
    assert any(not torch.equal(before_v2[k], after[k]) for k in before_v2)


def test_unlikelihood_skips_moves_present_in_verified_3star_layout(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    tr07 = [e for e in load_placement_examples() if e.stage_id == "tr_07"]
    pos = next(e for e in tr07 if e.cleared and e.stars >= 3)
    # Build a synthetic failure sharing the exact same moves as a verified 3★ layout:
    # every step must be masked out, so unlikelihood_loss must equal 0.0.
    dup_fail = PlacementExample(
        stage_id=pos.stage_id,
        stage_code=pos.stage_code,
        units=tuple(
            PlacementSampleUnit(
                char_id=u.char_id, skill_slot=u.skill_slot, phase=u.phase, level=u.level,
                role_tag=u.role_tag, row=u.row, col=u.col, direction=u.direction,
                pre_deployed=u.pre_deployed,
            )
            for u in pos.units
        ),
        cleared=False,
        stars=0,
        leaks=1,
        total_score=5.0,
        source="synthetic_dup_fail",
    )
    st = repo.load_stage(pos.stage_id)
    stage_lookup = {st.stage_id: st, st.code.lower(): st}
    lo_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
    mgr = PlacementModelManager(model_path=tmp_path / "ul_skip.pt")
    summary = mgr.train_from_examples(
        [pos, dup_fail], stage_lookup, lo_by_id,
        epochs=1, lr=1e-3, batch_size=2, reset_before_train=True,
        save_checkpoint=False, objective="sim_grounded", unlikelihood_weight=0.5,
    )
    assert summary.unlikelihood_loss == 0.0


def test_portfolio_decode_returns_at_most_beam_width_sorted_legal_beams(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("1-7")
    members = _sample_members(engine)
    mgr = PlacementModelManager(model_path=tmp_path / "cold_portfolio.pt")
    beams = mgr.generate_portfolio_operator_placements(st, members, beam_width=2)
    assert 1 <= len(beams) <= 2
    scores = [b.combined_rank_score for b in beams]
    assert scores == sorted(scores, reverse=True)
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


def test_shipped_checkpoint_has_active_v25_hidden_weights() -> None:
    assert PLACEMENT_MODEL_FILE.exists()
    mgr = PlacementModelManager(model_path=PLACEMENT_MODEL_FILE)
    assert mgr.is_trained
    sd = mgr.model.state_dict()
    assert len(sd) == 129
    assert sum(v.numel() for v in sd.values()) == 177_977
    for prefix in V2_HIDDEN_PARAM_PREFIXES:
        if prefix == "structure_refiner.":
            continue
        gates = [
            float(p.abs().max())
            for n, p in sd.items()
            if n.startswith(prefix) and "gate" in n
        ]
        assert gates and all(g > 0.0 for g in gates), (prefix, gates)
    # The large-squad specialist checkpoint carries the active structure_refiner adapters.
    large = mgr.large_model if getattr(mgr, "large_model", None) is not None else mgr.model
    sd_large = large.state_dict()
    for n, p in sd_large.items():
        if n.startswith("structure_refiner.") and "gate" in n:
            assert float(p.abs().max()) > 0.0, n
