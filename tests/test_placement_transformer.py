"""Unit & integration tests for the Physics-Anchored Placement Policy & Value Transformer."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.ml.active_learner import (
    ActiveLearningController,
    RecommendedSquadMember,
    can_place_loadout_on_cell,
    recommend_tile_placements,
)
from src.sim.battle_sim import compute_default_deploy_order, optimize_placements_with_simulator
from src.core.config import ARTIFACTS_DIR
from src.sim.danger_zone import StageDangerMap, compute_stage_danger_map
from src.operators.loadout import LoadoutSimilarityEngine
from src.ml.placement_transformer import (
    PlacementModelManager,
    audit_predefined_tutorial_stage,
    collect_predefined_selfplay_examples,
    distill_placement_examples_from_simulator,
    load_placement_examples,
    save_placement_examples,
)
from src.sim.stage import StageRepository


def _build_sample_members(engine: LoadoutSimilarityEngine) -> list[RecommendedSquadMember]:
    picks = [
        ("이네스", 3, "뱅가드"),
        ("사리아", 2, "탱커"),
        ("엑시아", 3, "대공/원딜"),
        ("에이야퍄들라", 3, "원거리/마딜"),
        ("프틸롭시스", 2, "힐러"),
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


def test_cold_start_exact_parity_and_hard_masking(tmp_path: Path) -> None:
    """Zero-initialized Transformer residual must match pure physics placement exactly and obey tile legality."""
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("1-7")
    members = _build_sample_members(engine)

    pm = PlacementModelManager(model_path=tmp_path / "cold_placement.pt")
    assert pm.is_trained is False

    pl_phys = recommend_tile_placements(st, members, use_transformer=False)
    pl_trans = recommend_tile_placements(st, members, placement_model=pm, beam_width=1)

    assert len(pl_phys) == len(pl_trans) == len(members)
    for hp, ht in zip(pl_phys, pl_trans):
        assert hp.loadout.operator.char_id == ht.loadout.operator.char_id
        assert (hp.row, hp.col, hp.direction) == (ht.row, ht.col, ht.direction)

    # Hard action masking: every tile must be legal & unique
    used: set[tuple[int, int]] = set()
    for h in pl_trans:
        assert (h.row, h.col) not in used
        used.add((h.row, h.col))
        ok, msg = can_place_loadout_on_cell(h.loadout, st.tile_grid[h.row][h.col])
        assert ok, f"Illegal tile placement produced: {msg}"
        assert 0 <= h.direction <= 3


def test_transformer_preserves_danger_zone_avoidance(tmp_path: Path) -> None:
    """Fragile healers placed via PlacementModelManager must still avoid extreme-exposure Danger Zones."""
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("1-7")
    members = _build_sample_members(engine)
    pm = PlacementModelManager(model_path=tmp_path / "dz_placement.pt")

    base_dmap = compute_stage_danger_map(st)
    pl_base = recommend_tile_placements(st, members, danger_map=base_dmap, placement_model=pm, beam_width=1)
    pti_base = next(p for p in pl_base if p.role_tag == "힐러")

    custom_exp = np.zeros((st.tiles.rows, st.tiles.cols), dtype=np.float32)
    custom_exp[pti_base.row, pti_base.col] = 1.0
    forced_dmap = StageDangerMap(
        stage_id=st.stage_id,
        rows=st.tiles.rows,
        cols=st.tiles.cols,
        enemy_threat=base_dmap.enemy_threat,
        tile_exposure=custom_exp,
        combined_danger=np.clip(0.6 * base_dmap.enemy_threat + 0.4 * custom_exp, 0.0, 1.0).astype(np.float32),
        hotspots=base_dmap.hotspots,
        peak_threat_raw=base_dmap.peak_threat_raw,
        peak_exposure_raw=10.0,
    )
    pl_avoid = recommend_tile_placements(st, members, danger_map=forced_dmap, placement_model=pm, beam_width=1)
    pti_avoid = next(p for p in pl_avoid if p.role_tag == "힐러")
    assert (pti_avoid.row, pti_avoid.col) != (pti_base.row, pti_base.col)


def test_beam_search_diversity_and_cpu_latency(tmp_path: Path) -> None:
    """Beam search generates multiple distinct legal formations quickly on CPU."""
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("1-7")
    members = _build_sample_members(engine)
    pm = PlacementModelManager(model_path=tmp_path / "beam_placement.pt")

    t0 = time.perf_counter()
    beams = pm.generate_beam_operator_placements(st, members, beam_width=4)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(beams) >= 2
    sigs = {
        tuple((h.loadout.operator.char_id, h.row, h.col, h.direction) for h in bm.hints)
        for bm in beams
    }
    assert len(sigs) == len(beams)
    for bm in beams:
        assert len(bm.hints) == len(members)
        assert 0.0 <= bm.predicted_clear_prob <= 1.0
        assert 0.0 <= bm.predicted_sim_score <= 130.0
    # Reasonable desktop CPU bound (well under 1.5s even on cold first pass)
    assert elapsed_ms < 1500.0


def test_distillation_training_checkpoint_and_optimizer_integration(tmp_path: Path) -> None:
    """End-to-end self-distillation -> training -> checkpoint reload -> optimizer & controller integration."""
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()

    # 1) Distill verified simulator examples from 2 quick stages (1-2 predefined + 1-7 standard)
    examples = distill_placement_examples_from_simulator(
        ["1-2", "1-7"],
        engine,
        repo,
        max_evals_per_stage=16,
        cost_modes=("comfort_full",),
    )
    assert len(examples) >= 2
    assert any(ex.cleared and ex.stars == 3 for ex in examples)

    # 2) Dataset JSONL persistence roundtrip
    ds_path = tmp_path / "placement_ds.jsonl"
    save_placement_examples(examples, ds_path)
    reloaded = load_placement_examples(ds_path)
    assert len(reloaded) == len(examples)

    # 3) Train PlacementPolicyValueTransformer
    stage_lookup = {}
    for ex in reloaded:
        st = repo.load_stage(ex.stage_id)
        stage_lookup[st.stage_id] = st
        stage_lookup[st.code.lower()] = st
    lo_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}

    model_path = tmp_path / "trained_placement.pt"
    pm = PlacementModelManager(model_path=model_path)
    summary = pm.train_from_examples(
        reloaded,
        stage_lookup,
        lo_by_id,
        epochs=20,
        lr=6e-3,
    )
    assert summary.total_examples >= 2
    assert summary.expert_examples >= 1
    assert summary.final_loss < summary.initial_loss
    assert summary.policy_top1_acc >= 0.45
    assert model_path.exists()

    # 4) Checkpoint reload preserves trained weights & metadata
    pm_loaded = PlacementModelManager(model_path=model_path)
    assert pm_loaded.is_trained is True
    assert pm_loaded.trained_examples == summary.total_examples
    assert pm_loaded.expert_examples == summary.expert_examples

    # 5) Trained model integrates cleanly into ActiveLearningController & optimize_placements_with_simulator
    ctrl = ActiveLearningController(engine, repo, placement_model_manager=pm_loaded)
    st17 = repo.load_stage("1-7")
    lvl17 = repo.load_level_json_for_stage("1-7")
    members = _build_sample_members(engine)

    pl_neural = recommend_tile_placements(st17, members, placement_model=pm_loaded, beam_width=3)
    assert len(pl_neural) == len(members)
    c_prob, pred_sc = pm_loaded.score_existing_layout(st17, pl_neural)
    assert 0.0 <= c_prob <= 1.0
    assert 0.0 <= pred_sc <= 130.0

    ordered_pl = compute_default_deploy_order(st17, pl_neural, level_json=lvl17)
    opt = optimize_placements_with_simulator(
        st17,
        ordered_pl,
        level_json=lvl17,
        max_evals=16,
        placement_model=pm_loaded,
    )
    assert opt.final_stars == 3
    assert opt.sim_result.cleared is True

    # Controller full recommendation with trained PlacementModelManager
    rec = ctrl.recommend_placements_for_loadouts(st17, [m.loadout for m in members], mc_samples=2)
    assert len(rec.placements) >= len(members)


def test_predefined_tutorial_gimmick_screening_and_selfplay_collection(tmp_path: Path) -> None:
    """Audit cleanly excludes stages with unimplemented gimmicks and collects valid self-play data on clean tutorials."""
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()

    # Clean tutorials must pass; unimplemented gimmick stages (crate, EMP, sentinel, civilian, sightManager) must be excluded
    for clean_id in ("tr_01", "tr_06", "tr_14", "tr_15", "tr_s_1"):
        st = repo.load_stage(clean_id)
        lvl = repo.load_level_json_for_stage(st.stage_id)
        au = audit_predefined_tutorial_stage(st, lvl)
        assert au.is_clean is True, f"{clean_id} unexpectedly excluded: {au.exclusion_reasons}"

    for dirty_id in ("tr_08", "tr_09", "tr_17", "tr_18", "tr_22"):
        st = repo.load_stage(dirty_id)
        lvl = repo.load_level_json_for_stage(st.stage_id)
        au = audit_predefined_tutorial_stage(st, lvl)
        assert au.is_clean is False, f"{dirty_id} should have been excluded for unimplemented gimmicks"
        assert len(au.exclusion_reasons) >= 1

    # Self-play collection on a mixed list (clean + dirty + pre-deployed unit stage tr_06)
    pm = PlacementModelManager(model_path=tmp_path / "sp_test.pt")
    exs, audits, reports = collect_predefined_selfplay_examples(
        ["tr_01", "tr_06", "tr_08"],
        engine,
        repo,
        placement_model=pm,
        beam_width=3,
        n_stochastic_rollouts=4,
        optimizer_max_evals=8,
        max_positive_per_stage=3,
        max_negative_per_stage=2,
    )
    assert len(audits) == 3
    assert [r.stage_id for r in reports] == ["tr_01", "tr_06"]
    assert all(r.optimizer_best_stars == 3 for r in reports)
    assert len(exs) >= 2
    # Pre-deployed operator on tr_06 must be tagged `pre_deployed=True`
    tr06_exs = [e for e in exs if e.stage_id == "tr_06"]
    assert tr06_exs and any(u.pre_deployed for u in tr06_exs[0].units)

