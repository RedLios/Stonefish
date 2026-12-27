"""D4 (rotation + reflection) augmentation tests for placement stages and layouts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.core.config import ARTIFACTS_DIR
from src.core.ranges import get_loadout_range_offsets
from src.ml.d4_augment import (
    D4_NON_IDENTITY,
    D4_VARIANTS,
    augment_examples_d4,
    d4_base_stage_id,
    d4_stage_is_mirrored,
    d4_transform_direction,
    d4_transform_rc,
    d4_transformed_shape,
    mirror_range_offsets,
    transform_stage_d4,
)
from src.ml.placement_transformer import (
    PlacementModelManager,
    enumerate_operator_candidates,
    extract_stage_map_context,
    load_placement_examples,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def test_d4_directions_and_grid_shapes() -> None:
    assert D4_VARIANTS == (0, 1, 2, 3, 4, 5, 6, 7)
    assert d4_transformed_shape(7, 11, 0) == (7, 11)
    assert d4_transformed_shape(7, 11, 1) == (11, 7)
    assert d4_transformed_shape(7, 11, 6) == (11, 7)
    assert not d4_stage_is_mirrored("main_01-07")
    assert d4_stage_is_mirrored("main_01-07##d4_4")
    assert not d4_stage_is_mirrored("main_01-07##d4_2")
    for v in range(8):
        # Every transform is a bijection on the grid.
        rows, cols = 7, 11
        nr, nc = d4_transformed_shape(rows, cols, v)
        seen = set()
        for r in range(rows):
            for c in range(cols):
                rr, cc = d4_transform_rc(r, c, rows, cols, v)
                assert 0 <= rr < nr and 0 <= cc < nc
                seen.add((rr, cc))
        assert len(seen) == rows * cols
        # Identity variant maps directions to themselves.
        if v == 0:
            assert [d4_transform_direction(d, v) for d in range(4)] == [0, 1, 2, 3]


def test_d4_stage_example_transform_and_augmentation(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    examples = [e for e in load_placement_examples() if e.stage_id == "tr_07"][:3]
    stage = repo.load_stage("tr_07")
    stage_lookup = {stage.stage_id: stage, stage.code.lower(): stage}

    aug_examples, aug_lookup = augment_examples_d4(examples, stage_lookup)
    assert len(aug_examples) == len(examples) * 8
    assert len(aug_lookup) >= 1 + 7
    assert all(d4_base_stage_id(e.stage_id) == "tr_07" for e in aug_examples)
    synthetic_ids = {e.stage_id for e in aug_examples} - {"tr_07"}
    assert synthetic_ids and all(d4_base_stage_id(sid) == "tr_07" for sid in synthetic_ids)
    for sid in synthetic_ids:
        assert sid in aug_lookup
        tst = aug_lookup[sid]
        assert (tst.tiles.rows, tst.tiles.cols) == (len(tst.tile_grid), len(tst.tile_grid[0]))

    # Spot-check original vs a reflection+rotation layout transformation.
    orig_ex = examples[0]
    rows, cols = stage.tiles.rows, stage.tiles.cols
    transformed = [e for e in aug_examples if e.stage_id == "tr_07##d4_7"][0]
    for u0, u1 in zip(orig_ex.units, transformed.units):
        nr, nc = d4_transform_rc(u0.row, u0.col, rows, cols, 7)
        assert (u1.row, u1.col) == (nr, nc)
        assert u1.direction == d4_transform_direction(u0.direction, 7)
        assert (u1.char_id, u1.skill_slot) == (u0.char_id, u0.skill_slot)


def test_d4_physics_prior_equivariance_including_reflections() -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    stage = repo.load_stage("main_01-07")
    # Official Arknights ranges are left-right symmetric today; keep an explicit
    # chirality-reversal assertion for future asymmetric ranges as well.
    assert mirror_range_offsets([(1, 2), (-2, 0)]) == ((-1, 2), (2, 0))
    loadout = engine.resolve_loadout("실버애쉬", skill_slot=3)[1]
    role = "대공/원딜"
    mctx0 = extract_stage_map_context(stage)
    c0, _, _ = enumerate_operator_candidates(
        mctx0, loadout, role, 2,
        used_tiles=set(), melee_placed=set(), ranged_placed=set(),
        melee_engage_tiles=set(), all_placed=set(),
    )
    rows, cols = stage.tiles.rows, stage.tiles.cols
    for v in D4_NON_IDENTITY:
        tstage = transform_stage_d4(stage, v)
        mctx = extract_stage_map_context(tstage)
        assert mctx.mirror_ranges == (v in (4, 5, 6, 7))
        cv, _, _ = enumerate_operator_candidates(
            mctx, loadout, role, 2,
            used_tiles=set(), melee_placed=set(), ranged_placed=set(),
            melee_engage_tiles=set(), all_placed=set(),
        )
        by_key = {(c.row, c.col, c.direction): c for c in cv}
        assert len(cv) == len(c0)
        for c in c0[:: max(1, len(c0) // 15)]:
            nr, nc = d4_transform_rc(c.row, c.col, rows, cols, v)
            nd = d4_transform_direction(c.direction, v)
            match = by_key[(nr, nc, nd)]
            assert match.physics_score == pytest.approx(c.physics_score, abs=1e-5)
            expected_cells = {d4_transform_rc(r, cc, rows, cols, v) for r, cc in c.base_cells}
            assert set(match.base_cells) == expected_cells


def test_d4_augment_training_normalizes_stage_ids_and_multiplies_examples(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    examples = [e for e in load_placement_examples() if e.stage_id == "tr_07"][:2]
    stage_lookup = {}
    for ex in examples:
        st = repo.load_stage(ex.stage_id)
        stage_lookup[st.stage_id] = st
        stage_lookup[st.code.lower()] = st
    lo_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
    mgr = PlacementModelManager(model_path=tmp_path / "d4.pt")
    summary = mgr.train_from_examples(
        examples, stage_lookup, lo_by_id,
        epochs=1, lr=1e-3, batch_size=4,
        reset_before_train=True, save_checkpoint=False,
        objective="sim_grounded", d4_augment=True,
    )
    assert summary.total_examples == len(examples) * 8
    assert all("##d4_" not in sid for sid in mgr.trained_stage_ids)
    assert "tr_07" in mgr.trained_stage_ids


def test_generalization_regularizers_smoke(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    examples = [e for e in load_placement_examples() if e.stage_id == "tr_07"][:2]
    stage_lookup = {}
    for ex in examples:
        st = repo.load_stage(ex.stage_id)
        stage_lookup[st.stage_id] = st
        stage_lookup[st.code.lower()] = st
    lo_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
    mgr = PlacementModelManager(model_path=tmp_path / "ema_ls.pt")
    summary = mgr.train_from_examples(
        examples, stage_lookup, lo_by_id,
        epochs=1, lr=1e-3, batch_size=4,
        reset_before_train=True, save_checkpoint=False,
        objective="sim_grounded", label_smoothing=0.05, ema_decay=0.9,
    )
    assert summary.total_examples == len(examples)
    assert all(torch.isfinite(p).all() for p in mgr.model.parameters())

    # One optimizer step with EMA decay ~1 must stay close to the initial weights
    # (catches an overweighted/incorrectly rescaled EMA shadow).
    mgr2 = PlacementModelManager(model_path=tmp_path / "ema_step.pt")
    init_state = {k: v.detach().clone() for k, v in mgr2.model.state_dict().items()}
    mgr2.train_from_examples(
        examples[:1], stage_lookup, lo_by_id,
        epochs=1, lr=1e-3, batch_size=999,
        reset_before_train=False, save_checkpoint=False,
        objective="sim_grounded", ema_decay=0.9999,
    )
    max_delta = max(
        float((p.detach() - init_state[k]).abs().max())
        for k, p in mgr2.model.state_dict().items()
        if torch.is_floating_point(p)
    )
    assert max_delta < 1e-4
