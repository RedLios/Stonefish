"""Unit & integration tests for D4 motif-slot placement priors and Synergy/Placement extension."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.ml.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.ml.pattern_placement_prior import (
    PatternPlacementPriorTable,
    build_pattern_placement_priors,
    index_stage_motif_slots,
)
from src.ml.placement_transformer import PlacementExample, PlacementSampleUnit
from src.ml.synergy_transformer import SynergyModelManager
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.map_patterns import (
    PatchMotifInstance,
    get_or_build_pattern_codebook,
)
from src.sim.stage import StageRepository


def test_d4_cell_and_direction_exact_roundtrip():
    """Every 3x3 and 4x3 D4 symmetry must invert (row, col, direction) losslessly."""
    # 3x3: 8 symmetries x 9 cells x 4 directions
    for sym_id in range(8):
        inst = PatchMotifInstance(r0=2, c0=3, height=3, width=3, motif_id=0, sym_id=sym_id, is_4x3=False)
        for dr in range(3):
            for dc in range(3):
                for d in range(4):
                    c_cell, c_dir = inst.raw_to_canon(2 + dr, 3 + dc, d)
                    r2, c2, d2 = inst.canon_to_raw(c_cell, c_dir)
                    assert (r2, c2, d2) == (2 + dr, 3 + dc, d)

    # 4x3 landscape (3x4, sym 0..3) and portrait (4x3, sym 4..7)
    for sym_id in range(8):
        h, w = (4, 3) if sym_id >= 4 else (3, 4)
        inst = PatchMotifInstance(r0=1, c0=2, height=h, width=w, motif_id=24, sym_id=sym_id, is_4x3=True)
        for dr in range(h):
            for dc in range(w):
                for d in range(4):
                    c_cell, c_dir = inst.raw_to_canon(1 + dr, 2 + dc, d)
                    r2, c2, d2 = inst.canon_to_raw(c_cell, c_dir)
                    assert (r2, c2, d2) == (1 + dr, 2 + dc, d)


def test_pattern_placement_prior_build_roundtrip_and_synergy_aux_training(tmp_path: Path):
    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    codebook = get_or_build_pattern_codebook(repo, force_rebuild=False)
    st = repo.load_stage("1-7")

    # Pick two real loadouts (melee + ranged) and place them on valid buildable tiles of 1-7
    melee_rc = next(
        (r, c)
        for r, row in enumerate(st.tile_grid)
        for c, cell in enumerate(row)
        if cell.buildable_type == "MELEE" and 1 <= r < len(st.tile_grid) - 1 and 1 <= c < len(row) - 1
    )
    ranged_rc = next(
        (r, c)
        for r, row in enumerate(st.tile_grid)
        for c, cell in enumerate(row)
        if cell.buildable_type == "RANGED" and 1 <= r < len(st.tile_grid) - 1 and 1 <= c < len(row) - 1
    )

    _, lo_melee = engine.resolve_loadout("실버애쉬", skill_slot=3)
    _, lo_ranged = engine.resolve_loadout("이프리트", skill_slot=2)

    ex = PlacementExample(
        stage_id=st.stage_id,
        stage_code=st.code,
        units=(
            PlacementSampleUnit(
                char_id=lo_melee.operator.char_id,
                skill_slot=lo_melee.skill_slot,
                phase=2,
                level=90,
                role_tag="근거리/딜러",
                row=melee_rc[0],
                col=melee_rc[1],
                direction=0,
            ),
            PlacementSampleUnit(
                char_id=lo_ranged.operator.char_id,
                skill_slot=lo_ranged.skill_slot,
                phase=2,
                level=90,
                role_tag="원거리/마딜",
                row=ranged_rc[0],
                col=ranged_rc[1],
                direction=2,
            ),
        ),
        cleared=True,
        stars=3,
        leaks=0,
        total_score=120.0,
        source="zoot_plus",
    )

    prior_path = tmp_path / "priors.npz"
    tbl = build_pattern_placement_priors(
        codebook,
        engine,
        {st.stage_id: st, st.code.lower(): st},
        placement_examples=[ex] * 10,
        save_path=prior_path,
    )
    assert tbl.is_populated
    assert tbl.total_examples == 10
    assert tbl.total_placements == 20

    loaded = PatternPlacementPriorTable.load(prior_path)
    assert loaded is not None
    assert loaded.total_placements == 20

    tile_idx = index_stage_motif_slots(codebook, st)
    aff = loaded.score_operator_for_stage(lo_ranged, st, tile_idx)
    assert aff.best_score > 0.0
    assert aff.best_motif_id >= 0
    assert aff.feature_vec.shape == (4,)

    # SynergyModelManager trains cleanly with motif-slot affinity + auxiliary motif loss
    rec = ClearRecord(
        stage_id=st.stage_id,
        stage_code=st.code,
        squad=[
            ClearSquadMember(char_id=lo_melee.operator.char_id, skill_slot=lo_melee.skill_slot, phase=2, level=90),
            ClearSquadMember(char_id=lo_ranged.operator.char_id, skill_slot=lo_ranged.skill_slot, phase=2, level=90),
        ],
        placements=[
            ClearPlacement(char_id=lo_melee.operator.char_id, row=melee_rc[0], col=melee_rc[1], direction=0, order=0),
            ClearPlacement(char_id=lo_ranged.operator.char_id, row=ranged_rc[0], col=ranged_rc[1], direction=2, order=1),
        ],
        cleared=True,
        stars=3,
    )
    mgr = SynergyModelManager(
        engine,
        model_path=tmp_path / "syn_test.pt",
        pattern_prior=loaded,
    )
    summary = mgr.train_from_records(
        [rec] * 3,
        {st.stage_id: st, st.code.lower(): st},
        codebook=codebook,
        epochs=3,
        max_negatives=10,
        save=True,
    )
    assert summary.masked_samples == 6
    assert summary.top5_recall > 0.0

    sugs = mgr.suggest_next_operators(
        st,
        [lo_melee],
        codebook=codebook,
        seed_placements={lo_melee.operator.char_id: (melee_rc[0], melee_rc[1], 0)},
        top_k=10,
    )
    assert sugs
    assert any(s.pattern_placement_score > 0.0 for s in sugs)
