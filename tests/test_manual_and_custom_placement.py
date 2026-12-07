"""Tests for manual operator placement, custom-squad placement recommendation, and Active Learning auto-display."""

from __future__ import annotations

import os

import pytest

from src.active_learner import (
    ActiveLearningController,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.loadout import LoadoutSimilarityEngine
from src.stage import StageRepository


def test_manual_placement_validation_and_exact_ranges() -> None:
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("1-7")

    _, melee_lo = engine.resolve_loadout("사리아", skill_slot=2)
    _, ranged_lo = engine.resolve_loadout("엑시아", skill_slot=3)

    melee_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "MELEE"
    )
    ranged_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED"
    )
    none_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "NONE"
    )

    assert can_place_loadout_on_cell(melee_lo, melee_cell)[0] is True
    assert can_place_loadout_on_cell(melee_lo, ranged_cell)[0] is False
    assert can_place_loadout_on_cell(ranged_lo, ranged_cell)[0] is True
    assert can_place_loadout_on_cell(ranged_lo, melee_cell)[0] is False
    assert can_place_loadout_on_cell(melee_lo, none_cell)[0] is False

    hint0 = create_manual_placement_hint(stage, ranged_lo, ranged_cell.row, ranged_cell.col, 0)
    hint1 = create_manual_placement_hint(stage, ranged_lo, ranged_cell.row, ranged_cell.col, 1)
    assert hint0.row == ranged_cell.row and hint0.col == ranged_cell.col
    assert hint0.direction == 0
    assert hint1.direction == 1
    assert len(hint0.base_range_cells) > 0
    assert set(hint0.base_range_cells) != set(hint1.base_range_cells)


def test_recommend_placements_for_custom_loadouts() -> None:
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    ctrl = ActiveLearningController(engine, repo)
    stage = repo.load_stage("1-7")

    picks = [
        engine.resolve_loadout("사리아", skill_slot=2)[1],
        engine.resolve_loadout("엑시아", skill_slot=3)[1],
        engine.resolve_loadout("에이야퍄들라", skill_slot=2)[1],
    ]
    rec = ctrl.recommend_placements_for_loadouts(stage, picks)
    assert rec.stage_id == stage.stage_id
    assert len(rec.members) == 3
    op_placements = [p for p in rec.placements if not p.is_token]
    assert len(op_placements) == 3
    # Every recommended placement must sit on a legal tile for that operator
    for p in op_placements:
        cell = stage.tile_grid[p.row][p.col]
        ok, msg = can_place_loadout_on_cell(p.loadout, cell)
        assert ok, msg
        assert len(p.base_range_cells) > 0


def test_ai_panel_clean_entry_manual_place_and_custom_recommend() -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from src.map_viewer_ai_panel import MapAiCoachPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None

    repo = StageRepository()
    stage = repo.load_stage("1-7")
    panel = MapAiCoachPanel(repo)

    emitted_overlays: list[list] = []
    panel.placements_ready.connect(lambda ovs: emitted_overlays.append(list(ovs)))

    # 1) Entering an arbitrary stage must NOT auto-recommend placements
    panel.set_stage(stage)
    assert panel._active_placements == []
    assert panel._custom_squad == []
    assert panel.squad_table.rowCount() == 0
    assert panel.btn_recommend_custom_place.isEnabled() is False
    assert panel.btn_run_sim.isEnabled() is False
    assert emitted_overlays and emitted_overlays[-1] == []

    # 2) Manually add an operator to the custom squad (unplaced)
    _, lo_exu = panel.loadout_engine.resolve_loadout("엑시아", skill_slot=3)
    panel._sync_picker_to_loadout(lo_exu)
    panel._add_manual_operator_to_squad()
    assert len(panel._custom_squad) == 1
    assert panel._active_placements == []
    assert panel.squad_table.rowCount() == 1
    assert panel.squad_table.item(0, 4).text() == "미배치"
    assert panel.btn_recommend_custom_place.isEnabled() is True

    # 3) Directly place operator on a selected ranged tile & rotate
    ranged_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED"
    )
    panel.set_selected_tile(ranged_cell)
    assert panel.btn_place_tile.isEnabled() is True
    panel._place_selected_operator_on_tile()
    assert len(panel._active_placements) == 1
    assert panel._active_placements[0].row == ranged_cell.row
    assert panel._active_placements[0].col == ranged_cell.col
    orig_dir = panel._active_placements[0].direction
    assert len(emitted_overlays[-1]) == 1

    panel.squad_table.selectRow(0)
    panel._rotate_selected_placement()
    assert panel._active_placements[0].direction == (orig_dir + 1) % 4

    # 4) Add a second operator unplaced, then click "내 편성 배치 추천"
    _, lo_saria = panel.loadout_engine.resolve_loadout("사리아", skill_slot=2)
    panel._sync_picker_to_loadout(lo_saria)
    panel._add_manual_operator_to_squad()
    assert len(panel._custom_squad) == 2
    panel.recommend_placements_for_custom_squad()
    placed_ops = [p for p in panel._active_placements if not p.is_token]
    assert len(placed_ops) == 2
    assert len(emitted_overlays[-1]) >= 2

    # 5) Clear squad and verify Active Learning mode flag
    panel._clear_squad_and_placements()
    assert panel._custom_squad == []
    assert panel._active_placements == []
    assert panel.is_active_learning_mode() is False
    panel.set_active_learning_mode(True)
    assert panel.is_active_learning_mode() is True

    panel.close()


def test_drag_and_drop_direction_aiming_and_squad_dock() -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from src.gui_map_renderer import InteractiveMapCanvas
    from src.map_viewer_ai_panel import MapAiCoachPanel, SquadDeploymentDock

    app = QApplication.instance() or QApplication([])
    assert app is not None

    repo = StageRepository()
    stage = repo.load_stage("1-7")
    panel = MapAiCoachPanel(repo)
    canvas = InteractiveMapCanvas()
    dock = SquadDeploymentDock()

    canvas.set_stage(stage)
    canvas.set_loadout_drag_callbacks(
        panel.validate_loadout_drag_tile,
        panel.preview_loadout_range,
        panel.get_placed_loadout_id_at,
    )
    panel.placements_ready.connect(canvas.set_ai_placements)
    panel.squad_dock_changed.connect(dock.set_entries)
    canvas.operator_placement_committed.connect(panel.place_loadout_by_id)

    panel.set_stage(stage)
    _, lo_exu = panel.loadout_engine.resolve_loadout("엑시아", skill_slot=3)
    _, lo_saria = panel.loadout_engine.resolve_loadout("사리아", skill_slot=2)

    # Add two operators to squad -> dock gets 2 cards
    panel._sync_picker_to_loadout(lo_exu)
    panel._add_manual_operator_to_squad()
    panel._sync_picker_to_loadout(lo_saria)
    panel._add_manual_operator_to_squad()
    assert len(panel._custom_squad) == 2

    # Begin aiming Exusiai on a valid ranged tile & preview left direction (2)
    ranged_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED"
    )
    canvas._begin_aiming(lo_exu.loadout_id, ranged_cell.row, ranged_cell.col, initial_dir=2)
    assert canvas.is_aiming() is True
    assert len(canvas._aim_base_cells) > 0
    assert canvas._aim_dir == 2

    # Commit aiming -> places Exusiai at (r, c) facing left (2)
    canvas._commit_aiming()
    assert canvas.is_aiming() is False
    assert len(panel._active_placements) == 1
    assert panel._active_placements[0].loadout.loadout_id == lo_exu.loadout_id
    assert panel._active_placements[0].direction == 2
    assert panel.get_placed_loadout_id_at(ranged_cell.row, ranged_cell.col) == lo_exu.loadout_id

    # Begin aiming Saria and cancel via cancel_aiming -> should NOT add placement
    melee_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "MELEE"
    )
    canvas._begin_aiming(lo_saria.loadout_id, melee_cell.row, melee_cell.col, initial_dir=0)
    canvas.cancel_aiming()
    assert canvas.is_aiming() is False
    assert len(panel._active_placements) == 1

    panel.close()
    canvas.close()
    dock.close()

