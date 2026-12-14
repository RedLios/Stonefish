"""Tests for manual operator placement, custom-squad placement recommendation, and Active Learning auto-display."""

from __future__ import annotations

import os

import pytest

from src.ml.active_learner import (
    ActiveLearningController,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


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

    from src.legacy_qt.map_viewer_ai_panel import MapAiCoachPanel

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

    from src.legacy_qt.gui_map_renderer import InteractiveMapCanvas
    from src.legacy_qt.map_viewer_ai_panel import MapAiCoachPanel, SquadDeploymentDock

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

    # Verify aim reticle center & danger badge projection align strictly with tile_quad (no +cols/2, +rows/2 offset!)
    canvas.resize(720, 480)
    canvas._begin_aiming(lo_saria.loadout_id, melee_cell.row, melee_cell.col, initial_dir=0)
    pix = canvas.grab()
    assert not pix.isNull()
    assert canvas._static_cache is not None
    ctr = canvas._aim_center_screen()
    assert ctr is not None
    cam = canvas._static_cache.cam
    tz = canvas._static_cache.elev_cache.get((melee_cell.row, melee_cell.col), 0.0)
    quad = cam.tile_quad(melee_cell.col, melee_cell.row, tz + 0.06)
    quad_center = quad.boundingRect().center()
    assert abs(ctr.x() - quad_center.x()) < 4.0
    assert abs(ctr.y() - quad_center.y()) < 4.0
    # Hit-testing the projected aim center must resolve back to the exact same tile (not half a map away!)
    assert canvas._hit_test(cam.tile_pt(melee_cell.col + 0.5, melee_cell.row + 0.5, tz)) == (
        melee_cell.row,
        melee_cell.col,
    )
    canvas.cancel_aiming()

    panel.close()
    canvas.close()
    dock.close()


def test_click_deployed_operator_shows_retreat_button_and_retreats() -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtCore import QEvent, QPointF, Qt
    from PyQt5.QtGui import QKeyEvent, QMouseEvent
    from PyQt5.QtWidgets import QApplication

    from src.legacy_qt.gui_map_renderer import InteractiveMapCanvas
    from src.legacy_qt.map_viewer_ai_panel import MapAiCoachPanel, SquadDeploymentDock

    app = QApplication.instance() or QApplication([])
    assert app is not None

    repo = StageRepository()
    stage = repo.load_stage("1-7")
    panel = MapAiCoachPanel(repo)
    canvas = InteractiveMapCanvas()
    dock = SquadDeploymentDock()

    canvas.resize(900, 620)
    canvas.set_stage(stage)
    canvas.set_loadout_drag_callbacks(
        panel.validate_loadout_drag_tile,
        panel.preview_loadout_range,
        panel.get_placed_loadout_id_at,
    )
    panel.placements_ready.connect(canvas.set_ai_placements)
    panel.squad_dock_changed.connect(dock.set_entries)
    canvas.operator_placement_committed.connect(panel.place_loadout_by_id)
    canvas.operator_retreat_requested.connect(panel.retreat_placement_at)

    panel.set_stage(stage)
    _, lo_exu = panel.loadout_engine.resolve_loadout("엑시아", skill_slot=3)
    ranged_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED"
    )
    panel.place_loadout_by_id(lo_exu.loadout_id, ranged_cell.row, ranged_cell.col, 0)
    assert len(panel._active_placements) == 1
    assert len(panel._custom_squad) == 1

    # Initial paint builds hit polygons and static camera cache
    pix = canvas.grab()
    assert not pix.isNull()
    assert canvas._static_cache is not None
    cam = canvas._static_cache.cam
    tz = canvas._static_cache.elev_cache.get((ranged_cell.row, ranged_cell.col), 0.0)
    op_pt = cam.tile_pt(ranged_cell.col + 0.5, ranged_cell.row + 0.5, tz)

    # 1) Left-clicking the deployed operator pops up the floating retreat button nearby
    press_op = QMouseEvent(
        QEvent.MouseButtonPress, op_pt, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
    )
    release_op = QMouseEvent(
        QEvent.MouseButtonRelease, op_pt, Qt.LeftButton, Qt.NoButton, Qt.NoModifier
    )
    canvas.mousePressEvent(press_op)
    canvas.mouseReleaseEvent(release_op)
    assert canvas._retreat_popup_rc == (ranged_cell.row, ranged_cell.col)
    btn_rect = canvas._compute_retreat_button_rect()
    assert btn_rect is not None
    assert 0.0 <= btn_rect.left() and btn_rect.right() <= canvas.width()
    assert 0.0 <= btn_rect.top() and btn_rect.bottom() <= canvas.height()
    # Repaint with popup visible
    assert not canvas.grab().isNull()

    # 2) Pressing Escape dismisses popup without retreating the operator
    esc_ev = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    canvas.keyPressEvent(esc_ev)
    assert canvas._retreat_popup_rc is None
    assert len(panel._active_placements) == 1

    # 3) Click operator again, hover over retreat button, then click retreat button
    canvas.mousePressEvent(press_op)
    canvas.mouseReleaseEvent(release_op)
    btn_rect = canvas._compute_retreat_button_rect()
    assert btn_rect is not None
    btn_center = QPointF(btn_rect.center())

    hover_btn = QMouseEvent(
        QEvent.MouseMove, btn_center, Qt.NoButton, Qt.NoButton, Qt.NoModifier
    )
    canvas.mouseMoveEvent(hover_btn)
    assert canvas._retreat_btn_hovered is True

    click_btn = QMouseEvent(
        QEvent.MouseButtonPress, btn_center, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
    )
    canvas.mousePressEvent(click_btn)

    # Operator is removed from active map placements, popup is dismissed,
    # AND operator stays in custom squad (ready to re-deploy from bottom dock!)
    assert canvas._retreat_popup_rc is None
    assert panel._active_placements == []
    assert len(panel._custom_squad) == 1
    assert panel._custom_squad[0].loadout_id == lo_exu.loadout_id
    assert panel.squad_table.rowCount() == 1
    assert panel.squad_table.item(0, 4).text() == "미배치"
    assert canvas.get_ai_overlay_at(ranged_cell.row, ranged_cell.col) is None

    panel.close()
    canvas.close()
    dock.close()


def test_squad_picker_dialog_search_limit_and_apply(tmp_path) -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from src.legacy_qt.gui_squad_picker import SquadPickerDialog
    from src.legacy_qt.map_viewer_ai_panel import MapAiCoachPanel, SquadDeploymentDock
    from src.core.unit_icons import UnitIconCache

    app = QApplication.instance() or QApplication([])
    assert app is not None

    repo = StageRepository()
    stage = repo.load_stage("1-7")
    panel = MapAiCoachPanel(repo)
    dock = SquadDeploymentDock()
    panel.squad_dock_changed.connect(dock.set_entries)
    panel.set_stage(stage)

    assert panel.loadout_engine is not None
    # Offline test cache (exercises both cached icons if present and text fallback cleanly)
    icon_cache = UnitIconCache(
        avatar_dir=tmp_path / "avatars",
        enemy_dir=tmp_path / "enemy_icons",
        allow_network=False,
    )

    _, lo_exu = panel.loadout_engine.resolve_loadout("엑시아", skill_slot=3)
    _, lo_saria = panel.loadout_engine.resolve_loadout("사리아", skill_slot=2)
    _, lo_sa = panel.loadout_engine.resolve_loadout("실버애쉬", skill_slot=3)
    _, lo_surtr = panel.loadout_engine.resolve_loadout("수르트", skill_slot=3)

    dlg = SquadPickerDialog(
        panel.loadout_engine.bundle.loadouts,
        initial_squad=[lo_exu],
        max_squad_size=3,
        deploy_limit=stage.character_limit,
        icon_cache=icon_cache,
    )

    # Initial state has Exusiai pre-selected
    assert dlg.selected_char_ids() == [lo_exu.operator.char_id]
    assert not dlg.grab().isNull()

    # 1) Korean name search
    dlg.set_search_text("사리아")
    assert lo_saria.operator.char_id in dlg.visible_char_ids()
    assert lo_exu.operator.char_id not in dlg.visible_char_ids()

    # 2) Korean chosung search ("ㅅㅂㅇㅅ" -> 실버애쉬)
    dlg.set_search_text("ㅅㅂㅇㅅ")
    assert lo_sa.operator.char_id in dlg.visible_char_ids()

    # 3) English appellation search ("surtr" -> 수르트)
    dlg.set_search_text("surtr")
    assert lo_surtr.operator.char_id in dlg.visible_char_ids()

    # 4) Profession filter ("TANK" -> defenders only)
    dlg.set_search_text("")
    dlg.set_profession_filter("TANK")
    vis_tanks = dlg.visible_char_ids()
    assert lo_saria.operator.char_id in vis_tanks
    assert lo_exu.operator.char_id not in vis_tanks
    dlg.set_profession_filter("ALL")

    # 5) Toggle up to max_squad_size=3; 4th selection must be rejected
    assert dlg.toggle_operator(lo_saria.operator.char_id) is True
    assert dlg.toggle_operator(lo_sa.operator.char_id) is True
    assert len(dlg.selected_char_ids()) == 3
    assert dlg.is_squad_full() is True
    assert dlg.toggle_operator(lo_surtr.operator.char_id) is False
    assert len(dlg.selected_char_ids()) == 3
    assert "최대 편성 인원" in dlg.limit_hint_lbl.text()

    # 6) Skill cycling works on selected operator
    orig_slot = dlg.selected_loadouts()[0].skill_slot
    new_slot = dlg.cycle_operator_skill(lo_exu.operator.char_id)
    assert new_slot != orig_slot

    # Deselect SilverAsh -> frees slot for Surtr
    assert dlg.toggle_operator(lo_sa.operator.char_id) is False
    assert dlg.toggle_operator(lo_surtr.operator.char_id) is True
    assert dlg.selected_char_ids() == [
        lo_exu.operator.char_id,
        lo_saria.operator.char_id,
        lo_surtr.operator.char_id,
    ]
    assert not dlg.grab().isNull()

    # 7) Place Exusiai and SilverAsh first, then apply picker result:
    #    Exusiai stays placed (with updated skill!), SilverAsh placement is removed, Saria & Surtr added unplaced.
    ranged_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED"
    )
    melee_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "MELEE"
    )
    panel.place_loadout_by_id(lo_exu.loadout_id, ranged_cell.row, ranged_cell.col, 0)
    panel.place_loadout_by_id(lo_sa.loadout_id, melee_cell.row, melee_cell.col, 0)
    assert len(panel._active_placements) == 2

    panel.apply_custom_squad(dlg.selected_loadouts())
    assert [lo.operator.char_id for lo in panel._custom_squad] == [
        lo_exu.operator.char_id,
        lo_saria.operator.char_id,
        lo_surtr.operator.char_id,
    ]
    assert len(panel._active_placements) == 1
    assert panel._active_placements[0].loadout.operator.char_id == lo_exu.operator.char_id
    assert panel._active_placements[0].loadout.skill_slot == new_slot
    assert panel.squad_table.rowCount() == 3

    dlg.close()
    panel.close()
    dock.close()



