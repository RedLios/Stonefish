"""Tests for Integrated Strategies (통합전략) Phase 1: gamedata parsing, difficulty scaling, and viewer integration."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.sim.danger_zone import compute_stage_danger_map
from src.sim.stage import StageRepository


def test_roguelike_topics_and_playable_stages_indexed() -> None:
    repo = StageRepository()
    rl = repo.get_roguelike_table()
    assert rl is not None

    topics = rl.topics()
    assert len(topics) >= 5
    short_codes = {t.short_code for t in topics}
    assert {"IS2", "IS3", "IS4", "IS5", "IS6"}.issubset(short_codes)

    playable = repo.list_playable_stages()
    rl_stages = [e for e in playable if e.stage_type == "ROGUELIKE"]
    assert len(rl_stages) >= 500

    zones = repo.get_zone_names()
    assert "roguelike_rogue_4" in zones
    assert "IS5" in zones["roguelike_rogue_4"]


def test_roguelike_emergency_runes_and_ascension_scaling() -> None:
    repo = StageRepository()

    # Normal vs Emergency (FOUR_STAR) on IS5 1-1 ("나쁜 이웃")
    st_norm = repo.load_stage("ro4_n_1_1", roguelike_grade=0)
    st_emerg = repo.load_stage("ro4_e_1_1", roguelike_grade=0)
    assert st_norm.code == "IS5-1-1"
    assert st_emerg.code == "IS5-긴급-1-1"
    assert st_norm.name == "나쁜 이웃"
    assert st_norm.tiles.rows > 0 and st_norm.tiles.cols > 0
    assert st_norm.enemies.total_enemies > 0

    # Official FOUR_STAR runes on ro4_e_1_1 scale HP by 1.5x, ATK by 1.1x, DEF by 1.1x
    assert st_emerg.enemies.max_hp > st_norm.enemies.max_hp * 1.45
    assert st_emerg.enemies.max_atk > st_norm.enemies.max_atk * 1.08
    assert st_emerg.enemies.max_def > st_norm.enemies.max_def * 1.08
    assert "긴급" in st_emerg.danger_level

    # Also verify resolution by human-readable code ("IS5-1-1")
    st_by_code = repo.load_stage("IS5-1-1", roguelike_grade=0)
    assert st_by_code.stage_id == "ro4_n_1_1"

    # Ascension scaling on IS4 (rogue_3): N15 applies per-zone scaling, stat buffs, and deploy limit -1 (N9)
    st_n0 = repo.load_stage("ro3_e_1_1", roguelike_grade=0)
    st_n15 = repo.load_stage("ro3_e_1_1", roguelike_grade=15)
    assert st_n15.enemies.max_hp > st_n0.enemies.max_hp
    assert st_n15.enemies.max_atk > st_n0.enemies.max_atk
    assert st_n15.enemies.max_def > st_n0.enemies.max_def
    assert st_n15.character_limit == max(1, st_n0.character_limit - 1)
    assert "N15" in st_n15.danger_level

    # Danger Zone heatmap works seamlessly on an Integrated Strategies stage
    lvl_json = repo.load_level_json_for_stage("ro4_n_1_1")
    dmap = compute_stage_danger_map(st_norm, lvl_json)
    assert dmap.rows == st_norm.tiles.rows and dmap.cols == st_norm.tiles.cols


def test_map_viewer_roguelike_filter_and_grade_selector() -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from src.legacy_qt.map_viewer_app import STAGE_TYPE_LABELS, MapDetailPage

    assert "ROGUELIKE" in STAGE_TYPE_LABELS

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = StageRepository()
    page = MapDetailPage(repo)

    page._sync_roguelike_grade_control("main_01-07")
    assert page.is_grade_combo.isVisible() is False
    assert page.btn_is_relics.isVisible() is False
    assert page.btn_is_copilot.isVisible() is False

    page._sync_roguelike_grade_control("ro4_e_1_1")
    assert page.is_grade_combo.isHidden() is False
    assert page.btn_is_relics.isHidden() is False
    assert page.btn_is_copilot.isHidden() is False
    assert page.is_grade_combo.count() == 19  # N0..N18 for IS5 (rogue_4)
    page.close()


def test_map_viewer_integrated_strategies_mode_and_legacy_gallery_preserved() -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from src.legacy_qt.map_viewer_app import MapGalleryWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    repo = StageRepository()
    entries = repo.list_playable_stages()
    win = MapGalleryWindow(stage_repo=repo)
    # Wait for or bypass async index worker by injecting entries directly
    if win._index_worker is not None and win._index_worker.isRunning():
        win._index_worker.wait(5000)
    win._on_index_loaded(entries)

    # 1) Existing Normal Gallery way to view Roguelike stages still works identically
    assert win.stack.currentWidget() is win.gallery_page
    rl_idx = win.gallery_page.type_combo.findData("ROGUELIKE")
    assert rl_idx >= 0
    win.gallery_page.type_combo.setCurrentIndex(rl_idx)
    assert len(win.gallery_page.filtered_entries()) >= 500

    # 2) Switch to Dedicated Integrated Strategies Mode (통합전략 모드)
    win.show_roguelike_mode()
    assert win.stack.currentWidget() is win.roguelike_hub_page
    assert win.btn_mode_roguelike.isChecked() is True

    hub = win.roguelike_hub_page
    # Verify all 5 official themes have dedicated theme buttons
    for tid in ("rogue_1", "rogue_2", "rogue_3", "rogue_4", "rogue_5"):
        assert tid in hub._theme_buttons

    # Select IS5 (rogue_4) and verify stage isolation + boss filter
    hub.select_theme("rogue_4")
    is5_all = hub.filtered_entries()
    assert len(is5_all) >= 100
    assert all(e.stage_id.startswith("ro4_") for e in is5_all)

    boss_idx = hub.kind_combo.findData("BOSS")
    hub.kind_combo.setCurrentIndex(boss_idx)
    is5_bosses = hub.filtered_entries()
    assert len(is5_bosses) >= 3
    assert all(
        (info := repo.get_roguelike_stage_info(e.stage_id)) is not None and info.is_boss
        for e in is5_bosses
    )
    hub.kind_combo.setCurrentIndex(0)  # reset to ALL

    # 3) Per-theme state isolation (grade, relics, ingots do NOT bleed across themes)
    hub.update_theme_state("rogue_4", grade=12, relic_ids=["rogue_4_band_6"], ingots=35)
    hub.select_theme("rogue_3")
    is4_all = hub.filtered_entries()
    assert len(is4_all) >= 80
    assert all(e.stage_id.startswith("ro3_") for e in is4_all)
    is4_state = hub.active_theme_state()
    assert is4_state is not None
    assert is4_state.grade == 0
    assert is4_state.relic_ids == []
    assert is4_state.ingots == 0

    # Switch back to IS5 and verify its isolated state is preserved intact
    hub.select_theme("rogue_4")
    is5_state = hub.active_theme_state()
    assert is5_state is not None
    assert is5_state.grade == 12
    assert is5_state.relic_ids == ["rogue_4_band_6"]
    assert is5_state.ingots == 35

    # 4) Opening a stage from Roguelike Hub carries theme state into MapDetailPage & returns to Hub
    first_is5 = hub.filtered_entries()[0]
    win._open_stage_from_roguelike_hub(first_is5, None, is5_state)
    assert win.stack.currentWidget() is win.detail_page
    assert win.detail_page._current_is_grade == 12
    assert win.detail_page._current_is_relic_ids == ["rogue_4_band_6"]
    assert win.detail_page._current_is_ingots == 35
    assert "IS5" in win.detail_page.btn_back.text()
    if win.detail_page._worker is not None and win.detail_page._worker.isRunning():
        win.detail_page._worker.wait(5000)

    win.show_active_browser()
    assert win.stack.currentWidget() is win.roguelike_hub_page

    # 5) Switching back to Normal Mode restores MapGalleryPage
    win.show_normal_mode()
    assert win.stack.currentWidget() is win.gallery_page
    win.close()


def test_roguelike_hub_thumbnail_task_renders_valid_preview(tmp_path) -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from src.legacy_qt.gui_roguelike_hub import _HubLayoutSignals, _HubLayoutTask

    app = QApplication.instance() or QApplication([])
    assert app is not None

    repo = StageRepository()
    entry = next(e for e in repo.list_playable_stages() if e.stage_id == "ro4_n_1_1")
    received: list[tuple] = []
    signals = _HubLayoutSignals()
    signals.ready.connect(lambda seq, sid, qimg, lay, meta: received.append((seq, sid, qimg, lay, meta)))

    task = _HubLayoutTask(
        repo,
        entry,
        page_seq=1,
        is_stale=lambda: False,
        signals=signals,
        thumb_dir=tmp_path,
    )
    task.run()

    assert len(received) == 1
    seq, sid, qimg, lay, meta = received[0]
    assert seq == 1 and sid == "ro4_n_1_1"
    assert qimg is not None and not qimg.isNull()
    assert qimg.width() == 240 and qimg.height() == 135
    assert lay is not None and lay.rows > 0 and lay.cols > 0
    assert "×" in meta


def test_roguelike_relic_aggregation_squad_bands_ingots_and_ascension_hope() -> None:
    from src.roguelike.roguelike import aggregate_relic_buffs, apply_relic_debuffs_to_profile

    repo = StageRepository()
    rl = repo.get_roguelike_table()
    assert rl is not None

    # Combine 예봉 분대 (+15% ATK/HP) + 원거리 전술 분대 (SNIPER/MEDIC Hope -2, promote -1, direct E2)
    # + 대모의 증표 (enemy ATK -17%) + 황금 술의 성배 (+7 ASPD per 5 ingots, at 50 ingots = +70 ASPD)
    agg = aggregate_relic_buffs(
        rl,
        "rogue_4",
        [
            "rogue_4_band_6",
            "rogue_4_band_10",
            "rogue_4_relic_legacy_61",
            "rogue_4_relic_legacy_146",
        ],
        ingots=50,
        grade=15,
    )
    assert len(agg.relic_ids) == 4
    assert agg.atk_pct == pytest.approx(0.15, abs=1e-3)
    assert agg.hp_pct == pytest.approx(0.15, abs=1e-3)
    assert agg.aspd_add == pytest.approx(70.0, abs=1e-2)
    assert agg.enemy_atk_mult == pytest.approx(0.83, abs=1e-3)

    # Sniper / Medic get direct-E2 and Hope -2 discount from 원거리 전술 분대
    assert agg.grants_direct_e2(6, "SNIPER") is True
    assert agg.grants_direct_e2(6, "MEDIC") is True
    assert agg.grants_direct_e2(6, "WARRIOR") is False
    assert agg.effective_recruit_hope(6, "SNIPER") < agg.effective_recruit_hope(6, "WARRIOR")
    assert agg.effective_promote_hope(6, "SNIPER") == 2  # base 3 - 1

    # Enemy debuff propagates onto StageProfile while preserving Ascension danger_level
    base_st = repo.load_stage("ro4_n_1_1", roguelike_grade=15)
    debuffed_st = apply_relic_debuffs_to_profile(base_st, agg)
    assert debuffed_st.enemies.max_atk < base_st.enemies.max_atk * 0.85
    assert debuffed_st.danger_level == base_st.danger_level


def test_roguelike_draft_copilot_recruit_promote_and_relic_impact(tmp_path: Path) -> None:
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.roguelike.roguelike_copilot import DraftSquadMember, RoguelikeDraftCopilot
    from src.ml.squad_transformer import SimplexModelManager

    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    # Isolate from committed records/simplex_transformer.pt so test is deterministic across retrains
    copilot = RoguelikeDraftCopilot(
        engine,
        repo,
        model_manager=SimplexModelManager(model_path=tmp_path / "simplex_prior.pt"),
    )

    # Pick well-known operators by name (사리아 = TANK 6★, 머틀 = PIONEER 4★, 실버애쉬 = WARRIOR 6★)
    by_name = {op.name: cid for cid, op in copilot._op_by_char.items()}
    saria_id = by_name.get("사리아")
    myrtle_id = by_name.get("머틀")
    sa_id = by_name.get("실버애쉬")
    assert saria_id is not None and myrtle_id is not None and sa_id is not None

    base_squad = [
        DraftSquadMember(char_id=saria_id, skill_slot=1, phase=1),
        DraftSquadMember(char_id=myrtle_id, skill_slot=1, phase=1),
        DraftSquadMember(char_id=sa_id, skill_slot=2, phase=1),
    ]

    # Run draft copilot on IS5 1st Boss (ro4_b_1) with Hope=6 and ALL ticket
    res_plain = copilot.recommend_draft_picks(
        topic_id="rogue_4",
        target_stage_ids=["ro4_b_1"],
        ticket_professions=["ALL"],
        current_squad=base_squad,
        hope=6,
        grade=0,
        relic_ids=[],
        top_k=15,
    )
    assert res_plain.picks
    assert all(p.hope_cost <= 6 for p in res_plain.picks)

    # With WARRIOR ticket and Hope=3, 실버애쉬 (E1 -> E2 unlocking S3 진은참, Hope=3) must rank as a PROMOTE pick
    res_guard = copilot.recommend_draft_picks(
        topic_id="rogue_4",
        target_stage_ids=["ro4_b_1"],
        ticket_professions=["WARRIOR"],
        current_squad=base_squad,
        hope=3,
        grade=0,
        top_k=15,
    )
    assert any(p.action == "PROMOTE" and p.char_id == sa_id and p.target_phase == 2 for p in res_guard.picks)
    assert all(p.profession == "WARRIOR" and p.hope_cost <= 3 for p in res_guard.picks)

    # Adding strong combat relics (예봉 분대 + 황금 술의 성배 @ 50 ingots + 대모의 증표) improves baseline clear probability
    res_buffed = copilot.recommend_draft_picks(
        topic_id="rogue_4",
        target_stage_ids=["ro4_b_1"],
        ticket_professions=["SNIPER"],
        current_squad=base_squad,
        hope=6,
        grade=0,
        relic_ids=["rogue_4_band_6", "rogue_4_band_10", "rogue_4_relic_legacy_61", "rogue_4_relic_legacy_146"],
        ingots=50,
        top_k=10,
    )
    assert res_buffed.baseline_clear_prob > res_plain.baseline_clear_prob
    # Direct-E2 squad buff (원거리 전술 분대) recruits 4~6★ Snipers directly at E2
    high_star_snipers = [p for p in res_buffed.picks if p.action == "RECRUIT" and p.rarity >= 4]
    assert high_star_snipers and all(p.target_phase == 2 for p in high_star_snipers)


def test_gui_roguelike_draft_dialog_headless_smoke() -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from src.legacy_qt.gui_roguelike_copilot import RoguelikeDraftDialog
    from src.operators.loadout import LoadoutSimilarityEngine

    app = QApplication.instance() or QApplication([])
    assert app is not None

    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    dlg = RoguelikeDraftDialog(
        repo,
        engine,
        initial_topic_id="rogue_4",
        initial_stage_id="ro4_n_1_1",
        initial_grade=5,
    )
    assert dlg.topic_combo.currentData() == "rogue_4"
    assert dlg.stage_combo.currentData() == "ro4_n_1_1"
    assert dlg.grade_spin.value() == 5

    res = dlg.run_recommendation()
    assert res is not None and len(res.picks) > 0
    assert dlg.result_table.rowCount() == len(res.picks)

    # Apply top pick to squad and verify Hope deduction + squad growth
    before_hope = dlg.hope_spin.value()
    top_cost = res.picks[0].hope_cost
    dlg._on_apply_selected_pick()
    assert len(dlg._squad) == 1
    assert dlg.hope_spin.value() == max(0, before_hope - top_cost)
    dlg.close()


def test_tile_like_gimmick_devices_parsed_and_rendered_graphically() -> None:
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtCore import QPointF
    from PyQt5.QtWidgets import QApplication

    from src.legacy_qt.gui_map_renderer import (
        DEFAULT_PITCH_DEG,
        _build_static_map_cache,
        classify_tile_gimmick_device,
        render_stage_thumbnail_image,
    )

    app = QApplication.instance() or QApplication([])
    assert app is not None

    # 1) Verify visual classification of tile-like devices vs mobile NPC traps
    assert classify_tile_gimmick_device("trap_011_ore") == "ALTAR"
    assert classify_tile_gimmick_device("trap_125_bonore") == "ALTAR"
    assert classify_tile_gimmick_device("trap_010_frosts") == "FROST"
    assert classify_tile_gimmick_device("trap_014_tower") == "GRAMOPHONE"
    assert classify_tile_gimmick_device("trap_007_ballis") == "TURRET"
    assert classify_tile_gimmick_device("trap_766_duelwal") == "BRIDGE"
    assert classify_tile_gimmick_device("trap_012_mine") == "MINE"
    assert classify_tile_gimmick_device("trap_020_roadblock") == "OBSTACLE"
    assert classify_tile_gimmick_device("trap_015_tree") == "FLORA"
    assert classify_tile_gimmick_device("trap_008_farm") == "TERMINAL"
    assert classify_tile_gimmick_device("trap_271_fowstn") == "HAZARD"
    assert classify_tile_gimmick_device("trap_024_npcsld") is None
    assert classify_tile_gimmick_device("trap_075_bgarmn") is None

    # 2) Verify StageMapLayout parses Originium Altars on H7-1 (`hard_07-01`) + official Korean trap catalog
    repo = StageRepository()
    trap_info = repo.get_trap_info()
    assert trap_info.get("trap_011_ore", ("", ""))[0] == "오리지늄 제단"
    assert trap_info.get("trap_014_tower", ("", ""))[0] == "L-44 '축음기'"

    lay = repo.load_stage_layout("hard_07-01")
    ores = [d for d in lay.devices if d.device_id == "trap_011_ore" and not d.hidden]
    assert len(ores) >= 2
    assert all(0 <= d.row < lay.rows and 0 <= d.col < lay.cols for d in ores)

    # 3) Verify rendering with devices actually paints visible 3D pixels on both thumbnail & live 3D canvas
    lay_plain = lay.model_copy(update={"devices": []})
    img_with = render_stage_thumbnail_image(lay, width=320, height=180)
    img_plain = render_stage_thumbnail_image(lay_plain, width=320, height=180)
    assert img_with != img_plain

    cache_with = _build_static_map_cache(
        640,
        360,
        lay,
        key=("with",),
        pitch_deg=DEFAULT_PITCH_DEG,
        zoom=1.0,
        pan=QPointF(0.0, 0.0),
        show_routes=False,
        show_coords=False,
        selected_rc=None,
        placed_markers={},
    )
    cache_plain = _build_static_map_cache(
        640,
        360,
        lay_plain,
        key=("plain",),
        pitch_deg=DEFAULT_PITCH_DEG,
        zoom=1.0,
        pan=QPointF(0.0, 0.0),
        show_routes=False,
        show_coords=False,
        selected_rc=None,
        placed_markers={},
    )
    assert cache_with.fg_pix.toImage() != cache_plain.fg_pix.toImage()
