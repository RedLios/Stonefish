# Test triage & baseline

## Current baseline (2026-12-14)

- **Full local environment (with `requirements.txt`: PyQt5 + OpenCV + Pillow)**: **190 passed / 0 failed** (`pytest -q`).
- **Headless CI environment (`requirements-data.txt` only — no PyQt5 / OpenCV / Pillow)**:
  - Core, simulation, ML, and REST API tests (`test_api_server.py`, `test_headless_imports.py`, etc.) run and pass without `PyQt5`, `cv2`, or `PIL`.
  - Vision/GUI-only test modules cleanly skip via `pytest.importorskip("PyQt5")` / `pytest.importorskip("cv2")`:
    - PyQt5 GUI tests (6 legacy Qt widget tests + `test_gui_renderer_reexports_geometry_helpers`)
    - OpenCV/vision tests (`test_battle_tracker.py`, `test_emulator_autoplay.py`, `test_live_monitor.py`, `test_ocr_backend.py`, `test_portrait_matcher.py`, `test_roster_scanner.py`, `test_battle_vision_imports_without_pyqt5`)
- **Frontend CI (`frontend-typecheck` job in `.github/workflows/tests.yml`)**: `npx tsc --noEmit` passes with 0 errors.
- **Model checkpoint isolation**: Integration tests that previously loaded live `records/simplex_transformer.pt` / `records/placement_transformer.pt` (`test_roguelike.py`, `test_emulator_autoplay.py`) now use `tmp_path`-isolated checkpoints so retraining committed models never introduces nondeterministic test failures.

---

## Historical triage log (initial headless-core cleanup)

Baseline before initial triage: 19 failed / 47 passed / 1 skipped (no PyQt5, partial `data/` cache).
Every failure fell into one of two causes:

1. The test constructed Qt widgets without PyQt5 installed (`requirements-data.txt` omits PyQt5 by design). These tests guard with `pytest.importorskip("PyQt5")`.
2. The local `data/kr/gamedata` cache was partial. Running `python -m src.main sync` fetches the pinned commit tables; CI runs the same `sync` step before `pytest`.

| test | class | cause | status |
|---|---|---|---|
| test_combat_talents_sim.py::test_wisadel_s3_six_ammo_and_skill_gauge_telemetry | environment | missing character/skill tables in data cache | resolved by `sync` |
| test_data_integrity.py::...::test_exact_attack_and_skill_range_projection_and_placement_alignment | environment | missing range/character tables | resolved by `sync` |
| test_data_integrity.py::...::test_summon_trap_and_tactician_token_placement_with_deploy_limit | environment | missing character tables | resolved by `sync` |
| test_data_integrity.py::...::test_battle_simulator_real_stage_clear_and_leak_detection | environment | missing character/skill tables | resolved by `sync` |
| test_data_integrity.py::...::test_battle_simulator_summons_traps_and_boss_phase_revive | environment | missing character/skill tables | resolved by `sync` |
| test_manual_and_custom_placement.py::test_manual_placement_validation_and_exact_ranges | environment | missing range table | resolved by `sync` |
| test_predefined_and_sim_optimizer.py::test_predefined_stage_sim_optimizer_achieves_3_star_clear_on_1_2_and_tr_s_1 | environment | missing tables, sim cannot clear | resolved by `sync` |
| test_predefined_and_sim_optimizer.py::test_post_clear_alternative_search_and_clear_speed_bonus | environment | missing tables | resolved by `sync` |
| test_predefined_and_sim_optimizer.py::test_tr15_tactical_retreat_and_skill_timing_achieves_3_star_clear | environment | missing tables | resolved by `sync` |
| test_predefined_and_sim_optimizer.py::test_phase2_redeploy_relocation_and_charger_dp_authenticity | environment | missing tables | resolved by `sync` |
| test_predefined_and_sim_optimizer.py::test_blocking_hitbox_offset_prevents_out_of_range_allies_from_hitting | environment | missing tables | resolved by `sync` |
| test_predefined_and_sim_optimizer.py::test_predefined_exact_e0_level_trust_zero_and_skill_level_1_specs | environment | missing tables | resolved by `sync` |
| test_predefined_and_sim_optimizer.py::test_per_operator_redeploy_cooldowns_talents_and_hud_countdown | environment | missing tables | resolved by `sync` |
| test_contributor_clear_store.py::test_ai_panel_contributor_trust_and_quarantine_ui | GUI-skipped | `PyQt5` widget | skipped without PyQt5 |
| test_danger_zone.py::test_ca5_danger_zone_headless_qt_render_smoke | GUI-skipped | `PyQt5` import (headless logic split out) | skipped without PyQt5 |
| test_manual_and_custom_placement.py::test_ai_panel_clean_entry_manual_place_and_custom_recommend | GUI-skipped | `MapAiCoachPanel` widget | skipped without PyQt5 |
| test_manual_and_custom_placement.py::test_drag_and_drop_direction_aiming_and_squad_dock | GUI-skipped | `MapAiCoachPanel` / `SquadDeploymentDock` | skipped without PyQt5 |
| test_predefined_and_sim_optimizer.py::test_predefined_stage_ui_autoloads_fixed_squad_and_opt_button | GUI-skipped | `MapAiCoachPanel` widget | skipped without PyQt5 |
| test_record_audit_and_edit.py::test_ai_panel_record_filter_audit_flip_and_delete | GUI-skipped | `MapAiCoachPanel` widget | skipped without PyQt5 |
