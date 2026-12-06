# Test triage

Baseline before triage: 19 failed / 47 passed / 1 skipped (no PyQt5, partial `data/` cache).
Every failure fell into one of two causes, so no source or test logic was changed:

1. The test constructs Qt widgets and PyQt5 is not installed (and is not in `requirements-data.txt`, by design).
   These tests now call `pytest.importorskip("PyQt5")` as their first statement.
2. The local `data/kr/gamedata` cache was partial (only a few level files plus `stage_table`, `enemy_database`,
   `enemy_handbook_table`). `character_table`, `skill_table`, `range_table`, `battle_equip_table`,
   `uniequip_table` and `zone_table` were missing, so simulation/placement tests failed with assertions
   such as `assert 0 == 3` stars or `assert (2, 5) in ((1, 5),)`. Running `python -m src.main sync`
   (pinned lock commit, nothing committed; `data/` is gitignored) fetches them and all of these pass
   with no code change. CI runs the same `sync` step before pytest.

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
| test_contributor_clear_store.py::test_ai_panel_contributor_trust_and_quarantine_ui | GUI-skipped | `from PyQt5.QtWidgets import QApplication` (test_contributor_clear_store.py:214) | skipped without PyQt5 |
| test_danger_zone.py::test_ca5_danger_zone_headless_qt_render_smoke (split out of test_ca5_static_wait_zones_and_dynamic_per_frame_danger_zones) | GUI-skipped | PyQt5 import (test_danger_zone.py:132); the CA-5 danger-map/per-frame logic stays in the original test, which now runs headless | skipped without PyQt5 |
| test_manual_and_custom_placement.py::test_ai_panel_clean_entry_manual_place_and_custom_recommend | GUI-skipped | MapAiCoachPanel widget | skipped without PyQt5 |
| test_manual_and_custom_placement.py::test_drag_and_drop_direction_aiming_and_squad_dock | GUI-skipped | MapAiCoachPanel / SquadDeploymentDock widgets | skipped without PyQt5 |
| test_predefined_and_sim_optimizer.py::test_predefined_stage_ui_autoloads_fixed_squad_and_opt_button | GUI-skipped | MapAiCoachPanel widget | skipped without PyQt5 |
| test_record_audit_and_edit.py::test_ai_panel_record_filter_audit_flip_and_delete | GUI-skipped | MapAiCoachPanel widget; filter/flip/delete logic lives in panel methods (`_flip_selected_record_outcome`, `_delete_selected_record`), so it cannot be split out; store-level audit is covered by test_clear_record_store_get_update_and_counterexample_audit | skipped without PyQt5 |

No real bugs or outdated tests were found, so there are no code fixes.

**Summary as of fix/test-triage: 61 passed / 0 failed / 7 skipped (6 GUI-skipped by this triage + 1 skip from tests/test_headless_imports.py, added in this work; the CA-5 test was split so its logic runs headless), with gamedata synced.**

**Summary at HEAD of feat/model-cli: 101 passed / 0 failed / 7 skipped** (`python -m pytest -q -p no:cacheprovider`, gamedata synced).
The 7 skips are unchanged: the 6 GUI tests above plus `tests/test_headless_imports.py` (`pytest.importorskip("PyQt5")` at line 26,
the test that verifies the core imports without PyQt5; it was added in this work, not pre-existing).
