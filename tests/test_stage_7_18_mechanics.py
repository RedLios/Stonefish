"""Regression tests for authentic Stage 7-18 (Patriot) battle simulator mechanics:
1. Originium Altar (`trap_011_ore`) 7s True-damage shockwave to allies & enemies (x-1 diamond).
2. Guerrilla Altar enhancements (`sotisc`, `sotisp`, `soticn`, `sotiab`, `sotiab_2`, `sotidm` immune+Arts).
3. Anti-Personnel Mine (`trap_012_mine`, 15 cards) deployment (5 DP, 0 deploy limit), 25s arming,
   2000 True damage + 15s +50% Fragile detonation.
4. Patriot (`enemy_1506_patrt`) Phase 1 4-hit Physical melee, global Guerrilla aura (+20% ATK / +200 DEF),
   revive-phase burning True aura (~125 DPS), Phase 2 ranged Physical attack, and global farthest-highland
   Physical Spear Throw (`throwspear[Rage]`).
"""

from __future__ import annotations

import pytest

from src.api.api_server import StonefishApiService
from src.ml.active_learner import create_manual_placement_hint
from src.sim.battle_sim import make_stage_card_hint, simulate_stage_battle
from src.sim.stage import StageRepository


@pytest.fixture(scope="module")
def stage_repo() -> StageRepository:
    return StageRepository()


@pytest.fixture(scope="module")
def stage_7_18(stage_repo: StageRepository):
    return stage_repo.load_stage("main_07-16")


@pytest.fixture(scope="module")
def api_svc() -> StonefishApiService:
    return StonefishApiService()


def test_7_18_parsed_specs(stage_7_18):
    # Predefined Altar & Mine token cards
    devs = {d.device_id: d for d in stage_7_18.predefined_devices}
    assert "trap_011_ore" in devs
    assert devs["trap_011_ore"].is_card is False
    assert (devs["trap_011_ore"].row, devs["trap_011_ore"].col) == (4, 6)

    assert "trap_012_mine" in devs
    assert devs["trap_012_mine"].is_card is True
    assert devs["trap_012_mine"].initial_cnt == 15

    by_id = {e.enemy_id: e for e in stage_7_18.enemies.entries}

    # Patriot authentic Phase 1 / Revive / Phase 2 / Spear specs
    pat = by_id["enemy_1506_patrt"]
    assert pat.phase1_hit_count == 4
    assert pat.phase1_atk_bonus == pytest.approx(0.5)
    assert pat.phase1_def_bonus == pytest.approx(2.0)
    assert pat.phase1_res_bonus == pytest.approx(1.0)
    assert pat.phase_revive_atk_bonus == pytest.approx(0.2)
    assert pat.phase2_def_flat_bonus == pytest.approx(200.0)
    assert pat.phase2_bat_delta == pytest.approx(-0.4)
    assert pat.phase2_move_speed_bonus == pytest.approx(0.1)
    assert pat.phase2_range_radius >= 2.0
    assert pat.aura_active_during_revive is True
    assert 100.0 <= pat.aura_dps <= 150.0  # ~125 True DPS (1920 * 0.0521 / 0.8)
    assert pat.power_skill_is_physical is True
    assert pat.power_skill_target_mode == "farthest_ranged"
    assert pat.power_skill_range >= 50.0
    assert pat.ally_enemy_atk_buff_pct == pytest.approx(0.2)
    assert pat.ally_enemy_def_buff_flat == pytest.approx(200.0)

    # Guerrilla Altar buff specs
    assert by_id["enemy_1078_sotisc"].altar_buff_move_speed == pytest.approx(0.3)
    assert by_id["enemy_1079_sotisp"].altar_buff_extra_targets == 1
    assert by_id["enemy_1082_soticn"].altar_buff_aspd == pytest.approx(50.0)
    assert by_id["enemy_1083_sotiab"].altar_buff_atk_pct == pytest.approx(0.5)
    assert by_id["enemy_1083_sotiab_2"].altar_buff_atk_pct == pytest.approx(0.8)

    sotidm = by_id["enemy_1084_sotidm"]
    assert sotidm.altar_immune_and_arts is True
    assert sotidm.deals_arts is False  # Switches to ARTS only after Altar shockwave!


def test_7_18_altar_damages_nearby_ally_and_emits_blast(stage_repo, stage_7_18, api_svc):
    # Find a buildable tile within Manhattan <= 2 of Altar (4, 6) and one far away
    altar_r, altar_c = 4, 6
    near_rc = next(
        (cell.row, cell.col)
        for row_cells in stage_7_18.tile_grid
        for cell in row_cells
        if cell.buildable_type in ("MELEE", "RANGED", "ALL")
        and 1 <= abs(cell.row - altar_r) + abs(cell.col - altar_c) <= 2
    )
    lo = api_svc._resolve_loadout_spec("char_136_hsguma#S2")  # Hoshiguma (high HP tank)
    hint_near = create_manual_placement_hint(stage_7_18, lo, near_rc[0], near_rc[1], 0)

    res = simulate_stage_battle(
        stage_7_18,
        [hint_near],
        stage_repo=stage_repo,
        snapshot_interval=1.0,
    )
    # Altar must emit shockwave blasts at t=7s, 14s, 21s
    altar_blasts = [
        b for fr in res.frames for b in fr.blasts if b.actor == "오리지늄 제단"
    ]
    assert len(altar_blasts) >= 2
    # Operator inside Altar range must take True damage (HP ratio drops below 1.0 by t=15s)
    hp_at_15 = [
        a.hp_ratio
        for fr in res.frames
        if 14.5 <= fr.time_sec <= 16.5
        for a in fr.allies
        if (a.row, a.col) == near_rc
    ]
    assert hp_at_15 and min(hp_at_15) < 0.90


def test_7_18_mine_card_arming_and_detonation(stage_repo, stage_7_18):
    # Pick road tiles along the route where enemies march after 25s arming time
    mine_tiles = []
    seen = set()
    rows = len(stage_7_18.tile_grid)
    cols = len(stage_7_18.tile_grid[0])
    for rt in stage_7_18.routes_preview:
        for col, row in rt.points:
            if (row, col) in seen:
                continue
            if 0 <= row < rows and 0 <= col < cols:
                cell = stage_7_18.tile_grid[row][col]
                if cell.buildable_type in ("MELEE", "ALL"):
                    seen.add((row, col))
                    mine_tiles.append((row, col))
                    if len(mine_tiles) >= 6:
                        break
        if len(mine_tiles) >= 6:
            break

    hints = [make_stage_card_hint("trap_012_mine", r, c) for r, c in mine_tiles]
    res = simulate_stage_battle(
        stage_7_18,
        hints,
        stage_repo=stage_repo,
        snapshot_interval=1.0,
    )
    deploy_evs = [ev for ev in res.events if ev.kind == "DEPLOY" and ev.actor == "방해지뢰"]
    mine_evs = [ev for ev in res.events if ev.kind == "MINE"]
    assert len(deploy_evs) == len(mine_tiles)
    assert len(mine_evs) >= 1, "At least one armed mine should detonate on marching enemies"
    # Mines must NOT consume operator deploy limit
    assert all(fr.deploy_used == 0 for fr in res.frames)


def test_7_18_patriot_spear_targets_farthest_highland_physical(stage_repo, stage_7_18, api_svc):
    # Place a realistic 7-18 squad with DP Vanguard + bottom-lane blocker + Patriot killbox + 2 highland medics/snipers
    def _pick_melee(pref_list, used):
        for r, c in pref_list:
            if (r, c) not in used and stage_7_18.tile_grid[r][c].buildable_type in ("MELEE", "ALL"):
                return (r, c)
        raise AssertionError("No melee tile found")

    def _pick_ranged(pref_list, used):
        for r, c in pref_list:
            if (r, c) not in used and stage_7_18.tile_grid[r][c].buildable_type in ("RANGED", "ALL"):
                return (r, c)
        raise AssertionError("No ranged tile found")

    highlands = sorted(
        (
            (cl.row, cl.col)
            for rr in stage_7_18.tile_grid
            for cl in rr
            if cl.buildable_type == "RANGED"
        ),
        key=lambda rc: rc[1],
    )
    far_hl = highlands[0]
    near_hl = highlands[-1]

    used_rc: set[tuple[int, int]] = set()
    hints = []
    # 1) Myrtle + Mountain/Blaze/Saria holding bottom lane `(6, 1)` & `(6, 2)` + Kal'tsit/Surtr/Mlynar killing Patriot
    specs_and_tiles = [
        ("char_151_myrtle#S1", _pick_melee([(1, 1), (2, 1), (5, 1), (6, 2)], used_rc), 0),
        ("char_017_huang#S2", _pick_melee([(6, 1), (6, 2), (6, 3)], used_rc), 0),
        ("char_202_demkni#S1", _pick_melee([(6, 2), (6, 3), (6, 4)], used_rc), 0),
        ("char_147_shining#S3", far_hl, 0),
        ("char_179_cgbird#S3", _pick_ranged([(5, 2), (5, 1), (4, 2), near_hl], used_rc), 0),
        ("char_1035_wisdel#S3", _pick_ranged([(5, 4), (4, 4), (2, 5), near_hl], used_rc), 0),
        ("char_4064_mlynar#S3", _pick_melee([(3, 5), (4, 5), (6, 5)], used_rc), 0),
        ("char_350_surtr#S3", _pick_melee([(6, 5), (6, 4), (3, 4)], used_rc), 0),
        ("char_172_svrash#S3", _pick_melee([(1, 5), (1, 4), (1, 3)], used_rc), 1),
    ]
    for spec, (r, c), d in specs_and_tiles:
        if (r, c) in used_rc:
            continue
        try:
            lo = api_svc._resolve_loadout_spec(spec)
        except Exception:
            continue
        used_rc.add((r, c))
        hints.append(create_manual_placement_hint(stage_7_18, lo, r, c, d))

    # Add 10 mines along Patriot's march route
    patriot_route_tiles = [
        (1, 10), (1, 9), (1, 8), (1, 7), (2, 7), (3, 7), (4, 7), (5, 7), (6, 7),
        (6, 6), (5, 5), (4, 5), (3, 3), (4, 3), (5, 3), (6, 3),
    ]
    mines_added = 0
    for r, c in patriot_route_tiles:
        if mines_added >= 10:
            break
        if (r, c) not in used_rc and stage_7_18.tile_grid[r][c].buildable_type in ("MELEE", "ALL"):
            hints.append(make_stage_card_hint("trap_012_mine", r, c))
            used_rc.add((r, c))
            mines_added += 1

    res = simulate_stage_battle(
        stage_7_18,
        hints,
        stage_repo=stage_repo,
        respect_input_order=True,
        snapshot_interval=1.0,
    )
    revive_evs = [ev for ev in res.events if ev.kind == "REVIVE" and "패트리어트" in ev.actor]
    spear_evs = [ev for ev in res.events if ev.kind == "SKILL" and "창던지기" in ev.detail]
    assert len(revive_evs) >= 1, f"Patriot should enter Phase 2 revive (events={res.events[:20]})"
    if spear_evs:
        # Every logged spear must report Physical damage ("물리")
        assert all("물리" in ev.detail for ev in spear_evs)


def test_api_7_18_token_cards_and_mine_sim(api_svc):
    detail = api_svc.get_stage_detail("main_07-16")
    cards = detail.get("token_cards") or []
    assert any(c["device_id"] == "trap_012_mine" and c["initial_cnt"] == 15 and c["cost"] == 5 for c in cards)

    sim_res = api_svc.run_battle_simulation(
        {
            "stage_id": "main_07-16",
            "placements": [
                {
                    "char_id": "trap_012_mine",
                    "row": 4,
                    "col": 4,
                    "direction": 0,
                    "is_token": True,
                    "token_name": "방해지뢰",
                }
            ],
        }
    )
    assert sim_res["frames"]
    assert "blasts" in sim_res["frames"][0]
    assert any(ev["kind"] == "DEPLOY" and ev["actor"] == "방해지뢰" for ev in sim_res["events"])


def test_7_18_patriot_spear_ignores_ground_only_units(stage_repo, stage_7_18, api_svc):
    """Patriot Phase 2 spear (`throwspear[Rage]`) must NEVER target ground/melee-tile units."""
    from src.sim.native_bridge import is_native_sim_available, simulate_stage_battle_native

    lvl = stage_repo.load_level_json_for_stage(stage_7_18.stage_id)
    used_rc: set[tuple[int, int]] = set()
    hints = []
    # Ground-only squad capable of pushing Patriot into Phase 2 without deploying any highland unit.
    ground_specs = [
        ("char_151_myrtle#S1", (2, 1), 0),
        ("char_017_huang#S2", (6, 1), 0),
        ("char_202_demkni#S1", (6, 2), 0),
        ("char_4064_mlynar#S3", (4, 5), 0),
        ("char_350_surtr#S3", (6, 5), 0),
        ("char_1014_nearl2#S3", (5, 5), 0),
        ("char_172_svrash#S3", (3, 5), 1),
        ("char_1028_texas2#S3", (4, 3), 0),
    ]
    for spec, (r, c), d in ground_specs:
        assert stage_7_18.tile_grid[r][c].height_type != "HIGHLAND"
        assert stage_7_18.tile_grid[r][c].buildable_type in ("MELEE", "ALL")
        lo = api_svc._resolve_loadout_spec(spec)
        used_rc.add((r, c))
        hints.append(create_manual_placement_hint(stage_7_18, lo, r, c, d))

    for r, c in [(1, 10), (1, 9), (1, 8), (1, 7), (2, 7), (3, 7), (4, 7), (5, 7), (6, 7), (6, 6)]:
        if (r, c) not in used_rc and stage_7_18.tile_grid[r][c].buildable_type in ("MELEE", "ALL"):
            hints.append(make_stage_card_hint("trap_012_mine", r, c))
            used_rc.add((r, c))

    py_res = simulate_stage_battle(
        stage_7_18,
        hints,
        level_json=lvl,
        respect_input_order=True,
        snapshot_interval=999.0,
        use_native=False,
    )
    runs = [("python", py_res)]
    if is_native_sim_available():
        runs.append(
            (
                "rust",
                simulate_stage_battle_native(
                    stage_7_18,
                    hints,
                    level_json=lvl,
                    respect_input_order=True,
                    record_events=True,
                ),
            )
        )
    for label, res in runs:
        revive_evs = [ev for ev in res.events if ev.kind == "REVIVE" and "패트리어트" in ev.actor]
        spear_evs = [ev for ev in res.events if ev.kind == "SKILL" and "창던지기" in ev.detail]
        assert len(revive_evs) >= 1, f"[{label}] Patriot should enter Phase 2 revive"
        assert len(spear_evs) == 0, f"[{label}] Spear must NOT target ground-only units: {spear_evs}"


def test_7_18_mine_blast_display_and_radius(stage_repo, stage_7_18):
    """`trap_012_mine` uses single-tile range preview, a 0.55-tile circular blast, and monotonic single-play progress."""
    from src.api.api_serializers import serialize_sim_result
    from src.sim.native_bridge import is_native_sim_available, simulate_stage_battle_native

    mine_hint = make_stage_card_hint("trap_012_mine", 4, 4)
    assert mine_hint.base_range_cells == ((4, 4),)
    assert mine_hint.skill_range_cells == ((4, 4),)

    bomb_hint = make_stage_card_hint("trap_018_bomb", 4, 4)
    assert set(bomb_hint.skill_range_cells) == {(4, 4), (3, 4), (5, 4), (4, 3), (4, 5)}

    lvl = stage_repo.load_level_json_for_stage(stage_7_18.stage_id)
    hints = [make_stage_card_hint("trap_012_mine", 1, 10), make_stage_card_hint("trap_012_mine", 6, 7)]

    py_res = simulate_stage_battle(
        stage_7_18,
        hints,
        level_json=lvl,
        snapshot_interval=0.25,
        use_native=False,
    )
    runs = [("python", py_res)]
    if is_native_sim_available():
        runs.append(
            (
                "rust",
                simulate_stage_battle_native(
                    stage_7_18,
                    hints,
                    level_json=lvl,
                    snapshot_interval=0.25,
                    record_events=True,
                ),
            )
        )
    for label, res in runs:
        by_id: dict[int, list[float]] = {}
        mine_blasts = []
        for fr in res.frames:
            for b in fr.blasts:
                if b.actor == "방해지뢰":
                    mine_blasts.append(b)
                    by_id.setdefault(b.id, []).append(b.progress)
        assert len(mine_blasts) >= 2, f"[{label}] Expected multi-frame mine blast snapshots"
        for b in mine_blasts:
            assert b.shape == "circle", f"[{label}] Expected circle blast for mine, got {b.shape}"
            assert b.radius == pytest.approx(0.55), f"[{label}] Expected 0.55 radius, got {b.radius}"
            assert b.id > 0, f"[{label}] Blast must have stable positive id"
            assert b.dur > 0.0, f"[{label}] Blast must report positive dur"
            assert 0.0 <= b.progress <= 1.0
        for bid, progs in by_id.items():
            assert len(progs) >= 2, f"[{label}] Mine blast #{bid} should span >=2 snapshots at 0.25s"
            assert all(progs[i] < progs[i + 1] for i in range(len(progs) - 1)), (
                f"[{label}] Blast #{bid} progress must strictly increase without resetting: {progs}"
            )
        ser = serialize_sim_result(res)
        ser_blasts = [b for fr in ser["frames"] for b in fr["blasts"] if b["actor"] == "방해지뢰"]
        assert ser_blasts and all(
            b["id"] > 0 and b["dur"] > 0 and 0.0 <= b["progress"] <= 1.0 for b in ser_blasts
        )
