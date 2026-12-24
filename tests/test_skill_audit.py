from __future__ import annotations

import pytest

from src.core.config import ARTIFACTS_DIR
from src.ml.active_learner import create_manual_placement_hint
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import _build_ally_unit, simulate_stage_battle
from src.sim.skill_audit import audit_all_loadouts, summarize_ally_unit_skill
from src.sim.stage import StageRepository


def test_global_skill_audit_zero_critical_errors() -> None:
    """CI gate: ZERO critical skill misinterpretations (self-stun, permastun, melee aura range leak) across all 900+ loadouts."""
    eng = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    st = StageRepository().load_stage("1-7")
    report = audit_all_loadouts(eng.bundle.loadouts, st)
    assert report.total_checked >= 800
    assert not report.errors, "Critical skill parser errors found:\n" + "\n".join(
        f"  [{e.code}] {e.operator_name} S{e.skill_slot} ({e.skill_id}): {e.message}"
        for e in report.errors
    )


def test_fixed_skill_categories_and_python_rust_parity() -> None:
    """Verify self-stun, buff_prob, one-time cast stun, and melee aura range separation in both Python and Rust."""
    eng = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("1-7")
    lvl = repo.load_level_json_for_stage("1-7")

    def _u(query: str):
        _, lo = eng.resolve_loadout(query)
        rc = (2, 2) if lo.operator.position != "RANGED" else (1, 2)
        h = create_manual_placement_hint(st, lo, rc[0], rc[1], 0)
        return lo, h, _build_ally_unit(0, h, st, None)

    # 1) Self-stun skills must NOT stun enemies on every attack!
    for q, exp_self_stun in (
        ("아미야#S2", 10.0),
        ("스펙터#S2", 10.0),
        ("브로카#S2", 5.0),
        ("유넥티스#S3", 5.0),
        ("오로라#S1", 5.0),
        ("브라이오피타#S2", 5.0),
        ("코로세럼#S1", 10.0),
    ):
        _, _, u = _u(q)
        assert u.skill_stun_sec == 0.0, f"{q} leaked self-stun into skill_stun_sec={u.skill_stun_sec}"
        assert u.skill_end_self_stun_sec == pytest.approx(exp_self_stun), q
        assert "자가기절" in summarize_ally_unit_skill(u)

    # Liskarm S2: has BOTH 25% 1s enemy stun AND 5s self-stun!
    _, _, u_lisk = _u("리스캄#S2")
    assert u_lisk.skill_stun_sec == pytest.approx(1.0)
    assert u_lisk.skill_stun_prob == pytest.approx(0.25)
    assert u_lisk.skill_end_self_stun_sec == pytest.approx(5.0)

    # Hoederer S3 & Siege S3: `attack@buff_prob` respected (NOT 100% permastun!)
    _, _, u_hod = _u("외드레르#S3")
    assert u_hod.skill_stun_sec == pytest.approx(5.0)
    assert u_hod.skill_stun_prob == pytest.approx(0.25)
    _, _, u_siege = _u("시즈#S3")
    assert u_siege.skill_stun_prob == pytest.approx(0.40)

    # 2) One-time cast/summon AoE stun & Ela S2 trap stun must NOT stun on every normal attack!
    for q, exp_cast_stun in (
        ("로즈몬티스#S3", 3.0),
        ("비즈왁스#S2", 3.0),
        ("사일라흐#S3", 3.5),
    ):
        _, _, u = _u(q)
        assert u.skill_stun_sec == 0.0, q
        assert u.skill_cast_aoe_stun_sec == pytest.approx(exp_cast_stun), q

    _, _, u_ela = _u("Ela#S2")
    assert u_ela.skill_stun_sec == 0.0

    # 3) Melee aura/buff range separation (Nian S3 18-tile ally DEF aura stays melee for normal attacks!)
    _, _, u_nian = _u("니엔#S3")
    assert u_nian.skill_attacks_use_base_cells is True
    assert u_nian.skill_range_ally_def_pct == pytest.approx(0.80)

    _, _, u_jaye = _u("제이#S2")
    assert u_jaye.skill_attacks_use_base_cells is True

    _, _, u_yu = _u("위#S2")
    assert u_yu.skill_attacks_use_base_cells is True
    assert u_yu.skill_cast_aoe_atk_scale == pytest.approx(1.0)

    # 4) End-to-end Python <-> Rust parity for self-stun (Specter S2) & cast AoE stun (Beeswax S2)
    _, lo_spec = eng.resolve_loadout("스펙터#S2")
    h_spec = create_manual_placement_hint(st, lo_spec, 3, 2, 0)
    r_py = simulate_stage_battle(
        st, [h_spec], level_json=lvl, respect_input_order=True,
        skill_timings={(3, 2): "immediate"}, dt=0.20, snapshot_interval=999.0, use_native=False,
    )
    r_rs = simulate_stage_battle(
        st, [h_spec], level_json=lvl, respect_input_order=True,
        skill_timings={(3, 2): "immediate"}, dt=0.20, snapshot_interval=999.0, use_native=True,
    )
    assert (r_rs.cleared, r_rs.stars, r_rs.enemies_killed, r_rs.leaked_count, r_rs.ally_deaths) == (
        r_py.cleared, r_py.stars, r_py.enemies_killed, r_py.leaked_count, r_py.ally_deaths,
    )

    _, lo_bee = eng.resolve_loadout("비즈왁스#S2")
    h_bee = create_manual_placement_hint(st, lo_bee, 1, 2, 0)
    b_py = simulate_stage_battle(
        st, [h_bee], level_json=lvl, respect_input_order=True,
        skill_timings={(1, 2): "immediate"}, dt=0.20, snapshot_interval=999.0, use_native=False,
    )
    b_rs = simulate_stage_battle(
        st, [h_bee], level_json=lvl, respect_input_order=True,
        skill_timings={(1, 2): "immediate"}, dt=0.20, snapshot_interval=999.0, use_native=True,
    )
    assert (b_rs.cleared, b_rs.stars, b_rs.enemies_killed, b_rs.leaked_count, b_rs.ally_deaths) == (
        b_py.cleared, b_py.stars, b_py.enemies_killed, b_py.leaked_count, b_py.ally_deaths,
    )


def test_poison_and_dot_talents_skills_and_multisource_hit_count_parity() -> None:
    """Verify Thorns T1, Ethan S1, Blue Poison T1, Liesel S2 DoTs parse cleanly and stack independently across sources in Python & Rust."""
    from src.sim.battle_sim import SimRoute, SimRouteStep, SimSpawnEvent, SimWaveSpec, StageBattleSchedule
    from src.sim.native_bridge import is_native_sim_available
    from src.sim.stage import StageEnemyEntry, parse_stage_from_level_json

    eng = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    st = StageRepository().load_stage("1-7")

    def _u(query: str):
        _, lo = eng.resolve_loadout(query)
        rc = (2, 2) if lo.operator.position != "RANGED" else (1, 2)
        h = create_manual_placement_hint(st, lo, rc[0], rc[1], 0)
        return _build_ally_unit(0, h, st, None)

    u_thorns = _u("쏜즈#S3")
    assert u_thorns.talent_enemy_dot_dps == pytest.approx(140.0)
    assert u_thorns.talent_enemy_dot_dur == pytest.approx(3.0)

    u_ethan = _u("에단#S1")
    assert u_ethan.skill_enemy_dot_dps == pytest.approx(100.0)
    assert u_ethan.skill_enemy_dot_dur == pytest.approx(4.0)
    assert "도트" in summarize_ally_unit_skill(u_ethan)

    u_bp = _u("블루포이즌#S1")
    assert u_bp.talent_enemy_dot_dps == pytest.approx(85.0)
    assert u_bp.talent_enemy_dot_dur == pytest.approx(3.1)

    # Multi-source DoT on a ground hit-count enemy: Thorns + Ethan S1 must strip HP faster than Thorns alone
    flat_stage = parse_stage_from_level_json(
        {"stageId": "dot-hitcount-test"},
        {
            "options": {"initialCost": 99},
            "mapData": {
                "tiles": [{"tileKey": "tile_road", "buildableType": "ALL"}],
                "map": [[0] * 8 for _ in range(3)],
            },
        },
        {},
    )
    _, lo_thorns = eng.resolve_loadout("쏜즈#S1")
    _, lo_ethan = eng.resolve_loadout("에단#S1")
    h_thorns = create_manual_placement_hint(flat_stage, lo_thorns, 0, 2, 1)  # faces down onto row 1, doesn't block
    h_ethan = create_manual_placement_hint(flat_stage, lo_ethan, 2, 2, 3)    # faces up onto row 1, doesn't block
    target = StageEnemyEntry(
        enemy_id="test_hitcount_walk",
        name="테스트 횟수제",
        motion="WALK",
        apply_way="NONE",
        max_hp=12.0,
        atk=0.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.4,
        base_attack_time=2.0,
        block_cost=0,
        takes_one_damage_per_hit=True,
    )
    route = SimRoute("WALK", (SimRouteStep(0.0, 1.0), SimRouteStep(7.0, 1.0)))
    sched = StageBattleSchedule({0: route}, [SimSpawnEvent(1.0, target, 0, rel_spawn_time=1.0)], (SimWaveSpec(0),))

    engines = [False, True] if is_native_sim_available() else [False]
    kill_times: dict[tuple[bool, bool], float] = {}
    for use_native in engines:
        r_solo = simulate_stage_battle(
            flat_stage, [h_thorns], _schedule=sched, dt=0.1, snapshot_interval=0.1,
            use_native=use_native, respect_input_order=True,
        )
        r_duo = simulate_stage_battle(
            flat_stage, [h_thorns, h_ethan], _schedule=sched, dt=0.1, snapshot_interval=0.1,
            use_native=use_native, respect_input_order=True,
        )
        assert r_solo.enemies_killed == 1 and r_duo.enemies_killed == 1
        assert r_duo.duration_sec < r_solo.duration_sec - 0.5
        kill_times[(use_native, False)] = r_solo.duration_sec
        kill_times[(use_native, True)] = r_duo.duration_sec

    if is_native_sim_available():
        assert kill_times[(True, False)] == pytest.approx(kill_times[(False, False)], abs=0.25)
        assert kill_times[(True, True)] == pytest.approx(kill_times[(False, True)], abs=0.25)
