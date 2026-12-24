"""Combat simulation fidelity tests for operator talents, sub-profession traits, SP types, shields, and barriers."""

from __future__ import annotations

from src.ml.active_learner import create_manual_placement_hint
from src.sim.battle_sim import _build_ally_unit, simulate_stage_battle
from src.core.config import ARTIFACTS_DIR
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def test_talent_trait_skill_extraction_across_archetypes() -> None:
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("1-7")
    melee_cell = next(c for row in stage.tile_grid for c in row if c.buildable_type == "MELEE")
    ranged_cell = next(c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED")

    # 1) Mudrock (Juggernaut): periodic shield + break self-heal + Sarkaz DR + defensive SP S2 + unhealable
    _, lo_mud = engine.resolve_loadout("머드락", skill_slot=2)
    h_mud = create_manual_placement_hint(stage, lo_mud, melee_cell.row, melee_cell.col, 0)
    u_mud = _build_ally_unit(0, h_mud, stage, None)
    assert u_mud.cannot_be_healed_by_allies is True
    assert u_mud.shield_init_stacks == 1
    assert u_mud.shield_max_stacks == 3
    assert u_mud.shield_interval == 9.0
    assert u_mud.shield_break_heal_ratio >= 0.20
    assert u_mud.race_dmg_reduction >= 0.30
    assert u_mud.race_dmg_reduction_tag == "살카즈"
    assert u_mud.sp_type == "INCREASE_WHEN_TAKEN_DAMAGE"
    assert abs(u_mud.skill_cast_heal_ratio - 0.06) < 1e-4

    # 2) Penance (Juggernaut): deploy barrier + kill barrier + Arts thorns + unhealable
    _, lo_pen = engine.resolve_loadout("페넌스", skill_slot=3)
    h_pen = create_manual_placement_hint(stage, lo_pen, melee_cell.row, melee_cell.col, 0)
    u_pen = _build_ally_unit(1, h_pen, stage, None)
    assert u_pen.cannot_be_healed_by_allies is True
    assert u_pen.barrier_on_deploy_ratio >= 0.50
    assert u_pen.barrier_on_kill_ratio >= 0.10
    assert u_pen.barrier_thorns_atk_scale >= 0.50

    # 3) Hellagur (Musha) & La Pluma (Reaper): unhealable + flat lifesteal + berserk/kill ASPD
    _, lo_hel = engine.resolve_loadout("헬라그", skill_slot=2)
    u_hel = _build_ally_unit(
        2, create_manual_placement_hint(stage, lo_hel, melee_cell.row, melee_cell.col, 0), stage, None
    )
    assert u_hel.cannot_be_healed_by_allies is True
    assert u_hel.lifesteal_flat_per_hit >= 60.0
    assert u_hel.berserk_max_aspd >= 90.0
    assert u_hel.unblocked_regen_hps >= 60.0

    _, lo_lap = engine.resolve_loadout("라 플루마", skill_slot=2)
    u_lap = _build_ally_unit(
        3, create_manual_placement_hint(stage, lo_lap, melee_cell.row, melee_cell.col, 0), stage, None
    )
    assert u_lap.cannot_be_healed_by_allies is True
    assert u_lap.lifesteal_flat_per_hit >= 45.0
    assert u_lap.on_kill_aspd_step >= 3.0
    assert u_lap.on_kill_aspd_max_stacks >= 10

    # 4) Surtr S3: RES ignore + lethal undying + HP bonus
    _, lo_sur = engine.resolve_loadout("수르트", skill_slot=3)
    u_sur = _build_ally_unit(
        4, create_manual_placement_hint(stage, lo_sur, melee_cell.row, melee_cell.col, 0), stage, None
    )
    assert u_sur.talent_res_ignore_flat >= 20.0
    assert u_sur.talent_undying_duration >= 8.0
    assert u_sur.skill_hp_bonus >= 4000.0

    # 5) Mountain S2: crit + dodge + infinite max-HP% regen
    _, lo_mnt = engine.resolve_loadout("마운틴", skill_slot=2)
    u_mnt = _build_ally_unit(
        5, create_manual_placement_hint(stage, lo_mnt, melee_cell.row, melee_cell.col, 0), stage, None
    )
    assert u_mnt.talent_crit_mult > 1.05
    assert u_mnt.dodge_prob >= 0.10
    assert u_mnt.skill_regen_hps > 100.0

    # 6) Ptilopsis SP aura & Myrtle stops_attacking / 0-block during skill
    _, lo_pti = engine.resolve_loadout("프틸롭시스", skill_slot=2)
    u_pti = _build_ally_unit(
        6, create_manual_placement_hint(stage, lo_pti, ranged_cell.row, ranged_cell.col, 0), stage, None
    )
    assert u_pti.sp_aura_bonus >= 0.25

    _, lo_myr = engine.resolve_loadout("머틀", skill_slot=1)
    u_myr = _build_ally_unit(
        7, create_manual_placement_hint(stage, lo_myr, melee_cell.row, melee_cell.col, 0), stage, None
    )
    assert u_myr.skill_stops_attacking is True
    assert u_myr.active_block == 0


def test_mudrock_and_penance_live_simulation_shields_and_barriers() -> None:
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("1-7")
    lvl = repo.load_level_json_for_stage("1-7")

    # Find a melee choke tile near the goal on 1-7
    from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements

    def _solo_choke(lo):
        m = RecommendedSquadMember(
            loadout=lo,
            phase=lo.operator.max_phase,
            level=lo.operator.max_level,
            spec_cost=10.0,
            primary_gate_idx=0,
            primary_gate_name="탱킹",
            synergy_scale=1.0,
            role_tag="탱커",
        )
        return recommend_tile_placements(stage, [m], use_transformer=False)

    # Mudrock S2 solo on 1-7: shields stack up and sustain her without any Medic
    _, lo_mud = engine.resolve_loadout("머드락", skill_slot=2)
    res_mud = simulate_stage_battle(stage, _solo_choke(lo_mud), level_json=lvl, respect_input_order=True)
    assert res_mud.cleared is True
    assert any(
        any(a.shield_stacks >= 1 for a in fr.allies)
        for fr in res_mud.frames
    )

    # Penance S3 solo on 1-7: deploys with absorb barrier and clears
    _, lo_pen = engine.resolve_loadout("페넌스", skill_slot=3)
    res_pen = simulate_stage_battle(stage, _solo_choke(lo_pen), level_json=lvl, respect_input_order=True)
    assert res_pen.cleared is True
    assert any(
        any(a.barrier_ratio > 0.0 for a in fr.allies)
        for fr in res_pen.frames
    )


def test_wisadel_s3_six_ammo_and_skill_gauge_telemetry() -> None:
    from src.ml.active_learner import ActiveLearningController

    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    ctrl = ActiveLearningController(engine, repo)
    stage = repo.load_stage("1-7")
    lvl = repo.load_level_json_for_stage("1-7")

    _, lo_wis = engine.resolve_loadout("위셔델", skill_slot=3)
    ranged_cell = next(c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED")
    u_wis = _build_ally_unit(
        0, create_manual_placement_hint(stage, lo_wis, ranged_cell.row, ranged_cell.col, 0), stage, None
    )
    assert u_wis.is_ammo_skill is True
    assert u_wis.ammo_max == 6
    assert u_wis.duration == 0.0
    assert u_wis.is_infinite is False

    # Simulate Wis'adel S3 on 1-7 and verify SP gauge charges, loads 6 rounds, and decrements ammo on shots
    rec_wis = ctrl.recommend_placements_for_loadouts(stage, [lo_wis])
    res_wis = simulate_stage_battle(stage, rec_wis.placements, level_json=lvl, respect_input_order=True)
    wis_snaps = [
        a for fr in res_wis.frames for a in fr.allies if (not a.is_token) and "위셔델" in a.label
    ]
    assert wis_snaps
    assert any(a.has_skill and a.sp_ratio > 0.0 for a in wis_snaps)
    ammo_vals = [a.ammo_left for a in wis_snaps if a.ammo_left > 0]
    assert ammo_vals, "Wis'adel S3 should load ammo during combat"
    # First shot may fire in the same tick S3 activates before the next 0.6s frame snapshot (6 -> 5).
    assert 5 <= max(ammo_vals) <= 6
    assert any(a.ammo_max == 6 and a.skill_active for a in wis_snaps if a.ammo_left > 0)
    # Ammo must decrement as shots are fired
    assert min(ammo_vals) < max(ammo_vals)


def test_boss_phase2_revive_duration_and_authentic_move_speed() -> None:
    repo = StageRepository()
    st410 = repo.load_stage("4-10")
    frstar = next(e for e in st410.enemies.entries if e.enemy_id == "enemy_1505_frstar")
    assert frstar.has_phase_revive is True
    assert frstar.phase_revive_duration == 5.0
    assert frstar.phase_revive_atk_bonus == 0.5

    st718 = repo.load_stage("7-18")
    patrt = next(e for e in st718.enemies.entries if e.enemy_id == "enemy_1506_patrt")
    assert patrt.has_phase_revive is True
    assert patrt.phase_revive_duration == 15.0

    # Verify authentic 0.5x tiles/sec moveSpeed scaling on 1-7 (empty squad, pure walk timing)
    st17 = repo.load_stage("1-7")
    lvl17 = repo.load_level_json_for_stage("1-7")
    res_walk = simulate_stage_battle(st17, [], level_json=lvl17)
    # First enemy on 1-7 must take > 10s to leak (at 0.5 tiles/sec, not 1.0 tiles/sec)
    first_leak = next(ev for ev in res_walk.events if ev.kind == "LEAK")
    assert first_leak.time_sec >= 14.0


def test_extended_enemy_traits_parsing_and_crownslayer_blink() -> None:
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()

    # 1) Crownslayer on 4-4 has blink_dist=1.5 & blink_cooldown=15.0
    st44 = repo.load_stage("4-4")
    cs = next(e for e in st44.enemies.entries if e.enemy_id == "enemy_1502_crowns")
    assert cs.blink_dist >= 1.5
    assert cs.blink_cooldown >= 10.0

    # 2) 7-18 Patriot / Guerrilla Shieldguard taunt & traits
    st718 = repo.load_stage("7-18")
    taunters = [e for e in st718.enemies.entries if e.taunt_level > 0]
    assert len(taunters) >= 1

    # 3) On 4-4, place Saria directly on Crownslayer's route (with high LP so early lanes don't end sim before 75s) -> BLINK!
    lvl44 = repo.load_level_json_for_stage("4-4")
    from src.sim.battle_sim import extract_battle_schedule

    st44_high_lp = st44.model_copy(update={"max_life_point": 99})
    sched = extract_battle_schedule(st44_high_lp, lvl44)
    cs_spawn = next(sp for sp in sched.spawns if sp.enemy.enemy_id == "enemy_1502_crowns")
    cs_route = sched.routes[cs_spawn.route_index]
    melee_on_route = next(
        (int(round(stp.row)), int(round(stp.col)))
        for stp in cs_route.steps[1:-1]
        if st44_high_lp.tile_grid[int(round(stp.row))][int(round(stp.col))].buildable_type in ("MELEE", "ALL")
    )
    _, lo_saria = engine.resolve_loadout("사리아", skill_slot=2)
    h_saria = create_manual_placement_hint(st44_high_lp, lo_saria, melee_on_route[0], melee_on_route[1], 0)
    res = simulate_stage_battle(st44_high_lp, [h_saria], level_json=lvl44, respect_input_order=True)
    assert any(ev.kind == "BLINK" and "크라운슬레이어" in ev.actor for ev in res.events)


def test_boss_stances_cold_elemental_runes_and_dynamic_waves() -> None:
    """Verify newly parsed enemy_database mechanics, stage runes, elemental/cold combat, and wave gating."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        extract_battle_schedule,
    )
    from src.sim.stage import StageEnemyEntry

    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()

    # 1) Iconic Bosses & Elites parsed accurately from enemy_database.json
    st410 = repo.load_stage("4-10")
    frstar = next(e for e in st410.enemies.entries if e.enemy_id == "enemy_1505_frstar")
    assert frstar.aoe_skill_init_cd == 8.5
    assert frstar.skill_aspd_debuff == -50.0
    assert frstar.enemy_shield_stacks == 2

    st616 = repo.load_stage("6-16")
    snmage = next(e for e in st616.enemies.entries if e.enemy_id == "enemy_1068_snmage_2")
    icebrk = next(e for e in st616.enemies.entries if e.enemy_id == "enemy_1069_icebrk")
    assert snmage.cold_duration >= 5.0
    assert icebrk.frozen_target_atk_mult >= 2.5

    st718 = repo.load_stage("7-18")
    patrt = next(e for e in st718.enemies.entries if e.enemy_id == "enemy_1506_patrt")
    assert patrt.phase1_def_bonus == 2.0
    assert patrt.phase1_res_bonus == 1.0
    assert patrt.power_skill_atk_scale >= 1.35

    st_jt82 = repo.load_stage("JT8-2")
    talula = next(e for e in st_jt82.enemies.entries if e.enemy_id == "enemy_1503_talula")
    assert talula.halfhp_def_bonus == 1.0
    assert talula.halfhp_res_bonus == 0.8
    assert talula.dot_skill_dps >= 50.0
    assert talula.aoe_skill_radius >= 2.5

    # 2) Stage Runes: Challenge Mode (`challenge_mode=True`) applies FOUR_STAR enemy buffs & LP override
    lvl718 = repo.load_level_json_for_stage("7-18")
    sched_norm = extract_battle_schedule(st718, lvl718, challenge_mode=False)
    sched_cm = extract_battle_schedule(st718, lvl718, challenge_mode=True)
    assert len(sched_norm.waves) >= 2
    assert sched_norm.waves[0].max_wait_sec < 0.0  # Wave 1 waits for Wave 0 clear
    if any(r.get("difficultyMask") == "FOUR_STAR" for r in (lvl718.get("runes") or [])):
        # Challenge mode boosts enemy HP/ATK or sets global_lifepoint=1
        p_norm = next(s.enemy for s in sched_norm.spawns if s.enemy.enemy_id == "enemy_1506_patrt")
        p_cm = next(s.enemy for s in sched_cm.spawns if s.enemy.enemy_id == "enemy_1506_patrt")
        assert (
            p_cm.max_hp > p_norm.max_hp
            or p_cm.atk > p_norm.atk
            or sched_cm.runes.global_lifepoint == 1
        )

    # 3) Live combat test: Elemental Nervous Impairment burst stuns blocker (allowing leak) vs Wandering Medic prevents stun!
    st17 = repo.load_stage("1-7")
    melee_cell = next(c for row in st17.tile_grid for c in row if c.buildable_type == "MELEE")
    ranged_cell = min(
        (c for row in st17.tile_grid for c in row if c.buildable_type == "RANGED"),
        key=lambda c: abs(c.row - melee_cell.row) + abs(c.col - melee_cell.col),
    )
    steps = (
        SimRouteStep(float(max(0, melee_cell.col - 2)), float(melee_cell.row)),
        SimRouteStep(float(melee_cell.col), float(melee_cell.row)),
        SimRouteStep(float(min(st17.tiles.cols - 1, melee_cell.col + 2)), float(melee_cell.row)),
    )
    rt = SimRoute(motion_mode="WALK", steps=steps, cum_dist_from_end=_compute_route_cum_dist(steps))
    assert rt.cum_dist_from_end[0] > rt.cum_dist_from_end[1] > 0.0

    # High-HP Nervous Impairment striker that hits fast enough to burst 1000 Nervous gauge & stun blocker
    nerv_enemy = StageEnemyEntry(
        enemy_id="test_nervous",
        name="테스트 신경손상 적",
        max_hp=60000.0,
        atk=350.0,
        defense=200.0,
        magic_resistance=0.0,
        move_speed=0.8,
        base_attack_time=1.0,
        apply_way="MELEE",
        deals_elemental=True,
        elemental_type="NERVOUS",
        ep_damage_ratio=1.2,  # 420 gauge/hit -> 3 hits = 1260 >= 1000 -> 10s Stun + drops block!
    )
    sched_nerv = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=1.0, enemy=nerv_enemy, route_index=0, wave_idx=0, rel_spawn_time=1.0)],
        waves=(SimWaveSpec(0),),
    )
    _, lo_hosh = engine.resolve_loadout("호시구마", skill_slot=2)
    h_hosh = create_manual_placement_hint(st17, lo_hosh, melee_cell.row, melee_cell.col, 0)
    res_nerv = simulate_stage_battle(st17, [h_hosh], _schedule=sched_nerv, respect_input_order=True)
    # Nervous burst stuns Hoshiguma (dropping block), so the high-HP enemy walks right past and leaks!
    assert res_nerv.leaked_count == 1

    # 4) Live combat test: Enemy Healer keeps a tanky enemy alive far longer than without a healer
    tank_e = StageEnemyEntry(
        enemy_id="test_tank",
        name="테스트 중장",
        max_hp=6000.0,
        atk=100.0,
        defense=300.0,
        move_speed=0.4,
        base_attack_time=2.5,
    )
    healer_e = StageEnemyEntry(
        enemy_id="test_healer",
        name="테스트 의무병",
        max_hp=5000.0,
        atk=800.0,
        defense=100.0,
        move_speed=0.4,
        base_attack_time=1.2,
        apply_way="NONE",
        damage_types=["HEAL"],
        is_enemy_healer=True,
        heal_scale=1.5,
        heal_radius=3.0,
        heal_cooldown=1.2,
        not_count_in_total=True,
        life_point_reduce=0,
    )
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=1)
    h_exu = create_manual_placement_hint(st17, lo_exu, ranged_cell.row, ranged_cell.col, 0)
    sched_no_heal = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=0.5, enemy=tank_e, route_index=0, wave_idx=0, rel_spawn_time=0.5)],
        waves=(SimWaveSpec(0),),
    )
    sched_with_heal = StageBattleSchedule(
        routes={0: rt},
        spawns=[
            SimSpawnEvent(spawn_time=0.5, enemy=tank_e, route_index=0, wave_idx=0, rel_spawn_time=0.5),
            SimSpawnEvent(spawn_time=0.6, enemy=healer_e, route_index=0, wave_idx=0, rel_spawn_time=0.6),
        ],
        waves=(SimWaveSpec(0),),
    )
    res_no_h = simulate_stage_battle(st17, [h_hosh, h_exu], _schedule=sched_no_heal, respect_input_order=True)
    res_with_h = simulate_stage_battle(st17, [h_hosh, h_exu], _schedule=sched_with_heal, respect_input_order=True)
    assert res_no_h.cleared is True
    # Enemy healer prolongs the fight (and not_count_in_total healer does not inflate total_enemies)
    assert res_with_h.total_enemies == 1
    assert res_with_h.duration_sec > res_no_h.duration_sec


def test_all_ally_subprofession_extraction_and_418_op_sweep() -> None:
    """Verify data-driven ally trait/talent/skill extraction across all iconic archetypes and all 418 operators."""
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("1-7")
    mc = next(c for row in stage.tile_grid for c in row if c.buildable_type == "MELEE")
    rc = next(c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED")

    def _u(name: str, sk: int, melee: bool):
        _, lo = engine.resolve_loadout(name, skill_slot=sk)
        c = mc if melee else rc
        return _build_ally_unit(0, create_manual_placement_hint(stage, lo, c.row, c.col, 0), stage, None)

    u_mly = _u("무에나", 3, True)
    assert u_mly.is_liberator is True and u_mly.base_block == 0 and u_mly.active_block >= 2
    assert u_mly.liberator_skill_trait_mult == 2.0 and u_mly.talent_reflect_atk_scale >= 0.15

    u_lin = _u("린", 3, False)
    assert u_lin.is_phalanx is True and u_lin.talent_dmg_threshold >= 200.0 and u_lin.skill_dmg_threshold_mult >= 3.0

    u_sp2 = _u("스펙터 디 언체인드", 2, True)
    assert u_sp2.is_dollkeeper is True and u_sp2.doll_aura_dps_ratio >= 0.35 and u_sp2.doll_aura_slow_pct >= 0.35

    u_sk2 = _u("스카디 더 커럽팅 하트", 2, False)
    assert u_sk2.is_bard is True and u_sk2.bard_insp_atk_ratio >= 0.55 and u_sk2.bard_insp_def_ratio >= 0.55
    assert u_sk2.skill_range_ally_def_pct == 0.0  # Inspiration flat DEF, NOT multiplicative % DEF

    u_sk3 = _u("스카디 더 커럽팅 하트", 3, False)
    assert u_sk3.is_bard is True and u_sk3.bard_insp_atk_ratio >= 1.0 and u_sk3.skill_zone_dps_ratio >= 0.65
    assert u_sk3.active_damage_type == "TRUE"

    u_sha = _u("샤이닝", 3, False)
    assert u_sha.range_ally_def_flat >= 60.0 and u_sha.skill_range_ally_def_pct >= 1.0

    u_ng = _u("나이팅게일", 3, False)
    assert u_ng.range_ally_res_flat >= 15.0 and u_ng.skill_range_ally_res_pct >= 1.5 and u_ng.skill_range_ally_arts_dodge >= 0.2

    u_suz = _u("스즈란", 3, False)
    assert u_suz.basic_sluggish_sec >= 0.8 and u_suz.talent_fragile_pct >= 0.2 and u_suz.skill_fragile_mult >= 2.0
    assert u_suz.skill_stops_attacking is True and u_suz.skill_range_slow_pct >= 0.8 and u_suz.skill_range_ally_heal_ratio >= 0.15
    assert u_suz.squad_prof_sp_aura >= 0.35 and u_suz.squad_prof_sp_target == "SUPPORT"

    u_gno = _u("노시스", 3, False)
    assert u_gno.basic_cold_sec >= 1.0 and u_gno.talent_fragile_pct >= 0.2

    u_ifr = _u("이프리트", 2, False)
    assert u_ifr.range_res_shred_pct >= 0.4 and u_ifr.periodic_sp_gain >= 2.0 and u_ifr.skill_def_shred_flat >= 250.0

    u_vir = _u("비르투오사", 3, False)
    assert u_vir.ally_elem_type == "NECROSIS" and u_vir.ally_ep_aura_ratio > 0.0 and u_vir.skill_ep_scale_mult >= 2.0

    u_tex = _u("텍사스 디 오메르토사", 3, True)
    assert u_tex.on_deploy_aoe_atk_scale >= 1.5 and u_tex.on_deploy_aoe_hits == 2 and u_tex.on_deploy_stun_sec >= 2.0

    u_gra = _u("그라벨", 2, True)
    assert u_gra.on_deploy_barrier_ratio >= 2.0

    u_ine2 = _u("이네스", 2, True)
    assert u_ine2.first_hit_bind_sec >= 5.0 and u_ine2.range_slow_pct >= 0.25 and u_ine2.skill_stealth is True
    u_ine3 = _u("이네스", 3, True)
    assert u_ine3.free_first_deploy is True and u_ine3.current_deploy_cost() == 0.0

    u_hor = _u("혼", 3, True)
    assert u_hor.is_fortress is True and u_hor.squad_prof_atk_pct >= 0.2 and u_hor.talent_revive_once is True

    u_sar = _u("사리아", 3, True)
    assert u_sar.skill_arts_fragile_pct >= 0.5 and u_sar.heal_sp_bonus >= 1.0 and u_sar.time_stack_max >= 5

    # Full 418-operator / 936-loadout integrity sweep
    seen_ops: set[str] = set()
    for lo in engine.bundle.loadouts:
        op = lo.operator
        seen_ops.add(op.char_id)
        cell = rc if op.position == "RANGED" else mc
        u = _build_ally_unit(0, create_manual_placement_hint(stage, lo, cell.row, cell.col, 0), stage, None)
        assert u.max_hp > 0.0 and u.base_bat > 0.0 and u.active_bat > 0.0
    assert len(seen_ops) >= 400


def test_ally_cc_auras_dollkeeper_glass_shield_and_necrosis_combat() -> None:
    """Verify live combat effects of Dollkeeper Substitute, Lin Glass Shield, Nightingale RES Aura, Virtuosa Necrosis & Suzuran Fragile."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
    )
    from src.sim.stage import StageEnemyEntry

    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    st17 = repo.load_stage("1-7")
    melee_cell = next(c for row in st17.tile_grid for c in row if c.buildable_type == "MELEE")
    ranged_cell = next(
        c
        for row in st17.tile_grid
        for c in row
        if c.buildable_type == "RANGED" and abs(c.row - melee_cell.row) + abs(c.col - melee_cell.col) <= 2
    )
    steps = (
        SimRouteStep(col=float(melee_cell.col) - 2.0, row=float(melee_cell.row)),
        SimRouteStep(col=float(melee_cell.col), row=float(melee_cell.row)),
        SimRouteStep(col=float(melee_cell.col) + 4.0, row=float(melee_cell.row)),
    )
    rt = SimRoute(motion_mode="WALK", steps=steps, cum_dist_from_end=_compute_route_cum_dist(steps))

    # 1) Dollkeeper (Specter Alt S1): lethal hit triggers 20s Substitute instead of ALLY_DOWN!
    nuker = StageEnemyEntry(
        enemy_id="test_nuker",
        name="테스트 원펀맨",
        max_hp=80000.0,
        atk=9000.0,
        defense=100.0,
        move_speed=0.6,
        base_attack_time=1.0,
    )
    sched_nuke = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=1.0, enemy=nuker, route_index=0, wave_idx=0, rel_spawn_time=1.0)],
        waves=(SimWaveSpec(0),),
    )
    _, lo_sp1 = engine.resolve_loadout("스펙터 디 언체인드", skill_slot=1)
    h_sp1 = create_manual_placement_hint(st17, lo_sp1, melee_cell.row, melee_cell.col, 0)
    res_dk = simulate_stage_battle(st17, [h_sp1], _schedule=sched_nuke, respect_input_order=True)
    assert any("대체 인형 전환" in ev.detail for ev in res_dk.events)
    assert res_dk.ally_deaths == 0

    # 2) Lin Glass Shield + Phalanx: ranged light Arts chip (<=200 dmg) deals ZERO damage to Lin!
    chipper = StageEnemyEntry(
        enemy_id="test_chip",
        name="테스트 마법 견제병",
        max_hp=6000.0,
        atk=220.0,  # Against Lin's 35+ RES off-skill, post-RES dmg is <=143 < 200 threshold -> negated!
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.35,
        base_attack_time=0.8,
        apply_way="RANGED",
        deals_arts=True,
        range_radius=3.5,
    )
    sched_chip = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=1.0, enemy=chipper, route_index=0, wave_idx=0, rel_spawn_time=1.0)],
        waves=(SimWaveSpec(0),),
    )
    _, lo_lin = engine.resolve_loadout("린", skill_slot=1)
    h_lin = create_manual_placement_hint(st17, lo_lin, ranged_cell.row, ranged_cell.col, 0)
    res_lin = simulate_stage_battle(st17, [h_lin], _schedule=sched_chip, respect_input_order=True)
    assert res_lin.ally_deaths == 0

    # 3) Nightingale RES Aura + Sanctuary keeps melee ally alive against deadly Arts enemy
    arts_boss = StageEnemyEntry(
        enemy_id="test_arts_boss",
        name="테스트 마법 보스",
        level_type="BOSS",
        max_hp=9000.0,
        atk=1200.0,
        defense=100.0,
        magic_resistance=20.0,
        move_speed=0.45,
        base_attack_time=1.5,
        apply_way="MELEE",
        deals_arts=True,
    )
    sched_arts = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=35.0, enemy=arts_boss, route_index=0, wave_idx=0, rel_spawn_time=35.0)],
        waves=(SimWaveSpec(0),),
    )
    def _hint_aimed_at(lo, cell, target_cell):
        best_h = create_manual_placement_hint(st17, lo, cell.row, cell.col, 0)
        for d_idx in range(4):
            cand = create_manual_placement_hint(st17, lo, cell.row, cell.col, d_idx)
            if (target_cell.row, target_cell.col) in (cand.base_range_cells or ()):
                return cand
            if (target_cell.row, target_cell.col) in (cand.skill_range_cells or ()):
                best_h = cand
        return best_h

    _, lo_hosh = engine.resolve_loadout("호시구마", skill_slot=2)
    _, lo_ng = engine.resolve_loadout("나이팅게일", skill_slot=3)
    h_hosh = create_manual_placement_hint(st17, lo_hosh, melee_cell.row, melee_cell.col, 0)
    h_ng = _hint_aimed_at(lo_ng, ranged_cell, melee_cell)
    res_solo_arts = simulate_stage_battle(st17, [h_hosh], _schedule=sched_arts, respect_input_order=True)
    res_with_ng = simulate_stage_battle(st17, [h_hosh, h_ng], _schedule=sched_arts, respect_input_order=True)
    assert res_solo_arts.ally_deaths >= 1
    assert res_with_ng.ally_deaths == 0

    # 4) Virtuosa Necrosis Elemental Burst melts an ultra-armored 3000 DEF / 95 RES boss!
    iron_boss = StageEnemyEntry(
        enemy_id="test_iron_boss",
        name="테스트 초중장 보스",
        level_type="BOSS",
        max_hp=18000.0,
        atk=200.0,
        defense=3000.0,
        magic_resistance=95.0,
        move_speed=0.25,
        base_attack_time=2.5,
    )
    sched_iron = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=35.0, enemy=iron_boss, route_index=0, wave_idx=0, rel_spawn_time=35.0)],
        waves=(SimWaveSpec(0),),
    )
    _, lo_vir = engine.resolve_loadout("비르투오사", skill_slot=3)
    h_vir = _hint_aimed_at(lo_vir, ranged_cell, melee_cell)
    res_iron_no_vir = simulate_stage_battle(st17, [h_hosh], _schedule=sched_iron, respect_input_order=True)
    res_iron_vir = simulate_stage_battle(st17, [h_hosh, h_vir], _schedule=sched_iron, respect_input_order=True)
    assert res_iron_vir.cleared is True
    assert res_iron_vir.duration_sec < res_iron_no_vir.duration_sec

    # 5) Suzuran Decel Binder + S3 Fragile Amp accelerates clear of a high-HP runner
    runner = StageEnemyEntry(
        enemy_id="test_runner",
        name="테스트 고속 러너",
        max_hp=24000.0,
        atk=100.0,
        defense=300.0,
        magic_resistance=10.0,
        move_speed=0.65,
        base_attack_time=2.0,
    )
    sched_run = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=45.0, enemy=runner, route_index=0, wave_idx=0, rel_spawn_time=45.0)],
        waves=(SimWaveSpec(0),),
    )
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=3)
    _, lo_suz = engine.resolve_loadout("스즈란", skill_slot=3)
    h_exu = _hint_aimed_at(lo_exu, ranged_cell, melee_cell)
    ranged_cell2 = next(
        (
            c
            for row in st17.tile_grid
            for c in row
            if c.buildable_type == "RANGED"
            and (c.row, c.col) != (ranged_cell.row, ranged_cell.col)
            and abs(c.row - melee_cell.row) + abs(c.col - melee_cell.col) <= 3
        ),
        ranged_cell,
    )
    h_suz = _hint_aimed_at(lo_suz, ranged_cell2, melee_cell)
    res_exu_only = simulate_stage_battle(st17, [h_hosh, h_exu], _schedule=sched_run, respect_input_order=True)
    res_exu_suz = simulate_stage_battle(st17, [h_hosh, h_exu, h_suz], _schedule=sched_run, respect_input_order=True)
    assert res_exu_suz.cleared is True
    assert res_exu_suz.duration_sec < res_exu_only.duration_sec


def test_global_buffs_and_extended_runes_mechanics() -> None:
    """Verify globalBuffs (`periodic_damage`, `kill_to_add_cost`) & extended runes."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.stage import StageEnemyEntry

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st17 = repo.load_stage("1-7")

    melee_cells = [c for row in st17.tile_grid for c in row if c.buildable_type == "MELEE"]
    c0 = melee_cells[0]
    rt = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=max(0.0, float(c0.col) - 2.0), row=float(c0.row)),
            SimRouteStep(col=float(c0.col), row=float(c0.row)),
            SimRouteStep(col=min(float(st17.tiles.cols - 1), float(c0.col) + 2.0), row=float(c0.row)),
        ),
    )
    # 1) `periodic_damage` toxic mist drains ally HP without healer -> kills fragile ally
    _, lo_plume = engine.resolve_loadout("플룸", skill_slot=1)
    h_plume = create_manual_placement_hint(st17, lo_plume, c0.row, c0.col, 0)
    passive_dummy = StageEnemyEntry(
        enemy_id="test_waiter",
        name="테스트 대기적",
        max_hp=2000.0,
        atk=1.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.2,
        base_attack_time=2.0,
    )
    sched_wait = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=45.0, enemy=passive_dummy, route_index=0, wave_idx=0, rel_spawn_time=45.0)],
        waves=(SimWaveSpec(0),),
    )
    lvl_mist = {
        "globalBuffs": [
            {
                "prefabKey": "periodic_damage",
                "blackboard": [
                    {"key": "damage", "value": 90.0},
                    {"key": "interval", "value": 0.5},
                ],
            }
        ],
        "runes": [],
    }
    res_no_mist = simulate_stage_battle(st17, [h_plume], _schedule=sched_wait, respect_input_order=True)
    res_mist = simulate_stage_battle(st17, [h_plume], level_json=lvl_mist, _schedule=sched_wait, respect_input_order=True)
    assert res_no_mist.ally_deaths == 0
    assert res_mist.ally_deaths >= 1

    # 2) `kill_to_add_cost` stops natural DP regen & grants DP on enemy kills
    lvl_kill_dp = {
        "globalBuffs": [
            {
                "prefabKey": "kill_to_add_cost",
                "blackboard": [{"key": "cost", "value": 3.0}],
            }
        ],
        "runes": [],
    }
    rm_kc = _parse_stage_runes(lvl_kill_dp, map_rows=st17.tiles.rows)
    assert rm_kc.disable_natural_dp is True
    assert rm_kc.global_kill_dp_gain == 3.0

    weak_grunt = StageEnemyEntry(
        enemy_id="test_grunt",
        name="테스트 약체적",
        max_hp=300.0,
        atk=50.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.8,
        base_attack_time=2.0,
    )
    sched_kc = StageBattleSchedule(
        routes={0: rt},
        spawns=[
            SimSpawnEvent(spawn_time=2.0, enemy=weak_grunt, route_index=0, wave_idx=0, rel_spawn_time=2.0),
            SimSpawnEvent(spawn_time=4.0, enemy=weak_grunt, route_index=0, wave_idx=0, rel_spawn_time=4.0),
        ],
        waves=(SimWaveSpec(0),),
    )
    # Give Plume + expensive 2nd op; without kills DP never grows past initial - plume_cost,
    # with kill_to_add_cost=3 each kill adds +3 DP!
    _, lo_hosh = engine.resolve_loadout("호시구마", skill_slot=2)
    h_hosh = create_manual_placement_hint(st17, lo_hosh, melee_cells[1].row, melee_cells[1].col, 0)
    res_kc = simulate_stage_battle(
        st17,
        [h_plume, h_hosh],
        level_json=lvl_kill_dp,
        _schedule=sched_kc,
        respect_input_order=True,
    )
    assert res_kc.enemies_killed == 2
    # Hoshiguma costs ~21 DP, initial DP is 10 -> after Plume (cost ~8 -> 2 DP) + 2 kills (+6 DP -> 8 DP), Hoshiguma can never deploy!
    assert all(ev.actor != h_hosh.loadout.display_name for ev in res_kc.events if ev.kind == "DEPLOY")

    # 3) Extended runes parsing & enforcement (`global_forbid_location`, `char_cost_mul`, `char_exclude`, `char_blockcnt_add`, `global_initial_cost_add`, `global_placable_char_num_add`)
    unity_row_c0 = (st17.tiles.rows - 1) - c0.row
    lvl_ext_runes = {
        "globalBuffs": [],
        "runes": [
            {"key": "global_forbid_location", "blackboard": [{"key": "location", "valueStr": f"({unity_row_c0},{c0.col})"}]},
            {"key": "char_cost_mul", "blackboard": [{"key": "profession", "valueStr": "PIONEER"}, {"key": "scale", "value": 2.0}]},
            {"key": "char_exclude", "blackboard": [{"key": "char", "valueStr": "char_136_hsguma"}]},
            {"key": "char_blockcnt_add", "blackboard": [{"key": "value", "value": 1.0}]},
            {"key": "global_initial_cost_add", "blackboard": [{"key": "value", "value": 15.0}]},
            {"key": "global_placable_char_num_add", "blackboard": [{"key": "value", "value": -2.0}]},
            {"key": "char_respawntime_mul", "blackboard": [{"key": "scale", "value": 1.5}]},
        ],
    }
    rm_ext = _parse_stage_runes(lvl_ext_runes, map_rows=st17.tiles.rows)
    assert (c0.row, c0.col) in rm_ext.forbid_locations
    assert "char_136_hsguma" in rm_ext.excluded_char_ids
    assert rm_ext.global_initial_cost_add == 15.0
    assert rm_ext.global_placable_delta == -2
    assert rm_ext.char_respawn_mul == 1.5
    assert len(rm_ext.char_cost_rules) == 1
    assert len(rm_ext.char_block_rules) == 1

    # On lvl_ext_runes, BOTH Plume (forbidden tile c0) AND Hoshiguma (excluded char_id) must be blocked from deploying!
    res_ext = simulate_stage_battle(
        st17,
        [h_plume, h_hosh],
        level_json=lvl_ext_runes,
        _schedule=sched_kc,
        respect_input_order=True,
    )
    assert not any(ev.kind == "DEPLOY" for ev in res_ext.events)


def test_multi_charge_and_auto_vs_manual_skill_types() -> None:
    """Verify multi-charge SP accumulation (`maxChargeTime > 1`) & `AUTO` vs `MANUAL` activation."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _build_ally_unit,
        simulate_stage_battle,
    )
    from src.sim.stage import StageEnemyEntry

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st17 = repo.load_stage("1-7")

    melee_c = next(c for row in st17.tile_grid for c in row if c.buildable_type == "MELEE")
    ranged_c = next(c for row in st17.tile_grid for c in row if c.buildable_type == "RANGED")

    # 1) Siege S2 has maxChargeTime == 3 -> stores up to 3 charges!
    _, lo_siege = engine.resolve_loadout("시즈", skill_slot=2)
    u_siege = _build_ally_unit(0, create_manual_placement_hint(st17, lo_siege, melee_c.row, melee_c.col, 0), st17, None)
    assert u_siege.max_charges >= 3

    # 2) Exusiai S3 is AUTO (fires automatically when SP fills even with no enemies in range),
    # whereas SilverAsh S3 is MANUAL (holds SP until an enemy enters range).
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=3)
    _, lo_sa = engine.resolve_loadout("실버애쉬", skill_slot=3)
    h_exu = create_manual_placement_hint(st17, lo_exu, ranged_c.row, ranged_c.col, 0)
    h_sa = create_manual_placement_hint(st17, lo_sa, melee_c.row, melee_c.col, 0)
    u_exu = _build_ally_unit(0, h_exu, st17, None)
    u_sa = _build_ally_unit(1, h_sa, st17, None)
    assert u_exu.skill_type == "AUTO"
    assert u_sa.skill_type == "MANUAL"

    rt_late = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(melee_c.col), row=float(melee_c.row)),
            SimRouteStep(col=min(float(st17.tiles.cols - 1), float(melee_c.col) + 1.0), row=float(melee_c.row)),
        ),
    )
    late_enemy = StageEnemyEntry(
        enemy_id="test_late",
        name="테스트 지연적",
        max_hp=5000.0,
        atk=100.0,
        defense=100.0,
        magic_resistance=0.0,
        move_speed=0.4,
        base_attack_time=2.0,
    )
    sched_late = StageBattleSchedule(
        routes={0: rt_late},
        spawns=[SimSpawnEvent(spawn_time=80.0, enemy=late_enemy, route_index=0, wave_idx=0, rel_spawn_time=80.0)],
        waves=(SimWaveSpec(0),),
    )
    res_auto = simulate_stage_battle(st17, [h_exu, h_sa], _schedule=sched_late, respect_input_order=True)
    exu_skill_times = [
        fr.time_sec for fr in res_auto.frames for al in fr.allies if "엑시아" in al.label and al.skill_active
    ]
    sa_skill_times = [
        fr.time_sec for fr in res_auto.frames for al in fr.allies if "실버애쉬" in al.label and al.skill_active
    ]
    # Exusiai S3 (AUTO) MUST fire before t=40s even though enemy doesn't arrive until t=80s!
    assert exu_skill_times and exu_skill_times[0] < 40.0
    # SilverAsh S3 (MANUAL) must NOT waste skill before t=75s!
    assert all(ts >= 75.0 for ts in sa_skill_times)


def test_passive_stat_talents_and_module_part_overrides() -> None:
    """Verify unconditional passive stat talents on exact-spec units & module `parts` overrides."""
    from src.sim.battle_sim import _build_ally_unit
    from src.core.roster import RosterEntry, UserRoster

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st17 = repo.load_stage("1-7")
    ranged_c = next(c for row in st17.tile_grid for c in row if c.buildable_type == "RANGED")

    # 1) Exusiai E2 Lv50 gets T1 (+12 ASPD -> faster interval than E0) & T2 (+10% HP / +6% ATK)
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=3)
    h_exu = create_manual_placement_hint(st17, lo_exu, ranged_c.row, ranged_c.col, 0)
    r_e0 = UserRoster(entries={"char_103_angel": RosterEntry(char_id="char_103_angel", phase=0, level=50, skill_level=7, favor_percent=0)})
    r_e2 = UserRoster(entries={"char_103_angel": RosterEntry(char_id="char_103_angel", phase=2, level=50, skill_level=7, favor_percent=0)})
    u_e0 = _build_ally_unit(0, h_exu, st17, r_e0)
    u_e2 = _build_ally_unit(1, h_exu, st17, r_e2)
    assert u_e2.base_bat < u_e0.base_bat * 0.92
    # Pure E2 Lv50 HP without T2 (+10%) is ~1430; with T2 it exceeds 1550
    assert u_e2.max_hp > 1520.0

    # 2) Logos Module Lv3 (`uniequip_002_logos`) injects Necrosis trait (`ep_damage_ratio = 0.08`) from `battle_equip_table.json`!
    _, lo_logos = engine.resolve_loadout("로고스", skill_slot=3)
    h_logos = create_manual_placement_hint(st17, lo_logos, ranged_c.row, ranged_c.col, 0)
    r_nomod = UserRoster(
        entries={
            "char_4133_logos": RosterEntry(
                char_id="char_4133_logos", phase=2, level=90, skill_level=10, favor_percent=100, equip_id="", equip_level=0
            )
        }
    )
    r_mod3 = UserRoster(
        entries={
            "char_4133_logos": RosterEntry(
                char_id="char_4133_logos",
                phase=2,
                level=90,
                skill_level=10,
                favor_percent=100,
                equip_id="uniequip_002_logos",
                equip_level=3,
            )
        }
    )
    u_nomod = _build_ally_unit(0, h_logos, st17, r_nomod)
    u_mod3 = _build_ally_unit(1, h_logos, st17, r_mod3)
    assert u_nomod.ally_ep_per_hit_ratio == 0.0
    assert u_mod3.ally_ep_per_hit_ratio >= 0.08
    assert u_mod3.ally_elem_type == "NECROSIS"


def test_tile_blackboards_ice_volcano_and_pit_instant_kill() -> None:
    """Verify exact tile blackboard (`tile_healing`, `tile_volcano`, `tile_icestr`) & `tile_hole` pit kill."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        simulate_stage_battle,
    )
    from src.sim.stage import StageEnemyEntry, StageTileCell

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st_base = repo.load_stage("1-7")

    melee_c = next(c for row in st_base.tile_grid for c in row if c.buildable_type == "MELEE" and 2 <= c.col <= st_base.tiles.cols - 3)
    ranged_c = next(c for row in st_base.tile_grid for c in row if c.buildable_type == "RANGED")

    def _clone_with_tile_edits(edits: dict[tuple[int, int], tuple[str, dict[str, float]]]):
        new_grid = []
        for row in st_base.tile_grid:
            nr = []
            for cell in row:
                if (cell.row, cell.col) in edits:
                    tk_new, bb_new = edits[(cell.row, cell.col)]
                    nr.append(cell.model_copy(update={"tile_key": tk_new, "blackboard": bb_new}))
                else:
                    nr.append(cell)
            new_grid.append(nr)
        return st_base.model_copy(update={"tile_grid": new_grid})

    # 1) `tile_volcano` with blackboard damage=900, cd=3s kills a fragile ranged op standing on it
    st_vol = _clone_with_tile_edits({(ranged_c.row, ranged_c.col): ("tile_volcano", {"damage": 900.0, "cd_min": 3.0, "cd_max": 3.0})})
    rt_dummy = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(melee_c.col - 1), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col + 1), row=float(melee_c.row)),
        ),
    )
    dummy = StageEnemyEntry(enemy_id="t_d", name="테스트 더미", max_hp=1000.0, atk=1.0, defense=0.0, magic_resistance=0.0, move_speed=0.2, base_attack_time=2.0)
    sched_d = StageBattleSchedule(
        routes={0: rt_dummy},
        spawns=[SimSpawnEvent(spawn_time=25.0, enemy=dummy, route_index=0, wave_idx=0, rel_spawn_time=25.0)],
        waves=(SimWaveSpec(0),),
    )
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=3)
    h_exu = create_manual_placement_hint(st_vol, lo_exu, ranged_c.row, ranged_c.col, 0)
    res_vol = simulate_stage_battle(st_vol, [h_exu], _schedule=sched_d, respect_input_order=True)
    assert res_vol.ally_deaths >= 1

    # 2) `tile_icestr` speeds up enemy movement by +50% -> leaks earlier than normal road
    ice_edits = {(melee_c.row, c_i): ("tile_icestr", {}) for c_i in range(max(0, melee_c.col - 2), min(st_base.tiles.cols, melee_c.col + 3))}
    st_ice = _clone_with_tile_edits(ice_edits)
    rt_ice = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(melee_c.col - 2), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col + 2), row=float(melee_c.row)),
        ),
    )
    runner = StageEnemyEntry(enemy_id="t_ice", name="테스트 빙판러너", max_hp=500.0, atk=10.0, defense=0.0, magic_resistance=0.0, move_speed=0.6, base_attack_time=2.0)
    sched_ice = StageBattleSchedule(
        routes={0: rt_ice},
        spawns=[SimSpawnEvent(spawn_time=1.0, enemy=runner, route_index=0, wave_idx=0, rel_spawn_time=1.0)],
        waves=(SimWaveSpec(0),),
    )
    res_norm = simulate_stage_battle(st_base, [], _schedule=sched_ice, respect_input_order=True)
    res_ice = simulate_stage_battle(st_ice, [], _schedule=sched_ice, respect_input_order=True)
    assert res_ice.duration_sec < res_norm.duration_sec - 1.5

    # 3) `tile_hole` instant pit-kill when Shaw S1 pushes a 50,000 HP enemy back into an adjacent hole!
    st_hole = _clone_with_tile_edits({(melee_c.row, melee_c.col - 1): ("tile_hole", {})})
    rt_hole = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(melee_c.col - 2), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col - 1), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col + 1), row=float(melee_c.row)),
        ),
    )
    titan = StageEnemyEntry(
        enemy_id="t_titan",
        name="테스트 초거대적",
        max_hp=50000.0,
        atk=100.0,
        defense=1000.0,
        magic_resistance=80.0,
        move_speed=0.5,
        base_attack_time=2.0,
        mass_level=1,
    )
    sched_hole = StageBattleSchedule(
        routes={0: rt_hole},
        spawns=[SimSpawnEvent(spawn_time=6.0, enemy=titan, route_index=0, wave_idx=0, rel_spawn_time=6.0)],
        waves=(SimWaveSpec(0),),
    )
    _, lo_shaw = engine.resolve_loadout("쇼", skill_slot=1)
    h_shaw = create_manual_placement_hint(st_hole, lo_shaw, melee_c.row, melee_c.col, 2)  # face LEFT toward enemy
    res_hole = simulate_stage_battle(st_hole, [h_shaw], _schedule=sched_hole, respect_input_order=True)
    assert res_hole.cleared is True
    assert any(ev.kind == "PIT_KILL" for ev in res_hole.events)


def test_remaining_subprofessions_and_enemy_ep_res_sleep_fear() -> None:
    """Verify newly added sub-professions (`duelist`, `hunter`, `incantationmedic`, `blessing`, `loopshooter`) & `ep_resistance`/Sleep."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _build_ally_unit,
        simulate_stage_battle,
    )
    from src.sim.stage import StageEnemyEntry

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st17 = repo.load_stage("1-7")
    melee_c = next(c for row in st17.tile_grid for c in row if c.buildable_type == "MELEE")
    ranged_c = next(
        c
        for row in st17.tile_grid
        for c in row
        if c.buildable_type == "RANGED" and abs(c.row - melee_c.row) + abs(c.col - melee_c.col) <= 2
    )

    # Check sub-profession flags wired in `_build_ally_unit`
    _, lo_eun = engine.resolve_loadout("유넥티스", skill_slot=3)
    u_eun = _build_ally_unit(0, create_manual_placement_hint(st17, lo_eun, melee_c.row, melee_c.col, 0), st17, None)
    assert u_eun.is_duelist is True

    _, lo_reed = engine.resolve_loadout("리드 더 플레임 섀도우", skill_slot=2)
    u_reed = _build_ally_unit(0, create_manual_placement_hint(st17, lo_reed, ranged_c.row, ranged_c.col, 0), st17, None)
    assert u_reed.is_incantation_medic is True

    _, lo_querc = engine.resolve_loadout("퀘르쿠스", skill_slot=1)
    u_querc = _build_ally_unit(0, create_manual_placement_hint(st17, lo_querc, ranged_c.row, ranged_c.col, 0), st17, None)
    assert u_querc.is_abjurer is True

    lo_hunter = next((lo for lo in engine.bundle.loadouts if lo.operator.sub_profession_id == "hunter"), None)
    assert lo_hunter is not None
    u_hunt = _build_ally_unit(0, create_manual_placement_hint(st17, lo_hunter, ranged_c.row, ranged_c.col, 0), st17, None)
    assert u_hunt.is_hunter is True and u_hunt.hunter_ammo_max >= 6

    lo_loop = next((lo for lo in engine.bundle.loadouts if lo.operator.sub_profession_id == "loopshooter"), None)
    assert lo_loop is not None
    u_loop = _build_ally_unit(0, create_manual_placement_hint(st17, lo_loop, ranged_c.row, ranged_c.col, 0), st17, None)
    assert u_loop.is_loopshooter is True

    # Enemy `ep_resistance` slows Virtuosa Necrosis burst dramatically (0 vs 80 ep_res)
    rt = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=max(0.0, float(melee_c.col) - 2.0), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col), row=float(melee_c.row)),
            SimRouteStep(col=min(float(st17.tiles.cols - 1), float(melee_c.col) + 2.0), row=float(melee_c.row)),
        ),
    )
    def _aim(lo, cell, target):
        for d_i in range(4):
            cand = create_manual_placement_hint(st17, lo, cell.row, cell.col, d_i)
            if (target.row, target.col) in (cand.base_range_cells or ()):
                return cand
        return create_manual_placement_hint(st17, lo, cell.row, cell.col, 0)

    _, lo_hosh = engine.resolve_loadout("호시구마", skill_slot=2)
    _, lo_vir = engine.resolve_loadout("비르투오사", skill_slot=3)
    h_hosh = create_manual_placement_hint(st17, lo_hosh, melee_c.row, melee_c.col, 0)
    h_vir = _aim(lo_vir, ranged_c, melee_c)

    boss_ep0 = StageEnemyEntry(
        enemy_id="t_ep0", name="테스트 원소취약보스", level_type="BOSS",
        max_hp=16000.0, atk=150.0, defense=3000.0, magic_resistance=95.0,
        move_speed=0.25, base_attack_time=2.0, ep_resistance=0.0,
    )
    boss_ep80 = boss_ep0.model_copy(update={"enemy_id": "t_ep80", "name": "테스트 원소저항보스", "ep_resistance": 80.0})
    sched_ep0 = StageBattleSchedule(routes={0: rt}, spawns=[SimSpawnEvent(30.0, boss_ep0, 0, 0, 30.0)], waves=(SimWaveSpec(0),))
    sched_ep80 = StageBattleSchedule(routes={0: rt}, spawns=[SimSpawnEvent(30.0, boss_ep80, 0, 0, 30.0)], waves=(SimWaveSpec(0),))
    res_ep0 = simulate_stage_battle(st17, [h_hosh, h_vir], _schedule=sched_ep0, respect_input_order=True)
    res_ep80 = simulate_stage_battle(st17, [h_hosh, h_vir], _schedule=sched_ep80, respect_input_order=True)
    assert res_ep0.cleared is True
    assert res_ep80.duration_sec > res_ep0.duration_sec + 3.0


def test_devices_wait_wave_branches_and_story_16_18_elite_ops() -> None:
    """Verify Ballista/Mine/Gramophone devices, WAIT_CURRENT_WAVE_TIME, boss `branches`, & 16-18 story Elite Ops."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        build_predefined_roster,
        simulate_stage_battle,
    )
    from src.operators.loadout import resolve_story_operator_loadout
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st_base = repo.load_stage("1-7")
    melee_c = next(c for row in st_base.tile_grid for c in row if c.buildable_type == "MELEE" and 2 <= c.col <= st_base.tiles.cols - 3)
    ranged_c = next(c for row in st_base.tile_grid for c in row if c.buildable_type == "RANGED" and c.col >= 2)

    rt = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(melee_c.col - 2), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col + 2), row=float(melee_c.row)),
        ),
    )

    # 1) Ballista (`trap_007_ballis`) aimed RIGHT hits fragile ally in its row -> kills ally!
    dev_ballis = StagePredefinedDevice(
        device_id="trap_007_ballis", row=ranged_c.row, col=0, direction=0, level=3, hidden=False, is_card=False
    )
    st_bal = st_base.model_copy(update={"predefined_devices": [dev_ballis]})
    dummy = StageEnemyEntry(enemy_id="t_d", name="테스트 더미", max_hp=1000.0, atk=1.0, defense=0.0, magic_resistance=0.0, move_speed=0.2, base_attack_time=2.0)
    sched_bal = StageBattleSchedule(routes={0: rt}, spawns=[SimSpawnEvent(30.0, dummy, 0, 0, 30.0)], waves=(SimWaveSpec(0),))
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=3)
    h_exu = create_manual_placement_hint(st_bal, lo_exu, ranged_c.row, ranged_c.col, 0)
    res_bal = simulate_stage_battle(st_bal, [h_exu], _schedule=sched_bal, respect_input_order=True)
    assert res_bal.ally_deaths >= 1

    # 2) Landmine (`trap_012_mine`) detonates when an enemy steps on its tile and kills a 1200 HP enemy with 0 allies!
    dev_mine = StagePredefinedDevice(
        device_id="trap_012_mine", row=melee_c.row, col=melee_c.col, direction=0, level=1, hidden=False, is_card=False
    )
    st_mine = st_base.model_copy(update={"predefined_devices": [dev_mine]})
    walker = StageEnemyEntry(enemy_id="t_w", name="테스트 보병", max_hp=1200.0, atk=100.0, defense=500.0, magic_resistance=0.0, move_speed=0.8, base_attack_time=2.0)
    sched_mine = StageBattleSchedule(routes={0: rt}, spawns=[SimSpawnEvent(1.0, walker, 0, 0, 1.0)], waves=(SimWaveSpec(0),))
    res_mine = simulate_stage_battle(st_mine, [], _schedule=sched_mine, respect_input_order=True)
    assert res_mine.cleared is True
    assert res_mine.enemies_killed == 1

    # 3) Gramophone (`trap_014_tower`) charged by an adjacent ally kills an enemy with 0 attacks needed from the ally!
    dev_gram = StagePredefinedDevice(
        device_id="trap_014_tower", row=melee_c.row, col=melee_c.col, direction=0, level=1, hidden=False, is_card=False
    )
    st_gram = st_base.model_copy(update={"predefined_devices": [dev_gram]})
    adj_cell = next(
        c for row in st_base.tile_grid for c in row
        if c.buildable_type in ("MELEE", "RANGED") and abs(c.row - melee_c.row) + abs(c.col - melee_c.col) == 1
    )
    # Use a Medic facing away so ONLY the Gramophone deals damage to the enemy!
    _, lo_hib = engine.resolve_loadout("히비스커스", skill_slot=1)
    h_hib = create_manual_placement_hint(st_gram, lo_hib, adj_cell.row, adj_cell.col, 0)
    slow_en = StageEnemyEntry(enemy_id="t_g", name="테스트 축음기표적", max_hp=1000.0, atk=10.0, defense=0.0, magic_resistance=0.0, move_speed=0.25, base_attack_time=2.0)
    sched_gram = StageBattleSchedule(routes={0: rt}, spawns=[SimSpawnEvent(12.0, slow_en, 0, 0, 12.0)], waves=(SimWaveSpec(0),))
    res_gram = simulate_stage_battle(st_gram, [h_hib], _schedule=sched_gram, respect_input_order=True)
    assert res_gram.enemies_killed == 1

    # 4) `branches` boss Phase 2 spawn adds extra enemies when boss revives!
    boss_2ph = StageEnemyEntry(
        enemy_id="t_b2", name="테스트 2페이즈보스", level_type="BOSS",
        max_hp=1500.0, atk=50.0, defense=0.0, magic_resistance=0.0,
        move_speed=0.4, base_attack_time=2.0,
        has_phase_revive=True, phase_revive_duration=1.0,
    )
    minion = StageEnemyEntry(enemy_id="t_min", name="테스트 페이즈지원군", max_hp=500.0, atk=50.0, defense=0.0, magic_resistance=0.0, move_speed=0.6, base_attack_time=2.0)
    sched_br = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(3.0, boss_2ph, 0, 0, 3.0)],
        waves=(SimWaveSpec(0),),
        branch_spawns={"phase2_add": [SimSpawnEvent(0.5, minion, 0, 0, 0.5)]},
    )
    _, lo_sa = engine.resolve_loadout("실버애쉬", skill_slot=3)
    h_sa = create_manual_placement_hint(st_base, lo_sa, melee_c.row, melee_c.col, 0)
    res_br = simulate_stage_battle(st_base, [h_sa], _schedule=sched_br, respect_input_order=True)
    assert res_br.total_enemies == 2  # 1 boss + 1 dynamic branch minion spawned on Phase 2!
    assert res_br.enemies_killed == 2

    # 4b) `WAIT_CURRENT_WAVE_TIME` checkpoint delays enemy arrival & `ACTIVATE_PREDEFINED` gates hidden unit deploy!
    rt_wait_wave = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(melee_c.col - 2), row=float(melee_c.row)),
            SimRouteStep(col=float(melee_c.col), row=float(melee_c.row), wait_until_play_time=20.0),
            SimRouteStep(col=float(melee_c.col + 2), row=float(melee_c.row)),
        ),
    )
    sched_ww = StageBattleSchedule(
        routes={0: rt_wait_wave},
        spawns=[SimSpawnEvent(1.0, walker, 0, 0, 1.0)],
        waves=(SimWaveSpec(0),),
    )
    res_ww = simulate_stage_battle(st_base, [], _schedule=sched_ww, respect_input_order=True)
    # Without wait_until_play_time, walker leaks in ~11s; with checkpoint at 20.0s, leak MUST occur after t >= 22s!
    assert res_ww.duration_sec >= 22.0

    # 5) `16-18` story-only Elite Operators (`샤프`, `피스`, `터치`, `스톰아이`) resolve & simulate cleanly!
    st16 = repo.load_stage("16-18")
    lvl16 = repo.load_level_json_for_stage("16-18")
    assert st16.is_predefined is True
    lo_by_cs = {(lo.operator.char_id, lo.skill_slot): lo for lo in engine.bundle.loadouts}
    resolved_16 = []
    for pu in st16.predefined_units:
        lo = lo_by_cs.get((pu.char_id, pu.skill_slot)) or resolve_story_operator_loadout(pu.char_id, pu.skill_slot)
        assert lo is not None, f"Failed to resolve story op {pu.char_id}"
        resolved_16.append((pu, lo))
    names_16 = {lo.operator.name for _, lo in resolved_16}
    assert {"샤프", "피스", "터치", "스톰아이"}.issubset(names_16)
    pre_r16 = build_predefined_roster(st16)
    assert pre_r16 is not None
    # Deploy Sharp & Pith on valid tiles and verify battle simulator executes cleanly on 16-18
    m16 = next(c for row in st16.tile_grid for c in row if c.buildable_type == "MELEE")
    r16 = next(c for row in st16.tile_grid for c in row if c.buildable_type == "RANGED")
    lo_sharp = next(lo for _, lo in resolved_16 if lo.operator.char_id == "char_508_aguard")
    lo_pith = next(lo for _, lo in resolved_16 if lo.operator.char_id == "char_509_acast")
    res_16 = simulate_stage_battle(
        st16,
        [
            create_manual_placement_hint(st16, lo_sharp, m16.row, m16.col, 0, roster=pre_r16),
            create_manual_placement_hint(st16, lo_pith, r16.row, r16.col, 0, roster=pre_r16),
        ],
        roster=pre_r16,
        level_json=lvl16,
        respect_input_order=True,
    )
    assert res_16.total_enemies > 0
    assert any("샤프" in ev.actor for ev in res_16.events if ev.kind == "DEPLOY")


def test_authentic_shift_push_pull_physics_weight_walls_holes_and_weedy_s3() -> None:
    """Verify exact Arknights Shift physics: Force-Weight, directional Push, Pull across pit, Weightless/bigforce, Walls, Weedy S3 True DMG, & FLY immunity."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _build_ally_unit,
        simulate_stage_battle,
    )
    from src.core.roster import RosterEntry, UserRoster
    from src.sim.stage import StageEnemyEntry

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st_base = repo.load_stage("1-7")

    # Find a horizontal stretch of 4 road/melee tiles: (r, c-2), (r, c-1), (r, c), (r, c+1)
    anchor_r, anchor_c = -1, -1
    for r in range(st_base.tiles.rows):
        for c in range(2, st_base.tiles.cols - 2):
            if all(st_base.tile_grid[r][c + dc].buildable_type == "MELEE" for dc in (-2, -1, 0, 1)):
                anchor_r, anchor_c = r, c
                break
        if anchor_r >= 0:
            break
    assert anchor_r >= 0

    def _clone_tiles(edits: dict[tuple[int, int], dict]):
        new_grid = []
        for row in st_base.tile_grid:
            nr = []
            for cell in row:
                if (cell.row, cell.col) in edits:
                    nr.append(cell.model_copy(update=edits[(cell.row, cell.col)]))
                else:
                    nr.append(cell)
            new_grid.append(nr)
        return st_base.model_copy(update={"tile_grid": new_grid})

    # 1) Exact skill-level Force extraction + traits
    _, lo_shaw1 = engine.resolve_loadout("쇼", skill_slot=1)
    _, lo_weedy3 = engine.resolve_loadout("위디", skill_slot=3)
    _, lo_rope2 = engine.resolve_loadout("로프", skill_slot=2)
    _, lo_enf2 = engine.resolve_loadout("인포서", skill_slot=2)
    _, lo_ang3 = engine.resolve_loadout("안젤리나", skill_slot=3)

    h_shaw_lv = create_manual_placement_hint(st_base, lo_shaw1, anchor_r, anchor_c, 2)
    u_shaw_lv1 = _build_ally_unit(0, h_shaw_lv, st_base, UserRoster(entries={"char_277_sqrrel": RosterEntry(char_id="char_277_sqrrel", phase=1, level=50, skill_level=1)}))
    u_shaw_lv7 = _build_ally_unit(0, h_shaw_lv, st_base, UserRoster(entries={"char_277_sqrrel": RosterEntry(char_id="char_277_sqrrel", phase=2, level=50, skill_level=7)}))
    u_shaw_m3 = _build_ally_unit(0, h_shaw_lv, st_base, None)
    assert (u_shaw_lv1.shift_force_level, u_shaw_lv7.shift_force_level, u_shaw_m3.shift_force_level) == (0, 1, 2)
    assert u_shaw_m3.shift_mode == "PUSH"

    u_weedy3 = _build_ally_unit(0, create_manual_placement_hint(st_base, lo_weedy3, anchor_r, anchor_c, 2), st_base, None)
    assert u_weedy3.shift_mode == "PUSH" and u_weedy3.shift_force_level == 3 and u_weedy3.shift_on_cast_instant is True
    assert u_weedy3.shift_move_true_dmg_per_tile >= 1190.0

    u_rope2 = _build_ally_unit(0, create_manual_placement_hint(st_base, lo_rope2, anchor_r, anchor_c, 2), st_base, None)
    assert u_rope2.shift_mode == "PULL" and u_rope2.shift_force_level == 2 and u_rope2.shift_on_cast_instant is True

    u_enf2 = _build_ally_unit(0, create_manual_placement_hint(st_base, lo_enf2, anchor_r, anchor_c, 2), st_base, None)
    assert u_enf2.shift_force_level == 3 and u_enf2.shift_wall_stun_sec >= 3.5

    ranged_c = next(c for row in st_base.tile_grid for c in row if c.buildable_type == "RANGED")
    u_ang3 = _build_ally_unit(0, create_manual_placement_hint(st_base, lo_ang3, ranged_c.row, ranged_c.col, 0), st_base, None)
    assert u_ang3.shift_global_weightless is True

    # 2) Directional Push: Hole at (r, c-1). Facing LEFT (dir=2) pushes INTO hole (PIT_KILL!);
    #    Facing RIGHT (dir=0, away from hole) MUST NOT pit-kill!
    st_hole_left = _clone_tiles({(anchor_r, anchor_c - 1): {"tile_key": "tile_hole"}})
    rt_lr = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(anchor_c - 2), row=float(anchor_r)),
            SimRouteStep(col=float(anchor_c - 1), row=float(anchor_r)),
            SimRouteStep(col=float(anchor_c), row=float(anchor_r)),
            SimRouteStep(col=float(anchor_c + 1), row=float(anchor_r)),
        ),
    )
    tanky_w1 = StageEnemyEntry(
        enemy_id="t_w1", name="테스트 무게1탱커", max_hp=60000.0, atk=80.0,
        defense=1000.0, magic_resistance=80.0, move_speed=0.45, base_attack_time=2.5, mass_level=1,
    )
    sched_w1 = StageBattleSchedule(routes={0: rt_lr}, spawns=[SimSpawnEvent(6.0, tanky_w1, 0, 0, 6.0)], waves=(SimWaveSpec(0),))

    res_push_into = simulate_stage_battle(
        st_hole_left, [create_manual_placement_hint(st_hole_left, lo_shaw1, anchor_r, anchor_c, 2)],
        _schedule=sched_w1, respect_input_order=True,
    )
    assert res_push_into.cleared is True
    assert any(ev.kind == "PIT_KILL" for ev in res_push_into.events)

    res_push_away = simulate_stage_battle(
        st_hole_left, [create_manual_placement_hint(st_hole_left, lo_shaw1, anchor_r, anchor_c, 0)],
        _schedule=sched_w1, respect_input_order=True,
    )
    assert not any(ev.kind == "PIT_KILL" for ev in res_push_away.events)

    # 3) Force - Weight <= -3 Immunity vs `tile_bigforce` (+1 Force) + Angelina S3 Weightless (-1 Weight)!
    boss_w5 = tanky_w1.model_copy(update={"enemy_id": "t_w5", "name": "테스트 무게5보스", "level_type": "BOSS", "mass_level": 5})
    sched_w5 = StageBattleSchedule(routes={0: rt_lr}, spawns=[SimSpawnEvent(12.0, boss_w5, 0, 0, 12.0)], waves=(SimWaveSpec(0),))

    # Shaw S1 (Force 2) vs Weight 5 -> Final Force = -3 -> IMMUNE (0 pit kills!)
    res_w5_imm = simulate_stage_battle(
        st_hole_left, [create_manual_placement_hint(st_hole_left, lo_shaw1, anchor_r, anchor_c, 2)],
        _schedule=sched_w5, respect_input_order=True,
    )
    assert not any(ev.kind == "PIT_KILL" for ev in res_w5_imm.events)

    # Weedy S3 (Force 3) on `tile_bigforce` (+1 -> Force 4) + Angelina S3 Weightless (5 -> 4) -> Final Force = 0 (1.63 tiles) -> PIT_KILL!
    st_bigf = _clone_tiles({
        (anchor_r, anchor_c - 1): {"tile_key": "tile_hole"},
        (anchor_r, anchor_c): {"tile_key": "tile_bigforce", "blackboard": {"base_force_level": 1.0}},
    })
    u_weedy_bf = _build_ally_unit(0, create_manual_placement_hint(st_bigf, lo_weedy3, anchor_r, anchor_c, 2), st_bigf, None)
    assert u_weedy_bf.tile_force_bonus == 1
    h_weedy_bf = create_manual_placement_hint(st_bigf, lo_weedy3, anchor_r, anchor_c, 2)
    h_ang = create_manual_placement_hint(st_bigf, lo_ang3, ranged_c.row, ranged_c.col, 0)
    sched_w5_late = StageBattleSchedule(routes={0: rt_lr}, spawns=[SimSpawnEvent(32.0, boss_w5, 0, 0, 32.0)], waves=(SimWaveSpec(0),))
    res_w5_combo = simulate_stage_battle(
        st_bigf, [h_weedy_bf, h_ang], _schedule=sched_w5_late, respect_input_order=True,
        skill_timings={(anchor_r, anchor_c): "immediate", (ranged_c.row, ranged_c.col): "immediate"},
    )
    assert res_w5_combo.cleared is True
    assert any(ev.kind == "PIT_KILL" for ev in res_w5_combo.events)

    # 4) Pull across pit: Hookmaster (Rope S2) stands at (r, c) facing LEFT, hole is at (r, c-1),
    #    enemy stands/walks at (r, c-2) -> Pulling toward (r, c) drags enemy straight INTO (r, c-1) hole!
    rt_stop_before_hole = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(anchor_c - 2), row=float(anchor_r), wait_sec=20.0),
            SimRouteStep(col=float(anchor_c - 2), row=float(max(0, anchor_r - 1))),
        ),
    )
    sched_pull = StageBattleSchedule(routes={0: rt_stop_before_hole}, spawns=[SimSpawnEvent(14.0, tanky_w1, 0, 0, 14.0)], waves=(SimWaveSpec(0),))
    h_rope = create_manual_placement_hint(st_hole_left, lo_rope2, anchor_r, anchor_c, 2)
    res_pull = simulate_stage_battle(
        st_hole_left, [h_rope], _schedule=sched_pull, respect_input_order=True,
        skill_timings={(anchor_r, anchor_c): "immediate"},
    )
    assert res_pull.cleared is True
    assert any(ev.kind == "PIT_KILL" and "끌어당기기" in ev.detail for ev in res_pull.events)

    # 5) Weedy S3 Distance-Moved True Damage melts an ultra-armored 3000 DEF / 95 RES enemy WITHOUT a hole!
    iron_w0 = StageEnemyEntry(
        enemy_id="t_iron_w0", name="테스트 초중장경량적", max_hp=4500.0, atk=50.0,
        defense=3000.0, magic_resistance=95.0, move_speed=0.5, base_attack_time=2.5, mass_level=0,
    )
    sched_weedy_td = StageBattleSchedule(routes={0: rt_lr}, spawns=[SimSpawnEvent(32.0, iron_w0, 0, 0, 32.0)], waves=(SimWaveSpec(0),))
    h_weedy_nohole = create_manual_placement_hint(st_base, lo_weedy3, anchor_r, anchor_c, 2)
    res_weedy_td = simulate_stage_battle(
        st_base, [h_weedy_nohole], _schedule=sched_weedy_td, respect_input_order=True,
        skill_timings={(anchor_r, anchor_c): "immediate"},
    )
    assert res_weedy_td.cleared is True and res_weedy_td.enemies_killed == 1

    # 6) Flying enemies (`motion="FLY"`) are 100% immune to Shift & Pit-Kill even right over a `tile_hole`!
    fly_drone = StageEnemyEntry(
        enemy_id="t_fly", name="테스트 비행드론", max_hp=50000.0, atk=50.0,
        defense=500.0, magic_resistance=50.0, move_speed=0.6, base_attack_time=2.0, motion="FLY", mass_level=0,
    )
    rt_fly = SimRoute(motion_mode="FLY", steps=rt_lr.steps)
    sched_fly = StageBattleSchedule(routes={0: rt_fly}, spawns=[SimSpawnEvent(6.0, fly_drone, 0, 0, 6.0)], waves=(SimWaveSpec(0),))
    res_fly = simulate_stage_battle(
        st_hole_left, [create_manual_placement_hint(st_hole_left, lo_shaw1, anchor_r, anchor_c, 2)],
        _schedule=sched_fly, respect_input_order=True,
    )
    assert not any(ev.kind == "PIT_KILL" for ev in res_fly.events)

    # 7) Wall / Highland collision stops shifted ground enemy cleanly BEFORE entering the wall + Enforcer S2 wall-stun!
    st_wall_left = _clone_tiles({
        (anchor_r, anchor_c - 2): {"tile_key": "tile_wall", "height_type": "HIGHLAND", "passable_mask": "FLY_ONLY"},
    })
    rt_short = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=float(anchor_c - 1), row=float(anchor_r)),
            SimRouteStep(col=float(anchor_c), row=float(anchor_r)),
            SimRouteStep(col=float(anchor_c + 1), row=float(anchor_r)),
        ),
    )
    sched_wall = StageBattleSchedule(routes={0: rt_short}, spawns=[SimSpawnEvent(20.0, tanky_w1, 0, 0, 20.0)], waves=(SimWaveSpec(0),))
    h_enf = create_manual_placement_hint(st_wall_left, lo_enf2, anchor_r, anchor_c, 2)
    res_wall = simulate_stage_battle(
        st_wall_left, [h_enf], _schedule=sched_wall, respect_input_order=True,
        skill_timings={(anchor_r, anchor_c): "immediate"},
    )
    # Enemy pushed LEFT with Force 3 (3.43 tiles) MUST NEVER cross into the highland wall at (anchor_r, anchor_c - 2)!
    for fr in res_wall.frames:
        for en_f in fr.enemies:
            assert en_f.col >= float(anchor_c - 2) + 0.45, (
                f"Enemy clipped through HIGHLAND wall at col={anchor_c - 2}: got col={en_f.col} at t={fr.time_sec}"
            )

    # 8) Authentic Pit-Kill bypasses Phase 2 Revive, Death Explosion, and Death Split!
    boss_rev_boom = tanky_w1.model_copy(
        update={
            "enemy_id": "t_rev_boom",
            "name": "테스트 부활자폭보스",
            "level_type": "BOSS",
            "mass_level": 1,
            "has_phase_revive": True,
            "phase_revive_duration": 3.0,
            "death_boom_atk_scale": 50.0,  # Would instantly 1-shot Shaw if it exploded!
            "death_spawn_count": 2,  # Would spawn 2 children if not pit-killed!
        }
    )
    sched_pit_bypass = StageBattleSchedule(
        routes={0: rt_lr}, spawns=[SimSpawnEvent(6.0, boss_rev_boom, 0, 0, 6.0)], waves=(SimWaveSpec(0),)
    )
    res_pit_bp = simulate_stage_battle(
        st_hole_left, [create_manual_placement_hint(st_hole_left, lo_shaw1, anchor_r, anchor_c, 2)],
        _schedule=sched_pit_bypass, respect_input_order=True,
    )
    assert res_pit_bp.cleared is True
    assert res_pit_bp.total_enemies == 1 and res_pit_bp.enemies_killed == 1  # ZERO split spawns!
    assert res_pit_bp.ally_deaths == 0  # ZERO death-boom damage!
    assert any(ev.kind == "PIT_KILL" for ev in res_pit_bp.events)
    assert not any(ev.kind == "REVIVE" for ev in res_pit_bp.events)  # ZERO Phase 2 revive!








