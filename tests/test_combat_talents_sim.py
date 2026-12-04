"""Combat simulation fidelity tests for operator talents, sub-profession traits, SP types, shields, and barriers."""

from __future__ import annotations

from src.active_learner import create_manual_placement_hint
from src.battle_sim import _build_ally_unit, simulate_stage_battle
from src.loadout import LoadoutSimilarityEngine
from src.stage import StageRepository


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
    from src.active_learner import ActiveLearningController

    ctrl = ActiveLearningController(engine, repo)

    # Mudrock S2 solo on 1-7: shields stack up and sustain her without any Medic
    _, lo_mud = engine.resolve_loadout("머드락", skill_slot=2)
    rec_mud = ctrl.recommend_placements_for_loadouts(stage, [lo_mud])
    res_mud = simulate_stage_battle(stage, rec_mud.placements, level_json=lvl, respect_input_order=True)
    assert res_mud.cleared is True
    assert any(
        any(a.shield_stacks >= 1 for a in fr.allies)
        for fr in res_mud.frames
    )

    # Penance S3 solo on 1-7: deploys with absorb barrier and clears
    _, lo_pen = engine.resolve_loadout("페넌스", skill_slot=3)
    rec_pen = ctrl.recommend_placements_for_loadouts(stage, [lo_pen])
    res_pen = simulate_stage_battle(stage, rec_pen.placements, level_json=lvl, respect_input_order=True)
    assert res_pen.cleared is True
    assert any(
        any(a.barrier_ratio > 0.0 for a in fr.allies)
        for fr in res_pen.frames
    )


def test_wisadel_s3_six_ammo_and_skill_gauge_telemetry() -> None:
    from src.active_learner import ActiveLearningController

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
    assert max(ammo_vals) == 6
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
    from src.battle_sim import extract_battle_schedule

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



