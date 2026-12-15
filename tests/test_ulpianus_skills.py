"""Regression tests for authentic Ulpianus (char_4145_ulpia) S1, S2, S3 & Talent 1/2 mechanics."""

from __future__ import annotations

from src.ml.active_learner import create_manual_placement_hint
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import _build_ally_unit, simulate_stage_battle
from src.sim.stage import StageRepository


def test_ulpianus_s1_s2_s3_and_talents_parsed_authentically() -> None:
    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("main_01-07")
    melee = next(c for row in stage.tile_grid for c in row if c.buildable_type == "MELEE")

    # S1: 이뤄져야 할 만남 (4 SP, 3-2 range, 270% ATK, 2 targets, Pull force 1)
    _, lo_s1 = eng.resolve_loadout("울피아누스", skill_slot=1)
    u1 = _build_ally_unit(0, create_manual_placement_hint(stage, lo_s1, melee.row, melee.col, 0), stage, None)
    assert u1.sp_cost == 4.0
    assert u1.shift_mode == "PULL"
    assert u1.shift_force_level == 1
    assert abs(u1.active_atk - u1.base_atk * 2.7) < 2.0
    assert u1.active_targets == 2
    # Talent 1: 100 / 160 HP on hit taken (NO fake 40 HP/s constant regen)
    assert u1.self_hps == 0.0
    assert u1.on_damaged_heal_flat == 100.0
    assert u1.on_damaged_heal_low_hp_flat == 160.0
    assert u1.skill_on_damaged_heal_mult == 1.0
    # Talent 2: +120 HP / +30 ATK per kill + 50% share to Abyssal Hunters
    assert u1.on_kill_hp_flat == 120.0
    assert u1.on_kill_atk_flat == 30.0
    assert u1.on_kill_stat_max_stacks >= 9
    assert u1.on_kill_abyssal_share == 0.5
    assert u1.is_abyssal_hunter is True

    # S2: 지켜야 할 선 (70 SP infinite, +1 block -> 3, +60% HP, +160% ATK, 2x Talent 1 heal!)
    _, lo_s2 = eng.resolve_loadout("울피아누스", skill_slot=2)
    u2 = _build_ally_unit(0, create_manual_placement_hint(stage, lo_s2, melee.row, melee.col, 0), stage, None)
    assert u2.is_infinite is True
    assert u2.sp_cost == 70.0
    assert u2.active_block == 3
    assert u2.active_targets == 3
    assert abs(u2.active_atk - u2.base_atk * 2.6) < 2.0
    assert abs(u2.skill_hp_bonus - u2.max_hp * 0.6) < 5.0
    assert u2.skill_on_damaged_heal_mult == 2.0

    # S3: 개척해야 할 길 (+260% ATK 2-target melee swings, NO 1.6x double-mult, NO 6-target sniper, NO permastun!)
    _, lo_s3 = eng.resolve_loadout("울피아누스", skill_slot=3)
    assert lo_s3.active_eval is not None
    assert abs(lo_s3.active_eval.active_atk_per_hit - lo_s3.operator.effective_atk * 3.6) < 2.0
    assert lo_s3.active_eval.max_targets == 2
    u3 = _build_ally_unit(0, create_manual_placement_hint(stage, lo_s3, melee.row, melee.col, 0), stage, None)
    assert u3.is_anchor_dash_skill is True
    assert abs(u3.active_atk - u3.base_atk * 3.6) < 2.0
    assert u3.active_targets == 2
    assert u3.skill_stun_sec == 0.0  # Normal attacks during S3 NEVER stun!
    assert abs(u3.anchor_impact_atk_scale - 1.6) < 0.01
    assert abs(u3.anchor_impact_stun_sec - 6.0) < 0.01
    assert abs(u3.skill_hp_bonus - u3.max_hp * 0.8) < 5.0


def test_ulpianus_s3_anchor_dash_blast_and_return_live_sim() -> None:
    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("main_01-07")
    lvl = repo.load_level_json_for_stage(stage.stage_id)

    _, lo_s3 = eng.resolve_loadout("울피아누스", skill_slot=3)
    # Place Ulpianus at melee tile (row=3, col=1) facing RIGHT (dir=0) along the main 1-7 corridor!
    orig_r, orig_c = 3, 1
    assert stage.tile_grid[orig_r][orig_c].buildable_type in ("MELEE", "ALL")
    h = create_manual_placement_hint(stage, lo_s3, orig_r, orig_c, 0)

    res = simulate_stage_battle(stage, [h], level_json=lvl, respect_input_order=True, snapshot_interval=0.6)
    assert res.frames

    # Must emit anchor throw SKILL event + blast visual
    throw_events = [ev for ev in res.events if ev.kind == "SKILL" and "닻 투척" in ev.detail]
    assert throw_events, f"Expected S3 anchor throw event, got: {res.events[:15]}"
    assert any(
        any("울피아누스" in b.actor for b in fr.blasts)
        for fr in res.frames
    ), "Expected SimFrameBlast for Ulpianus S3 anchor impact"

    # Track Ulpianus's live tile coordinates across frames: must start at origin, dash forward, then return!
    ulp_positions = [
        (a.row, a.col, a.skill_active)
        for fr in res.frames
        for a in fr.allies
        if "울피아누스" in a.label
    ]
    assert ulp_positions
    assert any(r == orig_r and c == orig_c for r, c, _ in ulp_positions)
    dashed_positions = [(r, c) for r, c, sk in ulp_positions if sk and (r != orig_r or c != orig_c)]
    assert dashed_positions, "Ulpianus S3 should teleport/dash forward to a deployable landing tile"
    # After first dash, must return to origin when S3 expires
    first_dash_idx = next(i for i, (r, c, sk) in enumerate(ulp_positions) if sk and (r != orig_r or c != orig_c))
    returned_after_dash = any(
        (r == orig_r and c == orig_c and not sk)
        for r, c, sk in ulp_positions[first_dash_idx + 1 :]
    )
    assert returned_after_dash, "Ulpianus S3 must return to original_rc when S3 ends"
    return_events = [ev for ev in res.events if ev.kind == "SKILL" and "원래 위치로 복귀" in ev.detail]
    assert return_events


def test_ulpianus_s2_solo_sustain_on_1_7() -> None:
    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("main_01-07")
    lvl = repo.load_level_json_for_stage(stage.stage_id)

    _, lo_s2 = eng.resolve_loadout("울피아누스", skill_slot=2)
    h = create_manual_placement_hint(stage, lo_s2, 3, 1, 0)
    res = simulate_stage_battle(stage, [h], level_json=lvl, respect_input_order=True)
    assert res.cleared is True
    assert res.ally_deaths == 0


def test_ulpianus_return_marker_never_preplaced_and_spawns_only_on_dash() -> None:
    from src.core.ranges import resolve_auto_spawn_token_spec, resolve_token_deploy_spec
    from src.ml.active_learner import RecommendedSquadMember, TilePlacementHint, recommend_tile_placements

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("main_01-07")
    lvl = repo.load_level_json_for_stage(stage.stage_id)

    _, lo_s3 = eng.resolve_loadout("울피아누스", skill_slot=3)
    # 1) Must NOT be a player-deployable token; classified as RETURN_MARKER instead
    assert resolve_token_deploy_spec(lo_s3) is None
    aspec = resolve_auto_spawn_token_spec(lo_s3)
    assert aspec is not None and aspec.trigger == "RETURN_MARKER"

    # 2) Auto-placement recommender must NEVER emit a pre-placed `헷갈리지 않는 방향` token!
    members = [
        RecommendedSquadMember(
            loadout=lo_s3,
            phase=2,
            level=90,
            spec_cost=8.0,
            primary_gate_idx=0,
            primary_gate_name="화력",
            synergy_scale=1.0,
            role_tag="근거리/딜러",
        )
    ]
    rec_hints = recommend_tile_placements(stage, members)
    assert all(not h.is_token for h in rec_hints), f"Unexpected pre-placed token: {rec_hints}"

    # 3) Even if a stale payload passes a bogus pre-placed marker at (row=0, col=0), simulator ignores it,
    #    and only spawns `헷갈리지 않는 방향` at orig_rc while Ulpianus has dashed away!
    orig_r, orig_c = 3, 1
    h_ulp = create_manual_placement_hint(stage, lo_s3, orig_r, orig_c, 0)
    stale_bogus_marker = TilePlacementHint(
        row=0,
        col=0,
        direction=0,
        loadout=lo_s3,
        role_tag="지원장치",
        reason="stale payload",
        base_range_cells=((0, 0),),
        skill_range_cells=((0, 0),),
        is_token=True,
        token_name="헷갈리지 않는 방향",
        uses_deploy_limit=False,
        owner_rc=(orig_r, orig_c),
    )
    res = simulate_stage_battle(
        stage, [h_ulp, stale_bogus_marker], level_json=lvl, respect_input_order=True, snapshot_interval=0.6
    )

    marker_frames = []
    for fr in res.frames:
        markers = [a for a in fr.allies if a.is_token and "헷갈리지 않는" in a.label]
        ulp = next((a for a in fr.allies if (not a.is_token) and "울피아누스" in a.label), None)
        # Never at bogus tile (0, 0)
        assert all((m.row, m.col) != (0, 0) for m in markers)
        if markers:
            assert len(markers) == 1
            m = markers[0]
            # Must sit strictly at Ulpianus's original tile while Ulpianus is dashed elsewhere!
            assert (m.row, m.col) == (orig_r, orig_c)
            assert ulp is not None and ulp.skill_active and (ulp.row, ulp.col) != (orig_r, orig_c)
            marker_frames.append(fr.time_sec)
        elif ulp is not None and not ulp.skill_active:
            assert (ulp.row, ulp.col) == (orig_r, orig_c)
    assert marker_frames, "Return marker should appear at orig_rc while Ulpianus is dashed during S3"


def test_auto_spawned_skill_summons_and_traps_spawn_dynamically() -> None:
    from src.core.ranges import resolve_auto_spawn_token_spec, resolve_token_deploy_spec

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("main_01-07")
    lvl = repo.load_level_json_for_stage(stage.stage_id)

    # Wis'adel S3: auto-spawned on skill cast (NOT statically pre-placed at t=0!)
    _, lo_wis = eng.resolve_loadout("위셔델", skill_slot=3)
    assert resolve_token_deploy_spec(lo_wis) is None
    wis_spec = resolve_auto_spawn_token_spec(lo_wis)
    assert wis_spec is not None and wis_spec.trigger == "ON_SKILL_CAST" and wis_spec.spawn_count == 2

    # W S2: auto-planted trap on skill trigger (NOT statically pre-placed!)
    _, lo_w = eng.resolve_loadout("W", skill_slot=2)
    assert resolve_token_deploy_spec(lo_w) is None
    w_spec = resolve_auto_spawn_token_spec(lo_w)
    assert w_spec is not None and w_spec.trigger == "ON_SKILL_CAST" and w_spec.is_trap is True

    # Nearl Alter S3: auto-spawned adjacent combat summon on S3 cast!
    _, lo_n2 = eng.resolve_loadout("니어 더 래디언트 나이트", skill_slot=3)
    assert resolve_token_deploy_spec(lo_n2) is None
    n2_spec = resolve_auto_spawn_token_spec(lo_n2)
    assert n2_spec is not None and n2_spec.trigger == "ON_SKILL_CAST" and n2_spec.adjacent_only is True

    # Verify Wis'adel S3 dynamically spawns Revenant's Shadows onto legal tiles during live simulation!
    h_wis = create_manual_placement_hint(stage, lo_wis, 1, 3, 1)
    res_wis = simulate_stage_battle(stage, [h_wis], level_json=lvl, respect_input_order=True, snapshot_interval=0.6)
    shadows = [
        (fr.time_sec, a.row, a.col)
        for fr in res_wis.frames
        for a in fr.allies
        if a.is_token and "레버넌트" in a.label
    ]
    assert shadows, "Wis'adel S3 should dynamically spawn Revenant's Shadows on skill cast"
    # Must NOT exist at t=0.0 before Wis'adel casts S3
    assert all(ts > 1.0 for ts, _, _ in shadows)
    # Every spawned shadow must sit on a legal buildable tile
    for _, sr, sc in shadows:
        assert stage.tile_grid[sr][sc].buildable_type in ("MELEE", "RANGED", "ALL")

