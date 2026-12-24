"""Contact explosions using a small synthetic flight path, with no boss or stage script."""

import json
from pathlib import Path

import pytest

from src.ml.active_learner import create_manual_placement_hint
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import (
    SimRoute,
    SimRouteStep,
    SimSpawnEvent,
    SimWaveSpec,
    StageBattleSchedule,
    StageRuneModifiers,
    _apply_runes_to_enemy_spec,
    _build_ally_unit,
    extract_battle_schedule,
    simulate_stage_battle,
)
from src.sim.native_bridge import is_native_sim_available
from src.sim.stage import _resolve_stage_enemy_entry, parse_stage_from_level_json


def _flyer(color=1, prefab="test_flyer", **changes):
    # Both variants use the same prefab. A level override can set the color to zero.
    bb = {
        "BoomAura.range_radius": 0.3, "BoomAura[YinYang].range_radius": 0.3,
        "YinYang.dynamic": color, "Boom.atk_scale": 2, "Boom.atk_scale_2": 3,
        "BoomToSame.atk_scale": 0.6, "BoomToDiff.atk_scale": 1.4,
        "BoomToSame.atk_scale_2": 1.8, "BoomToDiff.atk_scale_2": 4.2,
    }
    data = {
        "prefabKey": {"m_defined": True, "m_value": prefab},
        "talentBlackboard": [{"key": k, "value": v} for k, v in bb.items()],
    }
    enemy = _resolve_stage_enemy_entry(f"flyer_{color}", 1, 0, data, {}, {}, {})
    return enemy.model_copy(update={
        "motion": "FLY", "apply_way": "NONE", "atk": 100.0, "max_hp": 10000.0,
        "move_speed": 2.0, **changes,
    })


@pytest.fixture(scope="module")
def loadouts():
    return LoadoutSimilarityEngine.from_artifacts()


@pytest.fixture(params=[False, True], ids=["python", "rust"])
def battle(request, loadouts):
    if request.param and not is_native_sim_available():
        pytest.skip("optional Rust extension")

    def run(*flights, tile=None, operator="char_120_hibisc", direction=0, late=False):
        cell = {"tileKey": "tile_road", "buildableType": "ALL"}
        if tile is not None:
            cell.update(tileKey="tile_yinyang_wall", blackboard=[{"key": "dynamic", "value": tile}])
        stage = parse_stage_from_level_json({"stageId": "boom-test"}, {
            "options": {"initialCost": 99},
            "mapData": {"tiles": [cell], "map": [[0] * 6 for _ in range(3)]},
        }, {})
        _, loadout = loadouts.resolve_loadout(operator, skill_slot=1)
        hint = create_manual_placement_hint(stage, loadout, 1, 2, direction)
        ally = _build_ally_unit(0, hint, stage, None)
        if late:
            stage.initial_cost = int(ally.deploy_cost) - 2
        routes, spawns = {}, []
        for i, (enemy, x, y, *end) in enumerate(flights):
            routes[i] = SimRoute("FLY", (SimRouteStep(x, y), SimRouteStep(end[0] if end else 5, y)))
            spawns.append(SimSpawnEvent(1.0, enemy, i, rel_spawn_time=1.0))
        schedule = StageBattleSchedule(routes, spawns, (SimWaveSpec(0),))
        result = simulate_stage_battle(
            stage, [hint], _schedule=schedule, dt=0.1, snapshot_interval=0.1,
            use_native=request.param, respect_input_order=True,
        )
        return result, ally.max_hp

    return run


@pytest.mark.parametrize("color,tile,damage", [(1, None, 200), (0, 0, 60), (0, 1, 140)])
def test_contact_removes_flyer_then_explodes_once(battle, color, tile, damage):
    result, hp = battle((_flyer(color), 1.0, 1.0), tile=tile)
    assert result.enemies_killed == 1 and result.leaked_count == 0
    removed = next(f for f in result.frames if f.killed)
    hit = next(f for f in result.frames if f.blasts)
    assert not removed.enemies and removed.allies[0].hp_ratio == 1.0
    assert hit.time_sec - removed.time_sec == pytest.approx(0.5)
    assert len(hit.blasts) == 1 and hit.blasts[0].is_arts
    assert hit.blasts[0].radius == 1.25
    assert hit.blasts[0].col == pytest.approx(1.7)
    assert hit.allies[0].hp_ratio == pytest.approx(1 - damage / hp, abs=0.005)


def test_swept_contact_and_near_miss(battle):
    # Both ends of the movement step are outside the trigger circle.
    fast, _ = battle((_flyer(move_speed=20.0), 1.5, 1))
    assert fast.frames[-1].blasts[0].col == pytest.approx(1.7)
    missed, _ = battle((_flyer(), 1.0, 1.31))
    assert missed.leaked_count == 1


def test_unarmed_death(battle):
    # A lethal ranged hit within splash range must not arm the explosion or the tag fallback.
    for scale in (2.0, 0.0):
        fragile = _flyer(max_hp=1.0, death_boom_atk_scale=scale, gimmick_tags=["사망효과"])
        killed, _ = battle((fragile, 2.8, 1.0), operator="char_124_kroos")
        assert killed.enemies_killed == 1
        assert killed.frames[-1].allies[0].hp_ratio == 1.0
        assert not any(f.blasts for f in killed.frames)


@pytest.mark.parametrize("distance,damage", [(1.25, 600), (1.26, 0)])
def test_opposite_flyers_each_emit_one_strong_blast(battle, distance, damage):
    result, hp = battle((_flyer(1), 2 + distance, 1), (_flyer(0), 2 + distance, 1))
    assert result.enemies_killed == 2
    last = result.frames[-1]
    assert len(last.blasts) == 2
    assert last.allies[0].hp_ratio == pytest.approx(1 - damage / hp, abs=0.005)


@pytest.mark.parametrize("other", [_flyer(), _flyer(0, prefab="unrelated")])
def test_pair_requires_same_prefab_and_opposite_colors(battle, other):
    result, _ = battle((_flyer(), 3, 1), (other, 3, 1))
    assert result.leaked_count == 2 and not any(f.blasts for f in result.frames)


@pytest.mark.parametrize("reverse", [False, True])
def test_parallel_flyers_keep_their_separation(battle, reverse):
    flights = [(_flyer(1), 3, 1), (_flyer(0), 3.35, 1)]
    if reverse:
        flights.reverse()
    result, _ = battle(*flights)
    assert result.leaked_count == 2 and not any(f.blasts for f in result.frames)


@pytest.mark.parametrize("immune", [False, True])
def test_silence_suppresses_damage_but_not_contact(battle, immune):
    # Lappland silences the incoming flyer before contact.
    result, _ = battle((_flyer(silence_immune=immune), 1, 1), operator="char_140_whitew", direction=2)
    assert result.enemies_killed == 1
    assert bool(result.frames[-1].blasts) is immune
    assert (result.frames[-1].allies[0].hp_ratio < 1.0) is immune


def test_pair_selects_victims_at_impact(battle):
    # Meet before we have the DP to deploy. Each projectile keeps its source color and ATK.
    result, hp = battle((_flyer(1, atk=50), 1.15, 2), (_flyer(0), 2.85, 2, 0), tile=0, late=True)
    assert not next(f for f in result.frames if f.killed == 2).allies
    last = result.frames[-1]
    assert sorted(b.col for b in last.blasts) == pytest.approx([1.85, 2.15])
    assert last.allies[0].hp_ratio == pytest.approx(1 - (50 * 4.2 + 100 * 1.8) / hp, abs=0.005)


def test_regular_death_boom_still_uses_tag_fallback(battle):
    enemy = _flyer(max_hp=1.0, boom_aura=None, death_boom_atk_scale=0, gimmick_tags=["사망효과"])
    result, hp = battle((enemy, 2.8, 1), operator="char_124_kroos")
    assert result.frames[-1].allies[0].hp_ratio == pytest.approx(1 - 220 / hp, abs=0.005)


def test_boom_only_rune_scales_both_modes_once():
    original = _flyer()
    scaled = _apply_runes_to_enemy_spec(original, StageRuneModifiers(enemy_boom_mul=1.5))
    assert scaled.boom_aura.normal == pytest.approx((3, 0.9, 2.1))
    assert scaled.boom_aura.strong == pytest.approx((4.5, 2.7, 6.3))
    assert scaled.unconditional_boom_scale == 0 and original.boom_aura.normal[0] == 2


def test_boom_only_rune_scales_even_when_base_scale_zero():
    original = _flyer(death_boom_atk_scale=0.0)
    scaled = _apply_runes_to_enemy_spec(original, StageRuneModifiers(enemy_boom_mul=1.5))
    assert scaled.boom_aura.normal == pytest.approx((3, 0.9, 2.1))
    assert scaled.boom_aura.strong == pytest.approx((4.5, 2.7, 6.3))


def test_hit_count_hp_requires_multiple_hits(battle):
    # With 10-hit HP, a single sniper shot only removes 1 HP instead of 1-shotting the flyer.
    tough_liang = _flyer(max_hp=10.0, takes_one_damage_per_hit=True, move_speed=2.0)
    result, hp = battle((tough_liang, 1.0, 1.0), operator="char_124_kroos", direction=2)
    assert result.enemies_killed == 1
    assert any(f.blasts for f in result.frames)
    assert result.frames[-1].allies[0].hp_ratio < 1.0

    # A 2-hit HP flyer facing Kroos dies cleanly before reaching contact (no explosion).
    two_hit = _flyer(max_hp=2.0, takes_one_damage_per_hit=True, move_speed=0.5)
    killed, _ = battle((two_hit, 0.0, 1.0), operator="char_124_kroos", direction=2)
    assert killed.enemies_killed == 1
    assert killed.frames[-1].allies[0].hp_ratio == 1.0
    assert not any(f.blasts for f in killed.frames)


def test_pair_beats_later_ally_contact_in_same_tick(battle):
    # At speed 20 (1.0 tile/tick): Yin moves 1.0 -> 2.0 (touches ally at col 2 at u=0.7),
    # while stationary Yang at col 1.5 triggers pair collision at u=0.2 (earlier than u=0.7).
    yin = _flyer(1, move_speed=20.0)
    yang = _flyer(0, move_speed=0.01)
    result, hp = battle((yin, 1.0, 1.0), (yang, 1.5, 1.0))
    assert result.enemies_killed == 2
    last = result.frames[-1]
    assert len(last.blasts) == 2
    assert last.allies[0].hp_ratio == pytest.approx(1 - 600 / hp, abs=0.005)


def test_stacked_opposite_flyers_all_detonate(battle):
    # One Yin overlapping two stacked Yang flyers triggers strong blasts for all three.
    result, hp = battle((_flyer(1), 3.0, 1.0), (_flyer(0), 3.0, 1.0), (_flyer(0), 3.0, 1.0))
    assert result.enemies_killed == 3
    last = result.frames[-1]
    assert len(last.blasts) == 3
    assert last.allies[0].hp_ratio == pytest.approx(1 - 900 / hp, abs=0.005)


def test_real_liang_and_ro5_extra_routes():
    root = Path(__file__).resolve().parents[1]
    lv_path = root / "data/kr/gamedata/levels/obt/roguelike/ro5/level_rogue5_b-4.json"
    db_path = root / "data/kr/gamedata/levels/enemydata/enemy_database.json"
    hb_path = root / "data/kr/gamedata/excel/enemy_handbook_table.json"
    if not (lv_path.exists() and db_path.exists() and hb_path.exists()):
        pytest.skip("local kr gamedata not present")

    ld = json.loads(lv_path.read_text(encoding="utf-8"))
    edb = json.loads(db_path.read_text(encoding="utf-8"))
    ehb = json.loads(hb_path.read_text(encoding="utf-8"))
    stage = parse_stage_from_level_json({"stageId": "rogue5_b-4"}, ld, edb, ehb)

    by_id = {e.enemy_id: e for e in stage.enemies.entries}
    yin = by_id["enemy_2122_dybgzd"]
    yang = by_id["enemy_2122_dybgzd_b"]
    for ent, expected_yy, expected_sil in ((yin, 1, True), (yang, 0, False)):
        assert ent.takes_one_damage_per_hit is True
        assert ent.deals_arts is True
        assert ent.abilities
        assert ent.silence_immune is expected_sil
        assert ent.boom_aura is not None
        assert ent.boom_aura.yin_yang == expected_yy
        assert ent.boom_aura.prefab_key == "enemy_2122_dybgzd"

    sched = extract_battle_schedule(stage, ld)
    yin_ev = sched.branch_spawns["yin"][0]
    yang_ev = sched.branch_spawns["yang"][0]
    yin_rt = sched.routes[yin_ev.route_index]
    yang_rt = sched.routes[yang_ev.route_index]
    assert yin_rt.motion_mode == "FLY" and yang_rt.motion_mode == "FLY"
    assert not yin_rt.ends_at_defense_goal and not yang_rt.ends_at_defense_goal
    assert yin_rt.steps[0].row == yang_rt.steps[0].row
    assert yin_rt.steps[0].col < yin_rt.steps[-1].col
    assert yang_rt.steps[0].col > yang_rt.steps[-1].col
