"""Lightweight 0.2s-tick tactical Arknights battle simulator for placement & squad verification.

Simulates real stage waves from `level_*.json` over the obstacle-avoiding tile grid with:
  - Exact DP economy (`initialCost`, `costIncreaseTime`, Vanguard DP generation) & smart auto-deploy
  - Enemy movement along real Dijkstra ground paths & `WAIT_FOR_SECONDS` / `DISAPPEAR`->`APPEAR` teleports
  - Ground blocking (`block_cnt`), enemy ranged aggro (last-deployed taunt + grass/smog camouflage)
  - Exact Arknights Physical / Arts / True damage formulas, healing, and skill SP/duration cycles
  - Summons, Tactician reinforcement points, Traps, Support Devices, and `stage.character_limit`
  - Common mechanics: Stealth + Reveal, Silence vs Death Explosion, Shift into Pits, Boss Phase 2 Revive,
    and Tile Effects (`tile_defup`, `tile_healing`, `tile_gazebo`, `tile_volcano`/`tile_infection`, `tile_corrosion`)
  - Compact `SimFrameSnapshot` timeline for live 3D playback inside `InteractiveMapCanvas`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.active_learner import TilePlacementHint
from src.combat import evaluate_loadout_cycle
from src.roster import UserRoster, resolve_operator_spec
from src.stage import (
    HAZARD_TILE_KEYS,
    StageEnemyEntry,
    StageProfile,
    StageRepository,
    _find_ground_path,
    infer_ground_routes_from_grid,
)

CAMOUFLAGE_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_grass", "tile_reed", "tile_reedf", "tile_reedw", "tile_smog"}
)

RETREAT_POLICY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto", "자동"),
    ("keep", "유지"),
    ("swap_out", "교대퇴각"),
    ("after_skill", "스킬후퇴각"),
)


@dataclass(frozen=True)
class SimRouteStep:
    col: float
    row: float
    wait_sec: float = 0.0
    teleport_jump: bool = False


@dataclass(frozen=True)
class SimRoute:
    motion_mode: str  # "WALK" | "FLY"
    steps: tuple[SimRouteStep, ...]


@dataclass(frozen=True)
class SimSpawnEvent:
    spawn_time: float
    enemy: StageEnemyEntry
    route_index: int


@dataclass(frozen=True)
class StageBattleSchedule:
    routes: dict[int, SimRoute]
    spawns: list[SimSpawnEvent]


@dataclass(frozen=True)
class SimEvent:
    time_sec: float
    kind: str  # "DEPLOY" | "REDEPLOY" | "RETREAT" | "LEAK" | "ALLY_DOWN" | "BOSS_SPAWN" | "BOSS_KILL" | "PIT_KILL" | "REVIVE"
    actor: str
    pos: tuple[int, int]
    detail: str


@dataclass(frozen=True)
class SimFrameEnemy:
    col: float
    row: float
    hp_ratio: float
    is_fly: bool
    is_boss: bool
    is_stealth: bool
    name: str
    is_reviving: bool = False


@dataclass(frozen=True)
class SimFrameAlly:
    col: int
    row: int
    hp_ratio: float
    skill_active: bool
    is_token: bool
    label: str
    direction: int = 0
    role_tag: str = ""
    deploy_order: int = 0
    owner_rc: tuple[int, int] | None = None
    shield_stacks: int = 0
    barrier_ratio: float = 0.0
    has_skill: bool = False
    sp_ratio: float = 0.0
    sp_ready: bool = False
    skill_ratio: float = 0.0
    ammo_left: int = 0
    ammo_max: int = 0
    is_infinite_active: bool = False


@dataclass(frozen=True)
class SimFrameBlast:
    col: float
    row: float
    radius: float
    is_arts: bool
    actor: str


@dataclass(frozen=True)
class SimFrameSnapshot:
    time_sec: float
    dp: float
    life_points: int
    killed: int
    total_enemies: int
    enemies: tuple[SimFrameEnemy, ...]
    allies: tuple[SimFrameAlly, ...]
    deploy_used: int = 0
    deploy_limit: int = 8
    next_deploy_label: str = ""
    next_deploy_cost: int = 0
    retreat_count: int = 0
    blasts: tuple[SimFrameBlast, ...] = ()


@dataclass(frozen=True)
class BattleSimResult:
    """Complete outcome, timeline diagnostics, and 3D playback frames of one stage simulation."""

    stage_id: str
    stage_code: str
    cleared: bool
    stars: int  # 3 = 0 leaks & 0 ally deaths, 2 = 0 leaks, 1 = cleared w/ leaks, 0 = failed
    life_points_left: int
    max_life_points: int
    enemies_killed: int
    total_enemies: int
    leaked_count: int
    ally_deaths: int
    duration_sec: float
    peak_dp_wait_sec: float
    events: list[SimEvent]
    bottleneck_summary_kr: str
    frames: list[SimFrameSnapshot]
    retreats: int = 0
    deploy_order_labels: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ Schedule Extraction
def extract_battle_schedule(
    stage: StageProfile,
    level_json: dict[str, Any] | None = None,
) -> StageBattleSchedule:
    """Build exact timed enemy spawns and pathfinding-resolved routes from `level_*.json`."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    enemy_by_id = {e.enemy_id: e for e in stage.enemies.entries}

    routes: dict[int, SimRoute] = {}
    spawns: list[SimSpawnEvent] = []

    if level_json and rows > 0 and cols > 0:
        path_memo: dict[tuple[tuple[int, int], tuple[int, int], bool], list[tuple[int, int]]] = {}
        raw_routes = level_json.get("routes") or []

        for r_idx, rt in enumerate(raw_routes):
            if not isinstance(rt, dict):
                continue
            mm = str(rt.get("motionMode") or "")
            if mm in ("E_NUM", ""):
                continue
            is_fly = mm in ("FLY", "E_FLY")
            allow_diag = bool(rt.get("allowDiagonalMove", True))

            steps: list[SimRouteStep] = []
            sp = rt.get("startPosition")
            cur_xy: tuple[int, int] | None = None
            if isinstance(sp, dict) and "col" in sp and "row" in sp:
                cur_xy = (int(sp["col"]), (rows - 1) - int(sp["row"]))
                steps.append(SimRouteStep(float(cur_xy[0]), float(cur_xy[1])))

            def _append_move(target_xy: tuple[int, int], wait_t: float = 0.0) -> None:
                nonlocal cur_xy
                if cur_xy is None:
                    cur_xy = target_xy
                    steps.append(SimRouteStep(float(target_xy[0]), float(target_xy[1]), wait_sec=wait_t))
                    return
                if target_xy == cur_xy:
                    if wait_t > 0.0 and steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(last.col, last.row, last.wait_sec + wait_t, last.teleport_jump)
                    return
                if is_fly:
                    steps.append(SimRouteStep(float(target_xy[0]), float(target_xy[1]), wait_sec=wait_t))
                else:
                    mkey = (cur_xy, target_xy, allow_diag)
                    sub = path_memo.get(mkey)
                    if sub is None:
                        sub = _find_ground_path(grid, cur_xy, target_xy, allow_diagonal=allow_diag)
                        path_memo[mkey] = sub
                    for pt_i, pt in enumerate(sub[1:]):
                        w = wait_t if pt_i == len(sub) - 2 else 0.0
                        steps.append(SimRouteStep(float(pt[0]), float(pt[1]), wait_sec=w))
                cur_xy = target_xy

            disappeared = False
            pending_disappear_wait = 0.0
            for cp in rt.get("checkpoints") or []:
                if not isinstance(cp, dict):
                    continue
                ctype = str(cp.get("type") or "")
                t_val = max(0.0, float(cp.get("time") or 0.0))
                if ctype in ("WAIT_FOR_SECONDS", "WAIT_FOR_PLAY_TIME", "WAIT_CURRENT_FRAGMENT_TIME"):
                    # Cap extreme wait-for-play-time markers cleanly so simulation finishes smoothly
                    w_sec = min(45.0, t_val) if ctype == "WAIT_FOR_SECONDS" else min(12.0, t_val)
                    if disappeared:
                        pending_disappear_wait += w_sec
                    elif steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(last.col, last.row, last.wait_sec + w_sec, last.teleport_jump)
                    continue
                if ctype == "DISAPPEAR":
                    disappeared = True
                    pending_disappear_wait = 0.0
                    continue
                if ctype == "APPEAR_AT_POS":
                    pos = cp.get("position")
                    if isinstance(pos, dict) and "col" in pos and "row" in pos:
                        pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                        steps.append(
                            SimRouteStep(
                                float(pt[0]),
                                float(pt[1]),
                                wait_sec=pending_disappear_wait,
                                teleport_jump=True,
                            )
                        )
                        cur_xy = pt
                        disappeared = False
                        pending_disappear_wait = 0.0
                    continue
                if ctype not in ("MOVE", "PATROL_MOVE", ""):
                    continue
                pos = cp.get("position")
                if isinstance(pos, dict) and "col" in pos and "row" in pos:
                    pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                    if disappeared:
                        steps.append(
                            SimRouteStep(
                                float(pt[0]),
                                float(pt[1]),
                                wait_sec=pending_disappear_wait,
                                teleport_jump=True,
                            )
                        )
                        cur_xy = pt
                        disappeared = False
                        pending_disappear_wait = 0.0
                    else:
                        _append_move(pt)

            ep = rt.get("endPosition")
            if isinstance(ep, dict) and "col" in ep and "row" in ep:
                ept = (int(ep["col"]), (rows - 1) - int(ep["row"]))
                _append_move(ept)

            if len(steps) >= 2:
                routes[r_idx] = SimRoute(motion_mode="FLY" if is_fly else "WALK", steps=tuple(steps))

        # Extract exact SPAWN timeline across waves -> fragments -> actions
        wave_t = 0.0
        for wave in level_json.get("waves") or []:
            if not isinstance(wave, dict):
                continue
            wave_t += max(0.0, float(wave.get("preDelay") or 0.0))
            frag_t = wave_t
            for frag in wave.get("fragments") or []:
                if not isinstance(frag, dict):
                    continue
                frag_t += max(0.0, float(frag.get("preDelay") or 0.0))
                frag_end_t = frag_t
                seen_random_groups: set[str] = set()
                for act in frag.get("actions") or []:
                    if not isinstance(act, dict):
                        continue
                    if str(act.get("actionType") or "") != "SPAWN":
                        continue
                    if act.get("isUnharmfulAndAlwaysCountAsKilled"):
                        continue
                    rgrp = act.get("randomSpawnGroupKey")
                    if rgrp:
                        rg_str = str(rgrp)
                        if rg_str in seen_random_groups:
                            continue
                        seen_random_groups.add(rg_str)
                    eid = str(act.get("key") or "")
                    ent = enemy_by_id.get(eid)
                    if ent is None:
                        continue
                    cnt = max(0, int(act.get("count") or 0))
                    pre = max(0.0, float(act.get("preDelay") or 0.0))
                    interval = max(0.1, float(act.get("interval") or 1.0))
                    ridx = int(act.get("routeIndex") or 0)
                    if ridx not in routes and routes:
                        # Fallback to a route matching the enemy's motion mode
                        want_m = "FLY" if ent.motion == "FLY" else "WALK"
                        ridx = next((k for k, v in routes.items() if v.motion_mode == want_m), next(iter(routes)))
                    for i in range(cnt):
                        st_t = frag_t + pre + i * interval
                        spawns.append(SimSpawnEvent(spawn_time=st_t, enemy=ent, route_index=ridx))
                        if st_t > frag_end_t:
                            frag_end_t = st_t
                # Advance fragment clock smoothly for multi-fragment stages
                frag_t = max(frag_t + 3.0, frag_end_t + 2.0)
            wave_t = max(wave_t, frag_t + max(0.0, float(wave.get("postDelay") or 0.0)))

    # Fallback schedule when raw `level_*.json` is unavailable (synthetic / unseen stages)
    if not routes:
        preview_routes = stage.routes_preview or infer_ground_routes_from_grid(grid)
        for idx, rt in enumerate(preview_routes):
            stps = tuple(SimRouteStep(float(c), float(r)) for c, r in rt.points)
            if len(stps) >= 2:
                routes[idx] = SimRoute(motion_mode=rt.motion_mode, steps=stps)

    if not spawns and routes and stage.enemies.entries:
        cur_t = 3.0
        walk_ids = [k for k, v in routes.items() if v.motion_mode != "FLY"] or list(routes.keys())
        fly_ids = [k for k, v in routes.items() if v.motion_mode == "FLY"] or list(routes.keys())
        for ent in stage.enemies.entries:
            pool = fly_ids if ent.motion == "FLY" else walk_ids
            for i in range(max(1, ent.count)):
                spawns.append(
                    SimSpawnEvent(
                        spawn_time=cur_t + i * 2.2,
                        enemy=ent,
                        route_index=pool[i % len(pool)],
                    )
                )
            cur_t += 6.0

    spawns.sort(key=lambda s: s.spawn_time)
    return StageBattleSchedule(routes=routes, spawns=spawns)


# ------------------------------------------------------------------ Internal Mutable Sim Entities
@dataclass
class _AllyUnit:
    uid: int
    hint: TilePlacementHint
    label: str
    is_token: bool
    uses_deploy_limit: bool
    deploy_cost: float
    max_hp: float
    hp: float
    base_atk: float
    active_atk: float
    base_def: float
    active_def: float
    res: float
    base_bat: float
    active_bat: float
    base_block: int
    active_block: int
    base_targets: int
    active_targets: int
    hit_count: int
    damage_type: str  # "PHYSICAL" | "ARTS" | "TRUE" | "HEAL"
    active_damage_type: str
    is_pure_heal: bool
    is_hybrid_heal: bool
    is_ranged: bool
    ground_only: bool
    air_priority: bool
    can_stealth_reveal: bool
    can_silence: bool
    can_shift: bool
    dp_gen_amount: float
    self_hps: float
    respawn_time: float
    taunt: int
    sp_cost: float
    init_sp: float
    duration: float
    is_infinite: bool
    is_power_strike: bool
    is_trap: bool
    trap_stock: int
    base_cells: frozenset[tuple[int, int]]
    skill_cells: frozenset[tuple[int, int]]
    owner_uid: int = -1
    is_ammo_skill: bool = False
    ammo_max: int = 0
    dp_on_hit: float = 0.0
    dp_on_kill: float = 0.0
    retreat_refund_ratio: float = 0.5
    is_fast_redeploy: bool = False
    retreat_policy: str = "auto"  # "auto" | "keep" | "swap_out" | "after_skill"
    requires_owner_range: bool = False
    is_kaltsit: bool = False
    is_mon3tr: bool = False
    # Authentic SP recovery, sub-profession traits, talent & skill mechanics
    sp_type: str = "INCREASE_WITH_TIME"
    cannot_be_healed_by_allies: bool = False
    lifesteal_flat_per_hit: float = 0.0
    lifesteal_max_targets: int = 1
    berserk_max_aspd: float = 0.0
    berserk_min_hp_ratio: float = 0.3
    lord_ranged_penalty: bool = False
    on_kill_aspd_step: float = 0.0
    on_kill_aspd_max_stacks: int = 0
    shield_init_stacks: int = 0
    shield_max_stacks: int = 0
    shield_interval: float = 0.0
    shield_break_heal_ratio: float = 0.0
    shield_break_sp: float = 0.0
    barrier_on_deploy_ratio: float = 0.0
    barrier_on_kill_ratio: float = 0.0
    barrier_max_ratio: float = 0.0
    barrier_thorns_atk_scale: float = 0.0
    unblocked_regen_hps: float = 0.0
    global_regen_hps: float = 0.0
    sp_aura_bonus: float = 0.0
    dmg_reduction: float = 0.0
    race_dmg_reduction: float = 0.0
    race_dmg_reduction_tag: str = ""
    dodge_prob: float = 0.0
    talent_res_ignore_flat: float = 0.0
    talent_def_ignore_flat: float = 0.0
    talent_crit_mult: float = 1.0
    talent_undying_duration: float = 0.0
    skill_stops_attacking: bool = False
    skill_def_shred_flat: float = 0.0
    skill_def_shred_pct: float = 0.0
    skill_res_shred_flat: float = 0.0
    skill_res_shred_pct: float = 0.0
    skill_regen_hps: float = 0.0
    skill_cast_heal_ratio: float = 0.0
    skill_cast_barrier_ratio: float = 0.0
    skill_dmg_reduction: float = 0.0
    skill_undying: bool = False
    skill_hp_bonus: float = 0.0
    skill_hp_drain_hps: float = 0.0
    skill_zone_dps_ratio: float = 0.0
    skill_invuln_startup: float = 0.0
    # Tile buffs/hazards at placement
    tile_def_mult: float = 1.0
    tile_regen_hps: float = 0.0
    tile_hazard_dps: float = 0.0
    tile_air_atk_mult: float = 1.0
    tile_camouflage: bool = False
    # Live mutable state
    deployed: bool = False
    deploy_order: int = 0
    deploy_count: int = 0
    last_paid_cost: float = 0.0
    deployed_at_sec: float = 0.0
    has_cast_skill: bool = False
    retreat_count: int = 0
    permanently_retired: bool = False
    cooldown_left: float = 0.0
    atk_cd: float = 0.0
    sp: float = 0.0
    skill_left: float = 0.0
    ammo_left: int = 0
    infinite_on: bool = False
    def_debuff_pct: float = 0.0
    def_debuff_left: float = 0.0
    shield_stacks: int = 0
    shield_timer: float = 0.0
    barrier_hp: float = 0.0
    kill_aspd_stacks: int = 0
    undying_left: float = 0.0
    undying_triggered: bool = False
    skill_invuln_left: float = 0.0
    skill_hp_applied: float = 0.0
    stun_left: float = 0.0
    blocked_enemy_ids: list[int] = field(default_factory=list)

    def current_deploy_cost(self) -> float:
        """Authentic Arknights redeploy cost scaling: 1.0x -> 1.5x -> 2.0x (tokens stay flat)."""
        if self.is_token or self.deploy_count <= 0:
            return self.deploy_cost
        if self.deploy_count == 1:
            return float(int(math.floor(self.deploy_cost * 1.5)))
        return float(int(self.deploy_cost * 2.0))

    def retreat_refund_dp(self) -> float:
        """DP refunded on voluntary tactical retreat (50% normal, 100% Charger vanguard)."""
        if self.is_trap or self.last_paid_cost <= 0.0:
            return 0.0
        return float(int(math.floor(self.last_paid_cost * self.retreat_refund_ratio)))


@dataclass
class _EnemyUnit:
    eid: int
    spec: StageEnemyEntry
    route: SimRoute
    col: float
    row: float
    hp: float
    max_hp: float
    step_idx: int = 0
    wait_left: float = 0.0
    invisible: bool = False
    alive: bool = True
    leaked: bool = False
    blocked_by_uid: int = -1
    atk_cd: float = 0.0
    revived_once: bool = False
    revive_invuln: float = 0.0
    revive_invuln_total: float = 0.0
    silenced_left: float = 0.0
    slow_left: float = 0.0
    aoe_skill_cd: float = 0.0
    firing_halt_left: float = 0.0
    barrier_hp: float = 0.0
    blink_cd: float = 0.0
    stun_cd: float = 0.0
    charge_time: float = 0.0
    is_spawned_child: bool = False

    @property
    def remaining_steps(self) -> float:
        return max(0.0, float(len(self.route.steps) - 1 - self.step_idx))


def _calc_damage(atk: float, dmg_type: str, target_def: float, target_res: float) -> float:
    if dmg_type == "TRUE":
        return max(0.0, atk)
    if dmg_type == "ARTS":
        return max(atk * 0.05, atk * (1.0 - min(95.0, max(0.0, target_res)) / 100.0))
    return max(atk * 0.05, atk - max(0.0, target_def))


def _build_ally_unit(
    uid: int,
    hint: TilePlacementHint,
    stage: StageProfile,
    roster: UserRoster | None,
) -> _AllyUnit:
    lo = hint.loadout
    op = lo.operator
    f = lo.features
    cell = stage.tile_grid[hint.row][hint.col]
    tk = cell.tile_key

    tile_def_m = 1.25 if tk == "tile_defup" else (0.75 if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak") else 1.0)
    tile_regen = 45.0 if tk == "tile_healing" else 0.0
    tile_haz = 35.0 if tk in HAZARD_TILE_KEYS and tk not in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak", "tile_mire", "tile_quicksand") else 0.0
    tile_air_m = 1.20 if tk == "tile_gazebo" else 1.0
    tile_camo = tk in CAMOUFLAGE_TILE_KEYS

    if hint.is_token:
        tok = op.token_for_skill(lo.skill_slot)
        assert tok is not None
        is_trap = tok.kind == "TRAP"
        is_tactician_tok = op.sub_profession_id == "tactician"
        hp = float(max(200, tok.max_hp)) if not is_trap else 99999.0
        atk = float(tok.atk)
        if is_trap and lo.skill is not None:
            # Trap detonation scales from operator ATK & skill multiplier
            cyc = evaluate_loadout_cycle(op, skill_slot=lo.skill_slot, enemy_def=0.0, enemy_res=0.0)
            atk = max(atk, cyc.active.active_atk_per_hit * 1.15)
        dmg_t = "ARTS" if tok.damage_type == "ARTS" else ("TRUE" if tok.damage_type == "TRUE" else "PHYSICAL")
        is_mon3tr = "mon3tr" in tok.name.lower() or op.char_id == "char_003_kalts"
        can_rev = "촬영" in tok.name or "lens" in tok.token_id.lower()
        tok_cost = 0.0 if is_tactician_tok else float(max(0, tok.cost))
        return _AllyUnit(
            uid=uid,
            hint=hint,
            label=hint.token_name or tok.name,
            is_token=True,
            uses_deploy_limit=hint.uses_deploy_limit,
            deploy_cost=tok_cost,
            max_hp=hp,
            hp=hp,
            base_atk=atk,
            active_atk=atk,
            base_def=float(tok.defense),
            active_def=float(tok.defense),
            res=float(tok.magic_resistance),
            base_bat=max(0.4, float(tok.base_attack_time)),
            active_bat=max(0.4, float(tok.base_attack_time)),
            base_block=int(tok.block_cnt),
            active_block=int(tok.block_cnt),
            base_targets=3 if tok.is_aoe else 1,
            active_targets=3 if tok.is_aoe else 1,
            hit_count=1,
            damage_type=dmg_t,
            active_damage_type=dmg_t,
            is_pure_heal=False,
            is_hybrid_heal=False,
            is_ranged=(tok.position == "RANGED"),
            ground_only=(tok.position == "MELEE" and tok.range_tiles <= 2 and not tok.is_aoe),
            air_priority=False,
            can_stealth_reveal=can_rev,
            can_silence=False,
            can_shift=False,
            dp_gen_amount=0.0,
            self_hps=0.0,
            respawn_time=max(5.0, float(tok.respawn_time or 20)),
            taunt=int(tok.taunt_level),
            sp_cost=0.0,
            init_sp=0.0,
            duration=0.0,
            is_infinite=False,
            is_power_strike=False,
            is_trap=is_trap,
            trap_stock=3 if is_trap else 0,
            base_cells=frozenset(hint.base_range_cells or ((hint.row, hint.col),)),
            skill_cells=frozenset(hint.skill_range_cells or hint.base_range_cells or ((hint.row, hint.col),)),
            requires_owner_range=is_mon3tr,
            is_mon3tr=is_mon3tr,
            tile_def_mult=tile_def_m,
            tile_regen_hps=tile_regen,
            tile_hazard_dps=0.0 if is_trap else tile_haz,
            tile_air_atk_mult=tile_air_m,
            tile_camouflage=tile_camo,
        )

    spec = resolve_operator_spec(op, roster)
    cyc = evaluate_loadout_cycle(op, skill_slot=lo.skill_slot, enemy_def=0.0, enemy_res=0.0)
    inact = cyc.inactive
    act = cyc.active
    sk = lo.skill

    hp = max(300.0, float(inact.inactive_hp) * spec.hp_scale)
    b_atk = max(50.0, float(inact.inactive_atk) * spec.atk_scale)
    a_atk = max(b_atk * 0.5, float(act.active_atk_per_hit) * spec.atk_scale)
    b_def = float(inact.inactive_def) * spec.def_scale
    a_def = float(act.active_def) * spec.def_scale
    res = float(max(act.active_res, op.effective_magic_resistance))
    b_bat = max(0.35, float(inact.inactive_interval))
    a_bat = max(0.25, float(act.active_interval))

    b_dmg = op.basic_damage_type
    a_dmg = act.damage_type
    is_pure_heal = (a_dmg == "HEAL") or (b_dmg == "HEAL")
    is_hybrid_heal = (not is_pure_heal) and (f["hybrid_healer"] >= 0.5)

    # Estimate Vanguard DP generation per skill cast
    dp_gen = 0.0
    if f["cap_dp_gen"] >= 0.5 and sk is not None:
        bb = sk.blackboard
        dp_gen = float(bb.get("value") or bb.get("cost") or (14.0 if op.sub_profession_id == "bearer" else 9.0))
        dp_gen = max(4.0, min(22.0, dp_gen))

    kit_txt = (sk.description if sk else "") + " " + " ".join(t.description for t in op.talents)
    can_sil = ("특수 능력 무효화" in kit_txt) or ("침묵" in kit_txt)

    sp_cost = float(sk.sp_cost) if sk is not None else 0.0
    init_sp = float(sk.init_sp) if sk is not None else 0.0
    sp_type = str(sk.sp_type) if sk is not None else "INCREASE_WITH_TIME"
    is_ammo_sk = bool(sk is not None and sk.is_ammo and sk.ammo_count > 0)
    ammo_max = int(sk.ammo_count) if is_ammo_sk and sk is not None else 0
    dur = 0.0 if is_ammo_sk else (float(sk.duration) if sk is not None and sk.duration > 0 else 0.0)
    is_inf = bool(sk and sk.is_infinite and not is_ammo_sk)
    is_ps = cyc.archetype == "POWER_STRIKE" and not is_ammo_sk

    # --- Data-driven extraction of Sub-Profession Traits, Talents (blackboard), and Skill Modifiers ---
    subp = op.sub_profession_id or ""
    trait_desc = getattr(op, "trait_description", "") or ""
    cannot_be_healed = (
        subp in ("unyield", "musha", "reaper")
        or ("치료 대상이 되지" in trait_desc)
        or ("아군의 치료를 받지" in trait_desc)
    )
    lifesteal_flat = 70.0 if subp == "musha" else (50.0 if subp == "reaper" else 0.0)
    lifesteal_max_t = max(1, int(round(f["inactive_block"]))) if subp == "reaper" else 1
    lord_ranged_pen = subp == "lord"

    berserk_max_aspd = 0.0
    berserk_min_hp = 0.3
    on_kill_aspd_step = 0.0
    on_kill_aspd_max = 0
    shield_init = 0
    shield_max = 0
    shield_interval = 0.0
    shield_break_heal = 0.0
    shield_break_sp = 0.0
    barrier_deploy = 0.0
    barrier_kill = 0.0
    barrier_max = 0.0
    barrier_thorns = 0.0
    unblocked_regen = 0.0
    global_regen = 0.0
    sp_aura = 0.0
    dmg_red = 0.0
    race_dmg_red = 0.0
    race_dmg_tag = ""
    dodge_prob = 0.0
    res_ignore_flat = 0.0
    def_ignore_flat = 0.0
    crit_mult = 1.0
    talent_undying_dur = 0.0
    talent_self_hps = float(f["trait_self_hps"])

    for tal in op.talents:
        td = tal.description or ""
        tbb = tal.blackboard or {}

        # 1) Hit-blocking Shield stacks ("실드" — e.g., Mudrock, Nian, Archetto)
        if "실드" in td:
            t_times = int(round(float(tbb.get("times", 0.0))))
            t_max = int(round(float(tbb.get("max_times", 0.0))))
            t_int = float(tbb.get("interval", 0.0))
            if t_int > 0.0 and t_max > 0:
                shield_interval = t_int
                shield_max = max(shield_max, t_max)
                shield_init = max(shield_init, t_times if t_times > 0 else 1)
            elif "배치 즉시" in td:
                cnt = t_times if t_times > 0 else 1
                shield_init = max(shield_init, cnt)
                shield_max = max(shield_max, cnt)
            if "파괴" in td and float(tbb.get("hp_ratio", 0.0)) > 0.0:
                shield_break_heal = max(shield_break_heal, float(tbb["hp_ratio"]))
            if "파괴" in td and float(tbb.get("sp", 0.0)) > 0.0:
                shield_break_sp = max(shield_break_sp, float(tbb["sp"]))

        # 2) Absorb Barrier ("보호막" — e.g., Penance, Humus)
        if "보호막" in td:
            if float(tbb.get("born_hp_ratio", 0.0)) > 0.0:
                barrier_deploy = max(barrier_deploy, float(tbb["born_hp_ratio"]))
            if float(tbb.get("kill_hp_ratio", 0.0)) > 0.0:
                barrier_kill = max(barrier_kill, float(tbb["kill_hp_ratio"]))
            if float(tbb.get("max_hp_ratio", 0.0)) > 0.0:
                barrier_max = max(barrier_max, float(tbb["max_hp_ratio"]))
            if ("공격을 받을 때마다" in td or "피격" in td) and float(tbb.get("atk_scale", 0.0)) > 0.0:
                barrier_thorns = max(barrier_thorns, float(tbb["atk_scale"]))

        # 3) Musha / HP-loss berserk ASPD (e.g., Hellagur)
        if float(tbb.get("min_attack_speed", 0.0)) > 0.0:
            berserk_max_aspd = max(berserk_max_aspd, float(tbb["min_attack_speed"]))
            if float(tbb.get("min_hp_ratio", 0.0)) > 0.0:
                berserk_min_hp = float(tbb["min_hp_ratio"])

        # 4) On-kill ASPD stacking (e.g., La Pluma)
        if ("처치" in td) and float(tbb.get("attack_speed", 0.0)) > 0.0 and int(tbb.get("max_stack_cnt", 0.0)) > 0:
            on_kill_aspd_step = max(on_kill_aspd_step, float(tbb["attack_speed"]))
            on_kill_aspd_max = max(on_kill_aspd_max, int(round(float(tbb["max_stack_cnt"]))))

        # 5) Continuous HP regen (self, unblocked, or global aura)
        hp_rec_ratio = 0.0
        hp_rec_flat = 0.0
        for bk, bv in tbb.items():
            bkl = bk.lower()
            if "hp_recovery_per_sec_by_max_hp_ratio" in bkl and bv > 0.0:
                hp_rec_ratio = max(hp_rec_ratio, float(bv))
            elif bkl.endswith("hp_recovery_per_sec") and bv > 0.0:
                hp_rec_flat = max(hp_rec_flat, float(bv))
        atk_rec_ratio = float(tbb.get("atk_to_hp_recovery_ratio", 0.0))
        if ("모든 아군" in td or "전장" in td) and (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0 or atk_rec_ratio > 0.0):
            global_regen += hp_rec_flat + hp * hp_rec_ratio + b_atk * atk_rec_ratio
        elif ("저지하고 있지 않을 때" in td) and (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0):
            unblocked_regen += hp_rec_flat + hp * hp_rec_ratio
        elif (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0) and ("쓰러지면" not in td):
            talent_self_hps += hp_rec_flat + hp * hp_rec_ratio

        # 6) Global SP recovery aura (e.g., Ptilopsis)
        if ("모든 아군" in td or "SP" in td) and float(tbb.get("sp_recovery_per_sec", 0.0)) > 0.0:
            if "모든 아군" in td:
                sp_aura = max(sp_aura, float(tbb["sp_recovery_per_sec"]))

        # 7) Damage reduction & race-specific resistance (e.g., Mudrock T2 vs Sarkaz)
        if float(tbb.get("damage_resistance", 0.0)) > 0.0:
            dr_val = min(0.75, float(tbb["damage_resistance"]))
            if "살카즈" in td:
                race_dmg_red = max(race_dmg_red, dr_val)
                race_dmg_tag = "살카즈"
            elif "받는 대미지" in td or "피해" in td:
                dmg_red = max(dmg_red, dr_val)

        # 8) Physical/Arts dodge (e.g., Hoshiguma, Mountain)
        if ("회피" in td or "저항" in td) and ("물리" in td or "마법" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 0.75:
            dodge_prob = max(dodge_prob, float(tbb["prob"]))

        # 9) Flat RES / DEF penetration (e.g., Surtr T1)
        if float(tbb.get("magic_resist_penetrate_fixed", 0.0)) > 0.0:
            res_ignore_flat += float(tbb["magic_resist_penetrate_fixed"])
        if float(tbb.get("def_penetrate_fixed", 0.0)) > 0.0:
            def_ignore_flat += float(tbb["def_penetrate_fixed"])

        # 10) Talent critical strike (e.g., Mountain T1)
        if ("공격 시" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 1.0 and float(tbb.get("atk_scale", 0.0)) > 1.0:
            p_c = float(tbb["prob"])
            s_c = float(tbb["atk_scale"])
            crit_mult *= 1.0 + p_c * (s_c - 1.0)

        # 11) Lethal undying passive (e.g., Surtr T2)
        if ("치명상" in td or "HP 최소 1" in td) and ("퇴각" in td):
            for bk, bv in tbb.items():
                if "interval" in bk.lower() and bv > 0.0:
                    talent_undying_dur = max(talent_undying_dur, float(bv))

    if barrier_deploy > 0.0 or barrier_kill > 0.0:
        barrier_max = max(barrier_max, barrier_deploy, 1.0)

    # Fallback modest self-heal only if no explicit talent regen/shield/barrier/lifesteal was parsed
    if (
        talent_self_hps <= 0.0
        and shield_break_heal <= 0.0
        and barrier_deploy <= 0.0
        and lifesteal_flat <= 0.0
        and f["cap_self_heal"] >= 0.5
    ):
        talent_self_hps = 40.0

    # --- Skill-specific combat modifiers & special effects ---
    sk_stops = bool(sk.modifiers.stops_attacking) if sk is not None else False
    sk_def_flat = float(sk.modifiers.enemy_def_shred_flat) if sk is not None else 0.0
    sk_def_pct = float(sk.modifiers.enemy_def_shred_pct) if sk is not None else 0.0
    sk_res_flat = float(sk.modifiers.enemy_res_shred_flat) if sk is not None else 0.0
    sk_res_pct = float(sk.modifiers.enemy_res_shred_pct) if sk is not None else 0.0
    sk_zone_ratio = float(sk.modifiers.zone_dps_atk_ratio) if sk is not None else 0.0
    sk_hp_bonus = 0.0
    sk_regen_hps = 0.0
    sk_cast_heal = 0.0
    sk_cast_barrier = 0.0
    sk_dmg_red = 0.0
    sk_undying = False
    sk_hp_drain = 0.0
    sk_invuln_start = 0.0

    if sk is not None:
        sbb = sk.blackboard or {}
        sdesc = sk.description or ""
        if sk.modifiers.hp_pct > 0.0:
            sk_hp_bonus += hp * float(sk.modifiers.hp_pct)
        if sk.modifiers.hp_flat > 0.0:
            sk_hp_bonus += float(sk.modifiers.hp_flat)
        elif float(sbb.get("max_hp", 0.0)) >= 100.0:
            sk_hp_bonus += float(sbb["max_hp"])
        if float(sbb.get("hp_recovery_per_sec_by_max_hp_ratio", 0.0)) > 0.0:
            sk_regen_hps += hp * float(sbb["hp_recovery_per_sec_by_max_hp_ratio"])
        if float(sbb.get("hp_recovery_per_sec", 0.0)) > 0.0:
            sk_regen_hps += float(sbb["hp_recovery_per_sec"])
        if ("회복" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0 and ("감소" not in sdesc):
            sk_cast_heal = float(sbb["hp_ratio"])
        if ("보호막" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0:
            sk_cast_barrier = float(sbb["hp_ratio"])
            barrier_max = max(barrier_max, sk_cast_barrier, 3.0)
        if float(sbb.get("damage_resistance", 0.0)) > 0.0:
            sk_dmg_red = min(0.75, float(sbb["damage_resistance"]))
        if "HP가 1 미만으로" in sdesc or "전투 불능 상태가 되지" in sdesc:
            sk_undying = True
        if ("HP가 점차 감소" in sdesc or "초당 최대 HP의" in sdesc) and ("감소" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0:
            # e.g., Surtr S3 HP drain (ramps up to 20%/s; average ~10%/s)
            sk_hp_drain = (hp + sk_hp_bonus) * min(0.12, float(sbb["hp_ratio"]) * 0.5)
        if ("무적" in sdesc or "공격하지 않으며" in sdesc) and float(sbb.get("sleep", 0.0)) > 0.0:
            sk_invuln_start = float(sbb["sleep"])

    return _AllyUnit(
        uid=uid,
        hint=hint,
        label=f"{op.name} S{lo.skill_slot}" if lo.skill_slot > 0 else op.name,
        is_token=False,
        uses_deploy_limit=True,
        deploy_cost=float(op.cost),
        max_hp=hp,
        hp=hp,
        base_atk=b_atk,
        active_atk=a_atk,
        base_def=b_def,
        active_def=a_def,
        res=res,
        base_bat=b_bat,
        active_bat=a_bat,
        base_block=int(round(f["inactive_block"])),
        active_block=0 if sk_stops else int(round(f["active_block"])),
        base_targets=max(1, int(inact.inactive_max_targets)),
        active_targets=max(1, int(act.max_targets)),
        hit_count=max(1, int(act.hit_count)),
        damage_type=b_dmg,
        active_damage_type=a_dmg,
        is_pure_heal=is_pure_heal,
        is_hybrid_heal=is_hybrid_heal,
        is_ranged=(f["is_ranged"] >= 0.5),
        ground_only=(f["ground_only_attack"] >= 0.5),
        air_priority=(f["air_priority"] >= 0.5 or f["can_takeoff"] >= 0.5),
        can_stealth_reveal=(f["cap_stealth_reveal"] >= 0.5),
        can_silence=can_sil,
        can_shift=(f["cap_shift"] >= 0.5),
        dp_gen_amount=dp_gen,
        self_hps=talent_self_hps,
        respawn_time=max(12.0, float(op.respawn_time)),
        taunt=int(op.taunt_level),
        sp_cost=sp_cost,
        init_sp=init_sp,
        duration=dur,
        is_infinite=is_inf,
        is_power_strike=is_ps,
        is_trap=False,
        trap_stock=0,
        base_cells=frozenset(hint.base_range_cells or ((hint.row, hint.col),)),
        skill_cells=frozenset(hint.skill_range_cells or hint.base_range_cells or ((hint.row, hint.col),)),
        is_ammo_skill=is_ammo_sk,
        ammo_max=ammo_max,
        dp_on_hit=1.0 if op.sub_profession_id == "agent" else 0.0,
        dp_on_kill=1.0 if op.sub_profession_id == "charger" else 0.0,
        retreat_refund_ratio=1.0 if op.sub_profession_id == "charger" else 0.5,
        is_fast_redeploy=(op.sub_profession_id == "executor" or float(op.respawn_time) <= 22.0),
        is_kaltsit=(op.char_id == "char_003_kalts"),
        sp_type=sp_type,
        cannot_be_healed_by_allies=cannot_be_healed,
        lifesteal_flat_per_hit=lifesteal_flat,
        lifesteal_max_targets=lifesteal_max_t,
        berserk_max_aspd=berserk_max_aspd,
        berserk_min_hp_ratio=berserk_min_hp,
        lord_ranged_penalty=lord_ranged_pen,
        on_kill_aspd_step=on_kill_aspd_step,
        on_kill_aspd_max_stacks=on_kill_aspd_max,
        shield_init_stacks=shield_init,
        shield_max_stacks=shield_max,
        shield_interval=shield_interval,
        shield_break_heal_ratio=shield_break_heal,
        shield_break_sp=shield_break_sp,
        barrier_on_deploy_ratio=barrier_deploy,
        barrier_on_kill_ratio=barrier_kill,
        barrier_max_ratio=barrier_max,
        barrier_thorns_atk_scale=barrier_thorns,
        unblocked_regen_hps=unblocked_regen,
        global_regen_hps=global_regen,
        sp_aura_bonus=sp_aura,
        dmg_reduction=dmg_red,
        race_dmg_reduction=race_dmg_red,
        race_dmg_reduction_tag=race_dmg_tag,
        dodge_prob=dodge_prob,
        talent_res_ignore_flat=res_ignore_flat,
        talent_def_ignore_flat=def_ignore_flat,
        talent_crit_mult=crit_mult,
        talent_undying_duration=talent_undying_dur,
        skill_stops_attacking=sk_stops,
        skill_def_shred_flat=sk_def_flat,
        skill_def_shred_pct=sk_def_pct,
        skill_res_shred_flat=sk_res_flat,
        skill_res_shred_pct=sk_res_pct,
        skill_regen_hps=sk_regen_hps,
        skill_cast_heal_ratio=sk_cast_heal,
        skill_cast_barrier_ratio=sk_cast_barrier,
        skill_dmg_reduction=sk_dmg_red,
        skill_undying=sk_undying,
        skill_hp_bonus=sk_hp_bonus,
        skill_hp_drain_hps=sk_hp_drain,
        skill_zone_dps_ratio=sk_zone_ratio,
        skill_invuln_startup=sk_invuln_start,
        tile_def_mult=tile_def_m,
        tile_regen_hps=tile_regen,
        tile_hazard_dps=tile_haz,
        tile_air_atk_mult=tile_air_m,
        tile_camouflage=tile_camo,
    )


# ------------------------------------------------------------------ Deploy Ordering & Core Simulator
def _estimate_unit_wave_windows(
    allies: Sequence[_AllyUnit],
    schedule: StageBattleSchedule,
) -> tuple[dict[int, float], dict[int, float]]:
    """Estimate earliest enemy arrival & latest enemy presence time inside each ally's coverage."""
    first_t: dict[int, float] = {a.uid: 9999.0 for a in allies}
    last_t: dict[int, float] = {a.uid: 0.0 for a in allies}
    if not schedule.spawns:
        return first_t, last_t

    # Precompute route cell arrival offsets (seconds after spawn) per route_index
    route_cell_times: dict[int, list[tuple[int, int, float]]] = {}
    for r_idx, rt in schedule.routes.items():
        pts: list[tuple[int, int, float]] = []
        elapsed = 0.0
        for i, stp in enumerate(rt.steps):
            if i > 0:
                prev = rt.steps[i - 1]
                if not stp.teleport_jump:
                    elapsed += math.hypot(stp.col - prev.col, stp.row - prev.row) / 0.45
            pts.append((int(round(stp.row)), int(round(stp.col)), elapsed))
            elapsed += stp.wait_sec
        route_cell_times[r_idx] = pts

    # Map each route_index -> earliest & latest spawn times
    rt_first_sp: dict[int, float] = {}
    rt_last_sp: dict[int, float] = {}
    for sp in schedule.spawns:
        r_idx = sp.route_index
        if r_idx not in rt_first_sp or sp.spawn_time < rt_first_sp[r_idx]:
            rt_first_sp[r_idx] = sp.spawn_time
        if r_idx not in rt_last_sp or sp.spawn_time > rt_last_sp[r_idx]:
            rt_last_sp[r_idx] = sp.spawn_time

    for a in allies:
        cov = a.base_cells | a.skill_cells | {(a.hint.row, a.hint.col)}
        for r_idx, pts in route_cell_times.items():
            if r_idx not in rt_first_sp:
                continue
            sp0 = rt_first_sp[r_idx]
            sp1 = rt_last_sp[r_idx]
            for pr, pc, off in pts:
                if (pr, pc) in cov:
                    t0 = sp0 + off
                    t1 = sp1 + off + 8.0
                    if t0 < first_t[a.uid]:
                        first_t[a.uid] = t0
                    if t1 > last_t[a.uid]:
                        last_t[a.uid] = t1
    return first_t, last_t


def _auto_deploy_sort_key(
    u: _AllyUnit,
    *,
    first_arrival: dict[int, float],
    has_ranged_threat: bool,
) -> tuple[int, float, float]:
    """Compute tactical auto-deploy order (wave urgency + Last-Deployed ranged aggro)."""
    arr = first_arrival.get(u.uid, 9999.0)
    if u.is_token:
        if u.deploy_cost <= 0.1 and not u.is_trap:
            return (0, arr, 0.0)
        if not u.is_ranged and not u.is_trap and u.base_block >= 1:
            return (1, arr, u.deploy_cost)
        if not u.is_trap:
            return (2, arr, u.deploy_cost)
        return (4, arr, u.deploy_cost)

    if u.hint.role_tag == "뱅가드":
        return (0, arr, u.deploy_cost)

    if has_ranged_threat:
        # Authentic Arknights ranged-aggro order:
        # urgent early blocker (<22s) -> ranged DPS -> main tank (deployed LATER to absorb ranged hits!) -> healer -> 0-block burst
        if not u.is_ranged and u.base_block >= 1 and arr <= 22.0:
            return (1, arr, u.deploy_cost)
        if u.hint.role_tag in ("대공/원딜", "원거리/마딜"):
            return (2, arr, u.deploy_cost)
        if not u.is_ranged and u.base_block >= 2:
            return (3, arr, u.deploy_cost)
        if not u.is_ranged and u.base_block >= 1:
            return (3, arr + 5.0, u.deploy_cost)
        if u.is_pure_heal:
            return (4, arr, u.deploy_cost)
        return (5, arr, u.deploy_cost)

    if not u.is_ranged and u.base_block >= 2:
        return (1, arr, u.deploy_cost)
    if not u.is_ranged and u.base_block >= 1:
        return (2, arr, u.deploy_cost)
    if u.hint.role_tag in ("대공/원딜", "원거리/마딜"):
        return (2, arr, u.deploy_cost)
    if u.is_pure_heal:
        return (3, arr, u.deploy_cost)
    return (4, arr, u.deploy_cost)


def compute_default_deploy_order(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
) -> list[TilePlacementHint]:
    """Order `placements` into the recommended tactical deployment sequence for UI & simulation."""
    if not placements:
        return []
    if level_json is None and stage_repo is not None:
        level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
    schedule = extract_battle_schedule(stage, level_json)
    allies = [_build_ally_unit(i, h, stage, roster) for i, h in enumerate(placements)]
    first_arr, _ = _estimate_unit_wave_windows(allies, schedule)
    has_ranged_threat = (float(stage.enemies.ranged_enemy_count) / max(1, int(stage.enemies.total_enemies))) >= 0.12
    ordered = sorted(
        allies,
        key=lambda u: _auto_deploy_sort_key(
            u, first_arrival=first_arr, has_ranged_threat=has_ranged_threat
        ),
    )
    return [u.hint for u in ordered]


def simulate_stage_battle(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    respect_input_order: bool = False,
    retreat_policies: dict[tuple[int, int], str] | None = None,
    dt: float = 0.20,
    snapshot_interval: float = 0.60,
) -> BattleSimResult:
    """Run a 0.2s-tick tactical battle simulation with DP economy, deploy order & tactical retreats."""
    if level_json is None and stage_repo is not None:
        level_json = stage_repo.load_level_json_for_stage(stage.stage_id)

    schedule = extract_battle_schedule(stage, level_json)
    total_enemies = len(schedule.spawns)
    max_lp = max(1, int(stage.max_life_point))
    life_points = max_lp
    dp = float(stage.initial_cost)
    max_dp = float(stage.max_cost)
    dp_rate = 1.0 / max(0.1, float(stage.cost_increase_time))
    char_limit = max(1, int(stage.character_limit))

    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    hole_set = {
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].tile_key == "tile_hole"
    }

    # Build ally entities & link summons to their owners
    allies: list[_AllyUnit] = []
    owner_uid_by_rc: dict[tuple[int, int], int] = {}
    pol_map = retreat_policies or {}
    for uid, hint in enumerate(placements):
        unit = _build_ally_unit(uid, hint, stage, roster)
        pol = pol_map.get((hint.row, hint.col), "auto")
        if pol in ("auto", "keep", "swap_out", "after_skill"):
            unit.retreat_policy = pol
        allies.append(unit)
        if not hint.is_token:
            owner_uid_by_rc[(hint.row, hint.col)] = uid

    for u in allies:
        if u.is_token and u.hint.owner_rc is not None:
            u.owner_uid = owner_uid_by_rc.get(u.hint.owner_rc, -1)

    first_arrival, last_presence = _estimate_unit_wave_windows(allies, schedule)
    has_ranged_threat = (float(stage.enemies.ranged_enemy_count) / max(1, int(stage.enemies.total_enemies))) >= 0.12

    if respect_input_order:
        # Follow explicit user ordering for operators; tokens become eligible right after owner deploys
        deploy_queue = list(allies)
    else:
        deploy_queue = sorted(
            allies,
            key=lambda u: _auto_deploy_sort_key(
                u, first_arrival=first_arrival, has_ranged_threat=has_ranged_threat
            ),
        )

    deploy_order_labels = [u.label for u in deploy_queue if not u.is_token]
    deploy_counter = 0

    enemies: list[_EnemyUnit] = []
    next_spawn_idx = 0
    next_eid = 0
    killed = 0
    leaked = 0
    ally_deaths = 0
    retreats = 0
    events: list[SimEvent] = []
    frames: list[SimFrameSnapshot] = []
    active_blasts: list[tuple[float, SimFrameBlast]] = []
    peak_dp_wait = 0.0

    last_spawn_t = schedule.spawns[-1].spawn_time if schedule.spawns else 30.0
    max_t = min(480.0, max(120.0, last_spawn_t + 200.0))

    def _active_deploy_used() -> int:
        return sum(1 for a in allies if a.deployed and a.uses_deploy_limit)

    def _next_waiting_unit() -> _AllyUnit | None:
        for u in deploy_queue:
            if u.deployed or u.permanently_retired:
                continue
            if u.is_trap and u.trap_stock <= 0:
                continue
            if u.is_token and u.owner_uid >= 0 and not allies[u.owner_uid].deployed:
                continue
            if u.cooldown_left > 0.0:
                continue
            return u
        return None

    def _dismiss_unit(
        a: _AllyUnit,
        enemy_by_eid_map: dict[int, _EnemyUnit],
        *,
        voluntary: bool,
        reason: str,
        cur_t: float,
    ) -> float:
        nonlocal dp, retreats, ally_deaths
        if not a.deployed:
            return 0.0
        a.deployed = False
        a.skill_left = 0.0
        a.infinite_on = False
        a.has_cast_skill = False
        a.cooldown_left = a.respawn_time
        for eid in a.blocked_enemy_ids:
            en_obj = enemy_by_eid_map.get(eid)
            if en_obj is not None and en_obj.blocked_by_uid == a.uid:
                en_obj.blocked_by_uid = -1
        a.blocked_enemy_ids.clear()

        refund = 0.0
        if voluntary:
            refund = a.retreat_refund_dp()
            dp = min(max_dp, dp + refund)
            a.retreat_count += 1
            if not a.is_token:
                retreats += 1
                if len(events) < 60:
                    events.append(
                        SimEvent(
                            round(cur_t, 1),
                            "RETREAT",
                            a.label,
                            (a.hint.col, a.hint.row),
                            f"전술 퇴각 (DP +{refund:.0f} · {reason})",
                        )
                    )
        else:
            if not a.is_token:
                ally_deaths += 1
                events.append(
                    SimEvent(
                        round(cur_t, 1),
                        "ALLY_DOWN",
                        a.label,
                        (a.hint.col, a.hint.row),
                        "HP 0 퇴각 (재배치 대기)",
                    )
                )

        # Authentic Arknights rule: when an owner leaves the field, their summons leave too
        if not a.is_token:
            for tok in allies:
                if tok.is_token and tok.owner_uid == a.uid and tok.deployed and not tok.is_trap:
                    _dismiss_unit(tok, enemy_by_eid_map, voluntary=True, reason="소환자 퇴각", cur_t=cur_t)
        return refund

    def _record_frame(cur_t: float) -> None:
        fr_e = tuple(
            SimFrameEnemy(
                col=round(e.col, 2),
                row=round(e.row, 2),
                hp_ratio=round(max(0.0, min(1.0, e.hp / max(1.0, e.max_hp))), 2),
                is_fly=(e.spec.motion == "FLY"),
                is_boss=(e.spec.level_type == "BOSS"),
                is_stealth=e.spec.is_stealth,
                name=e.spec.name,
                is_reviving=(e.revive_invuln > 0.0),
            )
            for e in enemies
            if e.alive and not e.invisible
        )
        def _is_skill_active(u: _AllyUnit) -> bool:
            return u.skill_left > 0.0 or u.infinite_on or u.ammo_left > 0

        fr_a_list: list[SimFrameAlly] = []
        for a in allies:
            if not a.deployed:
                continue
            own_active = _is_skill_active(a)
            tok_owner_active = (
                a.is_token
                and a.owner_uid >= 0
                and _is_skill_active(allies[a.owner_uid])
            )
            sk_act = own_active or tok_owner_active
            has_sk = (not a.is_token) and (not a.is_trap) and (a.sp_cost > 0.0 or a.is_ammo_skill or a.duration > 0.0)
            sp_r = (
                round(max(0.0, min(1.0, a.sp / a.sp_cost)), 2)
                if (has_sk and a.sp_cost > 0.0 and not own_active)
                else 0.0
            )
            sp_rdy = bool(has_sk and a.sp_cost > 0.0 and (not own_active) and a.sp >= a.sp_cost - 1e-6)
            if a.ammo_left > 0 and a.ammo_max > 0:
                sk_r = round(max(0.0, min(1.0, a.ammo_left / float(a.ammo_max))), 2)
            elif a.skill_left > 0.0 and a.duration > 0.0:
                sk_r = round(max(0.0, min(1.0, a.skill_left / a.duration)), 2)
            elif a.infinite_on:
                sk_r = 1.0
            else:
                sk_r = 0.0
            fr_a_list.append(
                SimFrameAlly(
                    col=a.hint.col,
                    row=a.hint.row,
                    hp_ratio=round(max(0.0, min(1.0, a.hp / max(1.0, a.max_hp))), 2),
                    skill_active=sk_act,
                    is_token=a.is_token,
                    label=a.label,
                    direction=a.hint.direction,
                    role_tag=a.hint.role_tag,
                    deploy_order=a.deploy_order,
                    owner_rc=a.hint.owner_rc,
                    shield_stacks=a.shield_stacks,
                    barrier_ratio=round(max(0.0, min(3.0, a.barrier_hp / max(1.0, a.max_hp))), 2),
                    has_skill=has_sk,
                    sp_ratio=sp_r,
                    sp_ready=sp_rdy,
                    skill_ratio=sk_r,
                    ammo_left=a.ammo_left,
                    ammo_max=a.ammo_max if a.is_ammo_skill else 0,
                    is_infinite_active=a.infinite_on,
                )
            )
        fr_a = tuple(fr_a_list)
        nxt_u = _next_waiting_unit()
        cur_blasts = tuple(b for exp_t, b in active_blasts if exp_t >= cur_t - 1e-6)
        frames.append(
            SimFrameSnapshot(
                time_sec=round(cur_t, 1),
                dp=round(dp, 1),
                life_points=life_points,
                killed=killed,
                total_enemies=total_enemies,
                enemies=fr_e,
                allies=fr_a,
                deploy_used=_active_deploy_used(),
                deploy_limit=char_limit,
                next_deploy_label=nxt_u.label if nxt_u is not None else "",
                next_deploy_cost=int(round(nxt_u.current_deploy_cost())) if nxt_u is not None else 0,
                retreat_count=retreats,
                blasts=cur_blasts,
            )
        )

    t = 0.0
    _record_frame(0.0)
    next_snap_t = snapshot_interval

    while t <= max_t and life_points > 0:
        # 1) DP regeneration & redeploy cooldown ticks for all off-field units
        dp = min(max_dp, dp + dp_rate * dt)
        for u in allies:
            if not u.deployed and u.cooldown_left > 0.0:
                u.cooldown_left = max(0.0, u.cooldown_left - dt)

        # 2) Spawn scheduled enemies
        while next_spawn_idx < total_enemies and schedule.spawns[next_spawn_idx].spawn_time <= t + 1e-6:
            sp_ev = schedule.spawns[next_spawn_idx]
            next_spawn_idx += 1
            rt = schedule.routes.get(sp_ev.route_index)
            if rt is None or not rt.steps:
                continue
            s0 = rt.steps[0]
            en = _EnemyUnit(
                eid=next_eid,
                spec=sp_ev.enemy,
                route=rt,
                col=s0.col,
                row=s0.row,
                hp=max(1.0, float(sp_ev.enemy.max_hp)),
                max_hp=max(1.0, float(sp_ev.enemy.max_hp)),
                step_idx=0,
                wait_left=s0.wait_sec,
                aoe_skill_cd=max(4.0, sp_ev.enemy.aoe_skill_cooldown * 0.6) if sp_ev.enemy.aoe_skill_cooldown > 0.0 else 0.0,
                barrier_hp=float(sp_ev.enemy.barrier_hp),
            )
            next_eid += 1
            enemies.append(en)
            if sp_ev.enemy.level_type == "BOSS":
                events.append(
                    SimEvent(round(t, 1), "BOSS_SPAWN", sp_ev.enemy.name, (int(s0.col), int(s0.row)), "보스 출현")
                )

        live_enemies = [e for e in enemies if e.alive]
        enemy_by_eid = {e.eid: e for e in live_enemies}

        # 2.5) Tactical Retreats (skill-end helldrop cycle, vanguard swap-out, lane-finished slot freeing)
        for a in list(allies):
            if not a.deployed or a.is_trap or a.is_token or a.retreat_policy == "keep":
                continue
            # (A) After-skill / fast-redeploy helldrop cycle
            auto_helldrop = a.retreat_policy == "auto" and a.is_fast_redeploy and a.dp_on_hit <= 0.0
            if (a.retreat_policy == "after_skill" or auto_helldrop) and a.has_cast_skill:
                if a.skill_left <= 0.0 and a.ammo_left <= 0 and not a.infinite_on and (t - a.deployed_at_sec >= 3.0):
                    if not a.blocked_enemy_ids or (t - a.deployed_at_sec >= max(8.0, a.duration + 2.0)):
                        _dismiss_unit(a, enemy_by_eid, voluntary=True, reason="스킬 종료 재배치", cur_t=t)
                        continue

        # (B) Vanguard swap-out / lane-finished retreat when next queued operator needs deploy slot or DP
        waiting_op = _next_waiting_unit()
        if waiting_op is not None and not waiting_op.is_token:
            need_slot = waiting_op.uses_deploy_limit and (_active_deploy_used() >= char_limit)
            w_cost = waiting_op.current_deploy_cost()
            need_dp = dp < w_cost
            if need_slot or need_dp:
                # Candidate 1: explicit swap_out or auto vanguard that already generated DP
                swap_cands: list[tuple[int, _AllyUnit]] = []
                for a in allies:
                    if not a.deployed or a.is_trap or a.is_token or a.retreat_policy == "keep":
                        continue
                    on_field = t - a.deployed_at_sec
                    if a.retreat_policy == "swap_out" and on_field >= 12.0:
                        if need_slot or (dp + a.retreat_refund_dp() >= w_cost and not a.blocked_enemy_ids):
                            swap_cands.append((0, a))
                    elif (
                        a.retreat_policy == "auto"
                        and a.hint.role_tag == "뱅가드"
                        and on_field >= 20.0
                        and not a.blocked_enemy_ids
                    ):
                        if need_slot or (dp + a.retreat_refund_dp() >= w_cost and a.has_cast_skill):
                            swap_cands.append((1, a))
                    elif (
                        need_slot
                        and a.retreat_policy == "auto"
                        and not a.is_pure_heal
                        and not a.blocked_enemy_ids
                        and last_presence.get(a.uid, 0.0) > 0.0
                        and t > last_presence.get(a.uid, 0.0)
                    ):
                        swap_cands.append((2, a))
                if swap_cands:
                    swap_cands.sort(key=lambda pair: (pair[0], pair[1].deployed_at_sec))
                    chosen = swap_cands[0][1]
                    r_why = "배치상한 교대" if need_slot else "코스트 확보 교대"
                    if swap_cands[0][0] == 2:
                        r_why = "담당 라인 종료"
                    _dismiss_unit(chosen, enemy_by_eid, voluntary=True, reason=r_why, cur_t=t)
                    chosen.permanently_retired = True

        # 3) Deployment Loop (strictly honors DP cost, redeploy inflation, deploy order, owner presence & char_limit)
        any_injured = any(a.deployed and (not a.is_trap) and a.hp < a.max_hp * 0.72 for a in allies)
        if respect_input_order or not any_injured:
            cur_order = deploy_queue
        else:
            cur_order = sorted(
                deploy_queue,
                key=lambda u: (0 if u.is_pure_heal else 1, deploy_queue.index(u)),
            )

        for u in cur_order:
            if u.deployed or u.permanently_retired or u.cooldown_left > 0.0:
                continue
            if u.is_trap and u.trap_stock <= 0:
                continue
            if u.is_token and u.owner_uid >= 0 and not allies[u.owner_uid].deployed:
                continue
            if u.uses_deploy_limit and _active_deploy_used() >= char_limit:
                if not u.is_token:
                    break
                continue
            req_cost = u.current_deploy_cost()
            if dp >= req_cost:
                dp -= req_cost
                u.deployed = True
                u.last_paid_cost = req_cost
                u.deploy_count += 1
                u.deployed_at_sec = t
                u.has_cast_skill = False
                if u.skill_hp_applied > 0.0:
                    u.max_hp = max(300.0, u.max_hp - u.skill_hp_applied)
                    u.skill_hp_applied = 0.0
                u.hp = u.max_hp
                u.sp = u.init_sp
                u.skill_left = 0.0
                u.ammo_left = 0
                u.infinite_on = False
                u.shield_stacks = u.shield_init_stacks
                u.shield_timer = u.shield_interval
                u.barrier_hp = u.max_hp * u.barrier_on_deploy_ratio if u.barrier_on_deploy_ratio > 0.0 else 0.0
                u.kill_aspd_stacks = 0
                u.undying_left = 0.0
                u.undying_triggered = False
                u.skill_invuln_left = 0.0
                u.stun_left = 0.0
                # Authentic Arknights on-deploy skills (e.g., Texas Alt, Yato Alt, Gravel: sp_cost==0 & duration>0 or fast-redeploy)
                if not u.is_token and not u.is_trap and u.sp_cost <= 0.0 and (u.duration > 0.0 or u.is_fast_redeploy):
                    u.skill_left = u.duration if u.duration > 0.0 else 6.0
                    u.has_cast_skill = True
                u.atk_cd = 0.0
                u.blocked_enemy_ids.clear()
                deploy_counter += 1
                u.deploy_order = deploy_counter
                if u.is_trap:
                    u.trap_stock -= 1
                if t > peak_dp_wait and not u.is_token and u.deploy_count == 1:
                    peak_dp_wait = t
                if len(events) < 60 and not u.is_trap:
                    if u.deploy_count > 1 and not u.is_token:
                        ev_kind = "REDEPLOY"
                        tag = f"재배치 ({u.deploy_count}회)"
                    else:
                        ev_kind = "DEPLOY"
                        tag = "소환 배치" if u.is_token else f"#{deploy_counter} 배치"
                    cost_txt = "DP 0" if req_cost <= 0.0 else f"DP -{req_cost:.0f}"
                    events.append(
                        SimEvent(
                            round(t, 1),
                            ev_kind,
                            u.label,
                            (u.hint.col, u.hint.row),
                            f"{tag} ({cost_txt})",
                        )
                    )
            else:
                # Wait for DP for the next queued operator before spending DP on later units
                if not u.is_token:
                    break

        # 4) Ally tile effects, shields, talent/global regen, SP aura & auto skill activation
        stealth_reveal_cells: set[tuple[int, int]] = set()
        deployed_allies = [a for a in allies if a.deployed]
        global_aura_hps = 0.0
        max_sp_aura = 0.0
        for a in deployed_allies:
            if a.is_trap:
                continue
            if a.global_regen_hps > 0.0:
                global_aura_hps += a.global_regen_hps
            if a.sp_aura_bonus > max_sp_aura:
                max_sp_aura = a.sp_aura_bonus
            if a.can_stealth_reveal:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        stealth_reveal_cells.add((a.hint.row + dr, a.hint.col + dc))
                for pt in a.base_cells:
                    stealth_reveal_cells.add(pt)

        def _ally_eff_def(al: _AllyUnit) -> float:
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            d_val = (al.active_def if sk_on_al else al.base_def) * al.tile_def_mult
            if al.def_debuff_left > 0.0 and al.def_debuff_pct > 0.0:
                d_val *= max(0.10, 1.0 - al.def_debuff_pct)
            if al.is_mon3tr and al.owner_uid >= 0:
                kal = allies[al.owner_uid]
                if (not kal.deployed) or ((al.hint.row, al.hint.col) not in kal.base_cells):
                    d_val = 0.0
            return d_val

        def _apply_damage_to_ally(
            al: _AllyUnit,
            raw_atk: float,
            dmg_type: str,
            *,
            attacker: _EnemyUnit | None = None,
            cur_t: float = 0.0,
        ) -> None:
            if al.is_trap or not al.deployed:
                return
            # 1) Invulnerability startup (e.g., Mudrock S3 10s sleep)
            if al.skill_invuln_left > 0.0:
                return
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            # 2) Hit-blocking Shield stacks (e.g., Mudrock T1, Nian T2, Archetto T1)
            if al.shield_stacks > 0:
                al.shield_stacks -= 1
                if al.shield_break_heal_ratio > 0.0:
                    al.hp = min(al.max_hp, al.hp + al.max_hp * al.shield_break_heal_ratio)
                if al.shield_break_sp > 0.0 and not sk_on_al and al.sp_cost > 0.0:
                    al.sp = min(al.sp_cost, al.sp + al.shield_break_sp)
                return

            eff_def = 0.0 if dmg_type == "ARTS" else _ally_eff_def(al)
            dmg = _calc_damage(raw_atk, dmg_type, eff_def, al.res)
            # 3) Damage reduction (general + race-specific + active skill) & deterministic dodge
            if dmg_type != "TRUE":
                if al.dmg_reduction > 0.0:
                    dmg *= max(0.20, 1.0 - al.dmg_reduction)
                if (
                    al.race_dmg_reduction > 0.0
                    and attacker is not None
                    and any(al.race_dmg_reduction_tag in r for r in attacker.spec.races)
                ):
                    dmg *= max(0.20, 1.0 - al.race_dmg_reduction)
                if sk_on_al and al.skill_dmg_reduction > 0.0:
                    dmg *= max(0.20, 1.0 - al.skill_dmg_reduction)
                if al.dodge_prob > 0.0:
                    dmg *= max(0.25, 1.0 - al.dodge_prob)

            # 4) Absorb Barrier (e.g., Penance T1 + T2 Arts thorns reflect)
            if al.barrier_hp > 0.0:
                if al.barrier_thorns_atk_scale > 0.0 and attacker is not None and attacker.alive:
                    thorns_dmg = _calc_damage(
                        al.base_atk * al.barrier_thorns_atk_scale,
                        "ARTS",
                        0.0,
                        attacker.spec.magic_resistance,
                    )
                    attacker.hp -= thorns_dmg
                if al.barrier_hp >= dmg:
                    al.barrier_hp -= dmg
                    dmg = 0.0
                else:
                    dmg -= al.barrier_hp
                    al.barrier_hp = 0.0

            al.hp -= dmg

            # 5) Defensive SP recovery (e.g., Mudrock S2, Liskarm, Penance S3)
            if al.sp_type == "INCREASE_WHEN_TAKEN_DAMAGE" and not sk_on_al and al.sp_cost > 0.0:
                al.sp = min(al.sp_cost, al.sp + 1.0)

            # 6) Undying / Lethal survival (e.g., Specter S2, Surtr T2)
            if al.hp <= 0.0:
                if (sk_on_al and al.skill_undying) or al.undying_left > 0.0:
                    al.hp = 1.0
                elif al.talent_undying_duration > 0.0 and not al.undying_triggered:
                    al.undying_triggered = True
                    al.undying_left = al.talent_undying_duration
                    al.hp = 1.0
                    if len(events) < 60:
                        events.append(
                            SimEvent(round(cur_t, 1), "SKILL", al.label, (al.hint.col, al.hint.row), f"불사 발동 ({al.talent_undying_duration:.0f}s)")
                        )

        for a in deployed_allies:
            if a.is_trap:
                continue
            if a.def_debuff_left > 0.0:
                a.def_debuff_left = max(0.0, a.def_debuff_left - dt)
                if a.def_debuff_left <= 0.0:
                    a.def_debuff_pct = 0.0
            if a.skill_invuln_left > 0.0:
                a.skill_invuln_left = max(0.0, a.skill_invuln_left - dt)
            if a.stun_left > 0.0:
                a.stun_left = max(0.0, a.stun_left - dt)
                if a.blocked_enemy_ids:
                    for eid in list(a.blocked_enemy_ids):
                        en_b = enemy_by_eid.get(eid)
                        if en_b is not None and en_b.blocked_by_uid == a.uid:
                            en_b.blocked_by_uid = -1
                    a.blocked_enemy_ids.clear()

            # Periodic Shield regeneration (e.g., Mudrock T1: +1 shield every 9s up to max 3)
            if a.shield_interval > 0.0 and a.shield_stacks < a.shield_max_stacks:
                a.shield_timer -= dt
                if a.shield_timer <= 1e-6:
                    a.shield_stacks = min(a.shield_max_stacks, a.shield_stacks + 1)
                    a.shield_timer = a.shield_interval

            sk_on_now = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            # Self-regen + unblocked regen + global aura regen (heals even unhealable ops!) + skill regen
            unblk_hps = a.unblocked_regen_hps if not a.blocked_enemy_ids else 0.0
            sk_hps = a.skill_regen_hps if sk_on_now else 0.0
            total_hps = a.tile_regen_hps + a.self_hps + unblk_hps + global_aura_hps + sk_hps
            if total_hps > 0.0:
                a.hp = min(a.max_hp, a.hp + total_hps * dt)
            if a.tile_hazard_dps > 0.0 and a.skill_invuln_left <= 0.0:
                a.hp -= a.tile_hazard_dps * dt
            if sk_on_now and a.skill_hp_drain_hps > 0.0:
                a.hp -= a.skill_hp_drain_hps * dt
                if a.hp <= 0.0:
                    if a.skill_undying or a.undying_left > 0.0:
                        a.hp = 1.0
                    elif a.talent_undying_duration > 0.0 and not a.undying_triggered:
                        a.undying_triggered = True
                        a.undying_left = a.talent_undying_duration
                        a.hp = 1.0

            # Undying timer expiration (e.g., Surtr T2 forced retreat after 9s)
            if a.undying_left > 0.0:
                a.undying_left = max(0.0, a.undying_left - dt)
                if a.undying_left <= 0.0:
                    a.hp = 0.0

            # Active skill zone DPS (continuous AoE damage around self)
            if sk_on_now and a.skill_zone_dps_ratio > 0.0:
                z_dmg = a.active_atk * a.skill_zone_dps_ratio * dt
                for e in live_enemies:
                    if not e.alive or e.invisible or e.revive_invuln > 0.0:
                        continue
                    if (int(round(e.row)), int(round(e.col))) in a.skill_cells:
                        e.hp -= _calc_damage(z_dmg, a.active_damage_type, e.spec.defense, e.spec.magic_resistance)

            # Skill timer & authentic SP regeneration
            if a.skill_left > 0.0:
                a.skill_left = max(0.0, a.skill_left - dt)
                if a.dp_gen_amount > 0.0 and a.duration > 0.0:
                    dp = min(max_dp, dp + (a.dp_gen_amount / a.duration) * dt)
                if a.skill_left <= 0.0 and a.skill_hp_applied > 0.0:
                    a.max_hp = max(300.0, a.max_hp - a.skill_hp_applied)
                    a.hp = min(a.hp, a.max_hp)
                    a.skill_hp_applied = 0.0
            elif a.ammo_left > 0:
                # Ammo skill stays armed until all rounds are fired (no SP regen while loaded)
                pass
            elif not a.infinite_on and a.sp_cost > 0.0:
                if a.sp_type == "INCREASE_WITH_TIME":
                    a.sp = min(a.sp_cost, a.sp + dt * (1.0 + max_sp_aura))
                if a.sp >= a.sp_cost:
                    # Trigger skill if Vanguard DP gen, infinite toggle, injured ally in range, or enemy in skill range
                    should_cast = False
                    if a.dp_gen_amount > 0.0 or a.is_infinite:
                        should_cast = True
                    elif a.is_pure_heal:
                        should_cast = any(
                            (not al.is_trap)
                            and (not al.cannot_be_healed_by_allies)
                            and (al.hint.row, al.hint.col) in a.skill_cells
                            and al.hp < al.max_hp * 0.85
                            for al in deployed_allies
                        )
                    elif not a.is_power_strike:
                        should_cast = any(
                            (not e.invisible)
                            and e.revive_invuln <= 0.0
                            and (int(round(e.row)), int(round(e.col))) in a.skill_cells
                            and (not a.ground_only or e.spec.motion != "FLY")
                            for e in live_enemies
                        )
                    if should_cast:
                        a.sp = 0.0
                        a.has_cast_skill = True
                        if a.skill_hp_bonus > 0.0 and a.skill_hp_applied <= 0.0:
                            a.max_hp += a.skill_hp_bonus
                            a.hp += a.skill_hp_bonus
                            a.skill_hp_applied = a.skill_hp_bonus
                        if a.skill_cast_heal_ratio > 0.0:
                            a.hp = min(a.max_hp, a.hp + a.max_hp * a.skill_cast_heal_ratio)
                        if a.skill_cast_barrier_ratio > 0.0:
                            cap_b = a.max_hp * max(a.barrier_max_ratio, a.skill_cast_barrier_ratio, 3.0)
                            a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.skill_cast_barrier_ratio)
                        if a.skill_invuln_startup > 0.0:
                            a.skill_invuln_left = a.skill_invuln_startup
                        if a.is_ammo_skill and a.ammo_max > 0:
                            a.ammo_left = a.ammo_max
                        elif a.is_infinite:
                            a.infinite_on = True
                        elif a.duration > 0.0:
                            a.skill_left = a.duration
                        elif a.dp_gen_amount > 0.0:
                            dp = min(max_dp, dp + a.dp_gen_amount)

        def _damage_enemy(en: _EnemyUnit, raw_dmg: float, dmg_type: str) -> None:
            dmg_eff = raw_dmg
            if dmg_type == "PHYSICAL":
                dmg_eff *= float(en.spec.phys_hitrate)
            elif dmg_type == "ARTS":
                dmg_eff *= float(en.spec.arts_hitrate)
            if dmg_type != "TRUE" and en.spec.damage_reduction > 0.0 and en.silenced_left <= 0.0:
                dmg_eff *= max(0.15, 1.0 - float(en.spec.damage_reduction))
            if en.barrier_hp > 0.0:
                if en.barrier_hp >= dmg_eff:
                    en.barrier_hp -= dmg_eff
                    return
                dmg_eff -= en.barrier_hp
                en.barrier_hp = 0.0
            en.hp -= dmg_eff

        # 5) Enemy movement, regen, aura DPS, blocking (block_cost/unblockable/blink/charge) & trap triggers
        for e in live_enemies:
            if e.silenced_left > 0.0:
                e.silenced_left = max(0.0, e.silenced_left - dt)
            if e.slow_left > 0.0:
                e.slow_left = max(0.0, e.slow_left - dt)
            if e.blink_cd > 0.0:
                e.blink_cd = max(0.0, e.blink_cd - dt)
            if e.stun_cd > 0.0:
                e.stun_cd = max(0.0, e.stun_cd - dt)
            if e.revive_invuln > 0.0:
                e.revive_invuln = max(0.0, e.revive_invuln - dt)
                # Smoothly refill Boss HP 0% -> 100% during immobile invulnerable Phase 2 transition
                if e.revive_invuln_total > 0.0:
                    prog = 1.0 - (e.revive_invuln / e.revive_invuln_total)
                    e.hp = max(1.0, min(e.max_hp, e.max_hp * prog))
                if e.revive_invuln <= 0.0:
                    e.hp = e.max_hp
                continue

            # Enemy passive HP regen (attributes.hpRecoveryPerSec)
            if e.spec.hp_recovery_per_sec > 0.0 and e.hp < e.max_hp:
                e.hp = min(e.max_hp, e.hp + e.spec.hp_recovery_per_sec * dt)

            # Enemy periodic aura DPS (e.g., Patriot burning aura, Emperor's Blade)
            if e.spec.aura_dps > 0.0 and e.spec.aura_radius > 0.0 and not e.invisible and e.silenced_left <= 0.0:
                a_rad = e.spec.aura_radius + 0.25
                a_dmg_t = "TRUE" if e.spec.deals_true_damage else "ARTS"
                for al in deployed_allies:
                    if (not al.is_trap) and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= a_rad:
                        _apply_damage_to_ally(al, e.spec.aura_dps * dt, a_dmg_t, attacker=e, cur_t=t)

            # Release dead/undeployed blocker
            if e.blocked_by_uid >= 0:
                blk_u = allies[e.blocked_by_uid]
                if not blk_u.deployed:
                    e.blocked_by_uid = -1

            # Check trap trigger on current tile
            cur_rc = (int(round(e.row)), int(round(e.col)))
            if e.spec.motion != "FLY" and not e.invisible:
                for a in deployed_allies:
                    if a.is_trap and (a.hint.row, a.hint.col) == cur_rc:
                        dmg = _calc_damage(a.base_atk, a.damage_type, e.spec.defense, e.spec.magic_resistance)
                        e.hp -= dmg
                        e.slow_left = max(e.slow_left, 3.0)
                        a.deployed = False
                        a.cooldown_left = 4.0
                        break

            # If blocked, stay halted on blocker tile
            if e.blocked_by_uid >= 0:
                continue

            # Brief ranged firing halt (stops while launching ranged/grenade volleys)
            if e.firing_halt_left > 0.0:
                e.firing_halt_left = max(0.0, e.firing_halt_left - dt)
                continue

            # Move along route steps
            if e.wait_left > 0.0:
                e.wait_left = max(0.0, e.wait_left - dt)
                if e.wait_left <= 0.0:
                    e.invisible = False
                continue

            # Authentic Arknights engine physics: 1.0 moveSpeed = 0.5 tiles/sec (2.0s per tile)
            if e.spec.charge_speed_bonus > 0.0 and e.silenced_left <= 0.0:
                e.charge_time = min(6.0, e.charge_time + dt)
            charge_spd = (
                e.spec.charge_speed_bonus * 0.5 * min(1.0, e.charge_time / 4.0)
                if e.spec.charge_speed_bonus > 0.0
                else 0.0
            )
            speed = (max(0.08, float(e.spec.move_speed) * 0.5) + charge_spd) * (0.55 if e.slow_left > 0.0 else 1.0)
            move_rem = speed * dt
            while move_rem > 1e-6 and e.step_idx < len(e.route.steps) - 1:
                nxt = e.route.steps[e.step_idx + 1]
                if nxt.teleport_jump:
                    e.col = nxt.col
                    e.row = nxt.row
                    e.step_idx += 1
                    e.wait_left = nxt.wait_sec
                    e.invisible = nxt.wait_sec > 0.0
                    break
                dx = nxt.col - e.col
                dy = nxt.row - e.row
                seg_d = math.hypot(dx, dy)
                if seg_d <= move_rem + 1e-6:
                    e.col = nxt.col
                    e.row = nxt.row
                    e.step_idx += 1
                    move_rem -= seg_d
                    if nxt.wait_sec > 0.0:
                        e.wait_left = nxt.wait_sec
                        break
                else:
                    e.col += (dx / seg_d) * move_rem
                    e.row += (dy / seg_d) * move_rem
                    move_rem = 0.0

                # Try blocking on newly entered tile (ground enemies only; honors block_cost=0 unblockable, multi-block, blink & charge!)
                if e.spec.motion != "FLY" and not e.invisible and e.spec.block_cost > 0:
                    er, ec = int(round(e.row)), int(round(e.col))
                    for a in deployed_allies:
                        if a.is_ranged or a.is_trap or a.stun_left > 0.0 or a.hint.row != er or a.hint.col != ec:
                            continue
                        a_blk = a.active_block if (a.skill_left > 0.0 or a.infinite_on or a.ammo_left > 0) else a.base_block
                        a.blocked_enemy_ids = [
                            eid for eid in a.blocked_enemy_ids if eid in enemy_by_eid and enemy_by_eid[eid].alive
                        ]
                        used_blk = sum(max(1, enemy_by_eid[eid].spec.block_cost) for eid in a.blocked_enemy_ids)
                        if used_blk + e.spec.block_cost <= a_blk:
                            # Blink / dash past blocker (e.g., Crownslayer)
                            if e.spec.blink_dist > 0.0 and e.blink_cd <= 0.0 and e.silenced_left <= 0.0:
                                e.blink_cd = max(5.0, float(e.spec.blink_cooldown or 15.0))
                                blink_rem = float(e.spec.blink_dist)
                                while blink_rem > 1e-6 and e.step_idx < len(e.route.steps) - 1:
                                    b_nxt = e.route.steps[e.step_idx + 1]
                                    if b_nxt.teleport_jump:
                                        break
                                    bdx = b_nxt.col - e.col
                                    bdy = b_nxt.row - e.row
                                    bseg = math.hypot(bdx, bdy)
                                    if bseg <= blink_rem + 1e-6:
                                        e.col, e.row = b_nxt.col, b_nxt.row
                                        e.step_idx += 1
                                        blink_rem -= bseg
                                    else:
                                        e.col += (bdx / bseg) * blink_rem
                                        e.row += (bdy / bseg) * blink_rem
                                        blink_rem = 0.0
                                if len(events) < 60:
                                    events.append(
                                        SimEvent(round(t, 1), "BLINK", e.spec.name, (ec, er), f"{a.label} 저지 돌파 (점멸)")
                                    )
                                move_rem = 0.0
                                break

                            # Charge collision impact (e.g., Sarkaz Lancer)
                            if e.charge_time >= 1.5 and e.spec.charge_atk_scale > 1.0:
                                c_dmg_t = "TRUE" if e.spec.deals_true_damage else ("ARTS" if e.spec.deals_arts else "PHYSICAL")
                                _apply_damage_to_ally(
                                    a,
                                    float(e.spec.atk) * float(e.spec.charge_atk_scale),
                                    c_dmg_t,
                                    attacker=e,
                                    cur_t=t,
                                )
                            e.charge_time = 0.0
                            a.blocked_enemy_ids.append(e.eid)
                            e.blocked_by_uid = a.uid
                            e.col = float(a.hint.col)
                            e.row = float(a.hint.row)
                            move_rem = 0.0
                            break

            # Reached defense goal?
            if e.step_idx >= len(e.route.steps) - 1 and e.wait_left <= 0.0 and e.blocked_by_uid < 0:
                e.alive = False
                e.leaked = True
                leaked += 1
                life_points = max(0, life_points - max(1, e.spec.life_point_reduce))
                events.append(
                    SimEvent(
                        round(t, 1),
                        "LEAK",
                        e.spec.name,
                        (int(round(e.col)), int(round(e.row))),
                        f"방어선 돌파 (남은 HP {life_points}/{max_lp})",
                    )
                )

        # 6) Ally attacks & healing
        for a in deployed_allies:
            if a.is_trap:
                continue
            a.atk_cd = max(0.0, a.atk_cd - dt)
            if a.atk_cd > 0.0:
                continue

            sk_on = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            # Stunned, invulnerability startup (Mudrock S3 sleep), or Flagbearer stops_attacking
            if a.stun_left > 0.0 or a.skill_invuln_left > 0.0 or (sk_on and a.skill_stops_attacking):
                continue

            ps_trigger = a.is_power_strike and a.sp_cost > 0.0 and a.sp >= a.sp_cost
            use_active = sk_on or ps_trigger
            cur_cells = a.skill_cells if use_active else a.base_cells
            cur_atk = (a.active_atk if use_active else a.base_atk) * a.talent_crit_mult
            cur_bat = a.active_bat if use_active else a.base_bat
            # Dynamic ASPD bonuses: Musha berserk HP-loss ASPD + Reaper on-kill ASPD stacks
            dyn_aspd = 0.0
            if a.berserk_max_aspd > 0.0:
                hp_r = max(a.berserk_min_hp_ratio, min(1.0, a.hp / max(1.0, a.max_hp)))
                span = max(0.05, 1.0 - a.berserk_min_hp_ratio)
                dyn_aspd += a.berserk_max_aspd * ((1.0 - hp_r) / span)
            if a.kill_aspd_stacks > 0 and a.on_kill_aspd_step > 0.0:
                dyn_aspd += a.kill_aspd_stacks * a.on_kill_aspd_step
            if dyn_aspd > 0.0:
                cur_bat = max(0.20, cur_bat / (1.0 + dyn_aspd / 100.0))

            cur_targets = a.active_targets if use_active else a.base_targets
            cur_dmg_t = a.active_damage_type if use_active else a.damage_type

            # Summon / Mon3tr synergy when owner's skill is active
            if a.is_token and a.owner_uid >= 0:
                owner = allies[a.owner_uid]
                if owner.deployed and (owner.skill_left > 0.0 or owner.infinite_on or owner.ammo_left > 0):
                    if a.is_mon3tr:
                        if owner.hint.loadout.skill_slot == 3:
                            cur_atk *= 2.40
                            cur_dmg_t = "TRUE"
                        elif owner.hint.loadout.skill_slot == 2:
                            cur_atk *= 1.75
                            cur_targets = max(cur_targets, 3)
                        else:
                            cur_atk *= 1.25
                    else:
                        cur_atk *= 1.35

            if a.is_pure_heal or (a.is_hybrid_heal and cur_dmg_t == "HEAL"):
                # Heal most injured healable allies inside exact range grid (skip unhealable Juggernaut/Musha/Reaper!)
                inj = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.hp < al.max_hp
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj:
                    if a.is_kaltsit:
                        inj.sort(key=lambda al: (0 if (al is a or al.is_mon3tr) else 1, al.hp / al.max_hp))
                    else:
                        inj.sort(key=lambda al: al.hp / al.max_hp)
                    for tgt in inj[:cur_targets]:
                        tgt.hp = min(tgt.max_hp, tgt.hp + cur_atk)
                    a.atk_cd = cur_bat
                    if ps_trigger:
                        a.sp = 0.0
                    elif a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                        a.sp = min(a.sp_cost, a.sp + 1.0)
                continue

            # Find valid enemies inside exact range grid
            in_range: list[_EnemyUnit] = []
            for e in live_enemies:
                if not e.alive or e.invisible or e.revive_invuln > 0.0:
                    continue
                if a.ground_only and e.spec.motion == "FLY":
                    continue
                erc = (int(round(e.row)), int(round(e.col)))
                if erc not in cur_cells:
                    continue
                # Stealth check: unblocked stealth enemies require reveal aura
                if e.spec.is_stealth and e.blocked_by_uid < 0 and erc not in stealth_reveal_cells:
                    continue
                in_range.append(e)

            if not in_range:
                continue

            # Arknights authentic target priority: blocked by self -> air_priority -> enemy taunt -> closest to defense goal
            in_range.sort(
                key=lambda e: (
                    0 if e.blocked_by_uid == a.uid else 1,
                    0 if (a.air_priority and e.spec.motion == "FLY") else 1,
                    -(0 if e.revived_once else int(e.spec.taunt_level)),
                    e.remaining_steps,
                )
            )
            hits_n = a.hit_count if use_active else 1
            hit_targets = in_range[:cur_targets]
            for tgt in hit_targets:
                eff_atk = cur_atk * (a.tile_air_atk_mult if tgt.spec.motion == "FLY" else 1.0)
                # Lord ranged basic attack penalty (80% ATK when not blocking target & skill inactive)
                if a.lord_ranged_penalty and not use_active and tgt.blocked_by_uid != a.uid:
                    eff_atk *= 0.80

                # Apply enemy refraction (+RES unless silenced), talent DEF/RES ignore & active skill DEF/RES shred
                eff_e_def = max(0.0, float(tgt.spec.defense) - a.talent_def_ignore_flat)
                refrac = float(tgt.spec.refraction_res) if tgt.silenced_left <= 0.0 else 0.0
                eff_e_res = min(95.0, max(0.0, float(tgt.spec.magic_resistance) + refrac - a.talent_res_ignore_flat))
                if use_active:
                    if a.skill_def_shred_flat > 0.0 or a.skill_def_shred_pct > 0.0:
                        eff_e_def = max(0.0, (eff_e_def - a.skill_def_shred_flat) * (1.0 - a.skill_def_shred_pct))
                    if a.skill_res_shred_flat > 0.0 or a.skill_res_shred_pct > 0.0:
                        eff_e_res = max(0.0, (eff_e_res - a.skill_res_shred_flat) * (1.0 - a.skill_res_shred_pct))

                dmg = _calc_damage(eff_atk, cur_dmg_t, eff_e_def, eff_e_res) * hits_n
                was_alive = tgt.hp > 0.0
                _damage_enemy(tgt, dmg, cur_dmg_t)
                if a.dp_on_hit > 0.0:
                    dp = min(max_dp, dp + a.dp_on_hit)
                if was_alive and tgt.hp <= 0.0:
                    if a.dp_on_kill > 0.0:
                        dp = min(max_dp, dp + a.dp_on_kill)
                    if a.barrier_on_kill_ratio > 0.0:
                        cap_b = a.max_hp * max(a.barrier_max_ratio, 1.0)
                        a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.barrier_on_kill_ratio)
                    if a.on_kill_aspd_step > 0.0 and a.kill_aspd_stacks < a.on_kill_aspd_max_stacks:
                        a.kill_aspd_stacks += 1
                if a.can_silence and tgt.spec.has_silenceable_ability and not tgt.spec.silence_immune:
                    tgt.silenced_left = max(tgt.silenced_left, 5.0)
                # Shift specialist instant pit-kill check for light enemies next to a hole
                if a.can_shift and tgt.spec.motion != "FLY" and tgt.spec.mass_level <= 2 and hole_set:
                    tr_i, tc_i = int(round(tgt.row)), int(round(tgt.col))
                    if any(abs(tr_i - hr) + abs(tc_i - hc) <= 1 for hr, hc in hole_set):
                        tgt.hp = 0.0
                        if len(events) < 40:
                            events.append(
                                SimEvent(round(t, 1), "PIT_KILL", a.label, (tc_i, tr_i), f"{tgt.spec.name} 구멍 낙사")
                            )

            # Trait flat lifesteal on attack (Musha +70 HP/attack, Reaper +50 HP per enemy hit up to block_cnt)
            if a.lifesteal_flat_per_hit > 0.0 and hit_targets:
                heal_hits = min(len(hit_targets), a.lifesteal_max_targets)
                a.hp = min(a.max_hp, a.hp + a.lifesteal_flat_per_hit * heal_hits)

            if a.is_hybrid_heal:
                # Hybrid damage+heal (e.g., Incantation Medic / Guardian) heals lowest-HP healable ally in range
                inj = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.hp < al.max_hp
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj:
                    inj.sort(key=lambda al: al.hp / al.max_hp)
                    inj[0].hp = min(inj[0].max_hp, inj[0].hp + cur_atk * 0.5)

            a.atk_cd = cur_bat
            if a.ammo_left > 0:
                a.ammo_left -= 1
                if a.ammo_left <= 0 and a.skill_hp_applied > 0.0:
                    a.max_hp = max(300.0, a.max_hp - a.skill_hp_applied)
                    a.hp = min(a.hp, a.max_hp)
                    a.skill_hp_applied = 0.0
            elif ps_trigger:
                a.sp = 0.0
                a.has_cast_skill = True
                # Power Strike instant self-heal / barrier (e.g., Mudrock S2 heals 30% max HP on every spin!)
                if a.skill_cast_heal_ratio > 0.0:
                    a.hp = min(a.max_hp, a.hp + a.max_hp * a.skill_cast_heal_ratio)
                if a.skill_cast_barrier_ratio > 0.0:
                    cap_b = a.max_hp * max(a.barrier_max_ratio, a.skill_cast_barrier_ratio, 3.0)
                    a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.skill_cast_barrier_ratio)
            elif a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                a.sp = min(a.sp_cost, a.sp + 1.0)

        # 7) Process enemy deaths, Phase 2 revives & death explosions
        for e in live_enemies:
            if not e.alive or e.hp > 0.0:
                continue
            if e.spec.has_phase_revive and not e.revived_once:
                e.revived_once = True
                # Release blocker during invulnerable Phase 2 transition (authentic Arknights)
                if e.blocked_by_uid >= 0:
                    blk_u = allies[e.blocked_by_uid]
                    if e.eid in blk_u.blocked_enemy_ids:
                        blk_u.blocked_enemy_ids.remove(e.eid)
                    e.blocked_by_uid = -1
                rev_dur = max(3.0, float(e.spec.phase_revive_duration or 5.0))
                e.revive_invuln = rev_dur
                e.revive_invuln_total = rev_dur
                e.hp = max(1.0, e.max_hp * 0.01)
                events.append(
                    SimEvent(
                        round(t, 1),
                        "REVIVE",
                        e.spec.name,
                        (int(round(e.col)), int(round(e.row))),
                        f"2페이즈 전환 (무적·부동 {rev_dur:.0f}s)",
                    )
                )
                continue
            e.alive = False
            killed += 1
            if e.blocked_by_uid >= 0:
                blk_u = allies[e.blocked_by_uid]
                if e.eid in blk_u.blocked_enemy_ids:
                    blk_u.blocked_enemy_ids.remove(e.eid)
                e.blocked_by_uid = -1
            if e.spec.level_type == "BOSS":
                events.append(
                    SimEvent(round(t, 1), "BOSS_KILL", e.spec.name, (int(round(e.col)), int(round(e.row))), "보스 처치")
                )
            # Exact death explosion (boom.atk_scale / Originium spider) unless silenced
            boom_scale = float(e.spec.death_boom_atk_scale)
            if boom_scale <= 0.0 and "사망효과" in e.spec.gimmick_tags:
                boom_scale = 2.2
            if boom_scale > 0.0 and e.silenced_left <= 0.0:
                b_rad = max(1.0, float(e.spec.death_boom_radius or 1.45)) + 0.1
                for al in deployed_allies:
                    if (not al.is_trap) and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= b_rad:
                        _apply_damage_to_ally(al, e.spec.atk * boom_scale, "ARTS", attacker=e, cur_t=t)

            # Death-split / summon on death (e.g., Split Slugs, Dublinn, Mutated Spiders) unless silenced
            if e.spec.death_spawn_count > 0 and not e.is_spawned_child and e.silenced_left <= 0.0:
                child_spec = e.spec.model_copy(
                    update={
                        "name": f"{e.spec.name}(분열)",
                        "max_hp": max(200.0, e.spec.max_hp * 0.35),
                        "atk": max(50.0, e.spec.atk * 0.65),
                        "move_speed": min(2.2, e.spec.move_speed * 1.1),
                        "death_spawn_count": 0,
                        "has_phase_revive": False,
                        "block_cost": 1,
                    }
                )
                for _ci in range(e.spec.death_spawn_count):
                    enemies.append(
                        _EnemyUnit(
                            eid=next_eid,
                            spec=child_spec,
                            route=e.route,
                            col=e.col,
                            row=e.row,
                            hp=child_spec.max_hp,
                            max_hp=child_spec.max_hp,
                            step_idx=e.step_idx,
                            is_spawned_child=True,
                        )
                    )
                    next_eid += 1
                    total_enemies += 1

        # 8) Enemy attacks: melee vs ranged, splash AoE, DEF-down debuff, HP enrage & periodic AoE skills
        active_blasts = [(exp_t, b) for exp_t, b in active_blasts if exp_t > t]

        for e in live_enemies:
            if not e.alive or e.invisible or e.revive_invuln > 0.0:
                continue
            if e.spec.apply_way == "NONE" and e.spec.aoe_skill_radius <= 0.0:
                continue

            # Effective enemy ATK (HP-threshold enrage + Phase 2 revive bonus)
            eff_e_atk = float(e.spec.atk)
            if e.spec.enrage_hp_ratio > 0.0 and (e.hp / max(1.0, e.max_hp)) <= e.spec.enrage_hp_ratio:
                eff_e_atk *= 1.0 + e.spec.enrage_atk_bonus
            if e.revived_once:
                eff_e_atk *= 1.0 + float(e.spec.phase_revive_atk_bonus or 0.25)
            e_dmg_t = "TRUE" if e.spec.deals_true_damage else ("ARTS" if e.spec.deals_arts else "PHYSICAL")

            # (8a) Periodic Boss / Elite AoE Skills (e.g. FrostNova ArcticBlast, W C4)
            if e.spec.aoe_skill_radius > 0.0 and e.spec.aoe_skill_cooldown > 0.0:
                e.aoe_skill_cd = max(0.0, e.aoe_skill_cd - dt)
                if e.aoe_skill_cd <= 0.0:
                    s_rad = e.spec.aoe_skill_radius + 0.25
                    hit_allies = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= s_rad
                    ]
                    if hit_allies:
                        sk_atk = eff_e_atk * e.spec.aoe_skill_atk_scale
                        for al in hit_allies:
                            _apply_damage_to_ally(al, sk_atk, e_dmg_t, attacker=e, cur_t=t)
                        active_blasts.append(
                            (
                                t + 1.0,
                                SimFrameBlast(
                                    col=round(e.col, 2),
                                    row=round(e.row, 2),
                                    radius=e.spec.aoe_skill_radius,
                                    is_arts=(e_dmg_t == "ARTS"),
                                    actor=e.spec.name,
                                ),
                            )
                        )
                        e.aoe_skill_cd = e.spec.aoe_skill_cooldown
                        e.atk_cd = max(e.atk_cd, 1.0)
                        continue

            # (8b) Standard attack cycle (blocked -> melee single; unblocked RANGED/ALL -> ranged + splash AoE)
            e.atk_cd = max(0.0, e.atk_cd - dt)
            if e.atk_cd > 0.0:
                continue

            target_allies: list[_AllyUnit] = []
            is_ranged_shot = False
            if e.blocked_by_uid >= 0 and allies[e.blocked_by_uid].deployed:
                # Blocked enemies (including ALL like Skullshatterer) switch to melee single-target!
                target_allies = [allies[e.blocked_by_uid]]
                is_ranged_shot = False
            elif e.spec.apply_way in ("RANGED", "ALL") and e.spec.range_radius > 0.5:
                r_rad = float(e.spec.range_radius) + 0.35
                cands = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.tile_camouflage)
                    and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= r_rad
                ]
                if cands:
                    # Arknights aggro: highest taunt -> most recently deployed! (supports multi-target enemies!)
                    cands.sort(key=lambda al: (al.taunt, al.deploy_order), reverse=True)
                    target_allies = cands[: max(1, int(e.spec.multi_target_count))]
                    is_ranged_shot = True

            if target_allies:
                primary_ally = target_allies[0]
                if is_ranged_shot and e.spec.splash_radius > 0.0:
                    # Splash AoE hits primary target AND all allies within splash_radius (camouflage does NOT dodge splash!)
                    sp_r = float(e.spec.splash_radius) + 0.08
                    splash_victims = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and math.hypot(al.hint.col - primary_ally.hint.col, al.hint.row - primary_ally.hint.row) <= sp_r
                    ]
                    if primary_ally not in splash_victims:
                        splash_victims.append(primary_ally)
                    for al in splash_victims:
                        _apply_damage_to_ally(al, eff_e_atk, e_dmg_t, attacker=e, cur_t=t)
                        if e.spec.splash_def_down_pct > 0.0:
                            al.def_debuff_pct = max(al.def_debuff_pct, e.spec.splash_def_down_pct)
                            al.def_debuff_left = max(al.def_debuff_left, 5.0)
                    active_blasts.append(
                        (
                            t + 0.95,
                            SimFrameBlast(
                                col=float(primary_ally.hint.col),
                                row=float(primary_ally.hint.row),
                                radius=float(e.spec.splash_radius),
                                is_arts=(e_dmg_t == "ARTS"),
                                actor=e.spec.name,
                            ),
                        )
                    )
                else:
                    apply_stun = e.spec.stun_on_hit_sec > 0.0 and e.stun_cd <= 0.0 and e.silenced_left <= 0.0
                    for tgt_al in target_allies:
                        _apply_damage_to_ally(tgt_al, eff_e_atk, e_dmg_t, attacker=e, cur_t=t)
                        if apply_stun:
                            tgt_al.stun_left = max(tgt_al.stun_left, float(e.spec.stun_on_hit_sec))
                    if apply_stun:
                        e.stun_cd = max(4.0, float(e.spec.stun_skill_cooldown or 8.0))

                e.atk_cd = max(0.4, float(e.spec.base_attack_time))
                if is_ranged_shot and e.spec.range_radius <= 4.5:
                    # Pause briefly while firing ranged/grenade volleys without permanently soft-locking the map
                    e.firing_halt_left = min(1.4, e.atk_cd * 0.45)

        # 9) Process ally deaths / forced retreats
        for a in deployed_allies:
            if a.is_trap or a.hp > 0.0:
                continue
            _dismiss_unit(a, enemy_by_eid, voluntary=False, reason="전투 불능", cur_t=t)

        t += dt
        if t >= next_snap_t - 1e-6:
            _record_frame(t)
            next_snap_t += snapshot_interval

        # Stop early once all enemies have spawned and been resolved
        if next_spawn_idx >= total_enemies and all(not e.alive for e in enemies):
            break

    _record_frame(t)
    cleared = life_points > 0 and (killed + leaked >= total_enemies)
    if not cleared:
        stars = 0
    elif leaked == 0 and ally_deaths == 0:
        stars = 3
    elif leaked == 0:
        stars = 2
    else:
        stars = 1

    # Concise Korean diagnostic bottleneck summary
    first_leak = next((ev for ev in events if ev.kind == "LEAK"), None)
    first_down = next((ev for ev in events if ev.kind == "ALLY_DOWN"), None)
    ret_txt = f" · 전술퇴각 {retreats}회" if retreats > 0 else ""
    if cleared and stars == 3:
        summary = f"3★ 클리어 추정 ({t:.0f}초 · 처치 {killed}/{total_enemies} · 누수 0{ret_txt})"
    elif cleared:
        detail_bits = []
        if leaked > 0 and first_leak:
            detail_bits.append(f"누수 {leaked}체 (최초 {first_leak.time_sec:.0f}초 {first_leak.actor})")
        if ally_deaths > 0 and first_down:
            detail_bits.append(f"전투불능 {ally_deaths}회 (최초 {first_down.time_sec:.0f}초 {first_down.actor})")
        if retreats > 0:
            detail_bits.append(f"전술퇴각 {retreats}회")
        summary = f"{stars}★ 클리어 추정 ({t:.0f}초 · {' / '.join(detail_bits)})"
    else:
        cause = (
            f"{first_leak.time_sec:.0f}초 [{first_leak.actor}] 누수"
            if first_leak
            else "방어선 붕괴"
        )
        down_txt = f" · {first_down.time_sec:.0f}초 [{first_down.actor}] 전투불능" if first_down else ""
        summary = f"실패 추정 — {cause}{down_txt} (처치 {killed}/{total_enemies}, 누수 {leaked}{ret_txt})"

    return BattleSimResult(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        cleared=cleared,
        stars=stars,
        life_points_left=life_points,
        max_life_points=max_lp,
        enemies_killed=killed,
        total_enemies=total_enemies,
        leaked_count=leaked,
        ally_deaths=ally_deaths,
        duration_sec=round(t, 1),
        peak_dp_wait_sec=round(peak_dp_wait, 1),
        events=events,
        bottleneck_summary_kr=summary,
        frames=frames,
        retreats=retreats,
        deploy_order_labels=deploy_order_labels,
    )
