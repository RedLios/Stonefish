"""Verified Arknights combat damage formulas and attack interval calculations.

Damage rules (verified):
    - Physical:  max(0.05 * ATK, ATK - eff_DEF)  -> then * (1 + fragile) * (1 - dmg_reduction)
    - Arts:      max(0.05 * ATK, ATK * (1 - eff_RES/100)) -> then * (1 + fragile) * (1 - dmg_reduction)
    - True:      ATK * (1 + fragile)             (bypasses DEF, RES, dodge, sanctuary; amplified by Fragile)
    - Elemental: ATK * (1 + elemental_fragile)   (bypasses DEF, RES, general Fragile; only Elemental Fragility)
    - Heal:      ATK                             (unaffected by enemy DEF/RES/fragile)
    - Minimum 5% damage floor is evaluated right after DEF/RES mitigation, before external modifiers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

DamageType = Literal["PHYSICAL", "ARTS", "TRUE", "ELEMENTAL", "HEAL"]

MIN_DAMAGE_RATIO = 0.05
INTERNAL_FPS = 30.0
MIN_ASPD = 20.0
MAX_ASPD = 600.0

# Sub-professions whose basic attack deals Arts damage
ARTS_SUBPROFESSIONS: frozenset[str] = frozenset(
    {
        # All Caster branches
        "blastcaster",
        "chain",
        "corecaster",
        "funnel",
        "mystic",
        "phalanx",
        "primcaster",
        "soulcaster",
        "splashcaster",
        # Medic (Incantation Medic attacks with Arts to heal allies)
        "incantationmedic",
        # Supporter Arts branches
        "blessing",
        "ritualist",
        "slower",
        "summoner",
        "underminer",
        # Guard Arts Fighter
        "artsfghter",
    }
)

# Sub-professions whose basic action heals allies rather than damaging enemies
HEAL_SUBPROFESSIONS: frozenset[str] = frozenset(
    {
        "physician",
        "ringhealer",
        "healer",
        "wandermedic",
        "chainhealer",
        "watchman",
        "bard",
    }
)


def classify_basic_damage_type(
    profession: str,
    sub_profession_id: str,
    trait_description: str = "",
) -> DamageType:
    """Classify an operator's basic attack damage attribute (PHYSICAL / ARTS / HEAL)."""
    sp = (sub_profession_id or "").lower()
    if sp in ARTS_SUBPROFESSIONS:
        return "ARTS"
    if sp in HEAL_SUBPROFESSIONS:
        return "HEAL"

    # Defensive fallback for newly added future sub-professions
    if profession == "CASTER":
        return "ARTS"
    if "공격 시 마법 대미지" in trait_description or "광역 마법 대미지" in trait_description:
        return "ARTS"
    if profession == "MEDIC" or "아군 유닛의 HP 회복" in trait_description:
        return "HEAL"
    return "PHYSICAL"


def effective_attack_interval(
    base_attack_time: float,
    attack_speed: float = 100.0,
    *,
    bat_delta: float = 0.0,
    use_30fps_frames: bool = True,
) -> float:
    """Compute effective attack interval in seconds using Arknights ASPD & 30 FPS rounding."""
    eff_bat = max(0.05, float(base_attack_time) + float(bat_delta))
    eff_aspd = max(MIN_ASPD, min(MAX_ASPD, float(attack_speed)))
    raw_interval = eff_bat / (eff_aspd / 100.0)
    if not use_30fps_frames:
        return raw_interval
    frames = max(1, int(math.floor(raw_interval * INTERNAL_FPS + 0.5)))
    return frames / INTERNAL_FPS


def calculate_hit_damage(
    atk: float,
    damage_type: DamageType,
    *,
    enemy_def: float = 0.0,
    enemy_res: float = 0.0,
    def_flat_ignore: float = 0.0,
    def_pct_ignore: float = 0.0,
    res_flat_ignore: float = 0.0,
    res_pct_ignore: float = 0.0,
    fragile_pct: float = 0.0,
    elemental_fragile_pct: float = 0.0,
    dmg_reduction_pct: float = 0.0,
) -> float:
    """Calculate single-hit damage (or healing) under verified Arknights damage rules.

    Percentage modifiers (`def_pct_ignore`, `res_pct_ignore`, `fragile_pct`,
    `elemental_fragile_pct`, `dmg_reduction_pct`) are decimals (e.g., 0.30 for 30%).
    """
    atk_val = max(0.0, float(atk))
    if atk_val == 0.0:
        return 0.0

    fragile_mult = max(0.0, 1.0 + float(fragile_pct))
    elem_fragile_mult = max(0.0, 1.0 + float(elemental_fragile_pct))
    mitig_mult = max(0.0, 1.0 - max(0.0, min(1.0, float(dmg_reduction_pct))))

    if damage_type == "HEAL":
        return atk_val

    if damage_type == "TRUE":
        # Bypasses DEF, RES, dodge, sanctuary; amplified by general Fragile.
        return atk_val * fragile_mult

    if damage_type == "ELEMENTAL":
        # Bypasses DEF, RES, general Fragile; amplified ONLY by Elemental Fragility.
        return atk_val * elem_fragile_mult

    if damage_type == "ARTS":
        eff_res = max(
            0.0,
            (float(enemy_res) - float(res_flat_ignore))
            * max(0.0, 1.0 - float(res_pct_ignore)),
        )
        mitigated = atk_val * (1.0 - eff_res / 100.0)
        # 5% minimum damage floor applies before external Fragile / mitigation multipliers
        base_dmg = max(MIN_DAMAGE_RATIO * atk_val, mitigated)
        return base_dmg * fragile_mult * mitig_mult

    # PHYSICAL
    eff_def = max(
        0.0,
        (float(enemy_def) - float(def_flat_ignore))
        * max(0.0, 1.0 - float(def_pct_ignore)),
    )
    mitigated = atk_val - eff_def
    base_dmg = max(MIN_DAMAGE_RATIO * atk_val, mitigated)
    return base_dmg * fragile_mult * mitig_mult


def calculate_combat_dps(
    atk: float,
    base_attack_time: float,
    damage_type: DamageType,
    *,
    attack_speed: float = 100.0,
    enemy_def: float = 0.0,
    enemy_res: float = 0.0,
    fragile_pct: float = 0.0,
    elemental_fragile_pct: float = 0.0,
    dmg_reduction_pct: float = 0.0,
    use_30fps_frames: bool = True,
) -> tuple[float, float]:
    """Return (single_hit_damage, dps) for the given attack and enemy parameters."""
    hit = calculate_hit_damage(
        atk,
        damage_type,
        enemy_def=enemy_def,
        enemy_res=enemy_res,
        fragile_pct=fragile_pct,
        elemental_fragile_pct=elemental_fragile_pct,
        dmg_reduction_pct=dmg_reduction_pct,
    )
    interval = effective_attack_interval(
        base_attack_time,
        attack_speed=attack_speed,
        use_30fps_frames=use_30fps_frames,
    )
    return hit, hit / interval


@dataclass(frozen=True)
class EnemyBenchmarkResult:
    damage_type: DamageType
    hit_damage: float
    dps: float
    interval_sec: float
    hit_scratch_floor: bool


def evaluate_against_enemy(
    *,
    atk: float,
    base_attack_time: float,
    attack_speed: float,
    damage_type: DamageType,
    enemy_def: float = 0.0,
    enemy_res: float = 0.0,
    fragile_pct: float = 0.0,
    elemental_fragile_pct: float = 0.0,
) -> EnemyBenchmarkResult:
    """Evaluate an operator's live hit damage, DPS, and scratch-floor status vs an enemy."""
    interval = effective_attack_interval(base_attack_time, attack_speed=attack_speed)
    hit = calculate_hit_damage(
        atk,
        damage_type,
        enemy_def=enemy_def,
        enemy_res=enemy_res,
        fragile_pct=fragile_pct,
        elemental_fragile_pct=elemental_fragile_pct,
    )
    scratch = False
    if damage_type == "PHYSICAL":
        scratch = (atk - enemy_def) <= (MIN_DAMAGE_RATIO * atk)
    elif damage_type == "ARTS":
        scratch = (1.0 - enemy_res / 100.0) <= MIN_DAMAGE_RATIO

    return EnemyBenchmarkResult(
        damage_type=damage_type,
        hit_damage=round(hit, 2),
        dps=round(hit / interval, 2),
        interval_sec=round(interval, 4),
        hit_scratch_floor=scratch,
    )


# Sub-profession trait sets for clean, explicit domain modeling across all 71 branches
BLOCK_CLEAVE_SUBPROFESSIONS: frozenset[str] = frozenset({"centurion", "crusher", "pusher"})
RANGE_AOE_SUBPROFESSIONS: frozenset[str] = frozenset(
    {"reaper", "stalker", "reaperrange", "blastcaster"}
)
SPLASH_AOE_SUBPROFESSIONS: frozenset[str] = frozenset(
    {"aoesniper", "splashcaster", "bombarder", "fortress"}
)
NO_ALLY_HEAL_SUBPROFESSIONS: frozenset[str] = frozenset({"musha", "reaper", "unyield"})
HIGH_GROUND_MELEE_SUBPROFESSIONS: frozenset[str] = frozenset({"hookmaster", "pusher"})
TAKEOFF_SUBPROFESSIONS: frozenset[str] = frozenset({"skybreaker", "skywalker", "watchman"})
AIR_PRIORITY_SUBPROFESSIONS: frozenset[str] = frozenset(
    {"fastshot", "skybreaker", "skywalker"}
)
DEPLOYED_UNIT_SUBPROFESSIONS: frozenset[str] = frozenset(
    {"summoner", "tactician", "soulcaster", "craftsman", "traper", "alchemist"}
)


def resolve_subprofession_aoe(
    sub_id: str,
    *,
    block_cnt: int,
    range_tiles: int,
    trait_bb: dict[str, float],
    is_skill_active: bool = False,
) -> tuple[int, float]:
    """Return `(max_targets, effective_multi_factor)` implied by a sub-profession's innate trait.

    `effective_multi_factor` accounts for bounce decay (Chain Caster -15%, Chain Medic -25%)
    and Earthshaker 50% splash on adjacent enemies.
    """
    sp = (sub_id or "").lower()
    if sp in BLOCK_CLEAVE_SUBPROFESSIONS:
        t = max(1, int(block_cnt))
        return t, float(t)
    if sp in RANGE_AOE_SUBPROFESSIONS or (sp == "phalanx" and is_skill_active) or sp == "bard":
        t = min(6, max(3, int(range_tiles)))
        return t, float(t)
    if sp in SPLASH_AOE_SUBPROFESSIONS:
        return 3, 3.0
    if sp == "hammer":
        splash_scale = float(trait_bb.get("attack@atk_scale_2", 0.5))
        # Primary target (1.0x) + 2 adjacent splash targets (splash_scale each)
        return 3, round(1.0 + 2.0 * splash_scale, 4)
    if sp == "chain":
        n = max(1, int(round(trait_bb.get("attack@max_target", 4.0))))
        factor = sum(0.85**i for i in range(n))
        return n, round(factor, 4)
    if sp == "ringhealer":
        return 3, 3.0
    if sp == "chainhealer":
        n = max(1, int(round(trait_bb.get("attack@chain.max_target", 3.0))))
        decay = float(trait_bb.get("attack@chain.atk_scale", 0.75))
        factor = sum(decay**i for i in range(n))
        return n, round(factor, 4)
    return 1, 1.0


@dataclass(frozen=True)
class InactiveCombatEvaluation:
    """Operator combat and defense stats while their equipped skill is INACTIVE (off-skill)."""

    can_attack: bool
    damage_type: DamageType
    inactive_hp: float
    inactive_atk: float
    inactive_def: float
    inactive_res: float
    inactive_interval: float
    inactive_block: int
    inactive_hit_count: int
    inactive_max_targets: int
    inactive_hit_damage: float
    inactive_attack_damage: float
    inactive_single_dps: float
    inactive_multi_dps: float
    trait_self_hps: float
    cannot_be_healed: bool
    trait_evasion: float


def evaluate_inactive_state(
    op: object,
    *,
    enemy_def: float = 0.0,
    enemy_res: float = 0.0,
    fragile_pct: float = 0.0,
    elemental_fragile_pct: float = 0.0,
) -> InactiveCombatEvaluation:
    """Compute an operator's exact off-skill combat & defense baseline (all 71 branches)."""
    sub_id = str(getattr(op, "sub_profession_id", "") or "").lower()
    trait_bb: dict[str, float] = getattr(op, "trait_blackboard", None) or {}

    hp = float(op.effective_hp)
    atk = float(op.effective_atk)
    defense = float(op.effective_def)
    res = float(op.effective_magic_resistance)
    block = int(op.block_cnt)
    range_tiles = int(op.range_tiles)
    interval = effective_attack_interval(op.base_attack_time, attack_speed=op.attack_speed)
    dmg_type: DamageType = op.basic_damage_type

    cannot_be_healed = sub_id in NO_ALLY_HEAL_SUBPROFESSIONS
    trait_evasion = float(trait_bb.get("prob", 0.5)) if sub_id == "stalker" else 0.0
    trait_self_hps = 0.0
    if sub_id == "musha":
        trait_self_hps = float(trait_bb.get("value", 70.0)) / interval
    elif sub_id == "reaper":
        trait_self_hps = (float(trait_bb.get("value", 50.0)) * max(1, block)) / interval

    can_attack = True
    if sub_id == "librator":
        # Liberator Guards do NOT attack and have 0 block when skill is inactive
        can_attack = False
        block = 0
    elif sub_id == "phalanx":
        # Phalanx Casters do NOT attack off-skill, gaining +200% DEF and +20 RES
        can_attack = False
        def_bonus = float(trait_bb.get("def", 2.0))
        res_bonus = float(trait_bb.get("magic_resistance", 20.0))
        defense = defense * (1.0 + def_bonus)
        res = min(100.0, res + res_bonus)
    elif sub_id == "bard":
        # Bards do not attack enemies; passively heal all allies in range for 10% ATK/sec
        heal_ratio = float(trait_bb.get("attack@atk_to_hp_recovery_ratio", 0.10))
        passive_hps = round(atk * heal_ratio, 2)
        tgts, factor = resolve_subprofession_aoe(
            sub_id, block_cnt=block, range_tiles=range_tiles, trait_bb=trait_bb
        )
        return InactiveCombatEvaluation(
            can_attack=False,
            damage_type="HEAL",
            inactive_hp=round(hp, 1),
            inactive_atk=round(atk, 1),
            inactive_def=round(defense, 1),
            inactive_res=round(res, 1),
            inactive_interval=round(interval, 4),
            inactive_block=block,
            inactive_hit_count=1,
            inactive_max_targets=tgts,
            inactive_hit_damage=passive_hps,
            inactive_attack_damage=passive_hps,
            inactive_single_dps=passive_hps,
            inactive_multi_dps=round(passive_hps * factor, 2),
            trait_self_hps=passive_hps,
            cannot_be_healed=False,
            trait_evasion=0.0,
        )

    if not can_attack:
        return InactiveCombatEvaluation(
            can_attack=False,
            damage_type=dmg_type,
            inactive_hp=round(hp, 1),
            inactive_atk=round(atk, 1),
            inactive_def=round(defense, 1),
            inactive_res=round(res, 1),
            inactive_interval=round(interval, 4),
            inactive_block=block,
            inactive_hit_count=1,
            inactive_max_targets=1,
            inactive_hit_damage=0.0,
            inactive_attack_damage=0.0,
            inactive_single_dps=0.0,
            inactive_multi_dps=0.0,
            trait_self_hps=round(trait_self_hps, 2),
            cannot_be_healed=cannot_be_healed,
            trait_evasion=round(trait_evasion, 3),
        )

    # Sub-profession innate basic-attack multi-hit / multiplier physics
    hit_count = 1
    eff_hit_atk = atk
    if sub_id == "hunter":
        eff_hit_atk = atk * float(trait_bb.get("atk_scale", 1.2))

    primary_hit = calculate_hit_damage(
        eff_hit_atk,
        dmg_type,
        enemy_def=enemy_def,
        enemy_res=enemy_res,
        fragile_pct=fragile_pct,
        elemental_fragile_pct=elemental_fragile_pct,
    )

    if sub_id == "sword":
        # Swordmasters hit TWICE per basic attack (DEF subtracted independently on each hit)
        hit_count = 2
        attack_dmg = primary_hit * 2.0
    elif sub_id == "bombarder":
        # Flingers deal 100% primary + 50% aftershock (each mitigated independently)
        hit_count = 2
        aftershock_scale = float(trait_bb.get("attack@append_atk_scale", 0.5))
        aftershock_hit = calculate_hit_damage(
            atk * aftershock_scale,
            dmg_type,
            enemy_def=enemy_def,
            enemy_res=enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        attack_dmg = primary_hit + aftershock_hit
    elif sub_id == "funnel":
        # Mech-Accord Casters attack with body (100%) + locked-on Drone (ramped to max_atk_scale 110%)
        hit_count = 2
        drone_scale = float(trait_bb.get("max_atk_scale", 1.1))
        drone_hit = calculate_hit_damage(
            atk * drone_scale,
            dmg_type,
            enemy_def=enemy_def,
            enemy_res=enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        attack_dmg = primary_hit + drone_hit
    else:
        attack_dmg = primary_hit

    tgts, multi_factor = resolve_subprofession_aoe(
        sub_id, block_cnt=block, range_tiles=range_tiles, trait_bb=trait_bb
    )
    single_dps = attack_dmg / interval
    multi_dps = single_dps * multi_factor

    return InactiveCombatEvaluation(
        can_attack=True,
        damage_type=dmg_type,
        inactive_hp=round(hp, 1),
        inactive_atk=round(eff_hit_atk, 1),
        inactive_def=round(defense, 1),
        inactive_res=round(res, 1),
        inactive_interval=round(interval, 4),
        inactive_block=block,
        inactive_hit_count=hit_count,
        inactive_max_targets=tgts,
        inactive_hit_damage=round(primary_hit, 2),
        inactive_attack_damage=round(attack_dmg, 2),
        inactive_single_dps=round(single_dps, 2),
        inactive_multi_dps=round(multi_dps, 2),
        trait_self_hps=round(trait_self_hps, 2),
        cannot_be_healed=cannot_be_healed,
        trait_evasion=round(trait_evasion, 3),
    )


@dataclass(frozen=True)
class ActiveCombatEvaluation:
    """Operator active combat stats and enemy DPS benchmark under S0 or an active skill."""

    skill_slot: int  # 0 for basic attack, 1..3 for S1..S3
    skill_name: str
    damage_type: DamageType
    stops_attacking: bool
    active_hp: float
    active_atk: float
    active_atk_per_hit: float
    active_def: float
    active_res: float
    active_aspd: float
    active_bat: float
    active_interval: float
    active_block: int
    active_range_tiles: int
    hit_count: int
    max_targets: int
    hit_damage: float
    attack_damage: float
    single_target_dps: float
    multi_target_dps: float
    hit_scratch_floor: bool


CycleArchetype = Literal["PASSIVE", "INFINITE", "AMMO", "POWER_STRIKE", "TIMED"]


@dataclass(frozen=True)
class TokenCombatEvaluation:
    """Evaluated combat, tanking, and utility contribution of a loadout's linked token."""

    token_id: str
    name: str
    kind: str  # "COMBAT_SUMMON" | "TRAP" | "SUPPORT_DEVICE"
    damage_type: DamageType
    can_attack: bool
    is_skill_only: bool
    cost: int
    respawn_time: int
    base_hp: float
    active_hp: float
    base_def: float
    active_def: float
    base_res: float
    active_res: float
    block_cnt: int
    base_dps: float
    active_dps: float
    cycle_dps: float
    max_targets: int


def _is_trap_damage_skill(op: object, selected_skill: object | None, tok: object | None) -> bool:
    """Detect skills whose `atk_scale` describes TRAP detonation rather than operator basic attacks."""
    if selected_skill is None or tok is None or getattr(tok, "kind", "") != "TRAP":
        return False
    desc = getattr(selected_skill, "description", "") or ""
    m = selected_skill.modifiers
    if m.atk_pct != 0.0:
        return False
    return any(
        kw in desc
        for kw in ("함정 발동 시", "전술 함정 발동 시", "바둑돌 효과 발동 시", "광석 '킬러'", "지뢰는 적이 지나갈 때", "샴페인 폭탄")
    )


def evaluate_token_for_loadout(
    op: object,
    *,
    skill_slot: int = 0,
    uptime: float = 1.0,
    charge_sec: float = 0.0,
    enemy_def: float = 0.0,
    enemy_res: float = 0.0,
    fragile_pct: float = 0.0,
    elemental_fragile_pct: float = 0.0,
) -> TokenCombatEvaluation | None:
    """Evaluate the summon, trap, or support device linked to `(op, skill_slot)`."""
    if not hasattr(op, "token_for_skill"):
        return None
    tok = op.token_for_skill(skill_slot)
    if tok is None:
        return None

    selected_skill = None
    if skill_slot > 0:
        for s in getattr(op, "skills", []):
            if s.slot == skill_slot:
                selected_skill = s
                break

    sub_id = str(getattr(op, "sub_profession_id", "") or "").lower()
    char_id = str(getattr(op, "char_id", "") or "")

    # Check Layer 3 declarative override registry (lazy import to avoid circular import)
    from src.operators.skill_overrides import SKILL_SPECIAL_OVERRIDES

    override = (
        SKILL_SPECIAL_OVERRIDES.get(selected_skill.skill_id)
        if selected_skill is not None
        else None
    )

    # Dedicated TRAP detonation evaluation: trap scales off parent operator ATK per SP recharge cycle
    if tok.kind == "TRAP":
        trap_active_dps = 0.0
        trap_cycle_dps = 0.0
        trap_dmg_type: DamageType = "PHYSICAL"
        trap_can_attack = False
        trap_targets = 1

        if selected_skill is not None and override is not None and override.mode == "WANG_S3_STONES":
            # Wang S3: 20 ammo x 380% AoE Arts stone barrage (Talent 1 spawns 3 extra stones in 4 adjacent tiles)
            trap_can_attack = True
            trap_dmg_type = override.damage_type or "ARTS"
            stone_hit = calculate_hit_damage(
                float(op.effective_atk) * override.burst_atk_scale,
                trap_dmg_type,
                enemy_def=enemy_def,
                enemy_res=enemy_res,
                fragile_pct=fragile_pct,
                elemental_fragile_pct=elemental_fragile_pct,
            )
            total_burst = stone_hit * override.burst_hits
            act_win = override.duration_override or 10.0
            cyc_win = float(charge_sec) + act_win
            trap_active_dps = total_burst / max(1.0, act_win)
            trap_cycle_dps = total_burst / max(1.0, cyc_win)
            trap_targets = override.max_targets_override or 4
        elif selected_skill is not None:
            m = selected_skill.modifiers
            bb = selected_skill.blackboard or {}
            s_desc = selected_skill.description or ""
            trap_scale = float(bb.get("trap_atk_scale") or 0.0)
            if trap_scale <= 0.0 and _is_trap_damage_skill(op, selected_skill, tok):
                trap_scale = m.atk_scale if m.atk_scale > 1.0 else (
                    float(bb.get("atk_scale") or bb.get("attack@atk_scale") or 0.0)
                )

            if trap_scale > 0.0 and ("대미지" in s_desc or "피해" in s_desc):
                trap_can_attack = True
                if m.damage_type_override is not None and m.damage_type_override != "HEAL":
                    trap_dmg_type = m.damage_type_override
                eff_edef = max(
                    0.0, (enemy_def - m.enemy_def_shred_flat) * (1.0 - m.enemy_def_shred_pct)
                )
                eff_eres = max(
                    0.0, (enemy_res - m.enemy_res_shred_flat) * (1.0 - m.enemy_res_shred_pct)
                )
                hit = calculate_hit_damage(
                    float(op.effective_atk) * trap_scale,
                    trap_dmg_type,
                    enemy_def=eff_edef,
                    enemy_res=eff_eres,
                    fragile_pct=fragile_pct,
                    elemental_fragile_pct=elemental_fragile_pct,
                )
                trap_cnt = max(1, min(4, int(round(bb.get("cnt", 1.0)))))
                hits_per_trap = max(1, m.hit_count)
                if "2회 입히고" in s_desc and hits_per_trap == 1:
                    hits_per_trap = 2
                burst_dmg = hit * hits_per_trap * trap_cnt
                # Trap cycle rate: SP recharge window (or token respawn cooldown for passive/coin traps)
                eff_period = (
                    float(charge_sec)
                    if charge_sec > 0.0
                    else float(max(5, tok.respawn_time or 10))
                )
                trap_active_dps = burst_dmg  # single-detonation burst reference
                trap_cycle_dps = burst_dmg / max(1.0, eff_period)
                if any(k in s_desc for k in ("주변의 모든", "범위 내 모든", "양측 3칸", "폭발하여")):
                    trap_targets = 3

        return TokenCombatEvaluation(
            token_id=tok.token_id,
            name=tok.name,
            kind=tok.kind,
            damage_type=trap_dmg_type,
            can_attack=trap_can_attack,
            is_skill_only=False,
            cost=int(tok.cost),
            respawn_time=int(tok.respawn_time),
            base_hp=0.0,
            active_hp=0.0,
            base_def=0.0,
            active_def=0.0,
            base_res=0.0,
            active_res=0.0,
            block_cnt=0,
            base_dps=0.0,
            active_dps=round(trap_active_dps, 2),
            cycle_dps=round(trap_cycle_dps, 2),
            max_targets=trap_targets,
        )

    is_skill_only = bool(
        selected_skill is not None
        and selected_skill.override_token_id == tok.token_id
        and sub_id not in ("summoner", "traper", "craftsman")
    )

    # Ignore placeholder dummy HP/DEF on invulnerable zero-stat markers
    is_real_body = (
        tok.kind == "COMBAT_SUMMON"
        or (tok.kind == "SUPPORT_DEVICE" and (tok.max_hp >= 2000 or tok.magic_resistance >= 20.0) and not tok.is_invulnerable)
    )
    tok_hp_mult = override.token_hp_mult if override is not None else 1.0
    tok_atk_mult = override.token_atk_mult if override is not None else 1.0
    tok_def_mult = override.token_def_mult if override is not None else 1.0

    base_hp = float(tok.max_hp) * tok_hp_mult if is_real_body else 0.0
    base_def = float(tok.defense) * tok_def_mult if is_real_body else 0.0
    base_res = float(tok.magic_resistance) if is_real_body else 0.0
    blk = (
        int(override.token_block_override)
        if (override is not None and override.token_block_override is not None)
        else int(tok.block_cnt)
    )

    base_iv = effective_attack_interval(tok.base_attack_time, attack_speed=100.0)
    base_dps = 0.0
    if tok.can_attack:
        base_hit = calculate_hit_damage(
            float(tok.atk) * tok_atk_mult,
            tok.damage_type,
            enemy_def=enemy_def,
            enemy_res=enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        base_dps = base_hit / base_iv

    active_hp = base_hp
    active_def = base_def
    active_res = base_res
    active_dps = base_dps
    active_dmg_type: DamageType = tok.damage_type
    max_targets = max(blk, 3) if tok.is_aoe else 1

    # Apply skill buffs ONLY when the skill explicitly buffs the summon (avoid bleeding operator-only buffs!)
    if selected_skill is not None and tok.kind == "COMBAT_SUMMON":
        s_desc = selected_skill.description or ""
        m = selected_skill.modifiers
        bb = selected_skill.blackboard or {}
        tok_possessive = f"{tok.name}의"
        is_pozy_s3 = char_id == "char_4055_bgsnow" and selected_skill.slot in (1, 3)
        buffs_summon = (
            sub_id == "summoner"
            or is_pozy_s3
            or "Mon3tr의" in s_desc
            or "소환물의" in s_desc
            or "소환물이" in s_desc
            or "촬영차의" in s_desc
            or "지원군의" in s_desc
            or "기동 방패의" in s_desc
            or tok_possessive in s_desc
        )
        if buffs_summon:
            # Kal'tsit S2/S3 store summon modifiers under `attack@atk` / `attack@def`
            ramp_fac = float(getattr(m, "ramp_avg_factor", 1.0) or 1.0)
            tok_atk_pct = (
                float(bb.get("attack@atk", m.atk_pct)) if "attack@atk" in bb else m.atk_pct
            ) * ramp_fac
            tok_def_pct = float(bb.get("attack@def", m.def_pct)) if "attack@def" in bb else m.def_pct
            tok_atk_scale = m.atk_scale if (m.atk_scale >= 0.6 or tok_atk_pct == 0.0) else 1.0
            if is_real_body:
                active_hp = max(1.0, base_hp * (1.0 + m.hp_pct) + m.hp_flat)
                active_def = max(0.0, base_def * (1.0 + tok_def_pct) + m.def_flat)
                active_res = max(0.0, min(100.0, base_res * (1.0 + m.res_pct) + m.res_flat))
            if tok.can_attack:
                if m.damage_type_override is not None and m.damage_type_override != "HEAL":
                    active_dmg_type = m.damage_type_override
                act_atk = max(0.0, float(tok.atk) * tok_atk_mult * (1.0 + tok_atk_pct) * tok_atk_scale)
                act_aspd = max(MIN_ASPD, min(MAX_ASPD, 100.0 + m.aspd_flat))
                act_bat = max(0.05, tok.base_attack_time * m.bat_multiplier + m.bat_delta)
                act_iv = effective_attack_interval(act_bat, attack_speed=act_aspd)
                eff_edef = max(
                    0.0, (enemy_def - m.enemy_def_shred_flat) * (1.0 - m.enemy_def_shred_pct)
                )
                eff_eres = max(
                    0.0, (enemy_res - m.enemy_res_shred_flat) * (1.0 - m.enemy_res_shred_pct)
                )
                act_hit = calculate_hit_damage(
                    act_atk,
                    active_dmg_type,
                    enemy_def=eff_edef,
                    enemy_res=eff_eres,
                    fragile_pct=fragile_pct,
                    elemental_fragile_pct=elemental_fragile_pct,
                )
                active_dps = (act_hit * m.hit_count) / act_iv
                if override is not None and override.token_bonus_arts_dps_from_op_ratio > 0.0:
                    op_act_atk = float(op.effective_atk) * (1.0 + m.atk_pct)
                    aura_hit = calculate_hit_damage(
                        op_act_atk * override.token_bonus_arts_dps_from_op_ratio,
                        "ARTS",
                        enemy_def=eff_edef,
                        enemy_res=eff_eres,
                        fragile_pct=fragile_pct,
                        elemental_fragile_pct=elemental_fragile_pct,
                    )
                    active_dps += aura_hit
                if m.max_targets > 1:
                    max_targets = max(max_targets, m.max_targets)
                elif getattr(m, "aoe_all_blocked", False):
                    max_targets = max(max_targets, max(1, blk))
        elif is_skill_only and tok.can_attack and "2개 소환" in s_desc:
            # Multi-unit skill summons (e.g. Wis'adel S3 summons 2 Revenant's Shadows)
            active_dps = base_dps * 2.0

    u = max(0.0, min(1.0, float(uptime)))
    if is_skill_only:
        # Summons that persist after skill ends (e.g. Wis'adel S3 "스킬 종료 후 유지") stay active continuously
        persists = selected_skill is not None and "스킬 종료 후 유지" in (selected_skill.description or "")
        cycle_dps = active_dps if persists else (u * active_dps)
    else:
        cycle_dps = u * active_dps + (1.0 - u) * base_dps

    return TokenCombatEvaluation(
        token_id=tok.token_id,
        name=tok.name,
        kind=tok.kind,
        damage_type=active_dmg_type,
        can_attack=tok.can_attack,
        is_skill_only=is_skill_only,
        cost=int(tok.cost),
        respawn_time=int(tok.respawn_time),
        base_hp=round(base_hp, 1),
        active_hp=round(active_hp, 1),
        base_def=round(base_def, 1),
        active_def=round(active_def, 1),
        base_res=round(base_res, 1),
        active_res=round(active_res, 1),
        block_cnt=blk,
        base_dps=round(base_dps, 2),
        active_dps=round(active_dps, 2),
        cycle_dps=round(cycle_dps, 2),
        max_targets=max_targets,
    )


@dataclass(frozen=True)
class SkillCycleProfile:
    """Complete off-skill vs on-skill combat and cycle timing profile for a loadout."""

    archetype: CycleArchetype
    inactive: InactiveCombatEvaluation
    active: ActiveCombatEvaluation
    first_cast_sec: float
    charge_sec: float
    active_duration_sec: float
    cycle_sec: float
    uptime: float
    cycle_single_dps: float
    cycle_multi_dps: float
    cycle_block: float
    skill_dps_dependency: float
    token: TokenCombatEvaluation | None = None
    combined_cycle_dps: float = 0.0


def evaluate_operator_with_skill(
    op: object,
    *,
    skill_slot: int = 0,
    enemy_def: float = 0.0,
    enemy_res: float = 0.0,
    fragile_pct: float = 0.0,
    elemental_fragile_pct: float = 0.0,
) -> ActiveCombatEvaluation:
    """Compute active stats and real combat DPS for an OperatorStats at S0 or S1..S3."""
    sub_id = str(getattr(op, "sub_profession_id", "") or "").lower()
    trait_bb: dict[str, float] = getattr(op, "trait_blackboard", None) or {}

    selected_skill = None
    if skill_slot > 0:
        for s in getattr(op, "skills", []):
            if s.slot == skill_slot:
                selected_skill = s
                break

    if selected_skill is None:
        inact = evaluate_inactive_state(
            op,
            enemy_def=enemy_def,
            enemy_res=enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        scratch = False
        if inact.can_attack:
            if inact.damage_type == "PHYSICAL":
                scratch = (inact.inactive_atk - enemy_def) <= (
                    MIN_DAMAGE_RATIO * inact.inactive_atk
                )
            elif inact.damage_type == "ARTS":
                scratch = (1.0 - enemy_res / 100.0) <= MIN_DAMAGE_RATIO
        return ActiveCombatEvaluation(
            skill_slot=0,
            skill_name="평타 (기본 공격)",
            damage_type=inact.damage_type,
            stops_attacking=not inact.can_attack,
            active_hp=inact.inactive_hp,
            active_atk=inact.inactive_atk,
            active_atk_per_hit=inact.inactive_atk if inact.can_attack else 0.0,
            active_def=inact.inactive_def,
            active_res=inact.inactive_res,
            active_aspd=float(op.attack_speed),
            active_bat=float(op.base_attack_time),
            active_interval=inact.inactive_interval,
            active_block=inact.inactive_block,
            active_range_tiles=int(op.range_tiles),
            hit_count=inact.inactive_hit_count,
            max_targets=inact.inactive_max_targets,
            hit_damage=inact.inactive_hit_damage,
            attack_damage=inact.inactive_attack_damage,
            single_target_dps=inact.inactive_single_dps,
            multi_target_dps=inact.inactive_multi_dps,
            hit_scratch_floor=scratch,
        )

    from src.operators.skill_overrides import SKILL_SPECIAL_OVERRIDES

    m = selected_skill.modifiers
    override = SKILL_SPECIAL_OVERRIDES.get(selected_skill.skill_id)

    # Liberator Guard trait: ATK ramps up to +200% over 40s off-skill (scaled by skill's trait_up)
    trait_atk_pct = 0.0
    if sub_id == "librator":
        ramp_max = float(trait_bb.get("atk", 2.0))
        ramp_sec = max(1.0, float(trait_bb.get("max_stack_cnt", 40.0)))
        charge_window = float(selected_skill.sp_cost) if selected_skill.sp_cost > 0 else ramp_sec
        ramp_frac = min(1.0, charge_window / ramp_sec)
        trait_atk_pct = ramp_max * ramp_frac * float(getattr(m, "trait_up", 1.0))

    ramp_fac = float(getattr(m, "ramp_avg_factor", 1.0) or 1.0)
    eff_atk_pct = (
        override.atk_pct_override
        if (override is not None and override.atk_pct_override is not None)
        else (m.atk_pct * ramp_fac)
    )
    active_hp = max(1.0, op.effective_hp * (1.0 + m.hp_pct) + m.hp_flat)
    active_atk = max(0.0, op.effective_atk * (1.0 + eff_atk_pct + trait_atk_pct))

    eff_atk_scale = (
        override.atk_scale_override
        if (override is not None and override.atk_scale_override is not None)
        else m.atk_scale
    )
    if sub_id == "blessing" and eff_atk_scale == 1.0 and m.damage_type_override is None:
        eff_atk_scale = float(trait_bb.get("heal_scale", 0.75))
    elif sub_id == "hunter" and eff_atk_scale == 1.0:
        eff_atk_scale = float(trait_bb.get("atk_scale", 1.2))
    active_atk_per_hit = active_atk * eff_atk_scale

    active_def = max(0.0, op.effective_def * (1.0 + m.def_pct) + m.def_flat)
    active_res = max(
        0.0, min(100.0, op.effective_magic_resistance * (1.0 + m.res_pct) + m.res_flat)
    )
    active_aspd = max(MIN_ASPD, min(MAX_ASPD, op.attack_speed + m.aspd_flat))
    active_bat = max(0.05, op.base_attack_time * m.bat_multiplier + m.bat_delta)
    active_interval = effective_attack_interval(active_bat, attack_speed=active_aspd)

    if sub_id == "bearer":
        # Flagbearer trait: block becomes 0 while skill is active
        active_block = 0
    else:
        active_block = max(0, int(op.block_cnt) + int(m.block_delta))

    active_range = (
        int(selected_skill.range_tiles)
        if selected_skill.range_tiles > 0
        else int(op.range_tiles) + int(m.range_forward_extend)
    )

    if override is not None and override.damage_type is not None:
        dmg_type: DamageType = override.damage_type
    elif m.damage_type_override is not None:
        dmg_type = m.damage_type_override
    elif sub_id == "artsprotector":
        dmg_type = "ARTS"
    elif sub_id == "blessing":
        dmg_type = "HEAL"
    else:
        dmg_type = op.basic_damage_type

    # Resolve target count & multi-target factor from override + skill modifiers + description AoE + trait AoE
    base_tgts, base_multi_factor = resolve_subprofession_aoe(
        sub_id,
        block_cnt=active_block,
        range_tiles=active_range,
        trait_bb=trait_bb,
        is_skill_active=True,
    )
    if override is not None and override.max_targets_override is not None:
        max_targets = override.max_targets_override
        multi_factor = float(max_targets)
    elif m.max_targets > 1:
        max_targets = m.max_targets
        multi_factor = float(max_targets)
    elif getattr(m, "aoe_all_in_range", False):
        max_targets = max(base_tgts, min(6, max(3, active_range)))
        multi_factor = float(max_targets)
    elif getattr(m, "aoe_all_blocked", False):
        max_targets = max(base_tgts, max(1, active_block))
        multi_factor = float(max_targets)
    elif sub_id == "skybreaker" and not m.stops_attacking:
        max_targets = 3
        multi_factor = 3.0
    else:
        max_targets = base_tgts
        multi_factor = base_multi_factor

    eff_enemy_def = max(
        0.0, (enemy_def - m.enemy_def_shred_flat) * (1.0 - m.enemy_def_shred_pct)
    )
    eff_enemy_res = max(
        0.0, (enemy_res - m.enemy_res_shred_flat) * (1.0 - m.enemy_res_shred_pct)
    )

    # Layer 3 special modes: CHANNEL_DPS (Logos S2, Texas2 S3, Saria S3, Skadi2 S3, Thorns2 S2)
    # and BURST_OVER_DURATION (Lemuen S3, Orchid2 S2)
    if override is not None and override.mode == "CHANNEL_DPS":
        tick_atk = op.effective_atk * override.channel_tick_scale
        tick_hit = calculate_hit_damage(
            tick_atk,
            dmg_type,
            enemy_def=eff_enemy_def,
            enemy_res=eff_enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        single_dps = tick_hit / max(0.1, override.channel_tick_interval)
        multi_dps = single_dps * multi_factor
        return ActiveCombatEvaluation(
            skill_slot=selected_skill.slot,
            skill_name=f"S{selected_skill.slot}. {selected_skill.name}",
            damage_type=dmg_type,
            stops_attacking=False,
            active_hp=round(active_hp, 1),
            active_atk=round(active_atk, 1),
            active_atk_per_hit=round(tick_atk, 1),
            active_def=round(active_def, 1),
            active_res=round(active_res, 1),
            active_aspd=round(active_aspd, 1),
            active_bat=round(override.channel_tick_interval, 3),
            active_interval=round(override.channel_tick_interval, 4),
            active_block=active_block,
            active_range_tiles=active_range,
            hit_count=1,
            max_targets=max_targets,
            hit_damage=round(tick_hit, 2),
            attack_damage=round(tick_hit, 2),
            single_target_dps=round(single_dps, 2),
            multi_target_dps=round(multi_dps, 2),
            hit_scratch_floor=False,
        )

    if override is not None and override.mode == "BURST_OVER_DURATION":
        burst_atk = op.effective_atk * override.burst_atk_scale
        burst_hit = calculate_hit_damage(
            burst_atk,
            dmg_type,
            enemy_def=eff_enemy_def,
            enemy_res=eff_enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        total_dmg = burst_hit * max(1, override.burst_hits)
        dur = max(0.5, override.duration_override or selected_skill.duration or 3.0)
        single_dps = total_dmg / dur
        multi_dps = single_dps * multi_factor
        scratch = dmg_type == "PHYSICAL" and (burst_atk - eff_enemy_def) <= (MIN_DAMAGE_RATIO * burst_atk)
        return ActiveCombatEvaluation(
            skill_slot=selected_skill.slot,
            skill_name=f"S{selected_skill.slot}. {selected_skill.name}",
            damage_type=dmg_type,
            stops_attacking=False,
            active_hp=round(active_hp, 1),
            active_atk=round(active_atk, 1),
            active_atk_per_hit=round(burst_atk, 1),
            active_def=round(active_def, 1),
            active_res=round(active_res, 1),
            active_aspd=round(active_aspd, 1),
            active_bat=round(active_bat, 3),
            active_interval=round(dur / max(1, override.burst_hits), 4),
            active_block=active_block,
            active_range_tiles=active_range,
            hit_count=max(1, override.burst_hits),
            max_targets=max_targets,
            hit_damage=round(burst_hit, 2),
            attack_damage=round(total_dmg, 2),
            single_target_dps=round(single_dps, 2),
            multi_target_dps=round(multi_dps, 2),
            hit_scratch_floor=scratch,
        )

    # Layer 1: Generic "공격 중지" + periodic zone DoT or end-of-skill detonation
    zone_ratio = float(getattr(m, "zone_dps_atk_ratio", 0.0) or 0.0)
    end_burst = float(getattr(m, "end_burst_atk_scale", 0.0) or 0.0)
    if zone_ratio > 0.0:
        zone_atk = active_atk * zone_ratio
        zone_hit = calculate_hit_damage(
            zone_atk,
            dmg_type,
            enemy_def=eff_enemy_def,
            enemy_res=eff_enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        zone_tgts = max(max_targets, 3)
        return ActiveCombatEvaluation(
            skill_slot=selected_skill.slot,
            skill_name=f"S{selected_skill.slot}. {selected_skill.name}",
            damage_type=dmg_type,
            stops_attacking=False,
            active_hp=round(active_hp, 1),
            active_atk=round(active_atk, 1),
            active_atk_per_hit=round(zone_atk, 1),
            active_def=round(active_def, 1),
            active_res=round(active_res, 1),
            active_aspd=round(active_aspd, 1),
            active_bat=1.0,
            active_interval=1.0,
            active_block=active_block,
            active_range_tiles=active_range,
            hit_count=1,
            max_targets=zone_tgts,
            hit_damage=round(zone_hit, 2),
            attack_damage=round(zone_hit, 2),
            single_target_dps=round(zone_hit, 2),
            multi_target_dps=round(zone_hit * zone_tgts, 2),
            hit_scratch_floor=False,
        )

    if end_burst > 0.0:
        burst_atk = active_atk * end_burst
        burst_hit = calculate_hit_damage(
            burst_atk,
            dmg_type,
            enemy_def=eff_enemy_def,
            enemy_res=eff_enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        bb_dur = float((selected_skill.blackboard or {}).get("duration", 0.0) or 0.0)
        eff_dur = max(1.0, selected_skill.duration if selected_skill.duration > 0 else (bb_dur or 5.0))
        single_dps = burst_hit / eff_dur
        burst_tgts = max(max_targets, 3)
        return ActiveCombatEvaluation(
            skill_slot=selected_skill.slot,
            skill_name=f"S{selected_skill.slot}. {selected_skill.name}",
            damage_type=dmg_type,
            stops_attacking=False,
            active_hp=round(active_hp, 1),
            active_atk=round(active_atk, 1),
            active_atk_per_hit=round(burst_atk, 1),
            active_def=round(active_def, 1),
            active_res=round(active_res, 1),
            active_aspd=round(active_aspd, 1),
            active_bat=round(active_bat, 3),
            active_interval=round(eff_dur, 4),
            active_block=active_block,
            active_range_tiles=active_range,
            hit_count=1,
            max_targets=burst_tgts,
            hit_damage=round(burst_hit, 2),
            attack_damage=round(burst_hit, 2),
            single_target_dps=round(single_dps, 2),
            multi_target_dps=round(single_dps * burst_tgts, 2),
            hit_scratch_floor=False,
        )

    if m.stops_attacking or (override is not None and override.mode == "WANG_S3_STONES"):
        return ActiveCombatEvaluation(
            skill_slot=selected_skill.slot,
            skill_name=f"S{selected_skill.slot}. {selected_skill.name}",
            damage_type=dmg_type,
            stops_attacking=True,
            active_hp=round(active_hp, 1),
            active_atk=round(active_atk, 1),
            active_atk_per_hit=0.0,
            active_def=round(active_def, 1),
            active_res=round(active_res, 1),
            active_aspd=round(active_aspd, 1),
            active_bat=round(active_bat, 3),
            active_interval=round(active_interval, 4),
            active_block=active_block,
            active_range_tiles=active_range,
            hit_count=m.hit_count,
            max_targets=max_targets,
            hit_damage=0.0,
            attack_damage=0.0,
            single_target_dps=0.0,
            multi_target_dps=0.0,
            hit_scratch_floor=False,
        )

    hit = calculate_hit_damage(
        active_atk_per_hit,
        dmg_type,
        enemy_def=eff_enemy_def,
        enemy_res=eff_enemy_res,
        fragile_pct=fragile_pct,
        elemental_fragile_pct=elemental_fragile_pct,
    )
    scratch = False
    if dmg_type == "PHYSICAL":
        scratch = (active_atk_per_hit - eff_enemy_def) <= (MIN_DAMAGE_RATIO * active_atk_per_hit)
    elif dmg_type == "ARTS":
        scratch = (1.0 - eff_enemy_res / 100.0) <= MIN_DAMAGE_RATIO

    # Sub-profession active multi-hit / drone / aftershock physics
    eff_hit_count = (
        override.hit_count_override
        if (override is not None and override.hit_count_override is not None)
        else m.hit_count
    )
    is_instant_cast = bool(selected_skill.is_instant)
    if override is not None and override.hit_count_override is not None:
        attack_dmg = hit * eff_hit_count
    elif sub_id == "sword" and eff_hit_count == 1 and not is_instant_cast:
        eff_hit_count = 2
        attack_dmg = hit * 2.0
    elif sub_id == "bombarder" and (not is_instant_cast or selected_skill.skill_type == "AUTO"):
        eff_hit_count = eff_hit_count + 1
        aftershock_scale = float(trait_bb.get("attack@append_atk_scale", 0.5))
        aftershock_hit = calculate_hit_damage(
            active_atk_per_hit * aftershock_scale,
            dmg_type,
            enemy_def=eff_enemy_def,
            enemy_res=eff_enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        attack_dmg = hit * (eff_hit_count - 1) + aftershock_hit
    elif sub_id == "funnel":
        drone_cnt = 1 + int(getattr(m, "extra_drones", 0) or 0)
        drone_scale = float(trait_bb.get("max_atk_scale", 1.1))
        drone_hit = calculate_hit_damage(
            active_atk * drone_scale,
            dmg_type,
            enemy_def=eff_enemy_def,
            enemy_res=eff_enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        body_stops = bool(getattr(m, "body_stops_drones_attack", False))
        body_dmg = 0.0 if body_stops else (hit * eff_hit_count)
        attack_dmg = body_dmg + drone_cnt * drone_hit
        eff_hit_count = drone_cnt if body_stops else (eff_hit_count + drone_cnt)
        if drone_cnt > max_targets:
            max_targets = drone_cnt
            multi_factor = 1.0
    else:
        attack_dmg = hit * eff_hit_count

    single_dps = attack_dmg / active_interval
    multi_dps = single_dps * multi_factor

    return ActiveCombatEvaluation(
        skill_slot=selected_skill.slot,
        skill_name=f"S{selected_skill.slot}. {selected_skill.name}",
        damage_type=dmg_type,
        stops_attacking=False,
        active_hp=round(active_hp, 1),
        active_atk=round(active_atk, 1),
        active_atk_per_hit=round(active_atk_per_hit, 1),
        active_def=round(active_def, 1),
        active_res=round(active_res, 1),
        active_aspd=round(active_aspd, 1),
        active_bat=round(active_bat, 3),
        active_interval=round(active_interval, 4),
        active_block=active_block,
        active_range_tiles=active_range,
        hit_count=eff_hit_count,
        max_targets=max_targets,
        hit_damage=round(hit, 2),
        attack_damage=round(attack_dmg, 2),
        single_target_dps=round(single_dps, 2),
        multi_target_dps=round(multi_dps, 2),
        hit_scratch_floor=scratch,
    )


def evaluate_loadout_cycle(
    op: object,
    *,
    skill_slot: int = 0,
    enemy_def: float = 0.0,
    enemy_res: float = 0.0,
    fragile_pct: float = 0.0,
    elemental_fragile_pct: float = 0.0,
) -> SkillCycleProfile:
    """Compute exact off-skill vs on-skill separation, cycle timing, and sustained cycle DPS.

    Handles all 5 Arknights skill archetypes:
      - PASSIVE: always active (uptime 1.0, first_cast 0s)
      - INFINITE: permanent/toggle after initial warmup (uptime 1.0)
      - AMMO: active duration = ammo_count * active_interval
      - POWER_STRIKE: fast-cycle instant/next-attack skills (exact discrete attack-SP & time-SP cycle)
      - TIMED: fixed-duration active window + SP charge window
    """
    inactive = evaluate_inactive_state(
        op,
        enemy_def=enemy_def,
        enemy_res=enemy_res,
        fragile_pct=fragile_pct,
        elemental_fragile_pct=elemental_fragile_pct,
    )
    active = evaluate_operator_with_skill(
        op,
        skill_slot=skill_slot,
        enemy_def=enemy_def,
        enemy_res=enemy_res,
        fragile_pct=fragile_pct,
        elemental_fragile_pct=elemental_fragile_pct,
    )

    selected_skill = None
    if skill_slot > 0:
        for s in getattr(op, "skills", []):
            if s.slot == skill_slot:
                selected_skill = s
                break

    def _finalize(profile: SkillCycleProfile) -> SkillCycleProfile:
        tok_ev = evaluate_token_for_loadout(
            op,
            skill_slot=skill_slot,
            uptime=profile.uptime,
            charge_sec=profile.charge_sec,
            enemy_def=enemy_def,
            enemy_res=enemy_res,
            fragile_pct=fragile_pct,
            elemental_fragile_pct=elemental_fragile_pct,
        )
        # For pure trap-detonation skills (Dorothy S1-S3, Robin S1-S2, Wang S1-S2, W S2),
        # `atk_scale` belongs to the TRAP explosion (already in `tok_ev.cycle_dps`),
        # so keep the operator's own cycle DPS at their normal basic attack to prevent double-counting.
        cyc_single = profile.cycle_single_dps
        cyc_multi = profile.cycle_multi_dps
        act_eval = profile.active
        if tok_ev is not None and _is_trap_damage_skill(op, selected_skill, tok_ev):
            cyc_single = profile.inactive.inactive_single_dps
            cyc_multi = profile.inactive.inactive_multi_dps
            act_eval = ActiveCombatEvaluation(
                skill_slot=act_eval.skill_slot,
                skill_name=act_eval.skill_name,
                damage_type=profile.inactive.damage_type,
                stops_attacking=not profile.inactive.can_attack,
                active_hp=act_eval.active_hp,
                active_atk=profile.inactive.inactive_atk,
                active_atk_per_hit=profile.inactive.inactive_atk,
                active_def=act_eval.active_def,
                active_res=act_eval.active_res,
                active_aspd=act_eval.active_aspd,
                active_bat=act_eval.active_bat,
                active_interval=profile.inactive.inactive_interval,
                active_block=act_eval.active_block,
                active_range_tiles=act_eval.active_range_tiles,
                hit_count=profile.inactive.inactive_hit_count,
                max_targets=profile.inactive.inactive_max_targets,
                hit_damage=profile.inactive.inactive_hit_damage,
                attack_damage=profile.inactive.inactive_attack_damage,
                single_target_dps=profile.inactive.inactive_single_dps,
                multi_target_dps=profile.inactive.inactive_multi_dps,
                hit_scratch_floor=False,
            )

        tok_dps = tok_ev.cycle_dps if tok_ev is not None else 0.0
        combined = round(cyc_single + tok_dps, 2)
        dep = profile.skill_dps_dependency
        if tok_ev is not None and tok_ev.kind == "TRAP" and combined > 1e-6:
            dep = round(min(1.0, tok_dps / combined), 4)
        return SkillCycleProfile(
            archetype=profile.archetype,
            inactive=profile.inactive,
            active=act_eval,
            first_cast_sec=profile.first_cast_sec,
            charge_sec=profile.charge_sec,
            active_duration_sec=profile.active_duration_sec,
            cycle_sec=profile.cycle_sec,
            uptime=profile.uptime,
            cycle_single_dps=cyc_single,
            cycle_multi_dps=cyc_multi,
            cycle_block=profile.cycle_block,
            skill_dps_dependency=dep,
            token=tok_ev,
            combined_cycle_dps=combined,
        )

    if selected_skill is None or selected_skill.skill_type == "PASSIVE":
        dep = 1.0 if (selected_skill is not None and active.single_target_dps > 0.0) else 0.0
        return _finalize(
            SkillCycleProfile(
                archetype="PASSIVE",
                inactive=inactive,
                active=active,
                first_cast_sec=0.0,
                charge_sec=0.0,
                active_duration_sec=0.0,
                cycle_sec=0.0,
                uptime=1.0,
                cycle_single_dps=active.single_target_dps,
                cycle_multi_dps=active.multi_target_dps,
                cycle_block=float(active.active_block),
                skill_dps_dependency=dep,
            )
        )

    sp_cost = max(0, int(selected_skill.sp_cost))
    init_sp = max(0, int(selected_skill.init_sp))
    sp_needed_first = max(0, sp_cost - init_sp)
    sp_type = str(selected_skill.sp_type)
    inact_iv = max(0.05, inactive.inactive_interval)
    act_iv = max(0.05, active.active_interval)

    if sp_type == "INCREASE_WHEN_ATTACK":
        first_cast_sec = sp_needed_first * inact_iv
        charge_sec = sp_cost * inact_iv
    else:
        first_cast_sec = float(sp_needed_first)
        charge_sec = float(sp_cost)

    if selected_skill.is_infinite:
        dep = 1.0 if active.single_target_dps > 0.0 else 0.0
        return _finalize(
            SkillCycleProfile(
                archetype="INFINITE",
                inactive=inactive,
                active=active,
                first_cast_sec=round(first_cast_sec, 2),
                charge_sec=0.0,
                active_duration_sec=60.0,
                cycle_sec=0.0,
                uptime=1.0,
                cycle_single_dps=active.single_target_dps,
                cycle_multi_dps=active.multi_target_dps,
                cycle_block=float(active.active_block),
                skill_dps_dependency=dep,
            )
        )

    from src.operators.skill_overrides import SKILL_SPECIAL_OVERRIDES

    override = SKILL_SPECIAL_OVERRIDES.get(selected_skill.skill_id)
    dur_override = (
        override.duration_override
        if (override is not None and override.duration_override is not None)
        else None
    )

    if selected_skill.is_ammo:
        ammo_cnt = max(1, int(getattr(selected_skill, "ammo_count", 0) or 1))
        active_dur = float(dur_override) if dur_override is not None else (ammo_cnt * act_iv)
        cycle_sec = charge_sec + active_dur
        uptime = active_dur / cycle_sec if cycle_sec > 0.0 else 1.0
        act_contrib = uptime * active.single_target_dps
        cyc_single = act_contrib + (1.0 - uptime) * inactive.inactive_single_dps
        cyc_multi = uptime * active.multi_target_dps + (1.0 - uptime) * inactive.inactive_multi_dps
        cyc_block = uptime * active.active_block + (1.0 - uptime) * inactive.inactive_block
        dep = act_contrib / cyc_single if cyc_single > 1e-6 else 0.0
        return _finalize(
            SkillCycleProfile(
                archetype="AMMO",
                inactive=inactive,
                active=active,
                first_cast_sec=round(first_cast_sec, 2),
                charge_sec=round(charge_sec, 2),
                active_duration_sec=round(active_dur, 2),
                cycle_sec=round(cycle_sec, 2),
                uptime=round(uptime, 4),
                cycle_single_dps=round(cyc_single, 2),
                cycle_multi_dps=round(cyc_multi, 2),
                cycle_block=round(cyc_block, 2),
                skill_dps_dependency=round(min(1.0, max(0.0, dep)), 4),
            )
        )

    if (selected_skill.is_instant or selected_skill.duration <= 0.0) and dur_override is None:
        active_dur = act_iv
        cycle_sec = max(active_dur, charge_sec + active_dur)
        uptime = active_dur / cycle_sec if cycle_sec > 0.0 else 1.0
        act_dmg_single = active.attack_damage
        act_dmg_multi = active.multi_target_dps * act_iv
        if sp_type == "INCREASE_WHEN_ATTACK":
            inact_dmg_single = sp_cost * inactive.inactive_attack_damage
            inact_dmg_multi = sp_cost * (inactive.inactive_multi_dps * inact_iv)
        else:
            inact_dmg_single = charge_sec * inactive.inactive_single_dps
            inact_dmg_multi = charge_sec * inactive.inactive_multi_dps
        cyc_single = (inact_dmg_single + act_dmg_single) / cycle_sec
        cyc_multi = (inact_dmg_multi + act_dmg_multi) / cycle_sec
        act_contrib = act_dmg_single / cycle_sec

        cyc_block = uptime * active.active_block + (1.0 - uptime) * inactive.inactive_block
        dep = act_contrib / cyc_single if cyc_single > 1e-6 else 0.0
        return _finalize(
            SkillCycleProfile(
                archetype="POWER_STRIKE",
                inactive=inactive,
                active=active,
                first_cast_sec=round(first_cast_sec, 2),
                charge_sec=round(charge_sec, 2),
                active_duration_sec=round(active_dur, 2),
                cycle_sec=round(cycle_sec, 2),
                uptime=round(uptime, 4),
                cycle_single_dps=round(cyc_single, 2),
                cycle_multi_dps=round(cyc_multi, 2),
                cycle_block=round(cyc_block, 2),
                skill_dps_dependency=round(min(1.0, max(0.0, dep)), 4),
            )
        )

    # TIMED skill (duration > 0 or explicit duration_override)
    active_dur = float(dur_override) if dur_override is not None else float(selected_skill.duration)
    cycle_sec = charge_sec + active_dur
    uptime = active_dur / cycle_sec if cycle_sec > 0.0 else 1.0
    act_contrib = uptime * active.single_target_dps
    cyc_single = act_contrib + (1.0 - uptime) * inactive.inactive_single_dps
    cyc_multi = uptime * active.multi_target_dps + (1.0 - uptime) * inactive.inactive_multi_dps
    cyc_block = uptime * active.active_block + (1.0 - uptime) * inactive.inactive_block
    dep = act_contrib / cyc_single if cyc_single > 1e-6 else 0.0
    return _finalize(
        SkillCycleProfile(
            archetype="TIMED",
            inactive=inactive,
            active=active,
            first_cast_sec=round(first_cast_sec, 2),
            charge_sec=round(charge_sec, 2),
            active_duration_sec=round(active_dur, 2),
            cycle_sec=round(cycle_sec, 2),
            uptime=round(uptime, 4),
            cycle_single_dps=round(cyc_single, 2),
            cycle_multi_dps=round(cyc_multi, 2),
            cycle_block=round(cyc_block, 2),
            skill_dps_dependency=round(min(1.0, max(0.0, dep)), 4),
        )
    )
