"""Adapter layer converting raw ArknightsGamedata JSON tables into validated OperatorStats."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import DATA_DIR, LOCK_FILE
from src.models import (
    KitProfile,
    ModuleSummary,
    OperatorPhaseSpec,
    OperatorStats,
    PotentialSummary,
    SkillSummary,
    TalentSummary,
)
from src.sync import load_lock

_TIER_PATTERN = re.compile(r"^TIER_(\d+)$")
_EXCLUDED_PROFESSIONS = frozenset({"TOKEN", "TRAP"})
_RICHTEXT_TAG_RE = re.compile(r"</?[@$][^>]*>|<\s*/\s*>")
_PLACEHOLDER_RE = re.compile(r"\{(-?)([a-zA-Z0-9_@.\[\]]+)(?::([^}]*))?\}")


def clean_rich_text(text: str | None) -> str:
    """Remove Arknights UI markup tags such as <@ba.vup> and </>."""
    if not text:
        return ""
    cleaned = _RICHTEXT_TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def format_skill_description(
    raw_desc: str | None, blackboard: dict[str, float]
) -> str:
    """Render Arknights skill description templates using blackboard values."""
    if not raw_desc:
        return ""

    bb_lower = {k.lower(): v for k, v in blackboard.items()}

    def _replace(match: re.Match[str]) -> str:
        neg_sign, key, fmt_spec = match.group(1), match.group(2), match.group(3) or ""
        val = blackboard.get(key)
        if val is None:
            val = bb_lower.get(key.lower())
        if val is None:
            return match.group(0)
        if neg_sign == "-":
            val = -val

        if "%" in fmt_spec:
            pct = val * 100.0
            if ".0" in fmt_spec or fmt_spec == "0%":
                return f"{pct:.0f}%"
            if ".1" in fmt_spec or "0.0%" in fmt_spec:
                return f"{pct:.1f}%"
            return f"{pct:g}%"
        if ".0" in fmt_spec or fmt_spec == "0":
            return f"{val:.0f}"
        if ".1" in fmt_spec or fmt_spec == "0.0":
            return f"{val:.1f}"
        if ".2" in fmt_spec or fmt_spec == "0.00":
            return f"{val:.2f}"
        return f"{val:g}"

    substituted = _PLACEHOLDER_RE.sub(_replace, raw_desc)
    return clean_rich_text(substituted)


def parse_rarity(raw_rarity: Any) -> int:
    """Normalize upstream rarity ('TIER_1'..'TIER_6' or legacy int 0..5) to 1..6."""
    if isinstance(raw_rarity, int):
        if 0 <= raw_rarity <= 5:
            return raw_rarity + 1
        if 1 <= raw_rarity <= 6:
            return raw_rarity
        raise ValueError(f"Out-of-range integer rarity: {raw_rarity}")

    if isinstance(raw_rarity, str):
        match = _TIER_PATTERN.match(raw_rarity.strip())
        if match:
            return int(match.group(1))
        if raw_rarity.isdigit():
            return parse_rarity(int(raw_rarity))

    raise ValueError(f"Unrecognized rarity value: {raw_rarity!r}")


def _extract_range_geometry(
    range_id: str | None, range_table: dict[str, Any]
) -> tuple[int, int]:
    if not range_id or range_id not in range_table:
        return 0, 0
    grids = range_table[range_id].get("grids") or []
    if not grids:
        return 0, 0
    tile_count = len(grids)
    max_forward = max((int(g.get("col", 0)) for g in grids), default=0)
    return tile_count, max(0, max_forward)


def _extract_favor_bonuses(raw_char: dict[str, Any]) -> tuple[int, int, int, float]:
    favor_frames = raw_char.get("favorKeyFrames") or []
    if not favor_frames:
        return 0, 0, 0, 0.0
    max_favor = favor_frames[-1].get("data") or {}
    return (
        int(max_favor.get("maxHp", 0) or 0),
        int(max_favor.get("atk", 0) or 0),
        int(max_favor.get("def", 0) or 0),
        float(max_favor.get("magicResistance", 0.0) or 0.0),
    )


def _extract_module_summary(
    char_id: str,
    uniequip_table: dict[str, Any],
    battle_equip_table: dict[str, Any],
) -> ModuleSummary:
    char_equip_map = uniequip_table.get("charEquip") or {}
    equip_dict = uniequip_table.get("equipDict") or {}
    equip_ids = char_equip_map.get(char_id) or []

    advanced_ids: list[str] = []
    names: list[str] = []
    type_names: list[str] = []
    best_hp = 0.0
    best_atk = 0.0
    best_def = 0.0
    best_res = 0.0
    best_aspd = 0.0

    for eid in equip_ids:
        meta = equip_dict.get(eid) or {}
        if meta.get("type") != "ADVANCED":
            continue
        advanced_ids.append(eid)
        names.append(str(meta.get("uniEquipName") or eid))
        t1 = meta.get("typeName1") or ""
        t2 = meta.get("typeName2") or ""
        type_names.append(f"{t1}-{t2}".strip("-") if (t1 or t2) else "MOD")

        battle_data = battle_equip_table.get(eid) or {}
        phases = battle_data.get("phases") or []
        if not phases:
            continue
        blackboard = phases[-1].get("attributeBlackboard") or []
        for entry in blackboard:
            key = entry.get("key")
            val = float(entry.get("value", 0.0) or 0.0)
            if key == "max_hp":
                best_hp = max(best_hp, val)
            elif key == "atk":
                best_atk = max(best_atk, val)
            elif key == "def":
                best_def = max(best_def, val)
            elif key == "magic_resistance":
                best_res = max(best_res, val)
            elif key == "attack_speed":
                best_aspd = max(best_aspd, val)

    return ModuleSummary(
        count=len(advanced_ids),
        equip_ids=advanced_ids,
        names=names,
        type_names=type_names,
        best_hp_bonus=best_hp,
        best_atk_bonus=best_atk,
        best_def_bonus=best_def,
        best_res_bonus=best_res,
        best_aspd_bonus=best_aspd,
    )


def _extract_skills(
    raw_char: dict[str, Any],
    skill_table: dict[str, Any],
    range_table: dict[str, Any],
) -> list[SkillSummary]:
    skills: list[SkillSummary] = []
    for slot_idx, sref in enumerate(raw_char.get("skills") or [], start=1):
        sid = sref.get("skillId")
        if not sid or sid not in skill_table:
            continue
        raw_skill = skill_table[sid]
        levels = raw_skill.get("levels") or []
        if not levels:
            continue
        top = levels[-1]
        bb: dict[str, float] = {}
        for item in top.get("blackboard") or []:
            key = item.get("key")
            val = item.get("value")
            if key and isinstance(val, (int, float)):
                bb[str(key)] = float(val)

        sp_data = top.get("spData") or {}
        raw_sp_type = str(sp_data.get("spType") or "INCREASE_WITH_TIME")
        if raw_sp_type == "8":
            raw_sp_type = "PASSIVE"

        duration = float(top.get("duration") or 0.0)
        range_id = top.get("rangeId")
        r_tiles, _ = _extract_range_geometry(range_id, range_table)
        desc = format_skill_description(top.get("description"), bb)

        skills.append(
            SkillSummary(
                slot=slot_idx,
                skill_id=sid,
                name=str(top.get("name") or sid),
                max_level=len(levels),
                skill_type=str(top.get("skillType") or "MANUAL"),
                sp_type=raw_sp_type,
                sp_cost=max(0, int(sp_data.get("spCost") or 0)),
                init_sp=max(0, int(sp_data.get("initSp") or 0)),
                max_charge=max(1, int(sp_data.get("maxChargeTime") or 1)),
                duration=duration,
                is_ammo=(top.get("durationType") == "AMMO"),
                is_infinite=(duration < 0.0),
                is_instant=(duration == 0.0 and str(top.get("skillType")) != "PASSIVE"),
                range_id=range_id,
                range_tiles=r_tiles,
                description=desc,
                blackboard=bb,
            )
        )
    return skills


def _extract_talents(raw_char: dict[str, Any]) -> list[TalentSummary]:
    talents: list[TalentSummary] = []
    for t_slot in raw_char.get("talents") or []:
        cands = [c for c in (t_slot.get("candidates") or []) if not c.get("isHideTalent")]
        if not cands:
            continue
        best = cands[-1]
        name = clean_rich_text(best.get("name")) or "재능"
        bb: dict[str, float] = {}
        for item in best.get("blackboard") or []:
            key = item.get("key")
            val = item.get("value")
            if key and isinstance(val, (int, float)):
                bb[str(key)] = float(val)
        desc = format_skill_description(best.get("description"), bb)
        talents.append(TalentSummary(name=name, description=desc))
    return talents


def _extract_potentials(raw_char: dict[str, Any]) -> list[PotentialSummary]:
    potentials: list[PotentialSummary] = []
    for idx, p in enumerate(raw_char.get("potentialRanks") or [], start=2):
        desc = clean_rich_text(p.get("description"))
        if desc:
            potentials.append(PotentialSummary(rank=idx, description=desc))
    return potentials


def _extract_kit_profile(
    *,
    tags: list[str],
    trait_desc: str,
    base_range_tiles: int,
    skills: list[SkillSummary],
    talents: list[TalentSummary],
    modules: ModuleSummary,
) -> KitProfile:
    active_sp_costs = [s.sp_cost for s in skills if s.sp_cost > 0]
    avg_sp = float(sum(active_sp_costs) / len(active_sp_costs)) if active_sp_costs else 0.0
    min_sp = float(min(active_sp_costs)) if active_sp_costs else 0.0

    init_ratios = [
        min(1.0, s.init_sp / s.sp_cost) for s in skills if s.sp_cost > 0
    ]
    max_init_ratio = max(init_ratios) if init_ratios else 0.0

    timed_durs = [min(60.0, s.duration) for s in skills if s.duration > 0.0]
    max_dur = max(timed_durs) if timed_durs else 0.0

    range_exp = 0.0
    max_atk_mult = 1.0
    max_targets = 1.0

    for s in skills:
        if s.range_tiles > base_range_tiles:
            range_exp = max(range_exp, float(s.range_tiles - base_range_tiles))
        bb = s.blackboard
        # ATK bonus (additive % like atk=2.0 -> 3.0x) vs multiplicative atk_scale (like 2.5 -> 2.5x)
        if "atk" in bb and bb["atk"] > 0:
            atk_val = bb["atk"]
            mult = (1.0 + atk_val) if atk_val <= 10.0 else 1.0
            max_atk_mult = max(max_atk_mult, min(mult, 6.0))
        for scale_key in ("atk_scale", "attack@atk_scale"):
            if scale_key in bb and bb[scale_key] > 1.0:
                max_atk_mult = max(max_atk_mult, min(bb[scale_key], 6.0))
        for tgt_key in ("max_target", "attack@max_target"):
            if tgt_key in bb and bb[tgt_key] > 1.0:
                max_targets = max(max_targets, min(bb[tgt_key], 10.0))

    # Build combined Korean/keyword corpus across trait, skills, talents, tags
    tag_set = set(tags)
    corpus = " ".join(
        [
            trait_desc,
            *(s.description for s in skills),
            *(t.description for t in talents),
        ]
    )

    def _has_any(*keywords: str) -> bool:
        return any(kw in corpus for kw in keywords)

    cap_arts = 1.0 if _has_any("마법 대미지", "마법 피해", "마법 공격") else 0.0
    cap_true = 1.0 if _has_any("트루 대미지") else 0.0
    cap_elem = (
        1.0
        if ("원소" in tag_set or _has_any("원소 피해", "쇠약 피해", "신경 손상", "소각 피해", "침식 피해", "원소 폭발"))
        else 0.0
    )
    cap_heal = 1.0 if ("힐링" in tag_set or _has_any("아군을 치료", "아군의 HP를", "HP를 회복")) else 0.0
    cap_aoe = (
        1.0
        if (
            "범위공격" in tag_set
            or max_targets >= 2.0
            or _has_any("범위 내 모든 적", "주위 모든 적", "주변의 모든 적", "범위 마법", "범위 물리", "동시에 목표")
        )
        else 0.0
    )
    cap_cc = (
        1.0
        if (
            "제어형" in tag_set
            or any("stun" in s.blackboard for s in skills)
            or _has_any("기절", "속박", "빙결", "수면", "공중 부양", "공포")
        )
        else 0.0
    )
    cap_slow = (
        1.0
        if (
            "감속" in tag_set
            or any("sluggish" in s.blackboard for s in skills)
            or _has_any("정지", "이동 속도 -", "이동 속도가")
        )
        else 0.0
    )
    cap_debuff = (
        1.0
        if ("디버프" in tag_set or _has_any("방어력 -", "마법 저항 -", "취약", "침묵", "공격력 -"))
        else 0.0
    )
    cap_buff = (
        1.0
        if ("지원" in tag_set or _has_any("아군의 공격력", "아군의 공격 속도", "아군의 SP", "고무"))
        else 0.0
    )
    cap_dp = 1.0 if ("코스트+" in tag_set or _has_any("배치 코스트", "코스트를")) else 0.0
    cap_frd = 1.0 if "쾌속부활" in tag_set else 0.0
    cap_shift = (
        1.0
        if (
            "강제이동" in tag_set
            or any("force" in s.blackboard for s in skills)
            or _has_any("밀쳐", "끌어당")
        )
        else 0.0
    )
    cap_summon = 1.0 if ("소환" in tag_set or _has_any("소환물", "소환할 수")) else 0.0
    cap_stealth = 1.0 if _has_any("은신", "위장") else 0.0
    cap_surv = (
        1.0
        if (
            "생존형" in tag_set
            or _has_any("보호막", "실드", "회피", "물리 회피", "마법 회피", "저항 효과", "HP가 1", "퇴각하지 않")
        )
        else 0.0
    )

    return KitProfile(
        skill_count=float(len(skills)),
        talent_count=float(len(talents)),
        avg_sp_cost=round(avg_sp, 2),
        min_sp_cost=round(min_sp, 2),
        max_init_sp_ratio=round(max_init_ratio, 4),
        max_duration=round(max_dur, 2),
        skill_range_expansion=range_exp,
        max_atk_multiplier=round(max_atk_mult, 3),
        max_target_count=round(max_targets, 2),
        has_manual_skill=1.0 if any(s.skill_type == "MANUAL" for s in skills) else 0.0,
        has_auto_skill=1.0 if any(s.skill_type == "AUTO" for s in skills) else 0.0,
        has_passive_skill=1.0 if any(s.skill_type == "PASSIVE" for s in skills) else 0.0,
        has_infinite_skill=1.0 if any(s.is_infinite for s in skills) else 0.0,
        has_ammo_skill=1.0 if any(s.is_ammo for s in skills) else 0.0,
        has_multi_charge=1.0 if any(s.max_charge > 1 for s in skills) else 0.0,
        has_attack_sp=1.0 if any(s.sp_type == "INCREASE_WHEN_ATTACK" for s in skills) else 0.0,
        has_defensive_sp=1.0 if any(s.sp_type == "INCREASE_WHEN_TAKEN_DAMAGE" for s in skills) else 0.0,
        cap_arts_damage=cap_arts,
        cap_true_damage=cap_true,
        cap_elemental=cap_elem,
        cap_healing=cap_heal,
        cap_aoe=cap_aoe,
        cap_crowd_control=cap_cc,
        cap_slow=cap_slow,
        cap_debuff=cap_debuff,
        cap_buff_support=cap_buff,
        cap_dp_gen=cap_dp,
        cap_fast_redeploy=cap_frd,
        cap_shift=cap_shift,
        cap_summon=cap_summon,
        cap_stealth_reveal=cap_stealth,
        cap_survivability_kit=cap_surv,
        module_count=float(modules.count),
    )


def is_playable_operator(char_id: str, raw_char: dict[str, Any]) -> bool:
    """Filter out tokens, stage traps, and unobtainable NPC/event-only entries."""
    if not char_id.startswith("char_"):
        return False
    if raw_char.get("isNotObtainable"):
        return False
    if raw_char.get("profession") in _EXCLUDED_PROFESSIONS:
        return False
    phases = raw_char.get("phases") or []
    if not phases:
        return False
    return True


def parse_single_operator(
    char_id: str,
    raw_char: dict[str, Any],
    *,
    range_table: dict[str, Any] | None = None,
    skill_table: dict[str, Any] | None = None,
    uniequip_table: dict[str, Any] | None = None,
    battle_equip_table: dict[str, Any] | None = None,
) -> OperatorStats:
    """Parse one raw character_table entry into a validated OperatorStats model."""
    range_table = range_table or {}
    skill_table = skill_table or {}
    uniequip_table = uniequip_table or {}
    battle_equip_table = battle_equip_table or {}

    phases = raw_char["phases"]
    max_phase_idx = len(phases) - 1
    final_phase = phases[max_phase_idx]
    key_frames = final_phase.get("attributesKeyFrames") or []
    if not key_frames:
        raise ValueError(f"{char_id}: missing attributesKeyFrames in final phase")

    final_frame = key_frames[-1]
    stats = final_frame["data"]

    phase_specs: list[OperatorPhaseSpec] = []
    for p_idx, p_data in enumerate(phases):
        p_frames = p_data.get("attributesKeyFrames") or []
        if not p_frames:
            raise ValueError(f"{char_id}: missing attributesKeyFrames in phase {p_idx}")
        first_d = p_frames[0]["data"]
        last_d = p_frames[-1]["data"]
        p_range_id = p_data.get("rangeId")
        p_range_tiles, p_range_forward = _extract_range_geometry(p_range_id, range_table)
        phase_specs.append(
            OperatorPhaseSpec(
                phase=p_idx,
                max_level=int(p_data.get("maxLevel") or p_frames[-1].get("level") or 1),
                min_hp=int(first_d["maxHp"]),
                max_hp=int(last_d["maxHp"]),
                min_atk=int(first_d["atk"]),
                max_atk=int(last_d["atk"]),
                min_def=int(first_d["def"]),
                max_def=int(last_d["def"]),
                min_magic_resistance=float(first_d["magicResistance"]),
                max_magic_resistance=float(last_d["magicResistance"]),
                cost=int(last_d["cost"]),
                block_cnt=int(last_d["blockCnt"]),
                attack_speed=float(last_d["attackSpeed"]),
                base_attack_time=float(last_d["baseAttackTime"]),
                respawn_time=int(last_d["respawnTime"]),
                range_id=p_range_id,
                range_tiles=p_range_tiles,
                range_max_forward=p_range_forward,
            )
        )

    range_id = final_phase.get("rangeId")
    range_tiles, range_max_forward = _extract_range_geometry(range_id, range_table)
    favor_hp, favor_atk, favor_def, favor_res = _extract_favor_bonuses(raw_char)

    sub_prof_id = raw_char.get("subProfessionId") or "unknown"
    sub_prof_dict = uniequip_table.get("subProfDict") or {}
    sub_prof_name = (sub_prof_dict.get(sub_prof_id) or {}).get("subProfessionName", "")

    tags = [t for t in (raw_char.get("tagList") or []) if t]
    trait_desc = clean_rich_text(raw_char.get("description"))
    modules = _extract_module_summary(char_id, uniequip_table, battle_equip_table)
    skills = _extract_skills(raw_char, skill_table, range_table)
    talents = _extract_talents(raw_char)
    potentials = _extract_potentials(raw_char)
    kit = _extract_kit_profile(
        tags=tags,
        trait_desc=trait_desc,
        base_range_tiles=range_tiles,
        skills=skills,
        talents=talents,
        modules=modules,
    )

    return OperatorStats(
        char_id=char_id,
        name=raw_char["name"],
        appellation=raw_char.get("appellation") or "",
        rarity=parse_rarity(raw_char["rarity"]),
        profession=raw_char["profession"],
        sub_profession_id=sub_prof_id,
        sub_profession_name=sub_prof_name,
        position=raw_char["position"],
        tags=tags,
        max_phase=max_phase_idx,
        max_level=int(final_phase.get("maxLevel") or final_frame.get("level") or 1),
        max_hp=int(stats["maxHp"]),
        atk=int(stats["atk"]),
        defense=int(stats["def"]),
        magic_resistance=float(stats["magicResistance"]),
        cost=int(stats["cost"]),
        block_cnt=int(stats["blockCnt"]),
        attack_speed=float(stats["attackSpeed"]),
        base_attack_time=float(stats["baseAttackTime"]),
        respawn_time=int(stats["respawnTime"]),
        favor_max_hp=favor_hp,
        favor_atk=favor_atk,
        favor_def=favor_def,
        favor_magic_resistance=favor_res,
        range_id=range_id,
        range_tiles=range_tiles,
        range_max_forward=range_max_forward,
        modules=modules,
        trait_description=trait_desc,
        skills=skills,
        talents=talents,
        potentials=potentials,
        kit=kit,
        phases=phase_specs,
    )


def parse_operators_from_tables(
    character_table: dict[str, Any],
    range_table: dict[str, Any] | None = None,
    skill_table: dict[str, Any] | None = None,
    uniequip_table: dict[str, Any] | None = None,
    battle_equip_table: dict[str, Any] | None = None,
) -> list[OperatorStats]:
    """Parse all playable operators from loaded table dictionaries."""
    operators: list[OperatorStats] = []
    for char_id in sorted(character_table.keys()):
        raw_char = character_table[char_id]
        if not is_playable_operator(char_id, raw_char):
            continue
        operators.append(
            parse_single_operator(
                char_id,
                raw_char,
                range_table=range_table,
                skill_table=skill_table,
                uniequip_table=uniequip_table,
                battle_equip_table=battle_equip_table,
            )
        )
    return operators


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required gamedata file not found: {path}. Run `python -m src.sync` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def parse_operators_from_cache(
    *,
    data_dir: Path = DATA_DIR,
    lock_path: Path = LOCK_FILE,
    server: str | None = None,
) -> list[OperatorStats]:
    """Load synced JSON tables for the configured server and return validated OperatorStats."""
    lock_data = load_lock(lock_path)
    target_server = server or lock_data.get("server", "kr")
    excel_dir = data_dir / target_server / "gamedata" / "excel"

    character_table = _load_json(excel_dir / "character_table.json")
    range_table = _load_json(excel_dir / "range_table.json")
    skill_table = _load_json(excel_dir / "skill_table.json")
    uniequip_table = _load_json(excel_dir / "uniequip_table.json")
    battle_equip_table = _load_json(excel_dir / "battle_equip_table.json")

    return parse_operators_from_tables(
        character_table,
        range_table=range_table,
        skill_table=skill_table,
        uniequip_table=uniequip_table,
        battle_equip_table=battle_equip_table,
    )
