"""Self-maintaining 2-tier (Solid / Soft) stage gimmick & enemy trait auditor.

Single Source of Truth (SSOT) architecture:
  - Devices & Tiles: derived directly from `src.sim.native_bridge` (`SUPPORTED_DEVICE_IDS`,
    `SUPPORTED_TILE_KEYS`, `COSMETIC_DEVICE_IDS`, `COSMETIC_TILE_KEYS`).
  - Runes & GlobalBuffs: derived directly from `StageRuneModifiers.unhandled_runes` /
    `soft_unhandled_runes` populated by `_parse_stage_runes` in `src.sim.battle_sim`.
  - Enemy Skills & Talents: derived directly from `StageEnemyEntry.unhandled_skills` /
    `unhandled_talents` populated by `_resolve_stage_enemy_entry` in `src.sim.stage`,
    plus `audit_enemy_entry` and a minimal override map for special map-level enemy scripts.

Severity tiers:
  - **solid** (sim-impacting): shown in Map Viewer GUI & CLI; determines `is_clean`.
  - **soft**  (non-sim-impacting / cosmetic / inactive-mode / minor unparsed metadata):
              hidden from GUI to prevent noise, inspectable via CLI (`python -m src.sim.gimmick_audit`).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from src.sim.battle_sim_models import StageRuneModifiers
from src.sim.enemy_audit import audit_enemy_entry
from src.sim.stage import StageProfile, StageRepository

# Minimal override map ONLY for enemies with custom map-level scripts not captured by
# generic skill/talent parsing (e.g. civilian protection, Norport spy reveal, boss map scripts).
SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS: dict[str, str] = {
    "enemy_3001_upeopl": "우르수스 평민(보호 대상 민간인 미구현)",
    "enemy_1313_wdfmr": "노포트 평민(시야/민간인 판별 미구현)",
    "enemy_1314_wdnjd": "밀정(시야 판별 미구현)",
    "enemy_1367_dseed": "블러드 앰버(제단/선혈 기믹 미구현)",
    "enemy_1369_bmbcar1": "위상 폭탄(선혈/주술 기믹 미구현)",
    "enemy_1370_bmbcar2": "중립 위상 폭탄(미구현)",
    "enemy_1504_cqbw": "보스 W(지뢰/C4 특수 패턴 미구현)",
    "enemy_1508_faust": "보스 파우스트(보라 발리스타 소환/은신 저격 미구현)",
    "enemy_1266_nhapos": "나흐체러르 추종자(유충 포식 기믹 미구현)",
    "enemy_1420_lrmm": "활성 오리지늄 폭풍(14지 특수 기믹 미구현)",
    "enemy_10072_mpprhd": "PRTS 침입 호출(15지 특수 기믹 미구현)",
    "enemy_10211_murad": "누출원(17지 균열 기믹 미구현)",
}


@dataclass(frozen=True)
class GimmickWarning:
    severity: str  # "solid" | "soft"
    category: str  # "tile" | "device" | "rune" | "enemy"
    code: str
    detail: str


@dataclass
class StageGimmickAudit:
    stage_id: str
    stage_code: str
    is_clean: bool
    # Solid (sim-impacting) lists — backward-compatible with sim_to_real_audit & API
    unsupported_tiles: list[str] = field(default_factory=list)
    unsupported_runes: list[str] = field(default_factory=list)
    unsupported_enemies: list[str] = field(default_factory=list)
    unsupported_devices: list[str] = field(default_factory=list)
    # Soft (non-sim-impacting / CLI-only) lists
    soft_tiles: list[str] = field(default_factory=list)
    soft_runes: list[str] = field(default_factory=list)
    soft_enemies: list[str] = field(default_factory=list)
    soft_devices: list[str] = field(default_factory=list)
    # Structured warning entries
    solid_warnings: list[GimmickWarning] = field(default_factory=list)
    soft_warnings: list[GimmickWarning] = field(default_factory=list)

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "is_clean": bool(self.is_clean),
            "unsupported_tiles": list(self.unsupported_tiles),
            "unsupported_runes": list(self.unsupported_runes),
            "unsupported_enemies": list(self.unsupported_enemies),
            "unsupported_devices": list(self.unsupported_devices),
            "solid_warnings": [asdict(w) for w in self.solid_warnings],
            "soft_warning_count": len(self.soft_warnings),
        }


def audit_stage_gimmicks(
    stage: StageProfile,
    level_json: dict[str, Any] | None,
    *,
    challenge_mode: bool = False,
    runes: StageRuneModifiers | None = None,
) -> StageGimmickAudit:
    """Classify unimplemented stage mechanics into `solid` (GUI+CLI) and `soft` (CLI-only) warnings."""
    from src.sim.battle_sim import _parse_stage_runes
    from src.sim.native_bridge import (
        COSMETIC_DEVICE_IDS,
        COSMETIC_TILE_KEYS,
        SUPPORTED_DEVICE_IDS,
        SUPPORTED_TILE_KEYS,
    )

    rows = len(stage.tile_grid)
    if runes is None and level_json is not None:
        runes = _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=rows)
    elif runes is None:
        runes = StageRuneModifiers()

    solid_warnings: list[GimmickWarning] = []
    soft_warnings: list[GimmickWarning] = []

    # 1. Tiles (SSOT: native_bridge.SUPPORTED_TILE_KEYS / COSMETIC_TILE_KEYS)
    solid_tiles: set[str] = set()
    soft_tiles: set[str] = set()
    for row in stage.tile_grid:
        for cell in row:
            tk = cell.tile_key
            if not tk or tk in SUPPORTED_TILE_KEYS:
                continue
            if tk in COSMETIC_TILE_KEYS:
                soft_tiles.add(tk)
            else:
                solid_tiles.add(tk)
    for tk in sorted(solid_tiles):
        solid_warnings.append(GimmickWarning("solid", "tile", tk, tk))
    for tk in sorted(soft_tiles):
        soft_warnings.append(GimmickWarning("soft", "tile", tk, f"{tk} (비전투/표시용 타일)"))

    # 2. Predefined devices (SSOT: native_bridge.SUPPORTED_DEVICE_IDS / COSMETIC_DEVICE_IDS)
    solid_devices: set[str] = set()
    soft_devices: set[str] = set()
    for pdev in stage.predefined_devices:
        did = pdev.device_id
        if not did or did in SUPPORTED_DEVICE_IDS:
            continue
        enabled_by_rune = bool(pdev.alias and runes.predef_enable_overrides.get(pdev.alias, False))
        if did in COSMETIC_DEVICE_IDS:
            soft_devices.add(did)
        elif pdev.hidden and not enabled_by_rune:
            soft_devices.add(f"{did}(hidden)")
        else:
            solid_devices.add(did)
    # If a device_id is already solid on the map, don't duplicate it as hidden soft warn
    soft_devices = {d for d in soft_devices if d.split("(", 1)[0] not in solid_devices}
    for did in sorted(solid_devices):
        solid_warnings.append(GimmickWarning("solid", "device", did, did))
    for did in sorted(soft_devices):
        detail = f"{did} (비활성/장식 장치)" if "(hidden)" not in did else did
        soft_warnings.append(GimmickWarning("soft", "device", did.split("(", 1)[0], detail))

    # 3. Runes & GlobalBuffs (SSOT: _parse_stage_runes unhandled_runes / soft_unhandled_runes)
    solid_runes = sorted(set(runes.unhandled_runes))
    soft_runes = sorted(set(runes.soft_unhandled_runes))
    for rk in solid_runes:
        solid_warnings.append(GimmickWarning("solid", "rune", rk, rk))
    for rk in soft_runes:
        soft_warnings.append(GimmickWarning("soft", "rune", rk, rk))

    # 4. Enemies (SSOT: StageEnemyEntry.unhandled_skills / unhandled_talents + enemy_audit + special overrides)
    solid_enemies: list[str] = []
    soft_enemies: list[str] = []
    seen_solid_eids: set[str] = set()

    for ent in stage.enemies.entries:
        eid = ent.enemy_id
        lvl_type = str(ent.level_type or "NORMAL").upper()

        if eid in SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS:
            label = f"{eid}({ent.name})"
            detail = SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS[eid]
            solid_enemies.append(label)
            seen_solid_eids.add(eid)
            solid_warnings.append(GimmickWarning("solid", "enemy", eid, detail))
            continue

        # Structural enemy parser audit issues
        for issue in audit_enemy_entry(ent):
            if issue.severity == "error" and eid not in seen_solid_eids:
                label = f"{eid}({ent.name})"
                solid_enemies.append(label)
                seen_solid_eids.add(eid)
                solid_warnings.append(GimmickWarning("solid", "enemy", eid, f"{ent.name}: {issue.message}"))
            elif issue.severity == "warning":
                label = f"{eid}({ent.name})[{issue.code}]"
                soft_enemies.append(label)
                soft_warnings.append(GimmickWarning("soft", "enemy", eid, f"{ent.name}: {issue.message}"))

        if ent.is_untargetable:
            if ent.unhandled_skills or ent.unhandled_talents:
                items = list(ent.unhandled_skills[:2]) + list(ent.unhandled_talents[:2])
                label = f"{eid}({ent.name}): {', '.join(items)}"
                soft_enemies.append(label)
                soft_warnings.append(GimmickWarning("soft", "enemy", eid, f"{ent.name} (비전투 오브젝트): {', '.join(items)}"))
            continue

        # Active periodic skills not matched by `_resolve_stage_enemy_entry`
        if ent.unhandled_skills:
            sk_str = ", ".join(ent.unhandled_skills[:3])
            if lvl_type in ("BOSS", "ELITE"):
                if eid not in seen_solid_eids:
                    label = f"{eid}({ent.name}): {sk_str}"
                    solid_enemies.append(label)
                    seen_solid_eids.add(eid)
                    solid_warnings.append(
                        GimmickWarning("solid", "enemy", eid, f"{ent.name} [{lvl_type}] 미구현 스킬: {sk_str}")
                    )
            else:
                label = f"{eid}({ent.name}): {sk_str}"
                soft_enemies.append(label)
                soft_warnings.append(
                    GimmickWarning("soft", "enemy", eid, f"{ent.name} 미구현 스킬: {sk_str}")
                )

        # Unconsumed talentBlackboard prefixes & passive skills -> soft warn (CLI visibility)
        if ent.unhandled_talents:
            t_str = ", ".join(ent.unhandled_talents[:4])
            label = f"{eid}({ent.name}): {t_str}"
            soft_enemies.append(label)
            soft_warnings.append(
                GimmickWarning("soft", "enemy", eid, f"{ent.name} 미파싱 특성: {t_str}")
            )

    solid_enemies_sorted = sorted(dict.fromkeys(solid_enemies))
    soft_enemies_sorted = sorted(dict.fromkeys(soft_enemies))
    is_clean = len(solid_warnings) == 0

    return StageGimmickAudit(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        is_clean=is_clean,
        unsupported_tiles=sorted(solid_tiles),
        unsupported_runes=solid_runes,
        unsupported_enemies=solid_enemies_sorted,
        unsupported_devices=sorted(solid_devices),
        soft_tiles=sorted(soft_tiles),
        soft_runes=soft_runes,
        soft_enemies=soft_enemies_sorted,
        soft_devices=sorted(soft_devices),
        solid_warnings=solid_warnings,
        soft_warnings=soft_warnings,
    )


def format_stage_audit_cli(audit: StageGimmickAudit, *, show_solid: bool = True, show_soft: bool = True) -> str:
    """Format a single stage's 2-tier gimmick audit for CLI output."""
    status = "CLEAN" if audit.is_clean else f"SOLID_WARN({len(audit.solid_warnings)})"
    if audit.soft_warnings:
        status += f" | SOFT_WARN({len(audit.soft_warnings)})"
    lines = [f"[{audit.stage_code} ({audit.stage_id})] {status}"]
    if show_solid and audit.solid_warnings:
        lines.append("  [SOLID - 시뮬레이터 영향 / GUI 표시]")
        for w in audit.solid_warnings:
            lines.append(f"    - [{w.category}] {w.detail}")
    if show_soft and audit.soft_warnings:
        lines.append("  [SOFT - 비영향/미파싱 / CLI 전용]")
        for w in audit.soft_warnings:
            lines.append(f"    - [{w.category}] {w.detail}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stonefish 2-tier (Solid/Soft) stage gimmick & enemy trait auditor"
    )
    parser.add_argument("stage", nargs="?", default=None, help="Stage code or ID (e.g. 7-18, main_01-07)")
    parser.add_argument("--cm", action="store_true", help="Audit Challenge Mode runes")
    parser.add_argument("--all", action="store_true", help="Scan all locally cached stages")
    parser.add_argument("--limit", type=int, default=0, help="Max stages to scan with --all (0 = unlimited)")
    parser.add_argument("--solid-only", action="store_true", help="Show only solid warnings")
    parser.add_argument("--soft-only", action="store_true", help="Show only soft warnings")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    repo = StageRepository()
    show_solid = not args.soft_only
    show_soft = not args.solid_only

    if args.stage and not args.all:
        stage = repo.load_stage(args.stage)
        level_json = repo.load_level_json_for_stage(stage.stage_id)
        res = audit_stage_gimmicks(stage, level_json, challenge_mode=bool(args.cm))
        if args.json:
            print(json.dumps(asdict(res), ensure_ascii=False, indent=2))
        else:
            print(format_stage_audit_cli(res, show_solid=show_solid, show_soft=show_soft))
        return

    # Scan cached stages
    repo._ensure_stage_table()
    cached_ids: list[str] = []
    for sid, meta in (repo._stage_table or {}).items():
        lvl_id = str(meta.get("levelId") or "").strip()
        if not lvl_id:
            continue
        cands = repo._level_rel_candidates(lvl_id)
        if any(
            (repo.data_dir / rel).exists()
            or (repo.data_dir / "gamedata" / rel).exists()
            or (repo.data_dir / "kr" / "gamedata" / rel).exists()
            or (repo.data_dir / "cn" / "gamedata" / rel).exists()
            for rel in cands
        ):
            cached_ids.append(sid)
    if args.limit > 0:
        cached_ids = cached_ids[: args.limit]

    solid_counts: Counter[tuple[str, str]] = Counter()
    soft_counts: Counter[tuple[str, str]] = Counter()
    clean_cnt = 0
    soft_only_cnt = 0
    solid_stage_cnt = 0
    results: list[dict[str, Any]] = []

    for sid in cached_ids:
        try:
            st = repo.load_stage(sid)
            lvl = repo.load_level_json_for_stage(sid)
            res = audit_stage_gimmicks(st, lvl, challenge_mode=bool(args.cm))
        except Exception:
            continue
        if res.is_clean:
            clean_cnt += 1
            if res.soft_warnings:
                soft_only_cnt += 1
        else:
            solid_stage_cnt += 1
        for w in res.solid_warnings:
            solid_counts[(w.category, w.code)] += 1
        for w in res.soft_warnings:
            soft_counts[(w.category, w.code)] += 1
        if args.json:
            results.append(asdict(res))

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    total = clean_cnt + solid_stage_cnt
    print(f"=== Stonefish Gimmick Audit Summary (cached stages={total}, cm={args.cm}) ===")
    print(f"  Clean (no solid warn) : {clean_cnt} (of which {soft_only_cnt} have CLI soft warns)")
    print(f"  Solid Warn stages     : {solid_stage_cnt}")
    if show_solid:
        print("\n--- Top SOLID Warnings (GUI + CLI) ---")
        for (cat, code), cnt in solid_counts.most_common(25):
            print(f"  [{cat:6s}] {code:38s} : {cnt} stages")
    if show_soft:
        print("\n--- Top SOFT Warnings (CLI only) ---")
        for (cat, code), cnt in soft_counts.most_common(25):
            print(f"  [{cat:6s}] {code:38s} : {cnt} stages")


if __name__ == "__main__":
    main()
