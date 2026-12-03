"""Stage tile & enemy parser, on-demand level fetcher, and stage tactical vectorization.

Downloads and caches `stage_table.json`, `enemy_database.json`, and individual
`levels/<levelId>.json` files on demand at the commit SHA pinned in `gamedata.lock.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import requests
from pydantic import BaseModel, ConfigDict, Field

from src.config import DATA_DIR, LOCK_FILE, MAP_CACHE_DIR, MAP_IMAGE_BASE_URL
from src.parser import clean_rich_text
from src.sync import load_lock

REQUEST_TIMEOUT = 45

HAZARD_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_volcano",
        "tile_volcano_emp",
        "tile_corrosion",
        "tile_corrosion_2",
        "tile_infection",
        "tile_pollution_road",
        "tile_smog",
        "tile_mire",
        "tile_icef",
        "tile_deepsea",
    }
)

BUFF_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_healing",
        "tile_defup",
        "tile_gazebo",
        "tile_bigforce",
        "tile_grass",
        "tile_telin",
        "tile_telout",
        "tile_rcm_crate",
        "tile_rcm_operator",
        "tile_sp_recovery",
    }
)


class StageTileSummary(BaseModel):
    """Spatial and terrain summary extracted from `mapData.tiles`."""

    model_config = ConfigDict(extra="forbid")

    rows: int = Field(ge=1)
    cols: int = Field(ge=1)
    total_tiles: int = Field(ge=1)
    melee_tiles: int = Field(default=0, ge=0)
    ranged_tiles: int = Field(default=0, ge=0)
    all_buildable_tiles: int = Field(default=0, ge=0)
    hole_tiles: int = Field(default=0, ge=0)
    hazard_tiles: int = Field(default=0, ge=0)
    buff_tiles: int = Field(default=0, ge=0)
    spawn_tiles: int = Field(default=0, ge=0)
    goal_tiles: int = Field(default=0, ge=0)
    special_tile_counts: dict[str, int] = Field(default_factory=dict)

    @property
    def total_deployable(self) -> int:
        return self.melee_tiles + self.ranged_tiles + self.all_buildable_tiles

    @property
    def melee_ratio(self) -> float:
        denom = max(1, self.total_deployable)
        return round((self.melee_tiles + self.all_buildable_tiles) / denom, 4)

    @property
    def ranged_ratio(self) -> float:
        denom = max(1, self.total_deployable)
        return round((self.ranged_tiles + self.all_buildable_tiles) / denom, 4)


class StageEnemyEntry(BaseModel):
    """Resolved enemy statistics and spawn count for one enemy type in a stage."""

    model_config = ConfigDict(extra="forbid")

    enemy_id: str
    name: str
    level_type: str = "NORMAL"  # NORMAL | ELITE | BOSS
    motion: str = "WALK"  # WALK | FLY
    apply_way: str = "MELEE"  # MELEE | RANGED | ALL | NONE
    count: int = Field(default=1, ge=0)
    max_hp: float = Field(default=0.0, ge=0.0)
    atk: float = Field(default=0.0, ge=0.0)
    defense: float = Field(default=0.0, ge=0.0)
    magic_resistance: float = Field(default=0.0, ge=0.0, le=100.0)
    move_speed: float = Field(default=1.0, ge=0.0)
    base_attack_time: float = Field(default=2.0, gt=0.0)
    mass_level: int = Field(default=0)
    range_radius: float = Field(default=0.0, ge=0.0)
    stun_immune: bool = False
    silence_immune: bool = False
    sleep_immune: bool = False
    frozen_immune: bool = False
    is_stealth: bool = False
    deals_arts: bool = False
    deals_elemental: bool = False


class StageEnemySummary(BaseModel):
    """Aggregated enemy wave, defense, and threat statistics for a stage."""

    model_config = ConfigDict(extra="forbid")

    total_enemies: int = Field(default=0, ge=0)
    elite_count: int = Field(default=0, ge=0)
    boss_count: int = Field(default=0, ge=0)
    aerial_count: int = Field(default=0, ge=0)
    ranged_enemy_count: int = Field(default=0, ge=0)
    stealth_count: int = Field(default=0, ge=0)
    arts_enemy_count: int = Field(default=0, ge=0)
    elemental_enemy_count: int = Field(default=0, ge=0)
    dual_tank_count: int = Field(default=0, ge=0)  # DEF >= 800 AND RES >= 50
    light_enemy_count: int = Field(default=0, ge=0)  # massLevel <= 3
    cc_vulnerable_elite_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    avg_def: float = Field(default=0.0, ge=0.0)
    p90_def: float = Field(default=0.0, ge=0.0)
    max_def: float = Field(default=0.0, ge=0.0)
    avg_res: float = Field(default=0.0, ge=0.0)
    p90_res: float = Field(default=0.0, ge=0.0)
    max_res: float = Field(default=0.0, ge=0.0)
    max_hp: float = Field(default=0.0, ge=0.0)
    total_hp: float = Field(default=0.0, ge=0.0)
    p90_atk: float = Field(default=0.0, ge=0.0)
    max_atk: float = Field(default=0.0, ge=0.0)
    peak_spawn_rate: float = Field(default=0.0, ge=0.0)  # enemies / sec in densest burst
    early_rush_count: int = Field(default=0, ge=0)  # enemies spawning within first 25s
    entries: list[StageEnemyEntry] = Field(default_factory=list)


class StageTileCell(BaseModel):
    """Single tile cell inside the stage's top-down 2D map grid."""

    model_config = ConfigDict(extra="forbid")

    row: int = Field(ge=0)
    col: int = Field(ge=0)
    tile_key: str = ""
    buildable_type: str = "NONE"  # MELEE | RANGED | ALL | NONE
    height_type: str = "LOWLAND"  # LOWLAND | HIGHLAND
    passable_mask: str = "ALL"  # ALL | FLY_ONLY | NONE


class StageRoutePreview(BaseModel):
    """Simplified enemy route polyline in top-down display `(col, row)` coordinates."""

    model_config = ConfigDict(extra="forbid")

    motion_mode: str = "WALK"  # WALK | FLY
    points: list[tuple[int, int]] = Field(default_factory=list)


class StageListEntry(BaseModel):
    """Lightweight stage index entry for GUI/CLI stage browsing."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    stage_type: str = "MAIN"
    zone_id: str = ""
    danger_level: str = ""
    level_id: str = ""


class StageMapLayout(BaseModel):
    """Lightweight tile-grid & route layout parsed solely from `level_*.json`."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    rows: int = Field(ge=1)
    cols: int = Field(ge=1)
    melee_tiles: int = Field(default=0, ge=0)
    ranged_tiles: int = Field(default=0, ge=0)
    all_buildable_tiles: int = Field(default=0, ge=0)
    hole_tiles: int = Field(default=0, ge=0)
    hazard_tiles: int = Field(default=0, ge=0)
    buff_tiles: int = Field(default=0, ge=0)
    tile_grid: list[list[StageTileCell]] = Field(default_factory=list)
    routes_preview: list[StageRoutePreview] = Field(default_factory=list)


class StageProfile(BaseModel):
    """Complete tactical profile of one Arknights stage."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    level_id: str
    danger_level: str = ""
    character_limit: int = Field(default=8, ge=1)
    max_life_point: int = Field(default=3, ge=1)
    initial_cost: int = Field(default=10, ge=0)
    max_cost: int = Field(default=99, ge=0)
    cost_increase_time: float = Field(default=1.0, gt=0.0)
    route_count: int = Field(default=1, ge=0)
    fly_route_count: int = Field(default=0, ge=0)
    tiles: StageTileSummary
    enemies: StageEnemySummary
    tile_grid: list[list[StageTileCell]] = Field(default_factory=list)
    routes_preview: list[StageRoutePreview] = Field(default_factory=list)

    def to_map_layout(self) -> StageMapLayout:
        """Return lightweight `StageMapLayout` view for the interactive map renderer."""
        return StageMapLayout(
            stage_id=self.stage_id,
            code=self.code,
            name=self.name,
            rows=self.tiles.rows,
            cols=self.tiles.cols,
            melee_tiles=self.tiles.melee_tiles,
            ranged_tiles=self.tiles.ranged_tiles,
            all_buildable_tiles=self.tiles.all_buildable_tiles,
            hole_tiles=self.tiles.hole_tiles,
            hazard_tiles=self.tiles.hazard_tiles,
            buff_tiles=self.tiles.buff_tiles,
            tile_grid=self.tile_grid,
            routes_preview=self.routes_preview,
        )

    def to_feature_vector(self) -> np.ndarray:
        """Convert stage tactical demands into a normalized numeric vector for similarity & ML."""
        e = self.enemies
        t = self.tiles
        tot = max(1, e.total_enemies)
        raw = np.array(
            [
                t.melee_ratio,
                t.ranged_ratio,
                min(1.0, t.hole_tiles / 4.0),
                min(1.0, t.hazard_tiles / 8.0),
                min(1.0, t.buff_tiles / 6.0),
                min(1.0, self.character_limit / 12.0),
                max(0.0, min(1.0, (20.0 - self.initial_cost) / 20.0)),  # DP tightness
                min(2.0, self.cost_increase_time) / 2.0,  # slower DP regen -> higher
                math.log1p(e.total_enemies) / 5.0,
                1.0 if e.boss_count > 0 else 0.0,
                min(1.0, e.elite_count / max(1.0, tot * 0.3)),
                e.aerial_count / tot,
                e.ranged_enemy_count / tot,
                e.stealth_count / tot,
                e.arts_enemy_count / tot,
                1.0 if e.elemental_enemy_count > 0 else 0.0,
                e.dual_tank_count / tot,
                min(1.0, e.avg_def / 1000.0),
                min(1.0, e.p90_def / 1500.0),
                min(1.0, e.avg_res / 70.0),
                min(1.0, e.p90_res / 80.0),
                min(1.0, math.log1p(e.max_hp) / 12.0),
                min(1.0, e.max_atk / 2500.0),
                min(1.0, e.peak_spawn_rate / 2.0),
                min(1.0, e.early_rush_count / 10.0),
                e.cc_vulnerable_elite_ratio,
            ],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(raw))
        return raw / norm if norm > 1e-12 else raw


def _fetch_and_cache_gamedata_file(
    rel_path: str,
    *,
    data_dir: Path = DATA_DIR,
    lock_file: Path = LOCK_FILE,
    force: bool = False,
) -> Path:
    """Download a single gamedata file at the pinned lock SHA if not cached locally."""
    lock = load_lock(lock_file)
    repo = lock["repo"]
    sha = lock["commit_sha"]
    server = lock.get("server", "kr")
    full_rel = rel_path if rel_path.startswith(f"{server}/") else f"{server}/gamedata/{rel_path}"
    dest = data_dir / full_rel
    if dest.exists() and not force:
        return dest

    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{full_rel}"
    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return dest


def _extract_mval(node: Any, default: Any = None) -> Any:
    if isinstance(node, dict) and "m_defined" in node:
        return node.get("m_value") if node.get("m_defined") else default
    return default if node is None else node


def _merge_enemy_data(base_ed: dict[str, Any], override_ed: dict[str, Any] | None) -> dict[str, Any]:
    """Overlay stage-specific `overwrittenData` onto base `enemy_database.json` entry."""
    merged = dict(base_ed)
    base_attrs = dict(base_ed.get("attributes") or {})
    if override_ed:
        for k, v in override_ed.items():
            if k == "attributes" and isinstance(v, dict):
                for ak, av in v.items():
                    if isinstance(av, dict) and av.get("m_defined"):
                        base_attrs[ak] = av
            elif isinstance(v, dict) and v.get("m_defined"):
                merged[k] = v
    merged["attributes"] = base_attrs
    return merged


def _extract_tiles_and_routes(
    level_json: dict[str, Any],
) -> tuple[StageTileSummary, list[list[StageTileCell]], list[StageRoutePreview], int, int]:
    """Parse tile summary, 2D top-down tile grid, and deduplicated route polylines."""
    map_data = level_json.get("mapData") or {}
    grid = map_data.get("map") or [[0]]
    rows = max(1, len(grid))
    cols = max(1, len(grid[0]) if grid and isinstance(grid[0], list) else 1)
    tiles_raw = map_data.get("tiles") or []

    melee_t = ranged_t = all_t = hole_t = hazard_t = buff_t = spawn_t = goal_t = 0
    special_counts: dict[str, int] = {}
    for tile in tiles_raw:
        tkey = str(tile.get("tileKey") or "")
        btype = str(tile.get("buildableType") or "NONE")
        if btype == "MELEE":
            melee_t += 1
        elif btype == "RANGED":
            ranged_t += 1
        elif btype == "ALL":
            all_t += 1

        if tkey == "tile_hole":
            hole_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1
        elif tkey in ("tile_start", "tile_flystart"):
            spawn_t += 1
        elif tkey == "tile_end":
            goal_t += 1
        elif tkey in HAZARD_TILE_KEYS:
            hazard_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1
        elif tkey in BUFF_TILE_KEYS:
            buff_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1

    tile_summary = StageTileSummary(
        rows=rows,
        cols=cols,
        total_tiles=max(1, len(tiles_raw)),
        melee_tiles=melee_t,
        ranged_tiles=ranged_t,
        all_buildable_tiles=all_t,
        hole_tiles=hole_t,
        hazard_tiles=hazard_t,
        buff_tiles=buff_t,
        spawn_tiles=spawn_t,
        goal_tiles=goal_t,
        special_tile_counts=special_counts,
    )

    tile_grid: list[list[StageTileCell]] = []
    if tiles_raw and isinstance(grid, list) and grid and isinstance(grid[0], list):
        for r_idx, row_vals in enumerate(grid):
            row_cells: list[StageTileCell] = []
            for c_idx, t_idx in enumerate(row_vals):
                if isinstance(t_idx, int) and 0 <= t_idx < len(tiles_raw):
                    t_obj = tiles_raw[t_idx]
                    row_cells.append(
                        StageTileCell(
                            row=r_idx,
                            col=c_idx,
                            tile_key=str(t_obj.get("tileKey") or ""),
                            buildable_type=str(t_obj.get("buildableType") or "NONE"),
                            height_type=str(t_obj.get("heightType") or "LOWLAND"),
                            passable_mask=str(t_obj.get("passableMask") or "ALL"),
                        )
                    )
                else:
                    row_cells.append(StageTileCell(row=r_idx, col=c_idx))
            tile_grid.append(row_cells)

    routes = level_json.get("routes") or []
    fly_routes = 0
    routes_preview: list[StageRoutePreview] = []
    seen_route_keys: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    for rt in routes:
        if not isinstance(rt, dict):
            continue
        mm = str(rt.get("motionMode") or "")
        if mm in ("E_NUM", ""):
            continue
        is_fly = mm in ("FLY", "E_FLY")
        if is_fly:
            fly_routes += 1

        pts: list[tuple[int, int]] = []
        sp = rt.get("startPosition")
        if isinstance(sp, dict) and "col" in sp and "row" in sp:
            pts.append((int(sp["col"]), (rows - 1) - int(sp["row"])))
        for cp in rt.get("checkpoints") or []:
            if not isinstance(cp, dict):
                continue
            ctype = str(cp.get("type") or "")
            if ctype not in ("MOVE", "PATROL_MOVE", "APPEAR_AT_POS", ""):
                continue
            pos = cp.get("position")
            if isinstance(pos, dict) and "col" in pos and "row" in pos:
                pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                if not pts or pts[-1] != pt:
                    pts.append(pt)
        ep = rt.get("endPosition")
        if isinstance(ep, dict) and "col" in ep and "row" in ep:
            ept = (int(ep["col"]), (rows - 1) - int(ep["row"]))
            if not pts or pts[-1] != ept:
                pts.append(ept)

        if len(pts) >= 2:
            mode_norm = "FLY" if is_fly else "WALK"
            rkey = (mode_norm, tuple(pts))
            if rkey not in seen_route_keys:
                seen_route_keys.add(rkey)
                routes_preview.append(StageRoutePreview(motion_mode=mode_norm, points=pts))

    return tile_summary, tile_grid, routes_preview, len(routes), fly_routes


def parse_stage_layout_from_level_json(
    stage_meta: dict[str, Any],
    level_json: dict[str, Any],
) -> StageMapLayout:
    """Parse lightweight tile grid & routes from `level_*.json` without loading enemy DB."""
    tile_summary, tile_grid, routes_preview, _, _ = _extract_tiles_and_routes(level_json)
    return StageMapLayout(
        stage_id=str(stage_meta.get("stageId") or ""),
        code=str(stage_meta.get("code") or stage_meta.get("stageId") or ""),
        name=str(stage_meta.get("name") or ""),
        rows=tile_summary.rows,
        cols=tile_summary.cols,
        melee_tiles=tile_summary.melee_tiles,
        ranged_tiles=tile_summary.ranged_tiles,
        all_buildable_tiles=tile_summary.all_buildable_tiles,
        hole_tiles=tile_summary.hole_tiles,
        hazard_tiles=tile_summary.hazard_tiles,
        buff_tiles=tile_summary.buff_tiles,
        tile_grid=tile_grid,
        routes_preview=routes_preview,
    )


def parse_stage_from_level_json(
    stage_meta: dict[str, Any],
    level_json: dict[str, Any],
    enemy_database: dict[str, Any],
) -> StageProfile:
    """Parse a raw Arknights level JSON + enemy_database into a validated StageProfile."""
    opts = level_json.get("options") or {}
    tile_summary, tile_grid, routes_preview, total_routes, fly_routes = _extract_tiles_and_routes(
        level_json
    )

    # Index stage enemy definitions (base DB + stage overrides)
    db_refs: dict[str, tuple[int, dict[str, Any] | None]] = {}
    for ref in level_json.get("enemyDbRefs") or []:
        eid = str(ref.get("id") or "")
        if eid:
            db_refs[eid] = (int(ref.get("level") or 0), ref.get("overwrittenData"))

    # Count enemy spawns, peak spawn rate, and early rush count across waves
    spawn_counts: dict[str, int] = {}
    peak_rate = 0.0
    early_rush = 0
    elapsed_wave_est = 0.0
    for wave in level_json.get("waves") or []:
        elapsed_wave_est += float(wave.get("preDelay") or 0.0)
        frag_t = elapsed_wave_est
        for frag in wave.get("fragments") or []:
            frag_t += float(frag.get("preDelay") or 0.0)
            for act in frag.get("actions") or []:
                if str(act.get("actionType") or "") != "SPAWN":
                    continue
                if act.get("isUnharmfulAndAlwaysCountAsKilled"):
                    continue
                ekey = str(act.get("key") or "")
                cnt = max(1, int(act.get("count") or 1))
                interval = max(0.5, float(act.get("interval") or 1.0))
                act_pre = float(act.get("preDelay") or 0.0)
                if ekey:
                    spawn_counts[ekey] = spawn_counts.get(ekey, 0) + cnt
                if cnt >= 2:
                    peak_rate = max(peak_rate, 1.0 / interval)
                spawn_start = frag_t + act_pre
                if spawn_start <= 25.0:
                    # Estimate how many enemies from this action spawn within first 25s
                    in_early = min(cnt, 1 + int(max(0.0, 25.0 - spawn_start) / interval))
                    early_rush += in_early

    # Build resolved StageEnemyEntry list
    all_eids = list(dict.fromkeys([*spawn_counts.keys(), *db_refs.keys()]))
    entries: list[StageEnemyEntry] = []
    def_samples: list[float] = []
    res_samples: list[float] = []
    atk_samples: list[float] = []

    total_enemies = elite_cnt = boss_cnt = aerial_cnt = ranged_cnt = 0
    stealth_cnt = arts_cnt = elem_cnt = dual_tank_cnt = light_cnt = 0
    elite_total_for_cc = elite_cc_vuln = 0
    max_hp = total_hp = max_def = max_res = max_atk = 0.0

    for eid in all_eids:
        cnt = spawn_counts.get(eid, 0)
        if cnt == 0 and eid not in db_refs:
            continue
        lvl_idx, ov_data = db_refs.get(eid, (0, None))
        db_levels = enemy_database.get(eid) or []
        base_ed: dict[str, Any] = {}
        if db_levels:
            # Find matching level entry (fallback to level 0)
            chosen = next((item for item in db_levels if item.get("level") == lvl_idx), db_levels[0])
            base_ed = chosen.get("enemyData") or {}
        merged = _merge_enemy_data(base_ed, ov_data)
        attrs = merged.get("attributes") or {}

        e_name = str(_extract_mval(merged.get("name"), eid) or eid)
        e_desc = clean_rich_text(str(_extract_mval(merged.get("description"), "") or ""))
        e_type = str(_extract_mval(merged.get("levelType"), "NORMAL") or "NORMAL")
        e_motion = str(_extract_mval(merged.get("motion"), "WALK") or "WALK")
        e_apply = str(_extract_mval(merged.get("applyWay"), "MELEE") or "MELEE")
        e_hp = float(_extract_mval(attrs.get("maxHp"), 1000.0) or 0.0)
        e_atk = float(_extract_mval(attrs.get("atk"), 200.0) or 0.0)
        e_def = float(_extract_mval(attrs.get("def"), 0.0) or 0.0)
        e_res = float(_extract_mval(attrs.get("magicResistance"), 0.0) or 0.0)
        e_spd = float(_extract_mval(attrs.get("moveSpeed"), 1.0) or 1.0)
        e_bat = max(0.1, float(_extract_mval(attrs.get("baseAttackTime"), 2.0) or 2.0))
        e_mass = int(_extract_mval(attrs.get("massLevel"), 0) or 0)
        e_rng = float(_extract_mval(merged.get("rangeRadius"), 0.0) or 0.0)
        stun_imm = bool(_extract_mval(attrs.get("stunImmune"), False))
        sil_imm = bool(_extract_mval(attrs.get("silenceImmune"), False))
        slp_imm = bool(_extract_mval(attrs.get("sleepImmune"), False))
        frz_imm = bool(_extract_mval(attrs.get("frozenImmune"), False))

        is_stealth = "은신" in e_desc or "은신" in e_name
        deals_arts = any(k in e_desc for k in ("마법 대미지", "마법 피해", "아츠"))
        deals_elem = any(k in e_desc for k in ("원소 손상", "신경 손상", "침식 손상", "소각 손상", "쇠약 손상"))

        entries.append(
            StageEnemyEntry(
                enemy_id=eid,
                name=e_name,
                level_type=e_type,
                motion=e_motion,
                apply_way=e_apply,
                count=cnt,
                max_hp=e_hp,
                atk=e_atk,
                defense=e_def,
                magic_resistance=min(100.0, max(0.0, e_res)),
                move_speed=e_spd,
                base_attack_time=e_bat,
                mass_level=e_mass,
                range_radius=e_rng,
                stun_immune=stun_imm,
                silence_immune=sil_imm,
                sleep_immune=slp_imm,
                frozen_immune=frz_imm,
                is_stealth=is_stealth,
                deals_arts=deals_arts,
                deals_elemental=deals_elem,
            )
        )

        if cnt <= 0:
            continue
        total_enemies += cnt
        if e_type == "ELITE":
            elite_cnt += cnt
        elif e_type == "BOSS":
            boss_cnt += cnt
        if e_motion == "FLY":
            aerial_cnt += cnt
        if e_apply == "RANGED" or e_rng > 1.2:
            ranged_cnt += cnt
        if is_stealth:
            stealth_cnt += cnt
        if deals_arts:
            arts_cnt += cnt
        if deals_elem:
            elem_cnt += cnt
        if e_def >= 800.0 and e_res >= 50.0:
            dual_tank_cnt += cnt
        if e_mass <= 3 and e_motion != "FLY":
            light_cnt += cnt
        if e_type in ("ELITE", "BOSS"):
            elite_total_for_cc += cnt
            if not (stun_imm and frz_imm and slp_imm):
                elite_cc_vuln += cnt

        max_hp = max(max_hp, e_hp)
        total_hp += e_hp * cnt
        max_def = max(max_def, e_def)
        max_res = max(max_res, e_res)
        max_atk = max(max_atk, e_atk)
        def_samples.extend([e_def] * min(cnt, 50))
        res_samples.extend([e_res] * min(cnt, 50))
        atk_samples.extend([e_atk] * min(cnt, 50))

    entries.sort(key=lambda x: (0 if x.level_type == "BOSS" else (1 if x.level_type == "ELITE" else 2), -x.max_hp))

    enemy_summary = StageEnemySummary(
        total_enemies=total_enemies,
        elite_count=elite_cnt,
        boss_count=boss_cnt,
        aerial_count=aerial_cnt,
        ranged_enemy_count=ranged_cnt,
        stealth_count=stealth_cnt,
        arts_enemy_count=arts_cnt,
        elemental_enemy_count=elem_cnt,
        dual_tank_count=dual_tank_cnt,
        light_enemy_count=light_cnt,
        cc_vulnerable_elite_ratio=round(
            elite_cc_vuln / elite_total_for_cc if elite_total_for_cc > 0 else 1.0, 4
        ),
        avg_def=round(float(np.mean(def_samples)), 1) if def_samples else 0.0,
        p90_def=round(float(np.percentile(def_samples, 90)), 1) if def_samples else 0.0,
        max_def=round(max_def, 1),
        avg_res=round(float(np.mean(res_samples)), 1) if res_samples else 0.0,
        p90_res=round(float(np.percentile(res_samples, 90)), 1) if res_samples else 0.0,
        max_res=round(max_res, 1),
        max_hp=round(max_hp, 1),
        total_hp=round(total_hp, 1),
        p90_atk=round(float(np.percentile(atk_samples, 90)), 1) if atk_samples else 0.0,
        max_atk=round(max_atk, 1),
        peak_spawn_rate=round(peak_rate, 3),
        early_rush_count=early_rush,
        entries=entries,
    )

    return StageProfile(
        stage_id=str(stage_meta.get("stageId") or ""),
        code=str(stage_meta.get("code") or stage_meta.get("stageId") or ""),
        name=str(stage_meta.get("name") or ""),
        level_id=str(stage_meta.get("levelId") or ""),
        danger_level=str(stage_meta.get("dangerLevel") or ""),
        character_limit=max(1, int(opts.get("characterLimit") or 8)),
        max_life_point=max(1, int(opts.get("maxLifePoint") or 3)),
        initial_cost=max(0, int(opts.get("initialCost") or 10)),
        max_cost=max(0, int(opts.get("maxCost") or 99)),
        cost_increase_time=max(0.1, float(opts.get("costIncreaseTime") or 1.0)),
        route_count=total_routes,
        fly_route_count=fly_routes,
        tiles=tile_summary,
        enemies=enemy_summary,
        tile_grid=tile_grid,
        routes_preview=routes_preview,
    )


def map_image_candidates(stage_id: str, level_id: str = "") -> list[str]:
    """Return prioritized PNG filenames in `yuanyan3060/ArknightsGameResource/main/map`."""
    base_sid = stage_id.split("#", 1)[0].strip()
    cands: list[str] = []
    if base_sid:
        cands.append(base_sid)
    if level_id:
        stem = level_id.replace("\\", "/").rsplit("/", 1)[-1]
        if stem.lower().startswith("level_"):
            stem = stem[6:]
        if stem:
            cands.append(stem)

    expanded: list[str] = []
    for name in cands:
        expanded.append(name)
        low = name.lower()
        if low.startswith("easy_sub_"):
            expanded.append("sub_" + name[len("easy_sub_") :])
        elif low.startswith("easy_"):
            expanded.append("main_" + name[len("easy_") :])
        elif low.startswith("tough_"):
            expanded.append("main_" + name[len("tough_") :])
        if "_rep_" in low:
            expanded.append(low.replace("_rep_", "_"))
        if "_perm_" in low:
            expanded.append(low.replace("_perm_", "_"))

    out: list[str] = []
    seen: set[str] = set()
    for name in expanded:
        fname = f"{name.lower()}.png"
        if fname not in seen:
            seen.add(fname)
            out.append(fname)
    return out


STAGE_TYPE_ORDER: dict[str, int] = {
    "MAIN": 0,
    "SUB": 1,
    "DAILY": 2,
    "CAMPAIGN": 3,
    "ACTIVITY": 4,
    "CLIMB_TOWER": 5,
}


class StageRepository:
    """Lazy-loading stage metadata, enemy DB, map image cache, and level JSON parser."""

    def __init__(
        self,
        *,
        data_dir: Path = DATA_DIR,
        lock_file: Path = LOCK_FILE,
        map_cache_dir: Path = MAP_CACHE_DIR,
    ):
        self.data_dir = data_dir
        self.lock_file = lock_file
        self.map_cache_dir = map_cache_dir
        self._stage_table: dict[str, dict[str, Any]] | None = None
        self._tile_info: dict[str, dict[str, Any]] | None = None
        self._zone_names: dict[str, str] | None = None
        self._enemy_db: dict[str, Any] | None = None
        self._profile_cache: dict[str, StageProfile] = {}
        self._layout_cache: dict[str, StageMapLayout] = {}
        self._missing_map_keys: set[str] = set()

    def _ensure_stage_table(self) -> None:
        if self._stage_table is None:
            st_path = _fetch_and_cache_gamedata_file(
                "excel/stage_table.json", data_dir=self.data_dir, lock_file=self.lock_file
            )
            raw = json.loads(st_path.read_text(encoding="utf-8"))
            self._stage_table = raw.get("stages") or {}
            raw_ti = raw.get("tileInfo") or {}
            self._tile_info = {
                str(k): {
                    "tileKey": str(v.get("tileKey") or k),
                    "name": clean_rich_text(str(v.get("name") or k)),
                    "description": clean_rich_text(str(v.get("description") or "")),
                    "isFunctional": bool(v.get("isFunctional", False)),
                }
                for k, v in raw_ti.items()
                if isinstance(v, dict)
            }

    def get_tile_info(self) -> dict[str, dict[str, Any]]:
        """Return official game `tileInfo` dictionary from `stage_table.json`."""
        self._ensure_stage_table()
        return self._tile_info or {}

    def get_zone_names(self) -> dict[str, str]:
        """Return official Korean zone/chapter labels from `zone_table.json`."""
        if self._zone_names is None:
            try:
                zt_path = _fetch_and_cache_gamedata_file(
                    "excel/zone_table.json", data_dir=self.data_dir, lock_file=self.lock_file
                )
                raw = json.loads(zt_path.read_text(encoding="utf-8"))
                zones = raw.get("zones") or {}
                out: dict[str, str] = {}
                for zid, zv in zones.items():
                    if not isinstance(zv, dict):
                        continue
                    f1 = str(zv.get("zoneNameFirst") or "").strip()
                    f2 = str(zv.get("zoneNameSecond") or "").strip()
                    label = f"{f1} · {f2}" if (f1 and f2) else (f2 or f1 or str(zid))
                    out[str(zid)] = label
                self._zone_names = out
            except Exception:
                self._zone_names = {}
        return self._zone_names

    def _ensure_tables(self) -> None:
        self._ensure_stage_table()
        if self._enemy_db is None:
            edb_path = _fetch_and_cache_gamedata_file(
                "levels/enemydata/enemy_database.json",
                data_dir=self.data_dir,
                lock_file=self.lock_file,
            )
            self._enemy_db = json.loads(edb_path.read_text(encoding="utf-8"))

    def list_playable_stages(self) -> list[StageListEntry]:
        """Return playable stages (excluding `#f#` challenge & `EASY` story duplicates)."""
        self._ensure_stage_table()
        assert self._stage_table is not None
        entries: list[StageListEntry] = []
        for sid, meta in self._stage_table.items():
            if not meta.get("levelId") or sid.endswith("#f#"):
                continue
            if str(meta.get("diffGroup") or "") == "EASY" or sid.startswith("easy_"):
                continue
            stype = str(meta.get("stageType") or "MAIN")
            if stype == "GUIDE":
                continue
            code = str(meta.get("code") or sid)
            name = str(meta.get("name") or "")
            entries.append(
                StageListEntry(
                    stage_id=sid,
                    code=code,
                    name=name,
                    stage_type=stype,
                    zone_id=str(meta.get("zoneId") or ""),
                    danger_level=str(meta.get("dangerLevel") or ""),
                    level_id=str(meta.get("levelId") or ""),
                )
            )

        def _sort_key(e: StageListEntry) -> tuple[int, int, str]:
            # Put standard `main_` stages ahead of `tough_` (adversity) variants
            sub_rank = 0
            if e.stage_id.startswith("main_"):
                sub_rank = 0
            elif e.stage_id.startswith("sub_"):
                sub_rank = 1
            elif e.stage_id.startswith("hard_"):
                sub_rank = 2
            elif e.stage_id.startswith("tough_"):
                sub_rank = 3
            else:
                sub_rank = 4
            return (STAGE_TYPE_ORDER.get(e.stage_type, 9), sub_rank, e.stage_id)

        entries.sort(key=_sort_key)
        return entries

    def _level_rel_candidates(self, level_id: str) -> list[str]:
        norm = level_id.replace("\\", "/").strip().lower()
        cands = [f"levels/{norm}.json"]
        if "/level_easy_sub_" in norm:
            cands.append(f"levels/{norm.replace('/level_easy_sub_', '/level_sub_')}.json")
        if "/level_easy_" in norm:
            cands.append(f"levels/{norm.replace('/level_easy_', '/level_main_')}.json")
        if "/level_tough_" in norm:
            cands.append(f"levels/{norm.replace('/level_tough_', '/level_main_')}.json")
        return list(dict.fromkeys(cands))

    def _load_level_json(self, level_id: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for rel in self._level_rel_candidates(level_id):
            try:
                lvl_path = _fetch_and_cache_gamedata_file(
                    rel, data_dir=self.data_dir, lock_file=self.lock_file
                )
                return json.loads(lvl_path.read_text(encoding="utf-8"))
            except Exception as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise FileNotFoundError(f"Level JSON not found for levelId='{level_id}'")

    def fetch_map_image(
        self,
        stage_id: str,
        level_id: str = "",
        *,
        force: bool = False,
    ) -> tuple[Path | None, str | None]:
        """Fetch and cache the official stage map PNG from ArknightsGameResource/map."""
        cands = map_image_candidates(stage_id, level_id)
        if not cands:
            return None, None

        self.map_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = f"{stage_id}|{level_id}"
        if not force:
            for fname in cands:
                local = self.map_cache_dir / fname
                if local.exists() and local.stat().st_size > 100:
                    return local, f"{MAP_IMAGE_BASE_URL}/{fname}"
            if cache_key in self._missing_map_keys:
                return None, None
        else:
            self._missing_map_keys.discard(cache_key)

        for fname in cands:
            url = f"{MAP_IMAGE_BASE_URL}/{fname}"
            try:
                resp = requests.get(url, timeout=15)
            except requests.RequestException:
                continue
            if resp.status_code == 200 and resp.content.startswith(b"\x89PNG"):
                local = self.map_cache_dir / fname
                local.write_bytes(resp.content)
                return local, url
        self._missing_map_keys.add(cache_key)
        return None, None

    def resolve_stage_meta(self, query: str) -> dict[str, Any]:
        """Resolve a stage by code (`7-18`, `1-7`, `JT8-3`), stageId (`main_07-16`), or name."""
        self._ensure_tables()
        assert self._stage_table is not None
        q = query.strip()
        if not q:
            raise LookupError("스테이지 코드 또는 ID를 입력하세요.")
        if q in self._stage_table:
            return self._stage_table[q]

        q_low = q.lower()
        # Prefer standard playable stages (with valid levelId, non-challenge duplicate first)
        exact_code = [
            v
            for v in self._stage_table.values()
            if str(v.get("code") or "").lower() == q_low
            and v.get("levelId")
            and not str(v.get("stageId") or "").endswith("#f#")
        ]
        if exact_code:
            # Prefer main/hard/act stages over temporary duplicates
            exact_code.sort(key=lambda v: (0 if str(v.get("stageId", "")).startswith(("main_", "hard_")) else 1, str(v.get("stageId", ""))))
            return exact_code[0]

        exact_name = [
            v
            for v in self._stage_table.values()
            if str(v.get("name") or "").lower() == q_low and v.get("levelId")
        ]
        if exact_name:
            return exact_name[0]

        raise LookupError(f"스테이지를 찾을 수 없습니다: '{query}'")

    def load_stage(self, query: str) -> StageProfile:
        """Load (fetching and caching level JSON on demand) and parse a StageProfile."""
        meta = self.resolve_stage_meta(query)
        sid = str(meta["stageId"])
        if sid in self._profile_cache:
            return self._profile_cache[sid]

        level_id = str(meta.get("levelId") or "")
        if not level_id:
            raise ValueError(f"Stage '{sid}' has no levelId.")
        level_json = self._load_level_json(level_id)
        assert self._enemy_db is not None
        profile = parse_stage_from_level_json(meta, level_json, self._enemy_db)
        self._profile_cache[sid] = profile
        self._layout_cache[sid] = profile.to_map_layout()
        return profile

    def load_stage_layout(
        self,
        stage_id: str,
        *,
        level_id: str = "",
        code: str = "",
        name: str = "",
    ) -> StageMapLayout:
        """Fast layout-only loader (fetches only `level_*.json`, skips 16 MB enemy DB)."""
        if stage_id in self._layout_cache:
            return self._layout_cache[stage_id]
        if stage_id in self._profile_cache:
            lay = self._profile_cache[stage_id].to_map_layout()
            self._layout_cache[stage_id] = lay
            return lay

        if not level_id:
            self._ensure_stage_table()
            assert self._stage_table is not None
            meta = self._stage_table.get(stage_id) or {}
            level_id = str(meta.get("levelId") or "")
            code = code or str(meta.get("code") or stage_id)
            name = name or str(meta.get("name") or "")
        if not level_id:
            raise ValueError(f"Stage '{stage_id}' has no levelId.")

        level_json = self._load_level_json(level_id)
        layout = parse_stage_layout_from_level_json(
            {"stageId": stage_id, "code": code or stage_id, "name": name},
            level_json,
        )
        self._layout_cache[stage_id] = layout
        return layout
