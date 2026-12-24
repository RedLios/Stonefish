"""Isolated Custom Stage Builder storage, tile catalog, presets, and enemy search.

All user-created custom stages live strictly inside `CUSTOM_STAGES_DIR` (`custom_stages/`,
which is gitignored) and use the authentic Arknights `level_*.json` schema so they run
through the exact same parser (`parse_stage_from_level_json`), schedule extractor
(`extract_battle_schedule`), and Python/Rust battle simulator (`simulate_stage_battle`)
without ever touching or polluting official `stage_table.json` endpoints or records.
"""

from __future__ import annotations

import copy
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.config import CUSTOM_STAGES_DIR
from src.sim.stage import (
    StageProfile,
    _resolve_stage_enemy_entry,
    parse_stage_from_level_json,
)

CUSTOM_STAGE_ID_RE = re.compile(r"^custom_[a-z0-9][a-z0-9_-]{0,63}$")
MIN_ROWS, MAX_ROWS = 3, 15
MIN_COLS, MAX_COLS = 4, 20


# ---------------------------------------------------------------------------
# Curated Tile Palette Catalog (grouped for bottom toolbar)
# ---------------------------------------------------------------------------

CUSTOM_TILE_CATALOG: list[dict[str, Any]] = [
    # --- 1. 기본 지형 (basic) ---
    {
        "palette_id": "tile_road",
        "category": "basic",
        "category_label": "기본 지형",
        "label": "지상 (배치)",
        "short": "지상",
        "color": "#7a8185",
        "accent": "#cbd5e1",
        "description": "근거리 오퍼레이터 배치 가능, 지상 적 통행 가능",
        "tile": {
            "tileKey": "tile_road",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_wall",
        "category": "basic",
        "category_label": "기본 지형",
        "label": "고지대 (배치)",
        "short": "고지",
        "color": "#c2c7ce",
        "accent": "#f8fafc",
        "description": "원거리 오퍼레이터 배치 가능, 비행 적만 통과",
        "tile": {
            "tileKey": "tile_wall",
            "heightType": "HIGHLAND",
            "buildableType": "RANGED",
            "passableMask": "FLY_ONLY",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_floor",
        "category": "basic",
        "category_label": "기본 지형",
        "label": "통로 (배치불가)",
        "short": "통로",
        "color": "#52585d",
        "accent": "#94a3b8",
        "description": "오퍼레이터 배치 불가, 지상 적 통행 가능",
        "tile": {
            "tileKey": "tile_floor",
            "heightType": "LOWLAND",
            "buildableType": "NONE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_forbidden",
        "category": "basic",
        "category_label": "기본 지형",
        "label": "벽 (배치불가)",
        "short": "벽",
        "color": "#2b3038",
        "accent": "#64748b",
        "description": "배치 불가, 지상 적 통행 불가 (비행 적만 통과)",
        "tile": {
            "tileKey": "tile_forbidden",
            "heightType": "HIGHLAND",
            "buildableType": "NONE",
            "passableMask": "FLY_ONLY",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_all",
        "category": "basic",
        "category_label": "기본 지형",
        "label": "겸용 (근/원)",
        "short": "겸용",
        "color": "#2dd4bf",
        "accent": "#99f6e4",
        "description": "근거리/원거리 모두 배치 가능, 지상 적 통행 가능",
        "tile": {
            "tileKey": "tile_road",
            "heightType": "LOWLAND",
            "buildableType": "ALL",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    # --- 2. 출현·방어·지형 (special) ---
    {
        "palette_id": "tile_start",
        "category": "special",
        "category_label": "출현·방어·지형",
        "label": "적 출현 (지상)",
        "short": "출현",
        "color": "#dc2626",
        "accent": "#fca5a5",
        "description": "지상 적 출현 지점 (붉은 박스)",
        "tile": {
            "tileKey": "tile_start",
            "heightType": "LOWLAND",
            "buildableType": "NONE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_flystart",
        "category": "special",
        "category_label": "출현·방어·지형",
        "label": "적 출현 (공중)",
        "short": "비행",
        "color": "#c026d3",
        "accent": "#f5d0fe",
        "description": "비행 적 출현 지점 (보라 박스)",
        "tile": {
            "tileKey": "tile_flystart",
            "heightType": "LOWLAND",
            "buildableType": "NONE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_end",
        "category": "special",
        "category_label": "출현·방어·지형",
        "label": "방어 거점",
        "short": "거점",
        "color": "#2563eb",
        "accent": "#93c5fd",
        "description": "아군 방어 거점 (파란 박스, 적 도달 시 HP 감소)",
        "tile": {
            "tileKey": "tile_end",
            "heightType": "LOWLAND",
            "buildableType": "NONE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_hole",
        "category": "special",
        "category_label": "출현·방어·지형",
        "label": "구멍 (낙사)",
        "short": "구멍",
        "color": "#090c12",
        "accent": "#f59e0b",
        "description": "지상 적 강제이동 낙사 즉사 구멍 (비행 적 통과)",
        "tile": {
            "tileKey": "tile_hole",
            "heightType": "LOWLAND",
            "buildableType": "NONE",
            "passableMask": "FLY_ONLY",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_shallowwater",
        "category": "special",
        "category_label": "출현·방어·지형",
        "label": "얕은 물",
        "short": "물",
        "color": "#0284c7",
        "accent": "#7dd3fc",
        "description": "배치 가능한 얕은 물 타일",
        "tile": {
            "tileKey": "tile_shallowwater",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    # --- 3. 명·회 타일 (yinyang) ---
    {
        "palette_id": "tile_yinyang_road_0",
        "category": "yinyang",
        "category_label": "명·회 (음양)",
        "label": "명(明) 지상",
        "short": "明지",
        "color": "#e2e8f0",
        "accent": "#facc15",
        "description": "명(明, dynamic=0) 지상 배치 타일 — BoomAura 상성 판정",
        "tile": {
            "tileKey": "tile_yinyang_road",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": [{"key": "dynamic", "value": 0.0}],
            "effects": None,
        },
    },
    {
        "palette_id": "tile_yinyang_road_1",
        "category": "yinyang",
        "category_label": "명·회 (음양)",
        "label": "회(晦) 지상",
        "short": "晦지",
        "color": "#334155",
        "accent": "#a78bfa",
        "description": "회(晦, dynamic=1) 지상 배치 타일 — BoomAura 상성 판정",
        "tile": {
            "tileKey": "tile_yinyang_road",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": [{"key": "dynamic", "value": 1.0}],
            "effects": None,
        },
    },
    {
        "palette_id": "tile_yinyang_wall_0",
        "category": "yinyang",
        "category_label": "명·회 (음양)",
        "label": "명(明) 고지대",
        "short": "明고",
        "color": "#f8fafc",
        "accent": "#f59e0b",
        "description": "명(明, dynamic=0) 고지대 배치 타일 — BoomAura 상성 판정",
        "tile": {
            "tileKey": "tile_yinyang_wall",
            "heightType": "HIGHLAND",
            "buildableType": "RANGED",
            "passableMask": "FLY_ONLY",
            "blackboard": [{"key": "dynamic", "value": 0.0}],
            "effects": None,
        },
    },
    {
        "palette_id": "tile_yinyang_wall_1",
        "category": "yinyang",
        "category_label": "명·회 (음양)",
        "label": "회(晦) 고지대",
        "short": "晦고",
        "color": "#1e293b",
        "accent": "#c084fc",
        "description": "회(晦, dynamic=1) 고지대 배치 타일 — BoomAura 상성 판정",
        "tile": {
            "tileKey": "tile_yinyang_wall",
            "heightType": "HIGHLAND",
            "buildableType": "RANGED",
            "passableMask": "FLY_ONLY",
            "blackboard": [{"key": "dynamic", "value": 1.0}],
            "effects": None,
        },
    },
    # --- 4. 버프·위험·기믹 타일 (gimmick) ---
    {
        "palette_id": "tile_healing",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "의료 룬",
        "short": "의료",
        "color": "#15803d",
        "accent": "#86efac",
        "description": "배치 아군 지속 HP 회복",
        "tile": {
            "tileKey": "tile_healing",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_defup",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "방어 룬",
        "short": "방어",
        "color": "#1d4ed8",
        "accent": "#93c5fd",
        "description": "배치 아군 방어력 증가 (+25%)",
        "tile": {
            "tileKey": "tile_defup",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_gazebo",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "대공 룬 (고지)",
        "short": "대공",
        "color": "#0369a1",
        "accent": "#7dd3fc",
        "description": "고지대 배치 아군 대공 공격력/공속 보너스",
        "tile": {
            "tileKey": "tile_gazebo",
            "heightType": "HIGHLAND",
            "buildableType": "RANGED",
            "passableMask": "FLY_ONLY",
            "blackboard": [{"key": "atk_scale", "value": 1.2}],
            "effects": None,
        },
    },
    {
        "palette_id": "tile_bigforce",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "강제이동 +1",
        "short": "밀당",
        "color": "#b45309",
        "accent": "#fde047",
        "description": "스페셜리스트 작전 포인트 (강제이동 힘 +1)",
        "tile": {
            "tileKey": "tile_bigforce",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": [{"key": "base_force_level", "value": 1.0}],
            "effects": None,
        },
    },
    {
        "palette_id": "tile_grass",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "수풀 (위장)",
        "short": "수풀",
        "color": "#65a30d",
        "accent": "#d9f99d",
        "description": "배치 아군 원거리 타겟팅 제외(은신/위장)",
        "tile": {
            "tileKey": "tile_grass",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_sp_recovery",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "SP 회복",
        "short": "SP+",
        "color": "#0891b2",
        "accent": "#67e8f9",
        "description": "배치 아군 SP 회복 속도 증가",
        "tile": {
            "tileKey": "tile_sp_recovery",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
    {
        "palette_id": "tile_volcano",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "열기 분출구",
        "short": "화산",
        "color": "#991b1b",
        "accent": "#fb923c",
        "description": "주기적 트루 대미지 (기본 800 / 10초)",
        "tile": {
            "tileKey": "tile_volcano",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": [
                {"key": "damage", "value": 800.0},
                {"key": "cd_min", "value": 10.0},
                {"key": "cd_max", "value": 10.0},
            ],
            "effects": None,
        },
    },
    {
        "palette_id": "tile_corrosion",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "부식 지표면",
        "short": "부식",
        "color": "#7e22ce",
        "accent": "#e9d5ff",
        "description": "배치 아군 방어력 감소 (-25%)",
        "tile": {
            "tileKey": "tile_corrosion",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": [{"key": "def", "value": -0.25}],
            "effects": None,
        },
    },
    {
        "palette_id": "tile_infection",
        "category": "gimmick",
        "category_label": "버프·기믹",
        "label": "활성 오리지늄",
        "short": "오리",
        "color": "#be123c",
        "accent": "#fda4af",
        "description": "지속 피해 + 공격/공속 버프 위험 타일",
        "tile": {
            "tileKey": "tile_infection",
            "heightType": "LOWLAND",
            "buildableType": "MELEE",
            "passableMask": "ALL",
            "blackboard": None,
            "effects": None,
        },
    },
]

_PALETTE_BY_ID: dict[str, dict[str, Any]] = {p["palette_id"]: p for p in CUSTOM_TILE_CATALOG}


def _tile_signature(t: dict[str, Any]) -> str:
    bb = t.get("blackboard") or []
    bb_norm = sorted(
        (str(b.get("key") or ""), round(float(b.get("value") or 0.0), 4))
        for b in bb
        if isinstance(b, dict) and b.get("key") is not None
    )
    return json.dumps(
        [
            str(t.get("tileKey") or "tile_road"),
            str(t.get("heightType") or "LOWLAND"),
            str(t.get("buildableType") or "NONE"),
            str(t.get("passableMask") or "ALL"),
            bb_norm,
        ],
        ensure_ascii=False,
    )


def build_level_json_from_palette_grid(
    palette_grid: list[list[str]],
    *,
    options: dict[str, Any] | None = None,
    routes: list[dict[str, Any]] | None = None,
    enemy_db_refs: list[dict[str, Any]] | None = None,
    waves: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a deduplicated Arknights `level_*.json` map from a top-down 2D palette_id grid."""
    tiles: list[dict[str, Any]] = []
    sig_to_idx: dict[str, int] = {}
    grid_indices: list[list[int]] = []

    default_tile = copy.deepcopy(_PALETTE_BY_ID["tile_road"]["tile"])
    for row in palette_grid:
        r_idx: list[int] = []
        for pid in row:
            p = _PALETTE_BY_ID.get(pid)
            tile_obj = copy.deepcopy(p["tile"]) if p else copy.deepcopy(default_tile)
            sig = _tile_signature(tile_obj)
            idx = sig_to_idx.get(sig)
            if idx is None:
                idx = len(tiles)
                sig_to_idx[sig] = idx
                tiles.append(tile_obj)
            r_idx.append(idx)
        grid_indices.append(r_idx)

    opts = {
        "characterLimit": 8,
        "maxLifePoint": 3,
        "initialCost": 20,
        "maxCost": 99,
        "costIncreaseTime": 1.0,
        "moveMultiplier": 0.5,
        "steeringEnabled": True,
        "isTrainingLevel": False,
        "functionDisableMask": "NONE",
    }
    if options:
        opts.update(options)

    return {
        "options": opts,
        "levelId": None,
        "mapId": None,
        "bgmEvent": "",
        "environmentSe": "",
        "mapData": {
            "map": grid_indices,
            "tiles": tiles,
            "blockEdges": None,
            "tags": None,
            "effects": None,
            "layerRects": None,
        },
        "tilesDisallowToLocate": [],
        "runes": [],
        "optionalRunes": None,
        "globalBuffs": None,
        "routes": routes or [],
        "extraRoutes": [],
        "enemies": [],
        "enemyDbRefs": enemy_db_refs or [],
        "waves": waves or [],
        "branches": None,
        "predefines": {
            "characterInsts": [],
            "tokenInsts": [],
            "characterCards": [],
            "tokenCards": [],
        },
        "hardPredefines": None,
        "excludeCharIdList": None,
        "randomSeed": 0,
    }


def _route_dict(
    rows: int,
    points_topdown: list[tuple[int, int, float]],
    *,
    motion_mode: str = "WALK",
    allow_diagonal: bool = True,
) -> dict[str, Any]:
    """Create an Arknights route dict from top-down `(col, row, wait_sec)` points."""
    assert len(points_topdown) >= 2
    s_col, s_row, _ = points_topdown[0]
    e_col, e_row, _ = points_topdown[-1]
    checkpoints: list[dict[str, Any]] = []
    for col, row, wait_sec in points_topdown[1:-1]:
        checkpoints.append(
            {
                "type": "MOVE",
                "time": 0.0,
                "position": {"row": (rows - 1) - row, "col": col},
                "reachOffset": {"x": 0.0, "y": 0.0},
                "randomizeReachOffset": False,
                "reachDistance": 0.0,
            }
        )
        if wait_sec > 0.0:
            checkpoints.append(
                {
                    "type": "WAIT_FOR_SECONDS",
                    "time": float(wait_sec),
                    "position": {"row": 0, "col": 0},
                    "reachOffset": {"x": 0.0, "y": 0.0},
                    "randomizeReachOffset": False,
                    "reachDistance": 0.0,
                }
            )
    return {
        "motionMode": motion_mode,
        "startPosition": {"row": (rows - 1) - s_row, "col": s_col},
        "endPosition": {"row": (rows - 1) - e_row, "col": e_col},
        "spawnRandomRange": {"x": 0.0, "y": 0.0},
        "spawnOffset": {"x": 0.0, "y": 0.0},
        "checkpoints": checkpoints,
        "allowDiagonalMove": bool(allow_diagonal),
        "visitEveryTileCenter": False,
        "visitEveryNodeCenter": False,
        "visitEveryCheckPoint": False,
    }


def _spawn_action(
    enemy_key: str,
    route_index: int,
    *,
    count: int = 1,
    pre_delay: float = 2.0,
    interval: float = 2.0,
) -> dict[str, Any]:
    return {
        "actionType": "SPAWN",
        "managedByScheduler": True,
        "key": enemy_key,
        "count": max(1, int(count)),
        "preDelay": max(0.0, float(pre_delay)),
        "interval": max(0.1, float(interval)),
        "routeIndex": max(0, int(route_index)),
        "blockFragment": False,
        "autoPreviewRoute": False,
        "autoDisplayEnemyInfo": False,
        "isUnharmfulAndAlwaysCountAsKilled": False,
        "hiddenGroup": None,
        "randomSpawnGroupKey": None,
        "randomSpawnGroupPackKey": None,
        "randomType": "ALL",
        "refreshType": "ALWAYS",
        "weight": 0,
        "dontBlockWave": False,
        "forceBlockWaveInBranch": False,
    }


def get_custom_stage_presets() -> list[dict[str, Any]]:
    """Return ready-to-use benchmark stage templates in authentic Arknights `level_*.json` format."""
    # Preset 1: Standard 6x10 training corridor
    p1_rows, p1_cols = 6, 10
    p1_grid = [["tile_forbidden" for _ in range(p1_cols)] for _ in range(p1_rows)]
    for c in range(1, p1_cols - 1):
        p1_grid[1][c] = "tile_wall"
        p1_grid[2][c] = "tile_road"
        p1_grid[3][c] = "tile_road"
        p1_grid[4][c] = "tile_wall"
    p1_grid[2][0] = "tile_start"
    p1_grid[3][0] = "tile_start"
    p1_grid[2][p1_cols - 1] = "tile_end"
    p1_grid[3][p1_cols - 1] = "tile_end"
    p1_level = build_level_json_from_palette_grid(
        p1_grid,
        options={"characterLimit": 8, "maxLifePoint": 3, "initialCost": 30, "maxCost": 99},
        routes=[
            _route_dict(p1_rows, [(0, 2, 0.0), (9, 2, 0.0)], motion_mode="WALK"),
            _route_dict(p1_rows, [(0, 3, 0.0), (9, 3, 0.0)], motion_mode="WALK"),
        ],
        enemy_db_refs=[
            {"useDb": True, "id": "enemy_1000_gopro", "level": 0, "overwrittenData": None},
        ],
        waves=[
            {
                "preDelay": 0.0,
                "postDelay": 0.0,
                "maxTimeWaitingForNextWave": -1.0,
                "fragments": [
                    {
                        "preDelay": 0.0,
                        "actions": [
                            _spawn_action("enemy_1000_gopro", 0, count=5, pre_delay=2.0, interval=2.5),
                        ],
                    }
                ],
                "advancedWaveTag": None,
            }
        ],
    )

    # Preset 2: Yin/Yang Liang (`enemy_2122_dybgzd` + `enemy_2122_dybgzd_b`) BoomAura benchmark
    p2_rows, p2_cols = 5, 9
    p2_grid = [["tile_forbidden" for _ in range(p2_cols)] for _ in range(p2_rows)]
    for c in range(1, p2_cols - 1):
        p2_grid[1][c] = "tile_yinyang_wall_0" if c % 2 == 0 else "tile_yinyang_wall_1"
        p2_grid[2][c] = "tile_yinyang_road_0" if c % 2 == 0 else "tile_yinyang_road_1"
        p2_grid[3][c] = "tile_yinyang_wall_1" if c % 2 == 0 else "tile_yinyang_wall_0"
    p2_grid[2][0] = "tile_flystart"
    p2_grid[2][p2_cols - 1] = "tile_flystart"
    p2_level = build_level_json_from_palette_grid(
        p2_grid,
        options={"characterLimit": 8, "maxLifePoint": 5, "initialCost": 40, "maxCost": 99},
        routes=[
            _route_dict(p2_rows, [(0, 2, 0.0), (8, 2, 0.0)], motion_mode="FLY"),
            _route_dict(p2_rows, [(8, 2, 0.0), (0, 2, 0.0)], motion_mode="FLY"),
        ],
        enemy_db_refs=[
            {
                "useDb": True,
                "id": "enemy_2122_dybgzd",
                "level": 0,
                "overwrittenData": {
                    "attributes": {"atk": {"m_defined": True, "m_value": 1000}},
                },
            },
            {
                "useDb": False,
                "id": "enemy_2122_dybgzd_b",
                "level": 0,
                "overwrittenData": {
                    "name": {"m_defined": True, "m_value": "량 (명)"},
                    "prefabKey": {"m_defined": True, "m_value": "enemy_2122_dybgzd"},
                    "attributes": {
                        "maxHp": {"m_defined": True, "m_value": 10},
                        "atk": {"m_defined": True, "m_value": 1000},
                        "def": {"m_defined": True, "m_value": 400},
                        "magicResistance": {"m_defined": True, "m_value": 20.0},
                        "moveSpeed": {"m_defined": True, "m_value": 1.2},
                        "attackSpeed": {"m_defined": True, "m_value": 100.0},
                        "baseAttackTime": {"m_defined": True, "m_value": 2.0},
                        "massLevel": {"m_defined": True, "m_value": 3},
                        "stunImmune": {"m_defined": True, "m_value": True},
                        "silenceImmune": {"m_defined": True, "m_value": False},
                    },
                    "applyWay": {"m_defined": True, "m_value": "NONE"},
                    "motion": {"m_defined": True, "m_value": "FLY"},
                    "lifePointReduce": {"m_defined": True, "m_value": 0},
                    "levelType": {"m_defined": True, "m_value": "NORMAL"},
                    "talentBlackboard": [
                        {"key": "Boom.atk_scale", "value": 2.0},
                        {"key": "BoomAura.range_radius", "value": 0.3},
                        {"key": "BoomAura[YinYang].range_radius", "value": 0.3},
                        {"key": "YinYang.dynamic", "value": 0.0},
                        {"key": "Boom.atk_scale_2", "value": 3.0},
                        {"key": "BoomToSame.atk_scale", "value": 0.6},
                        {"key": "BoomToDiff.atk_scale", "value": 1.4},
                        {"key": "BoomToSame.atk_scale_2", "value": 1.8},
                        {"key": "BoomToDiff.atk_scale_2", "value": 4.2},
                    ],
                },
            },
        ],
        waves=[
            {
                "preDelay": 0.0,
                "postDelay": 0.0,
                "maxTimeWaitingForNextWave": -1.0,
                "fragments": [
                    {
                        "preDelay": 0.0,
                        "actions": [
                            _spawn_action("enemy_2122_dybgzd", 0, count=1, pre_delay=3.0, interval=1.0),
                            _spawn_action("enemy_2122_dybgzd_b", 1, count=1, pre_delay=3.0, interval=1.0),
                        ],
                    }
                ],
                "advancedWaveTag": None,
            }
        ],
    )

    # Preset 3: Hit-count / Multi-DoT (Thorns, Ethan, Blue Poison) long serpentine track
    p3_rows, p3_cols = 6, 10
    p3_grid = [["tile_forbidden" for _ in range(p3_cols)] for _ in range(p3_rows)]
    for c in range(1, p3_cols - 1):
        p3_grid[1][c] = "tile_road"
        p3_grid[2][c] = "tile_wall"
        p3_grid[3][c] = "tile_road"
        p3_grid[4][c] = "tile_wall"
    p3_grid[2][p3_cols - 2] = "tile_road"
    p3_grid[1][0] = "tile_start"
    p3_grid[3][0] = "tile_end"
    p3_level = build_level_json_from_palette_grid(
        p3_grid,
        options={"characterLimit": 8, "maxLifePoint": 3, "initialCost": 40, "maxCost": 99},
        routes=[
            _route_dict(
                p3_rows,
                [(0, 1, 0.0), (8, 1, 1.5), (8, 3, 0.0), (0, 3, 0.0)],
                motion_mode="WALK",
            )
        ],
        enemy_db_refs=[
            {
                "useDb": True,
                "id": "enemy_1001_bigbo",
                "level": 0,
                "overwrittenData": {
                    "attributes": {
                        "maxHp": {"m_defined": True, "m_value": 15000},
                        "def": {"m_defined": True, "m_value": 1200},
                        "magicResistance": {"m_defined": True, "m_value": 50.0},
                    }
                },
            }
        ],
        waves=[
            {
                "preDelay": 0.0,
                "postDelay": 0.0,
                "maxTimeWaitingForNextWave": -1.0,
                "fragments": [
                    {
                        "preDelay": 0.0,
                        "actions": [
                            _spawn_action("enemy_1001_bigbo", 0, count=2, pre_delay=2.0, interval=6.0),
                        ],
                    }
                ],
                "advancedWaveTag": None,
            }
        ],
    )

    # Preset 4: Pit / Shift force benchmark
    p4_rows, p4_cols = 5, 9
    p4_grid = [["tile_forbidden" for _ in range(p4_cols)] for _ in range(p4_rows)]
    for c in range(1, p4_cols - 1):
        p4_grid[1][c] = "tile_wall"
        p4_grid[2][c] = "tile_road"
        p4_grid[3][c] = "tile_wall"
    p4_grid[1][4] = "tile_hole"
    p4_grid[3][4] = "tile_bigforce"
    p4_grid[2][0] = "tile_start"
    p4_grid[2][p4_cols - 1] = "tile_end"
    p4_level = build_level_json_from_palette_grid(
        p4_grid,
        options={"characterLimit": 6, "maxLifePoint": 3, "initialCost": 30, "maxCost": 99},
        routes=[
            _route_dict(p4_rows, [(0, 2, 0.0), (8, 2, 0.0)], motion_mode="WALK"),
        ],
        enemy_db_refs=[
            {"useDb": True, "id": "enemy_1000_gopro", "level": 0, "overwrittenData": None},
        ],
        waves=[
            {
                "preDelay": 0.0,
                "postDelay": 0.0,
                "maxTimeWaitingForNextWave": -1.0,
                "fragments": [
                    {
                        "preDelay": 0.0,
                        "actions": [
                            _spawn_action("enemy_1000_gopro", 0, count=4, pre_delay=2.0, interval=3.0),
                        ],
                    }
                ],
                "advancedWaveTag": None,
            }
        ],
    )

    return [
        {
            "preset_id": "blank_standard",
            "name": "기본 벤치마크 (6×10)",
            "code": "BENCH-01",
            "description": "직선 2차선 지상 통로와 상/하단 고지대가 배치된 표준 테스트 맵",
            "level_json": p1_level,
        },
        {
            "preset_id": "yinyang_boom_test",
            "name": "량(명·회) 충돌 테스트 (5×9)",
            "code": "BENCH-YY",
            "description": "명/회 타일 위에서 음/양 량(enemy_2122_dybgzd)이 교차 비행하며 BoomAura와 횟수제 HP를 검증",
            "level_json": p2_level,
        },
        {
            "preset_id": "hitcount_dot_test",
            "name": "고방어·도트 검증 트랙 (6×10)",
            "code": "BENCH-DOT",
            "description": "U자형 긴 동선과 고방어/고마저 오버라이드 적으로 도트/공속/트루딜을 검증",
            "level_json": p3_level,
        },
        {
            "preset_id": "pit_shift_test",
            "name": "구멍 강제이동 테스트 (5×9)",
            "code": "BENCH-PIT",
            "description": "구멍(tile_hole)과 스페셜리스트 포인트(tile_bigforce)로 밀기/당기기 낙사를 검증",
            "level_json": p4_level,
        },
    ]


# ---------------------------------------------------------------------------
# Normalization & Validation
# ---------------------------------------------------------------------------


def sanitize_custom_stage_id(raw_id: str) -> str:
    """Normalize a user-supplied ID/name into a safe `custom_<slug>` identifier."""
    s = str(raw_id or "").strip().lower()
    if s.startswith("custom_"):
        s = s[len("custom_") :]
    slug = re.sub(r"[^a-z0-9_-]+", "_", s).strip("_-")
    if not slug:
        slug = f"stage_{int(time.time())}"
    slug = slug[:56]
    candidate = f"custom_{slug}"
    if not CUSTOM_STAGE_ID_RE.match(candidate):
        candidate = f"custom_s_{int(time.time())}"
    return candidate


def validate_custom_stage_id(stage_id: str) -> str:
    sid = str(stage_id or "").strip()
    if not CUSTOM_STAGE_ID_RE.match(sid):
        raise ValueError(
            f"유효하지 않은 커스텀 스테이지 ID입니다: '{sid}' (custom_으로 시작하는 영소문자/숫자/_/- 조합만 허용)"
        )
    return sid


def normalize_custom_level_json(raw_level: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize an incoming custom `level_*.json` dict."""
    if not isinstance(raw_level, dict):
        raise ValueError("level_json은 JSON 객체여야 합니다.")

    level = copy.deepcopy(raw_level)
    level.pop("customMeta", None)

    map_data = level.get("mapData")
    if not isinstance(map_data, dict):
        raise ValueError("mapData 객체가 필요합니다.")
    raw_map = map_data.get("map")
    raw_tiles = map_data.get("tiles")
    if not isinstance(raw_map, list) or not raw_map or not isinstance(raw_map[0], list):
        raise ValueError("mapData.map은 비어 있지 않은 2차원 타일 인덱스 배열이어야 합니다.")
    if not isinstance(raw_tiles, list) or not raw_tiles:
        raise ValueError("mapData.tiles는 최소 1개의 타일 정의를 포함해야 합니다.")

    rows = len(raw_map)
    cols = len(raw_map[0])
    if not (MIN_ROWS <= rows <= MAX_ROWS) or not (MIN_COLS <= cols <= MAX_COLS):
        raise ValueError(
            f"맵 크기는 행 {MIN_ROWS}~{MAX_ROWS}, 열 {MIN_COLS}~{MAX_COLS} 범위여야 합니다 (현재: {rows}×{cols})."
        )

    # Deduplicate tiles cleanly and ensure every cell index is valid
    dedup_tiles: list[dict[str, Any]] = []
    sig_to_idx: dict[str, int] = {}
    new_map: list[list[int]] = []
    fallback_tile = copy.deepcopy(_PALETTE_BY_ID["tile_road"]["tile"])

    for r in range(rows):
        row_vals = raw_map[r]
        if not isinstance(row_vals, list) or len(row_vals) != cols:
            raise ValueError(f"mapData.map의 {r}행 열 개수가 일치하지 않습니다.")
        new_row: list[int] = []
        for c in range(cols):
            t_idx = int(row_vals[c]) if isinstance(row_vals[c], (int, float)) else 0
            src_tile = raw_tiles[t_idx] if 0 <= t_idx < len(raw_tiles) and isinstance(raw_tiles[t_idx], dict) else fallback_tile
            clean_tile = {
                "tileKey": str(src_tile.get("tileKey") or "tile_road"),
                "heightType": str(src_tile.get("heightType") or "LOWLAND"),
                "buildableType": str(src_tile.get("buildableType") or "NONE"),
                "passableMask": str(src_tile.get("passableMask") or "ALL"),
                "blackboard": src_tile.get("blackboard") if isinstance(src_tile.get("blackboard"), list) else None,
                "effects": src_tile.get("effects") if isinstance(src_tile.get("effects"), list) else None,
            }
            sig = _tile_signature(clean_tile)
            idx = sig_to_idx.get(sig)
            if idx is None:
                idx = len(dedup_tiles)
                sig_to_idx[sig] = idx
                dedup_tiles.append(clean_tile)
            new_row.append(idx)
        new_map.append(new_row)

    map_data["map"] = new_map
    map_data["tiles"] = dedup_tiles
    map_data.setdefault("blockEdges", None)
    map_data.setdefault("tags", None)
    map_data.setdefault("effects", None)
    map_data.setdefault("layerRects", None)

    opts = level.get("options") if isinstance(level.get("options"), dict) else {}
    level["options"] = {
        "characterLimit": max(1, min(16, int(opts.get("characterLimit", 8)))),
        "maxLifePoint": max(1, min(99, int(opts.get("maxLifePoint", 3)))),
        "initialCost": max(0, min(99, int(opts.get("initialCost", 20)))),
        "maxCost": max(10, min(999, int(opts.get("maxCost", 99)))),
        "costIncreaseTime": max(0.1, min(10.0, float(opts.get("costIncreaseTime", 1.0)))),
        "moveMultiplier": float(opts.get("moveMultiplier", 0.5)),
        "steeringEnabled": bool(opts.get("steeringEnabled", True)),
        "isTrainingLevel": bool(opts.get("isTrainingLevel", False)),
        "functionDisableMask": str(opts.get("functionDisableMask") or "NONE"),
    }

    # Ensure routes, enemyDbRefs, waves, predefines exist with clean defaults
    routes = level.get("routes") if isinstance(level.get("routes"), list) else []
    clean_routes: list[dict[str, Any]] = []
    for rt in routes:
        if not isinstance(rt, dict):
            continue
        sp = rt.get("startPosition") if isinstance(rt.get("startPosition"), dict) else {"row": 0, "col": 0}
        ep = rt.get("endPosition") if isinstance(rt.get("endPosition"), dict) else {"row": 0, "col": cols - 1}
        cps = rt.get("checkpoints") if isinstance(rt.get("checkpoints"), list) else []
        clean_routes.append(
            {
                "motionMode": "FLY" if str(rt.get("motionMode") or "WALK").upper() in ("FLY", "E_FLY") else "WALK",
                "startPosition": {
                    "row": max(0, min(rows - 1, int(sp.get("row", 0)))),
                    "col": max(0, min(cols - 1, int(sp.get("col", 0)))),
                },
                "endPosition": {
                    "row": max(0, min(rows - 1, int(ep.get("row", 0)))),
                    "col": max(0, min(cols - 1, int(ep.get("col", cols - 1)))),
                },
                "spawnRandomRange": rt.get("spawnRandomRange") or {"x": 0.0, "y": 0.0},
                "spawnOffset": rt.get("spawnOffset") or {"x": 0.0, "y": 0.0},
                "checkpoints": cps,
                "allowDiagonalMove": bool(rt.get("allowDiagonalMove", True)),
                "visitEveryTileCenter": bool(rt.get("visitEveryTileCenter", False)),
                "visitEveryNodeCenter": bool(rt.get("visitEveryNodeCenter", False)),
                "visitEveryCheckPoint": bool(rt.get("visitEveryCheckPoint", False)),
            }
        )
    level["routes"] = clean_routes
    level.setdefault("extraRoutes", [])
    level.setdefault("enemies", [])
    level["enemyDbRefs"] = level.get("enemyDbRefs") if isinstance(level.get("enemyDbRefs"), list) else []
    level["waves"] = level.get("waves") if isinstance(level.get("waves"), list) else []
    level.setdefault("runes", [])
    level.setdefault("branches", None)
    level.setdefault(
        "predefines",
        {"characterInsts": [], "tokenInsts": [], "characterCards": [], "tokenCards": []},
    )
    return level


def _mini_grid_from_level(level_json: dict[str, Any]) -> list[str]:
    map_data = level_json.get("mapData") or {}
    grid = map_data.get("map") or []
    tiles = map_data.get("tiles") or []
    out: list[str] = []
    for row in grid:
        chars: list[str] = []
        for idx in row:
            if not isinstance(idx, int) or idx < 0 or idx >= len(tiles):
                chars.append("X")
                continue
            t = tiles[idx]
            tk = str(t.get("tileKey") or "")
            bt = str(t.get("buildableType") or "NONE")
            if tk in ("tile_start", "tile_flystart"):
                chars.append("S")
            elif tk == "tile_end":
                chars.append("E")
            elif tk == "tile_hole":
                chars.append("H")
            elif "water" in tk or "deepsea" in tk:
                chars.append("W")
            elif bt == "ALL":
                chars.append("A")
            elif bt == "RANGED":
                chars.append("R")
            elif bt == "MELEE":
                chars.append("M")
            elif tk == "tile_floor":
                chars.append("F")
            else:
                chars.append("X")
        out.append("".join(chars))
    return out


def _count_spawns_in_level(level_json: dict[str, Any]) -> int:
    total = 0
    for w in level_json.get("waves") or []:
        if not isinstance(w, dict):
            continue
        for f in w.get("fragments") or []:
            if not isinstance(f, dict):
                continue
            for a in f.get("actions") or []:
                if isinstance(a, dict) and str(a.get("actionType") or "") == "SPAWN":
                    total += max(1, int(a.get("count") or 1))
    return total


# ---------------------------------------------------------------------------
# Isolated File Store (`custom_stages/*.json`)
# ---------------------------------------------------------------------------


class CustomStageStore:
    """Strictly isolated filesystem store for user-created custom benchmark stages."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else CUSTOM_STAGES_DIR

    def _path_for(self, stage_id: str) -> Path:
        sid = validate_custom_stage_id(stage_id)
        p = (self.root_dir / f"{sid}.json").resolve()
        if p.parent != self.root_dir.resolve():
            raise ValueError("경로 탐색이 차단되었습니다.")
        return p

    def list_stages(self) -> list[dict[str, Any]]:
        if not self.root_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for fp in sorted(self.root_dir.glob("custom_*.json")):
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                meta = raw.get("customMeta") if isinstance(raw.get("customMeta"), dict) else {}
                sid = str(meta.get("stage_id") or fp.stem)
                if not CUSTOM_STAGE_ID_RE.match(sid):
                    continue
                md = raw.get("mapData") or {}
                m = md.get("map") or []
                rows = len(m)
                cols = len(m[0]) if rows and isinstance(m[0], list) else 0
                items.append(
                    {
                        "stage_id": sid,
                        "code": str(meta.get("code") or sid.replace("custom_", "CST-").upper()),
                        "name": str(meta.get("name") or sid),
                        "description": str(meta.get("description") or ""),
                        "rows": rows,
                        "cols": cols,
                        "route_count": len(raw.get("routes") or []),
                        "enemy_types": len(raw.get("enemyDbRefs") or []),
                        "total_enemies": _count_spawns_in_level(raw),
                        "updated_at": str(meta.get("updated_at") or ""),
                        "created_at": str(meta.get("created_at") or ""),
                        "mini_grid": _mini_grid_from_level(raw),
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
        return items

    def load_stage(self, stage_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        fp = self._path_for(stage_id)
        if not fp.is_file():
            raise FileNotFoundError(f"커스텀 스테이지 '{stage_id}'를 찾을 수 없습니다.")
        raw = json.loads(fp.read_text(encoding="utf-8"))
        meta = dict(raw.get("customMeta") or {})
        meta.setdefault("stage_id", stage_id)
        meta.setdefault("code", stage_id.replace("custom_", "CST-").upper())
        meta.setdefault("name", stage_id)
        meta.setdefault("description", "")
        level_json = normalize_custom_level_json(raw)
        return meta, level_json

    def save_stage(
        self,
        *,
        stage_id: str | None,
        code: str,
        name: str,
        description: str,
        level_json: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sid = sanitize_custom_stage_id(stage_id or code or name or "benchmark")
        clean_level = normalize_custom_level_json(level_json)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        created_at = now_iso
        fp = self._path_for(sid)
        if fp.is_file():
            try:
                old = json.loads(fp.read_text(encoding="utf-8"))
                old_meta = old.get("customMeta") or {}
                if old_meta.get("created_at"):
                    created_at = str(old_meta["created_at"])
            except Exception:
                pass

        meta = {
            "stage_id": sid,
            "code": (str(code or "").strip() or sid.replace("custom_", "CST-").upper())[:24],
            "name": (str(name or "").strip() or "이름 없는 커스텀 스테이지")[:64],
            "description": str(description or "").strip()[:300],
            "created_at": created_at,
            "updated_at": now_iso,
        }
        to_write = copy.deepcopy(clean_level)
        to_write["customMeta"] = meta

        self.root_dir.mkdir(parents=True, exist_ok=True)
        tmp = fp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(to_write, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(fp)
        return meta, clean_level

    def delete_stage(self, stage_id: str) -> bool:
        fp = self._path_for(stage_id)
        if not fp.is_file():
            raise FileNotFoundError(f"커스텀 스테이지 '{stage_id}'를 찾을 수 없습니다.")
        fp.unlink()
        return True

    def parse_stage_profile(
        self,
        meta: dict[str, Any],
        level_json: dict[str, Any],
        enemy_database: dict[str, Any],
        enemy_handbook: dict[str, Any] | None = None,
    ) -> StageProfile:
        stage_meta = {
            "stageId": str(meta.get("stage_id") or "custom_preview"),
            "code": str(meta.get("code") or "CUSTOM"),
            "name": str(meta.get("name") or "커스텀 벤치마크"),
            "stageType": "CUSTOM",
            "dangerLevel": "CUSTOM",
            "levelId": f"custom/{meta.get('stage_id') or 'custom_preview'}",
        }
        return parse_stage_from_level_json(
            stage_meta,
            level_json,
            enemy_database,
            enemy_handbook=enemy_handbook,
        )


# ---------------------------------------------------------------------------
# Enemy Catalog Indexer & Search (from official enemy_database + handbook)
# ---------------------------------------------------------------------------


def build_enemy_catalog_index(
    enemy_database: dict[str, Any],
    enemy_handbook: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build a searchable catalog of all enemies from official gamedata."""
    hb_enemies: dict[str, Any] = (enemy_handbook or {}).get("enemyData") or {}
    hb_races: dict[str, Any] = (enemy_handbook or {}).get("raceData") or {}

    catalog: list[dict[str, Any]] = []
    for eid, raw_val in enemy_database.items():
        if not eid or not isinstance(raw_val, list) or not raw_val:
            continue
        try:
            ent = _resolve_stage_enemy_entry(
                eid,
                1,
                0,
                None,
                enemy_database,
                hb_enemies,
                hb_races,
            )
        except Exception:
            continue

        tags: list[str] = []
        if ent.boom_aura is not None:
            yy_lbl = (
                "회(晦)"
                if ent.boom_aura.yin_yang == 1
                else ("명(明)" if ent.boom_aura.yin_yang == 0 else "중립")
            )
            tags.append(f"BoomAura:{yy_lbl}")
        if ent.takes_one_damage_per_hit:
            tags.append("횟수제HP")
        if ent.motion == "FLY":
            tags.append("공중")
        if ent.is_stealth:
            tags.append("은신")
        if ent.deals_arts:
            tags.append("마법")
        if ent.deals_true_damage:
            tags.append("트루")
        if ent.deals_elemental:
            tags.append("원소")
        if ent.has_phase_revive:
            tags.append("부활")
        if ent.block_cost == 0:
            tags.append("저지불가")
        if ent.has_silenceable_ability:
            tags.append("침묵가능")
        if ent.dot_skill_dps > 0.0:
            tags.append("도트")

        abilities_text = " ".join(ab.text for ab in ent.abilities)
        search_blob = " ".join(
            [
                eid.lower(),
                ent.name.lower(),
                ent.description.lower(),
                " ".join(r.lower() for r in ent.races),
                " ".join(t.lower() for t in tags),
                abilities_text.lower(),
            ]
        )

        catalog.append(
            {
                "enemy_id": eid,
                "name": ent.name,
                "description": ent.description,
                "level_type": ent.level_type,
                "motion": ent.motion,
                "apply_way": ent.apply_way,
                "races": list(ent.races),
                "damage_types": list(ent.damage_types),
                "max_hp": round(float(ent.max_hp), 1),
                "atk": round(float(ent.atk), 1),
                "defense": round(float(ent.defense), 1),
                "magic_resistance": round(float(ent.magic_resistance), 1),
                "move_speed": round(float(ent.move_speed), 2),
                "base_attack_time": round(float(ent.base_attack_time), 2),
                "mass_level": int(ent.mass_level),
                "range_radius": round(float(ent.range_radius), 2),
                "life_point_reduce": int(ent.life_point_reduce),
                "levels_count": len(raw_val),
                "has_boom_aura": ent.boom_aura is not None,
                "boom_aura_yin_yang": ent.boom_aura.yin_yang if ent.boom_aura is not None else None,
                "takes_one_damage_per_hit": bool(ent.takes_one_damage_per_hit),
                "is_stealth": bool(ent.is_stealth),
                "deals_arts": bool(ent.deals_arts),
                "deals_elemental": bool(ent.deals_elemental),
                "has_phase_revive": bool(ent.has_phase_revive),
                "gimmick_tags": tags,
                "abilities": [
                    {"text": ab.text, "text_format": ab.text_format}
                    for ab in ent.abilities[:6]
                ],
                "_search": search_blob,
            }
        )

    # Sort BOSS > ELITE > NORMAL, then higher HP, then ID
    rank = {"BOSS": 0, "ELITE": 1, "NORMAL": 2}
    catalog.sort(key=lambda x: (rank.get(x["level_type"], 3), -float(x["max_hp"]), x["enemy_id"]))
    return catalog


def search_enemy_catalog(
    index: list[dict[str, Any]],
    *,
    q: str = "",
    motion: str = "ALL",
    level_type: str = "ALL",
    gimmick: str = "ALL",
    limit: int = 60,
    offset: int = 0,
) -> dict[str, Any]:
    q_norm = str(q or "").strip().lower()
    terms = [t for t in q_norm.split() if t]
    motion_u = str(motion or "ALL").upper()
    ltype_u = str(level_type or "ALL").upper()
    gim_u = str(gimmick or "ALL").upper()

    matched: list[dict[str, Any]] = []
    for item in index:
        if motion_u not in ("", "ALL") and item["motion"] != motion_u:
            continue
        if ltype_u not in ("", "ALL") and item["level_type"] != ltype_u:
            continue
        if gim_u == "BOOM_AURA" and not item["has_boom_aura"]:
            continue
        elif gim_u == "HIT_COUNT" and not item["takes_one_damage_per_hit"]:
            continue
        elif gim_u == "STEALTH" and not item["is_stealth"]:
            continue
        elif gim_u == "ARTS" and not item["deals_arts"]:
            continue
        elif gim_u == "ELEMENTAL" and not item["deals_elemental"]:
            continue
        elif gim_u == "REVIVE" and not item["has_phase_revive"]:
            continue
        if terms:
            blob = item["_search"]
            if not all(t in blob for t in terms):
                continue
        matched.append(item)

    if q_norm:
        # Prioritize exact ID / prefix / name matches at the top
        def _score(it: dict[str, Any]) -> tuple[int, int, str]:
            eid_l = it["enemy_id"].lower()
            name_l = it["name"].lower()
            if eid_l == q_norm or name_l == q_norm:
                return (0, 0, eid_l)
            if eid_l.startswith(q_norm) or name_l.startswith(q_norm):
                return (1, 0, eid_l)
            if q_norm in name_l or q_norm in eid_l:
                return (2, 0, eid_l)
            return (3, 0, eid_l)

        matched.sort(key=_score)

    total = len(matched)
    off = max(0, int(offset))
    lim = max(1, min(200, int(limit)))
    page = [{k: v for k, v in it.items() if k != "_search"} for it in matched[off : off + lim]]
    return {
        "total": total,
        "offset": off,
        "limit": lim,
        "items": page,
    }
