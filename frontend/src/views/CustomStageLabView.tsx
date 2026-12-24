import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type CustomStagePreset,
  type CustomStageSimResult,
  type CustomStageSummaryItem,
  type CustomTilePaletteItem,
  type EnemyCatalogItem,
  type OperatorItem,
  type PlacementHint,
  type StageDetailResponse,
  type TileCell,
} from "../api/client";
import {
  TacticalMapCanvas,
  type RangeDisplayMode,
} from "../components/TacticalMapCanvas";

// ---------------------------------------------------------------------------
// Draft Model Types (clean top-down coordinates, 1:1 with Arknights level JSON)
// ---------------------------------------------------------------------------

interface DraftTileDef {
  tileKey: string;
  heightType: string;
  buildableType: string;
  passableMask: string;
  blackboard: { key: string; value: number }[] | null;
  effects: unknown[] | null;
}

interface DraftWaypoint {
  col: number;
  row: number;
  waitSec: number;
}

interface DraftRoute {
  id: string;
  motionMode: "WALK" | "FLY";
  allowDiagonalMove: boolean;
  points: DraftWaypoint[];
}

interface DraftEnemyRef {
  id: string;
  useDb: boolean;
  level: number;
  displayName?: string;
  rawOverwrittenData: Record<string, unknown> | null;
}

interface DraftSpawnAction {
  uid: string;
  enemyKey: string;
  routeIndex: number;
  count: number;
  preDelay: number;
  interval: number;
}

interface DraftOptions {
  characterLimit: number;
  maxLifePoint: number;
  initialCost: number;
  maxCost: number;
  costIncreaseTime: number;
}

interface DraftStage {
  stageId: string;
  code: string;
  name: string;
  description: string;
  rows: number;
  cols: number;
  options: DraftOptions;
  grid: DraftTileDef[][];
  routes: DraftRoute[];
  enemyRefs: DraftEnemyRef[];
  spawns: DraftSpawnAction[];
  extraTopLevel: Record<string, unknown>;
}

interface SimSquadUnit {
  char_id: string;
  name: string;
  skill_slot: number;
  rarity: number;
  profession: string;
  skill_slots: number[];
}

const ROUTE_COLORS = [
  "#facc15",
  "#38bdf8",
  "#f43f5e",
  "#4ade80",
  "#c084fc",
  "#fb923c",
  "#2dd4bf",
  "#f472b6",
];

const DIR_LABELS = ["→ 우", "↓ 하", "← 좌", "↑ 상"];

const MINI_TILE_COLOR: Record<string, string> = {
  S: "#ef4444",
  E: "#38bdf8",
  R: "#cbd5e1",
  M: "#64748b",
  A: "#2dd4bf",
  H: "#09090c",
  W: "#0284c7",
  F: "#475569",
  X: "#1e232a",
};

const DEFAULT_ROAD_TILE: DraftTileDef = {
  tileKey: "tile_road",
  heightType: "LOWLAND",
  buildableType: "MELEE",
  passableMask: "ALL",
  blackboard: null,
  effects: null,
};

const DEFAULT_WALL_TILE: DraftTileDef = {
  tileKey: "tile_forbidden",
  heightType: "HIGHLAND",
  buildableType: "NONE",
  passableMask: "FLY_ONLY",
  blackboard: null,
  effects: null,
};

let _uidSeq = 1;
const nextUid = (prefix: string) => `${prefix}_${Date.now()}_${_uidSeq++}`;

function cloneTile(t: DraftTileDef): DraftTileDef {
  return {
    tileKey: t.tileKey,
    heightType: t.heightType,
    buildableType: t.buildableType,
    passableMask: t.passableMask,
    blackboard: t.blackboard ? t.blackboard.map((b) => ({ ...b })) : null,
    effects: t.effects ? [...t.effects] : null,
  };
}

function tileSignature(t: DraftTileDef): string {
  const bb = (t.blackboard || [])
    .map((b) => [String(b.key), Number(b.value)])
    .sort((a, b) => String(a[0]).localeCompare(String(b[0])));
  return JSON.stringify([t.tileKey, t.heightType, t.buildableType, t.passableMask, bb]);
}

function getTileYinYang(t: DraftTileDef): number | null {
  if (t.tileKey !== "tile_yinyang_road" && t.tileKey !== "tile_yinyang_wall") return null;
  const hit = (t.blackboard || []).find((b) => b.key === "dynamic");
  if (!hit) return null;
  return hit.value === 1 ? 1 : hit.value === 0 ? 0 : null;
}

function visualForTile(
  t: DraftTileDef,
  paletteBySig: Map<string, CustomTilePaletteItem>
): { bg: string; accent: string; short: string; label: string; textColor: string } {
  const hit = paletteBySig.get(tileSignature(t));
  if (hit) {
    const isLightBg =
      hit.palette_id === "tile_wall" ||
      hit.palette_id === "tile_yinyang_road_0" ||
      hit.palette_id === "tile_yinyang_wall_0";
    return {
      bg: hit.color,
      accent: hit.accent,
      short: hit.short,
      label: hit.label,
      textColor: isLightBg ? "#0f172a" : "#f8fafc",
    };
  }
  const yy = getTileYinYang(t);
  if (yy === 0) {
    return {
      bg: t.heightType === "HIGHLAND" ? "#f8fafc" : "#e2e8f0",
      accent: "#f59e0b",
      short: t.heightType === "HIGHLAND" ? "明고" : "明지",
      label: "명(明)",
      textColor: "#0f172a",
    };
  }
  if (yy === 1) {
    return {
      bg: t.heightType === "HIGHLAND" ? "#1e293b" : "#334155",
      accent: "#c084fc",
      short: t.heightType === "HIGHLAND" ? "晦고" : "晦지",
      label: "회(晦)",
      textColor: "#f8fafc",
    };
  }
  if (t.tileKey === "tile_start") return { bg: "#dc2626", accent: "#fca5a5", short: "출현", label: "적 출현", textColor: "#fff" };
  if (t.tileKey === "tile_flystart") return { bg: "#c026d3", accent: "#f5d0fe", short: "비행", label: "공중 출현", textColor: "#fff" };
  if (t.tileKey === "tile_end") return { bg: "#2563eb", accent: "#93c5fd", short: "거점", label: "방어 거점", textColor: "#fff" };
  if (t.tileKey === "tile_hole") return { bg: "#090c12", accent: "#f59e0b", short: "구멍", label: "구멍", textColor: "#fbbf24" };
  if (t.buildableType === "ALL") return { bg: "#2dd4bf", accent: "#99f6e4", short: "겸용", label: "겸용", textColor: "#0f172a" };
  if (t.buildableType === "RANGED") return { bg: "#c2c7ce", accent: "#f8fafc", short: "고지", label: "고지대", textColor: "#0f172a" };
  if (t.buildableType === "MELEE") return { bg: "#7a8185", accent: "#cbd5e1", short: "지상", label: "지상", textColor: "#f8fafc" };
  if (t.tileKey === "tile_floor") return { bg: "#52585d", accent: "#94a3b8", short: "통로", label: "통로", textColor: "#f8fafc" };
  return { bg: "#2b3038", accent: "#64748b", short: t.tileKey.replace("tile_", "").slice(0, 4) || "벽", label: t.tileKey, textColor: "#cbd5e1" };
}

function readAttrOverride(ov: Record<string, unknown> | null, key: string): string {
  if (!ov || typeof ov !== "object") return "";
  const attrs = ov.attributes as Record<string, { m_defined?: boolean; m_value?: unknown }> | undefined;
  const entry = attrs?.[key];
  if (entry && entry.m_defined && entry.m_value !== undefined && entry.m_value !== null) {
    return String(entry.m_value);
  }
  return "";
}

function writeAttrOverride(
  ov: Record<string, unknown> | null,
  key: string,
  rawVal: string
): Record<string, unknown> | null {
  const next: Record<string, unknown> = ov ? JSON.parse(JSON.stringify(ov)) : {};
  const attrs: Record<string, unknown> =
    next.attributes && typeof next.attributes === "object"
      ? { ...(next.attributes as Record<string, unknown>) }
      : {};
  const trimmed = rawVal.trim();
  if (!trimmed) {
    delete attrs[key];
  } else {
    const num = Number(trimmed);
    if (!Number.isFinite(num)) return ov;
    attrs[key] = { m_defined: true, m_value: num };
  }
  if (Object.keys(attrs).length > 0) {
    next.attributes = attrs;
  } else {
    delete next.attributes;
  }
  return Object.keys(next).length > 0 ? next : null;
}

function readYinYangOverride(ov: Record<string, unknown> | null): string {
  if (!ov || typeof ov !== "object") return "";
  const tb = ov.talentBlackboard as { key?: string; value?: number }[] | undefined;
  if (!Array.isArray(tb)) return "";
  const hit = tb.find((x) => x && x.key === "YinYang.dynamic");
  if (!hit || hit.value === undefined) return "";
  return hit.value === 1 ? "1" : "0";
}

function writeYinYangOverride(
  ov: Record<string, unknown> | null,
  val: "" | "0" | "1"
): Record<string, unknown> | null {
  const next: Record<string, unknown> = ov ? JSON.parse(JSON.stringify(ov)) : {};
  const tb: { key: string; value: number }[] = Array.isArray(next.talentBlackboard)
    ? [...(next.talentBlackboard as { key: string; value: number }[])]
    : [];
  const filtered = tb.filter((x) => x && x.key !== "YinYang.dynamic");
  if (val === "0" || val === "1") {
    filtered.push({ key: "YinYang.dynamic", value: Number(val) });
  }
  if (filtered.length > 0) {
    next.talentBlackboard = filtered;
  } else {
    delete next.talentBlackboard;
  }
  return Object.keys(next).length > 0 ? next : null;
}

function parseLevelJsonToDraft(
  levelJson: Record<string, unknown>,
  meta?: { stage_id?: string; code?: string; name?: string; description?: string }
): DraftStage {
  const md = (levelJson.mapData || {}) as {
    map?: number[][];
    tiles?: Partial<DraftTileDef>[];
  };
  const rawMap = Array.isArray(md.map) && md.map.length > 0 ? md.map : [[0, 0, 0, 0]];
  const rawTiles = Array.isArray(md.tiles) && md.tiles.length > 0 ? md.tiles : [DEFAULT_ROAD_TILE];
  const rows = Math.max(3, Math.min(15, rawMap.length));
  const cols = Math.max(4, Math.min(20, rawMap[0]?.length || 4));

  const grid: DraftTileDef[][] = [];
  for (let r = 0; r < rows; r++) {
    const rowArr: DraftTileDef[] = [];
    for (let c = 0; c < cols; c++) {
      const idx = rawMap[r]?.[c] ?? 0;
      const src = rawTiles[idx] || DEFAULT_ROAD_TILE;
      rowArr.push({
        tileKey: String(src.tileKey || "tile_road"),
        heightType: String(src.heightType || "LOWLAND"),
        buildableType: String(src.buildableType || "NONE"),
        passableMask: String(src.passableMask || "ALL"),
        blackboard: Array.isArray(src.blackboard)
          ? src.blackboard.map((b) => ({ key: String(b.key), value: Number(b.value ?? 0) }))
          : null,
        effects: Array.isArray(src.effects) ? [...src.effects] : null,
      });
    }
    grid.push(rowArr);
  }

  const rawRoutes = Array.isArray(levelJson.routes) ? (levelJson.routes as Record<string, unknown>[]) : [];
  const routes: DraftRoute[] = rawRoutes.map((rt) => {
    const mm = String(rt.motionMode || "WALK").toUpperCase();
    const motionMode: "WALK" | "FLY" = mm === "FLY" || mm === "E_FLY" ? "FLY" : "WALK";
    const pts: DraftWaypoint[] = [];
    const sp = rt.startPosition as { row?: number; col?: number } | undefined;
    if (sp && sp.row !== undefined && sp.col !== undefined) {
      pts.push({
        col: Math.max(0, Math.min(cols - 1, Number(sp.col))),
        row: Math.max(0, Math.min(rows - 1, rows - 1 - Number(sp.row))),
        waitSec: 0,
      });
    }
    const cps = Array.isArray(rt.checkpoints) ? (rt.checkpoints as Record<string, unknown>[]) : [];
    for (const cp of cps) {
      const ctype = String(cp.type || "");
      if (ctype === "WAIT_FOR_SECONDS" && pts.length > 0) {
        pts[pts.length - 1].waitSec += Math.max(0, Number(cp.time || 0));
      } else if (ctype === "MOVE" || ctype === "PATROL_MOVE" || ctype === "") {
        const pos = cp.position as { row?: number; col?: number } | undefined;
        if (pos && pos.row !== undefined && pos.col !== undefined) {
          pts.push({
            col: Math.max(0, Math.min(cols - 1, Number(pos.col))),
            row: Math.max(0, Math.min(rows - 1, rows - 1 - Number(pos.row))),
            waitSec: 0,
          });
        }
      }
    }
    const ep = rt.endPosition as { row?: number; col?: number } | undefined;
    if (ep && ep.row !== undefined && ep.col !== undefined) {
      const eCol = Math.max(0, Math.min(cols - 1, Number(ep.col)));
      const eRow = Math.max(0, Math.min(rows - 1, rows - 1 - Number(ep.row)));
      const last = pts[pts.length - 1];
      if (!last || last.col !== eCol || last.row !== eRow) {
        pts.push({ col: eCol, row: eRow, waitSec: 0 });
      }
    }
    return {
      id: nextUid("rt"),
      motionMode,
      allowDiagonalMove: rt.allowDiagonalMove !== false,
      points: pts,
    };
  });

  const rawRefs = Array.isArray(levelJson.enemyDbRefs)
    ? (levelJson.enemyDbRefs as Record<string, unknown>[])
    : [];
  const enemyRefs: DraftEnemyRef[] = rawRefs
    .filter((r) => r && r.id)
    .map((r) => {
      const ov =
        r.overwrittenData && typeof r.overwrittenData === "object"
          ? JSON.parse(JSON.stringify(r.overwrittenData))
          : null;
      const ovName = (ov?.name as { m_defined?: boolean; m_value?: string } | undefined)?.m_defined
        ? String((ov?.name as { m_value?: string }).m_value || "")
        : undefined;
      return {
        id: String(r.id),
        useDb: r.useDb !== false,
        level: Math.max(0, Number(r.level || 0)),
        displayName: ovName,
        rawOverwrittenData: ov,
      };
    });

  const spawns: DraftSpawnAction[] = [];
  const rawWaves = Array.isArray(levelJson.waves) ? (levelJson.waves as Record<string, unknown>[]) : [];
  let waveDelay = 0;
  for (const w of rawWaves) {
    waveDelay += Math.max(0, Number(w.preDelay || 0));
    const frags = Array.isArray(w.fragments) ? (w.fragments as Record<string, unknown>[]) : [];
    let fragDelay = waveDelay;
    for (const f of frags) {
      fragDelay += Math.max(0, Number(f.preDelay || 0));
      const acts = Array.isArray(f.actions) ? (f.actions as Record<string, unknown>[]) : [];
      for (const a of acts) {
        if (String(a.actionType || "") !== "SPAWN") continue;
        const ekey = String(a.key || "");
        if (!ekey) continue;
        spawns.push({
          uid: nextUid("sp"),
          enemyKey: ekey,
          routeIndex: Math.max(0, Number(a.routeIndex || 0)),
          count: Math.max(1, Number(a.count || 1)),
          preDelay: Number((fragDelay + Math.max(0, Number(a.preDelay || 0))).toFixed(2)),
          interval: Math.max(0.1, Number(a.interval || 1.0)),
        });
      }
    }
  }

  const rawOpts = (levelJson.options || {}) as Record<string, unknown>;
  const extraTopLevel: Record<string, unknown> = {};
  for (const k of ["runes", "extraRoutes", "branches", "predefines", "globalBuffs"]) {
    if (levelJson[k] !== undefined) {
      extraTopLevel[k] = JSON.parse(JSON.stringify(levelJson[k]));
    }
  }

  return {
    stageId: meta?.stage_id || "",
    code: meta?.code || "BENCH-01",
    name: meta?.name || "새 커스텀 스테이지",
    description: meta?.description || "",
    rows,
    cols,
    options: {
      characterLimit: Math.max(1, Number(rawOpts.characterLimit ?? 8)),
      maxLifePoint: Math.max(1, Number(rawOpts.maxLifePoint ?? 3)),
      initialCost: Math.max(0, Number(rawOpts.initialCost ?? 25)),
      maxCost: Math.max(10, Number(rawOpts.maxCost ?? 99)),
      costIncreaseTime: Math.max(0.1, Number(rawOpts.costIncreaseTime ?? 1.0)),
    },
    grid,
    routes,
    enemyRefs,
    spawns,
    extraTopLevel,
  };
}

function serializeDraftToLevelJson(draft: DraftStage): Record<string, unknown> {
  const tiles: DraftTileDef[] = [];
  const sigToIdx = new Map<string, number>();
  const mapMatrix: number[][] = [];

  for (let r = 0; r < draft.rows; r++) {
    const rowIdx: number[] = [];
    for (let c = 0; c < draft.cols; c++) {
      const cell = draft.grid[r]?.[c] || DEFAULT_ROAD_TILE;
      const sig = tileSignature(cell);
      let idx = sigToIdx.get(sig);
      if (idx === undefined) {
        idx = tiles.length;
        sigToIdx.set(sig, idx);
        tiles.push(cloneTile(cell));
      }
      rowIdx.push(idx);
    }
    mapMatrix.push(rowIdx);
  }

  const routes = draft.routes
    .filter((rt) => rt.points.length >= 2)
    .map((rt) => {
      const sp = rt.points[0];
      const ep = rt.points[rt.points.length - 1];
      const checkpoints: Record<string, unknown>[] = [];
      for (let i = 1; i < rt.points.length - 1; i++) {
        const p = rt.points[i];
        checkpoints.push({
          type: "MOVE",
          time: 0.0,
          position: { row: draft.rows - 1 - p.row, col: p.col },
          reachOffset: { x: 0.0, y: 0.0 },
          randomizeReachOffset: false,
          reachDistance: 0.0,
        });
        if (p.waitSec > 0) {
          checkpoints.push({
            type: "WAIT_FOR_SECONDS",
            time: Number(p.waitSec),
            position: { row: 0, col: 0 },
            reachOffset: { x: 0.0, y: 0.0 },
            randomizeReachOffset: false,
            reachDistance: 0.0,
          });
        }
      }
      return {
        motionMode: rt.motionMode,
        startPosition: { row: draft.rows - 1 - sp.row, col: sp.col },
        endPosition: { row: draft.rows - 1 - ep.row, col: ep.col },
        spawnRandomRange: { x: 0.0, y: 0.0 },
        spawnOffset: { x: 0.0, y: 0.0 },
        checkpoints,
        allowDiagonalMove: rt.allowDiagonalMove,
        visitEveryTileCenter: false,
        visitEveryNodeCenter: false,
        visitEveryCheckPoint: false,
      };
    });

  const enemyDbRefs = draft.enemyRefs.map((ref) => ({
    useDb: ref.useDb,
    id: ref.id,
    level: Math.max(0, Math.floor(ref.level)),
    overwrittenData: ref.rawOverwrittenData,
  }));

  const maxRouteIdx = Math.max(0, routes.length - 1);
  const actions = draft.spawns.map((sp) => ({
    actionType: "SPAWN",
    managedByScheduler: true,
    key: sp.enemyKey,
    count: Math.max(1, Math.floor(sp.count)),
    preDelay: Math.max(0, Number(sp.preDelay)),
    interval: Math.max(0.1, Number(sp.interval)),
    routeIndex: Math.max(0, Math.min(maxRouteIdx, Math.floor(sp.routeIndex))),
    blockFragment: false,
    autoPreviewRoute: false,
    autoDisplayEnemyInfo: false,
    isUnharmfulAndAlwaysCountAsKilled: false,
    hiddenGroup: null,
    randomSpawnGroupKey: null,
    randomSpawnGroupPackKey: null,
    randomType: "ALL",
    refreshType: "ALWAYS",
    weight: 0,
    dontBlockWave: false,
    forceBlockWaveInBranch: false,
  }));

  return {
    options: {
      characterLimit: draft.options.characterLimit,
      maxLifePoint: draft.options.maxLifePoint,
      initialCost: draft.options.initialCost,
      maxCost: draft.options.maxCost,
      costIncreaseTime: draft.options.costIncreaseTime,
      moveMultiplier: 0.5,
      steeringEnabled: true,
      isTrainingLevel: false,
      functionDisableMask: "NONE",
    },
    levelId: null,
    mapId: null,
    bgmEvent: "",
    environmentSe: "",
    mapData: {
      map: mapMatrix,
      tiles,
      blockEdges: null,
      tags: null,
      effects: null,
      layerRects: null,
    },
    tilesDisallowToLocate: [],
    runes: draft.extraTopLevel.runes ?? [],
    optionalRunes: null,
    globalBuffs: draft.extraTopLevel.globalBuffs ?? null,
    routes,
    extraRoutes: draft.extraTopLevel.extraRoutes ?? [],
    enemies: [],
    enemyDbRefs,
    waves:
      actions.length > 0
        ? [
            {
              preDelay: 0.0,
              postDelay: 0.0,
              maxTimeWaitingForNextWave: -1.0,
              fragments: [{ preDelay: 0.0, actions }],
              advancedWaveTag: null,
            },
          ]
        : [],
    branches: draft.extraTopLevel.branches ?? null,
    predefines: draft.extraTopLevel.predefines ?? {
      characterInsts: [],
      tokenInsts: [],
      characterCards: [],
      tokenCards: [],
    },
    hardPredefines: null,
    excludeCharIdList: null,
    randomSeed: 0,
  };
}

function createBlankDraft(rows = 6, cols = 10): DraftStage {
  const grid: DraftTileDef[][] = [];
  for (let r = 0; r < rows; r++) {
    const rowArr: DraftTileDef[] = [];
    for (let c = 0; c < cols; c++) {
      if (r === 0 || r === rows - 1) {
        rowArr.push(cloneTile(DEFAULT_WALL_TILE));
      } else {
        rowArr.push(cloneTile(DEFAULT_ROAD_TILE));
      }
    }
    grid.push(rowArr);
  }
  const mid = Math.floor(rows / 2);
  grid[mid][0] = {
    tileKey: "tile_start",
    heightType: "LOWLAND",
    buildableType: "NONE",
    passableMask: "ALL",
    blackboard: null,
    effects: null,
  };
  grid[mid][cols - 1] = {
    tileKey: "tile_end",
    heightType: "LOWLAND",
    buildableType: "NONE",
    passableMask: "ALL",
    blackboard: null,
    effects: null,
  };
  return {
    stageId: "",
    code: "BENCH-NEW",
    name: "새 벤치마크 스테이지",
    description: "",
    rows,
    cols,
    options: {
      characterLimit: 8,
      maxLifePoint: 3,
      initialCost: 30,
      maxCost: 99,
      costIncreaseTime: 1.0,
    },
    grid,
    routes: [
      {
        id: nextUid("rt"),
        motionMode: "WALK",
        allowDiagonalMove: true,
        points: [
          { col: 0, row: mid, waitSec: 0 },
          { col: cols - 1, row: mid, waitSec: 0 },
        ],
      },
    ],
    enemyRefs: [
      {
        id: "enemy_1000_gopro",
        useDb: true,
        level: 0,
        rawOverwrittenData: null,
      },
    ],
    spawns: [
      {
        uid: nextUid("sp"),
        enemyKey: "enemy_1000_gopro",
        routeIndex: 0,
        count: 3,
        preDelay: 2.0,
        interval: 2.5,
      },
    ],
    extraTopLevel: {},
  };
}

// ---------------------------------------------------------------------------
// Main Component
// ---------------------------------------------------------------------------

export const CustomStageLabView: React.FC = () => {
  const [mode, setMode] = useState<"edit" | "sim">("edit");
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightTab, setRightTab] = useState<"routes" | "enemies" | "waves">("routes");

  // Catalog & saved stages
  const [palette, setPalette] = useState<CustomTilePaletteItem[]>([]);
  const [presets, setPresets] = useState<CustomStagePreset[]>([]);
  const [savedStages, setSavedStages] = useState<CustomStageSummaryItem[]>([]);
  const [storageDir, setStorageDir] = useState("custom_stages/");
  const [draft, setDraft] = useState<DraftStage>(() => createBlankDraft(6, 10));
  const [dirty, setDirty] = useState(false);

  // Editor brush / route painting state
  const [paletteCategory, setPaletteCategory] = useState<string>("all");
  const [activePaletteId, setActivePaletteId] = useState<string>("tile_road");
  const [cursorTool, setCursorTool] = useState<"paint" | "route">("paint");
  const [activeRouteIdx, setActiveRouteIdx] = useState<number>(0);
  const [showCoords, setShowCoords] = useState<boolean>(true);
  const [showRoutesOverlay, setShowRoutesOverlay] = useState<boolean>(true);
  const [hoverRC, setHoverRC] = useState<[number, number] | null>(null);
  const isPaintingRef = useRef(false);

  // Enemy catalog search
  const [enemyQuery, setEnemyQuery] = useState("");
  const [enemyMotion, setEnemyMotion] = useState("ALL");
  const [enemyLevelType, setEnemyLevelType] = useState("ALL");
  const [enemyGimmick, setEnemyGimmick] = useState("ALL");
  const [enemyCatalog, setEnemyCatalog] = useState<EnemyCatalogItem[]>([]);
  const [enemyCatalogTotal, setEnemyCatalogTotal] = useState(0);
  const [enemyLoading, setEnemyLoading] = useState(false);
  const [enemyNameMap, setEnemyNameMap] = useState<Record<string, string>>({});
  const [expandedRefId, setExpandedRefId] = useState<string | null>(null);

  // Benchmark Simulation mode state
  const [previewDetail, setPreviewDetail] = useState<StageDetailResponse | null>(null);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [isometric3D, setIsometric3D] = useState(true);
  const [rangeMode, setRangeMode] = useState<RangeDisplayMode>("smart");
  const [opSearch, setOpSearch] = useState("");
  const [opSearchRes, setOpSearchRes] = useState<OperatorItem[]>([]);
  const [squad, setSquad] = useState<SimSquadUnit[]>([]);
  const [activeUnitIdx, setActiveUnitIdx] = useState(0);
  const [placeDir, setPlaceDir] = useState(0);
  const [placements, setPlacements] = useState<PlacementHint[]>([]);
  const [skillTimings, setSkillTimings] = useState<Record<string, string>>({});
  const [selectedTile, setSelectedTile] = useState<TileCell | null>(null);

  const [engineMode, setEngineMode] = useState<"rust" | "python" | "compare">("rust");
  const [simDt, setSimDt] = useState<number>(0.2);
  const [simBusy, setSimBusy] = useState(false);
  const [simResult, setSimResult] = useState<CustomStageSimResult | null>(null);
  const [simFrameIdx, setSimFrameIdx] = useState(0);
  const [simPlaying, setSimPlaying] = useState(false);
  const [simSpeed, setSimSpeed] = useState(2);
  const [eventFilter, setEventFilter] = useState<"all" | "boom" | "combat" | "deploy">("all");

  // Feedback banner & file import ref
  const [banner, setBanner] = useState<{ kind: "ok" | "error" | "info"; text: string } | null>(null);
  const fileImportRef = useRef<HTMLInputElement | null>(null);

  const paletteById = useMemo(() => {
    const m = new Map<string, CustomTilePaletteItem>();
    for (const p of palette) m.set(p.palette_id, p);
    return m;
  }, [palette]);

  const paletteBySig = useMemo(() => {
    const m = new Map<string, CustomTilePaletteItem>();
    for (const p of palette) {
      m.set(tileSignature(p.tile as DraftTileDef), p);
    }
    return m;
  }, [palette]);

  const refreshSavedStages = useCallback(async () => {
    try {
      const res = await api.listCustomStages();
      setSavedStages(res.items);
      if (res.storage_dir) setStorageDir(res.storage_dir);
    } catch {
      // ignore initial offline error
    }
  }, []);

  // Load tile catalog, presets, and saved custom stages on mount
  useEffect(() => {
    let alive = true;
    api
      .customStageCatalog()
      .then((res) => {
        if (!alive) return;
        setPalette(res.tiles);
        setPresets(res.presets);
        if (res.storage_dir) setStorageDir(res.storage_dir);
        if (res.presets.length > 0) {
          const p0 = res.presets[0];
          setDraft(
            parseLevelJsonToDraft(p0.level_json, {
              stage_id: "",
              code: p0.code,
              name: p0.name,
              description: p0.description,
            })
          );
        }
      })
      .catch((e) => {
        if (alive) setBanner({ kind: "error", text: `카탈로그 로드 실패: ${String(e)}` });
      });
    refreshSavedStages();
    return () => {
      alive = false;
    };
  }, [refreshSavedStages]);

  // Global mouseup to end drag-painting cleanly
  useEffect(() => {
    const onUp = () => {
      isPaintingRef.current = false;
    };
    window.addEventListener("mouseup", onUp);
    return () => window.removeEventListener("mouseup", onUp);
  }, []);

  // Enemy catalog search (debounced)
  useEffect(() => {
    let alive = true;
    const t = setTimeout(() => {
      setEnemyLoading(true);
      api
        .enemyCatalog({
          q: enemyQuery,
          motion: enemyMotion,
          level_type: enemyLevelType,
          gimmick: enemyGimmick,
          limit: 60,
          offset: 0,
        })
        .then((res) => {
          if (!alive) return;
          setEnemyCatalog(res.items);
          setEnemyCatalogTotal(res.total);
          setEnemyNameMap((prev) => {
            const next = { ...prev };
            for (const it of res.items) next[it.enemy_id] = it.name;
            return next;
          });
        })
        .catch(() => {})
        .finally(() => {
          if (alive) setEnemyLoading(false);
        });
    }, 180);
    return () => {
      alive = false;
      clearTimeout(t);
    };
  }, [enemyQuery, enemyMotion, enemyLevelType, enemyGimmick]);

  // Operator search in Simulation Mode
  useEffect(() => {
    if (mode !== "sim") return;
    let alive = true;
    const t = setTimeout(() => {
      api
        .operators(opSearch, undefined, undefined, 24)
        .then((res) => {
          if (alive) setOpSearchRes(res.items);
        })
        .catch(() => {});
    }, 150);
    return () => {
      alive = false;
      clearTimeout(t);
    };
  }, [mode, opSearch]);

  // -------------------------------------------------------------------------
  // Grid Resize & Tile Painting
  // -------------------------------------------------------------------------

  const handleResizeGrid = (nextRowsRaw: number, nextColsRaw: number) => {
    const nextRows = Math.max(3, Math.min(15, Math.floor(nextRowsRaw) || 3));
    const nextCols = Math.max(4, Math.min(20, Math.floor(nextColsRaw) || 4));
    setDraft((prev) => {
      if (nextRows === prev.rows && nextCols === prev.cols) return prev;
      const newGrid: DraftTileDef[][] = [];
      for (let r = 0; r < nextRows; r++) {
        const rowArr: DraftTileDef[] = [];
        for (let c = 0; c < nextCols; c++) {
          if (r < prev.rows && c < prev.cols) {
            rowArr.push(cloneTile(prev.grid[r][c]));
          } else {
            rowArr.push(cloneTile(DEFAULT_ROAD_TILE));
          }
        }
        newGrid.push(rowArr);
      }
      const clampedRoutes = prev.routes.map((rt) => ({
        ...rt,
        points: rt.points.map((p) => ({
          ...p,
          row: Math.max(0, Math.min(nextRows - 1, p.row)),
          col: Math.max(0, Math.min(nextCols - 1, p.col)),
        })),
      }));
      return { ...prev, rows: nextRows, cols: nextCols, grid: newGrid, routes: clampedRoutes };
    });
    setDirty(true);
    setPlacements([]);
    setSimResult(null);
  };

  const paintCell = useCallback(
    (r: number, c: number) => {
      const pal = paletteById.get(activePaletteId);
      if (!pal) return;
      const tileObj = cloneTile(pal.tile as DraftTileDef);
      setDraft((prev) => {
        const cur = prev.grid[r]?.[c];
        if (cur && tileSignature(cur) === tileSignature(tileObj)) return prev;
        const nextGrid = prev.grid.map((rowArr, ri) =>
          ri === r ? rowArr.map((cell, ci) => (ci === c ? tileObj : cell)) : rowArr
        );
        return { ...prev, grid: nextGrid };
      });
      setDirty(true);
    },
    [activePaletteId, paletteById]
  );

  const appendRouteWaypoint = useCallback(
    (r: number, c: number) => {
      setDraft((prev) => {
        const routes = [...prev.routes];
        let idx = activeRouteIdx;
        if (routes.length === 0) {
          routes.push({
            id: nextUid("rt"),
            motionMode: "WALK",
            allowDiagonalMove: true,
            points: [],
          });
          idx = 0;
        } else {
          idx = Math.max(0, Math.min(routes.length - 1, idx));
        }
        const rt = { ...routes[idx], points: [...routes[idx].points] };
        const last = rt.points[rt.points.length - 1];
        if (!last || last.row !== r || last.col !== c) {
          rt.points.push({ col: c, row: r, waitSec: 0 });
        }
        routes[idx] = rt;
        return { ...prev, routes };
      });
      setDirty(true);
    },
    [activeRouteIdx]
  );

  const handleCellMouseDown = (r: number, c: number, e: React.MouseEvent) => {
    if (e.button === 2) {
      // Right-click in route mode pops last waypoint
      if (cursorTool === "route") {
        e.preventDefault();
        setDraft((prev) => {
          const idx = Math.max(0, Math.min(prev.routes.length - 1, activeRouteIdx));
          const rt = prev.routes[idx];
          if (!rt || rt.points.length === 0) return prev;
          const routes = prev.routes.map((item, i) =>
            i === idx ? { ...item, points: item.points.slice(0, -1) } : item
          );
          return { ...prev, routes };
        });
        setDirty(true);
      }
      return;
    }
    if (cursorTool === "route") {
      appendRouteWaypoint(r, c);
    } else {
      isPaintingRef.current = true;
      paintCell(r, c);
    }
  };

  const handleCellMouseEnter = (r: number, c: number) => {
    setHoverRC([r, c]);
    if (cursorTool === "paint" && isPaintingRef.current) {
      paintCell(r, c);
    }
  };

  // -------------------------------------------------------------------------
  // Save / Load / Delete / Preset / Export / Import
  // -------------------------------------------------------------------------

  const handleSave = async () => {
    try {
      const level_json = serializeDraftToLevelJson(draft);
      const res = await api.saveCustomStage({
        stage_id: draft.stageId || undefined,
        code: draft.code,
        name: draft.name,
        description: draft.description,
        level_json,
      });
      setDraft((prev) => ({
        ...prev,
        stageId: res.meta.stage_id,
        code: res.meta.code,
        name: res.meta.name,
        description: res.meta.description,
      }));
      setPreviewDetail(res.detail);
      setDirty(false);
      await refreshSavedStages();
      setBanner({
        kind: "ok",
        text: `저장 완료: ${res.meta.code} (${res.meta.stage_id}.json · gitignore 격리됨)`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: `저장 실패: ${String(e)}` });
    }
  };

  const handleLoadSaved = async (stageId: string) => {
    try {
      const res = await api.getCustomStage(stageId);
      setDraft(parseLevelJsonToDraft(res.level_json, res.meta));
      setPreviewDetail(res.detail);
      setDirty(false);
      setActiveRouteIdx(0);
      setPlacements([]);
      setSimResult(null);
      setSimPlaying(false);
      setBanner({ kind: "info", text: `불러옴: ${res.meta.code} · ${res.meta.name}` });
    } catch (e) {
      setBanner({ kind: "error", text: `불러오기 실패: ${String(e)}` });
    }
  };

  const handleDeleteSaved = async (stageId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!window.confirm(`커스텀 스테이지 '${stageId}'를 삭제할까요?`)) return;
    try {
      await api.deleteCustomStage(stageId);
      if (draft.stageId === stageId) {
        setDraft((prev) => ({ ...prev, stageId: "" }));
      }
      await refreshSavedStages();
      setBanner({ kind: "info", text: `삭제됨: ${stageId}` });
    } catch (err) {
      setBanner({ kind: "error", text: `삭제 실패: ${String(err)}` });
    }
  };

  const handleApplyPreset = (preset: CustomStagePreset) => {
    setDraft(
      parseLevelJsonToDraft(preset.level_json, {
        stage_id: "",
        code: preset.code,
        name: preset.name,
        description: preset.description,
      })
    );
    setDirty(true);
    setActiveRouteIdx(0);
    setPlacements([]);
    setSimResult(null);
    setSimPlaying(false);
    setPreviewDetail(null);
    setBanner({ kind: "info", text: `프리셋 적용: ${preset.name}` });
  };

  const handleNewBlank = () => {
    setDraft(createBlankDraft(6, 10));
    setDirty(true);
    setActiveRouteIdx(0);
    setPlacements([]);
    setSimResult(null);
    setSimPlaying(false);
    setPreviewDetail(null);
    setBanner({ kind: "info", text: "새 빈 커스텀 스테이지를 생성했습니다." });
  };

  const handleExportJson = () => {
    const levelJson = serializeDraftToLevelJson(draft);
    const payload = {
      ...levelJson,
      customMeta: {
        stage_id: draft.stageId || "custom_export",
        code: draft.code,
        name: draft.name,
        description: draft.description,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${draft.stageId || draft.code.toLowerCase().replace(/[^a-z0-9_-]+/g, "_") || "custom_stage"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportJson = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result || "{}")) as Record<string, unknown>;
        const cm = (parsed.customMeta || {}) as Record<string, string>;
        setDraft(
          parseLevelJsonToDraft(parsed, {
            stage_id: "",
            code: cm.code || file.name.replace(/\.json$/i, "").toUpperCase().slice(0, 16),
            name: cm.name || file.name.replace(/\.json$/i, ""),
            description: cm.description || "",
          })
        );
        setDirty(true);
        setPlacements([]);
        setSimResult(null);
        setPreviewDetail(null);
        setBanner({ kind: "ok", text: `JSON 불러오기 완료: ${file.name}` });
      } catch (err) {
        setBanner({ kind: "error", text: `JSON 파싱 오류: ${String(err)}` });
      }
    };
    reader.readAsText(file, "utf-8");
  };

  // -------------------------------------------------------------------------
  // Enemy & Wave Management
  // -------------------------------------------------------------------------

  const handleAddEnemyToStage = (item: EnemyCatalogItem) => {
    setDraft((prev) => {
      const exists = prev.enemyRefs.some((r) => r.id === item.enemy_id);
      const nextRefs = exists
        ? prev.enemyRefs
        : [
            ...prev.enemyRefs,
            {
              id: item.enemy_id,
              useDb: true,
              level: 0,
              displayName: item.name,
              rawOverwrittenData: null,
            },
          ];
      // Also create a helpful default route if none exist, and optionally add a spawn if none for this enemy yet
      let nextRoutes = prev.routes;
      let targetRouteIdx = Math.max(0, Math.min(prev.routes.length - 1, activeRouteIdx));
      if (nextRoutes.length === 0) {
        const mid = Math.floor(prev.rows / 2);
        nextRoutes = [
          {
            id: nextUid("rt"),
            motionMode: item.motion === "FLY" ? "FLY" : "WALK",
            allowDiagonalMove: true,
            points: [
              { col: 0, row: mid, waitSec: 0 },
              { col: prev.cols - 1, row: mid, waitSec: 0 },
            ],
          },
        ];
        targetRouteIdx = 0;
      }
      const hasSpawn = prev.spawns.some((s) => s.enemyKey === item.enemy_id);
      const nextSpawns = hasSpawn
        ? prev.spawns
        : [
            ...prev.spawns,
            {
              uid: nextUid("sp"),
              enemyKey: item.enemy_id,
              routeIndex: targetRouteIdx,
              count: item.level_type === "BOSS" ? 1 : 3,
              preDelay: 2.0,
              interval: item.level_type === "BOSS" ? 5.0 : 2.5,
            },
          ];
      return { ...prev, enemyRefs: nextRefs, routes: nextRoutes, spawns: nextSpawns };
    });
    setEnemyNameMap((prev) => ({ ...prev, [item.enemy_id]: item.name }));
    setDirty(true);
    setBanner({
      kind: "ok",
      text: `적 추가됨: ${item.name} (${item.enemy_id}) — 웨이브 탭에서 출현 경로·타이밍을 조정하세요.`,
    });
  };

  const handleRemoveEnemyRef = (eid: string) => {
    setDraft((prev) => ({
      ...prev,
      enemyRefs: prev.enemyRefs.filter((r) => r.id !== eid),
      spawns: prev.spawns.filter((s) => s.enemyKey !== eid),
    }));
    setDirty(true);
  };

  const handleUpdateEnemyRef = (eid: string, updater: (r: DraftEnemyRef) => DraftEnemyRef) => {
    setDraft((prev) => ({
      ...prev,
      enemyRefs: prev.enemyRefs.map((r) => (r.id === eid ? updater(r) : r)),
    }));
    setDirty(true);
  };

  // -------------------------------------------------------------------------
  // Benchmark Simulation Mode
  // -------------------------------------------------------------------------

  const refreshPreviewForSim = useCallback(async () => {
    setLoadingPreview(true);
    try {
      const level_json = serializeDraftToLevelJson(draft);
      const res = await api.previewCustomStage({
        meta: {
          stage_id: draft.stageId || "custom_draft",
          code: draft.code,
          name: draft.name,
          description: draft.description,
        },
        level_json,
      });
      setPreviewDetail(res.detail);
      return res.detail;
    } catch (e) {
      setBanner({ kind: "error", text: `맵 미리보기 파싱 실패: ${String(e)}` });
      return null;
    } finally {
      setLoadingPreview(false);
    }
  }, [draft]);

  const handleSwitchMode = async (nextMode: "edit" | "sim") => {
    setMode(nextMode);
    if (nextMode === "sim") {
      setSimPlaying(false);
      await refreshPreviewForSim();
    }
  };

  const handleAddOpToSquad = (op: OperatorItem) => {
    setSquad((prev) => {
      const existIdx = prev.findIndex((u) => u.char_id === op.char_id);
      if (existIdx >= 0) {
        setActiveUnitIdx(existIdx);
        return prev;
      }
      const slots = op.skills?.length ? op.skills.map((s) => s.slot) : [0];
      const next = [
        ...prev,
        {
          char_id: op.char_id,
          name: op.name,
          skill_slot: slots[slots.length - 1] ?? 0,
          rarity: op.rarity,
          profession: op.profession,
          skill_slots: slots,
        },
      ];
      setActiveUnitIdx(next.length - 1);
      return next;
    });
  };

  const handlePlaceOnSimTile = async (cell: TileCell) => {
    setSelectedTile(cell);
    const unit = squad[activeUnitIdx];
    if (!unit) {
      setBanner({ kind: "info", text: "먼저 오른쪽 패널에서 배치할 오퍼레이터를 검색·선택하세요." });
      return;
    }
    if (cell.buildable_type === "NONE") {
      setBanner({ kind: "error", text: `(${cell.col}, ${cell.row}) 타일은 배치 불가 타일입니다.` });
      return;
    }
    try {
      const level_json = serializeDraftToLevelJson(draft);
      const hint = await api.customStageManualRange({
        level_json,
        char_id: unit.char_id,
        skill_slot: unit.skill_slot,
        row: cell.row,
        col: cell.col,
        direction: placeDir,
      });
      setPlacements((prev) => {
        const filtered = prev.filter(
          (p) => p.char_id !== unit.char_id && !(p.row === cell.row && p.col === cell.col)
        );
        return [...filtered, hint];
      });
      setSimResult(null);
    } catch (e) {
      setBanner({ kind: "error", text: `배치 계산 실패: ${String(e)}` });
    }
  };

  const handleRotatePlacement = async (p: PlacementHint) => {
    try {
      const nextDir = (p.direction + 1) % 4;
      const level_json = serializeDraftToLevelJson(draft);
      const hint = await api.customStageManualRange({
        level_json,
        char_id: p.char_id,
        skill_slot: p.skill_slot,
        row: p.row,
        col: p.col,
        direction: nextDir,
      });
      setPlacements((prev) => prev.map((x) => (x.char_id === p.char_id ? hint : x)));
      setSimResult(null);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    }
  };

  const handleRetreatPlacement = (p: PlacementHint) => {
    setPlacements((prev) => prev.filter((x) => x.char_id !== p.char_id));
    setSimResult(null);
  };

  const handleRunBenchmarkSim = async () => {
    setSimBusy(true);
    setSimPlaying(false);
    setBanner(null);
    try {
      const level_json = serializeDraftToLevelJson(draft);
      const detail = await refreshPreviewForSim();
      if (!detail) return;
      const res = await api.runCustomStageSim({
        level_json,
        meta: {
          stage_id: draft.stageId || "custom_draft",
          code: draft.code,
          name: draft.name,
        },
        placements: placements.map((p) => ({
          char_id: p.char_id,
          skill_slot: p.skill_slot,
          row: p.row,
          col: p.col,
          direction: p.direction,
        })),
        use_native: engineMode === "python" ? false : true,
        compare_engines: engineMode === "compare",
        dt: simDt,
        snapshot_interval: 0.25,
        skill_timings: skillTimings,
        respect_input_order: true,
      });
      setSimResult(res);
      setSimFrameIdx(0);
      if (res.frames.length > 1) {
        setSimPlaying(true);
      }
      if (res.engine_comparison) {
        setBanner({
          kind: res.engine_comparison.parity_ok ? "ok" : "error",
          text: res.engine_comparison.parity_ok
            ? `Rust vs Python 정합성 일치! (${res.stars}★ · ${res.duration_sec}s)`
            : `Rust vs Python 차이 감지: ${res.engine_comparison.diffs.join(" / ")}`,
        });
      } else {
        setBanner({
          kind: res.cleared ? "ok" : "info",
          text: `${engineMode === "python" ? "Python" : "Rust"} 시뮬 완료: ${
            res.cleared ? `클리어 (${res.stars}★)` : "실패"
          } · 격파 ${res.enemies_killed}/${res.total_enemies} · 유출 ${res.leaked_count} · ${res.duration_sec}s`,
        });
      }
    } catch (e) {
      setBanner({ kind: "error", text: `시뮬레이션 실행 실패: ${String(e)}` });
    } finally {
      setSimBusy(false);
    }
  };

  // Filtered palette items for bottom bar
  const filteredPalette = useMemo(() => {
    if (paletteCategory === "all") return palette;
    return palette.filter((p) => p.category === paletteCategory);
  }, [palette, paletteCategory]);

  // Dynamic cell size for clean editing grid
  const cellPx = useMemo(() => {
    const byCols = Math.floor(740 / Math.max(4, draft.cols));
    const byRows = Math.floor(430 / Math.max(3, draft.rows));
    return Math.max(34, Math.min(62, Math.min(byCols, byRows)));
  }, [draft.rows, draft.cols]);

  const currentSimFrame =
    simResult && simResult.frames.length > 0
      ? simResult.frames[Math.min(simFrameIdx, simResult.frames.length - 1)]
      : null;

  const filteredEvents = useMemo(() => {
    if (!simResult) return [];
    const evs = simResult.events || [];
    if (eventFilter === "all") return evs;
    if (eventFilter === "boom") {
      return evs.filter(
        (e) =>
          /BOOM|AURA|PIT|SHIFT|DOT|POISON|STUN|FREEZE|SILENCE|REVIVE/i.test(e.kind) ||
          /폭발|음양|명|회|구멍|낙사|도트/.test(e.detail)
      );
    }
    if (eventFilter === "combat") {
      return evs.filter((e) => /KILL|LEAK|DEATH|BOSS|PHASE/i.test(e.kind));
    }
    return evs.filter((e) => /DEPLOY|SKILL|RETREAT/i.test(e.kind));
  }, [simResult, eventFilter]);

  const activeRoute = draft.routes[activeRouteIdx] || null;
  const totalSpawnCount = draft.spawns.reduce((acc, s) => acc + s.count, 0);

  return (
    <div className="csb-root">
      {/* =================================================================== */}
      {/* TOP BAR                                                             */}
      {/* =================================================================== */}
      <div className="csb-topbar">
        <span className="csb-isolated-tag" title={`격리 저장 경로: ${storageDir} (.gitignore)`}>
          🔒 ISOLATED · custom_stages/
        </span>

        {/* Mode Switcher */}
        <div style={{ display: "inline-flex", gap: 3 }}>
          <button
            type="button"
            className={`sf-btn sm ${mode === "edit" ? "primary" : ""}`}
            onClick={() => handleSwitchMode("edit")}
          >
            1. 맵·경로·적 편집
          </button>
          <button
            type="button"
            className={`sf-btn sm ${mode === "sim" ? "primary" : ""}`}
            onClick={() => handleSwitchMode("sim")}
          >
            2. 벤치마크 시뮬레이션
          </button>
        </div>

        <div className="toolbar-divider" />

        {/* Stage Code & Name */}
        <input
          className="sf-input"
          style={{ width: 92, padding: "4px 7px", fontFamily: "var(--font-mono)", fontWeight: 700 }}
          value={draft.code}
          onChange={(e) => {
            setDraft((prev) => ({ ...prev, code: e.target.value }));
            setDirty(true);
          }}
          placeholder="코드"
          title="커스텀 스테이지 코드 (예: BENCH-01)"
        />
        <input
          className="sf-input"
          style={{ width: 170, padding: "4px 7px" }}
          value={draft.name}
          onChange={(e) => {
            setDraft((prev) => ({ ...prev, name: e.target.value }));
            setDirty(true);
          }}
          placeholder="스테이지 이름"
          title="커스텀 스테이지 이름"
        />

        {/* Grid Size Controls */}
        <div style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11, color: "var(--text-muted)" }}>
          <span>크기</span>
          <input
            type="number"
            min={3}
            max={15}
            className="sf-input"
            style={{ width: 48, padding: "3px 5px", textAlign: "center", fontFamily: "var(--font-mono)" }}
            value={draft.rows}
            onChange={(e) => handleResizeGrid(Number(e.target.value), draft.cols)}
            title="행 수 (3~15)"
          />
          <span>×</span>
          <input
            type="number"
            min={4}
            max={20}
            className="sf-input"
            style={{ width: 48, padding: "3px 5px", textAlign: "center", fontFamily: "var(--font-mono)" }}
            value={draft.cols}
            onChange={(e) => handleResizeGrid(draft.rows, Number(e.target.value))}
            title="열 수 (4~20)"
          />
        </div>

        {/* Stage Options */}
        <div style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 11, color: "var(--text-muted)" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
            DP
            <input
              type="number"
              min={0}
              max={99}
              className="sf-input"
              style={{ width: 46, padding: "3px 5px", textAlign: "center", fontFamily: "var(--font-mono)" }}
              value={draft.options.initialCost}
              onChange={(e) => {
                const v = Math.max(0, Math.min(99, Number(e.target.value) || 0));
                setDraft((p) => ({ ...p, options: { ...p.options, initialCost: v } }));
                setDirty(true);
              }}
            />
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
            LP
            <input
              type="number"
              min={1}
              max={99}
              className="sf-input"
              style={{ width: 44, padding: "3px 5px", textAlign: "center", fontFamily: "var(--font-mono)" }}
              value={draft.options.maxLifePoint}
              onChange={(e) => {
                const v = Math.max(1, Math.min(99, Number(e.target.value) || 1));
                setDraft((p) => ({ ...p, options: { ...p.options, maxLifePoint: v } }));
                setDirty(true);
              }}
            />
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
            배치
            <input
              type="number"
              min={1}
              max={16}
              className="sf-input"
              style={{ width: 44, padding: "3px 5px", textAlign: "center", fontFamily: "var(--font-mono)" }}
              value={draft.options.characterLimit}
              onChange={(e) => {
                const v = Math.max(1, Math.min(16, Number(e.target.value) || 1));
                setDraft((p) => ({ ...p, options: { ...p.options, characterLimit: v } }));
                setDirty(true);
              }}
            />
          </label>
        </div>

        {/* Save / Export / Import */}
        <div style={{ marginLeft: "auto", display: "inline-flex", alignItems: "center", gap: 5 }}>
          <button type="button" className="sf-btn sm success" onClick={handleSave}>
            💾 저장{dirty ? " *" : ""}
          </button>
          <button type="button" className="sf-btn sm" onClick={handleExportJson} title="Arknights level_*.json 형식으로 내보내기">
            ⬇ JSON
          </button>
          <button
            type="button"
            className="sf-btn sm"
            onClick={() => fileImportRef.current?.click()}
            title="level_*.json 파일 불러오기"
          >
            ⬆ 불러오기
          </button>
          <input
            ref={fileImportRef}
            type="file"
            accept=".json,application/json"
            style={{ display: "none" }}
            onChange={handleImportJson}
          />
        </div>
      </div>

      {/* Feedback Banner */}
      {banner && (
        <div
          style={{
            padding: "5px 12px",
            fontSize: 11.5,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            background:
              banner.kind === "error"
                ? "rgba(159, 18, 57, 0.35)"
                : banner.kind === "ok"
                  ? "rgba(20, 83, 45, 0.35)"
                  : "rgba(14, 116, 144, 0.25)",
            borderBottom: `1px solid ${
              banner.kind === "error"
                ? "rgba(244, 63, 94, 0.5)"
                : banner.kind === "ok"
                  ? "rgba(74, 222, 128, 0.45)"
                  : "rgba(56, 189, 248, 0.4)"
            }`,
            color: "#f8fafc",
            flexShrink: 0,
          }}
        >
          <span>{banner.text}</span>
          <button
            type="button"
            onClick={() => setBanner(null)}
            style={{ background: "none", border: "none", color: "#cbd5e1", cursor: "pointer", fontSize: 12 }}
          >
            ✕
          </button>
        </div>
      )}

      {/* =================================================================== */}
      {/* MAIN 3-PANE WORKSPACE                                               */}
      {/* =================================================================== */}
      <div className={`csb-workspace ${leftOpen ? "" : "left-collapsed"}`}>
        {/* LEFT PANE: Saved Custom Stages & Presets */}
        <aside className="sf-panel scroll-col" style={{ padding: leftOpen ? "8px 9px" : "6px 4px" }}>
          <div className="panel-heading" style={{ marginBottom: 6, paddingBottom: 5 }}>
            {leftOpen && <h3 className="panel-title" style={{ fontSize: 12.5 }}>커스텀 목록</h3>}
            <button
              type="button"
              className="sidebar-toggle-btn"
              onClick={() => setLeftOpen((v) => !v)}
              title={leftOpen ? "목록 접기" : "목록 펼치기"}
            >
              {leftOpen ? "◀" : "▶"}
            </button>
          </div>

          {leftOpen && (
            <div className="scroll-list" style={{ gap: 8 }}>
              <button type="button" className="sf-btn sm primary" onClick={handleNewBlank}>
                + 새 빈 스테이지
              </button>

              {/* Saved Custom Stages */}
              <div>
                <div style={{ fontSize: 10.5, fontFamily: "var(--font-mono)", color: "var(--gold-primary)", marginBottom: 4 }}>
                  SAVED ({savedStages.length})
                </div>
                {savedStages.length === 0 ? (
                  <div style={{ fontSize: 11, color: "var(--text-dim)", padding: "6px 4px", border: "1px dashed rgba(255,255,255,0.1)" }}>
                    저장된 커스텀 스테이지가 없습니다. 편집 후 [저장]을 누르면 gitignore된 <code>custom_stages/</code>에 저장됩니다.
                  </div>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                    {savedStages.map((st) => (
                      <div
                        key={st.stage_id}
                        className={`csb-card ${draft.stageId === st.stage_id ? "active" : ""}`}
                        style={{ cursor: "pointer", padding: "6px 7px" }}
                        onClick={() => handleLoadSaved(st.stage_id)}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                          <span style={{ fontFamily: "var(--font-mono)", fontWeight: 800, fontSize: 11, color: "var(--gold-light)" }}>
                            {st.code}
                          </span>
                          <button
                            type="button"
                            className="sf-btn sm danger"
                            style={{ padding: "1px 5px", fontSize: 10 }}
                            onClick={(e) => handleDeleteSaved(st.stage_id, e)}
                            title="삭제"
                          >
                            ✕
                          </button>
                        </div>
                        <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {st.name}
                        </div>
                        <div style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 10, color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
                          <span>{st.rows}×{st.cols}</span>
                          <span>경로 {st.route_count}</span>
                          <span>적 {st.total_enemies}</span>
                        </div>
                        {/* Mini-grid preview */}
                        {st.mini_grid.length > 0 && (
                          <div
                            style={{
                              display: "grid",
                              gridTemplateColumns: `repeat(${st.mini_grid[0].length}, 6px)`,
                              gap: 1,
                              marginTop: 2,
                              width: "fit-content",
                              background: "#07090d",
                              padding: 2,
                            }}
                          >
                            {st.mini_grid.flatMap((line, ri) =>
                              line.split("").map((ch, ci) => (
                                <span
                                  key={`${ri}-${ci}`}
                                  style={{
                                    width: 6,
                                    height: 6,
                                    background: MINI_TILE_COLOR[ch] || "#1e232a",
                                    display: "block",
                                  }}
                                />
                              ))
                            )}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Benchmark Presets */}
              <div>
                <div style={{ fontSize: 10.5, fontFamily: "var(--font-mono)", color: "var(--prts-cyan)", marginBottom: 4 }}>
                  BENCHMARK PRESETS
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                  {presets.map((pr) => (
                    <div
                      key={pr.preset_id}
                      className="csb-card"
                      style={{ cursor: "pointer", borderLeftColor: "#38bdf8", padding: "6px 7px" }}
                      onClick={() => handleApplyPreset(pr)}
                      title={pr.description}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "#7dd3fc", fontWeight: 700 }}>
                          {pr.code}
                        </span>
                        <span className="csb-tag cyan">템플릿</span>
                      </div>
                      <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-primary)" }}>{pr.name}</div>
                      <div style={{ fontSize: 10, color: "var(--text-muted)", lineHeight: 1.35 }}>{pr.description}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </aside>

        {/* CENTER PANE: Grid Editor + Bottom Tile Palette  OR  TacticalMapCanvas Sim */}
        <section className="csb-center">
          {mode === "edit" ? (
            <>
              {/* Editor Canvas Toolbar */}
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  padding: "6px 10px",
                  background: "#101219",
                  borderBottom: "1px solid rgba(255,255,255,0.08)",
                  fontSize: 11,
                }}
              >
                <div style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <button
                    type="button"
                    className={`sf-btn sm ${cursorTool === "paint" ? "primary" : ""}`}
                    onClick={() => setCursorTool("paint")}
                  >
                    🖌 타일 배치 모드
                  </button>
                  <button
                    type="button"
                    className={`sf-btn sm ${cursorTool === "route" ? "primary" : ""}`}
                    onClick={() => {
                      setCursorTool("route");
                      setRightTab("routes");
                    }}
                  >
                    🧭 경로 찍기 모드 (R{activeRouteIdx + 1})
                  </button>
                </div>

                <div style={{ display: "inline-flex", alignItems: "center", gap: 8, color: "var(--text-muted)" }}>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                    <input type="checkbox" checked={showRoutesOverlay} onChange={(e) => setShowRoutesOverlay(e.target.checked)} />
                    경로 표시
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                    <input type="checkbox" checked={showCoords} onChange={(e) => setShowCoords(e.target.checked)} />
                    좌표
                  </label>
                  <span style={{ fontFamily: "var(--font-mono)", color: "var(--gold-light)", minWidth: 96, textAlign: "right" }}>
                    {hoverRC ? `(${hoverRC[1]}, ${hoverRC[0]})` : `${draft.rows}×${draft.cols} · 적 ${totalSpawnCount}`}
                  </span>
                </div>
              </div>

              {/* Interactive 2D Tile & Route Grid */}
              <div
                className="csb-canvas-stage"
                onContextMenu={(e) => {
                  if (cursorTool === "route") e.preventDefault();
                }}
              >
                <div className="csb-grid-wrap">
                  <div
                    className="csb-grid"
                    style={{
                      gridTemplateColumns: `repeat(${draft.cols}, ${cellPx}px)`,
                      gridTemplateRows: `repeat(${draft.rows}, ${cellPx}px)`,
                    }}
                  >
                    {draft.grid.map((rowArr, r) =>
                      rowArr.map((cell, c) => {
                        const vis = visualForTile(cell, paletteBySig);
                        const isHigh = cell.heightType === "HIGHLAND";
                        const isHole = cell.tileKey === "tile_hole";
                        return (
                          <div
                            key={`${r}-${c}`}
                            className="csb-cell"
                            style={{
                              width: cellPx,
                              height: cellPx,
                              background: vis.bg,
                              color: vis.textColor,
                              boxShadow: isHigh
                                ? "inset 0 2px 0 rgba(255,255,255,0.35), inset 0 -3px 0 rgba(0,0,0,0.45)"
                                : isHole
                                  ? "inset 0 0 0 2px #d97706"
                                  : "none",
                            }}
                            onMouseDown={(e) => handleCellMouseDown(r, c, e)}
                            onMouseEnter={() => handleCellMouseEnter(r, c)}
                            title={`(${c}, ${r}) ${vis.label} [${cell.tileKey} / ${cell.buildableType}]`}
                          >
                            {showCoords && (
                              <span
                                className="csb-cell-coord"
                                style={{ color: vis.textColor === "#0f172a" ? "rgba(15,23,42,0.55)" : "rgba(255,255,255,0.5)" }}
                              >
                                {c},{r}
                              </span>
                            )}
                            <span
                              className="csb-cell-short"
                              style={{
                                textShadow:
                                  vis.textColor === "#0f172a" ? "none" : "0 1px 2px rgba(0,0,0,0.85)",
                              }}
                            >
                              {vis.short}
                            </span>
                            {cell.buildableType !== "NONE" && (
                              <span
                                className="csb-cell-badge"
                                style={{ color: vis.accent }}
                              >
                                {cell.buildableType === "MELEE" ? "근" : cell.buildableType === "RANGED" ? "원" : "겸"}
                              </span>
                            )}
                          </div>
                        );
                      })
                    )}
                  </div>

                  {/* Live SVG Route Overlay */}
                  {showRoutesOverlay && draft.routes.length > 0 && (
                    <svg
                      width={draft.cols * (cellPx + 2) + 2}
                      height={draft.rows * (cellPx + 2) + 2}
                      style={{
                        position: "absolute",
                        inset: 0,
                        pointerEvents: "none",
                        zIndex: 6,
                      }}
                    >
                      <defs>
                        {ROUTE_COLORS.map((colHex, idx) => (
                          <marker
                            key={idx}
                            id={`csb-arrow-${idx}`}
                            markerWidth="7"
                            markerHeight="7"
                            refX="5"
                            refY="3.5"
                            orient="auto"
                          >
                            <polygon points="0 0, 7 3.5, 0 7" fill={colHex} />
                          </marker>
                        ))}
                      </defs>
                      {draft.routes.map((rt, rIdx) => {
                        const color = ROUTE_COLORS[rIdx % ROUTE_COLORS.length];
                        const isActive = rIdx === activeRouteIdx;
                        const ptCenter = (p: DraftWaypoint): [number, number] => [
                          2 + p.col * (cellPx + 2) + cellPx / 2,
                          2 + p.row * (cellPx + 2) + cellPx / 2,
                        ];
                        const polyPoints = rt.points
                          .map((p) => ptCenter(p).join(","))
                          .join(" ");
                        return (
                          <g key={rt.id} opacity={isActive ? 1 : 0.45}>
                            {rt.points.length >= 2 && (
                              <polyline
                                points={polyPoints}
                                fill="none"
                                stroke={color}
                                strokeWidth={isActive ? 3.2 : 2}
                                strokeDasharray={rt.motionMode === "FLY" ? "6 4" : undefined}
                                markerEnd={`url(#csb-arrow-${rIdx % ROUTE_COLORS.length})`}
                              />
                            )}
                            {rt.points.map((p, pIdx) => {
                              const [cx, cy] = ptCenter(p);
                              const lbl =
                                pIdx === 0
                                  ? `S${rIdx + 1}`
                                  : pIdx === rt.points.length - 1
                                    ? `E${rIdx + 1}`
                                    : `${pIdx}`;
                              return (
                                <g key={pIdx}>
                                  <circle
                                    cx={cx}
                                    cy={cy}
                                    r={isActive ? 9 : 7}
                                    fill="#090b10"
                                    stroke={color}
                                    strokeWidth={2}
                                  />
                                  <text
                                    x={cx}
                                    y={cy + 3.2}
                                    textAnchor="middle"
                                    fontSize={8.5}
                                    fontWeight={800}
                                    fontFamily="var(--font-mono)"
                                    fill={color}
                                  >
                                    {lbl}
                                  </text>
                                  {p.waitSec > 0 && (
                                    <text
                                      x={cx}
                                      y={cy - 11}
                                      textAnchor="middle"
                                      fontSize={9}
                                      fontWeight={700}
                                      fill="#fde047"
                                      stroke="#090b10"
                                      strokeWidth={2.5}
                                      paintOrder="stroke"
                                    >
                                      ⏱{p.waitSec}s
                                    </text>
                                  )}
                                </g>
                              );
                            })}
                          </g>
                        );
                      })}
                    </svg>
                  )}
                </div>
              </div>

              {/* BOTTOM TILE PALETTE BAR (Requested Feature!) */}
              <div className="csb-bottom-palette">
                <div className="csb-palette-header">
                  <div className="csb-palette-cats">
                    {[
                      { id: "all", label: "전체 타일" },
                      { id: "basic", label: "기본 지형" },
                      { id: "special", label: "출현·방어·지형" },
                      { id: "yinyang", label: "명·회 (음양)" },
                      { id: "gimmick", label: "버프·기믹" },
                    ].map((cat) => (
                      <button
                        key={cat.id}
                        type="button"
                        className={`csb-cat-btn ${paletteCategory === cat.id ? "active" : ""}`}
                        onClick={() => setPaletteCategory(cat.id)}
                      >
                        {cat.label}
                      </button>
                    ))}
                  </div>
                  <div style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                    {cursorTool === "route"
                      ? "🧭 경로 찍기 활성 — 그리드 클릭으로 경유지 추가 · 우클릭으로 되돌리기"
                      : `🖌 선택 타일: ${paletteById.get(activePaletteId)?.label || activePaletteId} (클릭/드래그 배치)`}
                  </div>
                </div>

                <div className="csb-palette-strip">
                  {filteredPalette.map((item) => {
                    const isSelected = cursorTool === "paint" && activePaletteId === item.palette_id;
                    const isLight =
                      item.palette_id === "tile_wall" ||
                      item.palette_id === "tile_yinyang_road_0" ||
                      item.palette_id === "tile_yinyang_wall_0";
                    return (
                      <button
                        key={item.palette_id}
                        type="button"
                        className={`csb-tile-btn ${isSelected ? "active" : ""}`}
                        onClick={() => {
                          setActivePaletteId(item.palette_id);
                          setCursorTool("paint");
                        }}
                        title={`${item.label} — ${item.description}`}
                      >
                        <div
                          className="csb-tile-swatch"
                          style={{
                            background: item.color,
                            color: isLight ? "#0f172a" : "#ffffff",
                            borderColor: item.accent,
                          }}
                        >
                          {item.short}
                        </div>
                        <span className="csb-tile-label">{item.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </>
          ) : (
            /* =============================================================== */
            /* BENCHMARK SIMULATION MODE CENTER                                */
            /* =============================================================== */
            <>
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  padding: "6px 10px",
                  background: "#101219",
                  borderBottom: "1px solid rgba(255,255,255,0.08)",
                  fontSize: 11,
                }}
              >
                <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <button
                    type="button"
                    className={`sf-btn sm ${isometric3D ? "primary" : ""}`}
                    onClick={() => setIsometric3D((v) => !v)}
                  >
                    {isometric3D ? "3D 아이소메트릭" : "2D 탑다운"}
                  </button>
                  <select
                    className="sf-select"
                    style={{ padding: "3px 6px", fontSize: 11 }}
                    value={rangeMode}
                    onChange={(e) => setRangeMode(e.target.value as RangeDisplayMode)}
                  >
                    <option value="smart">사거리: 스마트</option>
                    <option value="all">사거리: 전체</option>
                    <option value="skill">사거리: 스킬</option>
                    <option value="none">사거리: 숨김</option>
                  </select>
                  <span style={{ color: "var(--text-muted)" }}>배치 방향:</span>
                  {DIR_LABELS.map((lbl, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`sf-btn sm ${placeDir === idx ? "primary" : ""}`}
                      style={{ padding: "3px 7px" }}
                      onClick={() => setPlaceDir(idx)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="sf-btn sm"
                  onClick={refreshPreviewForSim}
                  disabled={loadingPreview}
                >
                  {loadingPreview ? "파싱 중..." : "↻ 맵 동기화"}
                </button>
              </div>

              <div style={{ flex: 1, minHeight: 0, position: "relative", overflow: "hidden" }}>
                {previewDetail ? (
                  <TacticalMapCanvas
                    stage={previewDetail}
                    highlightCells={[]}
                    placements={placements}
                    selectedTile={selectedTile ? [selectedTile.row, selectedTile.col] : null}
                    tileCommentCounts={{}}
                    showDanger={false}
                    showRoutes={true}
                    showCoords={showCoords}
                    rangeMode={rangeMode}
                    isometric3D={isometric3D}
                    simFrame={currentSimFrame}
                    simFrames={simResult?.frames || null}
                    simPlaying={simPlaying}
                    simSpeed={simSpeed}
                    simFrameIdx={simFrameIdx}
                    onSimTimeTick={(idx) => setSimFrameIdx(idx)}
                    onSimPlaybackEnd={() => setSimPlaying(false)}
                    manualPlaceActive={squad.length > 0}
                    onSelectTile={handlePlaceOnSimTile}
                    onRotatePlacement={handleRotatePlacement}
                    onRetreatPlacement={handleRetreatPlacement}
                  />
                ) : (
                  <div className="empty-state-box" style={{ height: "100%" }}>
                    <div className="empty-state-title">커스텀 스테이지 파싱 중...</div>
                  </div>
                )}
              </div>

              {/* Simulation Playback Bar */}
              <div className="csb-bottom-palette" style={{ padding: "7px 12px" }}>
                {simResult && simResult.frames.length > 0 ? (
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className="sf-btn sm primary"
                      onClick={() => {
                        if (simFrameIdx >= simResult.frames.length - 1) setSimFrameIdx(0);
                        setSimPlaying((v) => !v);
                      }}
                    >
                      {simPlaying ? "⏸ 일시정지" : "▶ 재생"}
                    </button>
                    <button
                      type="button"
                      className="sf-btn sm"
                      onClick={() => {
                        setSimPlaying(false);
                        setSimFrameIdx(0);
                      }}
                    >
                      ⏮
                    </button>
                    {[0.5, 1, 2, 4].map((spd) => (
                      <button
                        key={spd}
                        type="button"
                        className={`csb-cat-btn ${simSpeed === spd ? "active" : ""}`}
                        onClick={() => setSimSpeed(spd)}
                      >
                        {spd}x
                      </button>
                    ))}
                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, simResult.frames.length - 1)}
                      value={simFrameIdx}
                      onChange={(e) => {
                        setSimPlaying(false);
                        setSimFrameIdx(Number(e.target.value));
                      }}
                      style={{ flex: 1, minWidth: 120 }}
                    />
                    {currentSimFrame && (
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--gold-light)" }}>
                        t={currentSimFrame.time_sec.toFixed(1)}s · DP {Math.floor(currentSimFrame.dp)} · LP{" "}
                        {currentSimFrame.life_points} · 격파 {currentSimFrame.killed}/{currentSimFrame.total_enemies}
                      </span>
                    )}
                  </div>
                ) : (
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    오른쪽 패널에서 오퍼레이터를 배치(선택 사항 — 무배치 관전도 가능!)하고 <b>[벤치마크 시뮬레이션 실행]</b>을 누르세요.
                  </div>
                )}
              </div>
            </>
          )}
        </section>

        {/* =================================================================== */}
        {/* RIGHT INSPECTOR PANEL                                               */}
        {/* =================================================================== */}
        <aside className="sf-panel scroll-col" style={{ padding: "8px 10px" }}>
          {mode === "edit" ? (
            <>
              <div style={{ display: "flex", gap: 4, marginBottom: 8 }}>
                {[
                  { id: "routes" as const, label: `경로 (${draft.routes.length})` },
                  { id: "enemies" as const, label: `적 도감 (${draft.enemyRefs.length})` },
                  { id: "waves" as const, label: `웨이브 (${totalSpawnCount})` },
                ].map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    className={`sf-btn sm ${rightTab === t.id ? "primary" : ""}`}
                    style={{ flex: 1 }}
                    onClick={() => setRightTab(t.id)}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {/* ---------------- ROUTE EDITOR TAB ---------------- */}
              {rightTab === "routes" && (
                <div className="scroll-list" style={{ gap: 8 }}>
                  <div style={{ display: "flex", gap: 5 }}>
                    <button
                      type="button"
                      className="sf-btn sm success"
                      style={{ flex: 1 }}
                      onClick={() => {
                        setDraft((prev) => ({
                          ...prev,
                          routes: [
                            ...prev.routes,
                            { id: nextUid("rt"), motionMode: "WALK", allowDiagonalMove: true, points: [] },
                          ],
                        }));
                        setActiveRouteIdx(draft.routes.length);
                        setCursorTool("route");
                        setDirty(true);
                      }}
                    >
                      + 지상 경로 추가
                    </button>
                    <button
                      type="button"
                      className="sf-btn sm"
                      style={{ flex: 1 }}
                      onClick={() => {
                        setDraft((prev) => ({
                          ...prev,
                          routes: [
                            ...prev.routes,
                            { id: nextUid("rt"), motionMode: "FLY", allowDiagonalMove: true, points: [] },
                          ],
                        }));
                        setActiveRouteIdx(draft.routes.length);
                        setCursorTool("route");
                        setDirty(true);
                      }}
                    >
                      + 비행 경로 추가
                    </button>
                  </div>

                  {/* Route List */}
                  <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                    {draft.routes.map((rt, idx) => {
                      const colHex = ROUTE_COLORS[idx % ROUTE_COLORS.length];
                      const active = idx === activeRouteIdx;
                      return (
                        <div
                          key={rt.id}
                          className={`csb-card ${active ? "active" : ""}`}
                          style={{ borderLeftColor: colHex, cursor: "pointer" }}
                          onClick={() => setActiveRouteIdx(idx)}
                        >
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 5 }}>
                            <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                              <span style={{ fontFamily: "var(--font-mono)", fontWeight: 800, color: colHex }}>
                                Route #{idx + 1}
                              </span>
                              <span className={`csb-tag ${rt.motionMode === "FLY" ? "purple" : "cyan"}`}>
                                {rt.motionMode}
                              </span>
                              <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                                {rt.points.length}개 지점
                              </span>
                            </div>
                            <button
                              type="button"
                              className="sf-btn sm danger"
                              style={{ padding: "1px 6px", fontSize: 10 }}
                              onClick={(e) => {
                                e.stopPropagation();
                                setDraft((prev) => ({
                                  ...prev,
                                  routes: prev.routes.filter((_, i) => i !== idx),
                                }));
                                setActiveRouteIdx((prevIdx) => Math.max(0, Math.min(prevIdx, draft.routes.length - 2)));
                                setDirty(true);
                              }}
                            >
                              삭제
                            </button>
                          </div>
                          {rt.points.length >= 2 && (
                            <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-muted)" }}>
                              ({rt.points[0].col},{rt.points[0].row}) → ... → ({rt.points[rt.points.length - 1].col},
                              {rt.points[rt.points.length - 1].row})
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {/* Active Route Detail Editor */}
                  {activeRoute && (
                    <div className="csb-card" style={{ borderLeftColor: ROUTE_COLORS[activeRouteIdx % ROUTE_COLORS.length] }}>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                        <b style={{ fontSize: 12 }}>Route #{activeRouteIdx + 1} 상세 편집</b>
                        <button
                          type="button"
                          className={`sf-btn sm ${cursorTool === "route" ? "primary" : ""}`}
                          onClick={() => setCursorTool((t) => (t === "route" ? "paint" : "route"))}
                        >
                          {cursorTool === "route" ? "🧭 찍는 중..." : "🧭 그리드에서 찍기"}
                        </button>
                      </div>

                      <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                        <select
                          className="sf-select"
                          style={{ padding: "3px 6px", fontSize: 11 }}
                          value={activeRoute.motionMode}
                          onChange={(e) => {
                            const mm = e.target.value === "FLY" ? "FLY" : "WALK";
                            setDraft((prev) => ({
                              ...prev,
                              routes: prev.routes.map((r, i) => (i === activeRouteIdx ? { ...r, motionMode: mm } : r)),
                            }));
                            setDirty(true);
                          }}
                        >
                          <option value="WALK">WALK (지상 길찾기)</option>
                          <option value="FLY">FLY (직선 비행)</option>
                        </select>
                        <label style={{ fontSize: 11, display: "inline-flex", alignItems: "center", gap: 4 }}>
                          <input
                            type="checkbox"
                            checked={activeRoute.allowDiagonalMove}
                            onChange={(e) => {
                              const diag = e.target.checked;
                              setDraft((prev) => ({
                                ...prev,
                                routes: prev.routes.map((r, i) =>
                                  i === activeRouteIdx ? { ...r, allowDiagonalMove: diag } : r
                                ),
                              }));
                              setDirty(true);
                            }}
                          />
                          대각선 이동
                        </label>
                      </div>

                      <div style={{ display: "flex", gap: 5 }}>
                        <button
                          type="button"
                          className="sf-btn sm"
                          onClick={() => {
                            setDraft((prev) => ({
                              ...prev,
                              routes: prev.routes.map((r, i) =>
                                i === activeRouteIdx ? { ...r, points: [...r.points].reverse() } : r
                              ),
                            }));
                            setDirty(true);
                          }}
                        >
                          ⇄ 역방향
                        </button>
                        <button
                          type="button"
                          className="sf-btn sm danger"
                          onClick={() => {
                            setDraft((prev) => ({
                              ...prev,
                              routes: prev.routes.map((r, i) => (i === activeRouteIdx ? { ...r, points: [] } : r)),
                            }));
                            setDirty(true);
                          }}
                        >
                          경유지 비우기
                        </button>
                      </div>

                      {/* Waypoints List */}
                      <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 4 }}>
                        {activeRoute.points.length === 0 ? (
                          <div style={{ fontSize: 11, color: "var(--text-dim)" }}>
                            [그리드에서 찍기]를 켠 뒤 맵 타일을 순서대로 클릭하여 시작점 → 경유지 → 도착점을 지정하세요.
                          </div>
                        ) : (
                          activeRoute.points.map((pt, pIdx) => {
                            const role =
                              pIdx === 0
                                ? "시작"
                                : pIdx === activeRoute.points.length - 1
                                  ? "도착"
                                  : `경유${pIdx}`;
                            return (
                              <div
                                key={pIdx}
                                style={{
                                  display: "flex",
                                  alignItems: "center",
                                  gap: 5,
                                  padding: "3px 5px",
                                  background: "#0d0f15",
                                  border: "1px solid rgba(255,255,255,0.08)",
                                  fontSize: 11,
                                }}
                              >
                                <span className="csb-tag gold" style={{ minWidth: 36, textAlign: "center" }}>
                                  {role}
                                </span>
                                <span style={{ fontFamily: "var(--font-mono)", color: "var(--text-primary)" }}>
                                  ({pt.col}, {pt.row})
                                </span>
                                {pIdx > 0 && pIdx < activeRoute.points.length - 1 && (
                                  <label style={{ marginLeft: "auto", display: "inline-flex", alignItems: "center", gap: 3, fontSize: 10, color: "var(--text-muted)" }}>
                                    대기
                                    <input
                                      type="number"
                                      min={0}
                                      step={0.5}
                                      className="sf-input"
                                      style={{ width: 46, padding: "2px 4px", fontSize: 10.5, fontFamily: "var(--font-mono)" }}
                                      value={pt.waitSec}
                                      onChange={(e) => {
                                        const w = Math.max(0, Number(e.target.value) || 0);
                                        setDraft((prev) => ({
                                          ...prev,
                                          routes: prev.routes.map((r, ri) =>
                                            ri === activeRouteIdx
                                              ? {
                                                  ...r,
                                                  points: r.points.map((wp, wi) =>
                                                    wi === pIdx ? { ...wp, waitSec: w } : wp
                                                  ),
                                                }
                                              : r
                                          ),
                                        }));
                                        setDirty(true);
                                      }}
                                    />
                                    s
                                  </label>
                                )}
                                <button
                                  type="button"
                                  onClick={() => {
                                    setDraft((prev) => ({
                                      ...prev,
                                      routes: prev.routes.map((r, ri) =>
                                        ri === activeRouteIdx
                                          ? { ...r, points: r.points.filter((_, wi) => wi !== pIdx) }
                                          : r
                                      ),
                                    }));
                                    setDirty(true);
                                  }}
                                  style={{
                                    marginLeft: pIdx > 0 && pIdx < activeRoute.points.length - 1 ? 0 : "auto",
                                    background: "none",
                                    border: "none",
                                    color: "#fda4af",
                                    cursor: "pointer",
                                  }}
                                >
                                  ✕
                                </button>
                              </div>
                            );
                          })
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* ---------------- ENEMY CATALOG & REFS TAB ---------------- */}
              {rightTab === "enemies" && (
                <div className="scroll-list" style={{ gap: 8 }}>
                  {/* Registered Stage Enemies */}
                  <div>
                    <div style={{ fontSize: 10.5, fontFamily: "var(--font-mono)", color: "var(--gold-primary)", marginBottom: 4 }}>
                      스테이지 등록 적 ({draft.enemyRefs.length}) — 스탯/음양 오버라이드
                    </div>
                    {draft.enemyRefs.length === 0 ? (
                      <div style={{ fontSize: 11, color: "var(--text-dim)" }}>아래 도감에서 적을 추가하세요.</div>
                    ) : (
                      <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                        {draft.enemyRefs.map((ref) => {
                          const isExp = expandedRefId === ref.id;
                          const labelName = ref.displayName || enemyNameMap[ref.id] || ref.id;
                          return (
                            <div key={ref.id} className="csb-card" style={{ padding: "6px 7px" }}>
                              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 5 }}>
                                <div style={{ minWidth: 0 }}>
                                  <div style={{ fontWeight: 700, fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                                    {labelName}
                                  </div>
                                  <div style={{ fontFamily: "var(--font-mono)", fontSize: 9.5, color: "var(--text-muted)" }}>
                                    {ref.id} · Lv.{ref.level}
                                  </div>
                                </div>
                                <div style={{ display: "inline-flex", gap: 4 }}>
                                  <button
                                    type="button"
                                    className="sf-btn sm"
                                    style={{ padding: "2px 6px", fontSize: 10 }}
                                    onClick={() => setExpandedRefId(isExp ? null : ref.id)}
                                  >
                                    {isExp ? "접기" : "⚙ 스탯"}
                                  </button>
                                  <button
                                    type="button"
                                    className="sf-btn sm danger"
                                    style={{ padding: "2px 6px", fontSize: 10 }}
                                    onClick={() => handleRemoveEnemyRef(ref.id)}
                                  >
                                    ✕
                                  </button>
                                </div>
                              </div>

                              {isExp && (
                                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5, marginTop: 5, paddingTop: 5, borderTop: "1px solid rgba(255,255,255,0.08)" }}>
                                  <label style={{ fontSize: 10, color: "var(--text-muted)" }}>
                                    DB 레벨
                                    <input
                                      type="number"
                                      min={0}
                                      max={5}
                                      className="sf-input"
                                      style={{ width: "100%", padding: "2px 5px", marginTop: 2 }}
                                      value={ref.level}
                                      onChange={(e) =>
                                        handleUpdateEnemyRef(ref.id, (r) => ({
                                          ...r,
                                          level: Math.max(0, Number(e.target.value) || 0),
                                        }))
                                      }
                                    />
                                  </label>
                                  <label style={{ fontSize: 10, color: "var(--text-muted)" }}>
                                    명·회 (YinYang)
                                    <select
                                      className="sf-select"
                                      style={{ width: "100%", padding: "2px 4px", marginTop: 2, fontSize: 10.5 }}
                                      value={readYinYangOverride(ref.rawOverwrittenData)}
                                      onChange={(e) =>
                                        handleUpdateEnemyRef(ref.id, (r) => ({
                                          ...r,
                                          rawOverwrittenData: writeYinYangOverride(
                                            r.rawOverwrittenData,
                                            e.target.value as "" | "0" | "1"
                                          ),
                                        }))
                                      }
                                    >
                                      <option value="">기본값</option>
                                      <option value="0">명(明, 0)</option>
                                      <option value="1">회(晦, 1)</option>
                                    </select>
                                  </label>
                                  {[
                                    { key: "maxHp", label: "HP 오버라이드" },
                                    { key: "atk", label: "ATK 오버라이드" },
                                    { key: "def", label: "DEF 오버라이드" },
                                    { key: "magicResistance", label: "RES 오버라이드" },
                                    { key: "moveSpeed", label: "이속 오버라이드" },
                                  ].map((f) => (
                                    <label key={f.key} style={{ fontSize: 10, color: "var(--text-muted)" }}>
                                      {f.label}
                                      <input
                                        type="text"
                                        className="sf-input"
                                        style={{ width: "100%", padding: "2px 5px", marginTop: 2, fontFamily: "var(--font-mono)" }}
                                        placeholder="DB 기본값"
                                        value={readAttrOverride(ref.rawOverwrittenData, f.key)}
                                        onChange={(e) =>
                                          handleUpdateEnemyRef(ref.id, (r) => ({
                                            ...r,
                                            rawOverwrittenData: writeAttrOverride(
                                              r.rawOverwrittenData,
                                              f.key,
                                              e.target.value
                                            ),
                                          }))
                                        }
                                      />
                                    </label>
                                  ))}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Searchable Official Enemy Catalog */}
                  <div style={{ borderTop: "1px solid rgba(255,255,255,0.1)", paddingTop: 7 }}>
                    <div style={{ fontSize: 10.5, fontFamily: "var(--font-mono)", color: "var(--prts-cyan)", marginBottom: 4 }}>
                      공식 적 도감 검색 ({enemyCatalogTotal.toLocaleString()}종)
                    </div>
                    <input
                      className="sf-input"
                      style={{ width: "100%", marginBottom: 5 }}
                      value={enemyQuery}
                      onChange={(e) => setEnemyQuery(e.target.value)}
                      placeholder="적 이름 또는 ID 검색 (예: 량, dybgzd, 패트리어트, 원석충)"
                    />
                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4, marginBottom: 6 }}>
                      <select
                        className="sf-select"
                        style={{ padding: "3px 4px", fontSize: 10.5 }}
                        value={enemyMotion}
                        onChange={(e) => setEnemyMotion(e.target.value)}
                      >
                        <option value="ALL">이동: 전체</option>
                        <option value="WALK">지상</option>
                        <option value="FLY">공중</option>
                      </select>
                      <select
                        className="sf-select"
                        style={{ padding: "3px 4px", fontSize: 10.5 }}
                        value={enemyLevelType}
                        onChange={(e) => setEnemyLevelType(e.target.value)}
                      >
                        <option value="ALL">등급: 전체</option>
                        <option value="BOSS">보스</option>
                        <option value="ELITE">엘리트</option>
                        <option value="NORMAL">일반</option>
                      </select>
                      <select
                        className="sf-select"
                        style={{ padding: "3px 4px", fontSize: 10.5 }}
                        value={enemyGimmick}
                        onChange={(e) => setEnemyGimmick(e.target.value)}
                      >
                        <option value="ALL">기믹: 전체</option>
                        <option value="BOOM_AURA">BoomAura</option>
                        <option value="HIT_COUNT">횟수제HP</option>
                        <option value="STEALTH">은신</option>
                        <option value="ARTS">마법</option>
                        <option value="ELEMENTAL">원소</option>
                        <option value="REVIVE">부활</option>
                      </select>
                    </div>

                    {enemyLoading && <div style={{ fontSize: 11, color: "var(--text-muted)" }}>검색 중...</div>}
                    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                      {enemyCatalog.map((item) => {
                        const already = draft.enemyRefs.some((r) => r.id === item.enemy_id);
                        return (
                          <div key={item.enemy_id} className="csb-card" style={{ padding: "6px 7px" }}>
                            <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
                              <img
                                src={api.assetUrl(`/api/enemy-icon/${encodeURIComponent(item.enemy_id)}`) || ""}
                                alt=""
                                style={{
                                  width: 30,
                                  height: 30,
                                  objectFit: "cover",
                                  background: "#0b0d12",
                                  border: "1px solid rgba(255,255,255,0.16)",
                                  flexShrink: 0,
                                }}
                                onError={(e) => {
                                  (e.currentTarget as HTMLImageElement).style.display = "none";
                                }}
                              />
                              <div style={{ flex: 1, minWidth: 0 }}>
                                <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                                  <span style={{ fontWeight: 700, fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                                    {item.name}
                                  </span>
                                  <span
                                    className={`csb-tag ${
                                      item.level_type === "BOSS"
                                        ? "danger"
                                        : item.level_type === "ELITE"
                                          ? "gold"
                                          : ""
                                    }`}
                                  >
                                    {item.level_type}
                                  </span>
                                </div>
                                <div style={{ fontFamily: "var(--font-mono)", fontSize: 9.5, color: "var(--text-dim)" }}>
                                  {item.enemy_id}
                                </div>
                              </div>
                              <button
                                type="button"
                                className={`sf-btn sm ${already ? "" : "success"}`}
                                style={{ padding: "3px 7px", fontSize: 10.5 }}
                                onClick={() => handleAddEnemyToStage(item)}
                              >
                                {already ? "등록됨" : "+ 추가"}
                              </button>
                            </div>
                            <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-muted)" }}>
                              HP {item.max_hp.toLocaleString()} · ATK {item.atk} · DEF {item.defense} · RES {item.magic_resistance} · SPD {item.move_speed}
                            </div>
                            {item.gimmick_tags.length > 0 && (
                              <div style={{ display: "flex", flexWrap: "wrap", gap: 3 }}>
                                {item.gimmick_tags.map((tg) => (
                                  <span key={tg} className="csb-tag purple">
                                    {tg}
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}

              {/* ---------------- WAVES / SPAWN SCHEDULE TAB ---------------- */}
              {rightTab === "waves" && (
                <div className="scroll-list" style={{ gap: 8 }}>
                  <button
                    type="button"
                    className="sf-btn sm success"
                    disabled={draft.enemyRefs.length === 0}
                    onClick={() => {
                      const defaultEnemy = draft.enemyRefs[0]?.id;
                      if (!defaultEnemy) return;
                      setDraft((prev) => ({
                        ...prev,
                        spawns: [
                          ...prev.spawns,
                          {
                            uid: nextUid("sp"),
                            enemyKey: defaultEnemy,
                            routeIndex: Math.max(0, Math.min(prev.routes.length - 1, activeRouteIdx)),
                            count: 1,
                            preDelay: 2.0,
                            interval: 2.0,
                          },
                        ],
                      }));
                      setDirty(true);
                    }}
                  >
                    + 출현 웨이브 항목 추가
                  </button>

                  {draft.enemyRefs.length === 0 && (
                    <div style={{ fontSize: 11, color: "#fda4af" }}>
                      먼저 [적 도감] 탭에서 스테이지에 사용할 적을 1종 이상 추가하세요.
                    </div>
                  )}

                  {draft.spawns.map((sp, idx) => (
                    <div key={sp.uid} className="csb-card">
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 5 }}>
                        <span style={{ fontFamily: "var(--font-mono)", fontSize: 10.5, color: "var(--gold-primary)", fontWeight: 700 }}>
                          SPAWN #{idx + 1}
                        </span>
                        <button
                          type="button"
                          className="sf-btn sm danger"
                          style={{ padding: "1px 6px", fontSize: 10 }}
                          onClick={() => {
                            setDraft((prev) => ({
                              ...prev,
                              spawns: prev.spawns.filter((x) => x.uid !== sp.uid),
                            }));
                            setDirty(true);
                          }}
                        >
                          삭제
                        </button>
                      </div>

                      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
                        <label style={{ fontSize: 10, color: "var(--text-muted)", gridColumn: "1 / span 2" }}>
                          출현 적
                          <select
                            className="sf-select"
                            style={{ width: "100%", padding: "3px 5px", marginTop: 2, fontSize: 11 }}
                            value={sp.enemyKey}
                            onChange={(e) => {
                              const k = e.target.value;
                              setDraft((prev) => ({
                                ...prev,
                                spawns: prev.spawns.map((x) => (x.uid === sp.uid ? { ...x, enemyKey: k } : x)),
                              }));
                              setDirty(true);
                            }}
                          >
                            {draft.enemyRefs.map((ref) => (
                              <option key={ref.id} value={ref.id}>
                                {ref.displayName || enemyNameMap[ref.id] || ref.id} ({ref.id})
                              </option>
                            ))}
                          </select>
                        </label>

                        <label style={{ fontSize: 10, color: "var(--text-muted)" }}>
                          이동 경로
                          <select
                            className="sf-select"
                            style={{ width: "100%", padding: "3px 5px", marginTop: 2, fontSize: 11 }}
                            value={sp.routeIndex}
                            onChange={(e) => {
                              const ri = Number(e.target.value);
                              setDraft((prev) => ({
                                ...prev,
                                spawns: prev.spawns.map((x) => (x.uid === sp.uid ? { ...x, routeIndex: ri } : x)),
                              }));
                              setDirty(true);
                            }}
                          >
                            {draft.routes.map((rt, ri) => (
                              <option key={rt.id} value={ri}>
                                Route #{ri + 1} ({rt.motionMode})
                              </option>
                            ))}
                          </select>
                        </label>

                        <label style={{ fontSize: 10, color: "var(--text-muted)" }}>
                          수량
                          <input
                            type="number"
                            min={1}
                            max={100}
                            className="sf-input"
                            style={{ width: "100%", padding: "3px 5px", marginTop: 2, fontFamily: "var(--font-mono)" }}
                            value={sp.count}
                            onChange={(e) => {
                              const c = Math.max(1, Number(e.target.value) || 1);
                              setDraft((prev) => ({
                                ...prev,
                                spawns: prev.spawns.map((x) => (x.uid === sp.uid ? { ...x, count: c } : x)),
                              }));
                              setDirty(true);
                            }}
                          />
                        </label>

                        <label style={{ fontSize: 10, color: "var(--text-muted)" }}>
                          시작 대기(초)
                          <input
                            type="number"
                            min={0}
                            step={0.5}
                            className="sf-input"
                            style={{ width: "100%", padding: "3px 5px", marginTop: 2, fontFamily: "var(--font-mono)" }}
                            value={sp.preDelay}
                            onChange={(e) => {
                              const d = Math.max(0, Number(e.target.value) || 0);
                              setDraft((prev) => ({
                                ...prev,
                                spawns: prev.spawns.map((x) => (x.uid === sp.uid ? { ...x, preDelay: d } : x)),
                              }));
                              setDirty(true);
                            }}
                          />
                        </label>

                        <label style={{ fontSize: 10, color: "var(--text-muted)" }}>
                          출현 간격(초)
                          <input
                            type="number"
                            min={0.1}
                            step={0.5}
                            className="sf-input"
                            style={{ width: "100%", padding: "3px 5px", marginTop: 2, fontFamily: "var(--font-mono)" }}
                            value={sp.interval}
                            onChange={(e) => {
                              const iv = Math.max(0.1, Number(e.target.value) || 0.1);
                              setDraft((prev) => ({
                                ...prev,
                                spawns: prev.spawns.map((x) => (x.uid === sp.uid ? { ...x, interval: iv } : x)),
                              }));
                              setDirty(true);
                            }}
                          />
                        </label>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : (
            /* =============================================================== */
            /* SIMULATION INSPECTOR PANEL                                      */
            /* =============================================================== */
            <div className="scroll-list" style={{ gap: 9 }}>
              {/* Engine Controls */}
              <div className="csb-card" style={{ borderLeftColor: "#facc15" }}>
                <div style={{ fontWeight: 800, fontSize: 12, color: "var(--gold-light)" }}>
                  ⚡ 벤치마크 시뮬레이션 엔진
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
                  <label style={{ fontSize: 10, color: "var(--text-muted)" }}>
                    실행 엔진
                    <select
                      className="sf-select"
                      style={{ width: "100%", padding: "4px 6px", marginTop: 2, fontSize: 11 }}
                      value={engineMode}
                      onChange={(e) => setEngineMode(e.target.value as "rust" | "python" | "compare")}
                    >
                      <option value="rust">Rust 네이티브 (고속)</option>
                      <option value="python">Python 참조 엔진</option>
                      <option value="compare">Rust vs Python 동시 비교</option>
                    </select>
                  </label>
                  <label style={{ fontSize: 10, color: "var(--text-muted)" }}>
                    시간 해상도 (dt)
                    <select
                      className="sf-select"
                      style={{ width: "100%", padding: "4px 6px", marginTop: 2, fontSize: 11 }}
                      value={simDt}
                      onChange={(e) => setSimDt(Number(e.target.value))}
                    >
                      <option value={0.2}>0.20s (기본)</option>
                      <option value={0.1}>0.10s (정밀)</option>
                      <option value={0.05}>0.05s (초정밀)</option>
                      <option value={1 / 30}>0.033s (30fps)</option>
                    </select>
                  </label>
                </div>
                <button
                  type="button"
                  className="sf-btn primary"
                  disabled={simBusy}
                  onClick={handleRunBenchmarkSim}
                  style={{ width: "100%", padding: "8px 12px" }}
                >
                  {simBusy ? "시뮬레이션 실행 중..." : "▶ 벤치마크 시뮬레이션 실행"}
                </button>
              </div>

              {/* Operator Picker & Placement */}
              <div className="csb-card" style={{ borderLeftColor: "#38bdf8" }}>
                <div style={{ fontWeight: 800, fontSize: 12, color: "#7dd3fc" }}>
                  오퍼레이터 배치 (클릭하여 맵에 배치)
                </div>
                <input
                  className="sf-input"
                  value={opSearch}
                  onChange={(e) => setOpSearch(e.target.value)}
                  placeholder="오퍼레이터 검색 (예: 쏜즈, 에단, 위셔델, 슈)"
                />
                {opSearch.trim() && opSearchRes.length > 0 && (
                  <div style={{ maxHeight: 130, overflowY: "auto", display: "flex", flexDirection: "column", gap: 3 }}>
                    {opSearchRes.slice(0, 10).map((op) => (
                      <button
                        key={op.char_id}
                        type="button"
                        onClick={() => {
                          handleAddOpToSquad(op);
                          setOpSearch("");
                        }}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          padding: "4px 7px",
                          background: "#0d1017",
                          border: "1px solid rgba(255,255,255,0.1)",
                          color: "var(--text-primary)",
                          cursor: "pointer",
                          fontSize: 11.5,
                        }}
                      >
                        <span>
                          <b>{op.name}</b> <span style={{ color: "var(--text-muted)", fontSize: 10 }}>({op.profession} ★{op.rarity})</span>
                        </span>
                        <span className="csb-tag cyan">+ 편성</span>
                      </button>
                    ))}
                  </div>
                )}

                {/* Selected Squad Units */}
                {squad.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 4 }}>
                    {squad.map((u, idx) => {
                      const placed = placements.find((p) => p.char_id === u.char_id);
                      const isSel = idx === activeUnitIdx;
                      return (
                        <div
                          key={u.char_id}
                          onClick={() => setActiveUnitIdx(idx)}
                          style={{
                            padding: "5px 7px",
                            background: isSel ? "rgba(250,204,21,0.12)" : "#0d1017",
                            border: `1px solid ${isSel ? "#facc15" : "rgba(255,255,255,0.1)"}`,
                            cursor: "pointer",
                            display: "flex",
                            flexDirection: "column",
                            gap: 4,
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                            <span style={{ fontWeight: 700, fontSize: 11.5 }}>
                              {u.name}{" "}
                              {placed && (
                                <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "#4ade80" }}>
                                  ({placed.col},{placed.row} {DIR_LABELS[placed.direction]?.[0]})
                                </span>
                              )}
                            </span>
                            <div style={{ display: "inline-flex", gap: 3 }}>
                              {u.skill_slots.map((sk) => (
                                <button
                                  key={sk}
                                  type="button"
                                  className={`csb-cat-btn ${u.skill_slot === sk ? "active" : ""}`}
                                  style={{ padding: "1px 5px", fontSize: 10 }}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setSquad((prev) =>
                                      prev.map((x) => (x.char_id === u.char_id ? { ...x, skill_slot: sk } : x))
                                    );
                                  }}
                                >
                                  S{sk}
                                </button>
                              ))}
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setSquad((prev) => prev.filter((x) => x.char_id !== u.char_id));
                                  setPlacements((prev) => prev.filter((p) => p.char_id !== u.char_id));
                                }}
                                style={{ background: "none", border: "none", color: "#fda4af", cursor: "pointer", fontSize: 11 }}
                              >
                                ✕
                              </button>
                            </div>
                          </div>
                          {placed && (
                            <div style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10 }}>
                              <button
                                type="button"
                                className="sf-btn sm"
                                style={{ padding: "1px 6px", fontSize: 10 }}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  handleRotatePlacement(placed);
                                }}
                              >
                                ↻ 회전
                              </button>
                              <select
                                className="sf-select"
                                style={{ padding: "1px 4px", fontSize: 10 }}
                                value={skillTimings[`${placed.row},${placed.col}`] || "auto"}
                                onClick={(e) => e.stopPropagation()}
                                onChange={(e) =>
                                  setSkillTimings((prev) => ({
                                    ...prev,
                                    [`${placed.row},${placed.col}`]: e.target.value,
                                  }))
                                }
                              >
                                <option value="auto">스킬: 자동</option>
                                <option value="save">스킬: 적 접근시</option>
                                <option value="hold">스킬: 미사용</option>
                              </select>
                              <button
                                type="button"
                                className="sf-btn sm danger"
                                style={{ padding: "1px 6px", fontSize: 10, marginLeft: "auto" }}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  handleRetreatPlacement(placed);
                                }}
                              >
                                회수
                              </button>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Simulation Result & Parity Comparison */}
              {simResult && (
                <>
                  <div
                    className="csb-card"
                    style={{ borderLeftColor: simResult.cleared ? "#4ade80" : "#f43f5e" }}
                  >
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                      <b style={{ color: simResult.cleared ? "#86efac" : "#fda4af" }}>
                        {simResult.cleared ? `✅ 클리어 (${simResult.stars}★)` : "❌ 방어 실패"}
                      </b>
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--gold-light)" }}>
                        {simResult.duration_sec.toFixed(1)}s
                      </span>
                    </div>
                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, fontFamily: "var(--font-mono)", fontSize: 11 }}>
                      <span>격파: {simResult.enemies_killed}/{simResult.total_enemies}</span>
                      <span>유출: {simResult.leaked_count}</span>
                      <span>LP: {simResult.life_points_left}/{simResult.max_life_points}</span>
                      <span>아군 퇴각/전사: {simResult.ally_deaths}</span>
                    </div>
                    {simResult.bottleneck_summary_kr && (
                      <div style={{ fontSize: 10.5, color: "var(--text-muted)", lineHeight: 1.4 }}>
                        {simResult.bottleneck_summary_kr}
                      </div>
                    )}
                  </div>

                  {/* Engine Parity Comparison Card */}
                  {simResult.engine_comparison && (
                    <div
                      className="csb-card"
                      style={{
                        borderLeftColor: simResult.engine_comparison.parity_ok ? "#4ade80" : "#f43f5e",
                        background: simResult.engine_comparison.parity_ok
                          ? "rgba(20,83,45,0.22)"
                          : "rgba(159,18,57,0.22)",
                      }}
                    >
                      <div style={{ fontWeight: 800, fontSize: 11.5 }}>
                        {simResult.engine_comparison.parity_ok
                          ? "✅ Rust ↔ Python 엔진 정합성 일치"
                          : "⚠ Rust ↔ Python 엔진 결과 불일치"}
                      </div>
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: 10.5, color: "var(--text-body)" }}>
                        <div>
                          Rust: {simResult.engine_comparison.rust.stars}★ · LP{" "}
                          {simResult.engine_comparison.rust.life_points_remaining} · 격파{" "}
                          {simResult.engine_comparison.rust.enemies_killed} · {simResult.engine_comparison.rust.duration_sec}s
                        </div>
                        <div>
                          Python: {simResult.engine_comparison.python.stars}★ · LP{" "}
                          {simResult.engine_comparison.python.life_points_remaining} · 격파{" "}
                          {simResult.engine_comparison.python.enemies_killed} · {simResult.engine_comparison.python.duration_sec}s
                        </div>
                      </div>
                      {simResult.engine_comparison.diffs.map((d, i) => (
                        <div key={i} style={{ fontSize: 10.5, color: "#fda4af" }}>
                          • {d}
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Event Log */}
                  <div className="csb-card" style={{ borderLeftColor: "#a78bfa" }}>
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                      <b style={{ fontSize: 11.5 }}>전투 이벤트 ({filteredEvents.length})</b>
                      <div style={{ display: "inline-flex", gap: 3 }}>
                        {[
                          { id: "all" as const, l: "전체" },
                          { id: "boom" as const, l: "기믹" },
                          { id: "combat" as const, l: "격파" },
                          { id: "deploy" as const, l: "배치" },
                        ].map((f) => (
                          <button
                            key={f.id}
                            type="button"
                            className={`csb-cat-btn ${eventFilter === f.id ? "active" : ""}`}
                            style={{ padding: "1px 5px", fontSize: 9.5 }}
                            onClick={() => setEventFilter(f.id)}
                          >
                            {f.l}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div style={{ maxHeight: 240, overflowY: "auto", display: "flex", flexDirection: "column", gap: 3 }}>
                      {filteredEvents.slice(0, 120).map((ev, i) => (
                        <div
                          key={i}
                          style={{
                            fontSize: 10.5,
                            padding: "3px 5px",
                            background: "#0c0e14",
                            borderLeft: "2px solid rgba(192,132,252,0.5)",
                            lineHeight: 1.35,
                          }}
                        >
                          <span style={{ fontFamily: "var(--font-mono)", color: "var(--gold-primary)" }}>
                            [{ev.time_sec.toFixed(1)}s]
                          </span>{" "}
                          <span className="csb-tag" style={{ fontSize: 9 }}>
                            {ev.kind}
                          </span>{" "}
                          <b>{ev.actor}</b>: {ev.detail}
                        </div>
                      ))}
                      {filteredEvents.length === 0 && (
                        <div style={{ fontSize: 10.5, color: "var(--text-dim)" }}>해당 필터의 이벤트가 없습니다.</div>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>
          )}
        </aside>
      </div>
    </div>
  );
};
