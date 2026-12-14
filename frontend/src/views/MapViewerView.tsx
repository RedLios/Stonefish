import React, { useEffect, useMemo, useState } from "react";
import {
  api,
  type ActiveLearningQueryItem,
  type BattleEvolutionResponse,
  type BattleSimResult,
  type CustomSquadEvalResponse,
  type MinSpecResponse,
  type MotifShare,
  type OperatorItem,
  type PatternOnlyResponse,
  type PlacementHint,
  type SimplexGateEval,
  type StageDetailResponse,
  type StageEnemyDetail,
  type StageGalleryResponse,
  type StageListItem,
  type TileCell,
} from "../api/client";
import { CrystalMapCanvas, type RangeDisplayMode } from "../components/CrystalMapCanvas";

const STAGE_TYPES = [
  { id: "ALL", label: "전체" },
  { id: "MAIN", label: "메인" },
  { id: "SUB", label: "서브" },
  { id: "DAILY", label: "물자/칩" },
  { id: "ACTIVITY", label: "이벤트" },
  { id: "ROGUELIKE", label: "통합전략" },
];

const SYM_COLOR: Record<string, string> = {
  M: "#7a8185",
  R: "#d6d3d1",
  A: "#2dd4bf",
  F: "#52585d",
  W: "#18181b",
  H: "#0ea5e9",
  X: "#ef4444",
  B: "#facc15",
  P: "#ec4899",
};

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

const DIR_LABELS = ["→ 우", "↓ 하", "← 좌", "↑ 상"];

interface TileNote {
  id: string;
  tag: string;
  text: string;
  createdAt: string;
}

interface CustomSquadUnit {
  char_id: string;
  name: string;
  skill_slot: number;
  rarity: number;
  phase: number;
  level: number;
}

type RightTab = "ai" | "patterns" | "active" | "enemies";

export interface IncomingIsContext {
  grade: number;
  relicIds: string[];
  ingots: number;
}

interface Props {
  initialStageId?: string;
  incomingSquad?: string[];
  incomingIsContext?: IncomingIsContext;
  onConsumeIncoming?: () => void;
}

export const MapViewerView: React.FC<Props> = ({
  initialStageId,
  incomingSquad,
  incomingIsContext,
  onConsumeIncoming,
}) => {
  const [viewMode, setViewMode] = useState<"detail" | "gallery">("detail");
  const [query, setQuery] = useState("");
  const [stageType, setStageType] = useState("ALL");
  const [stages, setStages] = useState<StageListItem[]>([]);
  const [stageTotal, setStageTotal] = useState(0);
  const [loadingMoreStages, setLoadingMoreStages] = useState(false);
  const [galleryPage, setGalleryPage] = useState(1);
  const [galleryData, setGalleryData] = useState<StageGalleryResponse | null>(null);

  const [selectedStageId, setSelectedStageId] = useState(initialStageId || "main_01-07");
  const [isGrade, setIsGrade] = useState<number>(incomingIsContext?.grade || 0);
  const [isRelicIds, setIsRelicIds] = useState<string[]>(incomingIsContext?.relicIds || []);
  const [isIngots, setIsIngots] = useState<number>(incomingIsContext?.ingots || 0);

  const [detail, setDetail] = useState<StageDetailResponse | null>(null);
  const [loadingStage, setLoadingStage] = useState(false);

  const [rightTab, setRightTab] = useState<RightTab>("ai");
  const [showDanger, setShowDanger] = useState(false);
  const [showRoutes, setShowRoutes] = useState(true);
  const [showCoords, setShowCoords] = useState(false);
  const [rangeMode, setRangeMode] = useState<RangeDisplayMode>("smart");
  const [isometric3D, setIsometric3D] = useState(true);
  const [activeMotif, setActiveMotif] = useState<MotifShare | null>(null);

  // AI Squad, Simplex Gate Eval & Placements
  const [minSpec, setMinSpec] = useState<MinSpecResponse | null>(null);
  const [squadEval, setSquadEval] = useState<CustomSquadEvalResponse | null>(null);
  const [patternRec, setPatternRec] = useState<PatternOnlyResponse | null>(null);
  const [squad, setSquad] = useState<CustomSquadUnit[]>([]);
  const [placements, setPlacements] = useState<PlacementHint[]>([]);
  const [busyMsg, setBusyMsg] = useState<string>("");
  const [banner, setBanner] = useState<{ kind: "ok" | "error" | "info"; text: string } | null>(
    null
  );

  // Add operator to custom squad
  const [opSearch, setOpSearch] = useState("");
  const [opSearchRes, setOpSearchRes] = useState<OperatorItem[]>([]);

  // Squad recommendation constraints (max squad size + required operators)
  const [maxSquadSize, setMaxSquadSize] = useState<number>(12);
  const [requiredOps, setRequiredOps] = useState<
    { char_id: string; name: string; skill_slot: number; skill_slots: number[] }[]
  >([]);
  const [reqOpSearch, setReqOpSearch] = useState("");
  const [reqOpSearchRes, setReqOpSearchRes] = useState<OperatorItem[]>([]);

  // Manual Placement Mode
  const [manualMode, setManualMode] = useState(false);
  const [manualUnitIdx, setManualUnitIdx] = useState(0);
  const [manualDir, setManualDir] = useState(0);

  // Battle Simulation & Playback + Event Timeline
  const [verifyWithSim, setVerifyWithSim] = useState(true);
  const [challengeMode, setChallengeMode] = useState(false);
  const [simResult, setSimResult] = useState<BattleSimResult | null>(null);
  const [evoResult, setEvoResult] = useState<BattleEvolutionResponse | null>(null);
  const [simFrameIdx, setSimFrameIdx] = useState(0);
  const [simPlaying, setSimPlaying] = useState(false);
  const [simSpeed, setSimSpeed] = useState(1);
  const [showSimEvents, setShowSimEvents] = useState(false);

  // Enemy Handbook detail selection
  const [selectedEnemy, setSelectedEnemy] = useState<StageEnemyDetail | null>(null);

  // Record save & Copilot export
  const [recordNote, setRecordNote] = useState("");
  const [copilotJsonText, setCopilotJsonText] = useState<string | null>(null);

  // Active Learning
  const [alQueries, setAlQueries] = useState<ActiveLearningQueryItem[]>([]);

  // Tile selection & Local notes
  const [selectedTile, setSelectedTile] = useState<TileCell | null>(null);
  const [noteInput, setNoteInput] = useState("");
  const [noteTag, setNoteTag] = useState("💡기믹");
  const [tileNotes, setTileNotes] = useState<Record<string, TileNote[]>>(() => {
    try {
      return JSON.parse(localStorage.getItem("stonefish_tile_notes_v1") || "{}");
    } catch {
      return {};
    }
  });

  useEffect(() => {
    if (incomingIsContext) {
      setIsGrade(incomingIsContext.grade);
      setIsRelicIds(incomingIsContext.relicIds);
      setIsIngots(incomingIsContext.ingots);
    }
  }, [incomingIsContext]);

  useEffect(() => {
    if (initialStageId && initialStageId !== selectedStageId) {
      setSelectedStageId(initialStageId);
      setViewMode("detail");
    }
  }, [initialStageId]);

  useEffect(() => {
    if (!incomingSquad || incomingSquad.length === 0 || !detail) return;
    setBusyMsg("전달된 편성 배치 추천 중...");
    api
      .recommendCustomPlacements(detail.stage_id, incomingSquad)
      .then((res) => {
        setPlacements(res.placements);
        const uniq: CustomSquadUnit[] = [];
        for (const p of res.placements) {
          if (!p.is_token && !uniq.some((u) => u.char_id === p.char_id)) {
            uniq.push({
              char_id: p.char_id,
              name: p.name,
              skill_slot: p.skill_slot,
              rarity: 6,
              phase: 2,
              level: 60,
            });
          }
        }
        setSquad(uniq);
        setBanner({
          kind: "ok",
          text: `전달된 편성(${incomingSquad.length}명) 적용 및 자동 배치 완료`,
        });
      })
      .catch((e) => setBanner({ kind: "error", text: String(e) }))
      .finally(() => {
        setBusyMsg("");
        onConsumeIncoming?.();
      });
  }, [incomingSquad, detail]);

  useEffect(() => {
    let alive = true;
    api
      .stages(query, stageType, 200, 0)
      .then((res) => {
        if (alive) {
          setStages(res.items);
          setStageTotal(res.total);
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [query, stageType]);

  const handleLoadMoreStages = async (loadAll = false) => {
    if (loadingMoreStages || stages.length >= stageTotal) return;
    setLoadingMoreStages(true);
    try {
      const nextLimit = loadAll ? Math.max(200, stageTotal - stages.length) : 200;
      const res = await api.stages(query, stageType, nextLimit, stages.length);
      setStages((prev) => {
        const seen = new Set(prev.map((s) => s.stage_id));
        const merged = [...prev];
        for (const item of res.items) {
          if (!seen.has(item.stage_id)) {
            seen.add(item.stage_id);
            merged.push(item);
          }
        }
        return merged;
      });
      setStageTotal(res.total);
    } catch {
      // ignore transient errors
    } finally {
      setLoadingMoreStages(false);
    }
  };

  useEffect(() => {
    if (viewMode !== "gallery") return;
    let alive = true;
    api
      .stagesGallery(query, stageType, galleryPage, 18)
      .then((res) => {
        if (alive) setGalleryData(res);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [viewMode, query, stageType, galleryPage]);

  useEffect(() => {
    if (!selectedStageId) return;
    let alive = true;
    setLoadingStage(true);
    setBanner(null);
    setActiveMotif(null);
    setMinSpec(null);
    setSquadEval(null);
    setPatternRec(null);
    setPlacements([]);
    setSimResult(null);
    setSimPlaying(false);
    setSelectedTile(null);
    setSelectedEnemy(null);
    setCopilotJsonText(null);
    api
      .stageDetail(selectedStageId, { grade: isGrade, relicIds: isRelicIds, ingots: isIngots })
      .then((d) => {
        if (alive) setDetail(d);
      })
      .catch((e) => {
        if (alive) setBanner({ kind: "error", text: String(e) });
      })
      .finally(() => {
        if (alive) setLoadingStage(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedStageId, isGrade, isRelicIds, isIngots]);

  useEffect(() => {
    if (!opSearch.trim()) {
      setOpSearchRes([]);
      return;
    }
    const id = setTimeout(() => {
      api
        .operators(opSearch, "ALL", 12)
        .then((res) => setOpSearchRes(res.items))
        .catch(() => {});
    }, 140);
    return () => clearTimeout(id);
  }, [opSearch]);

  useEffect(() => {
    if (!reqOpSearch.trim()) {
      setReqOpSearchRes([]);
      return;
    }
    const id = setTimeout(() => {
      api
        .operators(reqOpSearch, "ALL", 12)
        .then((res) => setReqOpSearchRes(res.items))
        .catch(() => {});
    }, 140);
    return () => clearTimeout(id);
  }, [reqOpSearch]);

  useEffect(() => {
    if (!simPlaying || !simResult || simResult.frames.length === 0) return;
    const ms = Math.max(40, Math.round(180 / simSpeed));
    const timer = setInterval(() => {
      setSimFrameIdx((prev) => {
        if (prev + 1 >= simResult.frames.length) {
          setSimPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, ms);
    return () => clearInterval(timer);
  }, [simPlaying, simResult, simSpeed]);

  const tileCommentCounts = useMemo(() => {
    if (!detail) return {};
    const out: Record<string, number> = {};
    const prefix = `${detail.stage_id}:`;
    for (const [k, list] of Object.entries(tileNotes)) {
      if (k.startsWith(prefix) && list.length > 0) {
        out[k.slice(prefix.length)] = list.length;
      }
    }
    return out;
  }, [detail, tileNotes]);

  const activeTileKey =
    detail && selectedTile ? `${detail.stage_id}:${selectedTile.row},${selectedTile.col}` : "";
  const activeTileNotes = activeTileKey ? tileNotes[activeTileKey] || [] : [];

  const isOpts = useMemo(
    () => ({ grade: isGrade, relicIds: isRelicIds, ingots: isIngots }),
    [isGrade, isRelicIds, isIngots]
  );

  const handleAddNote = () => {
    if (!activeTileKey || !noteInput.trim()) return;
    const next: Record<string, TileNote[]> = {
      ...tileNotes,
      [activeTileKey]: [
        {
          id: `${Date.now()}`,
          tag: noteTag,
          text: noteInput.trim().slice(0, 120),
          createdAt: new Date().toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit" }),
        },
        ...(tileNotes[activeTileKey] || []),
      ],
    };
    setTileNotes(next);
    setNoteInput("");
    try {
      localStorage.setItem("stonefish_tile_notes_v1", JSON.stringify(next));
    } catch {
      // ignore
    }
  };

  const deployUnitWithExactRange = async (
    unit: CustomSquadUnit,
    row: number,
    col: number,
    direction: number
  ) => {
    if (!detail) return;
    let hint: PlacementHint = {
      char_id: unit.char_id,
      name: unit.name,
      skill_slot: unit.skill_slot,
      row,
      col,
      direction,
      role_tag: "수동 배치",
      is_token: false,
      reason: "사용자 드래그/수동 배치",
      base_range_cells: [[row, col]],
    };
    try {
      hint = await api.manualPlacementRange({
        stage_id: detail.stage_id,
        char_id: unit.char_id,
        skill_slot: unit.skill_slot,
        row,
        col,
        direction,
      });
    } catch {
      // fallback to basic single-cell range
    }
    setPlacements((prev) => [
      ...prev.filter((p) => p.char_id !== unit.char_id && !(p.row === row && p.col === col)),
      hint,
    ]);
    setSimResult(null);
    setBanner({
      kind: "ok",
      text: `${unit.name} → (${row}, ${col}) ${DIR_LABELS[direction % 4]} 배치 완료`,
    });
  };

  const handleTileClick = (cell: TileCell) => {
    setSelectedTile(cell);
    if (!manualMode || squad.length === 0) return;
    const unit = squad[Math.min(manualUnitIdx, squad.length - 1)];
    if (!unit) return;
    const buildable =
      cell.buildable_type === "MELEE" ||
      cell.buildable_type === "RANGED" ||
      cell.buildable_type === "ALL";
    if (!buildable) {
      setBanner({ kind: "error", text: `(${cell.row}, ${cell.col}) 타일은 배치 불가입니다.` });
      return;
    }
    void deployUnitWithExactRange(unit, cell.row, cell.col, manualDir);
  };

  const handleDropDeploy = (charId: string, row: number, col: number, direction: number) => {
    const unit = squad.find((u) => u.char_id === charId);
    if (!unit) return;
    void deployUnitWithExactRange(unit, row, col, direction);
  };

  const handleRotatePlacement = (p: PlacementHint) => {
    const unit = squad.find((u) => u.char_id === p.char_id) || {
      char_id: p.char_id,
      name: p.name,
      skill_slot: p.skill_slot,
      rarity: 6,
      phase: 2,
      level: 60,
    };
    void deployUnitWithExactRange(unit, p.row, p.col, (p.direction + 1) % 4);
  };

  const handleRetreatPlacement = (p: PlacementHint) => {
    setPlacements((prev) =>
      prev.filter((x) => !(x.char_id === p.char_id && x.row === p.row && x.col === p.col))
    );
    setSimResult(null);
    setBanner({ kind: "info", text: `${p.name} 퇴각됨` });
  };

  const handleAddRequiredOp = (op: OperatorItem) => {
    if (requiredOps.some((r) => r.char_id === op.char_id)) {
      setReqOpSearch("");
      setReqOpSearchRes([]);
      return;
    }
    if (requiredOps.length >= 12) return;
    const slots = op.skills.length ? op.skills.map((s) => s.slot) : [0];
    const topSk = slots[slots.length - 1];
    const next = [
      ...requiredOps,
      { char_id: op.char_id, name: op.name, skill_slot: topSk, skill_slots: slots },
    ];
    setRequiredOps(next);
    if (next.length > maxSquadSize) {
      setMaxSquadSize(Math.min(12, next.length));
    }
    setReqOpSearch("");
    setReqOpSearchRes([]);
  };

  const handleCycleRequiredSkill = (charId: string) => {
    setRequiredOps((prev) =>
      prev.map((r) => {
        if (r.char_id !== charId || r.skill_slots.length <= 1) return r;
        const idx = r.skill_slots.indexOf(r.skill_slot);
        const nextSlot = r.skill_slots[(idx + 1) % r.skill_slots.length];
        return { ...r, skill_slot: nextSlot };
      })
    );
  };

  const handleMinSpec = async () => {
    if (!detail) return;
    const effMax = Math.max(1, Math.min(12, maxSquadSize));
    const reqPayload = requiredOps
      .slice(0, effMax)
      .map((r) => ({ char_id: r.char_id, skill_slot: r.skill_slot }));
    setBusyMsg(
      `편성·배치 추론 중 (최대 ${effMax}명${reqPayload.length ? ` · 필수 ${reqPayload.length}명` : ""}${
        verifyWithSim ? " · 시뮬 검증" : ""
      })...`
    );
    setBanner(null);
    try {
      const res = await api.minSpecRecommend(detail.stage_id, 0.65, verifyWithSim, {
        ...isOpts,
        maxSquadSize: effMax,
        requiredOperators: reqPayload,
        fillDeployLimit: true,
      });
      setMinSpec(res);
      setSquadEval(null);
      setPatternRec(null);
      setPlacements(res.placements);
      setSquad(
        res.members.map((m) => ({
          char_id: m.char_id,
          name: m.name,
          skill_slot: m.skill_slot,
          rarity: m.rarity,
          phase: m.phase,
          level: m.level,
        }))
      );
      setSimResult(null);
      const simTag =
        res.sim_verified_stars >= 0
          ? ` · 시뮬 ${res.sim_verified_stars > 0 ? `${res.sim_verified_stars}★ 검증` : "미달"}`
          : "";
      setBanner({
        kind: res.sim_verified_stars === 0 ? "info" : "ok",
        text: `편성 추천 완료 (${res.members.length}/${effMax}명${
          reqPayload.length ? ` · 필수 ${reqPayload.length}명 포함` : ""
        }${simTag}) · 예상 클리어율 ${(res.clear_prob * 100).toFixed(1)}% · 핵심 병목: ${
          res.bottleneck_gate_name || "없음"
        }`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleEvaluateSquad = async () => {
    if (!detail || squad.length === 0) return;
    setBusyMsg("현재 편성 Simplex 10-게이트 정밀 평가 중...");
    setBanner(null);
    try {
      const res = await api.evaluateCustomSquad(
        detail.stage_id,
        squad.map((u) => ({
          char_id: u.char_id,
          skill_slot: u.skill_slot,
          phase: u.phase,
          level: u.level,
        })),
        isOpts
      );
      setSquadEval(res);
      setMinSpec(null);
      if (placements.length === 0 && res.placements.length > 0) {
        setPlacements(res.placements);
      }
      setBanner({
        kind: res.clear_prob >= 0.6 ? "ok" : "info",
        text: `현재 편성 예상 클리어율 ${(res.clear_prob * 100).toFixed(1)}% · 최약 병목: ${
          res.bottleneck_gate_name
        } (여유 ${res.bottleneck_margin >= 0 ? "+" : ""}${res.bottleneck_margin})`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handlePatternOnly = async () => {
    if (!detail) return;
    const effMax = Math.max(1, Math.min(12, maxSquadSize));
    const reqPayload = requiredOps
      .slice(0, effMax)
      .map((r) => ({ char_id: r.char_id, skill_slot: r.skill_slot }));
    setBusyMsg(`3×3·4×3 패턴 전용 편성 추론 중 (최대 ${effMax}명)...`);
    setBanner(null);
    try {
      const res = await api.patternOnlyRecommend(detail.stage_id, effMax, reqPayload);
      setPatternRec(res);
      setMinSpec(null);
      setSquadEval(null);
      setPlacements(res.placements);
      setSquad(
        res.members.map((m) => ({
          char_id: m.char_id,
          name: m.name,
          skill_slot: m.skill_slot,
          rarity: m.rarity,
          phase: m.phase,
          level: m.level,
        }))
      );
      setSimResult(null);
      setBanner({ kind: "ok", text: res.summary_kr || "패턴 기반 편성 추론 완료" });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleRecommendCustomPlacements = async () => {
    if (!detail || squad.length === 0) return;
    setBusyMsg("사용자 편성 자동 배치 추천 중...");
    setBanner(null);
    try {
      const specs = squad.map((u) => `${u.char_id}#S${u.skill_slot}`);
      const res = await api.recommendCustomPlacements(detail.stage_id, specs);
      setPlacements(res.placements);
      setSimResult(null);
      setBanner({ kind: "ok", text: `${res.placements.length}개 배치 자동 추천 완료` });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleRunSim = async () => {
    if (!detail || placements.length === 0) {
      setBanner({ kind: "error", text: "먼저 편성과 배치를 생성하거나 하단 독에서 드래그 배치하세요." });
      return;
    }
    setBusyMsg("0.2초 틱 전투 시뮬레이션 실행 중...");
    setBanner(null);
    try {
      const payload = placements.map((p) => ({
        char_id: p.char_id,
        skill_slot: p.skill_slot,
        row: p.row,
        col: p.col,
        direction: p.direction,
        is_token: Boolean(p.is_token),
        token_name: p.token_name || "",
        token_index: p.token_index,
        token_total: p.token_total,
        role_tag: p.role_tag,
        uses_deploy_limit: p.uses_deploy_limit,
        owner_rc: p.owner_rc,
        base_range_cells: p.base_range_cells,
        skill_range_cells: p.skill_range_cells,
      }));
      const res = await api.runBattleSim(detail.stage_id, payload, challengeMode, isOpts, true);
      setSimResult(res);
      setSimFrameIdx(0);
      setSimPlaying(true);
      setBanner({
        kind: res.cleared ? "ok" : "error",
        text: `${res.cleared ? `클리어 ${res.stars}★` : "실패"} · 처치 ${res.enemies_killed}/${res.total_enemies} · ${res.bottleneck_summary_kr}`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleOptimizeSim = async () => {
    if (!detail || placements.length === 0) return;
    setBusyMsg("전투 시뮬레이터 기반 AI 배치 최적화 중...");
    setBanner(null);
    try {
      const payload = placements.map((p) => ({
        char_id: p.char_id,
        skill_slot: p.skill_slot,
        row: p.row,
        col: p.col,
        direction: p.direction,
        is_token: Boolean(p.is_token),
        token_name: p.token_name || "",
        token_index: p.token_index,
        token_total: p.token_total,
        role_tag: p.role_tag,
        uses_deploy_limit: p.uses_deploy_limit,
        owner_rc: p.owner_rc,
        base_range_cells: p.base_range_cells,
        skill_range_cells: p.skill_range_cells,
      }));
      const res = await api.optimizeBattlePlacements(detail.stage_id, payload, 20, isOpts);
      setPlacements(res.placements);
      setSimResult(res.sim);
      setSimFrameIdx(0);
      setSimPlaying(true);
      setBanner({
        kind: res.sim.cleared ? "ok" : "info",
        text: `${res.summary_kr} (${res.initial_stars}★ → ${res.final_stars}★, 평가 ${res.evals_used}회)`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleEvolveSim = async () => {
    if (!detail) return;
    const sqPayload =
      squad.length > 0
        ? squad.map((u) => ({ char_id: u.char_id, skill_slot: u.skill_slot }))
        : placements
            .filter((p) => !p.is_token)
            .map((p) => ({ char_id: p.char_id, skill_slot: p.skill_slot }));
    if (sqPayload.length === 0) {
      setBanner({ kind: "error", text: "먼저 진화 탐색할 편성(오퍼레이터)을 구성하세요." });
      return;
    }
    setBusyMsg("진화 배치 탐색 & 난이도 판정 실행 중 (100개체 → 상위 10 × 9변이 · 최대 클리어 포화)...");
    setBanner(null);
    setEvoResult(null);
    try {
      const res = await api.evolveBattlePlacements(detail.stage_id, sqPayload, {
        populationSize: 100,
        eliteCount: 10,
        offspringPerElite: 9,
        maxGenerations: 8,
        maximizeClears: true,
        targetClearRatio: 0.7,
        plateauPatience: 2,
        challengeMode,
        ...isOpts,
      });
      setEvoResult(res);
      setPlacements(res.placements);
      setSimResult(res.sim);
      setSimFrameIdx(0);
      setSimPlaying(true);
      setBanner({
        kind: res.sim.cleared && res.sim.stars >= 3 ? "ok" : res.sim.cleared ? "info" : "error",
        text: res.summary_kr,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleSaveRecord = async (cleared: boolean, stars: number) => {
    if (!detail || squad.length === 0) {
      setBanner({ kind: "error", text: "저장할 편성이 비어 있습니다." });
      return;
    }
    setBusyMsg("클리어 기록 저장 중...");
    try {
      const res = await api.addClearRecord({
        stage_id: detail.stage_id,
        squad: squad.map((u) => ({
          char_id: u.char_id,
          skill_slot: u.skill_slot,
          phase: u.phase,
          level: u.level,
        })),
        placements: placements
          .filter((p) => !p.is_token)
          .map((p) => ({
            char_id: p.char_id,
            row: p.row,
            col: p.col,
            direction: p.direction,
          })),
        cleared,
        stars,
        challenge_mode: challengeMode,
        notes: recordNote,
        source: "web_ui",
      });
      setRecordNote("");
      setBanner({ kind: "ok", text: `기록 저장 완료 (${res.record_id})` });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleExportCopilot = async () => {
    if (!detail || squad.length === 0) return;
    setBusyMsg("MAA Copilot JSON 생성 중...");
    try {
      const data = await api.exportCopilot({
        stage_id: detail.stage_id,
        squad: squad.map((u) => ({
          char_id: u.char_id,
          skill_slot: u.skill_slot,
          phase: u.phase,
          level: u.level,
        })),
        placements: placements
          .filter((p) => !p.is_token)
          .map((p) => ({
            char_id: p.char_id,
            row: p.row,
            col: p.col,
            direction: p.direction,
          })),
      });
      setCopilotJsonText(JSON.stringify(data, null, 2));
      setBanner({ kind: "ok", text: "MAA Copilot JSON 생성 완료 (복사 가능)" });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleLoadActiveLearning = async () => {
    setBusyMsg("정보 이득 기반 능동 학습 질의 생성 중...");
    try {
      const res = await api.activeLearningQueries(detail?.stage_id || "", 5);
      setAlQueries(res.items);
      setBanner({ kind: "ok", text: `능동 학습 실험 질의 ${res.items.length}건 생성` });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleTrainSimplex = async () => {
    setBusyMsg("Simplex 클리어 예측 모델 학습 중...");
    try {
      const res = await api.trainSimplex(60);
      setBanner({
        kind: "ok",
        text: `Simplex 학습 완료 (기록 ${res.real_record_count}건 · 정확도 ${(res.real_accuracy * 100).toFixed(1)}%)`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleResetSimplex = async () => {
    setBusyMsg("물리 사전 모델로 초기화 중...");
    try {
      await api.resetSimplex();
      setBanner({ kind: "ok", text: "Simplex 모델 물리 사전 가중치 초기화 완료" });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleRebuildCodebook = async () => {
    setBusyMsg("3×3 + 4×3 패턴 코드북 재구축 중...");
    try {
      const res = await api.rebuildCodebook();
      setBanner({
        kind: "ok",
        text: `코드북 재구축 완료 (${res.stages}맵 · 3×3=${res.k_3x3} + 4×3=${res.k_4x3})`,
      });
      if (detail) {
        const refreshed = await api.stageDetail(detail.stage_id, isOpts);
        setDetail(refreshed);
      }
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const currentSimFrame =
    simResult && simResult.frames.length > 0
      ? simResult.frames[Math.min(simFrameIdx, simResult.frames.length - 1)]
      : null;

  const activeGates: SimplexGateEval[] =
    (squadEval?.gates || minSpec?.gates || []).filter((g) => g.active);

  // Full-Screen Visual Stage Gallery Mode (MapGalleryPage parity)
  if (viewMode === "gallery") {
    return (
      <div className="crystal-panel scroll-col" style={{ height: "100%", gap: 10 }}>
        <div className="panel-heading" style={{ marginBottom: 0, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <h3 className="panel-title">스테이지 썸네일 갤러리</h3>
            <span className="crystal-pill">{galleryData?.total || 0}개 맵</span>
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <input
              className="crystal-input"
              placeholder="스테이지 검색..."
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setGalleryPage(1);
              }}
              style={{ width: 200 }}
            />
            {STAGE_TYPES.map((t) => (
              <button
                key={t.id}
                className={`crystal-btn sm ${stageType === t.id ? "primary" : ""}`}
                onClick={() => {
                  setStageType(t.id);
                  setGalleryPage(1);
                }}
              >
                {t.label}
              </button>
            ))}
            <button className="crystal-btn sm" onClick={() => setViewMode("detail")}>
              ← 3D 맵 상세로 복귀
            </button>
          </div>
        </div>

        <div className="scroll-list">
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
              gap: 10,
            }}
          >
            {galleryData?.items.map((card) => (
              <div
                key={card.stage_id}
                className={`list-card ${selectedStageId === card.stage_id ? "selected" : ""}`}
                style={{ flexDirection: "column", alignItems: "stretch", gap: 6, padding: 10 }}
                onClick={() => {
                  setSelectedStageId(card.stage_id);
                  setViewMode("detail");
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <b style={{ color: "#fde047" }}>{card.code}</b>
                  <span className="tag-chip">{card.stage_type}</span>
                </div>
                <div style={{ fontSize: 11.5, color: "#d6d3d1" }}>{card.name}</div>
                <div
                  style={{
                    height: 92,
                    background: "#070709",
                    border: "1px solid rgba(250,204,21,0.18)",
                    borderRadius: 0,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: 4,
                  }}
                >
                  {card.mini_grid.length > 0 ? (
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: `repeat(${card.cols || 1}, 1fr)`,
                        gap: 1,
                        width: "100%",
                        height: "100%",
                      }}
                    >
                      {card.mini_grid.flat().map((sym, i) => (
                        <div
                          key={i}
                          style={{ background: MINI_TILE_COLOR[sym] || "#1e232a", borderRadius: 0 }}
                        />
                      ))}
                    </div>
                  ) : (
                    <span className="panel-sub">레이아웃 없음</span>
                  )}
                </div>
                <div style={{ fontSize: 10, color: "#78716c", display: "flex", justifyContent: "space-between" }}>
                  <span>
                    {card.rows}×{card.cols}
                  </span>
                  <span>{card.danger_level}</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {galleryData && (
          <div style={{ display: "flex", justifyContent: "center", alignItems: "center", gap: 8 }}>
            <button
              className="crystal-btn sm"
              disabled={galleryPage <= 1}
              onClick={() => setGalleryPage(1)}
            >
              ⏮ 처음
            </button>
            <button
              className="crystal-btn sm"
              disabled={galleryPage <= 1}
              onClick={() => setGalleryPage((p) => Math.max(1, p - 1))}
            >
              ◀ 이전
            </button>
            <span className="crystal-pill">
              {galleryData.page} / {galleryData.total_pages}
            </span>
            <button
              className="crystal-btn sm"
              disabled={galleryPage >= galleryData.total_pages}
              onClick={() => setGalleryPage((p) => Math.min(galleryData.total_pages, p + 1))}
            >
              다음 ▶
            </button>
            <button
              className="crystal-btn sm"
              disabled={galleryPage >= galleryData.total_pages}
              onClick={() => setGalleryPage(galleryData.total_pages)}
            >
              끝 ⏭
            </button>
          </div>
        )}
      </div>
    );
  }

  return (
    <div
      className="split-3"
      style={{ gridTemplateColumns: "minmax(195px, 225px) minmax(420px, 1fr) minmax(310px, 355px)" }}
    >
      {/* Left: Stage List */}
      <div className="crystal-panel scroll-col">
        <div className="panel-heading">
          <h3 className="panel-title">스테이지 탐색</h3>
          <button className="crystal-btn sm" onClick={() => setViewMode("gallery")}>
            갤러리
          </button>
        </div>
        <input
          className="crystal-input"
          placeholder="코드·이름 검색 (1-7, 7-18)..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ marginBottom: 8 }}
        />
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginBottom: 8 }}>
          {STAGE_TYPES.map((t) => (
            <button
              key={t.id}
              className={`crystal-btn sm ${stageType === t.id ? "primary" : ""}`}
              onClick={() => setStageType(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11, color: "#a8a29e", marginBottom: 6 }}>
          <span>
            표시 {stages.length.toLocaleString()} / 전체 {stageTotal.toLocaleString()}개
          </span>
          {stages.length < stageTotal && (
            <button
              className="crystal-btn sm"
              disabled={loadingMoreStages}
              onClick={() => handleLoadMoreStages(true)}
            >
              {loadingMoreStages ? "로딩 중..." : "전체 불러오기"}
            </button>
          )}
        </div>
        <div className="scroll-list">
          {stages.map((s) => (
            <div
              key={s.stage_id}
              className={`list-card ${detail?.stage_id === s.stage_id ? "selected" : ""}`}
              onClick={() => setSelectedStageId(s.stage_id)}
              title={s.zone_name ? `${s.zone_name} · ${s.stage_id}` : s.stage_id}
            >
              <div>
                <div style={{ fontWeight: 800, color: "#fde047" }}>{s.code}</div>
                <div style={{ fontSize: 11, color: "#a8a29e" }}>{s.name}</div>
                {s.zone_name && (
                  <div style={{ fontSize: 10, color: "#78716c" }}>{s.zone_name}</div>
                )}
              </div>
              <span className="tag-chip">{s.stage_type || "STAGE"}</span>
            </div>
          ))}
          {stages.length < stageTotal && (
            <button
              className="crystal-btn sm primary"
              style={{ width: "100%", marginTop: 6 }}
              disabled={loadingMoreStages}
              onClick={() => handleLoadMoreStages(false)}
            >
              {loadingMoreStages
                ? "불러오는 중..."
                : `더 보기 (+${Math.min(200, stageTotal - stages.length)}개)`}
            </button>
          )}
        </div>
      </div>

      {/* Center: Interactive 3D Crystal Map + Squad Deployment Dock + Sim Deck */}
      <div className="crystal-panel scroll-col" style={{ gap: 8 }}>
        <div className="panel-heading" style={{ marginBottom: 0, flexWrap: "wrap" }}>
          <div>
            <h3 className="panel-title">
              {detail ? `[${detail.code}] ${detail.name}` : "스테이지 로딩 중..."}
            </h3>
            {detail && (
              <div className="panel-sub">
                {detail.rows}×{detail.cols} · 배치상한 {detail.character_limit} · LP{" "}
                {detail.max_life_point} · 적 {detail.enemy_summary.total_enemies}기 (DEF{" "}
                {detail.enemy_summary.max_def} / RES {detail.enemy_summary.max_res})
              </div>
            )}
          </div>
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap", alignItems: "center" }}>
            <button
              className={`crystal-btn sm ${isometric3D ? "primary" : ""}`}
              onClick={() => setIsometric3D((v) => !v)}
            >
              {isometric3D ? "3D(60°)" : "탑다운"}
            </button>
            <button
              className={`crystal-btn sm ${showRoutes ? "primary" : ""}`}
              onClick={() => setShowRoutes((v) => !v)}
            >
              경로
            </button>
            <button
              className={`crystal-btn sm ${showCoords ? "primary" : ""}`}
              onClick={() => setShowCoords((v) => !v)}
            >
              좌표
            </button>
            <button
              className={`crystal-btn sm ${showDanger ? "danger" : ""}`}
              onClick={() => setShowDanger((v) => !v)}
            >
              위험도
            </button>
            <select
              className="crystal-select"
              style={{ padding: "3px 6px", fontSize: 11 }}
              value={rangeMode}
              onChange={(e) => setRangeMode(e.target.value as RangeDisplayMode)}
              title="사거리 표시 모드"
            >
              <option value="smart">사거리: 스마트</option>
              <option value="all">사거리: 전체</option>
              <option value="skill">사거리: 스킬</option>
              <option value="none">사거리: 숨김</option>
            </select>
            {activeMotif && (
              <button className="crystal-btn sm" onClick={() => setActiveMotif(null)}>
                패턴 해제
              </button>
            )}
            <button
              className="crystal-btn sm primary"
              disabled={!detail || Boolean(busyMsg)}
              onClick={handleMinSpec}
            >
              최소 스펙
            </button>
            <button
              className="crystal-btn sm"
              disabled={!detail || Boolean(busyMsg)}
              onClick={handlePatternOnly}
            >
              패턴 추론
            </button>
            <button
              className="crystal-btn sm success"
              disabled={!detail || placements.length === 0 || Boolean(busyMsg)}
              onClick={handleRunSim}
            >
              ▶ 시뮬
            </button>
            <button
              className="crystal-btn sm primary"
              disabled={!detail || (squad.length === 0 && placements.length === 0) || Boolean(busyMsg)}
              onClick={handleEvolveSim}
              title="무작위 100개 배치에서 상위 10개 선별 후 각 9개 돌연변이(10+90)로 진화 탐색"
            >
              🧬 진화 탐색
            </button>
          </div>
        </div>

        {/* Roguelike Ascension Context Banner when viewing an IS stage */}
        {detail?.roguelike_context && (
          <div
            style={{
              padding: "5px 9px",
              borderRadius: 0,
              border: "1px solid rgba(251,146,60,0.45)",
              background: "rgba(251,146,60,0.10)",
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              gap: 8,
              fontSize: 11,
            }}
          >
            <b style={{ color: "#fdba74" }}>
              🎲 {detail.roguelike_context.theme_short} {detail.roguelike_context.floor}층
              {detail.roguelike_context.is_emergency ? " [긴급]" : ""}
              {detail.roguelike_context.is_boss ? " [보스]" : ""}
            </b>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span>승천:</span>
              <input
                type="number"
                className="crystal-input"
                min={0}
                max={18}
                value={isGrade}
                style={{ width: 46, padding: "2px 4px", fontSize: 11 }}
                onChange={(e) => setIsGrade(Math.max(0, Math.min(18, Number(e.target.value) || 0)))}
              />
            </label>
            <span style={{ color: "#fde68a" }}>
              적 HP ×{detail.roguelike_context.all_hp_mult} · ATK ×
              {detail.roguelike_context.all_atk_mult} · DEF ×
              {detail.roguelike_context.all_def_mult}
            </span>
            {isRelicIds.length > 0 && (
              <span className="tag-chip">유물 {isRelicIds.length}개 적용됨</span>
            )}
          </div>
        )}

        {(busyMsg || banner) && (
          <div
            className={`status-banner ${
              busyMsg ? "" : banner?.kind === "info" ? "" : banner?.kind
            }`}
          >
            {busyMsg || banner?.text}
          </div>
        )}
        {detail && detail.devices === undefined && (
          <div className="status-banner error">
            구버전 API 서버가 실행 중이어서 기믹 장치(devices) 데이터가 수신되지 않았습니다.
            API 서버(`python -m src.main api`)를 재시작한 뒤 새로고침하세요.
          </div>
        )}

        <div style={{ flex: 1, minHeight: 0 }}>
          {loadingStage || !detail ? (
            <div style={{ padding: 30, textAlign: "center", color: "#a8a29e" }}>
              크리스탈 3D 타일 격자 로딩 중...
            </div>
          ) : (
            <CrystalMapCanvas
              stage={detail}
              highlightCells={activeMotif ? activeMotif.matched_cells : []}
              placements={placements}
              selectedTile={selectedTile ? [selectedTile.row, selectedTile.col] : null}
              tileCommentCounts={tileCommentCounts}
              showDanger={showDanger}
              showRoutes={showRoutes}
              showCoords={showCoords}
              rangeMode={rangeMode}
              isometric3D={isometric3D}
              simFrame={currentSimFrame}
              manualPlaceActive={manualMode}
              onSelectTile={handleTileClick}
              onClickPlacement={handleRetreatPlacement}
              onDropDeploy={handleDropDeploy}
              onRotatePlacement={handleRotatePlacement}
              onRetreatPlacement={handleRetreatPlacement}
            />
          )}
        </div>

        {/* Squad Deployment Dock (Drag card onto 3D tile -> Aim direction -> Release!) */}
        {squad.length > 0 && !simResult && (
          <div
            style={{
              padding: "6px 8px",
              border: "1px solid rgba(250,204,21,0.22)",
              borderRadius: 0,
              background: "rgba(10,10,14,0.85)",
              display: "flex",
              alignItems: "center",
              gap: 6,
              overflowX: "auto",
            }}
          >
            <span style={{ fontSize: 10.5, color: "#a8a29e", whiteSpace: "nowrap" }}>
              드래그 배치 독:
            </span>
            {squad.map((u) => {
              const placed = placements.find((p) => !p.is_token && p.char_id === u.char_id);
              return (
                <div
                  key={u.char_id}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData(
                      "application/x-stonefish-op",
                      JSON.stringify({ char_id: u.char_id, name: u.name })
                    );
                  }}
                  title="3D 맵의 배치 가능 타일로 드래그하면 4방향 에임 후 배치됩니다"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 5,
                    padding: "4px 8px",
                    borderRadius: 0,
                    border: placed
                      ? "1px solid rgba(74,222,128,0.55)"
                      : "1px solid rgba(250,204,21,0.38)",
                    background: placed ? "rgba(20,83,45,0.28)" : "rgba(28,24,14,0.8)",
                    cursor: "grab",
                    whiteSpace: "nowrap",
                    fontSize: 11,
                  }}
                >
                  <img
                    src={api.assetUrl(`/api/avatar/${u.char_id}`) || undefined}
                    alt=""
                    onError={(e) => {
                      (e.currentTarget as HTMLImageElement).style.display = "none";
                    }}
                    style={{ width: 20, height: 20, borderRadius: 0, objectFit: "cover", border: "1px solid rgba(250,204,21,0.45)" }}
                  />
                  <b style={{ color: "#fafaf9" }}>{u.name}</b>
                  <span style={{ color: "#fde047", fontSize: 10 }}>S{u.skill_slot}</span>
                  {placed && (
                    <span style={{ color: "#4ade80", fontSize: 10 }}>
                      ({placed.row},{placed.col})
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Live Battle Sim Playback Deck + Event Timeline */}
        {simResult && currentSimFrame && (
          <div
            style={{
              padding: "8px 10px",
              border: "1px solid rgba(250,204,21,0.36)",
              borderRadius: 0,
              background: "rgba(12,12,16,0.92)",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 6,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span
                  className="crystal-pill"
                  style={{
                    color: simResult.cleared ? "#bbf7d0" : "#fecdd3",
                    borderColor: simResult.cleared
                      ? "rgba(74,222,128,0.45)"
                      : "rgba(251,113,133,0.45)",
                  }}
                >
                  {simResult.cleared ? `클리어 ${simResult.stars}★` : "방어선 붕괴"}
                </span>
                <span style={{ fontSize: 12, color: "#fde047", fontWeight: 700 }}>
                  t={currentSimFrame.time_sec.toFixed(1)}s · DP {currentSimFrame.dp.toFixed(0)} · LP{" "}
                  {currentSimFrame.life_points} · 처치 {currentSimFrame.killed}/
                  {currentSimFrame.total_enemies}
                </span>
              </div>
              <div style={{ display: "flex", gap: 5 }}>
                <button
                  className="crystal-btn sm primary"
                  onClick={() => setSimPlaying((p) => !p)}
                >
                  {simPlaying ? "⏸ 일시정지" : "▶ 재생"}
                </button>
                <button
                  className="crystal-btn sm"
                  onClick={() => setSimSpeed((s) => (s === 1 ? 2 : s === 2 ? 4 : 1))}
                >
                  {simSpeed}x
                </button>
                <button
                  className={`crystal-btn sm ${showSimEvents ? "primary" : ""}`}
                  onClick={() => setShowSimEvents((v) => !v)}
                >
                  이벤트 ({simResult.events.length})
                </button>
                <button
                  className="crystal-btn sm"
                  disabled={Boolean(busyMsg)}
                  onClick={handleOptimizeSim}
                >
                  AI 배치 최적화
                </button>
                <button
                  className="crystal-btn sm primary"
                  disabled={Boolean(busyMsg)}
                  onClick={handleEvolveSim}
                  title="초기 100개 무작위 배치 → 상위 10개 × 9개 돌연변이(10+90) 진화"
                >
                  🧬 진화 (100→10×9)
                </button>
                <button
                  className="crystal-btn sm"
                  onClick={() => {
                    setSimPlaying(false);
                    setSimResult(null);
                  }}
                >
                  닫기
                </button>
              </div>
            </div>
            <input
              className="crystal-range"
              type="range"
              min={0}
              max={Math.max(0, simResult.frames.length - 1)}
              value={simFrameIdx}
              onChange={(e) => {
                setSimPlaying(false);
                setSimFrameIdx(Number(e.target.value));
              }}
              style={{ width: "100%" }}
            />
            <div style={{ fontSize: 11, color: "#a8a29e" }}>
              진단: {simResult.bottleneck_summary_kr} (소요 {simResult.duration_sec}s · 아군 퇴각{" "}
              {simResult.ally_deaths}회)
            </div>
            {evoResult && evoResult.history.length > 0 && (
              <div
                style={{
                  marginTop: 4,
                  padding: "8px 10px",
                  border: "1px solid rgba(250,204,21,0.32)",
                  background: "rgba(20,18,12,0.86)",
                  fontSize: 10.5,
                  color: "#e7e5e4",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <b style={{ color: "#fde047" }}>
                      🧬 진화 난이도 판정 ({evoResult.population_size}개체 → 상위 {evoResult.elite_count} ×{" "}
                      {evoResult.offspring_per_elite}변이)
                    </b>
                    {evoResult.difficulty && (
                      <span
                        style={{
                          padding: "2px 7px",
                          fontWeight: 700,
                          fontSize: 11,
                          border: "1px solid",
                          borderColor:
                            evoResult.difficulty.grade === "TRIVIAL" || evoResult.difficulty.grade === "EASY"
                              ? "rgba(74,222,128,0.65)"
                              : evoResult.difficulty.grade === "NORMAL"
                              ? "rgba(250,204,21,0.65)"
                              : evoResult.difficulty.grade === "HARD"
                              ? "rgba(251,146,60,0.7)"
                              : "rgba(251,113,133,0.75)",
                          background:
                            evoResult.difficulty.grade === "TRIVIAL" || evoResult.difficulty.grade === "EASY"
                              ? "rgba(20,83,45,0.45)"
                              : evoResult.difficulty.grade === "NORMAL"
                              ? "rgba(113,63,18,0.45)"
                              : evoResult.difficulty.grade === "HARD"
                              ? "rgba(124,45,18,0.45)"
                              : "rgba(136,19,55,0.45)",
                          color:
                            evoResult.difficulty.grade === "TRIVIAL" || evoResult.difficulty.grade === "EASY"
                              ? "#86efac"
                              : evoResult.difficulty.grade === "NORMAL"
                              ? "#fde047"
                              : evoResult.difficulty.grade === "HARD"
                              ? "#fdba74"
                              : "#fda4af",
                        }}
                      >
                        {evoResult.difficulty.label_kr} · {evoResult.difficulty.difficulty_score.toFixed(1)}/100
                      </span>
                    )}
                  </div>
                  <span style={{ color: "#a8a29e" }}>
                    총 시뮬 {evoResult.total_evals}회 (캐시 {evoResult.cache_hits}) · {evoResult.elapsed_sec}s
                  </span>
                </div>

                {evoResult.difficulty && (
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(125px, 1fr))",
                      gap: 5,
                    }}
                  >
                    <div style={{ padding: "4px 6px", background: "rgba(12,12,16,0.75)", border: "1px solid rgba(255,255,255,0.08)" }}>
                      <div style={{ color: "#a8a29e", fontSize: 9.5 }}>최대 동시 3★ 개체</div>
                      <b style={{ color: "#86efac", fontSize: 12 }}>
                        {evoResult.difficulty.max_concurrent_3star} / {evoResult.population_size}
                      </b>
                      <span style={{ color: "#a8a29e", fontSize: 9.5 }}>
                        {" "}(고유 {evoResult.difficulty.peak_unique_3star}종)
                      </span>
                    </div>
                    <div style={{ padding: "4px 6px", background: "rgba(12,12,16,0.75)", border: "1px solid rgba(255,255,255,0.08)" }}>
                      <div style={{ color: "#a8a29e", fontSize: 9.5 }}>
                        임계치({evoResult.difficulty.threshold_count}개) 도달
                      </div>
                      <b style={{ color: evoResult.difficulty.threshold_reached ? "#fde047" : "#fb923c", fontSize: 12 }}>
                        {evoResult.difficulty.threshold_reached
                          ? `Gen ${evoResult.difficulty.threshold_gen}`
                          : "미달 (포화)"}
                      </b>
                    </div>
                    <div style={{ padding: "4px 6px", background: "rgba(12,12,16,0.75)", border: "1px solid rgba(255,255,255,0.08)" }}>
                      <div style={{ color: "#a8a29e", fontSize: 9.5 }}>초기 무작위 3★ (Gen 0)</div>
                      <b style={{ color: "#e7e5e4", fontSize: 12 }}>
                        {evoResult.difficulty.gen0_3star_count} / {evoResult.population_size}
                      </b>
                    </div>
                    <div style={{ padding: "4px 6px", background: "rgba(12,12,16,0.75)", border: "1px solid rgba(255,255,255,0.08)" }}>
                      <div style={{ color: "#a8a29e", fontSize: 9.5 }}>최초 3★ 발견 / 종료</div>
                      <b style={{ color: "#e7e5e4", fontSize: 11.5 }}>
                        {evoResult.difficulty.first_3star_gen !== null
                          ? `Gen ${evoResult.difficulty.first_3star_gen}`
                          : "미발견"}
                        {" · "}
                        {evoResult.stop_reason === "threshold_reached"
                          ? "임계 도달"
                          : evoResult.stop_reason === "plateau_saturated"
                          ? "포화 수렴"
                          : "최대 세대"}
                      </b>
                    </div>
                  </div>
                )}

                <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                  {evoResult.history.map((g) => {
                    const pct = Math.round((g.three_star_count / Math.max(1, g.population_size)) * 100);
                    return (
                      <span
                        key={g.generation}
                        style={{
                          padding: "2px 6px",
                          border:
                            g.three_star_count >= (evoResult.difficulty?.threshold_count ?? 70)
                              ? "1px solid rgba(250,204,21,0.7)"
                              : g.three_star_count > 0
                              ? "1px solid rgba(74,222,128,0.45)"
                              : "1px solid rgba(255,255,255,0.14)",
                          background:
                            g.three_star_count > 0 ? "rgba(20,83,45,0.32)" : "rgba(18,18,22,0.8)",
                          color: g.three_star_count > 0 ? "#86efac" : "#d6d3d1",
                        }}
                      >
                        Gen {g.generation}: 3★ <b>{g.three_star_count}</b>/{g.population_size} ({pct}%) · 클리어{" "}
                        {g.cleared_count} · 최고 {g.best_stars}★ {g.best_kills}/{g.total_enemies}
                      </span>
                    );
                  })}
                </div>
              </div>
            )}
            {showSimEvents && (
              <div
                style={{
                  maxHeight: 110,
                  overflowY: "auto",
                  borderTop: "1px solid rgba(250,204,21,0.18)",
                  paddingTop: 5,
                  display: "flex",
                  flexDirection: "column",
                  gap: 3,
                  fontSize: 11,
                }}
              >
                {simResult.events
                  .filter((ev) => ev.time_sec <= currentSimFrame.time_sec + 0.5)
                  .slice(-24)
                  .reverse()
                  .map((ev, i) => (
                    <div key={i} style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
                      <span>
                        <b style={{ color: "#fde047" }}>{ev.time_sec.toFixed(1)}s</b> [{ev.kind}]{" "}
                        <b>{ev.actor}</b> — {ev.detail}
                      </span>
                      <span style={{ color: "#78716c" }}>
                        ({ev.pos[0]},{ev.pos[1]})
                      </span>
                    </div>
                  ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right: 4-Tab Full Tactical Panel */}
      <div className="crystal-panel scroll-col" style={{ gap: 10 }}>
        <div className="subtab-bar">
          <button
            className={`subtab-btn ${rightTab === "ai" ? "active" : ""}`}
            onClick={() => setRightTab("ai")}
          >
            편성·배치·평가
          </button>
          <button
            className={`subtab-btn ${rightTab === "patterns" ? "active" : ""}`}
            onClick={() => setRightTab("patterns")}
          >
            3×3·4×3 패턴
          </button>
          <button
            className={`subtab-btn ${rightTab === "active" ? "active" : ""}`}
            onClick={() => setRightTab("active")}
          >
            능동학습·모델
          </button>
          <button
            className={`subtab-btn ${rightTab === "enemies" ? "active" : ""}`}
            onClick={() => setRightTab("enemies")}
          >
            적도감·타일
          </button>
        </div>

        {/* SUBTAB 1: AI Squad, 10-Gate Simplex Breakdown, Manual Placement & Record Save */}
        {rightTab === "ai" && (
          <div className="scroll-list" style={{ gap: 10 }}>
            {(minSpec || squadEval) && (
              <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="stat-label">
                    {squadEval ? "사용자 편성 10-게이트 평가" : "Simplex 최소 스펙 추론"}
                  </span>
                  <b style={{ color: "#fde047" }}>
                    클리어율 {(((squadEval?.clear_prob ?? minSpec?.clear_prob) || 0) * 100).toFixed(1)}%
                  </b>
                </div>
                <div style={{ fontSize: 11, color: "#fb923c" }}>
                  최약 병목: {squadEval?.bottleneck_gate_name || minSpec?.bottleneck_gate_name || "-"}
                </div>
                {activeGates.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 2 }}>
                    {activeGates.map((g) => {
                      const pct = Math.max(0, Math.min(100, g.ratio * 65));
                      const ok = g.margin >= 0;
                      return (
                        <div key={g.gate_idx}>
                          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10 }}>
                            <span style={{ color: "#d6d3d1" }}>{g.gate_name}</span>
                            <span style={{ color: ok ? "#4ade80" : "#fb7185", fontWeight: 700 }}>
                              {g.ratio.toFixed(2)}x ({g.margin >= 0 ? "+" : ""}
                              {g.margin.toFixed(2)})
                            </span>
                          </div>
                          <div className="bar-track" style={{ height: 5, marginTop: 1 }}>
                            <div
                              className="bar-fill"
                              style={{
                                width: `${pct}%`,
                                background: ok
                                  ? "linear-gradient(90deg,#15803d,#4ade80)"
                                  : "linear-gradient(90deg,#9f1239,#fb7185)",
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {patternRec && (
              <div className="stat-box">
                <div className="stat-label">패턴 전용 추론</div>
                <div style={{ fontSize: 11.5, marginTop: 3 }}>{patternRec.summary_kr}</div>
              </div>
            )}

            {/* Recommendation Constraints: Max Squad Size + Required Operators */}
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 7 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <b style={{ color: "#fde047", fontSize: 12 }}>편성 추천 조건</b>
                  <label
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 4,
                      fontSize: 10.5,
                      color: verifyWithSim ? "#4ade80" : "#a8a29e",
                      cursor: "pointer",
                    }}
                    title="추천 결과를 전투 시뮬레이터로 직접 검증하고 미달 시 대체 조합·배치를 탐색합니다"
                  >
                    <input
                      type="checkbox"
                      checked={verifyWithSim}
                      onChange={(e) => setVerifyWithSim(e.target.checked)}
                    />
                    시뮬 검증
                  </label>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  <span style={{ fontSize: 11, color: "#a8a29e" }}>최대 인원:</span>
                  {[2, 4, 6, 8, 12].map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      className={`crystal-btn sm ${maxSquadSize === preset ? "primary" : ""}`}
                      style={{ padding: "2px 6px", fontSize: 10.5 }}
                      onClick={() => setMaxSquadSize(preset)}
                    >
                      {preset}
                    </button>
                  ))}
                  <input
                    aria-label="최대 편성 인원"
                    type="number"
                    className="crystal-input"
                    min={1}
                    max={12}
                    value={maxSquadSize}
                    style={{ width: 46, padding: "2px 5px", fontSize: 11, textAlign: "center" }}
                    onChange={(e) => {
                      const v = Math.max(1, Math.min(12, Number(e.target.value) || 1));
                      setMaxSquadSize(v);
                    }}
                  />
                </div>
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                <span style={{ fontSize: 11, color: "#d6d3d1" }}>
                  필수 포함 오퍼레이터 ({requiredOps.length}/{maxSquadSize})
                </span>
                <div style={{ display: "flex", gap: 4 }}>
                  {squad.length > 0 && (
                    <button
                      type="button"
                      className="crystal-btn sm"
                      style={{ fontSize: 10 }}
                      title="현재 편성된 오퍼레이터를 필수 포함 목록으로 고정"
                      onClick={() => {
                        const pinned = squad.slice(0, maxSquadSize).map((u) => ({
                          char_id: u.char_id,
                          name: u.name,
                          skill_slot: u.skill_slot,
                          skill_slots: u.skill_slot > 0 ? [1, 2, 3].filter((s) => s <= Math.max(3, u.skill_slot)) : [0],
                        }));
                        setRequiredOps(pinned);
                      }}
                    >
                      현재 편성 고정
                    </button>
                  )}
                  {requiredOps.length > 0 && (
                    <button
                      type="button"
                      className="crystal-btn sm"
                      style={{ fontSize: 10 }}
                      onClick={() => setRequiredOps([])}
                    >
                      초기화
                    </button>
                  )}
                </div>
              </div>

              <input
                aria-label="필수 포함 오퍼레이터 검색"
                className="crystal-input"
                placeholder="필수 포함 오퍼 검색 (한글·초성, 예: 실버애쉬, ㅅㅂㅇㅅ)..."
                value={reqOpSearch}
                onChange={(e) => setReqOpSearch(e.target.value)}
              />
              {reqOpSearchRes.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                  {reqOpSearchRes.slice(0, 6).map((op) => {
                    const topSk = op.skills.length ? op.skills[op.skills.length - 1].slot : 0;
                    return (
                      <button
                        key={op.char_id}
                        type="button"
                        className="crystal-btn sm"
                        onClick={() => handleAddRequiredOp(op)}
                      >
                        📌 {op.name} S{topSk}
                      </button>
                    );
                  })}
                </div>
              )}

              {requiredOps.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                  {requiredOps.map((r, rIdx) => {
                    const overCap = rIdx >= maxSquadSize;
                    return (
                      <span
                        key={r.char_id}
                        className="tag-chip"
                        style={{
                          borderColor: overCap ? "rgba(251,113,133,0.65)" : "rgba(250,204,21,0.7)",
                          background: overCap
                            ? "rgba(159,18,57,0.22)"
                            : "rgba(250,204,21,0.16)",
                          color: overCap ? "#fda4af" : "#fef08a",
                          display: "inline-flex",
                          alignItems: "center",
                          gap: 4,
                        }}
                        title={
                          overCap
                            ? `최대 인원(${maxSquadSize}명) 초과로 추천에서 제외됩니다`
                            : "스킬 클릭 시 S1/S2/S3 전환"
                        }
                      >
                        <span>📌 {r.name}</span>
                        <button
                          type="button"
                          style={{
                            background: "transparent",
                            border: "none",
                            color: "inherit",
                            cursor: "pointer",
                            padding: 0,
                            fontWeight: 700,
                            fontSize: 10.5,
                          }}
                          onClick={() => handleCycleRequiredSkill(r.char_id)}
                        >
                          S{r.skill_slot}
                        </button>
                        <button
                          type="button"
                          aria-label={`${r.name} 필수 포함 제거`}
                          style={{
                            background: "transparent",
                            border: "none",
                            color: "inherit",
                            cursor: "pointer",
                            padding: "0 2px",
                            fontSize: 11,
                          }}
                          onClick={() =>
                            setRequiredOps((prev) => prev.filter((x) => x.char_id !== r.char_id))
                          }
                        >
                          ×
                        </button>
                      </span>
                    );
                  })}
                </div>
              )}

              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  className="crystal-btn sm primary"
                  style={{ flex: 1 }}
                  disabled={!detail || Boolean(busyMsg)}
                  onClick={handleMinSpec}
                >
                  맞춤 편성 추천 (최대 {maxSquadSize}명)
                </button>
                <button
                  type="button"
                  className="crystal-btn sm"
                  disabled={!detail || Boolean(busyMsg)}
                  onClick={handlePatternOnly}
                >
                  패턴 추론 ({maxSquadSize}명)
                </button>
              </div>
            </div>

            {/* Custom Squad Editor */}
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4, flexWrap: "wrap" }}>
                <b style={{ color: "#fde047", fontSize: 12 }}>현재 편성 ({squad.length}/{maxSquadSize})</b>
                <div style={{ display: "flex", gap: 4 }}>
                  <button
                    className="crystal-btn sm primary"
                    disabled={squad.length === 0 || Boolean(busyMsg)}
                    onClick={handleEvaluateSquad}
                  >
                    10게이트 평가
                  </button>
                  <button
                    className="crystal-btn sm"
                    disabled={squad.length === 0 || Boolean(busyMsg)}
                    onClick={handleRecommendCustomPlacements}
                  >
                    자동 배치
                  </button>
                  <button
                    className="crystal-btn sm"
                    onClick={() => {
                      setSquad([]);
                      setPlacements([]);
                      setSquadEval(null);
                    }}
                  >
                    비우기
                  </button>
                </div>
              </div>

              <input
                className="crystal-input"
                placeholder="오퍼레이터 추가 검색 (한글·초성)..."
                value={opSearch}
                onChange={(e) => setOpSearch(e.target.value)}
              />
              {opSearchRes.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                  {opSearchRes.slice(0, 6).map((op) => {
                    const topSk = op.skills.length ? op.skills[op.skills.length - 1].slot : 0;
                    return (
                      <button
                        key={op.char_id}
                        className="crystal-btn sm"
                        onClick={() => {
                          if (!squad.some((u) => u.char_id === op.char_id) && squad.length < 12) {
                            setSquad([
                              ...squad,
                              {
                                char_id: op.char_id,
                                name: op.name,
                                skill_slot: topSk,
                                rarity: op.rarity,
                                phase: Math.min(2, op.max_phase),
                                level: Math.min(60, op.max_level),
                              },
                            ]);
                          }
                          setOpSearch("");
                          setOpSearchRes([]);
                        }}
                      >
                        + {op.name} S{topSk}
                      </button>
                    );
                  })}
                </div>
              )}

              <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                {squad.map((u, idx) => {
                  const isPinned = requiredOps.some((r) => r.char_id === u.char_id);
                  return (
                    <span
                      key={u.char_id}
                      className="tag-chip"
                      style={{
                        cursor: "pointer",
                        borderColor:
                          manualMode && manualUnitIdx === idx
                            ? "#fde047"
                            : isPinned
                              ? "rgba(250,204,21,0.65)"
                              : undefined,
                        background:
                          manualMode && manualUnitIdx === idx
                            ? "rgba(250,204,21,0.28)"
                            : isPinned
                              ? "rgba(250,204,21,0.12)"
                              : undefined,
                      }}
                      title={manualMode ? "수동 배치 대상으로 선택" : "클릭 시 편성에서 제거"}
                      onClick={() => {
                        if (manualMode) {
                          setManualUnitIdx(idx);
                        } else {
                          setSquad(squad.filter((x) => x.char_id !== u.char_id));
                          setPlacements(placements.filter((p) => p.char_id !== u.char_id));
                        }
                      }}
                    >
                      {isPinned ? "📌 " : ""}
                      {u.name} S{u.skill_slot} {!manualMode ? "×" : ""}
                    </span>
                  );
                })}
              </div>
            </div>

            {/* Manual Placement Controls */}
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <label className="crystal-check">
                  <input
                    type="checkbox"
                    checked={manualMode}
                    onChange={(e) => setManualMode(e.target.checked)}
                  />
                  <b>클릭 배치 모드</b>
                </label>
                <label className="crystal-check">
                  <input
                    type="checkbox"
                    checked={challengeMode}
                    onChange={(e) => setChallengeMode(e.target.checked)}
                  />
                  강습(CM)
                </label>
              </div>
              <div className="panel-sub" style={{ fontSize: 10.5 }}>
                팁: 하단 독 카드를 3D 타일로 드래그해 에임 배치하거나, 배치된 오퍼를 클릭해 회전/퇴각할 수 있습니다.
              </div>
              {manualMode && (
                <div style={{ display: "flex", gap: 4 }}>
                  {DIR_LABELS.map((dl, dIdx) => (
                    <button
                      key={dl}
                      className={`crystal-btn sm ${manualDir === dIdx ? "primary" : ""}`}
                      style={{ flex: 1 }}
                      onClick={() => setManualDir(dIdx)}
                    >
                      {dl}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Clear Record Save & MAA Copilot Export */}
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <b style={{ color: "#fde047", fontSize: 12 }}>클리어 기록 저장 · Copilot 내보내기</b>
              <input
                className="crystal-input"
                placeholder="전술 메모 (예: 2웨이브 보스 시점 스킬)..."
                value={recordNote}
                onChange={(e) => setRecordNote(e.target.value)}
              />
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                <button
                  className="crystal-btn sm success"
                  style={{ flex: 1 }}
                  disabled={squad.length === 0 || Boolean(busyMsg)}
                  onClick={() => handleSaveRecord(true, 3)}
                >
                  3★ 클리어 저장
                </button>
                <button
                  className="crystal-btn sm danger"
                  style={{ flex: 1 }}
                  disabled={squad.length === 0 || Boolean(busyMsg)}
                  onClick={() => handleSaveRecord(false, 0)}
                >
                  실패(경계) 저장
                </button>
                <button
                  className="crystal-btn sm"
                  disabled={squad.length === 0 || Boolean(busyMsg)}
                  onClick={handleExportCopilot}
                >
                  Copilot JSON
                </button>
              </div>
              {copilotJsonText && (
                <textarea className="crystal-textarea" rows={6} readOnly value={copilotJsonText} />
              )}
            </div>
          </div>
        )}

        {/* SUBTAB 2: 3x3 + 4x3 Multi-Scale Patterns & Similar Stages */}
        {rightTab === "patterns" && (
          <div className="scroll-list" style={{ gap: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div className="panel-sub">
                {detail
                  ? `재현율 ${(detail.patterns.fidelity * 100).toFixed(1)}% · 3×3(${detail.patterns.total_patches_3x3}) + 4×3(${detail.patterns.total_patches_4x3})`
                  : "-"}
              </div>
              <button
                className="crystal-btn sm"
                disabled={Boolean(busyMsg)}
                onClick={handleRebuildCodebook}
              >
                코드북 재학습
              </button>
            </div>

            {detail?.patterns.dominant_motifs.map((m) => {
              const isSel = activeMotif?.motif_id === m.motif_id;
              return (
                <div
                  key={m.motif_id}
                  className={`list-card ${isSel ? "selected" : ""}`}
                  onClick={() => setActiveMotif(isSel ? null : m)}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: `repeat(${m.preview_grid[0]?.length || 3}, 7px)`,
                        gap: 1,
                        padding: 2,
                        background: "#070709",
                        border: "1px solid rgba(250,204,21,0.28)",
                      }}
                    >
                      {m.preview_grid.flat().map((sym, i) => (
                        <div
                          key={i}
                          style={{ width: 7, height: 7, background: SYM_COLOR[sym] || "#333" }}
                        />
                      ))}
                    </div>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 12, color: "#fafaf9" }}>
                        {m.name_kr}
                      </div>
                      <div style={{ fontSize: 10.5, color: "#a8a29e" }}>{m.tactical_role_hint}</div>
                    </div>
                  </div>
                  <div style={{ textAlign: "right", flexShrink: 0 }}>
                    <span className={`tag-chip ${m.scale_label === "4×3" ? "scale-4x3" : ""}`}>
                      {m.scale_label}
                    </span>
                    <div style={{ fontSize: 10.5, color: "#fde047", marginTop: 2 }}>
                      {(m.share_ratio * 100).toFixed(0)}% ({m.patch_count})
                    </div>
                  </div>
                </div>
              );
            })}

            {detail && detail.patterns.similar_stages.length > 0 && (
              <div style={{ borderTop: "1px solid rgba(250,204,21,0.18)", paddingTop: 8 }}>
                <div style={{ fontWeight: 800, color: "#fde047", fontSize: 12, marginBottom: 6 }}>
                  구조가 유사한 스테이지 (클릭 이동)
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                  {detail.patterns.similar_stages.map((ss) => (
                    <div
                      key={ss.stage_id}
                      className="list-card"
                      onClick={() => setSelectedStageId(ss.stage_id)}
                    >
                      <div>
                        <b style={{ color: "#fde047" }}>{ss.stage_code}</b> {ss.stage_name}
                      </div>
                      <span className="tag-chip">{(ss.pattern_similarity * 100).toFixed(0)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* SUBTAB 3: Active Learning & Simplex Model */}
        {rightTab === "active" && (
          <div className="scroll-list" style={{ gap: 10 }}>
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <b style={{ color: "#fde047", fontSize: 12 }}>Simplex 클리어 예측 모델</b>
              <div className="panel-sub">
                저장된 클리어/실패 경계 기록으로 병목 게이트 모델을 학습하거나 물리 사전으로 되돌립니다.
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  className="crystal-btn sm primary"
                  style={{ flex: 1 }}
                  disabled={Boolean(busyMsg)}
                  onClick={handleTrainSimplex}
                >
                  모델 재학습
                </button>
                <button
                  className="crystal-btn sm danger"
                  disabled={Boolean(busyMsg)}
                  onClick={handleResetSimplex}
                >
                  물리 초기화
                </button>
              </div>
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <b style={{ color: "#fde047", fontSize: 12 }}>능동 학습 실험 질의</b>
              <button
                className="crystal-btn sm primary"
                disabled={Boolean(busyMsg)}
                onClick={handleLoadActiveLearning}
              >
                질의 생성
              </button>
            </div>

            {alQueries.length === 0 ? (
              <div className="panel-sub">
                질의 생성 버튼을 누르면 정보 이득(Info Gain)이 가장 큰 경계 실험 편성을 제안합니다.
              </div>
            ) : (
              alQueries.map((q) => (
                <div
                  key={q.query_id}
                  className="list-card"
                  style={{ flexDirection: "column", alignItems: "stretch", gap: 6, cursor: "default" }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <b style={{ color: "#fde047" }}>
                      [{q.stage_code}] {q.probe_kind}
                    </b>
                    <span className="tag-chip">
                      Gain {q.info_gain.toFixed(2)} · P={(q.clear_prob * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div style={{ fontSize: 11, color: "#d6d3d1" }}>{q.reason_kr}</div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {q.members.map((m) => (
                      <span key={m.loadout_id} className="tag-chip">
                        {m.name} S{m.skill_slot}
                      </span>
                    ))}
                  </div>
                  <button
                    className="crystal-btn sm"
                    onClick={() => {
                      if (q.stage_id !== selectedStageId) {
                        setSelectedStageId(q.stage_id);
                      }
                      setPlacements(q.placements);
                      setSquad(
                        q.members.map((m) => ({
                          char_id: m.char_id,
                          name: m.name,
                          skill_slot: m.skill_slot,
                          rarity: m.rarity,
                          phase: 2,
                          level: 60,
                        }))
                      );
                      setRightTab("ai");
                    }}
                  >
                    이 실험 편성·배치 맵에 적용
                  </button>
                </div>
              ))
            )}
          </div>
        )}

        {/* SUBTAB 4: Rich Enemy Handbook & Tile Info/Comments */}
        {rightTab === "enemies" && (
          <div className="scroll-list" style={{ gap: 10 }}>
            <div>
              <div style={{ fontWeight: 800, color: "#fde047", fontSize: 12, marginBottom: 6 }}>
                등장 적 도감 ({detail?.enemies.length || 0}종 · 클릭 시 상세 기믹)
              </div>
              <table className="crystal-table">
                <thead>
                  <tr>
                    <th>적 이름</th>
                    <th>수</th>
                    <th>HP / ATK</th>
                    <th>DEF / RES</th>
                  </tr>
                </thead>
                <tbody>
                  {detail?.enemies.map((e) => {
                    const isSel = selectedEnemy?.enemy_id === e.enemy_id;
                    return (
                      <tr
                        key={e.enemy_id}
                        style={{
                          cursor: "pointer",
                          background: isSel ? "rgba(250,204,21,0.16)" : undefined,
                        }}
                        onClick={() => setSelectedEnemy(isSel ? null : e)}
                      >
                        <td>
                          {e.level_type === "BOSS" && (
                            <span className="tag-chip scale-4x3" style={{ marginRight: 4 }}>
                              BOSS
                            </span>
                          )}
                          {e.level_type === "ELITE" && (
                            <span className="tag-chip" style={{ marginRight: 4 }}>
                              정예
                            </span>
                          )}
                          {e.name}
                        </td>
                        <td>{e.count}</td>
                        <td>
                          {Math.round(e.max_hp)} / {Math.round(e.atk)}
                        </td>
                        <td>
                          {Math.round(e.defense)} / {Math.round(e.magic_resistance)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Rich Enemy Handbook Detail Card (format_enemy_detail_html parity) */}
            {selectedEnemy && (
              <div
                className="stat-box"
                style={{
                  borderColor: "rgba(250,204,21,0.45)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 5,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <b style={{ color: selectedEnemy.level_type === "BOSS" ? "#fb7185" : "#fde047" }}>
                    [{selectedEnemy.level_type}] {selectedEnemy.name} (×{selectedEnemy.count})
                  </b>
                  <span style={{ fontSize: 10, color: "#78716c" }}>{selectedEnemy.enemy_id}</span>
                </div>
                <div style={{ fontSize: 11, color: "#d6d3d1" }}>
                  HP <b>{selectedEnemy.max_hp.toLocaleString()}</b> · ATK{" "}
                  <b>{selectedEnemy.atk.toLocaleString()}</b> · DEF{" "}
                  <b>{selectedEnemy.defense}</b> · RES <b>{selectedEnemy.magic_resistance}</b>
                </div>
                <div style={{ fontSize: 10.5, color: "#a8a29e" }}>
                  {selectedEnemy.motion === "FLY" ? "비행" : "지상"}/{selectedEnemy.apply_way} · 공속{" "}
                  {selectedEnemy.base_attack_time}s · 이속 {selectedEnemy.move_speed} · 무게{" "}
                  {selectedEnemy.mass_level} · 사거리 {selectedEnemy.range_radius} · LP -
                  {selectedEnemy.life_point_reduce}
                </div>
                {(selectedEnemy.gimmick_tags?.length > 0 || selectedEnemy.immunities?.length > 0) && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {selectedEnemy.gimmick_tags?.map((t) => (
                      <span key={t} className="tag-chip">
                        {t}
                      </span>
                    ))}
                    {selectedEnemy.immunities?.map((im) => (
                      <span key={im} className="tag-chip scale-4x3">
                        {im}
                      </span>
                    ))}
                  </div>
                )}
                {selectedEnemy.sim_notes?.length > 0 && (
                  <div style={{ fontSize: 10.5, color: "#4ade80" }}>
                    ⚙ 시뮬 반영: {selectedEnemy.sim_notes.join(" · ")}
                  </div>
                )}
                {selectedEnemy.abilities?.length > 0 && (
                  <div style={{ fontSize: 11, lineHeight: 1.45, marginTop: 2 }}>
                    <div style={{ color: "#38bdf8", fontWeight: 700 }}>특수 기믹 / 능력</div>
                    {selectedEnemy.abilities.map((ab, idx) => (
                      <div
                        key={idx}
                        style={{
                          marginTop: 2,
                          color:
                            ab.text_format === "SILENCE"
                              ? "#86efac"
                              : ab.text_format === "TITLE"
                              ? "#fef08a"
                              : "#e7e5e4",
                          fontWeight: ab.text_format === "TITLE" ? 700 : 400,
                        }}
                      >
                        {ab.text_format === "SILENCE" ? "• [침묵 가능] " : "• "}
                        {ab.text}
                      </div>
                    ))}
                  </div>
                )}
                {selectedEnemy.description && (
                  <div
                    style={{
                      fontSize: 10.5,
                      color: "#a8a29e",
                      borderTop: "1px solid rgba(250,204,21,0.16)",
                      paddingTop: 4,
                    }}
                  >
                    {selectedEnemy.description}
                  </div>
                )}
              </div>
            )}

            <div style={{ borderTop: "1px solid rgba(250,204,21,0.2)", paddingTop: 8 }}>
              <div className="panel-heading" style={{ marginBottom: 6 }}>
                <h3 className="panel-title" style={{ fontSize: 13 }}>
                  타일 정보 · 코멘트 {selectedTile ? `(${selectedTile.row}, ${selectedTile.col})` : ""}
                </h3>
                <span className="panel-sub">로컬 저장</span>
              </div>
              {!selectedTile ? (
                <div className="panel-sub">맵 타일을 클릭하면 상세 위험도와 코멘트를 확인합니다.</div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div style={{ fontSize: 11, color: "#d6d3d1" }}>
                    타일{" "}
                    <b>
                      {detail?.tile_info?.[selectedTile.tile_key]?.name || selectedTile.tile_key}
                    </b>{" "}
                    · 배치 <b>{selectedTile.buildable_type}</b> · 위험도{" "}
                    <b>{(selectedTile.danger * 100).toFixed(0)}%</b> (위협{" "}
                    {(selectedTile.threat * 100).toFixed(0)} / 노출{" "}
                    {(selectedTile.exposure * 100).toFixed(0)})
                  </div>
                  <div style={{ display: "flex", gap: 4 }}>
                    <select
                      className="crystal-select"
                      value={noteTag}
                      onChange={(e) => setNoteTag(e.target.value)}
                      style={{ width: 88, padding: "5px 6px" }}
                    >
                      <option value="💡기믹">💡기믹</option>
                      <option value="⚠️위험">⚠️위험</option>
                      <option value="🛡️저지">🛡️저지</option>
                      <option value="😂드립">😂드립</option>
                    </select>
                    <input
                      className="crystal-input"
                      style={{ flex: 1 }}
                      placeholder="이 타일의 팁/메모..."
                      value={noteInput}
                      onChange={(e) => setNoteInput(e.target.value)}
                      onKeyDown={(e) => e.key === "Enter" && handleAddNote()}
                    />
                    <button className="crystal-btn sm primary" onClick={handleAddNote}>
                      등록
                    </button>
                  </div>
                  {activeTileNotes.map((n) => (
                    <div key={n.id} className="list-card" style={{ cursor: "default" }}>
                      <div>
                        <span className="tag-chip" style={{ marginRight: 6 }}>
                          {n.tag}
                        </span>
                        {n.text}
                      </div>
                      <span style={{ fontSize: 10, color: "#78716c" }}>{n.createdAt}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
