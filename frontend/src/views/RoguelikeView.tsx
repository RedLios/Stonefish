import React, { useEffect, useMemo, useState } from "react";
import {
  api,
  type OperatorItem,
  type RoguelikeDraftResponse,
  type RoguelikeRelicAggResponse,
  type RoguelikeTopicDetail,
  type RoguelikeTopicSummary,
} from "../api/client";
import type { IncomingIsContext } from "./MapViewerView";
import { getUrlParam, updateUrlParams } from "../utils/urlState";

type RoguelikeRelicItem = RoguelikeTopicDetail["relics"][number];

const TICKET_PROFS = [
  { id: "ALL", label: "전체 모집권" },
  { id: "PIONEER", label: "뱅가드" },
  { id: "WARRIOR", label: "가드" },
  { id: "TANK", label: "디펜더" },
  { id: "SNIPER", label: "스나이퍼" },
  { id: "CASTER", label: "캐스터" },
  { id: "MEDIC", label: "메딕" },
  { id: "SUPPORT", label: "서포터" },
  { id: "SPECIAL", label: "스페셜리스트" },
];

function isDummyOrInternalRelic(r: RoguelikeRelicItem): boolean {
  const name = (r.name || "").trim();
  const usage = (r.usage || "").trim();
  if (!name) return true;
  if (name.includes("더미") || usage.includes("더미")) return true;
  if (name.startsWith("((") || usage.startsWith("((")) return true;
  if (/엔딩\d+\s*SP\s*스테이지/i.test(name) || /기믹\s*아이템/.test(usage) && name.includes("((")) {
    return true;
  }
  return false;
}

interface DraftUnit {
  char_id: string;
  name: string;
  rarity: number;
  phase: number;
  skill_slot: number;
}

export const RoguelikeView: React.FC<{
  onOpenStageInMap?: (stageId: string, isCtx: IncomingIsContext) => void;
  onSendSquadToMap?: (stageId: string, squadSpecs: string[], isCtx: IncomingIsContext) => void;
  advancedMode?: boolean;
}> = ({ onOpenStageInMap, onSendSquadToMap, advancedMode = false }) => {
  const [topics, setTopics] = useState<RoguelikeTopicSummary[]>([]);
  const [topicId, setTopicId] = useState<string>("");
  const [detail, setDetail] = useState<RoguelikeTopicDetail | null>(null);

  const [grade, setGrade] = useState(0);
  const [ingots, setIngots] = useState(0);
  const [stageFilter, setStageFilter] = useState<"ALL" | "BOSS" | "EMERGENCY">("ALL");
  const [stageQuery, setStageQuery] = useState("");
  const [selectedStageIds, setSelectedStageIds] = useState<string[]>([]);

  const [relicQuery, setRelicQuery] = useState("");
  const [relicFilter, setRelicFilter] = useState<"ALL" | "BAND" | "RELIC">("ALL");
  const [showDummyRelics, setShowDummyRelics] = useState(false);
  const [selectedRelics, setSelectedRelics] = useState<string[]>([]);
  const [relicAgg, setRelicAgg] = useState<RoguelikeRelicAggResponse | null>(null);

  // Draft Copilot state
  const [ticketProf, setTicketProf] = useState("ALL");
  const [hope, setHope] = useState(6);
  const [squad, setSquad] = useState<DraftUnit[]>([]);
  const [opQuery, setOpQuery] = useState("");
  const [opRes, setOpRes] = useState<OperatorItem[]>([]);
  const [draftRes, setDraftRes] = useState<RoguelikeDraftResponse | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .roguelikeTopics()
      .then((res) => {
        setTopics(res.topics);
        if (res.topics.length > 0) {
          const savedTopic = getUrlParam("topic");
          const matched = savedTopic && res.topics.find((t) => t.topic_id === savedTopic);
          setTopicId(matched ? matched.topic_id : res.topics[res.topics.length - 1].topic_id);
        }
      })
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (!topicId) return;
    updateUrlParams({ topic: topicId });
    setError("");
    setSelectedRelics([]);
    setRelicAgg(null);
    setDraftRes(null);
    api
      .roguelikeTopicDetail(topicId)
      .then((d) => {
        setDetail(d);
        setGrade((prev) => Math.min(prev, d.topic.max_grade));
        const boss = d.stages.find((s) => s.is_boss) || d.stages[0];
        setSelectedStageIds(boss ? [boss.stage_id] : []);
      })
      .catch((e) => setError(String(e)));
  }, [topicId]);

  useEffect(() => {
    if (!topicId || selectedRelics.length === 0) {
      setRelicAgg(null);
      return;
    }
    api
      .aggregateRelics(topicId, selectedRelics, ingots)
      .then(setRelicAgg)
      .catch(() => {});
  }, [topicId, selectedRelics, ingots]);

  useEffect(() => {
    if (!opQuery.trim()) {
      setOpRes([]);
      return;
    }
    const id = setTimeout(() => {
      api
        .operators(opQuery, "ALL", 10)
        .then((res) => setOpRes(res.items))
        .catch(() => {});
    }, 140);
    return () => clearTimeout(id);
  }, [opQuery]);

  const filteredStages = useMemo(() => {
    if (!detail) return [];
    const q = stageQuery.trim().toLowerCase();
    const list = detail.stages.filter((s) => {
      if (stageFilter === "BOSS" && !s.is_boss) return false;
      if (stageFilter === "EMERGENCY" && !s.is_emergency) return false;
      if (q && !`${s.code} ${s.name} ${s.stage_id}`.toLowerCase().includes(q)) return false;
      return true;
    });
    // Bubble selected target stages to the top for instant visibility
    return [...list].sort((a, b) => {
      const aSel = selectedStageIds.includes(a.stage_id) ? 1 : 0;
      const bSel = selectedStageIds.includes(b.stage_id) ? 1 : 0;
      return bSel - aSel;
    });
  }, [detail, stageFilter, stageQuery, selectedStageIds]);

  const hiddenDummyCount = useMemo(() => {
    if (!detail) return 0;
    return detail.relics.filter(isDummyOrInternalRelic).length;
  }, [detail]);

  const filteredRelics = useMemo(() => {
    if (!detail) return [];
    const q = relicQuery.trim().toLowerCase();
    const list = detail.relics.filter((r) => {
      if ((!advancedMode || !showDummyRelics) && isDummyOrInternalRelic(r)) return false;
      if (relicFilter === "BAND" && !r.is_band) return false;
      if (relicFilter === "RELIC" && r.is_band) return false;
      if (q && !`${r.name} ${r.usage} ${r.relic_id}`.toLowerCase().includes(q)) return false;
      return true;
    });
    // Sort selected first, then bands first when viewing ALL
    return [...list].sort((a, b) => {
      const aSel = selectedRelics.includes(a.relic_id) ? 2 : a.is_band ? 1 : 0;
      const bSel = selectedRelics.includes(b.relic_id) ? 2 : b.is_band ? 1 : 0;
      return bSel - aSel;
    });
  }, [detail, relicFilter, relicQuery, showDummyRelics, selectedRelics, advancedMode]);

  const toggleStage = (sid: string) => {
    setSelectedStageIds((prev) =>
      prev.includes(sid) ? prev.filter((x) => x !== sid) : [...prev, sid]
    );
  };

  const toggleRelic = (rid: string) => {
    setSelectedRelics((prev) =>
      prev.includes(rid) ? prev.filter((x) => x !== rid) : [...prev, rid]
    );
  };

  const handleRunDraft = async () => {
    if (!topicId || selectedStageIds.length === 0) {
      setError("최소 1개 이상의 목표 스테이지를 선택하세요.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const res = await api.recommendRoguelikeDraft({
        topic_id: topicId,
        stage_ids: selectedStageIds,
        tickets: [ticketProf],
        squad: squad.map((u) => ({
          char_id: u.char_id,
          phase: u.phase,
          skill_slot: u.skill_slot,
        })),
        hope,
        grade,
        relic_ids: selectedRelics,
        ingots,
        top_k: 12,
      });
      setDraftRes(res);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };

  const applyPick = (p: RoguelikeDraftResponse["picks"][number]) => {
    setHope((h) => Math.max(0, h - p.hope_cost));
    setSquad((prev) => {
      const idx = prev.findIndex((u) => u.char_id === p.char_id);
      if (idx >= 0) {
        const next = [...prev];
        next[idx] = { ...next[idx], phase: p.target_phase };
        return next;
      }
      return [
        ...prev,
        {
          char_id: p.char_id,
          name: p.name,
          rarity: p.rarity,
          phase: p.target_phase,
          skill_slot: p.target_phase >= 2 ? 3 : 2,
        },
      ];
    });
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 0, height: "100%", minHeight: 0 }}>
      {/* Top Controls Bar */}
      <div
        className="sf-panel"
        style={{
          padding: "9px 12px",
          display: "flex",
          flexWrap: "wrap",
          gap: 10,
          alignItems: "center",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <b style={{ color: "#fde047" }}>통합전략 테마:</b>
          <select
            className="sf-select"
            value={topicId}
            onChange={(e) => setTopicId(e.target.value)}
          >
            {topics.map((t) => (
              <option key={t.topic_id} value={t.topic_id}>
                [{t.short_code}] {t.name} (맵 {t.stage_count} · 유물 {t.relic_count})
              </option>
            ))}
          </select>
        </div>

        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
          <span style={{ color: "var(--text-muted)" }}>승천 난이도:</span>
          <b style={{ color: "#fde047", minWidth: 26 }}>{grade}승</b>
          <input
            className="sf-range"
            type="range"
            min={0}
            max={detail?.topic.max_grade || 15}
            value={grade}
            onChange={(e) => setGrade(Number(e.target.value))}
          />
        </label>

        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
          <span style={{ color: "var(--text-muted)" }}>오리지늄 각뿔:</span>
          <input
            className="sf-input"
            type="number"
            min={0}
            max={500}
            value={ingots}
            style={{ width: 68, padding: "4px 6px" }}
            onChange={(e) => setIngots(Math.max(0, Number(e.target.value) || 0))}
          />
        </label>

        <div style={{ marginLeft: "auto", display: "flex", gap: 6 }}>
          <span className="sf-pill">목표 맵 {selectedStageIds.length}개</span>
          <span className="sf-pill">선택 유물 {selectedRelics.length}개</span>
        </div>
      </div>

      {error && <div className="status-banner error">{error}</div>}

      {/* Responsive 3-Column Hub + Draft Copilot */}
      <div
        className="split-3"
        style={{
          flex: 1,
          gridTemplateColumns: "minmax(225px, 265px) minmax(235px, 280px) minmax(0, 1fr)",
        }}
      >
        {/* Col 1: Stages */}
        <div className="sf-panel scroll-col" style={{ gap: 8 }}>
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            <h3 className="panel-title">목표 스테이지</h3>
            <span className="panel-sub">{filteredStages.length}개</span>
          </div>
          <div className="panel-sub" style={{ fontSize: 10.5 }}>
            복수 선택 가능 · 대비할 보스/긴급 맵을 여러 개 선택하세요
          </div>
          <input
            className="sf-input"
            placeholder="맵 이름/코드 검색..."
            value={stageQuery}
            onChange={(e) => setStageQuery(e.target.value)}
          />
          <div style={{ display: "flex", gap: 4 }}>
            {(["ALL", "BOSS", "EMERGENCY"] as const).map((f) => (
              <button
                key={f}
                className={`sf-btn sm ${stageFilter === f ? "primary" : ""}`}
                style={{ flex: 1 }}
                onClick={() => setStageFilter(f)}
              >
                {f === "ALL" ? "전체" : f === "BOSS" ? "보스" : "긴급"}
              </button>
            ))}
          </div>
          <div className="scroll-list">
            {filteredStages.map((s) => {
              const checked = selectedStageIds.includes(s.stage_id);
              return (
                <div
                  key={s.stage_id}
                  className={`list-card ${checked ? "selected" : ""}`}
                  onClick={() => toggleStage(s.stage_id)}
                >
                  <div className="op-info-col">
                    <div style={{ fontWeight: 700, display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap" }}>
                      {s.is_boss && <span className="tag-chip scale-4x3">BOSS</span>}
                      {s.is_emergency && <span className="tag-chip">긴급</span>}
                      <span style={{ color: "#fde047" }}>{s.name || s.code}</span>
                    </div>
                    <div style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                      {s.floor > 0 ? `${s.floor}층 · ` : ""}
                      {s.code}
                    </div>
                  </div>
                  {onOpenStageInMap && (
                    <button
                      className="sf-btn sm"
                      onClick={(e) => {
                        e.stopPropagation();
                        onOpenStageInMap(s.stage_id, {
                          grade,
                          relicIds: selectedRelics,
                          ingots,
                        });
                      }}
                    >
                      맵 보기
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Col 2: Bands & Relics */}
        <div className="sf-panel scroll-col" style={{ gap: 8 }}>
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            <h3 className="panel-title">분대 · 소장품</h3>
            {selectedRelics.length > 0 && (
              <button className="sf-btn sm" onClick={() => setSelectedRelics([])}>
                선택 해제
              </button>
            )}
          </div>
          <input
            className="sf-input"
            placeholder="유물/분대 검색..."
            value={relicQuery}
            onChange={(e) => setRelicQuery(e.target.value)}
          />
          <div style={{ display: "flex", gap: 4 }}>
            {(["ALL", "BAND", "RELIC"] as const).map((f) => (
              <button
                key={f}
                className={`sf-btn sm ${relicFilter === f ? "primary" : ""}`}
                style={{ flex: 1 }}
                onClick={() => setRelicFilter(f)}
              >
                {f === "ALL" ? "전체" : f === "BAND" ? "지휘 분대" : "소장품"}
              </button>
            ))}
          </div>

          {advancedMode && hiddenDummyCount > 0 && (
            <label className="sf-check" style={{ fontSize: 10.5, color: "var(--text-dim)" }}>
              <input
                type="checkbox"
                checked={showDummyRelics}
                onChange={(e) => setShowDummyRelics(e.target.checked)}
              />
              더미/내부 항목 표시 ({hiddenDummyCount}개 숨김)
            </label>
          )}

          {relicAgg && (
            <div className="stat-box" style={{ fontSize: 11 }}>
              <b style={{ color: "#fde047" }}>적용 버프 요약</b>
              <div style={{ marginTop: 3, color: "#d6d3d1" }}>
                배치 +{relicAgg.deploy_limit_bonus} · 초기 DP +{relicAgg.initial_dp_bonus} · 공속 +
                {relicAgg.global_aspd_add}
              </div>
              {relicAgg.summary_lines.slice(0, 4).map((l, i) => (
                <div key={i} style={{ color: "var(--text-muted)", marginTop: 2 }}>
                  • {l}
                </div>
              ))}
            </div>
          )}

          <div className="scroll-list">
            {filteredRelics.slice(0, 140).map((r) => {
              const checked = selectedRelics.includes(r.relic_id);
              return (
                <div
                  key={r.relic_id}
                  className={`list-card ${checked ? "selected" : ""}`}
                  style={{ flexDirection: "column", alignItems: "flex-start", gap: 3 }}
                  onClick={() => toggleRelic(r.relic_id)}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 6, width: "100%" }}>
                    <b style={{ color: checked ? "#fde047" : "#fafaf9", fontSize: 12 }}>{r.name}</b>
                    {r.is_band && <span className="tag-chip">분대</span>}
                  </div>
                  <div style={{ fontSize: 10.5, color: "var(--text-muted)", lineHeight: 1.35 }}>
                    {r.usage}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Col 3: Draft Copilot */}
        <div className="sf-panel scroll-col" style={{ gap: 10 }}>
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            <div>
              <h3 className="panel-title">모집 · 2정예화 픽 코파일럿</h3>
              <div className="panel-sub">
                {advancedMode
                  ? "현재 편성, 희망, 모집권, 유물 버프를 반영해 목표 스테이지 클리어 확률 상승폭(ΔP)이 가장 큰 픽을 계산합니다."
                  : "현재 분대·희망·모집권·소장품 기준으로 목표 스테이지 클리어 확률을 가장 크게 올려주는 오퍼를 추천합니다."}
              </div>
            </div>
            <button
              className="sf-btn primary"
              disabled={loading || selectedStageIds.length === 0}
              onClick={handleRunDraft}
            >
              {loading ? "계산 중..." : "모집·2정 추천 실행"}
            </button>
          </div>

          <div className="toolbar-box" style={{ flexDirection: "column", alignItems: "stretch" }}>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <select
                className="sf-select"
                value={ticketProf}
                onChange={(e) => setTicketProf(e.target.value)}
              >
                {TICKET_PROFS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                <span style={{ color: "var(--text-muted)" }}>보유 희망:</span>
                <input
                  className="sf-input"
                  type="number"
                  min={0}
                  max={40}
                  value={hope}
                  style={{ width: 64, padding: "4px 6px" }}
                  onChange={(e) => setHope(Math.max(0, Number(e.target.value) || 0))}
                />
              </label>
              <input
                className="sf-input"
                placeholder="현재 IS 편성에 오퍼 추가..."
                value={opQuery}
                onChange={(e) => setOpQuery(e.target.value)}
                style={{ flex: 1, minWidth: 150 }}
              />
            </div>

            {opRes.length > 0 && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                {opRes.slice(0, 6).map((op) => (
                  <button
                    key={op.char_id}
                    className="sf-btn sm"
                    onClick={() => {
                      if (!squad.some((u) => u.char_id === op.char_id)) {
                        setSquad([
                          ...squad,
                          {
                            char_id: op.char_id,
                            name: op.name,
                            rarity: op.rarity,
                            phase: op.rarity >= 4 ? 1 : Math.min(1, op.max_phase),
                            skill_slot: Math.min(2, op.skills.length || 1),
                          },
                        ]);
                      }
                      setOpQuery("");
                      setOpRes([]);
                    }}
                  >
                    + {op.rarity}★ {op.name}
                  </button>
                ))}
              </div>
            )}

            <div style={{ display: "flex", flexWrap: "wrap", gap: 5, alignItems: "center" }}>
              <span className="panel-sub">현재 분대({squad.length}):</span>
              {squad.length === 0 ? (
                <span className="panel-sub">비어 있음 (초기 3인 모집부터 추천 가능)</span>
              ) : (
                <>
                  {squad.map((u) => (
                    <span key={u.char_id} className="tag-chip" style={{ gap: 5 }}>
                      <span>
                        {u.name} E{u.phase} S{u.skill_slot}
                      </span>
                      <button
                        style={{
                          background: "none",
                          border: "none",
                          color: "#fde047",
                          cursor: "pointer",
                          padding: 0,
                          fontSize: 10.5,
                          fontWeight: 800,
                        }}
                        title="E1/E2 전환"
                        onClick={() =>
                          setSquad((prev) =>
                            prev.map((x) =>
                              x.char_id === u.char_id ? { ...x, phase: x.phase >= 2 ? 1 : 2 } : x
                            )
                          )
                        }
                      >
                        ↕E
                      </button>
                      <button
                        style={{
                          background: "none",
                          border: "none",
                          color: "#7dd3fc",
                          cursor: "pointer",
                          padding: 0,
                          fontSize: 10.5,
                          fontWeight: 800,
                        }}
                        title="스킬 순환 (S1→S2→S3)"
                        onClick={() =>
                          setSquad((prev) =>
                            prev.map((x) =>
                              x.char_id === u.char_id
                                ? { ...x, skill_slot: (x.skill_slot % 3) + 1 }
                                : x
                            )
                          )
                        }
                      >
                        ↻S
                      </button>
                      <button
                        style={{
                          background: "none",
                          border: "none",
                          color: "#fb7185",
                          cursor: "pointer",
                          padding: 0,
                          fontSize: 11,
                        }}
                        onClick={() => setSquad((prev) => prev.filter((x) => x.char_id !== u.char_id))}
                      >
                        ×
                      </button>
                    </span>
                  ))}
                  {onSendSquadToMap && selectedStageIds.length > 0 && (
                    <button
                      className="sf-btn sm primary"
                      onClick={() =>
                        onSendSquadToMap(
                          selectedStageIds[0],
                          squad.map((u) => `${u.char_id}#S${u.skill_slot}`),
                          { grade, relicIds: selectedRelics, ingots }
                        )
                      }
                    >
                      현재 분대 → 3D 맵/시뮬 적용
                    </button>
                  )}
                  <button className="sf-btn sm" onClick={() => setSquad([])}>
                    비우기
                  </button>
                </>
              )}
            </div>
          </div>

          {!draftRes ? (
            <div className="empty-state-box">
              <div className="empty-state-title">통합전략 모집 · 2정예화 코파일럿 대기 중</div>
              <div className="empty-state-desc">
                1. 좌측에서 대비할 <b>목표 스테이지</b>(보스/긴급)를 선택하세요.
                <br />
                2. 가운데에서 <b>지휘 분대·소장품</b>과 보유 <b>희망·모집권</b>을 맞춘 뒤,
                <br />
                3. 우측 상단 <b>[모집·2정 추천 실행]</b>을 누르면 ΔP 기준 최적 픽을 제안합니다.
              </div>
            </div>
          ) : (
            <>
              <div
                className="stat-box"
                style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}
              >
                <div>
                  <div className="stat-label">
                    기준 클리어 확률 ({draftRes.target_stage_codes.join(", ")})
                  </div>
                  <div className="stat-value">
                    {(draftRes.baseline_clear_prob * 100).toFixed(1)}%
                  </div>
                </div>
                <div style={{ textAlign: "right" }}>
                  <div className="stat-label">{advancedMode ? "현재 핵심 병목" : "현재 취약 항목"}</div>
                  <div style={{ fontWeight: 800, color: "#fb923c", marginTop: 2 }}>
                    {draftRes.baseline_bottleneck_gate || "없음"}
                  </div>
                </div>
              </div>

              <div className="scroll-list">
                {draftRes.picks.map((p, idx) => (
                  <div
                    key={`${p.char_id}-${p.action}-${idx}`}
                    className="list-card"
                    style={{
                      flexDirection: "column",
                      alignItems: "stretch",
                      gap: 6,
                      cursor: "default",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <div className="op-info-col">
                        <span style={{ color: "#fde047", fontWeight: 800, marginRight: 6 }}>
                          #{idx + 1}
                        </span>
                        <span className={`rarity-${p.rarity}`}>{p.rarity}★</span> <b>{p.name}</b>{" "}
                        <span className={`tag-chip ${p.action === "promote" ? "scale-4x3" : ""}`}>
                          {p.action === "promote" ? "2정예화" : "신규 모집"} · E{p.target_phase}{" "}
                          {p.skill_label}
                        </span>{" "}
                        <span className="tag-chip">희망 {p.hope_cost}</span>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                        <span style={{ color: "#4ade80", fontWeight: 800 }}>
                          +{(p.delta_clear_prob * 100).toFixed(1)}%p →{" "}
                          {(p.new_clear_prob * 100).toFixed(1)}%
                        </span>
                        <button className="sf-btn sm primary" onClick={() => applyPick(p)}>
                          픽 반영
                        </button>
                      </div>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.min(100, p.new_clear_prob * 100)}%` }}
                      />
                    </div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{p.reason}</div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
