import React, { useEffect, useState } from "react";
import { api, type NextOpResponse, type OperatorItem, type StageListItem } from "../api/client";
import { getUrlParam, updateUrlParams } from "../utils/urlState";

interface Props {
  onSendToMap?: (stageId: string, squadSpecs: string[]) => void;
  advancedMode?: boolean;
}

export const SynergyLabView: React.FC<Props> = ({ onSendToMap, advancedMode = false }) => {
  const [stageQuery, setStageQuery] = useState(() => (getUrlParam("stage") ? "" : "7-18"));
  const [stages, setStages] = useState<StageListItem[]>([]);
  const [stageId, setStageId] = useState(() => getUrlParam("stage") || "main_07-16");

  const [opQuery, setOpQuery] = useState("");
  const [opList, setOpList] = useState<OperatorItem[]>([]);
  const [seeds, setSeeds] = useState<string[]>(["글래디아#S1"]);

  const [result, setResult] = useState<NextOpResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [banner, setBanner] = useState<{ kind: "ok" | "error"; text: string } | null>(null);

  useEffect(() => {
    api
      .stages(stageQuery, "ALL", 150)
      .then((res) => setStages(res.items))
      .catch(() => {});
  }, [stageQuery]);

  useEffect(() => {
    api
      .operators(opQuery, "ALL", 60)
      .then((res) => setOpList(res.items))
      .catch(() => {});
  }, [opQuery]);

  useEffect(() => {
    if (stageId) updateUrlParams({ stage: stageId });
  }, [stageId]);

  useEffect(() => {
    if (!stageId) return;
    let alive = true;
    setLoading(true);
    setBanner(null);
    api
      .nextOperators(stageId, seeds, 12)
      .then((res) => {
        if (alive) setResult(res);
      })
      .catch((e) => {
        if (alive) setBanner({ kind: "error", text: String(e) });
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [stageId, seeds]);

  const addSeed = (spec: string) => {
    const baseName = spec.split("#")[0];
    if (seeds.some((s) => s.split("#")[0] === baseName)) return;
    if (seeds.length >= 12) return;
    setSeeds([...seeds, spec]);
  };

  const removeSeed = (spec: string) => {
    setSeeds(seeds.filter((s) => s !== spec));
  };

  return (
    <div className="split-2">
      {/* Left: Stage & Seed Operator Picker */}
      <div className="sf-panel scroll-col" style={{ gap: 10 }}>
        <div>
          <h3 className="panel-title" style={{ marginBottom: 6 }}>
            1. 대상 스테이지
          </h3>
          <input
            className="sf-input"
            style={{ width: "100%", marginBottom: 6 }}
            placeholder="스테이지 검색 (예: 7-18, 1-7)..."
            value={stageQuery}
            onChange={(e) => setStageQuery(e.target.value)}
          />
          <select
            className="sf-select"
            style={{ width: "100%" }}
            value={stageId}
            onChange={(e) => setStageId(e.target.value)}
          >
            {stages.map((s) => (
              <option key={s.stage_id} value={s.stage_id}>
                [{s.code}] {s.name}
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div className="panel-heading" style={{ marginBottom: 0, flexWrap: "wrap", gap: 4 }}>
            <h3 className="panel-title">2. 시드 편성 ({seeds.length}/12)</h3>
            {seeds.length > 0 && (
              <button className="sf-btn sm" onClick={() => setSeeds([])}>
                초기화
              </button>
            )}
          </div>
          {seeds.length > 0 && onSendToMap && (
            <button
              className="sf-btn sm primary"
              style={{ width: "100%" }}
              onClick={() => onSendToMap(stageId, seeds)}
            >
              현재 시드 편성 → 맵/시뮬로 보내기
            </button>
          )}
          <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
            {seeds.length === 0 ? (
              <span className="panel-sub">오퍼레이터를 추가하면 시너지 연쇄 추론이 시작됩니다.</span>
            ) : (
              seeds.map((s) => (
                <span
                  key={s}
                  className="sf-pill"
                  style={{ cursor: "pointer" }}
                  title="클릭하여 제거"
                  onClick={() => removeSeed(s)}
                >
                  {s} ×
                </span>
              ))
            )}
          </div>
        </div>

        <div className="scroll-col" style={{ flex: 1 }}>
          <div className="panel-heading" style={{ marginBottom: 6 }}>
            <h3 className="panel-title">오퍼레이터 추가</h3>
            <span className="panel-sub">{opQuery ? `${opList.length}명` : `상위 ${opList.length}명`}</span>
          </div>
          <input
            className="sf-input"
            style={{ width: "100%", marginBottom: 8 }}
            placeholder="한글·초성 검색 (예: 글래디아, ㅂㅍㅇㅍ)..."
            value={opQuery}
            onChange={(e) => setOpQuery(e.target.value)}
          />
          <div className="scroll-list">
            {opList.map((op) => {
              const topSkill = op.skills.length ? op.skills[op.skills.length - 1].slot : 0;
              const spec = `${op.name}#S${topSkill}`;
              return (
                <div key={op.char_id} className="list-card" onClick={() => addSeed(spec)}>
                  <div className="op-info-col">
                    <div className="op-name-line">
                      <span className={`rarity-${op.rarity}`}>{op.rarity}★</span>
                      <b title={op.name}>{op.name}</b>
                    </div>
                    <div
                      style={{
                        fontSize: 10.5,
                        color: "var(--text-muted)",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {op.sub_profession_name} {op.group_id ? `· ${op.group_id}` : ""}
                    </div>
                  </div>
                  <span className="tag-chip">+ S{topSkill}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right: Directional/Distance & Talent Synergy Next-Op Ranking */}
      <div className="sf-panel scroll-col" style={{ gap: 10 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <div>
            <h3 className="panel-title">
              {advancedMode
                ? "방향·거리 & 재능·특성 시너지 다음 오퍼레이터 추론"
                : "핵심 오퍼 기반 시너지 조합 추천"}
            </h3>
            <div className="panel-sub">
              {result
                ? advancedMode
                  ? `[${result.stage_code}] ${result.stage_name} — 3×3·4×3 맵 패턴 + 적 위협 + 진영/재능/SP/특성 셀프-어텐션`
                  : `[${result.stage_code}] ${result.stage_name} — 넣은 오퍼와 궁합이 좋고 부족한 역할을 채워주는 다음 오퍼를 추천합니다`
                : loading
                ? "스테이지와 선택한 오퍼 조합의 시너지를 분석하고 있습니다..."
                : "좌측에서 스테이지와 핵심 오퍼를 선택하세요."}
            </div>
          </div>
          {loading && (
            <span className="sf-pill">
              <span className="spinner-inline" /> 추론 중...
            </span>
          )}
        </div>

        {banner && <div className={`status-banner ${banner.kind}`}>{banner.text}</div>}

        {loading && !result ? (
          <div className="scroll-list" style={{ gap: 8 }}>
            <div className="status-banner" style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="spinner-inline" />
              <span>방향·거리 공간 시너지와 재능 연쇄 점수를 계산하고 있습니다...</span>
            </div>
            <div className="skeleton-card" style={{ height: 96 }} />
            <div className="skeleton-card" style={{ height: 96 }} />
            <div className="skeleton-card" style={{ height: 96 }} />
            <div className="skeleton-card" style={{ height: 96 }} />
          </div>
        ) : !result || result.suggestions.length === 0 ? (
          <div className="empty-state-box">
            <div className="empty-state-title">추론된 다음 오퍼레이터가 없습니다</div>
            <div className="empty-state-desc">
              좌측에서 대상 스테이지와 시드 오퍼레이터를 선택하면 시너지 연쇄 추천이 표시됩니다.
            </div>
          </div>
        ) : (
          <div className="scroll-list" style={{ opacity: loading ? 0.6 : 1, transition: "opacity 150ms" }}>
            {result.suggestions.map((s, idx) => (
              <div
                key={s.loadout_id}
                className="list-card"
                style={{ flexDirection: "column", alignItems: "stretch", gap: 6, padding: 11 }}
                onClick={() => addSeed(`${s.name}#S${s.skill_slot}`)}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                    <span
                      style={{
                        width: 24,
                        height: 24,
                        display: "inline-flex",
                        alignItems: "center",
                        justifyContent: "center",
                        flexShrink: 0,
                        background:
                          idx < 3 ? "linear-gradient(135deg,#fef08a,#ca8a04)" : "#1f1d16",
                        color: idx < 3 ? "#09090c" : "#fde047",
                        fontWeight: 800,
                        fontSize: 12,
                      }}
                    >
                      {idx + 1}
                    </span>
                    <div className="op-info-col">
                      <span className={`rarity-${s.rarity}`}>{s.rarity}★</span>{" "}
                      <b style={{ fontSize: 14, color: "#fafaf9" }}>{s.name}</b>{" "}
                      <span className="tag-chip">
                        S{s.skill_slot} {s.skill_name}
                      </span>
                      <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
                        {s.sub_profession_name}
                        {s.group_id ? ` · 진영: ${s.group_id}` : ""}
                        {s.best_partner_name ? ` · 핵심 파트너: ${s.best_partner_name}` : ""}
                      </div>
                    </div>
                  </div>
                  <div style={{ textAlign: "right", flexShrink: 0 }}>
                    {advancedMode ? (
                      <div style={{ fontSize: 16, fontWeight: 800, color: "#fde047" }}>
                        {s.total_score.toFixed(2)}
                      </div>
                    ) : (
                      <span className="tag-chip" style={{ color: "#fde047" }}>
                        + 편성 추가
                      </span>
                    )}
                    {advancedMode && (
                      <div style={{ fontSize: 10.5, color: "var(--text-muted)" }}>클릭 시 편성 추가</div>
                    )}
                  </div>
                </div>

                {advancedMode && (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8 }}>
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
                      <span style={{ color: "var(--text-muted)" }}>재능·진영 시너지</span>
                      <span style={{ color: "#fde047", fontWeight: 700 }}>
                        {s.talent_synergy_score.toFixed(2)}
                      </span>
                    </div>
                    <div className="bar-track" style={{ marginTop: 3 }}>
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.min(100, (s.talent_synergy_score / 3.2) * 100)}%` }}
                      />
                    </div>
                  </div>
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
                      <span style={{ color: "var(--text-muted)" }}>방향·거리 공간</span>
                      <span style={{ color: "#fde047", fontWeight: 700 }}>
                        {s.spatial_synergy_score.toFixed(2)}
                      </span>
                    </div>
                    <div className="bar-track" style={{ marginTop: 3 }}>
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.min(100, (s.spatial_synergy_score / 1.5) * 100)}%` }}
                      />
                    </div>
                  </div>
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
                      <span style={{ color: "var(--text-muted)" }}>스테이지 부족 보완</span>
                      <span style={{ color: "#fef9c3", fontWeight: 700 }}>
                        {s.stage_gap_score.toFixed(2)}
                      </span>
                    </div>
                    <div className="bar-track" style={{ marginTop: 3 }}>
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.min(100, (s.stage_gap_score / 1.5) * 100)}%` }}
                      />
                    </div>
                  </div>
                </div>
                )}

                {s.synergy_reasons.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                    {s.synergy_reasons.map((r, i) => (
                      <span key={i} className="tag-chip">
                        {r}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
