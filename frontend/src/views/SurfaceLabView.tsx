import React, { useEffect, useState } from "react";
import {
  api,
  type OperatorItem,
  type SurfaceCompareResponse,
  type SurfaceMatchItem,
  type SurfacePointMatchResponse,
} from "../api/client";

const PROFESSIONS = [
  { id: "ALL", label: "전체 직군" },
  { id: "PIONEER", label: "뱅가드" },
  { id: "WARRIOR", label: "가드" },
  { id: "TANK", label: "디펜더" },
  { id: "SNIPER", label: "스나이퍼" },
  { id: "CASTER", label: "캐스터" },
  { id: "MEDIC", label: "메딕" },
  { id: "SUPPORT", label: "서포터" },
  { id: "SPECIAL", label: "스페셜리스트" },
];

const STAT_KR: Record<string, string> = {
  max_hp: "HP",
  atk: "ATK",
  defense: "DEF",
  magic_resistance: "RES",
  cost: "DP",
  block_cnt: "저지",
};

export const SurfaceLabView: React.FC = () => {
  const [query, setQuery] = useState("");
  const [ops, setOps] = useState<OperatorItem[]>([]);
  const [selectedOp, setSelectedOp] = useState<OperatorItem | null>(null);
  const [subTab, setSubTab] = useState<"surface" | "point">("surface");

  // Surface Compare filters
  const [sourcePhase, setSourcePhase] = useState<string>("");
  const [targetPhase, setTargetPhase] = useState<string>("");
  const [targetProf, setTargetProf] = useState<string>("ALL");
  const [profScope, setProfScope] = useState<"ANY" | "SAME" | "DIFF">("ANY");
  const [surfaceRes, setSurfaceRes] = useState<SurfaceCompareResponse | null>(null);

  // Point Match filters
  const [phase, setPhase] = useState<number>(2);
  const [level, setLevel] = useState<number>(60);
  const [trust, setTrust] = useState<number>(100);
  const [pointRes, setPointRes] = useState<SurfacePointMatchResponse | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .operators(query, "ALL", 100)
      .then((res) => {
        setOps(res.items);
        if (!selectedOp && res.items.length > 0) {
          setSelectedOp(res.items[0]);
        }
      })
      .catch(() => {});
  }, [query]);

  useEffect(() => {
    if (!selectedOp) return;
    let alive = true;
    setLoading(true);
    setError("");
    if (subTab === "surface") {
      api
        .compareSurfaces({
          query: selectedOp.char_id,
          top_k: profScope === "DIFF" ? 28 : 15,
          source_phase: sourcePhase === "" ? null : Number(sourcePhase),
          target_phase: targetPhase === "" ? null : Number(targetPhase),
          profession: profScope === "SAME" ? selectedOp.profession : targetProf,
        })
        .then((res) => {
          if (!alive) return;
          setSurfaceRes(
            profScope === "DIFF"
              ? {
                  ...res,
                  matches: res.matches
                    .filter((m) => m.target_profession !== selectedOp.profession)
                    .slice(0, 15),
                }
              : res
          );
        })
        .catch((e) => {
          if (alive) setError(String(e));
        })
        .finally(() => {
          if (alive) setLoading(false);
        });
    } else {
      const clampedPhase = Math.min(phase, selectedOp.max_phase);
      api
        .matchSurfacePoint({
          query: selectedOp.char_id,
          phase: clampedPhase,
          level,
          trust,
          top_k: profScope === "DIFF" ? 28 : 15,
          target_phase: targetPhase === "" ? null : Number(targetPhase),
          profession: profScope === "SAME" ? selectedOp.profession : targetProf,
        })
        .then((res) => {
          if (!alive) return;
          setPointRes(
            profScope === "DIFF"
              ? {
                  ...res,
                  matches: res.matches
                    .filter((m) => m.target_profession !== selectedOp.profession)
                    .slice(0, 15),
                }
              : res
          );
        })
        .catch((e) => {
          if (alive) setError(String(e));
        })
        .finally(() => {
          if (alive) setLoading(false);
        });
    }
    return () => {
      alive = false;
    };
  }, [selectedOp, subTab, sourcePhase, targetPhase, targetProf, profScope, phase, level, trust]);

  const renderMatchList = (matches: SurfaceMatchItem[]) => (
    <div className="scroll-list">
      {matches.map((m, idx) => (
        <div
          key={`${m.target_char_id}-${m.target_label}-${idx}`}
          className="list-card"
          style={{ flexDirection: "column", alignItems: "stretch", gap: 6, cursor: "default" }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div>
              <span style={{ color: "#fde047", fontWeight: 800, marginRight: 6 }}>#{idx + 1}</span>
              <span className={`rarity-${m.target_rarity}`}>{m.target_rarity}★</span>{" "}
              <b>{m.target_name}</b>{" "}
              <span className="tag-chip">{m.target_label}</span>
              <span style={{ fontSize: 11, color: "#a8a29e", marginLeft: 6 }}>
                {m.target_sub_profession}
              </span>
            </div>
            <div style={{ textAlign: "right" }}>
              <span style={{ color: "#fde047", fontWeight: 800 }}>
                근접도 {(m.closeness * 100).toFixed(1)}%
              </span>
              <span style={{ fontSize: 10.5, color: "#78716c", marginLeft: 6 }}>
                dist {m.distance.toFixed(3)}
              </span>
            </div>
          </div>

          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${Math.min(100, m.closeness * 100)}%` }} />
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, fontSize: 11 }}>
            <span style={{ color: "#a8a29e" }}>기준점: {m.source_label}</span>
            {Object.entries(m.stat_diffs)
              .slice(0, 6)
              .map(([sk, sv]) => (
                <span key={sk} className="tag-chip">
                  {STAT_KR[sk] || sk} {sv.dst} ({sv.diff >= 0 ? `+${sv.diff}` : sv.diff})
                </span>
              ))}
          </div>
        </div>
      ))}
    </div>
  );

  return (
    <div className="split-2">
      {/* Left: Operator Picker */}
      <div className="crystal-panel scroll-col" style={{ gap: 8 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <h3 className="panel-title">기준 오퍼레이터</h3>
          <span className="panel-sub">{ops.length}명</span>
        </div>
        <input
          className="crystal-input"
          placeholder="이름·초성 검색..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div className="scroll-list">
          {ops.map((op) => (
            <div
              key={op.char_id}
              className={`list-card ${selectedOp?.char_id === op.char_id ? "selected" : ""}`}
              onClick={() => {
                setSelectedOp(op);
                setPhase(Math.min(2, op.max_phase));
              }}
            >
              <div>
                <span className={`rarity-${op.rarity}`}>{op.rarity}★</span> <b>{op.name}</b>
                <div style={{ fontSize: 10.5, color: "#a8a29e" }}>
                  {op.sub_profession_name} · 최대 E{op.max_phase} Lv.{op.max_level}
                </div>
              </div>
              <span className="tag-chip">{op.profession}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Right: Surface Compare & Point Match */}
      <div className="crystal-panel scroll-col" style={{ gap: 10 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <div>
            <h3 className="panel-title">
              육성 스탯 곡면(Surface) 비교 · 특정 육성 점 매칭
            </h3>
            <div className="panel-sub">
              정예화·레벨·신뢰도에 따른 성장 곡면에서 스탯이 가장 가까운 대체 오퍼레이터 및 육성 지점을
              탐색합니다.
            </div>
          </div>
          {loading && <span className="crystal-pill">탐색 중...</span>}
        </div>

        <div className="subtab-bar">
          <button
            className={`subtab-btn ${subTab === "surface" ? "active" : ""}`}
            onClick={() => setSubTab("surface")}
          >
            육성 면 전체 비교 (Surface)
          </button>
          <button
            className={`subtab-btn ${subTab === "point" ? "active" : ""}`}
            onClick={() => setSubTab("point")}
          >
            특정 육성 점 매칭 (E/Lv/신뢰도)
          </button>
        </div>

        {/* Filter Controls */}
        <div
          style={{
            padding: 10,
            borderRadius: 0,
            border: "1px solid rgba(250,204,21,0.18)",
            background: "rgba(10,10,14,0.7)",
            display: "flex",
            flexWrap: "wrap",
            gap: 10,
            alignItems: "center",
          }}
        >
          {subTab === "surface" ? (
            <select
              className="crystal-select"
              value={sourcePhase}
              onChange={(e) => setSourcePhase(e.target.value)}
            >
              <option value="">기준 정예화: 전체</option>
              <option value="0">기준: E0</option>
              <option value="1">기준: E1</option>
              <option value="2">기준: E2</option>
            </select>
          ) : (
            <>
              <select
                className="crystal-select"
                value={phase}
                onChange={(e) => setPhase(Number(e.target.value))}
              >
                <option value={0}>E0</option>
                <option value={1}>E1</option>
                <option value={2}>E2</option>
              </select>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                <span style={{ color: "#a8a29e" }}>Lv.{level}</span>
                <input
                  className="crystal-range"
                  type="range"
                  min={1}
                  max={90}
                  value={level}
                  onChange={(e) => setLevel(Number(e.target.value))}
                />
              </label>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                <span style={{ color: "#a8a29e" }}>신뢰 {trust}%</span>
                <input
                  className="crystal-range"
                  type="range"
                  min={0}
                  max={100}
                  step={10}
                  value={trust}
                  onChange={(e) => setTrust(Number(e.target.value))}
                />
              </label>
            </>
          )}

          <select
            className="crystal-select"
            value={targetPhase}
            onChange={(e) => setTargetPhase(e.target.value)}
          >
            <option value="">대상 정예화: 전체</option>
            <option value="0">대상: E0</option>
            <option value="1">대상: E1</option>
            <option value="2">대상: E2</option>
          </select>
          <select
            className="crystal-select"
            value={targetProf}
            onChange={(e) => setTargetProf(e.target.value)}
          >
            {PROFESSIONS.map((p) => (
              <option key={p.id} value={p.id}>
                대상: {p.label}
              </option>
            ))}
          </select>
          <select
            className="crystal-select"
            value={profScope}
            onChange={(e) => setProfScope(e.target.value as "ANY" | "SAME" | "DIFF")}
          >
            <option value="ANY">직군 제한 없음</option>
            <option value="SAME">같은 직군만</option>
            <option value="DIFF">다른 직군만</option>
          </select>
        </div>

        {error && <div className="status-banner error">{error}</div>}

        {subTab === "point" && pointRes && (
          <div className="stat-box" style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "center" }}>
            <b style={{ color: "#fde047" }}>
              기준점: {pointRes.source_point.name} ({pointRes.source_point.label})
            </b>
            {Object.entries(pointRes.source_point.stats).map(([k, v]) => (
              <span key={k} className="tag-chip">
                {STAT_KR[k] || k}: {v}
              </span>
            ))}
          </div>
        )}

        {subTab === "surface" && surfaceRes && renderMatchList(surfaceRes.matches)}
        {subTab === "point" && pointRes && renderMatchList(pointRes.matches)}
      </div>
    </div>
  );
};
