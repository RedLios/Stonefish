import React, { useEffect, useState } from "react";
import {
  api,
  type OperatorItem,
  type SurfaceCompareResponse,
  type SurfaceMatchItem,
  type SurfacePointMatchResponse,
} from "../api/client";
import { getEnumUrlParam, updateUrlParams } from "../utils/urlState";

const PROFESSIONS = [
  { id: "PIONEER", label: "뱅가드" },
  { id: "WARRIOR", label: "가드" },
  { id: "TANK", label: "디펜더" },
  { id: "SNIPER", label: "스나이퍼" },
  { id: "CASTER", label: "캐스터" },
  { id: "MEDIC", label: "메딕" },
  { id: "SUPPORT", label: "서포터" },
  { id: "SPECIAL", label: "스페셜리스트" },
];

const PROF_KR: Record<string, string> = Object.fromEntries(
  PROFESSIONS.map((p) => [p.id, p.label])
);

const STAT_KR: Record<string, string> = {
  hp: "HP",
  max_hp: "HP",
  atk: "ATK",
  defense: "DEF",
  magic_resistance: "RES",
  res: "RES",
  cost: "DP",
  dp: "DP",
  block_cnt: "저지",
  block: "저지",
  dps_raw: "기본 DPS",
  base_attack_time: "공격 간격",
  respawn_time: "재배치",
  range_tiles: "사거리 칸",
  range_max_forward: "전방 사거리",
  is_ranged: "배치 위치",
};

function formatStatLabel(key: string): string {
  return STAT_KR[key] || STAT_KR[key.toLowerCase()] || key.replace(/_/g, " ");
}

function formatStatValue(key: string, val: number): string {
  if (key === "is_ranged") return val >= 0.5 ? "원거리" : "근거리";
  if (key === "base_attack_time" || key === "respawn_time") return `${val}s`;
  return Number.isInteger(val) ? String(val) : val.toFixed(1);
}

interface Props {
  /** When embedded inside OperatorLabView, reuse the already-selected operator */
  embeddedOperator?: OperatorItem | null;
  advancedMode?: boolean;
}

export const SurfaceLabView: React.FC<Props> = ({
  embeddedOperator,
  advancedMode = false,
}) => {
  const isEmbedded = embeddedOperator !== undefined;

  const [query, setQuery] = useState("");
  const [ops, setOps] = useState<OperatorItem[]>([]);
  const [loadingOps, setLoadingOps] = useState(!isEmbedded);
  const [internalSelectedOp, setInternalSelectedOp] = useState<OperatorItem | null>(null);
  const selectedOp = isEmbedded ? embeddedOperator || null : internalSelectedOp;

  const [subTab, setSubTab] = useState<"surface" | "point">(() =>
    getEnumUrlParam("mode", ["surface", "point"] as const, "surface")
  );

  useEffect(() => {
    updateUrlParams({ mode: subTab });
  }, [subTab]);

  // Unified profession filter: ALL | SAME | DIFF | PIONEER | WARRIOR | ...
  const [sourcePhase, setSourcePhase] = useState<string>("");
  const [targetPhase, setTargetPhase] = useState<string>("");
  const [profFilter, setProfFilter] = useState<string>("ALL");
  const [surfaceRes, setSurfaceRes] = useState<SurfaceCompareResponse | null>(null);

  // Point Match filters
  const [phase, setPhase] = useState<number>(2);
  const [level, setLevel] = useState<number>(60);
  const [trust, setTrust] = useState<number>(100);
  const [pointRes, setPointRes] = useState<SurfacePointMatchResponse | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (selectedOp) {
      setPhase((prev) => Math.min(prev, selectedOp.max_phase));
    }
  }, [selectedOp?.char_id]);

  useEffect(() => {
    if (isEmbedded) return;
    let alive = true;
    setLoadingOps(true);
    api
      .operators(query, "ALL", 500)
      .then((res) => {
        if (!alive) return;
        setOps(res.items);
        if (!internalSelectedOp && res.items.length > 0) {
          setInternalSelectedOp(res.items[0]);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (alive) setLoadingOps(false);
      });
    return () => {
      alive = false;
    };
  }, [query, isEmbedded]);

  useEffect(() => {
    if (!selectedOp) return;
    let alive = true;
    setLoading(true);
    setError("");

    const apiProf =
      profFilter === "SAME"
        ? selectedOp.profession
        : profFilter === "DIFF"
        ? "ALL"
        : profFilter;
    const isDiff = profFilter === "DIFF";

    if (subTab === "surface") {
      api
        .compareSurfaces({
          query: selectedOp.char_id,
          top_k: isDiff ? 28 : 15,
          source_phase: sourcePhase === "" ? null : Number(sourcePhase),
          target_phase: targetPhase === "" ? null : Number(targetPhase),
          profession: apiProf,
        })
        .then((res) => {
          if (!alive) return;
          setSurfaceRes(
            isDiff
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
          top_k: isDiff ? 28 : 15,
          target_phase: targetPhase === "" ? null : Number(targetPhase),
          profession: apiProf,
        })
        .then((res) => {
          if (!alive) return;
          setPointRes(
            isDiff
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
  }, [selectedOp, subTab, sourcePhase, targetPhase, profFilter, phase, level, trust]);

  const renderMatchList = (matches: SurfaceMatchItem[], showSourcePoint: boolean) => {
    if (loading && matches.length === 0) {
      return (
        <div className="scroll-list" style={{ gap: 8 }}>
          <div className="skeleton-card" />
          <div className="skeleton-card" />
          <div className="skeleton-card" />
        </div>
      );
    }
    if (matches.length === 0) {
      return (
        <div className="empty-state-box">
          <div className="empty-state-title">조건에 맞는 대체 육성 지점이 없습니다</div>
          <div className="empty-state-desc">
            정예화 또는 직군 필터를 넓혀 다시 탐색해 보세요.
          </div>
        </div>
      );
    }
    return (
      <div className="scroll-list">
        {matches.map((m, idx) => (
          <div
            key={`${m.target_char_id}-${m.target_label}-${idx}`}
            className="list-card"
            style={{ flexDirection: "column", alignItems: "stretch", gap: 6, cursor: "default" }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <div className="op-info-col">
                <span style={{ color: "#fde047", fontWeight: 800, marginRight: 6 }}>#{idx + 1}</span>
                <span className={`rarity-${m.target_rarity}`}>{m.target_rarity}★</span>{" "}
                <b>{m.target_name}</b>{" "}
                <span className="tag-chip">{m.target_label}</span>
                <span style={{ fontSize: 11, color: "var(--text-muted)", marginLeft: 6 }}>
                  {m.target_sub_profession}
                </span>
              </div>
              <div style={{ textAlign: "right", flexShrink: 0 }}>
                <span style={{ color: "#fde047", fontWeight: 800 }}>
                  {advancedMode ? "근접도" : "스탯 일치도"} {(m.closeness * 100).toFixed(1)}%
                </span>
                {advancedMode && (
                  <span style={{ fontSize: 10.5, color: "var(--text-dim)", marginLeft: 6 }}>
                    거리 {m.distance.toFixed(3)}
                  </span>
                )}
              </div>
            </div>

            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${Math.min(100, m.closeness * 100)}%` }} />
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", gap: 5, fontSize: 11, alignItems: "center" }}>
              {showSourcePoint && (
                <span style={{ color: "var(--text-muted)", marginRight: 2 }}>
                  비교 기준: {m.source_label}
                </span>
              )}
              {Object.entries(m.stat_diffs)
                .slice(0, 6)
                .map(([sk, sv]) => (
                  <span key={sk} className="tag-chip">
                    {formatStatLabel(sk)} {formatStatValue(sk, sv.dst)} (
                    {sv.diff >= 0 ? `+${sv.diff}` : sv.diff})
                  </span>
                ))}
            </div>
          </div>
        ))}
      </div>
    );
  };

  const mainContent = (
    <div className="scroll-col" style={{ flex: 1, gap: 10 }}>
      {!isEmbedded && (
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <div>
            <h3 className="panel-title">육성 스탯 곡면(Surface) 비교 · 특정 육성 점 매칭</h3>
            <div className="panel-sub">
              정예화·레벨·신뢰도에 따른 성장 곡면에서 스탯이 가장 가까운 대체 오퍼레이터 및 육성
              지점을 탐색합니다.
            </div>
          </div>
          {loading && (
            <span className="sf-pill">
              <span className="spinner-inline" /> 탐색 중...
            </span>
          )}
        </div>
      )}

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
        <div className="subtab-bar" style={{ borderBottom: "none" }}>
          <button
            className={`subtab-btn ${subTab === "surface" ? "active" : ""}`}
            onClick={() => setSubTab("surface")}
          >
            {advancedMode ? "육성 면 전체 비교 (Surface)" : "전체 성장 구간 비교"}
          </button>
          <button
            className={`subtab-btn ${subTab === "point" ? "active" : ""}`}
            onClick={() => setSubTab("point")}
          >
            {advancedMode ? "특정 육성 점 매칭 (E/Lv/신뢰도)" : "특정 레벨 스탯 매칭"}
          </button>
        </div>
        {isEmbedded && loading && (
          <span className="sf-pill">
            <span className="spinner-inline" /> 탐색 중...
          </span>
        )}
      </div>

      {/* Filter Controls */}
      <div className="toolbar-box">
        {subTab === "surface" ? (
          <select
            className="sf-select"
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
              className="sf-select"
              value={phase}
              onChange={(e) => setPhase(Number(e.target.value))}
            >
              <option value={0}>E0</option>
              {(!selectedOp || selectedOp.max_phase >= 1) && <option value={1}>E1</option>}
              {(!selectedOp || selectedOp.max_phase >= 2) && <option value={2}>E2</option>}
            </select>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <span style={{ color: "var(--text-muted)", minWidth: 38 }}>Lv.{level}</span>
              <input
                className="sf-range"
                type="range"
                min={1}
                max={selectedOp?.max_level || 90}
                value={Math.min(level, selectedOp?.max_level || 90)}
                onChange={(e) => setLevel(Number(e.target.value))}
              />
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <span style={{ color: "var(--text-muted)", minWidth: 52 }}>신뢰 {trust}%</span>
              <input
                className="sf-range"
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
          className="sf-select"
          value={targetPhase}
          onChange={(e) => setTargetPhase(e.target.value)}
        >
          <option value="">대상 정예화: 전체</option>
          <option value="0">대상: E0</option>
          <option value="1">대상: E1</option>
          <option value="2">대상: E2</option>
        </select>

        <select
          className="sf-select"
          value={profFilter}
          onChange={(e) => setProfFilter(e.target.value)}
        >
          <option value="ALL">대상 직군: 전체</option>
          <option value="SAME">같은 직군만</option>
          <option value="DIFF">다른 직군만</option>
          {PROFESSIONS.map((p) => (
            <option key={p.id} value={p.id}>
              대상: {p.label}
            </option>
          ))}
        </select>
      </div>

      {error && <div className="status-banner error">{error}</div>}

      {subTab === "point" && pointRes && (
        <div
          className="stat-box"
          style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center" }}
        >
          <b style={{ color: "#fde047", marginRight: 4 }}>
            기준점: {pointRes.source_point.name} ({pointRes.source_point.label})
          </b>
          {Object.entries(pointRes.source_point.stats).map(([k, v]) => (
            <span key={k} className="tag-chip">
              {formatStatLabel(k)}: {formatStatValue(k, v)}
            </span>
          ))}
        </div>
      )}

      {!selectedOp ? (
        <div className="empty-state-box">
          <div className="empty-state-title">좌측에서 오퍼레이터를 선택하세요</div>
        </div>
      ) : subTab === "surface" ? (
        renderMatchList(surfaceRes?.matches || [], true)
      ) : (
        renderMatchList(pointRes?.matches || [], false)
      )}
    </div>
  );

  if (isEmbedded) {
    return mainContent;
  }

  return (
    <div className="split-2">
      <div className="sf-panel scroll-col" style={{ gap: 8 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <h3 className="panel-title">기준 오퍼레이터</h3>
          <span className="panel-sub">{loadingOps ? "로딩..." : `${ops.length}명`}</span>
        </div>
        <input
          className="sf-input"
          placeholder="이름·초성 검색..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div className="scroll-list">
          {loadingOps ? (
            <>
              <div className="skeleton-card" style={{ height: 48 }} />
              <div className="skeleton-card" style={{ height: 48 }} />
              <div className="skeleton-card" style={{ height: 48 }} />
            </>
          ) : (
            ops.map((op) => (
              <div
                key={op.char_id}
                className={`list-card ${selectedOp?.char_id === op.char_id ? "selected" : ""}`}
                onClick={() => {
                  setInternalSelectedOp(op);
                  setPhase(Math.min(2, op.max_phase));
                }}
              >
                <div className="op-info-col">
                  <div className="op-name-line">
                    <span className={`rarity-${op.rarity}`}>{op.rarity}★</span>
                    <b title={op.name}>{op.name}</b>
                  </div>
                  <div style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                    {op.sub_profession_name} · 최대 E{op.max_phase} Lv.{op.max_level}
                  </div>
                </div>
                <span className="tag-chip">{PROF_KR[op.profession] || op.profession}</span>
              </div>
            ))
          )}
        </div>
      </div>

      <div className="sf-panel scroll-col" style={{ gap: 10 }}>
        {mainContent}
      </div>
    </div>
  );
};
