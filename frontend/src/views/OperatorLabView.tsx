import React, { useEffect, useState } from "react";
import {
  api,
  type CombatCompareResponse,
  type LoadoutCompareResponse,
  type OperatorDetail,
  type OperatorItem,
  type SimilarLoadoutsResponse,
} from "../api/client";

const GROUP_KR: Record<string, string> = {
  offense: "화력",
  survivability: "생존",
  utility: "운영",
  skill: "스킬",
  role: "직군",
};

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

type SubTab = "similar" | "compare" | "combat" | "kit";

export const OperatorLabView: React.FC<{ onDataRebuilt?: () => void }> = ({
  onDataRebuilt,
}) => {
  const [query, setQuery] = useState("");
  const [profession, setProfession] = useState("ALL");
  const [rarityFilter, setRarityFilter] = useState<string>("ALL");
  const [ops, setOps] = useState<OperatorItem[]>([]);
  const [selectedOp, setSelectedOp] = useState<OperatorItem | null>(null);
  const [skillSlot, setSkillSlot] = useState<number>(3);
  const [subTab, setSubTab] = useState<SubTab>("similar");

  // Similarity controls
  const [mode, setMode] = useState<string>("full");
  const [weights, setWeights] = useState<Record<string, number>>({
    offense: 1.0,
    survivability: 1.0,
    utility: 1.0,
    skill: 1.0,
    role: 1.0,
  });
  const [matchProf, setMatchProf] = useState<string>("ALL");
  const [profScope, setProfScope] = useState<"ANY" | "SAME" | "DIFF">("ANY");
  const [matchRarity, setMatchRarity] = useState<string>("ALL");
  const [excludeSame, setExcludeSame] = useState<boolean>(true);
  const [simRes, setSimRes] = useState<SimilarLoadoutsResponse | null>(null);
  const [loadingSim, setLoadingSim] = useState(false);

  // Pair Compare & Combat Compare target B
  const [targetQuery, setTargetQuery] = useState("실버애쉬");
  const [targetSkill, setTargetSkill] = useState<number>(3);
  const [compareRes, setCompareRes] = useState<LoadoutCompareResponse | null>(null);
  const [loadingCompare, setLoadingCompare] = useState(false);

  // Combat DPS params
  const [enemyDef, setEnemyDef] = useState(400);
  const [enemyRes, setEnemyRes] = useState(20);
  const [fragilePct, setFragilePct] = useState(0);
  const [elemFragilePct, setElemFragilePct] = useState(0);
  const [combatRes, setCombatRes] = useState<CombatCompareResponse | null>(null);
  const [loadingCombat, setLoadingCombat] = useState(false);

  // Operator full kit detail
  const [kitDetail, setKitDetail] = useState<OperatorDetail | null>(null);
  const [loadingKit, setLoadingKit] = useState(false);

  // System rebuild status
  const [building, setBuilding] = useState(false);
  const [banner, setBanner] = useState<{ kind: "ok" | "error" | "info"; text: string } | null>(
    null
  );

  useEffect(() => {
    const rarNum = rarityFilter === "ALL" ? undefined : Number(rarityFilter);
    api
      .operators(query, profession, 120, rarNum)
      .then((res) => {
        setOps(res.items);
        if (!selectedOp && res.items.length > 0) {
          const first = res.items[0];
          setSelectedOp(first);
          setSkillSlot(first.skills.length ? first.skills[first.skills.length - 1].slot : 0);
        }
      })
      .catch(() => {});
  }, [query, profession, rarityFilter]);

  // Fetch similarity
  useEffect(() => {
    if (!selectedOp || subTab !== "similar") return;
    let alive = true;
    setLoadingSim(true);
    api
      .similarLoadoutsPost({
        query: selectedOp.char_id,
        skill_slot: skillSlot,
        top_k: profScope === "DIFF" ? 30 : 15,
        mode,
        custom_weights: mode === "custom" ? weights : undefined,
        profession:
          profScope === "SAME"
            ? selectedOp.profession
            : matchProf === "ALL"
            ? undefined
            : matchProf,
        rarity: matchRarity === "ALL" ? null : Number(matchRarity),
        exclude_same_operator: excludeSame,
      })
      .then((res) => {
        if (!alive) return;
        if (profScope === "DIFF") {
          setSimRes({
            ...res,
            matches: res.matches
              .filter((m) => m.profession !== selectedOp.profession)
              .slice(0, 15),
          });
        } else {
          setSimRes(res);
        }
      })
      .catch((e) => {
        if (alive) setBanner({ kind: "error", text: String(e) });
      })
      .finally(() => {
        if (alive) setLoadingSim(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedOp, skillSlot, subTab, mode, weights, matchProf, profScope, matchRarity, excludeSame]);

  // Fetch full kit
  useEffect(() => {
    if (!selectedOp || subTab !== "kit") return;
    let alive = true;
    setLoadingKit(true);
    api
      .operatorDetail(selectedOp.char_id)
      .then((d) => {
        if (alive) setKitDetail(d);
      })
      .catch((e) => {
        if (alive) setBanner({ kind: "error", text: String(e) });
      })
      .finally(() => {
        if (alive) setLoadingKit(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedOp, subTab]);

  const runPairCompare = async (overrideTarget?: string, overrideSkill?: number) => {
    if (!selectedOp) return;
    const qb = (overrideTarget ?? targetQuery).trim();
    if (!qb) return;
    const sb = overrideSkill ?? targetSkill;
    setLoadingCompare(true);
    setBanner(null);
    try {
      const res = await api.compareLoadouts({
        query_a: selectedOp.char_id,
        skill_a: skillSlot,
        query_b: qb,
        skill_b: sb > 0 ? sb : undefined,
      });
      setCompareRes(res);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setLoadingCompare(false);
    }
  };

  const runCombatCompare = async (overrideTarget?: string, overrideSkill?: number) => {
    if (!selectedOp) return;
    const qb = (overrideTarget ?? targetQuery).trim();
    if (!qb) return;
    const sb = overrideSkill ?? targetSkill;
    setLoadingCombat(true);
    setBanner(null);
    try {
      const res = await api.compareCombat({
        query_a: selectedOp.char_id,
        skill_a: skillSlot,
        query_b: qb,
        skill_b: sb,
        enemy_def: enemyDef,
        enemy_res: enemyRes,
        fragile_pct: fragilePct,
        elemental_fragile_pct: elemFragilePct,
      });
      setCombatRes(res);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setLoadingCombat(false);
    }
  };

  useEffect(() => {
    if (selectedOp && subTab === "compare" && targetQuery.trim()) {
      void runPairCompare();
    }
  }, [selectedOp, skillSlot, subTab]);

  useEffect(() => {
    if (selectedOp && subTab === "combat" && targetQuery.trim()) {
      void runCombatCompare();
    }
  }, [selectedOp, skillSlot, subTab, enemyDef, enemyRes, fragilePct, elemFragilePct]);

  const handleRebuild = async (sync: boolean) => {
    setBuilding(true);
    setBanner({
      kind: "info",
      text: sync ? "게임데이터 동기화 및 벡터 재빌드 중..." : "아티팩트 벡터 재빌드 중...",
    });
    try {
      const res = await api.systemBuild(sync, false);
      setBanner({
        kind: "ok",
        text: `빌드 완료: ${res.operator_count}명 (스키마 v${res.schema_version})${
          res.sync ? ` · SHA ${res.sync.sha}` : ""
        }`,
      });
      onDataRebuilt?.();
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBuilding(false);
    }
  };

  const jumpCompare = (name: string, sk: number, dest: "compare" | "combat") => {
    setTargetQuery(name);
    setTargetSkill(sk);
    setSubTab(dest);
    if (dest === "compare") {
      void runPairCompare(name, sk);
    } else {
      void runCombatCompare(name, sk);
    }
  };

  return (
    <div className="split-2">
      {/* Left: Operator Picker */}
      <div className="crystal-panel scroll-col" style={{ gap: 8 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <h3 className="panel-title">오퍼레이터 목록</h3>
          <span className="panel-sub">{ops.length}명</span>
        </div>
        <input
          className="crystal-input"
          placeholder="이름·초성·진영 검색 (예: ㅅㅂㅇㅅ, abyssal)..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div style={{ display: "grid", gridTemplateColumns: "1fr 90px", gap: 6 }}>
          <select
            className="crystal-select"
            value={profession}
            onChange={(e) => setProfession(e.target.value)}
          >
            {PROFESSIONS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
          <select
            className="crystal-select"
            value={rarityFilter}
            onChange={(e) => setRarityFilter(e.target.value)}
          >
            <option value="ALL">전체 ★</option>
            <option value="6">6★</option>
            <option value="5">5★</option>
            <option value="4">4★</option>
            <option value="3">3★</option>
          </select>
        </div>

        <div className="scroll-list">
          {ops.map((op) => (
            <div
              key={op.char_id}
              className={`list-card ${selectedOp?.char_id === op.char_id ? "selected" : ""}`}
              onClick={() => {
                setSelectedOp(op);
                setSkillSlot(op.skills.length ? op.skills[op.skills.length - 1].slot : 0);
              }}
            >
              <div>
                <span className={`rarity-${op.rarity}`}>{op.rarity}★</span> <b>{op.name}</b>
                <div style={{ fontSize: 10.5, color: "#a8a29e" }}>
                  {op.sub_profession_name} {op.group_id ? `· ${op.group_id}` : ""}
                </div>
              </div>
              <span className="tag-chip">DP {op.cost}</span>
            </div>
          ))}
        </div>

        <div
          style={{
            borderTop: "1px solid rgba(250,204,21,0.16)",
            paddingTop: 8,
            display: "flex",
            gap: 6,
          }}
        >
          <button
            className="crystal-btn sm"
            style={{ flex: 1 }}
            disabled={building}
            onClick={() => handleRebuild(false)}
          >
            벡터 재빌드
          </button>
          <button
            className="crystal-btn sm"
            style={{ flex: 1 }}
            disabled={building}
            onClick={() => handleRebuild(true)}
          >
            동기화+빌드
          </button>
        </div>
      </div>

      {/* Right: Multi-tab Analysis Panel */}
      <div className="crystal-panel scroll-col" style={{ gap: 10 }}>
        {selectedOp && (
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: 10,
              flexWrap: "wrap",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              {selectedOp.avatar_url && (
                <img
                  src={api.assetUrl(selectedOp.avatar_url) || undefined}
                  alt={selectedOp.name}
                  style={{
                    width: 44,
                    height: 44,
                    borderRadius: 0,
                    border: "1px solid rgba(250,204,21,0.45)",
                    objectFit: "cover",
                  }}
                />
              )}
              <div>
                <h3 className="panel-title" style={{ fontSize: 16 }}>
                  <span className={`rarity-${selectedOp.rarity}`}>{selectedOp.rarity}★</span>{" "}
                  {selectedOp.name}{" "}
                  <span style={{ color: "#a8a29e", fontWeight: 500, fontSize: 12 }}>
                    {selectedOp.sub_profession_name}
                    {selectedOp.nation_id ? ` · ${selectedOp.nation_id}` : ""}
                    {selectedOp.group_id ? ` / ${selectedOp.group_id}` : ""}
                  </span>
                </h3>
                <div className="panel-sub" style={{ marginTop: 2 }}>
                  HP {selectedOp.max_hp} · ATK {selectedOp.atk} · DEF {selectedOp.defense} · RES{" "}
                  {selectedOp.magic_resistance} · 저지 {selectedOp.block_cnt} · 코스트{" "}
                  {selectedOp.cost} · 공속 {selectedOp.base_attack_time}s
                </div>
              </div>
            </div>
            <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
              {selectedOp.skills.length === 0 ? (
                <span className="tag-chip">기본 공격</span>
              ) : (
                selectedOp.skills.map((sk) => (
                  <button
                    key={sk.slot}
                    className={`crystal-btn sm ${skillSlot === sk.slot ? "primary" : ""}`}
                    onClick={() => setSkillSlot(sk.slot)}
                  >
                    S{sk.slot} {sk.name}
                  </button>
                ))
              )}
            </div>
          </div>
        )}

        <div className="subtab-bar">
          <button
            className={`subtab-btn ${subTab === "similar" ? "active" : ""}`}
            onClick={() => setSubTab("similar")}
          >
            5축 로드아웃 유사도
          </button>
          <button
            className={`subtab-btn ${subTab === "compare" ? "active" : ""}`}
            onClick={() => setSubTab("compare")}
          >
            1:1 상세 비교
          </button>
          <button
            className={`subtab-btn ${subTab === "combat" ? "active" : ""}`}
            onClick={() => setSubTab("combat")}
          >
            실전 전투 DPS 계산기
          </button>
          <button
            className={`subtab-btn ${subTab === "kit" ? "active" : ""}`}
            onClick={() => setSubTab("kit")}
          >
            오퍼레이터 상세 킷
          </button>
        </div>

        {banner && (
          <div className={`status-banner ${banner.kind === "info" ? "" : banner.kind}`}>
            {banner.text}
          </div>
        )}

        {/* TAB 1: Similar Loadouts + 5-axis sliders */}
        {subTab === "similar" && (
          <div className="scroll-col" style={{ flex: 1, gap: 10 }}>
            <div
              style={{
                padding: 10,
                borderRadius: 0,
                border: "1px solid rgba(250,204,21,0.18)",
                background: "rgba(10,10,14,0.7)",
                display: "flex",
                flexDirection: "column",
                gap: 8,
              }}
            >
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                <select
                  className="crystal-select"
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                >
                  <option value="full">전체 5축 균형 (full)</option>
                  <option value="stats">스탯 중심 (stats)</option>
                  <option value="custom">커스텀 5축 가중치 (custom)</option>
                  <option value="offense">화력 단일 축</option>
                  <option value="survivability">생존 단일 축</option>
                  <option value="utility">운영 단일 축</option>
                  <option value="skill">스킬 단일 축</option>
                  <option value="role">직군 단일 축</option>
                </select>
                <select
                  className="crystal-select"
                  value={matchProf}
                  onChange={(e) => setMatchProf(e.target.value)}
                >
                  {PROFESSIONS.map((p) => (
                    <option key={p.id} value={p.id}>
                      결과: {p.label}
                    </option>
                  ))}
                </select>
                <select
                  className="crystal-select"
                  value={matchRarity}
                  onChange={(e) => setMatchRarity(e.target.value)}
                >
                  <option value="ALL">결과: 전체 ★</option>
                  <option value="6">결과: 6★</option>
                  <option value="5">결과: 5★</option>
                  <option value="4">결과: 4★</option>
                </select>
                <label className="crystal-check">
                  <input
                    type="checkbox"
                    checked={excludeSame}
                    onChange={(e) => setExcludeSame(e.target.checked)}
                  />
                  동일 오퍼 제외
                </label>
                <select
                  className="crystal-select"
                  value={profScope}
                  onChange={(e) => setProfScope(e.target.value as "ANY" | "SAME" | "DIFF")}
                >
                  <option value="ANY">직군 제한 없음</option>
                  <option value="SAME">같은 직군만</option>
                  <option value="DIFF">다른 직군만</option>
                </select>
                <button
                  className="crystal-btn sm"
                  onClick={() => {
                    setMode("full");
                    setWeights({
                      offense: 1.0,
                      survivability: 1.0,
                      utility: 1.0,
                      skill: 1.0,
                      role: 1.0,
                    });
                  }}
                >
                  가중치 초기화
                </button>
                {loadingSim && <span className="crystal-pill">계산 중...</span>}
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 8 }}>
                {Object.entries(GROUP_KR).map(([gk, label]) => (
                  <div key={gk}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
                      <span style={{ color: "#a8a29e" }}>{label} 가중</span>
                      <span style={{ color: "#fde047", fontWeight: 700 }}>
                        {weights[gk].toFixed(1)}
                      </span>
                    </div>
                    <input
                      className="crystal-range"
                      type="range"
                      min={0}
                      max={3}
                      step={0.1}
                      value={weights[gk]}
                      style={{ width: "100%" }}
                      onChange={(e) => {
                        setMode("custom");
                        setWeights((prev) => ({ ...prev, [gk]: Number(e.target.value) }));
                      }}
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="scroll-list">
              {simRes?.matches.map((m, idx) => (
                <div
                  key={m.loadout_id}
                  className="list-card"
                  style={{ flexDirection: "column", alignItems: "stretch", gap: 6, cursor: "default" }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <div>
                      <span style={{ color: "#fde047", fontWeight: 800, marginRight: 6 }}>
                        #{idx + 1}
                      </span>
                      <span className={`rarity-${m.rarity}`}>{m.rarity}★</span> <b>{m.name}</b>{" "}
                      <span className="tag-chip">
                        S{m.skill_slot} {m.skill_name}
                      </span>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <span style={{ fontWeight: 800, color: "#fde047", fontSize: 12 }}>
                        유사도 {(m.similarity * 100).toFixed(1)}% · DPS {m.cycle_single_dps}
                      </span>
                      <button
                        className="crystal-btn sm"
                        onClick={() => jumpCompare(m.name, m.skill_slot, "compare")}
                      >
                        1:1 비교
                      </button>
                      <button
                        className="crystal-btn sm"
                        onClick={() => jumpCompare(m.name, m.skill_slot, "combat")}
                      >
                        DPS 비교
                      </button>
                    </div>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 6 }}>
                    {Object.entries(GROUP_KR).map(([gk, glabel]) => {
                      const v = Math.max(0, m.group_similarities[gk] || 0);
                      return (
                        <div key={gk}>
                          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10 }}>
                            <span style={{ color: "#a8a29e" }}>{glabel}</span>
                            <span style={{ color: "#fef9c3" }}>{(v * 100).toFixed(0)}%</span>
                          </div>
                          <div className="bar-track" style={{ marginTop: 2 }}>
                            <div
                              className="bar-fill"
                              style={{ width: `${Math.min(100, v * 100)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* TAB 2: 1:1 Loadout Compare */}
        {subTab === "compare" && (
          <div className="scroll-col" style={{ flex: 1, gap: 10 }}>
            <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <span className="panel-sub">비교 대상 B:</span>
              <input
                className="crystal-input"
                value={targetQuery}
                onChange={(e) => setTargetQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && runPairCompare()}
                placeholder="오퍼레이터 이름 (예: 실버애쉬, 무에나)..."
                style={{ width: 200 }}
              />
              <select
                className="crystal-select"
                value={targetSkill}
                onChange={(e) => setTargetSkill(Number(e.target.value))}
              >
                <option value={0}>자동(최고 스킬)</option>
                <option value={1}>S1</option>
                <option value={2}>S2</option>
                <option value={3}>S3</option>
              </select>
              <button
                className="crystal-btn primary"
                disabled={loadingCompare}
                onClick={() => runPairCompare()}
              >
                {loadingCompare ? "비교 중..." : "1:1 비교 실행"}
              </button>
            </div>

            {compareRes && (
              <div className="scroll-list" style={{ gap: 10 }}>
                <div className="stat-grid">
                  <div className="stat-box">
                    <div className="stat-label">오퍼레이터 A</div>
                    <div className="stat-value" style={{ fontSize: 14 }}>
                      {compareRes.source.name} S{compareRes.source.skill_slot}
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">오퍼레이터 B</div>
                    <div className="stat-value" style={{ fontSize: 14 }}>
                      {compareRes.target.name} S{compareRes.target.skill_slot}
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">종합 유사도 (Full)</div>
                    <div className="stat-value">
                      {(compareRes.similarity_full * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">스탯 유사도 (Stats)</div>
                    <div className="stat-value">
                      {(compareRes.similarity_stats * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 8 }}>
                  {Object.entries(GROUP_KR).map(([gk, glabel]) => {
                    const v = Math.max(0, compareRes.group_similarities[gk] || 0);
                    return (
                      <div key={gk} className="stat-box">
                        <div className="stat-label">{glabel} 유사도</div>
                        <div className="stat-value" style={{ fontSize: 14 }}>
                          {(v * 100).toFixed(1)}%
                        </div>
                        <div className="bar-track" style={{ marginTop: 4 }}>
                          <div className="bar-fill" style={{ width: `${Math.min(100, v * 100)}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>

                {Object.entries(compareRes.feature_diffs).map(([grp, rows]) => (
                  <div
                    key={grp}
                    style={{
                      border: "1px solid rgba(250,204,21,0.16)",
                      borderRadius: 0,
                      padding: 8,
                    }}
                  >
                    <div style={{ fontWeight: 800, color: "#fde047", marginBottom: 6 }}>
                      {GROUP_KR[grp] || grp} 피처 비교
                    </div>
                    <table className="crystal-table">
                      <thead>
                        <tr>
                          <th>피처</th>
                          <th>{compareRes.source.name}</th>
                          <th>{compareRes.target.name}</th>
                          <th>차이 (B - A)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rows.slice(0, 10).map((r) => (
                          <tr key={r.feature}>
                            <td>{r.feature}</td>
                            <td>{r.a}</td>
                            <td>{r.b}</td>
                            <td
                              style={{
                                color:
                                  r.diff > 0 ? "#4ade80" : r.diff < 0 ? "#fb7185" : "#a8a29e",
                                fontWeight: 700,
                              }}
                            >
                              {r.diff > 0 ? `+${r.diff}` : r.diff}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* TAB 3: Combat DPS Calculator */}
        {subTab === "combat" && (
          <div className="scroll-col" style={{ flex: 1, gap: 10 }}>
            <div
              style={{
                padding: 10,
                border: "1px solid rgba(250,204,21,0.2)",
                borderRadius: 0,
                background: "rgba(10,10,14,0.75)",
                display: "flex",
                flexDirection: "column",
                gap: 8,
              }}
            >
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                <span className="panel-sub">비교 대상 B:</span>
                <input
                  className="crystal-input"
                  value={targetQuery}
                  onChange={(e) => setTargetQuery(e.target.value)}
                  style={{ width: 180 }}
                />
                <select
                  className="crystal-select"
                  value={targetSkill}
                  onChange={(e) => setTargetSkill(Number(e.target.value))}
                >
                  <option value={0}>자동</option>
                  <option value={1}>S1</option>
                  <option value={2}>S2</option>
                  <option value={3}>S3</option>
                </select>
                <button
                  className="crystal-btn primary"
                  disabled={loadingCombat}
                  onClick={() => runCombatCompare()}
                >
                  {loadingCombat ? "계산 중..." : "DPS 재계산"}
                </button>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "#a8a29e" }}>적 방어력 (DEF)</span>
                    <b style={{ color: "#fde047" }}>{enemyDef}</b>
                  </div>
                  <input
                    className="crystal-range"
                    type="range"
                    min={0}
                    max={3000}
                    step={50}
                    value={enemyDef}
                    style={{ width: "100%" }}
                    onChange={(e) => setEnemyDef(Number(e.target.value))}
                  />
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "#a8a29e" }}>적 마법저항 (RES)</span>
                    <b style={{ color: "#fde047" }}>{enemyRes}</b>
                  </div>
                  <input
                    className="crystal-range"
                    type="range"
                    min={0}
                    max={95}
                    step={5}
                    value={enemyRes}
                    style={{ width: "100%" }}
                    onChange={(e) => setEnemyRes(Number(e.target.value))}
                  />
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "#a8a29e" }}>취약 (%)</span>
                    <b style={{ color: "#fde047" }}>{fragilePct}%</b>
                  </div>
                  <input
                    className="crystal-range"
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={fragilePct}
                    style={{ width: "100%" }}
                    onChange={(e) => setFragilePct(Number(e.target.value))}
                  />
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "#a8a29e" }}>원소 취약 (%)</span>
                    <b style={{ color: "#fde047" }}>{elemFragilePct}%</b>
                  </div>
                  <input
                    className="crystal-range"
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={elemFragilePct}
                    style={{ width: "100%" }}
                    onChange={(e) => setElemFragilePct(Number(e.target.value))}
                  />
                </div>
              </div>
            </div>

            {combatRes && (
              <div className="scroll-list">
                <table className="crystal-table">
                  <thead>
                    <tr>
                      <th>전투 지표</th>
                      <th>
                        A: {combatRes.a.loadout.name} S{combatRes.a.loadout.skill_slot} (
                        {combatRes.a.damage_type})
                      </th>
                      <th>
                        B: {combatRes.b.loadout.name} S{combatRes.b.loadout.skill_slot} (
                        {combatRes.b.damage_type})
                      </th>
                      <th>우위</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ["스킬 유효 공격력", combatRes.a.active_atk, combatRes.b.active_atk],
                      ["타격당 데미지", combatRes.a.hit_damage, combatRes.b.hit_damage],
                      ["스킬 단일 DPS", combatRes.a.active_single_dps, combatRes.b.active_single_dps],
                      ["스킬 광역 DPS", combatRes.a.active_multi_dps, combatRes.b.active_multi_dps],
                      ["비활성 단일 DPS", combatRes.a.inactive_single_dps, combatRes.b.inactive_single_dps],
                      ["사이클 단일 DPS", combatRes.a.cycle_single_dps, combatRes.b.cycle_single_dps],
                      ["사이클 광역 DPS", combatRes.a.cycle_multi_dps, combatRes.b.cycle_multi_dps],
                      ["종합 사이클 DPS", combatRes.a.combined_cycle_dps, combatRes.b.combined_cycle_dps],
                    ].map(([label, va, vb]) => {
                      const na = Number(va);
                      const nb = Number(vb);
                      const win =
                        Math.abs(na - nb) < 0.5
                          ? "동등"
                          : na > nb
                          ? `A +${(na - nb).toFixed(1)}`
                          : `B +${(nb - na).toFixed(1)}`;
                      return (
                        <tr key={String(label)}>
                          <td>{label}</td>
                          <td style={{ fontWeight: na >= nb ? 800 : 400, color: na >= nb ? "#fde047" : undefined }}>
                            {na.toFixed(1)}
                          </td>
                          <td style={{ fontWeight: nb >= na ? 800 : 400, color: nb >= na ? "#fde047" : undefined }}>
                            {nb.toFixed(1)}
                          </td>
                          <td style={{ color: na >= nb ? "#4ade80" : "#fb923c", fontWeight: 700 }}>
                            {win}
                          </td>
                        </tr>
                      );
                    })}
                    <tr>
                      <td>공격 간격 / 가동률</td>
                      <td>
                        {combatRes.a.attack_interval}s / {(combatRes.a.uptime * 100).toFixed(0)}%
                      </td>
                      <td>
                        {combatRes.b.attack_interval}s / {(combatRes.b.uptime * 100).toFixed(0)}%
                      </td>
                      <td className="panel-sub">
                        {combatRes.a.archetype} vs {combatRes.b.archetype}
                      </td>
                    </tr>
                    <tr>
                      <td>초동 / 사이클(초)</td>
                      <td>
                        {combatRes.a.first_cast_sec}s / {combatRes.a.cycle_sec}s
                      </td>
                      <td>
                        {combatRes.b.first_cast_sec}s / {combatRes.b.cycle_sec}s
                      </td>
                      <td />
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* TAB 4: Full Operator Kit */}
        {subTab === "kit" && (
          <div className="scroll-list" style={{ gap: 10 }}>
            {loadingKit || !kitDetail ? (
              <div className="panel-sub">오퍼레이터 상세 정보 로딩 중...</div>
            ) : (
              <>
                <div className="stat-box">
                  <div className="stat-label">특성 (Trait)</div>
                  <div style={{ marginTop: 4, lineHeight: 1.5 }}>
                    {kitDetail.trait_description || "-"}
                  </div>
                  {kitDetail.tags.length > 0 && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginTop: 6 }}>
                      {kitDetail.tags.map((t) => (
                        <span key={t} className="tag-chip">
                          {t}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div className="stat-box">
                  <div className="stat-label">재능 (Talents)</div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 6 }}>
                    {kitDetail.talents.map((t, i) => (
                      <div key={i}>
                        <b style={{ color: "#fde047" }}>{t.name}</b>
                        <div style={{ fontSize: 12, color: "#d6d3d1", marginTop: 2 }}>
                          {t.description}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="stat-box">
                  <div className="stat-label">스킬 상세 (Skills)</div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 6 }}>
                    {kitDetail.skills.map((s) => (
                      <div
                        key={s.slot}
                        style={{
                          padding: 8,
                          border: "1px solid rgba(250,204,21,0.18)",
                          borderRadius: 0,
                        }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between" }}>
                          <b style={{ color: "#fde047" }}>
                            S{s.slot}. {s.name}
                          </b>
                          <span className="panel-sub">
                            SP {s.init_sp}/{s.sp_cost} · 지속 {s.duration}s · {s.skill_type} ({s.sp_type})
                          </span>
                        </div>
                        <div style={{ fontSize: 12, marginTop: 4, lineHeight: 1.45 }}>
                          {s.description}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {kitDetail.modules.module_count > 0 && (
                  <div className="stat-box">
                    <div className="stat-label">모듈 보너스 ({kitDetail.modules.module_count}개)</div>
                    <div style={{ marginTop: 4, fontSize: 12 }}>
                      {kitDetail.modules.module_names.join(", ")} — HP +{kitDetail.modules.bonus_hp},
                      ATK +{kitDetail.modules.bonus_atk}, DEF +{kitDetail.modules.bonus_def}, RES +
                      {kitDetail.modules.bonus_res}, ASPD +{kitDetail.modules.bonus_aspd}
                    </div>
                  </div>
                )}

                {kitDetail.phases.length > 0 && (
                  <div className="stat-box">
                    <div className="stat-label" style={{ marginBottom: 6 }}>
                      정예화별 스탯 성장 구간
                    </div>
                    <table className="crystal-table">
                      <thead>
                        <tr>
                          <th>정예화</th>
                          <th>최대 Lv</th>
                          <th>HP</th>
                          <th>ATK</th>
                          <th>DEF</th>
                          <th>코스트 / 저지</th>
                        </tr>
                      </thead>
                      <tbody>
                        {kitDetail.phases.map((p) => (
                          <tr key={p.phase}>
                            <td>E{p.phase}</td>
                            <td>{p.max_level}</td>
                            <td>
                              {p.min_hp} ~ {p.max_hp}
                            </td>
                            <td>
                              {p.min_atk} ~ {p.max_atk}
                            </td>
                            <td>
                              {p.min_def} ~ {p.max_def}
                            </td>
                            <td>
                              {p.cost} / {p.block_cnt}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {kitDetail.tokens.length > 0 && (
                  <div className="stat-box">
                    <div className="stat-label">소환물 (Tokens)</div>
                    {kitDetail.tokens.map((tk) => (
                      <div key={tk.token_id} style={{ marginTop: 4, fontSize: 12 }}>
                        <b style={{ color: "#fde047" }}>{tk.name}</b> ({tk.kind}) — HP {tk.max_hp} ·
                        ATK {tk.atk} · DEF {tk.defense} · DP {tk.cost} · 저지 {tk.block_cnt}
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
