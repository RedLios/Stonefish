import React, { useEffect, useState } from "react";
import { api, type OperatorItem, type SimilarLoadoutsResponse } from "../api/client";

const GROUP_KR: Record<string, string> = {
  offense: "화력",
  survivability: "생존",
  utility: "운영",
  skill: "스킬",
  role: "직군",
};

export const OperatorLabView: React.FC = () => {
  const [query, setQuery] = useState("");
  const [profession, setProfession] = useState("ALL");
  const [ops, setOps] = useState<OperatorItem[]>([]);
  const [selectedOp, setSelectedOp] = useState<OperatorItem | null>(null);
  const [skillSlot, setSkillSlot] = useState<number>(3);
  const [simRes, setSimRes] = useState<SimilarLoadoutsResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api
      .operators(query, profession, 80)
      .then((res) => {
        setOps(res.items);
        if (!selectedOp && res.items.length > 0) {
          const first = res.items[0];
          setSelectedOp(first);
          setSkillSlot(first.skills.length ? first.skills[first.skills.length - 1].slot : 0);
        }
      })
      .catch(() => {});
  }, [query, profession]);

  useEffect(() => {
    if (!selectedOp) return;
    let alive = true;
    setLoading(true);
    api
      .similarLoadouts(selectedOp.char_id, skillSlot, 12)
      .then((res) => {
        if (alive) setSimRes(res);
      })
      .catch(() => {})
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedOp, skillSlot]);

  return (
    <div className="split-2">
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
        <select
          className="crystal-select"
          value={profession}
          onChange={(e) => setProfession(e.target.value)}
        >
          <option value="ALL">전체 직군</option>
          <option value="PIONEER">뱅가드</option>
          <option value="WARRIOR">가드</option>
          <option value="TANK">디펜더</option>
          <option value="SNIPER">스나이퍼</option>
          <option value="CASTER">캐스터</option>
          <option value="MEDIC">메딕</option>
          <option value="SUPPORT">서포터</option>
          <option value="SPECIAL">스페셜리스트</option>
        </select>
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
      </div>

      <div className="crystal-panel scroll-col" style={{ gap: 12 }}>
        {selectedOp && (
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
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
              <div className="panel-sub" style={{ marginTop: 3 }}>
                HP {selectedOp.max_hp} · ATK {selectedOp.atk} · DEF {selectedOp.defense} · RES{" "}
                {selectedOp.magic_resistance} · 저지 {selectedOp.block_cnt} · 코스트 {selectedOp.cost}
              </div>
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              {selectedOp.skills.map((sk) => (
                <button
                  key={sk.slot}
                  className={`crystal-btn ${skillSlot === sk.slot ? "primary" : ""}`}
                  onClick={() => setSkillSlot(sk.slot)}
                >
                  S{sk.slot} {sk.name}
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <h3 className="panel-title">유사 로드아웃 (5축 그룹 벡터)</h3>
          {loading && <span className="crystal-pill">계산 중...</span>}
        </div>

        <div className="scroll-list">
          {simRes?.matches.map((m, idx) => (
            <div
              key={m.loadout_id}
              className="list-card"
              style={{ flexDirection: "column", alignItems: "stretch", gap: 6, cursor: "default" }}
            >
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <div>
                  <span style={{ color: "#fde047", fontWeight: 800, marginRight: 6 }}>#{idx + 1}</span>
                  <span className={`rarity-${m.rarity}`}>{m.rarity}★</span> <b>{m.name}</b>{" "}
                  <span className="tag-chip">
                    S{m.skill_slot} {m.skill_name}
                  </span>
                </div>
                <div style={{ fontWeight: 800, color: "#fde047" }}>
                  유사도 {(m.similarity * 100).toFixed(1)}% · 사이클 DPS {m.cycle_single_dps}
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
                        <div className="bar-fill" style={{ width: `${Math.min(100, v * 100)}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
