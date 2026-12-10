import React, { useEffect, useState } from "react";
import { api, type HealthResponse } from "./api/client";
import { MapViewerView } from "./views/MapViewerView";
import { OperatorLabView } from "./views/OperatorLabView";
import { RecordsView } from "./views/RecordsView";
import { SynergyLabView } from "./views/SynergyLabView";

type TabId = "map" | "synergy" | "operator" | "records";

const NAV_ITEMS: { id: TabId; title: string; desc: string }[] = [
  { id: "map", title: "3D/전술 맵 뷰어", desc: "3×3·4×3 패턴 · 타일 코멘트" },
  { id: "synergy", title: "시너지 편성 랩", desc: "방향·거리·재능 연쇄 추론" },
  { id: "operator", title: "오퍼레이터 분석", desc: "5축 로드아웃 유사도·DPS" },
  { id: "records", title: "클리어 데이터 · Safe", desc: "샤드 기록 · 코드북 현황" },
];

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>("map");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let alive = true;
    api
      .health()
      .then((h) => {
        if (alive) {
          setHealth(h);
          setOffline(false);
        }
      })
      .catch(() => {
        if (alive) setOffline(true);
      });
    return () => {
      alive = false;
    };
  }, []);

  return (
    <div className="crystal-app">
      <header className="crystal-topbar">
        <div className="brand-cluster">
          <div className="crystal-diamond" />
          <span className="brand-title">STONEFISH</span>
          <span className="brand-sub">OBSIDIAN CRYSTAL TACTICAL CONSOLE</span>
        </div>
        <div className="topbar-badges">
          <span className="crystal-pill safe">SAFE READ-ONLY CORE</span>
          {health ? (
            <span className="crystal-pill">
              {health.operator_count} OPS · 3×3({health.codebook_k_3x3}) + 4×3({health.codebook_k_4x3})
            </span>
          ) : offline ? (
            <span className="crystal-pill offline">API 미연결 (python -m src.main api)</span>
          ) : (
            <span className="crystal-pill">엔진 연결 중...</span>
          )}
        </div>
      </header>

      <div className="crystal-body">
        <aside className="crystal-sidebar">
          <div className="nav-section-label">TACTICAL MODULES</div>
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              className={`nav-btn ${tab === item.id ? "active" : ""}`}
              onClick={() => setTab(item.id)}
            >
              <span className="nav-btn-title">{item.title}</span>
              <span className="nav-btn-desc">{item.desc}</span>
            </button>
          ))}

          <div className="sidebar-footer">
            <div style={{ color: "#fde047", fontWeight: 700, marginBottom: 4 }}>
              Web + Electron 통합 쉘
            </div>
            동일한 React 프론트엔드로 웹 공개(타일 코멘트·맵 뷰어)와 Safe 데스크톱 앱을 함께
            배포할 수 있습니다.
          </div>
        </aside>

        <main className="crystal-main">
          {tab === "map" && <MapViewerView />}
          {tab === "synergy" && <SynergyLabView />}
          {tab === "operator" && <OperatorLabView />}
          {tab === "records" && <RecordsView health={health} />}
        </main>
      </div>
    </div>
  );
};
