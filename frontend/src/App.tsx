import React, { useCallback, useEffect, useState } from "react";
import { api, type HealthResponse } from "./api/client";
import { LiveMonitorView } from "./views/LiveMonitorView";
import { MapViewerView, type IncomingIsContext } from "./views/MapViewerView";
import { OperatorLabView } from "./views/OperatorLabView";
import { RecordsView } from "./views/RecordsView";
import { RoguelikeView } from "./views/RoguelikeView";
import { RosterView } from "./views/RosterView";
import { SurfaceLabView } from "./views/SurfaceLabView";
import { SynergyLabView } from "./views/SynergyLabView";

type TabId =
  | "map"
  | "synergy"
  | "operator"
  | "surface"
  | "roguelike"
  | "monitor"
  | "roster"
  | "records";

const NAV_ITEMS: { id: TabId; title: string; desc: string }[] = [
  { id: "map", title: "3D/전술 맵 · 시뮬", desc: "패턴 · 위험도 · 전투시뮬" },
  { id: "synergy", title: "시너지 편성 랩", desc: "방향·거리·재능 연쇄 추론" },
  { id: "operator", title: "오퍼 · 전투 계산기", desc: "5축 유사도 · 1:1 · DPS" },
  { id: "surface", title: "육성 면/점 매칭", desc: "정예화·레벨·신뢰도 곡면" },
  { id: "roguelike", title: "통합전략 (IS2~6)", desc: "분대·유물·모집 코파일럿" },
  { id: "monitor", title: "라이브 모니터", desc: "Safe 읽기 전용 창 캡처" },
  { id: "roster", title: "내 로스터 관리", desc: "보유 오퍼·정예화·레벨" },
  { id: "records", title: "클리어 기록 · Copilot", desc: "샤드 신뢰 · JSON 가져오기" },
];

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>("map");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);
  const [switchingServer, setSwitchingServer] = useState(false);
  const [serverMsg, setServerMsg] = useState<string | null>(null);
  const [serverRev, setServerRev] = useState(0);

  // Cross-view handoff state
  const [jumpStageId, setJumpStageId] = useState<string | undefined>(undefined);
  const [incomingSquad, setIncomingSquad] = useState<string[] | undefined>(undefined);
  const [incomingIsContext, setIncomingIsContext] = useState<IncomingIsContext | undefined>(
    undefined
  );

  const refreshHealth = useCallback(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        setOffline(false);
      })
      .catch(() => setOffline(true));
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  const handleSwitchServer = async (nextServer: string) => {
    if (!nextServer || nextServer === health?.server || switchingServer) return;
    setSwitchingServer(true);
    setServerMsg(`서버 전환 중 (${nextServer.toUpperCase()})...`);
    try {
      const res = await api.switchServer(nextServer, true);
      setServerMsg(
        `${res.server.toUpperCase()} 전환 완료 (${res.operator_count}명)`
      );
      setServerRev((r) => r + 1);
      refreshHealth();
      setTimeout(() => setServerMsg(null), 4000);
    } catch (e) {
      setServerMsg(`전환 실패: ${String(e)}`);
    } finally {
      setSwitchingServer(false);
    }
  };

  const handleOpenStageInMap = (stageId: string, isCtx?: IncomingIsContext) => {
    setJumpStageId(stageId);
    setIncomingIsContext(isCtx);
    setTab("map");
  };

  const handleSendSynergyToMap = (
    stageId: string,
    squadSpecs: string[],
    isCtx?: IncomingIsContext
  ) => {
    setJumpStageId(stageId);
    setIncomingSquad(squadSpecs);
    if (isCtx) setIncomingIsContext(isCtx);
    setTab("map");
  };

  return (
    <div className="crystal-app">
      <header className="crystal-topbar">
        <div className="brand-cluster">
          <img
            src="./stonefish-logo.svg"
            alt="Stonefish Logo"
            className="brand-logo"
          />
          <span className="brand-title">Stonefish GUI</span>
          <span className="brand-sub">BETA Ver261210.0</span>
        </div>
        <div className="topbar-badges">
          <span className="crystal-pill safe">SAFE READ-ONLY</span>
          {health && (
            <label
              className="crystal-pill"
              style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}
              title="게임 데이터 서버/언어 전환 (미캐시 서버는 자동 동기화 후 아티팩트 재빌드)"
            >
              <span style={{ color: "#facc15", fontWeight: 700 }}>SRV</span>
              <select
                aria-label="게임 데이터 서버 선택"
                disabled={switchingServer}
                value={health.server || "kr"}
                onChange={(e) => handleSwitchServer(e.target.value)}
                style={{
                  background: "rgba(15, 23, 42, 0.85)",
                  color: "#f8fafc",
                  border: "1px solid rgba(250, 204, 21, 0.35)",
                  borderRadius: 4,
                  padding: "1px 6px",
                  fontSize: 11,
                  fontFamily: "var(--font-mono)",
                  cursor: "pointer",
                }}
              >
                {(health.supported_servers || ["kr", "cn", "en", "jp", "tw"]).map((srv) => {
                  const isCached = (health.cached_servers || []).includes(srv);
                  return (
                    <option key={srv} value={srv}>
                      {srv.toUpperCase()} {isCached ? "●" : "↓"}
                    </option>
                  );
                })}
              </select>
            </label>
          )}
          {serverMsg && (
            <span className="crystal-pill" style={{ color: "#fde047", borderColor: "rgba(250,204,21,0.5)" }}>
              {serverMsg}
            </span>
          )}
          {health ? (
            <span className="crystal-pill">
              SYS.ONLINE · {health.operator_count} OPS · 3×3({health.codebook_k_3x3})+4×3({health.codebook_k_4x3}) · REC {health.clear_record_count}
            </span>
          ) : offline ? (
            <span className="crystal-pill offline">API OFFLINE (python -m src.main api)</span>
          ) : (
            <span className="crystal-pill">PRTS CONNECTING...</span>
          )}
        </div>
      </header>

      <div className="crystal-body">
        <aside className="crystal-sidebar">
          <div className="nav-section-label">
            <span>TACTICAL MODULES</span>
            <span>08</span>
          </div>
          <div className="scroll-list" style={{ gap: 0, paddingRight: 0 }}>
            {NAV_ITEMS.map((item, idx) => (
              <button
                key={item.id}
                className={`nav-btn ${tab === item.id ? "active" : ""}`}
                onClick={() => setTab(item.id)}
              >
                <span className="nav-btn-index">{String(idx + 1).padStart(2, "0")}</span>
                <span className="nav-btn-content">
                  <span className="nav-btn-title">{item.title}</span>
                  <span className="nav-btn-desc">{item.desc}</span>
                </span>
              </button>
            ))}
          </div>

          <div className="sidebar-footer">
            <div style={{ color: "#facc15", fontWeight: 800, fontFamily: "var(--font-mono)", marginBottom: 4 }}>
              PRTS // SAFE-CORE v{health?.schema_version || "4.7"}
            </div>
            읽기 전용 분석 · 3D 전술 시뮬 · 시너지 추론 통합 터미널
          </div>
        </aside>

        <main className="crystal-main" key={`srv-${serverRev}`}>
          {tab === "map" && (
            <MapViewerView
              initialStageId={jumpStageId}
              incomingSquad={incomingSquad}
              incomingIsContext={incomingIsContext}
              onConsumeIncoming={() => setIncomingSquad(undefined)}
            />
          )}
          {tab === "synergy" && <SynergyLabView onSendToMap={handleSendSynergyToMap} />}
          {tab === "operator" && <OperatorLabView onDataRebuilt={refreshHealth} />}
          {tab === "surface" && <SurfaceLabView />}
          {tab === "roguelike" && (
            <RoguelikeView
              onOpenStageInMap={handleOpenStageInMap}
              onSendSquadToMap={handleSendSynergyToMap}
            />
          )}
          {tab === "monitor" && <LiveMonitorView />}
          {tab === "roster" && <RosterView />}
          {tab === "records" && (
            <RecordsView health={health} onRecordsChanged={refreshHealth} />
          )}
        </main>
      </div>
    </div>
  );
};
