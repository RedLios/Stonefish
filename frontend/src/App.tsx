import React, { useCallback, useEffect, useRef, useState } from "react";
import { api, type HealthResponse } from "./api/client";
import { SystemManagerModal } from "./components/SystemManagerModal";
import { getEnumUrlParam, updateUrlParams } from "./utils/urlState";
import { LiveMonitorView } from "./views/LiveMonitorView";
import { MapViewerView, type IncomingIsContext } from "./views/MapViewerView";
import { OperatorLabView } from "./views/OperatorLabView";
import { RecordsView } from "./views/RecordsView";
import { RoguelikeView } from "./views/RoguelikeView";
import { RosterView } from "./views/RosterView";
import { SynergyLabView } from "./views/SynergyLabView";
import { CustomStageLabView } from "./views/CustomStageLabView";

type TabId =
  | "map"
  | "custom"
  | "synergy"
  | "operator"
  | "roguelike"
  | "monitor"
  | "roster"
  | "records";

const VALID_TABS: readonly TabId[] = [
  "map",
  "custom",
  "synergy",
  "operator",
  "roguelike",
  "monitor",
  "roster",
  "records",
];

const NAV_ITEMS: { id: TabId; title: string; desc: string }[] = [
  { id: "map", title: "맵 뷰어 / 시뮬레이터", desc: "편성 추천 · 3D 배치 · 모의전투" },
  { id: "custom", title: "커스텀 스테이지", desc: "벤치마크 맵 제작 · 격리 시뮬" },
  { id: "synergy", title: "시너지 편성 랩", desc: "핵심 오퍼 기준 조합 추천" },
  { id: "operator", title: "오퍼 · 전투 · 육성", desc: "대체 오퍼 · 1:1 · DPS 비교" },
  { id: "roguelike", title: "통합전략", desc: "록라 분대 · 유물 · 모집 추천" },
  { id: "monitor", title: "라이브 모니터", desc: "게임 창 자동 로스터 · 전투 기록" },
  { id: "roster", title: "내 로스터 관리", desc: "보유 오퍼 · 정예화 · 레벨 등록" },
  { id: "records", title: "클리어 기록 · Copilot", desc: "공략 기록 · MAA 작업 가져오기" },
];

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>(() => getEnumUrlParam("tab", VALID_TABS, "map"));
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);
  const [switchingServer, setSwitchingServer] = useState(false);
  const [serverMsg, setServerMsg] = useState<string | null>(null);
  const [serverRev, setServerRev] = useState(0);

  // Shell UX state: collapsible sidebar, global advanced mode, telemetry popover & system manager modal
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem("stonefish_sidebar_collapsed") === "1";
    } catch {
      return false;
    }
  });
  const [advancedMode, setAdvancedMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem("stonefish_advanced_mode") === "1";
    } catch {
      return false;
    }
  });
  const [showStatusPopover, setShowStatusPopover] = useState(false);
  const [showSystemModal, setShowSystemModal] = useState(false);
  const statusWrapRef = useRef<HTMLDivElement | null>(null);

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

  // Keep URL hash in sync on initial load and respond to browser Back/Forward navigation
  useEffect(() => {
    updateUrlParams({ tab });
    const onUrlNav = () => {
      const next = getEnumUrlParam("tab", VALID_TABS, "map");
      setTab(next);
    };
    window.addEventListener("hashchange", onUrlNav);
    window.addEventListener("popstate", onUrlNav);
    return () => {
      window.removeEventListener("hashchange", onUrlNav);
      window.removeEventListener("popstate", onUrlNav);
    };
  }, []);

  const selectTab = useCallback(
    (nextTab: TabId, extraParams?: Record<string, string | null | undefined>) => {
      if (!extraParams?.stage) {
        setJumpStageId(undefined);
      }
      setTab(nextTab);
      updateUrlParams(
        { tab: nextTab, ...(extraParams || {}) },
        { push: nextTab !== tab, clearOthers: true }
      );
    },
    [tab]
  );

  useEffect(() => {
    if (!showStatusPopover) return;
    const onDocClick = (e: MouseEvent) => {
      if (statusWrapRef.current && !statusWrapRef.current.contains(e.target as Node)) {
        setShowStatusPopover(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [showStatusPopover]);

  const toggleSidebar = () => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      try {
        localStorage.setItem("stonefish_sidebar_collapsed", next ? "1" : "0");
      } catch {
        // ignore
      }
      return next;
    });
  };

  const toggleAdvancedMode = () => {
    setAdvancedMode((prev) => {
      const next = !prev;
      try {
        localStorage.setItem("stonefish_advanced_mode", next ? "1" : "0");
      } catch {
        // ignore
      }
      return next;
    });
  };

  const handleSwitchServer = async (nextServer: string) => {
    if (!nextServer || nextServer === health?.server || switchingServer) return;
    setSwitchingServer(true);
    setServerMsg(`서버 전환 중 (${nextServer.toUpperCase()})...`);
    try {
      const res = await api.switchServer(nextServer, true);
      setServerMsg(`${res.server.toUpperCase()} 전환 완료 (${res.operator_count}명)`);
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
    selectTab("map", { stage: stageId });
  };

  const handleSendSynergyToMap = (
    stageId: string,
    squadSpecs: string[],
    isCtx?: IncomingIsContext
  ) => {
    setJumpStageId(stageId);
    setIncomingSquad(squadSpecs);
    if (isCtx) setIncomingIsContext(isCtx);
    selectTab("map", { stage: stageId });
  };

  const isElectron =
    typeof window !== "undefined" && Boolean(window.stonefishDesktop?.isElectron);
  const isMacElectron =
    isElectron && window.stonefishDesktop?.platform === "darwin";

  return (
    <div
      className={`sf-app${isElectron ? " is-electron" : ""}${
        isMacElectron ? " is-mac" : ""
      }`}
    >
      <header className="sf-topbar">
        <div className="brand-cluster">
          <img
            src="./stonefish-logo.svg"
            alt="Stonefish Logo"
            className="brand-logo"
          />
          <span className="brand-title">Stonefish GUI</span>
          <span className="brand-sub">BETA</span>
        </div>
        <div className="topbar-badges">
          {health && (
            <label
              className="sf-pill"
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
                  borderRadius: 0,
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
            <span
              className="sf-pill"
              style={{ color: "#fde047", borderColor: "rgba(250,204,21,0.5)" }}
            >
              {serverMsg}
            </span>
          )}

          <div className="topbar-status-wrap" ref={statusWrapRef}>
            {health ? (
              <button
                type="button"
                className="sf-pill"
                style={{ cursor: "pointer" }}
                onClick={() => setShowStatusPopover((v) => !v)}
                title="클릭하여 엔진·데이터 상세 현황 보기"
              >
                <span style={{ color: "#4ade80" }}>●</span> ONLINE · {health.operator_count} OPS ▾
              </button>
            ) : offline ? (
              <span className="sf-pill offline">API OFFLINE (python -m src.main api)</span>
            ) : (
              <span className="sf-pill">
                <span className="spinner-inline" /> connecting...
              </span>
            )}

            {showStatusPopover && health && (
              <div className="topbar-popover">
                <div style={{ fontWeight: 800, color: "var(--gold-primary)", fontFamily: "var(--font-mono)" }}>
                </div>
                <div className="topbar-popover-row">
                  <span style={{ color: "var(--text-muted)" }}>오퍼레이터 / 로드아웃</span>
                  <b>
                    {health.operator_count}명 / {health.loadout_count}개
                  </b>
                </div>
                <div className="topbar-popover-row">
                  <span style={{ color: "var(--text-muted)" }}>누적 클리어 기록</span>
                  <b>{health.clear_record_count.toLocaleString()}건</b>
                </div>
                {advancedMode && (
                  <>
                    <div className="topbar-popover-row">
                      <span style={{ color: "var(--text-muted)" }}>맵 패턴 코드북</span>
                      <b>
                        3×3({health.codebook_k_3x3}) + 4×3({health.codebook_k_4x3})
                      </b>
                    </div>
                    <div className="topbar-popover-row">
                      <span style={{ color: "var(--text-muted)" }}>학습 샘플 (Simplex/Syn/Plc)</span>
                      <b>
                        {health.simplex_trained_samples} / {health.synergy_trained_samples} /{" "}
                        {health.placement_trained_samples ?? 0}
                      </b>
                    </div>
                    <div className="topbar-popover-row">
                      <span style={{ color: "var(--text-muted)" }}>스키마 버전</span>
                      <b>v{health.schema_version}</b>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>

          <button
            type="button"
            className={`sf-btn sm ${advancedMode ? "advanced-on" : ""}`}
            onClick={toggleAdvancedMode}
            title={
              advancedMode
                ? "고급 분석 모드 켜짐 (클릭하여 일반 모드로 전환)"
                : "고급 분석 모드 켜기 (진화 탐색, 패턴 추론, 능동학습, 스코어보드, 모델 관리 등 전체 기능 표시)"
            }
          >
            {advancedMode ? "★ 고급 모드 ON" : "고급 모드"}
          </button>

          {advancedMode && (
            <button
              type="button"
              className="sf-btn sm"
              onClick={() => setShowSystemModal(true)}
              title="게임 데이터 동기화, 아티팩트 빌드, AI 모델 학습 관리"
            >
              ⚙ 데이터·모델
            </button>
          )}
        </div>
      </header>

      <div className="sf-body">
        <aside className={`sf-sidebar ${sidebarCollapsed ? "collapsed" : ""}`}>
          <div className="nav-section-label">
            {!sidebarCollapsed && <span>MODULES</span>}
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              {!sidebarCollapsed && <span>{String(NAV_ITEMS.length).padStart(2, "0")}</span>}
              <button
                type="button"
                className="sidebar-toggle-btn"
                onClick={toggleSidebar}
                title={sidebarCollapsed ? "사이드바 펼치기" : "사이드바 접기"}
                aria-label={sidebarCollapsed ? "사이드바 펼치기" : "사이드바 접기"}
              >
                {sidebarCollapsed ? "▶" : "◀"}
              </button>
            </div>
          </div>
          <div className="scroll-list" style={{ gap: 0, paddingRight: 0 }}>
            {NAV_ITEMS.map((item, idx) => (
              <button
                key={item.id}
                className={`nav-btn ${tab === item.id ? "active" : ""}`}
                onClick={() => selectTab(item.id)}
                title={sidebarCollapsed ? `${item.title} — ${item.desc}` : undefined}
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
            <div
              style={{
                color: "#facc15",
                fontWeight: 800,
                fontFamily: "var(--font-mono)",
                marginBottom: 3,
              }}
            >
              beta v{health?.schema_version || "4.7"}
            </div>
            <div style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
            전술 · 시너지 분석
            </div>
          </div>
        </aside>

        <main className="sf-main" key={`srv-${serverRev}`}>
          {tab === "map" && (
            <MapViewerView
              initialStageId={jumpStageId}
              incomingSquad={incomingSquad}
              incomingIsContext={incomingIsContext}
              onConsumeIncoming={() => setIncomingSquad(undefined)}
              advancedMode={advancedMode}
            />
          )}
          {tab === "custom" && <CustomStageLabView />}
          {tab === "synergy" && (
            <SynergyLabView onSendToMap={handleSendSynergyToMap} advancedMode={advancedMode} />
          )}
          {tab === "operator" && <OperatorLabView advancedMode={advancedMode} />}
          {tab === "roguelike" && (
            <RoguelikeView
              onOpenStageInMap={handleOpenStageInMap}
              onSendSquadToMap={handleSendSynergyToMap}
              advancedMode={advancedMode}
            />
          )}
          {tab === "monitor" && <LiveMonitorView advancedMode={advancedMode} />}
          {tab === "roster" && <RosterView advancedMode={advancedMode} />}
          {tab === "records" && (
            <RecordsView
              health={health}
              onRecordsChanged={refreshHealth}
              advancedMode={advancedMode}
            />
          )}
        </main>
      </div>

      <SystemManagerModal
        open={showSystemModal}
        health={health}
        onClose={() => setShowSystemModal(false)}
        onUpdated={(bumpRev) => {
          refreshHealth();
          if (bumpRev) setServerRev((r) => r + 1);
        }}
      />
    </div>
  );
};
