import React, { useEffect, useState } from "react";
import {
  api,
  type MonitorCaptureResponse,
  type MonitorDraftDto,
  type MonitorWindowInfo,
  type OperatorItem,
} from "../api/client";

interface LogEntry {
  ts: string;
  screen: string;
  message: string;
}

type RightTab = "preview" | "drafts" | "unscanned";

export const LiveMonitorView: React.FC = () => {
  const [windows, setWindows] = useState<MonitorWindowInfo[]>([]);
  const [selectedHwnd, setSelectedHwnd] = useState<number>(0);
  const [autoPoll, setAutoPoll] = useState(false);
  const [capturing, setCapturing] = useState(false);

  // PyQt5 LiveMonitorMainWindow capture toggles
  const [enableRosterWatch, setEnableRosterWatch] = useState(true);
  const [enableBattleWatch, setEnableBattleWatch] = useState(true);
  const [autoSaveRoster, setAutoSaveRoster] = useState(true);
  const [preferGpuCompat, setPreferGpuCompat] = useState(false);

  const [rightTab, setRightTab] = useState<RightTab>("preview");
  const [lastCapture, setLastCapture] = useState<MonitorCaptureResponse | null>(null);
  const [drafts, setDrafts] = useState<MonitorDraftDto[]>([]);
  const [editingDraft, setEditingDraft] = useState<MonitorDraftDto | null>(null);
  const [unscanned, setUnscanned] = useState<OperatorItem[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [banner, setBanner] = useState<{ kind: "ok" | "error" | "info"; text: string } | null>(
    null
  );

  const refreshWindows = async () => {
    try {
      const res = await api.monitorWindows();
      setWindows(res.windows);
      if (selectedHwnd === 0 && res.windows.length > 0) {
        const game = res.windows.find((w) => w.is_game_candidate) || res.windows[0];
        setSelectedHwnd(game.hwnd);
      }
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    }
  };

  const refreshUnscanned = async () => {
    try {
      const res = await api.monitorUnscanned(true);
      setUnscanned(res.items);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    void refreshWindows();
    void refreshUnscanned();
  }, []);

  const captureOnce = async (forceAnalyze = false) => {
    if (selectedHwnd <= 0) return;
    setCapturing(true);
    try {
      const res = await api.monitorCapture(selectedHwnd, {
        prefer_gpu_compat: preferGpuCompat,
        force_analyze: forceAnalyze,
        enable_roster_watch: enableRosterWatch,
        enable_battle_watch: enableBattleWatch,
        auto_save_roster: autoSaveRoster,
      });
      setLastCapture(res);
      if (res.drafts) {
        setDrafts(res.drafts);
      } else if (res.draft) {
        setDrafts([res.draft]);
      }
      const now = new Date().toLocaleTimeString("ko-KR");
      setLogs((prev) =>
        [
          {
            ts: now,
            screen: res.screen_kind_kr || res.status,
            message: res.message || (res.ok ? "프레임 분석 완료" : "캡처 실패"),
          },
          ...prev,
        ].slice(0, 80)
      );
      if (res.roster_added) {
        setBanner({
          kind: "ok",
          text: `로스터 자동 반영: +${res.roster_added}명`,
        });
        void refreshUnscanned();
      }
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setCapturing(false);
    }
  };

  useEffect(() => {
    if (!autoPoll || selectedHwnd <= 0) return;
    const id = setInterval(() => {
      void captureOnce(false);
    }, 1500);
    return () => clearInterval(id);
  }, [autoPoll, selectedHwnd, preferGpuCompat, enableRosterWatch, enableBattleWatch, autoSaveRoster]);

  const handleUndoRoster = async () => {
    try {
      const res = await api.monitorUndoRoster();
      setBanner({
        kind: res.ok ? "ok" : "info",
        text: res.ok ? "직전 자동 로스터 변경을 되돌렸습니다." : res.message || "되돌릴 내역 없음",
      });
      void refreshUnscanned();
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    }
  };

  const handleSaveDraft = async (d: MonitorDraftDto) => {
    try {
      const res = await api.monitorSaveDraft({
        draft_id: d.draft_id,
        stage_code: d.stage_code,
        cleared: d.cleared,
        stars: d.stars,
        challenge_mode: d.challenge_mode,
        notes: d.notes,
      });
      setBanner({
        kind: "ok",
        text: `전투 결과 기록 저장 완료: ${res.stage_code} (${res.record_id})`,
      });
      setDrafts((prev) => prev.filter((x) => x.draft_id !== d.draft_id));
      if (editingDraft?.draft_id === d.draft_id) setEditingDraft(null);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    }
  };

  const handleDiscardDraft = async (draftId: string) => {
    try {
      await api.monitorDiscardDraft(draftId);
      setDrafts((prev) => prev.filter((x) => x.draft_id !== draftId));
      if (editingDraft?.draft_id === draftId) setEditingDraft(null);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    }
  };

  const handleQuickAddUnscanned = async (op: OperatorItem) => {
    try {
      await api.saveRoster({
        entries: {
          [op.char_id]: {
            char_id: op.char_id,
            owned: true,
            phase: Math.min(2, op.max_phase),
            level: Math.min(60, op.max_level),
          },
        },
      });
      setBanner({ kind: "ok", text: `${op.name} 보유 로스터에 추가됨` });
      void refreshUnscanned();
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    }
  };

  return (
    <div className="split-2" style={{ gridTemplateColumns: "335px 1fr" }}>
      {/* Left: Window Selector & Capture Controls */}
      <div className="crystal-panel scroll-col" style={{ gap: 10 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <h3 className="panel-title">실시간 화면 모니터 (Safe)</h3>
          <button className="crystal-btn sm" onClick={refreshWindows}>
            창 새로고침
          </button>
        </div>
        <div className="status-banner ok" style={{ fontSize: 11 }}>
          100% 읽기 전용(Read-Only) 캡처입니다. 게임에 어떠한 입력도 전송하지 않으며, 로스터 스캔
          및 전투 결과 초안 생성만 수행합니다.
        </div>

        <div className="scroll-list" style={{ maxHeight: "36%" }}>
          {windows.length === 0 ? (
            <div className="panel-sub">감지된 창이 없습니다.</div>
          ) : (
            windows.map((w) => (
              <div
                key={w.hwnd}
                className={`list-card ${selectedHwnd === w.hwnd ? "selected" : ""}`}
                onClick={() => setSelectedHwnd(w.hwnd)}
              >
                <div style={{ minWidth: 0 }}>
                  <div
                    style={{
                      fontWeight: 700,
                      color: w.is_game_candidate ? "#fde047" : "#fafaf9",
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                  >
                    {w.title || w.process_name}
                  </div>
                  <div style={{ fontSize: 10.5, color: "#a8a29e" }}>
                    {w.process_name} · {w.width}×{w.height}
                  </div>
                </div>
                {w.is_game_candidate && <span className="tag-chip">게임 후보</span>}
              </div>
            ))
          )}
        </div>

        {/* Capture Option Checkboxes (PyQt5 LiveMonitor parity) */}
        <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 5 }}>
          <label className="crystal-check">
            <input
              type="checkbox"
              checked={enableRosterWatch}
              onChange={(e) => setEnableRosterWatch(e.target.checked)}
            />
            오퍼레이터 목록 자동 로스터 누적
          </label>
          <label className="crystal-check">
            <input
              type="checkbox"
              checked={enableBattleWatch}
              onChange={(e) => setEnableBattleWatch(e.target.checked)}
            />
            전투 편성·승패 자동 감지
          </label>
          <label className="crystal-check">
            <input
              type="checkbox"
              checked={autoSaveRoster}
              onChange={(e) => setAutoSaveRoster(e.target.checked)}
            />
            로스터 감지 시 즉시 로컬 저장
          </label>
          <label className="crystal-check">
            <input
              type="checkbox"
              checked={preferGpuCompat}
              onChange={(e) => setPreferGpuCompat(e.target.checked)}
            />
            GPU 호환 캡처 (창이 가려지지 않았을 때)
          </label>
        </div>

        <div style={{ display: "flex", gap: 6 }}>
          <button
            className="crystal-btn primary"
            style={{ flex: 1 }}
            disabled={selectedHwnd <= 0 || capturing}
            onClick={() => captureOnce(true)}
          >
            {capturing ? "분석 중..." : "📸 현재 화면 즉시 분석"}
          </button>
          <button
            className={`crystal-btn ${autoPoll ? "danger" : "success"}`}
            disabled={selectedHwnd <= 0}
            onClick={() => setAutoPoll((v) => !v)}
          >
            {autoPoll ? "■ 중지" : "● 자동 감시"}
          </button>
        </div>

        <button
          className="crystal-btn sm"
          disabled={!lastCapture?.can_undo_roster}
          onClick={handleUndoRoster}
        >
          ↩ 직전 자동 로스터 변경 되돌리기
        </button>
      </div>

      {/* Right: 3-Tab Monitor Workspace (Preview/Log, Editable Drafts, Unscanned Ops) */}
      <div className="crystal-panel scroll-col" style={{ gap: 10 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <div className="subtab-bar" style={{ borderBottom: "none", paddingBottom: 0 }}>
            <button
              className={`subtab-btn ${rightTab === "preview" ? "active" : ""}`}
              onClick={() => setRightTab("preview")}
            >
              라이브 프리뷰 · 로그
            </button>
            <button
              className={`subtab-btn ${rightTab === "drafts" ? "active" : ""}`}
              onClick={() => setRightTab("drafts")}
            >
              전투 기록 초안 ({drafts.length}건)
            </button>
            <button
              className={`subtab-btn ${rightTab === "unscanned" ? "active" : ""}`}
              onClick={() => {
                setRightTab("unscanned");
                void refreshUnscanned();
              }}
            >
              미스캔 오퍼 ({unscanned.length})
            </button>
          </div>
          {lastCapture && (
            <span className="crystal-pill">
              {lastCapture.screen_kind_kr || lastCapture.status}
            </span>
          )}
        </div>

        {banner && (
          <div className={`status-banner ${banner.kind === "info" ? "" : banner.kind}`}>
            {banner.text}
          </div>
        )}

        {rightTab === "preview" && (
          <>
            <div
              style={{
                flex: 1,
                minHeight: 220,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                background: "#070709",
                border: "1px solid rgba(250,204,21,0.22)",
                borderRadius: 0,
                overflow: "hidden",
                padding: 8,
              }}
            >
              {lastCapture?.preview_data_url ? (
                <img
                  src={lastCapture.preview_data_url}
                  alt="Live Capture Preview"
                  style={{
                    maxWidth: "100%",
                    maxHeight: "100%",
                    objectFit: "contain",
                    borderRadius: 0,
                  }}
                />
              ) : (
                <div className="panel-sub">
                  왼쪽에서 게임/에뮬레이터 창을 선택한 뒤 [현재 화면 즉시 분석] 또는 [자동 감시]를
                  누르세요.
                </div>
              )}
            </div>

            <div style={{ height: 165, display: "flex", flexDirection: "column", gap: 4 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <b style={{ color: "#fde047", fontSize: 12 }}>실시간 감지 로그</b>
                <button className="crystal-btn sm" onClick={() => setLogs([])}>
                  로그 지우기
                </button>
              </div>
              <div className="scroll-list">
                {logs.length === 0 ? (
                  <div className="panel-sub">아직 캡처 기록이 없습니다.</div>
                ) : (
                  logs.map((l, idx) => (
                    <div key={idx} className="list-card" style={{ cursor: "default", padding: "5px 8px" }}>
                      <div>
                        <span className="tag-chip" style={{ marginRight: 6 }}>
                          {l.screen}
                        </span>
                        <span style={{ fontSize: 11.5 }}>{l.message}</span>
                      </div>
                      <span style={{ fontSize: 10, color: "#78716c" }}>{l.ts}</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </>
        )}

        {rightTab === "drafts" && (
          <div className="scroll-list" style={{ gap: 8 }}>
            {drafts.length === 0 ? (
              <div className="panel-sub">
                감지된 전투 결과 초안이 없습니다. 게임에서 작전 종료 화면이 감지되면 여기에 자동으로
                쌓입니다.
              </div>
            ) : (
              drafts.map((d) => {
                const isEd = editingDraft?.draft_id === d.draft_id;
                const cur = isEd ? editingDraft : d;
                return (
                  <div
                    key={d.draft_id}
                    className="stat-box"
                    style={{ display: "flex", flexDirection: "column", gap: 6 }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <div>
                        <b style={{ color: "#fde047" }}>{cur.stage_code || "미인식 스테이지"}</b>{" "}
                        <span className="tag-chip">
                          {cur.cleared ? `클리어 ${cur.stars}★` : "실패"}
                        </span>{" "}
                        <span className="panel-sub">
                          편성 {cur.squad_count}명 · 배치 {cur.placement_count}개
                        </span>
                      </div>
                      <div style={{ display: "flex", gap: 5 }}>
                        <button
                          className="crystal-btn sm"
                          onClick={() => setEditingDraft(isEd ? null : { ...d })}
                        >
                          {isEd ? "편집 닫기" : "✎ 편집"}
                        </button>
                        <button
                          className="crystal-btn sm primary"
                          onClick={() => handleSaveDraft(cur)}
                        >
                          ✓ 기록 저장
                        </button>
                        <button
                          className="crystal-btn sm danger"
                          onClick={() => handleDiscardDraft(d.draft_id)}
                        >
                          ✕ 삭제
                        </button>
                      </div>
                    </div>

                    {cur.operator_names.length > 0 && (
                      <div style={{ fontSize: 11, color: "#d6d3d1" }}>
                        인식된 편성: {cur.operator_names.join(", ")}
                      </div>
                    )}

                    {isEd && editingDraft && (
                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: "110px 100px 80px 1fr",
                          gap: 6,
                          paddingTop: 6,
                          borderTop: "1px solid rgba(250,204,21,0.18)",
                        }}
                      >
                        <input
                          className="crystal-input"
                          value={editingDraft.stage_code}
                          placeholder="스테이지 코드"
                          onChange={(e) =>
                            setEditingDraft({ ...editingDraft, stage_code: e.target.value })
                          }
                        />
                        <select
                          className="crystal-select"
                          value={editingDraft.cleared ? "1" : "0"}
                          onChange={(e) =>
                            setEditingDraft({ ...editingDraft, cleared: e.target.value === "1" })
                          }
                        >
                          <option value="1">클리어</option>
                          <option value="0">실패</option>
                        </select>
                        <select
                          className="crystal-select"
                          value={editingDraft.stars}
                          onChange={(e) =>
                            setEditingDraft({ ...editingDraft, stars: Number(e.target.value) })
                          }
                        >
                          <option value={3}>3★</option>
                          <option value={2}>2★</option>
                          <option value={1}>1★</option>
                          <option value={0}>0★</option>
                        </select>
                        <input
                          className="crystal-input"
                          value={editingDraft.notes}
                          placeholder="메모..."
                          onChange={(e) =>
                            setEditingDraft({ ...editingDraft, notes: e.target.value })
                          }
                        />
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        )}

        {rightTab === "unscanned" && (
          <div className="scroll-list">
            <div className="panel-sub" style={{ marginBottom: 4 }}>
              아직 로스터에 미등록된 오퍼레이터입니다. 클릭하면 보유 로스터에 즉시 추가됩니다.
            </div>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
                gap: 6,
              }}
            >
              {unscanned.map((op) => (
                <div
                  key={op.char_id}
                  className="list-card"
                  onClick={() => handleQuickAddUnscanned(op)}
                >
                  <div>
                    <span className={`rarity-${op.rarity}`}>{op.rarity}★</span> <b>{op.name}</b>
                    <div style={{ fontSize: 10, color: "#a8a29e" }}>{op.sub_profession_name}</div>
                  </div>
                  <span className="tag-chip">+ 추가</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
