import React, { useCallback, useEffect, useState } from "react";
import {
  api,
  type HealthResponse,
  type RecordsResponse,
  type ScoreboardReport,
} from "../api/client";
import { getEnumUrlParam, updateUrlParams } from "../utils/urlState";

const FAIL_REASON_OPTIONS = [
  "",
  "초반 코스트/누수",
  "대공 누수",
  "고방어/고마저 돌파 부족",
  "탱커/보스 생존 실패",
  "기믹 대응 부족",
  "배치/화력 총량 부족",
];

const MODEL_NAME_KR: Record<string, string> = {
  base_rate: "기준선 (평균 클리어율)",
  simplex: "Simplex 편성 예측",
  popularity: "인기도 기준선",
  stage_recommender: "스테이지 추천기",
};

const METRIC_LABEL_KR: Record<string, { label: string; pct?: boolean }> = {
  brier: { label: "Brier" },
  log_loss: { label: "Log-Loss" },
  accuracy: { label: "정확도", pct: true },
};

function formatMetricPair(key: string, val: number): string {
  const mapped = METRIC_LABEL_KR[key];
  if (mapped) {
    return `${mapped.label} ${mapped.pct ? `${(val * 100).toFixed(1)}%` : val.toFixed(4)}`;
  }
  if (key.startsWith("recall@")) {
    return `Recall@${key.slice(7)} ${(val * 100).toFixed(1)}%`;
  }
  return `${key} ${val.toFixed(4)}`;
}

function formatTimestamp(iso: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(
    d.getHours()
  )}:${pad(d.getMinutes())}`;
}

const PAGE_SIZE = 50;

type RightTab = "records" | "scoreboard" | "batches";

interface EditDraft {
  record_id: string;
  cleared: boolean;
  stars: number;
  challenge_mode: boolean;
  fail_reason: string;
  notes: string;
}

export const RecordsView: React.FC<{
  health: HealthResponse | null;
  onRecordsChanged?: () => void;
  advancedMode?: boolean;
}> = ({ health, onRecordsChanged, advancedMode = false }) => {
  const [data, setData] = useState<RecordsResponse | null>(null);
  const [loadingData, setLoadingData] = useState(true);
  const [scoreboard, setScoreboard] = useState<ScoreboardReport | null>(null);
  const [rightTab, setRightTab] = useState<RightTab>(() =>
    getEnumUrlParam("sub", ["records", "scoreboard", "batches"] as const, "records")
  );

  useEffect(() => {
    if (!advancedMode && rightTab !== "records") {
      setRightTab("records");
    }
  }, [advancedMode, rightTab]);

  useEffect(() => {
    updateUrlParams({ sub: rightTab });
  }, [rightTab]);
  const [importMode, setImportMode] = useState<"copilot" | "bundle">("copilot");
  const [jsonInput, setJsonInput] = useState("");
  const [stageFilter, setStageFilter] = useState("");
  const [contribFilter, setContribFilter] = useState("");
  const [page, setPage] = useState(0);
  const [editing, setEditing] = useState<EditDraft | null>(null);
  const [busy, setBusy] = useState(false);
  const [banner, setBanner] = useState<{ kind: "ok" | "error"; text: string } | null>(null);

  const loadRecords = useCallback(
    (targetPage = page, st = stageFilter, contrib = contribFilter) => {
      setLoadingData(true);
      api
        .records(PAGE_SIZE, {
          offset: targetPage * PAGE_SIZE,
          stage: st.trim(),
          contributor: contrib,
        })
        .then(setData)
        .catch((e) => setBanner({ kind: "error", text: String(e) }))
        .finally(() => setLoadingData(false));
    },
    [page, stageFilter, contribFilter]
  );

  const loadScoreboard = useCallback(() => {
    api
      .getScoreboard()
      .then((res) => setScoreboard(res.report))
      .catch(() => {});
  }, []);

  useEffect(() => {
    loadRecords(page, stageFilter, contribFilter);
  }, [loadRecords, page, stageFilter, contribFilter]);

  useEffect(() => {
    loadScoreboard();
  }, [loadScoreboard]);

  const handleDelete = async (recordId: string) => {
    setBusy(true);
    setBanner(null);
    try {
      await api.deleteClearRecord(recordId);
      setBanner({ kind: "ok", text: `기록 삭제됨: ${recordId}` });
      loadRecords();
      onRecordsChanged?.();
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleSaveEdit = async () => {
    if (!editing) return;
    setBusy(true);
    setBanner(null);
    try {
      await api.updateClearRecord(editing);
      setBanner({ kind: "ok", text: `기록 수정 완료: ${editing.record_id}` });
      setEditing(null);
      loadRecords();
      onRecordsChanged?.();
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleTrust = async (
    contributorId: string,
    action: "quarantine" | "restore" | "block"
  ) => {
    if (
      action === "block" &&
      !window.confirm(
        `기여자 '${contributorId}'를 차단하고 저장된 모든 기록 샤드를 영구 삭제할까요?`
      )
    ) {
      return;
    }
    setBusy(true);
    setBanner(null);
    try {
      const res = await api.updateContributorTrust(contributorId, action, "웹 콘솔 관리");
      setBanner({
        kind: "ok",
        text: `기여자 ${res.contributor_id} 상태 변경 → ${res.status}${
          res.removed_count !== undefined ? ` (삭제 ${res.removed_count}건)` : ""
        }`,
      });
      loadRecords();
      onRecordsChanged?.();
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleRollbackBatch = async (batchId: string) => {
    if (!window.confirm(`임포트 배치 '${batchId}'의 모든 기록을 롤백(삭제)할까요?`)) return;
    setBusy(true);
    setBanner(null);
    try {
      const res = await api.rollbackImportBatch(batchId);
      setBanner({
        kind: "ok",
        text: `배치 ${res.batch_id} 롤백 완료 (${res.removed_count}건 제거)`,
      });
      loadRecords();
      onRecordsChanged?.();
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleRunScoreboard = async () => {
    setBusy(true);
    setBanner(null);
    try {
      const res = await api.runScoreboard({
        k: 10,
        epochs: 10,
        max_stages: 40,
        cached_only: true,
      });
      setScoreboard(res.report);
      setRightTab("scoreboard");
      setBanner({
        kind: "ok",
        text: res.report
          ? `스코어보드 평가 완료 (${res.report.n_records}건 / ${res.report.n_stages}개 스테이지 / ${res.report.n_folds}-fold)`
          : "스코어보드 평가 완료",
      });
    } catch (e) {
      setBanner({ kind: "error", text: `스코어보드 평가 실패: ${String(e)}` });
    } finally {
      setBusy(false);
    }
  };

  const handleImport = async () => {
    if (!jsonInput.trim()) return;
    setBusy(true);
    setBanner(null);
    try {
      const parsed = JSON.parse(jsonInput);
      if (importMode === "copilot") {
        const res = await api.importCopilot(parsed);
        setBanner({
          kind: "ok",
          text: `MAA Copilot 가져오기 완료: ${res.stage_code} (편성 ${res.squad_count}명 · 배치 ${res.placement_count}개)`,
        });
      } else {
        const res = await api.importRecordsBundle(parsed);
        setBanner({
          kind: "ok",
          text: `번들 가져오기 완료: ${
            res.summary_kr || `신규 ${res.imported_count}건 / 중복 ${res.skipped_duplicates}건`
          }`,
        });
      }
      setJsonInput("");
      loadRecords();
      onRecordsChanged?.();
    } catch (e) {
      setBanner({ kind: "error", text: `가져오기 오류: ${String(e)}` });
    } finally {
      setBusy(false);
    }
  };

  const handleExportBundle = async () => {
    setBusy(true);
    setBanner(null);
    try {
      const res = await api.exportRecordsBundle(true);
      const blob = new Blob([JSON.stringify(res.bundle, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `stonefish_clear_bundle_${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setBanner({
        kind: "ok",
        text: `커뮤니티 클리어 번들 내보내기 완료 (${res.record_count}건)`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleUploadBundleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      setImportMode("bundle");
      setJsonInput(text);
    } catch (err) {
      setBanner({ kind: "error", text: String(err) });
    }
    e.target.value = "";
  };

  const filteredTotal = data?.filtered_total ?? data?.total ?? 0;
  const totalPages = Math.max(1, Math.ceil(filteredTotal / PAGE_SIZE));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 0, height: "100%", minHeight: 0 }}>
      {/* Clean Read-Only KPI Summary Bar (Advanced Mode only) */}
      {advancedMode && (
      <div className="stat-grid">
        <div className="stat-box">
          <div className="stat-label">활성 서버 · 오퍼레이터</div>
          <div className="stat-value" style={{ color: "#4ade80", fontSize: 15 }}>
            {(health?.server || "kr").toUpperCase()} · {health?.operator_count ?? "-"}명
          </div>
        </div>
        <div
          className="stat-box"
          title="전체 누적 기록 중 캐시된 스테이지·유효 편성 조건을 충족해 Simplex 학습에 사용된 샘플 수입니다."
        >
          <div className="stat-label">Simplex 모델 (유효 학습 샘플)</div>
          <div className="stat-value" style={{ fontSize: 14 }}>
            {health
              ? `${health.simplex_trained_samples.toLocaleString()}건 · 정확도 ${(
                  (health.simplex_last_accuracy || 0) * 100
                ).toFixed(1)}%`
              : "-"}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">패턴 코드북 · 시너지/배치</div>
          <div className="stat-value" style={{ fontSize: 14 }}>
            {health
              ? `3×3(${health.codebook_k_3x3})+4×3(${health.codebook_k_4x3}) · Syn ${health.synergy_trained_samples} / Plc ${health.placement_trained_samples ?? 0}`
              : "-"}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">전체 누적 클리어 기록</div>
          <div className="stat-value" style={{ fontSize: 15 }}>
            {data ? `${data.total.toLocaleString()}건` : loadingData ? "로딩 중..." : "-"}
          </div>
        </div>
      </div>
      )}

      {banner && <div className={`status-banner ${banner.kind}`}>{banner.text}</div>}

      <div className="split-2" style={{ flex: 1, gridTemplateColumns: "minmax(300px, 355px) minmax(0, 1fr)" }}>
        {/* Left: Contributor Trust (Advanced) & Copilot / Bundle Import-Export */}
        <div className="sf-panel scroll-col" style={{ gap: 10 }}>
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            <h3 className="panel-title">
              {advancedMode ? "기여자 샤드 신뢰 관리" : "공략 가져오기 · 내보내기"}
            </h3>
            <button className="sf-btn sm" disabled={busy} onClick={handleExportBundle}>
              번들 내보내기(.json)
            </button>
          </div>
          {!advancedMode && (
            <div className="panel-sub" style={{ lineHeight: 1.45 }}>
              <b>MAA Copilot</b>(zoot.plus 등에서 받은 자동작전 JSON)이나 Stonefish 기록 번들을
              붙여넣어 내 공략 목록에 추가할 수 있습니다.
            </div>
          )}
          {advancedMode && (
          <div className="scroll-list" style={{ flex: "0 1 auto", maxHeight: "42%" }}>
            {loadingData && !data ? (
              <>
                <div className="skeleton-card" style={{ height: 52 }} />
                <div className="skeleton-card" style={{ height: 52 }} />
              </>
            ) : !data?.contributors || data.contributors.length === 0 ? (
              <div className="panel-sub" style={{ padding: 8 }}>
                등록된 기여자 샤드가 없습니다.
              </div>
            ) : (
              data.contributors.map((c) => {
                const isQ = c.status === "quarantined";
                const isB = c.status === "blocked";
                return (
                  <div
                    key={c.contributor_id}
                    className="list-card"
                    style={{
                      cursor: "default",
                      flexDirection: "column",
                      alignItems: "stretch",
                      gap: 5,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 6,
                      }}
                    >
                      <div className="op-info-col">
                        <b style={{ color: isQ || isB ? "#fb7185" : "#fde047" }}>
                          {c.display_name}
                        </b>
                        <div style={{ fontSize: 10, color: "var(--text-muted)" }}>
                          {c.contributor_id} · 클리어 {c.clear_count.toLocaleString()} / 실패{" "}
                          {c.fail_count.toLocaleString()}
                          {c.trust_weight !== undefined ? ` · 가중 ${c.trust_weight}` : ""}
                        </div>
                      </div>
                      <div style={{ display: "flex", gap: 4, flexShrink: 0 }}>
                        {isQ || isB ? (
                          <button
                            className="sf-btn sm success"
                            disabled={busy}
                            onClick={() => handleTrust(c.contributor_id, "restore")}
                          >
                            복원
                          </button>
                        ) : (
                          <button
                            className="sf-btn sm"
                            disabled={busy}
                            onClick={() => handleTrust(c.contributor_id, "quarantine")}
                          >
                            격리
                          </button>
                        )}
                        {!isB && (
                          <button
                            className="sf-btn sm danger"
                            disabled={busy}
                            onClick={() => handleTrust(c.contributor_id, "block")}
                          >
                            차단
                          </button>
                        )}
                      </div>
                    </div>
                    {c.suspect_label && c.suspect_label !== "정상" && (
                      <span className="tag-chip scale-4x3">{c.suspect_label}</span>
                    )}
                  </div>
                );
              })
            )}
          </div>
          )}

          <div
            style={{
              borderTop: advancedMode ? "1px solid rgba(250,204,21,0.2)" : "none",
              paddingTop: advancedMode ? 10 : 0,
              display: "flex",
              flexDirection: "column",
              gap: 6,
              flex: 1,
              minHeight: 160,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div style={{ display: "flex", gap: 4 }}>
                <button
                  className={`sf-btn sm ${importMode === "copilot" ? "primary" : ""}`}
                  onClick={() => setImportMode("copilot")}
                >
                  MAA Copilot
                </button>
                <button
                  className={`sf-btn sm ${importMode === "bundle" ? "primary" : ""}`}
                  onClick={() => setImportMode("bundle")}
                >
                  기록 번들
                </button>
              </div>
              <label className="sf-btn sm" style={{ cursor: "pointer" }}>
                파일 열기
                <input
                  type="file"
                  accept=".json,application/json"
                  style={{ display: "none" }}
                  onChange={handleUploadBundleFile}
                />
              </label>
            </div>
            <textarea
              className="sf-textarea"
              style={{ flex: 1, minHeight: 90 }}
              placeholder={
                importMode === "copilot"
                  ? 'MAA Copilot JSON을 붙여넣으세요 ({"stage_name": "...", "opers": [...], "actions": [...]})'
                  : "Stonefish 클리어 기록 번들 JSON을 붙여넣거나 [파일 열기]를 누르세요"
              }
              value={jsonInput}
              onChange={(e) => setJsonInput(e.target.value)}
            />
            <button
              className="sf-btn primary"
              disabled={busy || !jsonInput.trim()}
              onClick={handleImport}
            >
              {importMode === "copilot" ? "Copilot 기록 가져오기" : "번들 무결성 검증 후 가져오기"}
            </button>
          </div>
        </div>

        {/* Right: Records / Scoreboard / Import Batches */}
        <div className="sf-panel scroll-col" style={{ gap: 8 }}>
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            {advancedMode ? (
              <div className="subtab-bar" style={{ borderBottom: "none" }}>
                <button
                  className={`subtab-btn ${rightTab === "records" ? "active" : ""}`}
                  onClick={() => setRightTab("records")}
                >
                  클리어 기록 ({filteredTotal.toLocaleString()})
                </button>
                <button
                  className={`subtab-btn ${rightTab === "scoreboard" ? "active" : ""}`}
                  onClick={() => setRightTab("scoreboard")}
                >
                  스코어보드 (교차검증)
                </button>
                <button
                  className={`subtab-btn ${rightTab === "batches" ? "active" : ""}`}
                  onClick={() => setRightTab("batches")}
                >
                  임포트 배치 ({data?.import_batches?.length ?? 0})
                </button>
              </div>
            ) : (
              <h3 className="panel-title">
                클리어 기록 ({filteredTotal.toLocaleString()}건)
              </h3>
            )}
            <button
              className="sf-btn sm"
              disabled={busy}
              onClick={() => {
                loadRecords();
                loadScoreboard();
              }}
            >
              새로고침
            </button>
          </div>

          {rightTab === "records" && (
            <>
              <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                <input
                  className="sf-input"
                  style={{ width: 170 }}
                  placeholder="스테이지 필터 (예: 1-7)"
                  value={stageFilter}
                  onChange={(e) => {
                    setStageFilter(e.target.value);
                    setPage(0);
                  }}
                />
                <select
                  className="sf-select"
                  style={{ width: 180 }}
                  value={contribFilter}
                  onChange={(e) => {
                    setContribFilter(e.target.value);
                    setPage(0);
                  }}
                >
                  <option value="">전체 기여자</option>
                  {data?.contributors.map((c) => (
                    <option key={c.contributor_id} value={c.contributor_id}>
                      {c.display_name} ({c.record_count.toLocaleString()})
                    </option>
                  ))}
                </select>
                <div
                  style={{
                    marginLeft: "auto",
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    fontSize: 11,
                  }}
                >
                  <button
                    className="sf-btn sm"
                    disabled={page <= 0}
                    onClick={() => setPage((p) => Math.max(0, p - 1))}
                  >
                    이전
                  </button>
                  <span style={{ color: "#d6d3d1", fontFamily: "var(--font-mono)" }}>
                    {page + 1} / {totalPages}
                  </span>
                  <button
                    className="sf-btn sm"
                    disabled={page + 1 >= totalPages}
                    onClick={() => setPage((p) => p + 1)}
                  >
                    다음
                  </button>
                </div>
              </div>

              <div className="scroll-list">
                {loadingData && !data ? (
                  <>
                    <div className="skeleton-card" style={{ height: 56 }} />
                    <div className="skeleton-card" style={{ height: 56 }} />
                    <div className="skeleton-card" style={{ height: 56 }} />
                  </>
                ) : !data?.items || data.items.length === 0 ? (
                  <div className="empty-state-box">
                    <div className="empty-state-title">표시할 클리어 기록이 없습니다</div>
                    <div className="empty-state-desc">
                      필터 조건을 완화하거나 좌측에서 MAA Copilot / 번들 JSON을 가져오세요.
                    </div>
                  </div>
                ) : (
                  data.items.map((r) => {
                    const sev = r.audit?.severity || "ok";
                    const badgeColor =
                      sev === "error" ? "#fecdd3" : sev === "warn" ? "#fed7aa" : "#bbf7d0";
                    const badgeBorder =
                      sev === "error"
                        ? "rgba(251,113,133,0.5)"
                        : sev === "warn"
                        ? "rgba(251,146,60,0.5)"
                        : "rgba(74,222,128,0.35)";
                    const isEditingThis = editing?.record_id === r.record_id;
                    const showSource = r.source && r.source !== r.contributor_id;
                    return (
                      <div
                        key={r.record_id}
                        className="list-card"
                        style={{
                          cursor: "default",
                          flexDirection: "column",
                          alignItems: "stretch",
                          gap: 6,
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            gap: 8,
                          }}
                        >
                          <div className="op-info-col">
                            <b style={{ color: "#fde047" }}>{r.stage_code}</b>{" "}
                            <span
                              className="tag-chip"
                              style={{
                                color: r.cleared ? "#bbf7d0" : "#fecdd3",
                                borderColor: r.cleared
                                  ? "rgba(74,222,128,0.4)"
                                  : "rgba(251,113,133,0.4)",
                              }}
                            >
                              {r.cleared
                                ? `클리어 ${r.stars}★`
                                : `실패${r.fail_reason ? ` · ${r.fail_reason}` : ""}`}
                            </span>{" "}
                            {r.audit && (
                              <span
                                className="tag-chip"
                                title={r.audit.reasons.join(" / ") || "정상 데이터"}
                                style={{ color: badgeColor, borderColor: badgeBorder }}
                              >
                                {r.audit.badge}
                              </span>
                            )}{" "}
                            {r.challenge_mode && <span className="tag-chip scale-4x3">강습</span>}{" "}
                            <span style={{ fontSize: 11.5, color: "#d6d3d1" }}>
                              편성 {r.squad.length}명 · 배치 {r.placement_count}개
                              {showSource ? ` · ${r.source}` : ""}
                            </span>
                            {r.notes && (
                              <div style={{ fontSize: 10.5, color: "var(--text-muted)", marginTop: 2 }}>
                                {r.notes}
                              </div>
                            )}
                            {r.audit && r.audit.reasons.length > 0 && (
                              <div style={{ fontSize: 10, color: "#fdba74", marginTop: 2 }}>
                                감사 사유: {r.audit.reasons.join(" · ")}
                              </div>
                            )}
                          </div>
                          <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
                            <div
                              style={{
                                textAlign: "right",
                                fontSize: 10.5,
                                color: "var(--text-dim)",
                                fontFamily: "var(--font-mono)",
                              }}
                            >
                              <div>{r.contributor_id}</div>
                              <div title={r.created_at}>{formatTimestamp(r.created_at)}</div>
                            </div>
                            <button
                              className="sf-btn sm"
                              disabled={busy}
                              onClick={() =>
                                setEditing(
                                  isEditingThis
                                    ? null
                                    : {
                                        record_id: r.record_id,
                                        cleared: r.cleared,
                                        stars: r.stars,
                                        challenge_mode: r.challenge_mode,
                                        fail_reason: r.fail_reason || "",
                                        notes: r.notes || "",
                                      }
                                )
                              }
                            >
                              {isEditingThis ? "닫기" : "편집"}
                            </button>
                            <button
                              className="sf-btn sm danger"
                              disabled={busy}
                              onClick={() => handleDelete(r.record_id)}
                            >
                              삭제
                            </button>
                          </div>
                        </div>

                        {isEditingThis && editing && (
                          <div
                            style={{
                              borderTop: "1px solid rgba(250,204,21,0.2)",
                              paddingTop: 8,
                              display: "flex",
                              flexWrap: "wrap",
                              gap: 8,
                              alignItems: "center",
                              fontSize: 11.5,
                            }}
                          >
                            <label className="sf-check">
                              <input
                                type="checkbox"
                                checked={editing.cleared}
                                onChange={(e) =>
                                  setEditing({
                                    ...editing,
                                    cleared: e.target.checked,
                                    stars: e.target.checked ? Math.max(1, editing.stars) : 0,
                                  })
                                }
                              />
                              클리어
                            </label>
                            {editing.cleared ? (
                              <select
                                className="sf-select"
                                style={{ width: 80 }}
                                value={editing.stars}
                                onChange={(e) =>
                                  setEditing({ ...editing, stars: Number(e.target.value) })
                                }
                              >
                                <option value={3}>3★</option>
                                <option value={2}>2★</option>
                                <option value={1}>1★</option>
                              </select>
                            ) : (
                              <select
                                className="sf-select"
                                style={{ width: 165 }}
                                value={editing.fail_reason}
                                onChange={(e) =>
                                  setEditing({ ...editing, fail_reason: e.target.value })
                                }
                              >
                                {FAIL_REASON_OPTIONS.map((opt) => (
                                  <option key={opt} value={opt}>
                                    {opt || "(실패 사유 없음)"}
                                  </option>
                                ))}
                              </select>
                            )}
                            <label className="sf-check">
                              <input
                                type="checkbox"
                                checked={editing.challenge_mode}
                                onChange={(e) =>
                                  setEditing({ ...editing, challenge_mode: e.target.checked })
                                }
                              />
                              강습
                            </label>
                            <input
                              className="sf-input"
                              style={{ flex: 1, minWidth: 160 }}
                              placeholder="메모"
                              value={editing.notes}
                              onChange={(e) => setEditing({ ...editing, notes: e.target.value })}
                            />
                            <button
                              className="sf-btn sm primary"
                              disabled={busy}
                              onClick={handleSaveEdit}
                            >
                              저장
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </>
          )}

          {rightTab === "scoreboard" && (
            <div className="scroll-list" style={{ gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div style={{ fontSize: 12, color: "#d6d3d1" }}>
                  {scoreboard
                    ? `최근 평가: 기록 ${scoreboard.n_records.toLocaleString()}건 · 스테이지 ${scoreboard.n_stages}개 · ${scoreboard.n_folds}-fold · Top-${scoreboard.k}`
                    : "아직 저장된 스코어보드가 없습니다."}
                </div>
                <button
                  className="sf-btn sm primary"
                  disabled={busy}
                  onClick={handleRunScoreboard}
                >
                  {busy ? "평가 중..." : "스테이지 교차검증 실행"}
                </button>
              </div>
              {scoreboard && !scoreboard.insufficient_data && (
                <>
                  {(["outcome", "ranking"] as const).map((task) => {
                    const rows = scoreboard.results.filter((r) => r.task === task);
                    if (!rows.length) return null;
                    return (
                      <div
                        key={task}
                        className="list-card"
                        style={{
                          cursor: "default",
                          flexDirection: "column",
                          alignItems: "stretch",
                          gap: 6,
                        }}
                      >
                        <b style={{ color: "#fde047", fontSize: 12.5 }}>
                          {task === "outcome"
                            ? "클리어 확률 예측 (Brier · Log-Loss 낮을수록, 정확도 높을수록 우수)"
                            : `오퍼레이터 추천 순위 (Recall@${scoreboard.k} 높을수록 우수)`}
                        </b>
                        {rows.map((row) => (
                          <div
                            key={row.name}
                            style={{
                              display: "flex",
                              justifyContent: "space-between",
                              alignItems: "center",
                              gap: 8,
                              fontSize: 12,
                              padding: "6px 8px",
                              background: "rgba(15, 23, 42, 0.55)",
                            }}
                          >
                            <span style={{ fontWeight: 700 }} title={row.name}>
                              {MODEL_NAME_KR[row.name] || row.name}
                            </span>
                            {row.error ? (
                              <span style={{ color: "#fb7185" }}>{row.error}</span>
                            ) : (
                              <span style={{ fontFamily: "var(--font-mono)", color: "#bbf7d0" }}>
                                n={row.n} ·{" "}
                                {Object.entries(row.metrics)
                                  .map(([k, v]) => formatMetricPair(k, v))
                                  .join(" · ")}
                              </span>
                            )}
                          </div>
                        ))}
                      </div>
                    );
                  })}
                </>
              )}
              {scoreboard?.insufficient_data && (
                <div className="status-banner error">데이터 부족: {scoreboard.reason}</div>
              )}
            </div>
          )}

          {rightTab === "batches" && (
            <div className="scroll-list">
              {!data?.import_batches || data.import_batches.length === 0 ? (
                <div className="empty-state-box">
                  <div className="empty-state-title">임포트 배치 이력이 없습니다</div>
                  <div className="empty-state-desc">
                    번들 JSON을 가져오면 롤백 가능한 배치 단위로 여기에 기록됩니다.
                  </div>
                </div>
              ) : (
                data.import_batches.map((b) => (
                  <div key={b.batch_id} className="list-card" style={{ cursor: "default" }}>
                    <div className="op-info-col">
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <b style={{ color: "#fde047", fontFamily: "var(--font-mono)" }}>
                          {b.batch_id}
                        </b>
                        {b.rolled_back && <span className="tag-chip scale-4x3">롤백됨</span>}
                      </div>
                      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                        {b.source_file || "직접 입력"} · 신규 {b.imported_count}건 (중복{" "}
                        {b.skipped_duplicates}건) · {formatTimestamp(b.imported_at)}
                      </div>
                    </div>
                    {!b.rolled_back && (
                      <button
                        className="sf-btn sm danger"
                        disabled={busy}
                        onClick={() => handleRollbackBatch(b.batch_id)}
                      >
                        롤백
                      </button>
                    )}
                  </div>
                ))
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
