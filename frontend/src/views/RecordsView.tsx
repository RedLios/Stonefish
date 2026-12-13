import React, { useCallback, useEffect, useState } from "react";
import {
  api,
  type HealthResponse,
  type RecordsResponse,
  type ScoreboardReport,
} from "../api/client";

const FAIL_REASON_OPTIONS = [
  "",
  "초반 코스트/누수",
  "대공 누수",
  "고방어/고마저 돌파 부족",
  "탱커/보스 생존 실패",
  "기믹 대응 부족",
  "배치/화력 총량 부족",
];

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
}> = ({ health, onRecordsChanged }) => {
  const [data, setData] = useState<RecordsResponse | null>(null);
  const [scoreboard, setScoreboard] = useState<ScoreboardReport | null>(null);
  const [rightTab, setRightTab] = useState<RightTab>("records");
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
      api
        .records(PAGE_SIZE, {
          offset: targetPage * PAGE_SIZE,
          stage: st.trim(),
          contributor: contrib,
        })
        .then(setData)
        .catch((e) => setBanner({ kind: "error", text: String(e) }));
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

  const handleTrainSimplex = async () => {
    setBusy(true);
    setBanner(null);
    try {
      const res = await api.trainSimplex(25, { batch_size: 256, cached_only: true });
      setBanner({
        kind: "ok",
        text: `Simplex 학습 완료: ${res.real_record_count}건 (${res.epochs}에폭) · 손실 ${res.final_loss.toFixed(
          4
        )} · 정확도 ${(res.real_accuracy * 100).toFixed(1)}%`,
      });
      onRecordsChanged?.();
    } catch (e) {
      setBanner({ kind: "error", text: `Simplex 학습 실패: ${String(e)}` });
    } finally {
      setBusy(false);
    }
  };

  const handleResetSimplex = async () => {
    if (!window.confirm("Simplex 모델 체크포인트를 삭제하고 물리 사전분포로 초기화할까요?")) {
      return;
    }
    setBusy(true);
    setBanner(null);
    try {
      await api.resetSimplex();
      setBanner({ kind: "ok", text: "Simplex 모델을 물리 사전분포로 초기화했습니다." });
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
      const res = await api.runScoreboard({ k: 10, epochs: 10, max_stages: 40, cached_only: true });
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

  const handleBuildNames = async () => {
    setBusy(true);
    setBanner(null);
    try {
      const res = await api.buildOperatorNames();
      setBanner({
        kind: "ok",
        text: `다국어 오퍼레이터 이름 맵 재생성 완료 (${res.operator_name_count}명)`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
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
      <div className="stat-grid">
        <div className="stat-box">
          <div className="stat-label">활성 서버 · 이름 맵</div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <div className="stat-value" style={{ color: "#4ade80", fontSize: 14 }}>
              {(health?.server || "kr").toUpperCase()} ({health?.operator_count ?? "-"}명)
            </div>
            <button className="crystal-btn sm" disabled={busy} onClick={handleBuildNames}>
              이름맵 갱신
            </button>
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Simplex 모델 (편성 예측)</div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <div className="stat-value" style={{ fontSize: 13 }}>
              {health
                ? `${health.simplex_trained_samples}건 · Acc ${(
                    (health.simplex_last_accuracy || 0) * 100
                  ).toFixed(1)}%`
                : "-"}
            </div>
            <div style={{ display: "flex", gap: 4 }}>
              <button className="crystal-btn sm primary" disabled={busy} onClick={handleTrainSimplex}>
                학습
              </button>
              <button className="crystal-btn sm danger" disabled={busy} onClick={handleResetSimplex}>
                초기화
              </button>
            </div>
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">패턴 코드북 · 시너지/배치 모델</div>
          <div className="stat-value" style={{ fontSize: 13 }}>
            {health
              ? `3×3(${health.codebook_k_3x3})+4×3(${health.codebook_k_4x3}) · Syn ${health.synergy_trained_samples} / Plc ${health.placement_trained_samples ?? 0}`
              : "-"}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">누적 클리어 기록 · 평가</div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <div className="stat-value">{data ? `${data.total.toLocaleString()}건` : "-"}</div>
            <button className="crystal-btn sm" disabled={busy} onClick={handleRunScoreboard}>
              교차검증
            </button>
          </div>
        </div>
      </div>

      {banner && <div className={`status-banner ${banner.kind}`}>{banner.text}</div>}

      <div className="split-2" style={{ flex: 1, gridTemplateColumns: "360px 1fr" }}>
        {/* Left: Contributor Trust & Copilot / Bundle Import-Export */}
        <div className="crystal-panel scroll-col" style={{ gap: 10 }}>
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            <h3 className="panel-title">기여자 샤드 신뢰 관리</h3>
            <button className="crystal-btn sm" disabled={busy} onClick={handleExportBundle}>
              번들 내보내기(.json)
            </button>
          </div>
          <div className="scroll-list" style={{ maxHeight: "42%" }}>
            {data?.contributors.map((c) => {
              const isQ = c.status === "quarantined";
              const isB = c.status === "blocked";
              return (
                <div
                  key={c.contributor_id}
                  className="list-card"
                  style={{ cursor: "default", flexDirection: "column", alignItems: "stretch", gap: 5 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                    <div>
                      <b style={{ color: isQ || isB ? "#fb7185" : "#fde047" }}>{c.display_name}</b>
                      <div style={{ fontSize: 10, color: "#a8a29e" }}>
                        {c.contributor_id} · 클리어 {c.clear_count} / 실패 {c.fail_count}
                        {c.trust_weight !== undefined ? ` · w=${c.trust_weight}` : ""}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 4 }}>
                      {isQ || isB ? (
                        <button
                          className="crystal-btn sm success"
                          disabled={busy}
                          onClick={() => handleTrust(c.contributor_id, "restore")}
                        >
                          복원
                        </button>
                      ) : (
                        <button
                          className="crystal-btn sm"
                          disabled={busy}
                          onClick={() => handleTrust(c.contributor_id, "quarantine")}
                        >
                          격리
                        </button>
                      )}
                      {!isB && (
                        <button
                          className="crystal-btn sm danger"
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
            })}
          </div>

          <div
            style={{
              borderTop: "1px solid rgba(250,204,21,0.2)",
              paddingTop: 10,
              display: "flex",
              flexDirection: "column",
              gap: 6,
              flex: 1,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div style={{ display: "flex", gap: 4 }}>
                <button
                  className={`crystal-btn sm ${importMode === "copilot" ? "primary" : ""}`}
                  onClick={() => setImportMode("copilot")}
                >
                  MAA Copilot
                </button>
                <button
                  className={`crystal-btn sm ${importMode === "bundle" ? "primary" : ""}`}
                  onClick={() => setImportMode("bundle")}
                >
                  기록 번들
                </button>
              </div>
              <label className="crystal-btn sm" style={{ cursor: "pointer" }}>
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
              className="crystal-textarea"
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
              className="crystal-btn primary"
              disabled={busy || !jsonInput.trim()}
              onClick={handleImport}
            >
              {importMode === "copilot" ? "Copilot 기록 가져오기" : "번들 무결성 검증 후 가져오기"}
            </button>
          </div>
        </div>

        {/* Right: Records / Scoreboard / Import Batches */}
        <div className="crystal-panel scroll-col" style={{ gap: 8 }}>
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <button
                className={`crystal-btn sm ${rightTab === "records" ? "primary" : ""}`}
                onClick={() => setRightTab("records")}
              >
                클리어 기록 ({filteredTotal.toLocaleString()})
              </button>
              <button
                className={`crystal-btn sm ${rightTab === "scoreboard" ? "primary" : ""}`}
                onClick={() => setRightTab("scoreboard")}
              >
                스코어보드 (교차검증)
              </button>
              <button
                className={`crystal-btn sm ${rightTab === "batches" ? "primary" : ""}`}
                onClick={() => setRightTab("batches")}
              >
                임포트 배치 ({data?.import_batches?.length ?? 0})
              </button>
            </div>
            <button
              className="crystal-btn sm"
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
                  className="crystal-input"
                  style={{ width: 170 }}
                  placeholder="스테이지 필터 (예: 1-7)"
                  value={stageFilter}
                  onChange={(e) => {
                    setStageFilter(e.target.value);
                    setPage(0);
                  }}
                />
                <select
                  className="crystal-input"
                  style={{ width: 170 }}
                  value={contribFilter}
                  onChange={(e) => {
                    setContribFilter(e.target.value);
                    setPage(0);
                  }}
                >
                  <option value="">전체 기여자</option>
                  {data?.contributors.map((c) => (
                    <option key={c.contributor_id} value={c.contributor_id}>
                      {c.display_name} ({c.record_count})
                    </option>
                  ))}
                </select>
                <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 6, fontSize: 11 }}>
                  <button
                    className="crystal-btn sm"
                    disabled={page <= 0}
                    onClick={() => setPage((p) => Math.max(0, p - 1))}
                  >
                    이전
                  </button>
                  <span style={{ color: "#d6d3d1" }}>
                    {page + 1} / {totalPages}
                  </span>
                  <button
                    className="crystal-btn sm"
                    disabled={page + 1 >= totalPages}
                    onClick={() => setPage((p) => p + 1)}
                  >
                    다음
                  </button>
                </div>
              </div>

              <div className="scroll-list">
                {(!data?.items || data.items.length === 0) && (
                  <div style={{ fontSize: 12, color: "#a8a29e", padding: 12 }}>
                    표시할 클리어 기록이 없습니다.
                  </div>
                )}
                {data?.items.map((r) => {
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
                  return (
                    <div
                      key={r.record_id}
                      className="list-card"
                      style={{ cursor: "default", flexDirection: "column", alignItems: "stretch", gap: 6 }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                        <div>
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
                            {r.cleared ? `클리어 ${r.stars}★` : `실패${r.fail_reason ? ` · ${r.fail_reason}` : ""}`}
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
                            편성 {r.squad.length}명 · 배치 {r.placement_count}개 · {r.source}
                          </span>
                          {r.notes && (
                            <div style={{ fontSize: 10.5, color: "#a8a29e", marginTop: 2 }}>{r.notes}</div>
                          )}
                          {r.audit && r.audit.reasons.length > 0 && (
                            <div style={{ fontSize: 10, color: "#fdba74", marginTop: 2 }}>
                              감사 사유: {r.audit.reasons.join(" · ")}
                            </div>
                          )}
                        </div>
                        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                          <div style={{ textAlign: "right", fontSize: 10.5, color: "#78716c" }}>
                            <div>{r.contributor_id}</div>
                            <div>{r.created_at}</div>
                          </div>
                          <button
                            className="crystal-btn sm"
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
                            className="crystal-btn sm danger"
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
                          <label style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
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
                              className="crystal-input"
                              style={{ width: 80 }}
                              value={editing.stars}
                              onChange={(e) => setEditing({ ...editing, stars: Number(e.target.value) })}
                            >
                              <option value={3}>3★</option>
                              <option value={2}>2★</option>
                              <option value={1}>1★</option>
                            </select>
                          ) : (
                            <select
                              className="crystal-input"
                              style={{ width: 165 }}
                              value={editing.fail_reason}
                              onChange={(e) => setEditing({ ...editing, fail_reason: e.target.value })}
                            >
                              {FAIL_REASON_OPTIONS.map((opt) => (
                                <option key={opt} value={opt}>
                                  {opt || "(실패 사유 없음)"}
                                </option>
                              ))}
                            </select>
                          )}
                          <label style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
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
                            className="crystal-input"
                            style={{ flex: 1, minWidth: 160 }}
                            placeholder="메모"
                            value={editing.notes}
                            onChange={(e) => setEditing({ ...editing, notes: e.target.value })}
                          />
                          <button className="crystal-btn sm primary" disabled={busy} onClick={handleSaveEdit}>
                            저장
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </>
          )}

          {rightTab === "scoreboard" && (
            <div className="scroll-list" style={{ gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div style={{ fontSize: 12, color: "#d6d3d1" }}>
                  {scoreboard
                    ? `최근 평가: 기록 ${scoreboard.n_records}건 · 스테이지 ${scoreboard.n_stages}개 · ${scoreboard.n_folds}-fold · k=${scoreboard.k}`
                    : "아직 저장된 스코어보드가 없습니다."}
                </div>
                <button className="crystal-btn sm primary" disabled={busy} onClick={handleRunScoreboard}>
                  스테이지 교차검증 실행
                </button>
              </div>
              {scoreboard && !scoreboard.insufficient_data && (
                <>
                  {(["outcome", "ranking"] as const).map((task) => {
                    const rows = scoreboard.results.filter((r) => r.task === task);
                    if (!rows.length) return null;
                    return (
                      <div key={task} className="list-card" style={{ cursor: "default", flexDirection: "column", alignItems: "stretch", gap: 6 }}>
                        <b style={{ color: "#fde047", fontSize: 12.5 }}>
                          {task === "outcome"
                            ? "클리어 확률 예측 (Brier · Log-Loss 낮을수록, Accuracy 높을수록 우수)"
                            : `오퍼레이터 추천 순위 (Recall@${scoreboard.k} 높을수록 우수)`}
                        </b>
                        {rows.map((row) => (
                          <div
                            key={row.name}
                            style={{
                              display: "flex",
                              justifyContent: "space-between",
                              alignItems: "center",
                              fontSize: 12,
                              padding: "4px 6px",
                              borderRadius: 4,
                              background: "rgba(15, 23, 42, 0.55)",
                            }}
                          >
                            <span style={{ fontFamily: "var(--font-mono)", fontWeight: 700 }}>{row.name}</span>
                            {row.error ? (
                              <span style={{ color: "#fb7185" }}>{row.error}</span>
                            ) : (
                              <span style={{ fontFamily: "var(--font-mono)", color: "#bbf7d0" }}>
                                n={row.n} ·{" "}
                                {Object.entries(row.metrics)
                                  .map(([k, v]) => `${k}=${v.toFixed(4)}`)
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
              {(!data?.import_batches || data.import_batches.length === 0) && (
                <div style={{ fontSize: 12, color: "#a8a29e", padding: 12 }}>
                  임포트 배치 이력이 없습니다.
                </div>
              )}
              {data?.import_batches?.map((b) => (
                <div key={b.batch_id} className="list-card" style={{ cursor: "default" }}>
                  <div>
                    <b style={{ color: b.rolled_back ? "#78716c" : "#fde047" }}>{b.batch_id}</b>{" "}
                    <span className="tag-chip">{b.rolled_back ? "롤백됨" : `신규 ${b.imported_count}건`}</span>{" "}
                    <span style={{ fontSize: 11, color: "#a8a29e" }}>
                      중복 {b.skipped_duplicates}건 · 기여자 {b.contributor_ids.join(", ")}
                    </span>
                    <div style={{ fontSize: 10, color: "#78716c", marginTop: 2 }}>{b.imported_at}</div>
                  </div>
                  {!b.rolled_back && (
                    <button
                      className="crystal-btn sm danger"
                      disabled={busy}
                      onClick={() => handleRollbackBatch(b.batch_id)}
                    >
                      배치 롤백
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
