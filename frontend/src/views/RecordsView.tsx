import React, { useEffect, useState } from "react";
import { api, type HealthResponse, type RecordsResponse } from "../api/client";

export const RecordsView: React.FC<{
  health: HealthResponse | null;
  onRecordsChanged?: () => void;
}> = ({ health, onRecordsChanged }) => {
  const [data, setData] = useState<RecordsResponse | null>(null);
  const [importMode, setImportMode] = useState<"copilot" | "bundle">("copilot");
  const [jsonInput, setJsonInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [banner, setBanner] = useState<{ kind: "ok" | "error"; text: string } | null>(null);

  const loadRecords = () => {
    api
      .records(150)
      .then(setData)
      .catch((e) => setBanner({ kind: "error", text: String(e) }));
  };

  useEffect(() => {
    loadRecords();
  }, []);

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

  const handleTrust = async (contributorId: string, action: "quarantine" | "restore") => {
    setBusy(true);
    setBanner(null);
    try {
      const res = await api.updateContributorTrust(contributorId, action, "웹 콘솔 관리");
      setBanner({
        kind: "ok",
        text: `기여자 ${res.contributor_id} 상태 변경 → ${res.status}`,
      });
      loadRecords();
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
          text: `번들 가져오기 완료: ${res.summary_kr || `신규 ${res.imported_count}건 / 중복 ${res.skipped_duplicates}건`}`,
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

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 0, height: "100%", minHeight: 0 }}>
      <div className="stat-grid">
        <div className="stat-box">
          <div className="stat-label">실행 모드</div>
          <div className="stat-value" style={{ color: "#4ade80", fontSize: 14 }}>
            SAFE (100% 읽기 전용)
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">오퍼레이터 · 로드아웃</div>
          <div className="stat-value">
            {health ? `${health.operator_count}명 / ${health.loadout_count}` : "-"}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">패턴 코드북 · 모델 학습량</div>
          <div className="stat-value" style={{ fontSize: 13 }}>
            {health
              ? `3×3(${health.codebook_k_3x3})+4×3(${health.codebook_k_4x3}) · Spx ${health.simplex_trained_samples} / Syn ${health.synergy_trained_samples}`
              : "-"}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">누적 클리어 기록</div>
          <div className="stat-value">{data ? `${data.total}건` : "-"}</div>
        </div>
      </div>

      {banner && <div className={`status-banner ${banner.kind}`}>{banner.text}</div>}

      <div className="split-2" style={{ flex: 1, gridTemplateColumns: "355px 1fr" }}>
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
              return (
                <div
                  key={c.contributor_id}
                  className="list-card"
                  style={{ cursor: "default", flexDirection: "column", alignItems: "stretch", gap: 5 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <div>
                      <b style={{ color: isQ ? "#fb7185" : "#fde047" }}>{c.display_name}</b>
                      <div style={{ fontSize: 10, color: "#a8a29e" }}>
                        {c.contributor_id} · 클리어 {c.clear_count} / 실패 {c.fail_count}
                      </div>
                    </div>
                    {isQ ? (
                      <button
                        className="crystal-btn sm success"
                        disabled={busy}
                        onClick={() => handleTrust(c.contributor_id, "restore")}
                      >
                        복원
                      </button>
                    ) : (
                      <button
                        className="crystal-btn sm danger"
                        disabled={busy}
                        onClick={() => handleTrust(c.contributor_id, "quarantine")}
                      >
                        격리
                      </button>
                    )}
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
                  : 'Stonefish 클리어 기록 번들 JSON을 붙여넣거나 [파일 열기]를 누르세요'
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

        {/* Right: Audited Records Table */}
        <div className="crystal-panel scroll-col">
          <div className="panel-heading">
            <h3 className="panel-title">저장된 클리어 · 실패 경계 기록 (무결성·반례 감사 포함)</h3>
            <button className="crystal-btn sm" onClick={loadRecords}>
              새로고침
            </button>
          </div>
          <div className="scroll-list">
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
              return (
                <div key={r.record_id} className="list-card" style={{ cursor: "default" }}>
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
                      {r.cleared ? `클리어 ${r.stars}★` : "실패(경계)"}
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
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <div style={{ textAlign: "right", fontSize: 10.5, color: "#78716c" }}>
                      <div>{r.contributor_id}</div>
                      <div>{r.created_at}</div>
                    </div>
                    <button
                      className="crystal-btn sm danger"
                      disabled={busy}
                      onClick={() => handleDelete(r.record_id)}
                    >
                      삭제
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
