import React, { useEffect, useState } from "react";
import { api, type HealthResponse, type RecordsResponse } from "../api/client";

export const RecordsView: React.FC<{ health: HealthResponse | null }> = ({ health }) => {
  const [data, setData] = useState<RecordsResponse | null>(null);

  useEffect(() => {
    api
      .records(80)
      .then(setData)
      .catch(() => {});
  }, []);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14, height: "100%" }}>
      <div className="stat-grid">
        <div className="stat-box">
          <div className="stat-label">실행 모드</div>
          <div className="stat-value" style={{ color: "#4ade80" }}>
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
          <div className="stat-label">멀티스케일 패턴 코드북</div>
          <div className="stat-value">
            {health ? `3×3 ${health.codebook_k_3x3} + 4×3 ${health.codebook_k_4x3}` : "-"}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">누적 클리어 기록</div>
          <div className="stat-value">{data ? `${data.total}건` : "-"}</div>
        </div>
      </div>

      <div className="crystal-panel scroll-col" style={{ flex: 1 }}>
        <div className="panel-heading">
          <h3 className="panel-title">기여자 샤드별 클리어 기록</h3>
          <span className="panel-sub">
            샤드 {data?.contributors.length || 0}개 · 이상 데이터 발생 시 기여자 단위 즉시 격리/롤백 가능
          </span>
        </div>
        <div className="scroll-list">
          {data?.items.map((r) => (
            <div key={r.record_id} className="list-card" style={{ cursor: "default" }}>
              <div>
                <b style={{ color: "#fde047" }}>{r.stage_code}</b>{" "}
                <span
                  className="tag-chip"
                  style={{
                    color: r.cleared ? "#bbf7d0" : "#fecdd3",
                    borderColor: r.cleared ? "rgba(74,222,128,0.4)" : "rgba(251,113,133,0.4)",
                  }}
                >
                  {r.cleared ? `클리어 ${r.stars}★` : "실패(경계)"}
                </span>{" "}
                <span style={{ fontSize: 11.5, color: "#d6d3d1" }}>
                  편성 {r.squad.length}명 · 배치 {r.placement_count}개 · {r.source}
                </span>
                {r.notes && (
                  <div style={{ fontSize: 10.5, color: "#a8a29e", marginTop: 2 }}>{r.notes}</div>
                )}
              </div>
              <div style={{ textAlign: "right", fontSize: 10.5, color: "#78716c" }}>
                <div>{r.contributor_id}</div>
                <div>{r.created_at}</div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
