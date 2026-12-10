import React, { useEffect, useMemo, useState } from "react";
import {
  api,
  type MinSpecResponse,
  type MotifShare,
  type StageDetailResponse,
  type StageListItem,
  type TileCell,
} from "../api/client";
import { CrystalMapCanvas } from "../components/CrystalMapCanvas";

const STAGE_TYPES = [
  { id: "ALL", label: "전체" },
  { id: "MAIN", label: "메인" },
  { id: "SUB", label: "서브" },
  { id: "DAILY", label: "물자/칩" },
  { id: "ACTIVITY", label: "이벤트" },
  { id: "ROGUELIKE", label: "통합전략" },
];

const SYM_COLOR: Record<string, string> = {
  M: "#7a8185",
  R: "#d6d3d1",
  A: "#2dd4bf",
  F: "#52585d",
  W: "#18181b",
  H: "#0ea5e9",
  X: "#ef4444",
  B: "#facc15",
  P: "#ec4899",
};

interface TileNote {
  id: string;
  tag: string;
  text: string;
  createdAt: string;
}

export const MapViewerView: React.FC = () => {
  const [query, setQuery] = useState("");
  const [stageType, setStageType] = useState("ALL");
  const [stages, setStages] = useState<StageListItem[]>([]);
  const [selectedStageId, setSelectedStageId] = useState("main_01-07");
  const [detail, setDetail] = useState<StageDetailResponse | null>(null);
  const [loadingStage, setLoadingStage] = useState(false);
  const [error, setError] = useState("");

  const [activeMotif, setActiveMotif] = useState<MotifShare | null>(null);
  const [minSpec, setMinSpec] = useState<MinSpecResponse | null>(null);
  const [loadingRec, setLoadingRec] = useState(false);

  const [selectedTile, setSelectedTile] = useState<TileCell | null>(null);
  const [noteInput, setNoteInput] = useState("");
  const [noteTag, setNoteTag] = useState("💡기믹");
  const [tileNotes, setTileNotes] = useState<Record<string, TileNote[]>>(() => {
    try {
      return JSON.parse(localStorage.getItem("stonefish_tile_notes_v1") || "{}");
    } catch {
      return {};
    }
  });

  useEffect(() => {
    let alive = true;
    api
      .stages(query, stageType, 80)
      .then((res) => {
        if (alive) setStages(res.items);
      })
      .catch((e) => {
        if (alive) setError(String(e));
      });
    return () => {
      alive = false;
    };
  }, [query, stageType]);

  useEffect(() => {
    if (!selectedStageId) return;
    let alive = true;
    setLoadingStage(true);
    setError("");
    setActiveMotif(null);
    setMinSpec(null);
    setSelectedTile(null);
    api
      .stageDetail(selectedStageId)
      .then((d) => {
        if (alive) setDetail(d);
      })
      .catch((e) => {
        if (alive) setError(String(e));
      })
      .finally(() => {
        if (alive) setLoadingStage(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedStageId]);

  const tileCommentCounts = useMemo(() => {
    if (!detail) return {};
    const out: Record<string, number> = {};
    const prefix = `${detail.stage_id}:`;
    for (const [k, list] of Object.entries(tileNotes)) {
      if (k.startsWith(prefix) && list.length > 0) {
        out[k.slice(prefix.length)] = list.length;
      }
    }
    return out;
  }, [detail, tileNotes]);

  const activeTileKey =
    detail && selectedTile ? `${detail.stage_id}:${selectedTile.row},${selectedTile.col}` : "";
  const activeTileNotes = activeTileKey ? tileNotes[activeTileKey] || [] : [];

  const handleAddNote = () => {
    if (!activeTileKey || !noteInput.trim()) return;
    const next: Record<string, TileNote[]> = {
      ...tileNotes,
      [activeTileKey]: [
        {
          id: `${Date.now()}`,
          tag: noteTag,
          text: noteInput.trim().slice(0, 120),
          createdAt: new Date().toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit" }),
        },
        ...(tileNotes[activeTileKey] || []),
      ],
    };
    setTileNotes(next);
    setNoteInput("");
    try {
      localStorage.setItem("stonefish_tile_notes_v1", JSON.stringify(next));
    } catch {
      // ignore storage quota errors
    }
  };

  const handleMinSpec = async () => {
    if (!detail) return;
    setLoadingRec(true);
    setError("");
    try {
      const res = await api.minSpecRecommend(detail.stage_id);
      setMinSpec(res);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoadingRec(false);
    }
  };

  return (
    <div className="split-3">
      {/* Left: Stage List */}
      <div className="crystal-panel scroll-col">
        <div className="panel-heading">
          <h3 className="panel-title">스테이지 탐색</h3>
          <span className="panel-sub">{stages.length}건</span>
        </div>
        <input
          className="crystal-input"
          placeholder="코드·이름 검색 (예: 1-7, 7-18, CE-5)..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ marginBottom: 8 }}
        />
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginBottom: 8 }}>
          {STAGE_TYPES.map((t) => (
            <button
              key={t.id}
              className={`crystal-btn ${stageType === t.id ? "primary" : ""}`}
              style={{ padding: "4px 7px", fontSize: 11 }}
              onClick={() => setStageType(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <div className="scroll-list">
          {stages.map((s) => (
            <div
              key={s.stage_id}
              className={`list-card ${detail?.stage_id === s.stage_id ? "selected" : ""}`}
              onClick={() => setSelectedStageId(s.stage_id)}
            >
              <div>
                <div style={{ fontWeight: 800, color: "#fde047" }}>{s.code}</div>
                <div style={{ fontSize: 11, color: "#a8a29e" }}>{s.name}</div>
              </div>
              <span className="tag-chip">{s.stage_type || "STAGE"}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Center: Interactive Crystal Map */}
      <div className="crystal-panel scroll-col" style={{ gap: 10 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <div>
            <h3 className="panel-title">
              {detail ? `[${detail.code}] ${detail.name}` : "스테이지 로딩 중..."}
            </h3>
            {detail && (
              <div className="panel-sub">
                격자 {detail.rows}×{detail.cols} · 배치 상한 {detail.character_limit}명 · 적{" "}
                {detail.enemy_summary.total_enemies}기 · 최대 DEF {detail.enemy_summary.max_def} / RES{" "}
                {detail.enemy_summary.max_res}
              </div>
            )}
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            {activeMotif && (
              <button className="crystal-btn" onClick={() => setActiveMotif(null)}>
                패턴 강조 해제
              </button>
            )}
            <button
              className="crystal-btn primary"
              disabled={!detail || loadingRec}
              onClick={handleMinSpec}
            >
              {loadingRec ? "추론 중..." : "최소 스펙 편성·배치 추론"}
            </button>
          </div>
        </div>

        {error && (
          <div style={{ color: "#fb7185", fontSize: 12, padding: "4px 6px" }}>오류: {error}</div>
        )}

        <div style={{ flex: 1, minHeight: 0 }}>
          {loadingStage || !detail ? (
            <div style={{ padding: 30, textAlign: "center", color: "#a8a29e" }}>
              크리스탈 타일 격자 로딩 중...
            </div>
          ) : (
            <CrystalMapCanvas
              stage={detail}
              highlightCells={activeMotif ? activeMotif.matched_cells : []}
              placements={minSpec ? minSpec.placements : []}
              selectedTile={selectedTile ? [selectedTile.row, selectedTile.col] : null}
              tileCommentCounts={tileCommentCounts}
              onSelectTile={(cell) => setSelectedTile(cell)}
            />
          )}
        </div>

        {/* Min-Spec quick bar */}
        {minSpec && (
          <div
            style={{
              padding: "8px 10px",
              border: "1px solid rgba(250,204,21,0.32)",
              background: "rgba(250,204,21,0.06)",
              borderRadius: 3,
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              gap: 6,
            }}
          >
            <span style={{ fontWeight: 800, color: "#fde047", fontSize: 12 }}>
              Simplex 예상 클리어율 {(minSpec.clear_prob * 100).toFixed(1)}%
            </span>
            {minSpec.members.map((m) => (
              <span key={m.loadout_id} className="tag-chip">
                {m.rarity}★ {m.name} S{m.skill_slot} ({m.role_tag})
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Right: 3x3 + 4x3 Multi-Scale Patterns & Tile Comment Preview */}
      <div className="crystal-panel scroll-col" style={{ gap: 10 }}>
        <div>
          <div className="panel-heading" style={{ marginBottom: 4 }}>
            <h3 className="panel-title">3×3 · 4×3 타일셋 패턴 분석</h3>
            {detail && (
              <span className="crystal-pill">
                재현율 {(detail.patterns.fidelity * 100).toFixed(1)}%
              </span>
            )}
          </div>
          {detail && (
            <div className="panel-sub">
              3×3 {detail.patterns.total_patches_3x3}개 ({(detail.patterns.fidelity_3x3 * 100).toFixed(0)}%)
              {" · "}4×3 {detail.patterns.total_patches_4x3}개 (
              {(detail.patterns.fidelity_4x3 * 100).toFixed(0)}%) — 클릭 시 맵 강조
            </div>
          )}
        </div>

        <div className="scroll-list" style={{ maxHeight: "48%" }}>
          {detail?.patterns.dominant_motifs.map((m) => {
            const isSel = activeMotif?.motif_id === m.motif_id;
            return (
              <div
                key={m.motif_id}
                className={`list-card ${isSel ? "selected" : ""}`}
                onClick={() => setActiveMotif(isSel ? null : m)}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: `repeat(${m.preview_grid[0]?.length || 3}, 7px)`,
                      gap: 1,
                      padding: 2,
                      background: "#070709",
                      border: "1px solid rgba(250,204,21,0.28)",
                    }}
                  >
                    {m.preview_grid.flat().map((sym, i) => (
                      <div
                        key={i}
                        style={{ width: 7, height: 7, background: SYM_COLOR[sym] || "#333" }}
                      />
                    ))}
                  </div>
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 12, color: "#fafaf9" }}>
                      {m.name_kr}
                    </div>
                    <div style={{ fontSize: 10.5, color: "#a8a29e" }}>{m.tactical_role_hint}</div>
                  </div>
                </div>
                <div style={{ textAlign: "right", flexShrink: 0 }}>
                  <span className={`tag-chip ${m.scale_label === "4×3" ? "scale-4x3" : ""}`}>
                    {m.scale_label}
                  </span>
                  <div style={{ fontSize: 10.5, color: "#fde047", marginTop: 2 }}>
                    {(m.share_ratio * 100).toFixed(0)}% ({m.patch_count})
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Local Tile Comment Preview (RedLios X roadmap preview) */}
        <div
          style={{
            borderTop: "1px solid rgba(250,204,21,0.2)",
            paddingTop: 10,
            display: "flex",
            flexDirection: "column",
            gap: 6,
            flex: 1,
            minHeight: 0,
          }}
        >
          <div className="panel-heading" style={{ marginBottom: 0 }}>
            <h3 className="panel-title" style={{ fontSize: 13 }}>
              타일 코멘트 {selectedTile ? `(${selectedTile.row}, ${selectedTile.col})` : ""}
            </h3>
            <span className="panel-sub">로컬 프리뷰</span>
          </div>
          {!selectedTile ? (
            <div className="panel-sub">
              맵의 타일을 클릭하면 해당 타일 정보와 유저 코멘트를 남기고 확인할 수 있습니다.
            </div>
          ) : (
            <>
              <div style={{ fontSize: 11, color: "#d6d3d1" }}>
                타일: <b>{selectedTile.tile_key}</b> · 배치: <b>{selectedTile.buildable_type}</b> · 고도:{" "}
                <b>{selectedTile.height_type}</b>
              </div>
              <div style={{ display: "flex", gap: 4 }}>
                <select
                  className="crystal-select"
                  value={noteTag}
                  onChange={(e) => setNoteTag(e.target.value)}
                  style={{ width: 92, padding: "5px 6px" }}
                >
                  <option value="💡기믹">💡기믹</option>
                  <option value="⚠️위험">⚠️위험</option>
                  <option value="🛡️저지">🛡️저지</option>
                  <option value="😂드립">😂드립</option>
                </select>
                <input
                  className="crystal-input"
                  style={{ flex: 1 }}
                  placeholder="이 타일에 남길 짧은 팁/코멘트..."
                  value={noteInput}
                  onChange={(e) => setNoteInput(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleAddNote()}
                />
                <button className="crystal-btn primary" onClick={handleAddNote}>
                  등록
                </button>
              </div>
              <div className="scroll-list">
                {activeTileNotes.length === 0 ? (
                  <div className="panel-sub">아직 이 타일에 남겨진 코멘트가 없습니다.</div>
                ) : (
                  activeTileNotes.map((n) => (
                    <div key={n.id} className="list-card" style={{ cursor: "default" }}>
                      <div>
                        <span className="tag-chip" style={{ marginRight: 6 }}>
                          {n.tag}
                        </span>
                        <span>{n.text}</span>
                      </div>
                      <span style={{ fontSize: 10, color: "#78716c" }}>{n.createdAt}</span>
                    </div>
                  ))
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
