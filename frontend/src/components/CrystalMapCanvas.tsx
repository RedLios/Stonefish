import React, { useMemo, useState } from "react";
import type { MinSpecResponse, StageDetailResponse, TileCell } from "../api/client";

interface Props {
  stage: StageDetailResponse;
  highlightCells: [number, number][];
  placements: MinSpecResponse["placements"];
  selectedTile: [number, number] | null;
  tileCommentCounts: Record<string, number>;
  onSelectTile: (cell: TileCell) => void;
}

const DIR_ARROW: Record<number, string> = { 0: "→", 1: "↓", 2: "←", 3: "↑" };

function tileFill(cell: TileCell): { fill: string; stroke: string; label?: string } {
  const k = cell.tile_key.toLowerCase();
  if (k.includes("start")) return { fill: "#7f1d1d", stroke: "#f87171", label: "S" };
  if (k.includes("end")) return { fill: "#1e3a8a", stroke: "#60a5fa", label: "E" };
  if (k.includes("hole") || k.includes("water") || k.includes("deepsea")) {
    return { fill: "#0c2438", stroke: "#0ea5e9", label: "H" };
  }
  if (k.includes("volcano") || k.includes("infection") || k.includes("corrosion") || k.includes("poison")) {
    return { fill: "#4c1414", stroke: "#fb7185", label: "!" };
  }
  if (k.includes("grass") || k.includes("reed") || k.includes("defup") || k.includes("healing") || k.includes("gazebo")) {
    return { fill: "#2e2a0f", stroke: "#facc15", label: "★" };
  }
  if (cell.buildable_type === "ALL") return { fill: "#143530", stroke: "#2dd4bf" };
  if (cell.buildable_type === "RANGED") return { fill: "#28262e", stroke: "#635b45" };
  if (cell.buildable_type === "MELEE") return { fill: "#19191f", stroke: "#3b3420" };
  if (cell.passable_mask === "ALL") return { fill: "#121216", stroke: "#282419" };
  return { fill: "#0a0a0d", stroke: "#181611" };
}

export const CrystalMapCanvas: React.FC<Props> = ({
  stage,
  highlightCells,
  placements,
  selectedTile,
  tileCommentCounts,
  onSelectTile,
}) => {
  const [hoveredOpIdx, setHoveredOpIdx] = useState<number | null>(null);
  const cellSize = 54;
  const pad = 22;
  const svgW = stage.cols * cellSize + pad * 2;
  const svgH = stage.rows * cellSize + pad * 2;

  const hlSet = useMemo(
    () => new Set(highlightCells.map(([r, c]) => `${r},${c}`)),
    [highlightCells]
  );

  const rangeSet = useMemo(() => {
    if (hoveredOpIdx === null || !placements[hoveredOpIdx]) return new Set<string>();
    return new Set(placements[hoveredOpIdx].base_range_cells.map(([r, c]) => `${r},${c}`));
  }, [hoveredOpIdx, placements]);

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        background: "radial-gradient(circle at 50% 45%, rgba(250,204,21,0.06), rgba(7,7,9,0.96) 72%)",
        borderRadius: 4,
        border: "1px solid rgba(250, 204, 21, 0.20)",
        overflow: "auto",
        padding: 10,
      }}
    >
      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        style={{
          maxWidth: "100%",
          maxHeight: "100%",
          filter: "drop-shadow(0 18px 28px rgba(0,0,0,0.72))",
        }}
      >
        <defs>
          <linearGradient id="goldGlint" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#fef08a" stopOpacity="0.95" />
            <stop offset="100%" stopColor="#ca8a04" stopOpacity="0.95" />
          </linearGradient>
        </defs>

        {/* Tile Grid */}
        {stage.tile_grid.map((rowCells) =>
          rowCells.map((cell) => {
            const x = pad + cell.col * cellSize;
            const y = pad + cell.row * cellSize;
            const key = `${cell.row},${cell.col}`;
            const style = tileFill(cell);
            const isHl = hlSet.has(key);
            const isRng = rangeSet.has(key);
            const isSel = selectedTile?.[0] === cell.row && selectedTile?.[1] === cell.col;
            const isHigh = cell.height_type === "HIGHLAND" && cell.buildable_type === "RANGED";
            const commentCnt = tileCommentCounts[key] || 0;

            return (
              <g
                key={key}
                style={{ cursor: "pointer" }}
                onClick={() => onSelectTile(cell)}
              >
                {isHigh && (
                  <rect
                    x={x + 2}
                    y={y + 6}
                    width={cellSize - 4}
                    height={cellSize - 4}
                    rx={3}
                    fill="#09090c"
                    opacity={0.75}
                  />
                )}
                <rect
                  x={x + 2}
                  y={y + (isHigh ? 1 : 3)}
                  width={cellSize - 4}
                  height={cellSize - 4}
                  rx={3}
                  fill={style.fill}
                  stroke={isSel ? "#fef08a" : isHl ? "#facc15" : style.stroke}
                  strokeWidth={isSel ? 2.4 : isHl ? 2.0 : 1}
                />
                {isHl && (
                  <rect
                    x={x + 4}
                    y={y + (isHigh ? 3 : 5)}
                    width={cellSize - 8}
                    height={cellSize - 8}
                    rx={2}
                    fill="rgba(250, 204, 21, 0.24)"
                  />
                )}
                {isRng && (
                  <rect
                    x={x + 5}
                    y={y + (isHigh ? 4 : 6)}
                    width={cellSize - 10}
                    height={cellSize - 10}
                    rx={2}
                    fill="rgba(253, 224, 71, 0.28)"
                    stroke="#fde047"
                    strokeDasharray="3 2"
                    strokeWidth={1}
                  />
                )}
                {style.label && (
                  <text
                    x={x + cellSize / 2}
                    y={y + cellSize / 2 + 5}
                    textAnchor="middle"
                    fill="#fef9c3"
                    fontSize={12}
                    fontWeight={800}
                    opacity={0.85}
                  >
                    {style.label}
                  </text>
                )}
                {commentCnt > 0 && (
                  <g>
                    <circle cx={x + cellSize - 10} cy={y + 11} r={7} fill="#facc15" />
                    <text
                      x={x + cellSize - 10}
                      y={y + 14.5}
                      textAnchor="middle"
                      fill="#09090c"
                      fontSize={9}
                      fontWeight={800}
                    >
                      {commentCnt}
                    </text>
                  </g>
                )}
              </g>
            );
          })
        )}

        {/* Enemy Route Preview Polylines */}
        {stage.routes_preview.map((rt, idx) => {
          if (rt.points.length < 2) return null;
          const pts = rt.points
            .map(([c, r]) => `${pad + c * cellSize + cellSize / 2},${pad + r * cellSize + cellSize / 2}`)
            .join(" ");
          const isFly = rt.motion_mode === "FLY";
          return (
            <polyline
              key={idx}
              points={pts}
              fill="none"
              stroke={isFly ? "rgba(56, 189, 248, 0.55)" : "rgba(250, 204, 21, 0.45)"}
              strokeWidth={2.2}
              strokeDasharray={isFly ? "5 4" : "6 4"}
              pointerEvents="none"
            />
          );
        })}

        {/* Recommended Operator Placements */}
        {placements
          .filter((p) => !p.is_token)
          .map((p, idx) => {
            const cx = pad + p.col * cellSize + cellSize / 2;
            const cy = pad + p.row * cellSize + cellSize / 2;
            return (
              <g
                key={`${p.char_id}-${p.row}-${p.col}`}
                style={{ cursor: "pointer" }}
                onMouseEnter={() => setHoveredOpIdx(idx)}
                onMouseLeave={() => setHoveredOpIdx(null)}
              >
                <polygon
                  points={`${cx},${cy - 19} ${cx + 19},${cy} ${cx},${cy + 19} ${cx - 19},${cy}`}
                  fill="url(#goldGlint)"
                  stroke="#09090c"
                  strokeWidth={2}
                />
                <text
                  x={cx}
                  y={cy - 1}
                  textAnchor="middle"
                  fill="#09090c"
                  fontSize={9.5}
                  fontWeight={800}
                >
                  {p.name.slice(0, 3)}
                </text>
                <text
                  x={cx}
                  y={cy + 10}
                  textAnchor="middle"
                  fill="#09090c"
                  fontSize={10}
                  fontWeight={900}
                >
                  {DIR_ARROW[p.direction] || "→"}
                </text>
              </g>
            );
          })}
      </svg>
    </div>
  );
};
