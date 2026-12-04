"""Spatial 3x3 Tile Pattern Compression (Vector Quantization Codebook) & Unseen-Map Inference.

Inspired by VQ / Bag-of-Visual-Words image compression:
  1. Slices every Arknights stage grid into overlapping 3x3 tactical tile patches encoded
     with 9 semantic channels (melee, ranged, dual, walkable, wall, pit/water, hazard, buff, portal).
  2. Canonicalizes each 3x3 patch under D4 dihedral symmetry (4 rotations x 2 reflections)
     so tactically identical geometries (e.g. horizontal vs vertical chokepoints) share one motif.
  3. Compresses tens of thousands of patches across all cached maps into a compact K-motif
     codebook (`K = 24`) via K-Means++ Vector Quantization + IDF weighting.
  4. Reinterprets any brand-new / unseen map as a weighted combination of learned 3x3 motifs,
     measuring reconstruction fidelity, finding structurally similar stages, and inferring
     suitable operator squads & tile placements even with zero clear records or unseen enemies.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.clear_records import ClearRecord
from src.config import DATA_DIR, PATTERN_CODEBOOK_JSON, PATTERN_CODEBOOK_NPZ
from src.stage import (
    BUFF_TILE_KEYS,
    HAZARD_TILE_KEYS,
    StageMapLayout,
    StageProfile,
    StageRepository,
    StageTileCell,
    _extract_tiles_and_routes,
)

PATCH_SIZE = 3
NUM_CHANNELS = 9
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * NUM_CHANNELS  # 81
DEFAULT_CODEBOOK_K = 24

WATER_OR_PIT_KEYS: frozenset[str] = frozenset(
    {"tile_hole", "tile_deepwater", "tile_deepsea", "tile_shallowwater", "tile_water", "tile_puddle"}
)
PORTAL_KEYS: frozenset[str] = frozenset(
    {
        "tile_start",
        "tile_ftstart",
        "tile_flystart",
        "tile_start_cooperate",
        "tile_act6fun_start",
        "tile_mpprts_enemy_born",
        "tile_end",
        "tile_end_cooperate",
        "tile_act6fun_end",
        "tile_telin",
        "tile_telout",
    }
)

# Precompute the 8 D4 symmetry index permutations on a flattened 3x3 grid (length 9)
def _build_d4_permutations() -> list[np.ndarray]:
    base = np.arange(9, dtype=np.int32).reshape(3, 3)
    perms: list[np.ndarray] = []
    for k in range(4):
        rot = np.rot90(base, k)
        perms.append(rot.reshape(-1))
        perms.append(np.fliplr(rot).reshape(-1))
    return perms


_D4_PERMS: list[np.ndarray] = _build_d4_permutations()


@dataclass(frozen=True)
class PatternMotif:
    """One learned 3x3 tactical tile pattern in the VQ codebook."""

    motif_id: int
    name_kr: str
    description_kr: str
    tactical_role_hint: str
    idf_weight: float
    corpus_count: int
    centroid: np.ndarray  # shape (81,) = (3, 3, 9) flattened
    preview_grid: list[list[str]]  # 3x3 symbolic cell codes: M/R/A/F/W/H/X/B/P
    axis_affinity: np.ndarray  # shape (12,) affinity to Stonefish's 12 CAP_AXIS_NAMES


@dataclass(frozen=True)
class ReconstructedMotifShare:
    """Presence of one codebook motif inside a reconstructed target map."""

    motif: PatternMotif
    patch_count: int
    share_ratio: float  # fraction of playable 3x3 patches in this map
    tfidf_weight: float
    matched_centers: list[tuple[int, int]]  # (row, col) centers of matching 3x3 patches


@dataclass(frozen=True)
class SimilarPatternStage:
    """Known corpus stage with high pattern-combination similarity to the target map."""

    stage_id: str
    stage_code: str
    stage_name: str
    pattern_similarity: float
    shared_motifs: list[str]


@dataclass(frozen=True)
class MapPatternReconstruction:
    """Full VQ pattern decomposition & reconstruction report for one map."""

    stage_id: str
    stage_code: str
    total_patches: int
    reconstruction_fidelity: float  # 0..1 (higher = well-explained by known patterns)
    mean_quant_error: float
    motif_histogram: np.ndarray  # shape (K,) normalized frequency
    motif_tfidf: np.ndarray  # shape (K,) L2-normalized TF-IDF vector
    dominant_motifs: list[ReconstructedMotifShare]
    patch_assignments: dict[tuple[int, int], int]  # (row, col) -> motif_id
    similar_stages: list[SimilarPatternStage]
    inferred_axis_prior: np.ndarray  # shape (12,) reconstructed purely from tile patterns


def _encode_cell_channels(cell: StageTileCell) -> np.ndarray:
    """Encode a single tile into 9 semantic tactical channels."""
    v = np.zeros(NUM_CHANNELS, dtype=np.float32)
    tk = cell.tile_key
    bt = cell.buildable_type
    pm = cell.passable_mask

    if bt == "MELEE":
        v[0] = 1.0
    elif bt == "RANGED":
        v[1] = 1.0
    elif bt == "ALL":
        v[2] = 1.0
        v[0] = 0.65
        v[1] = 0.65

    if pm == "ALL" and tk not in WATER_OR_PIT_KEYS:
        v[3] = 1.0
    if bt == "NONE" and pm != "ALL" and tk not in WATER_OR_PIT_KEYS and tk not in PORTAL_KEYS:
        v[4] = 1.0
    if tk in WATER_OR_PIT_KEYS:
        v[5] = 1.25  # slightly higher weight so pits/water form crisp motifs
    if tk in HAZARD_TILE_KEYS:
        v[6] = 1.25
    if tk in BUFF_TILE_KEYS:
        v[7] = 1.20
    if tk in PORTAL_KEYS:
        v[8] = 1.25
    return v


def encode_tile_grid(grid: Sequence[Sequence[StageTileCell]]) -> np.ndarray:
    """Encode an `(R, C)` tile grid into an `(R, C, 9)` semantic feature tensor."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    tensor = np.zeros((rows, cols, NUM_CHANNELS), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            tensor[r, c] = _encode_cell_channels(grid[r][c])
    return tensor


def canonicalize_patch_d4(patch_3x3xC: np.ndarray) -> np.ndarray:
    """Return the D4-symmetry canonical flattened vector `(81,)` of a 3x3x9 patch.

    All 8 rotations/reflections of the same local geometry collapse to the exact same
    canonical orientation, giving rotation- and mirror-invariant tactical pattern discovery.
    """
    flat_cells = patch_3x3xC.reshape(9, NUM_CHANNELS)
    best_vec: np.ndarray | None = None
    best_key: tuple[int, ...] | None = None
    for perm in _D4_PERMS:
        cand = flat_cells[perm].reshape(-1)
        # Quantized integer key guarantees deterministic canonical tie-breaking
        key = tuple(int(round(float(x) * 20.0)) for x in cand)
        if best_key is None or key < best_key:
            best_key = key
            best_vec = cand
    assert best_vec is not None
    return best_vec


def extract_map_patches(
    grid: Sequence[Sequence[StageTileCell]],
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Extract all playable overlapping 3x3 D4-canonical patches from a tile grid."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows < PATCH_SIZE or cols < PATCH_SIZE:
        return [], np.zeros((0, PATCH_DIM), dtype=np.float32)

    tensor = encode_tile_grid(grid)
    centers: list[tuple[int, int]] = []
    patches: list[np.ndarray] = []

    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            sub = tensor[r - 1 : r + 2, c - 1 : c + 2, :]
            # Skip pure exterior wall blocks (0 deployable, 0 walkable, 0 portal, 0 pit/water)
            playable_mass = float(sub[:, :, 0].sum() + sub[:, :, 1].sum() + sub[:, :, 3].sum() + sub[:, :, 5].sum() + sub[:, :, 8].sum())
            if playable_mass < 1.5:
                continue
            centers.append((r, c))
            patches.append(canonicalize_patch_d4(sub))

    if not patches:
        return [], np.zeros((0, PATCH_DIM), dtype=np.float32)
    return centers, np.stack(patches, axis=0)


def _centroid_to_preview_and_label(
    centroid: np.ndarray, motif_id: int
) -> tuple[str, str, str, list[list[str]], np.ndarray]:
    """Auto-interpret a learned 3x3x9 centroid into Korean motif name, 3x3 preview, and 12-axis affinity."""
    c3 = centroid.reshape(3, 3, NUM_CHANNELS)

    # 3x3 symbolic preview grid for visual UI thumbnails
    preview: list[list[str]] = []
    for r in range(3):
        row_syms: list[str] = []
        for c in range(3):
            v = c3[r, c]
            if v[8] >= 0.35:
                sym = "P"  # Portal (spawn/goal/tel)
            elif v[5] >= 0.35:
                sym = "H"  # Hole / Water
            elif v[6] >= 0.35:
                sym = "X"  # Hazard
            elif v[7] >= 0.35:
                sym = "B"  # Buff / Stealth / Rune
            elif v[2] >= 0.35:
                sym = "A"  # All deployable
            elif v[1] >= 0.38:
                sym = "R"  # Ranged highland
            elif v[0] >= 0.38:
                sym = "M"  # Melee ground
            elif v[3] >= 0.38:
                sym = "F"  # Floor (walkable undeployable)
            else:
                sym = "W"  # Wall / Blocked
            row_syms.append(sym)
        preview.append(row_syms)

    # Aggregate tactical mass across the 3x3 patch
    m_melee = float(c3[:, :, 0].mean())
    m_ranged = float(c3[:, :, 1].mean())
    m_all = float(c3[:, :, 2].mean())
    m_walk = float(c3[:, :, 3].mean())
    m_wall = float(c3[:, :, 4].mean())
    m_pit = float(c3[:, :, 5].mean())
    m_haz = float(c3[:, :, 6].mean())
    m_buf = float(c3[:, :, 7].mean())
    m_port = float(c3[:, :, 8].mean())

    center = c3[1, 1]
    # Check straight-corridor geometry (1-tile road flanked by ranged/wall on opposite sides)
    horiz_corridor = (
        float(c3[1, :, 3].mean()) >= 0.55
        and (float(c3[0, :, 1].mean() + c3[0, :, 4].mean()) >= 0.45)
        and (float(c3[2, :, 1].mean() + c3[2, :, 4].mean()) >= 0.45)
    )
    vert_corridor = (
        float(c3[:, 1, 3].mean()) >= 0.55
        and (float(c3[:, 0, 1].mean() + c3[:, 0, 4].mean()) >= 0.45)
        and (float(c3[:, 2, 1].mean() + c3[:, 2, 4].mean()) >= 0.45)
    )
    is_corridor = horiz_corridor or vert_corridor

    # 12-axis tactical affinity matching CAP_AXIS_NAMES order:
    # [single, multi, burst, pierce, anti_air, block, tank, heal, dp, cc, gimmick, deploy_flex]
    aff = np.array([0.20, 0.15, 0.15, 0.12, 0.12, 0.18, 0.15, 0.15, 0.15, 0.12, 0.05, 0.15], dtype=np.float32)

    if m_pit >= 0.22:
        if m_walk >= 0.25 or m_melee >= 0.20:
            name = "구멍·수역 인접 낙사/협곡"
            desc = "구멍 또는 수역과 통로가 맞닿아 강제이동·원거리 교란에 유리한 지형"
            role = "강제이동 · 원거리/감속"
            aff += np.array([0.15, 0.10, 0.10, 0.10, 0.20, 0.10, 0.05, 0.05, 0.05, 0.45, 0.85, 0.20], dtype=np.float32)
        else:
            name = "심해·절벽 외곽 지대"
            desc = "대규모 수역·구멍으로 지상 배치가 제한되어 원거리·비행 대응 비중이 높은 지형"
            role = "원거리 화력 · 대공"
            aff += np.array([0.25, 0.20, 0.15, 0.15, 0.45, 0.00, 0.00, 0.10, 0.05, 0.25, 0.40, 0.35], dtype=np.float32)
    elif m_haz >= 0.20:
        name = "위험 장판·활성 오리지늄 구역"
        desc = "지속 피해·부식·오염 타일이 밀집해 힐러 유지력 또는 자힐 탱커가 필수인 구역"
        role = "치유/유지 · 자힐 탱커"
        aff += np.array([0.10, 0.15, 0.25, 0.20, 0.10, 0.15, 0.45, 0.80, 0.10, 0.20, 0.30, 0.15], dtype=np.float32)
    elif m_buf >= 0.20:
        name = "특수 룬·은신 거점 지형"
        desc = "방어·의료·대공 룬 또는 수풀/갈대가 배치된 핵심 거점 구역"
        role = "거점 탱킹 · 은신/대공 활용"
        aff += np.array([0.25, 0.15, 0.20, 0.15, 0.30, 0.30, 0.35, 0.25, 0.15, 0.20, 0.35, 0.35], dtype=np.float32)
    elif m_port >= 0.09:
        if m_ranged >= 0.18:
            name = "출현·방어선 인접 킬존"
            desc = "적 출현구 또는 방어선 바로 앞 고지대 지원이 가능한 핵심 방어·스폰킬 지형"
            role = "초반 전개 · 저지 + 고지대 화력"
            aff += np.array([0.30, 0.35, 0.30, 0.25, 0.25, 0.45, 0.35, 0.25, 0.55, 0.25, 0.15, 0.20], dtype=np.float32)
        else:
            name = "출현·방어선 직선 진입로"
            desc = "초반 적 유입이나 방어선 직전 차단이 중요한 코스트/저지 압박 구역"
            role = "뱅가드 · 다저지 디펜더"
            aff += np.array([0.20, 0.30, 0.20, 0.15, 0.10, 0.55, 0.40, 0.20, 0.65, 0.15, 0.10, 0.15], dtype=np.float32)
    elif m_all >= 0.25:
        name = "근·원거리 겸용 자유 배치 구역"
        desc = "근거리와 원거리를 모두 배치할 수 있어 화력 조합 자유도가 매우 높은 지형"
        role = "자유 화력 · 광역 집중"
        aff += np.array([0.35, 0.35, 0.30, 0.25, 0.30, 0.20, 0.15, 0.20, 0.20, 0.20, 0.10, 0.50], dtype=np.float32)
    elif is_corridor and m_ranged >= 0.22:
        name = "고지대 인접 병목 통로"
        desc = "적 이동로 양옆에 고지대가 붙은 전형적인 광역·직선 화력 집중(킬박스) 지형"
        role = "광역 딜러 · 핵심 저지 탱커"
        aff += np.array([0.30, 0.60, 0.35, 0.35, 0.25, 0.45, 0.35, 0.30, 0.20, 0.35, 0.10, 0.20], dtype=np.float32)
    elif m_ranged >= 0.42 and m_melee < 0.22:
        name = "고지대 밀집 사격 플랫폼"
        desc = "원거리 타일 비중이 압도적으로 높아 스나이퍼·캐스터·메딕 전개에 최적화된 구역"
        role = "원거리 화력 · 대공/마딜"
        aff += np.array([0.40, 0.35, 0.35, 0.35, 0.55, 0.00, 0.05, 0.35, 0.10, 0.30, 0.10, 0.35], dtype=np.float32)
    elif center[1] >= 0.38 and m_walk >= 0.28:
        name = "통로 둘러싼 중앙 고지대 섬"
        desc = "사방의 적 경로를 감시할 수 있는 중앙 언덕 거점(다방향 사거리/힐러 핵심 위치)"
        role = "중앙 메딕 · 광역 원거리"
        aff += np.array([0.35, 0.40, 0.30, 0.30, 0.40, 0.10, 0.10, 0.45, 0.15, 0.35, 0.10, 0.30], dtype=np.float32)
    elif m_melee >= 0.48 and m_ranged < 0.15:
        name = "개활지 근거리 평원"
        desc = "고지대 지원이 적은 넓은 지상 통로로 근거리 가드·자힐·다저지 라인전 비중이 높음"
        role = "근거리 광역/자힐 · 디펜더"
        aff += np.array([0.30, 0.45, 0.25, 0.25, 0.05, 0.55, 0.55, 0.20, 0.30, 0.20, 0.05, 0.25], dtype=np.float32)
    elif m_wall >= 0.38 and m_walk >= 0.20:
        name = "외곽 벽면·우회 통로"
        desc = "외곽 벽면이 한쪽을 막고 있어 단일 전선 집중·좁은 길목 저지에 적합한 구역"
        role = "단일 돌파 · 좁은 길목 저지"
        aff += np.array([0.35, 0.30, 0.30, 0.30, 0.15, 0.40, 0.35, 0.20, 0.20, 0.25, 0.10, 0.25], dtype=np.float32)
    elif m_walk >= 0.48 and m_melee < 0.30:
        name = "배치 불가 접근로 · 전선 입구"
        desc = "적이 배치 불가 타일을 지나 아군 저지선으로 진입하는 원거리 선제 사격 구간"
        role = "원거리 선제 화력 · 감속/제어"
        aff += np.array([0.35, 0.35, 0.25, 0.25, 0.30, 0.20, 0.20, 0.20, 0.25, 0.40, 0.10, 0.20], dtype=np.float32)
    elif m_melee >= 0.24 and m_ranged >= 0.20:
        name = "지상·고지대 균형 교차로"
        desc = "근거리 저지선과 원거리 지원 타일이 균형 있게 맞물린 표준 전술 교전 지형"
        role = "탱커 + 원딜 + 메딕 표준 조합"
        aff += np.array([0.35, 0.35, 0.30, 0.25, 0.30, 0.35, 0.30, 0.30, 0.25, 0.25, 0.10, 0.25], dtype=np.float32)
    else:
        name = f"복합 외곽 전술 지형 #{motif_id + 1}"
        desc = "통로와 배치 불가 지형이 혼재된 복합 전술 구역"
        role = "유연 배치 · 보조 화력"
        aff += np.array([0.20, 0.20, 0.20, 0.20, 0.20, 0.25, 0.20, 0.20, 0.20, 0.20, 0.10, 0.25], dtype=np.float32)

    return name, desc, role, preview, aff


def _kmeans_pp_fit(
    data: np.ndarray, k: int, *, max_iter: int = 28, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Fast pure-NumPy K-Means++ clustering returning `(centroids[K, D], labels[N])`."""
    rng = np.random.default_rng(seed)
    n, d = data.shape
    k = min(k, max(1, n))

    # K-Means++ initialization
    centroids = np.empty((k, d), dtype=np.float32)
    first = int(rng.integers(0, n))
    centroids[0] = data[first]
    min_d2 = np.sum((data - centroids[0]) ** 2, axis=1)

    for c_idx in range(1, k):
        total = float(min_d2.sum())
        if total <= 1e-10:
            pick = int(rng.integers(0, n))
        else:
            probs = min_d2 / total
            pick = int(rng.choice(n, p=probs))
        centroids[c_idx] = data[pick]
        d2_new = np.sum((data - centroids[c_idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    # Lloyd iterations using fast dot-product distance matrix: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
    x_norm2 = np.sum(data * data, axis=1, keepdims=True)  # (N, 1)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        c_norm2 = np.sum(centroids * centroids, axis=1, keepdims=True).T  # (1, K)
        dists = x_norm2 + c_norm2 - 2.0 * (data @ centroids.T)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centroids[j] = data[mask].mean(axis=0)
            else:
                centroids[j] = data[int(rng.integers(0, n))]

    return centroids, labels


class MapPatternCodebook:
    """Compressed 3x3 tactical pattern dictionary + corpus stage index."""

    def __init__(
        self,
        motifs: list[PatternMotif],
        *,
        corpus_stage_ids: list[str],
        corpus_stage_codes: list[str],
        corpus_stage_names: list[str],
        corpus_tfidf: np.ndarray,  # shape (S, K) L2-normalized
    ):
        self.motifs = motifs
        self.k = len(motifs)
        self.centroids = np.stack([m.centroid for m in motifs], axis=0)  # (K, 81)
        self.c_norm2 = np.sum(self.centroids * self.centroids, axis=1, keepdims=True).T  # (1, K)
        self.idf = np.array([m.idf_weight for m in motifs], dtype=np.float32)
        self.axis_matrix = np.stack([m.axis_affinity for m in motifs], axis=0)  # (K, 12)
        self.corpus_stage_ids = corpus_stage_ids
        self.corpus_stage_codes = corpus_stage_codes
        self.corpus_stage_names = corpus_stage_names
        self.corpus_tfidf = corpus_tfidf

    def save(
        self,
        npz_path: Path = PATTERN_CODEBOOK_NPZ,
        json_path: Path = PATTERN_CODEBOOK_JSON,
    ) -> None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            centroids=self.centroids.astype(np.float32),
            idf=self.idf.astype(np.float32),
            axis_matrix=self.axis_matrix.astype(np.float32),
            corpus_tfidf=self.corpus_tfidf.astype(np.float32),
        )
        meta = {
            "k": self.k,
            "motifs": [
                {
                    "motif_id": m.motif_id,
                    "name_kr": m.name_kr,
                    "description_kr": m.description_kr,
                    "tactical_role_hint": m.tactical_role_hint,
                    "idf_weight": m.idf_weight,
                    "corpus_count": m.corpus_count,
                    "preview_grid": m.preview_grid,
                }
                for m in self.motifs
            ],
            "corpus_stage_ids": self.corpus_stage_ids,
            "corpus_stage_codes": self.corpus_stage_codes,
            "corpus_stage_names": self.corpus_stage_names,
        }
        json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        npz_path: Path = PATTERN_CODEBOOK_NPZ,
        json_path: Path = PATTERN_CODEBOOK_JSON,
    ) -> MapPatternCodebook | None:
        if not npz_path.exists() or not json_path.exists():
            return None
        try:
            arrs = np.load(npz_path)
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            centroids = arrs["centroids"].astype(np.float32)
            axis_matrix = arrs["axis_matrix"].astype(np.float32)
            corpus_tfidf = arrs["corpus_tfidf"].astype(np.float32)
            motifs: list[PatternMotif] = []
            for idx, m_info in enumerate(meta["motifs"]):
                motifs.append(
                    PatternMotif(
                        motif_id=int(m_info["motif_id"]),
                        name_kr=str(m_info["name_kr"]),
                        description_kr=str(m_info["description_kr"]),
                        tactical_role_hint=str(m_info["tactical_role_hint"]),
                        idf_weight=float(m_info["idf_weight"]),
                        corpus_count=int(m_info["corpus_count"]),
                        centroid=centroids[idx],
                        preview_grid=m_info["preview_grid"],
                        axis_affinity=axis_matrix[idx],
                    )
                )
            return cls(
                motifs,
                corpus_stage_ids=list(meta["corpus_stage_ids"]),
                corpus_stage_codes=list(meta["corpus_stage_codes"]),
                corpus_stage_names=list(meta["corpus_stage_names"]),
                corpus_tfidf=corpus_tfidf,
            )
        except Exception:
            return None

    def quantize_patches(self, patches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Assign each patch `(N, 81)` to its nearest codebook motif and return `(ids, sq_errors)`."""
        if patches.shape[0] == 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
        p_norm2 = np.sum(patches * patches, axis=1, keepdims=True)
        dists = np.maximum(0.0, p_norm2 + self.c_norm2 - 2.0 * (patches @ self.centroids.T))
        ids = np.argmin(dists, axis=1).astype(np.int32)
        errs = dists[np.arange(patches.shape[0]), ids].astype(np.float32)
        return ids, errs

    def reconstruct_map(
        self,
        stage_or_layout: StageProfile | StageMapLayout,
        *,
        top_motifs: int = 8,
        top_similar_stages: int = 5,
    ) -> MapPatternReconstruction:
        """Decompose & reconstruct any (including brand-new unseen) map via the learned 3x3 codebook."""
        if isinstance(stage_or_layout, StageProfile):
            stage_id = stage_or_layout.stage_id
            stage_code = stage_or_layout.code
            grid = stage_or_layout.tile_grid
        else:
            stage_id = stage_or_layout.stage_id
            stage_code = stage_or_layout.code
            grid = stage_or_layout.tile_grid

        centers, patches = extract_map_patches(grid)
        n_patches = len(centers)
        if n_patches == 0:
            zero_k = np.zeros(self.k, dtype=np.float32)
            return MapPatternReconstruction(
                stage_id=stage_id,
                stage_code=stage_code,
                total_patches=0,
                reconstruction_fidelity=0.0,
                mean_quant_error=0.0,
                motif_histogram=zero_k,
                motif_tfidf=zero_k,
                dominant_motifs=[],
                patch_assignments={},
                similar_stages=[],
                inferred_axis_prior=np.ones(12, dtype=np.float32) * 0.2,
            )

        ids, sq_errs = self.quantize_patches(patches)
        mean_err = float(np.mean(sq_errs))
        mean_energy = float(np.mean(np.sum(patches * patches, axis=1))) + 1e-6
        # Fidelity = fraction of spatial patch energy captured by the compressed codebook!
        fidelity = float(np.clip(1.0 - (mean_err / mean_energy), 0.0, 1.0))

        counts = np.bincount(ids, minlength=self.k).astype(np.float32)
        hist = counts / max(1.0, float(n_patches))
        tfidf_raw = hist * self.idf
        norm = float(np.linalg.norm(tfidf_raw))
        tfidf = tfidf_raw / norm if norm > 1e-8 else tfidf_raw

        # Group matched center coordinates per motif
        centers_by_motif: dict[int, list[tuple[int, int]]] = {}
        patch_assignments: dict[tuple[int, int], int] = {}
        for rc, mid_np in zip(centers, ids):
            mid = int(mid_np)
            patch_assignments[rc] = mid
            centers_by_motif.setdefault(mid, []).append(rc)

        # Rank dominant motifs by TF-IDF importance (balances frequency + tactical distinctiveness)
        order = np.argsort(-(tfidf_raw + 0.35 * hist))
        dominant: list[ReconstructedMotifShare] = []
        for mid_np in order:
            mid = int(mid_np)
            cnt = int(counts[mid])
            if cnt <= 0:
                continue
            dominant.append(
                ReconstructedMotifShare(
                    motif=self.motifs[mid],
                    patch_count=cnt,
                    share_ratio=round(float(hist[mid]), 4),
                    tfidf_weight=round(float(tfidf[mid]), 4),
                    matched_centers=centers_by_motif.get(mid, []),
                )
            )
            if len(dominant) >= top_motifs:
                break

        # Find structurally most similar known stages in compressed TF-IDF motif space
        similar: list[SimilarPatternStage] = []
        if self.corpus_tfidf.shape[0] > 0:
            sims = self.corpus_tfidf @ tfidf  # shape (S,)
            s_order = np.argsort(-sims)
            for s_idx_np in s_order:
                s_idx = int(s_idx_np)
                sid = self.corpus_stage_ids[s_idx]
                if sid == stage_id:
                    continue
                sim_val = float(np.clip(sims[s_idx], 0.0, 1.0))
                # Identify top 2 shared motifs driving the similarity
                overlap = self.corpus_tfidf[s_idx] * tfidf
                top_ov = [
                    self.motifs[int(m_i)].name_kr
                    for m_i in np.argsort(-overlap)[:2]
                    if overlap[int(m_i)] > 0.02
                ]
                similar.append(
                    SimilarPatternStage(
                        stage_id=sid,
                        stage_code=self.corpus_stage_codes[s_idx],
                        stage_name=self.corpus_stage_names[s_idx],
                        pattern_similarity=round(sim_val, 4),
                        shared_motifs=top_ov,
                    )
                )
                if len(similar) >= top_similar_stages:
                    break

        # Reconstruct 12-axis tactical capability prior purely from weighted codebook motifs
        inferred_axis = (hist @ self.axis_matrix) * 0.60 + (tfidf_raw / max(1e-6, float(tfidf_raw.sum())) @ self.axis_matrix) * 0.40
        inferred_axis = np.maximum(0.05, inferred_axis.astype(np.float32))

        return MapPatternReconstruction(
            stage_id=stage_id,
            stage_code=stage_code,
            total_patches=n_patches,
            reconstruction_fidelity=round(fidelity, 4),
            mean_quant_error=round(mean_err, 4),
            motif_histogram=hist,
            motif_tfidf=tfidf,
            dominant_motifs=dominant,
            patch_assignments=patch_assignments,
            similar_stages=similar,
            inferred_axis_prior=inferred_axis,
        )


def build_pattern_codebook_from_cached_maps(
    stage_repo: StageRepository,
    *,
    k: int = DEFAULT_CODEBOOK_K,
    max_maps: int = 500,
    save: bool = True,
) -> MapPatternCodebook:
    """Mine all locally cached `level_*.json` maps to build the 3x3 VQ tactical pattern codebook."""
    # Map normalized level_id -> (stage_id, code, name) from stage_table
    stage_entries = stage_repo.list_playable_stages()
    by_level_path: dict[str, tuple[str, str, str]] = {}
    for ent in stage_entries:
        if ent.level_id:
            norm = ent.level_id.strip().lower().replace("\\", "/")
            by_level_path[norm] = (ent.stage_id, ent.code, ent.name)

    server = "kr"
    if stage_repo.lock_file.exists():
        try:
            lock_meta = json.loads(stage_repo.lock_file.read_text(encoding="utf-8"))
            server = str(lock_meta.get("server") or "kr")
        except Exception:
            pass
    levels_root = stage_repo.data_dir / server / "gamedata" / "levels"
    json_files = sorted(levels_root.rglob("level_*.json")) if levels_root.exists() else []
    if max_maps > 0:
        json_files = json_files[:max_maps]

    stage_ids: list[str] = []
    stage_codes: list[str] = []
    stage_names: list[str] = []
    per_stage_patches: list[np.ndarray] = []

    for jpath in json_files:
        try:
            rel = jpath.relative_to(levels_root).with_suffix("").as_posix().lower()
            raw = json.loads(jpath.read_text(encoding="utf-8"))
            _, tile_grid, _, _, _ = _extract_tiles_and_routes(raw)
            _, p_mat = extract_map_patches(tile_grid)
            if p_mat.shape[0] < 4:
                continue
        except Exception:
            continue

        sid, code, name = by_level_path.get(rel, (jpath.stem, jpath.stem, jpath.stem))
        stage_ids.append(sid)
        stage_codes.append(code)
        stage_names.append(name)
        per_stage_patches.append(p_mat)

    if not per_stage_patches:
        raise RuntimeError(f"로컬 캐시 맵을 찾지 못했습니다: {levels_root}")

    all_patches = np.vstack(per_stage_patches)
    # Subsample up to 24,000 patches for crisp, fast (<2s) K-Means++ convergence
    if all_patches.shape[0] > 24000:
        rng = np.random.default_rng(42)
        idx_sub = rng.choice(all_patches.shape[0], size=24000, replace=False)
        fit_data = all_patches[idx_sub]
    else:
        fit_data = all_patches

    centroids, _ = _kmeans_pp_fit(fit_data, k=k, max_iter=28, seed=42)
    actual_k = centroids.shape[0]
    c_norm2 = np.sum(centroids * centroids, axis=1, keepdims=True).T

    # Assign every corpus stage's patches to compute corpus_count, IDF, and TF-IDF index
    corpus_counts = np.zeros(actual_k, dtype=np.int64)
    doc_freq = np.zeros(actual_k, dtype=np.int64)
    stage_hists: list[np.ndarray] = []

    for p_mat in per_stage_patches:
        p_norm2 = np.sum(p_mat * p_mat, axis=1, keepdims=True)
        dists = p_norm2 + c_norm2 - 2.0 * (p_mat @ centroids.T)
        ids = np.argmin(dists, axis=1)
        cnts = np.bincount(ids, minlength=actual_k)
        corpus_counts += cnts
        doc_freq += (cnts > 0).astype(np.int64)
        stage_hists.append(cnts.astype(np.float32) / max(1.0, float(p_mat.shape[0])))

    n_docs = len(per_stage_patches)
    idf = (np.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0).astype(np.float32)

    tfidf_rows: list[np.ndarray] = []
    for h in stage_hists:
        t = h * idf
        nrm = float(np.linalg.norm(t))
        tfidf_rows.append(t / nrm if nrm > 1e-8 else t)
    corpus_tfidf = np.stack(tfidf_rows, axis=0).astype(np.float32)

    motifs: list[PatternMotif] = []
    used_names: dict[str, int] = {}
    for mid in range(actual_k):
        name, desc, role, preview, aff = _centroid_to_preview_and_label(centroids[mid], mid)
        # Disambiguate duplicate auto-generated names cleanly (e.g. "고지대 인접 병목 통로 A/B")
        if name in used_names:
            used_names[name] += 1
            suffix = chr(ord("A") + (used_names[name] - 1) % 26)
            disp_name = f"{name} ({suffix})"
        else:
            used_names[name] = 1
            disp_name = name
        motifs.append(
            PatternMotif(
                motif_id=mid,
                name_kr=disp_name,
                description_kr=desc,
                tactical_role_hint=role,
                idf_weight=round(float(idf[mid]), 4),
                corpus_count=int(corpus_counts[mid]),
                centroid=centroids[mid],
                preview_grid=preview,
                axis_affinity=aff,
            )
        )

    codebook = MapPatternCodebook(
        motifs,
        corpus_stage_ids=stage_ids,
        corpus_stage_codes=stage_codes,
        corpus_stage_names=stage_names,
        corpus_tfidf=corpus_tfidf,
    )
    if save:
        codebook.save()
    return codebook


def get_or_build_pattern_codebook(
    stage_repo: StageRepository, *, force_rebuild: bool = False
) -> MapPatternCodebook:
    if not force_rebuild:
        loaded = MapPatternCodebook.load()
        if loaded is not None:
            return loaded
    return build_pattern_codebook_from_cached_maps(stage_repo, save=True)


def transfer_clear_affinity_from_patterns(
    recon: MapPatternReconstruction,
    records: Sequence[ClearRecord],
    codebook: MapPatternCodebook,
) -> dict[str, float]:
    """Transfer proven operator loadout affinities from clear records of pattern-similar stages."""
    if not records or codebook.corpus_tfidf.shape[0] == 0:
        return {}
    id_to_idx = {sid: i for i, sid in enumerate(codebook.corpus_stage_ids)}
    code_to_idx = {sc.lower(): i for i, sc in enumerate(codebook.corpus_stage_codes)}

    scores: dict[str, float] = {}
    for rec in records:
        if not rec.cleared:
            continue
        s_idx = id_to_idx.get(rec.stage_id)
        if s_idx is None:
            s_idx = code_to_idx.get(rec.stage_code.lower())
        if s_idx is None:
            continue
        sim = float(np.clip(np.dot(codebook.corpus_tfidf[s_idx], recon.motif_tfidf), 0.0, 1.0))
        if sim < 0.50:
            continue
        w = (sim ** 2) * rec.quality_weight()
        for mem in rec.squad:
            lid = mem.loadout_id
            scores[lid] = scores.get(lid, 0.0) + w * (1.35 if mem.is_core else 1.0)

    if not scores:
        return {}
    max_v = max(scores.values())
    return {lid: round(val / max_v, 4) for lid, val in scores.items()}
