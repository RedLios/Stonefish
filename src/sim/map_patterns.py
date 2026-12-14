"""Spatial 3x3 + 4x3 Multi-Scale Tile Pattern Compression (VQ Codebook) & Unseen-Map Inference.

Inspired by VQ / Bag-of-Visual-Words image compression:
  1. Slices every Arknights stage grid into overlapping 3x3 AND 4x3 (both horizontal 3x4
     and vertical 4x3) tactical tile patches encoded with 9 semantic channels
     (melee, ranged, dual, walkable, wall, pit/water, hazard, buff, portal).
  2. Canonicalizes each 3x3 patch under D4 dihedral symmetry (4 rotations x 2 reflections)
     and each 4x3 / 3x4 patch into canonical (3, 4) orientation under full 8-element D4
     symmetry (90° transpose/rotation + horizontal/vertical reflections + 180° rotation)
     so tactically identical geometries share one motif regardless of map orientation.
  3. Compresses tens of thousands of patches across all cached maps into a compact multi-scale
     codebook (`K_3x3 = 24`, `K_4x3 = 16`, total `K = 40`) via K-Means++ Vector Quantization
     with scale-balanced IDF weighting.
  4. Reinterprets any brand-new / unseen map as a weighted combination of learned 3x3 and 4x3
     motifs, measuring reconstruction fidelity, finding structurally similar stages, and
     inferring suitable operator squads & tile placements even with zero clear records.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from src.ml.clear_records import ClearRecord
from src.core.config import PATTERN_CODEBOOK_JSON, PATTERN_CODEBOOK_NPZ
from src.sim.stage import (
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

# 4x3 rectangular patch specification (canonicalized to 3 rows x 4 cols; covers both 3x4 and 4x3)
PATCH_4X3_ROWS = 3
PATCH_4X3_COLS = 4
PATCH_4X3_SHAPE: tuple[int, int] = (PATCH_4X3_ROWS, PATCH_4X3_COLS)
PATCH_4X3_DIM = PATCH_4X3_ROWS * PATCH_4X3_COLS * NUM_CHANNELS  # 108
DEFAULT_CODEBOOK_K_4X3 = 16

CODEBOOK_SCHEMA_VERSION = 2
SCALE_WEIGHT_3X3 = 0.55
SCALE_WEIGHT_4X3 = 0.45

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


# Precompute the 4 D2 symmetry permutations on a canonical (3, 4) rectangle (length 12).
# Combined with rotating (4, 3) -> (3, 4) by 90°, this yields full 8-element D4 invariance!
def _build_rect_d2_permutations(rows: int = PATCH_4X3_ROWS, cols: int = PATCH_4X3_COLS) -> list[np.ndarray]:
    base = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    return [
        base.reshape(-1),
        np.fliplr(base).reshape(-1),
        np.flipud(base).reshape(-1),
        np.rot90(base, 2).reshape(-1),
    ]


_D4_PERMS: list[np.ndarray] = _build_d4_permutations()
_RECT_4X3_D2_PERMS: list[np.ndarray] = _build_rect_d2_permutations()


# Direction transform lookup tables matching `_D4_PERMS` (3x3) and `_RECT_4X3_D2_PERMS` (4x3).
# Direction convention (Stonefish): 0=RIGHT (dr=0,dc=+1), 1=DOWN (dr=+1,dc=0), 2=LEFT (0,-1), 3=UP (-1,0).
def _rot90_ccw_dir(d: int, k: int) -> int:
    # Under np.rot90(M, 1) (90° CCW): (dr, dc) -> (-dc, dr), i.e. 0->3->2->1->0 => (d - k) % 4
    return (d - k) % 4


def _fliplr_dir(d: int) -> int:
    return {0: 2, 2: 0, 1: 1, 3: 3}[d]


def _flipud_dir(d: int) -> int:
    return {0: 0, 2: 2, 1: 3, 3: 1}[d]


def _build_3x3_d4_tables() -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
    """Return `(raw_to_canon_cell, canon_to_raw_cell, raw_to_canon_dir, canon_to_raw_dir)` for 8 D4 ops."""
    r2c_cell: list[list[int]] = []
    c2r_cell: list[list[int]] = []
    r2c_dir: list[list[int]] = []
    c2r_dir: list[list[int]] = []
    for sym_id, perm in enumerate(_D4_PERMS):
        c2r = [int(x) for x in perm.tolist()]
        r2c = [0] * 9
        for ci, ri in enumerate(c2r):
            r2c[ri] = ci
        k = sym_id // 2
        flipped = (sym_id % 2) == 1
        d_fwd = []
        for d in range(4):
            nd = _rot90_ccw_dir(d, k)
            if flipped:
                nd = _fliplr_dir(nd)
            d_fwd.append(nd)
        d_inv = [0] * 4
        for rd, cd in enumerate(d_fwd):
            d_inv[cd] = rd
        r2c_cell.append(r2c)
        c2r_cell.append(c2r)
        r2c_dir.append(d_fwd)
        c2r_dir.append(d_inv)
    return r2c_cell, c2r_cell, r2c_dir, c2r_dir


def _build_4x3_d4_tables() -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
    """Return `(raw_to_canon_cell, canon_to_raw_cell, raw_to_canon_dir, canon_to_raw_dir)` for 8 rect D4 ops.

    sym_id 0..3: raw shape (3, 4) -> D2 perm (id, fliplr, flipud, rot180).
    sym_id 4..7: raw shape (4, 3) -> rot90(1) to (3, 4) -> D2 perm.
    """
    r2c_cell: list[list[int]] = []
    c2r_cell: list[list[int]] = []
    r2c_dir: list[list[int]] = []
    c2r_dir: list[list[int]] = []

    base_3x4 = np.arange(12, dtype=np.int32).reshape(3, 4)
    base_4x3_rot = np.rot90(np.arange(12, dtype=np.int32).reshape(4, 3), 1)

    for is_portrait in (False, True):
        src_grid = base_4x3_rot if is_portrait else base_3x4
        src_flat = src_grid.reshape(-1)
        for d2_idx, perm in enumerate(_RECT_4X3_D2_PERMS):
            c2r = [int(src_flat[int(p)]) for p in perm.tolist()]
            r2c = [0] * 12
            for ci, ri in enumerate(c2r):
                r2c[ri] = ci
            d_fwd = []
            for d in range(4):
                nd = _rot90_ccw_dir(d, 1) if is_portrait else d
                if d2_idx == 1:
                    nd = _fliplr_dir(nd)
                elif d2_idx == 2:
                    nd = _flipud_dir(nd)
                elif d2_idx == 3:
                    nd = _rot90_ccw_dir(nd, 2)
                d_fwd.append(nd)
            d_inv = [0] * 4
            for rd, cd in enumerate(d_fwd):
                d_inv[cd] = rd
            r2c_cell.append(r2c)
            c2r_cell.append(c2r)
            r2c_dir.append(d_fwd)
            c2r_dir.append(d_inv)
    return r2c_cell, c2r_cell, r2c_dir, c2r_dir


_D4_3X3_R2C_CELL, _D4_3X3_C2R_CELL, _D4_3X3_R2C_DIR, _D4_3X3_C2R_DIR = _build_3x3_d4_tables()
_D4_4X3_R2C_CELL, _D4_4X3_C2R_CELL, _D4_4X3_R2C_DIR, _D4_4X3_C2R_DIR = _build_4x3_d4_tables()


@dataclass(frozen=True)
class PatchMotifInstance:
    """One quantized 3x3 or 4x3 motif occurrence on a map, preserving its exact D4 symmetry transform."""

    r0: int
    c0: int
    height: int
    width: int
    motif_id: int
    sym_id: int
    is_4x3: bool

    def contains(self, row: int, col: int) -> bool:
        return self.r0 <= row < self.r0 + self.height and self.c0 <= col < self.c0 + self.width

    def raw_to_canon(self, row: int, col: int, direction: int) -> tuple[int, int]:
        """Map raw map `(row, col, direction)` inside this patch to `(canon_cell, canon_dir)`."""
        dr = row - self.r0
        dc = col - self.c0
        raw_cell = dr * self.width + dc
        d = int(direction) % 4
        if self.is_4x3:
            return _D4_4X3_R2C_CELL[self.sym_id][raw_cell], _D4_4X3_R2C_DIR[self.sym_id][d]
        return _D4_3X3_R2C_CELL[self.sym_id][raw_cell], _D4_3X3_R2C_DIR[self.sym_id][d]

    def canon_to_raw(self, canon_cell: int, canon_dir: int) -> tuple[int, int, int]:
        """Inverse-map `(canon_cell, canon_dir)` back to raw map `(row, col, direction)`."""
        cd = int(canon_dir) % 4
        if self.is_4x3:
            raw_cell = _D4_4X3_C2R_CELL[self.sym_id][canon_cell]
            raw_dir = _D4_4X3_C2R_DIR[self.sym_id][cd]
        else:
            raw_cell = _D4_3X3_C2R_CELL[self.sym_id][canon_cell]
            raw_dir = _D4_3X3_C2R_DIR[self.sym_id][cd]
        dr, dc = divmod(raw_cell, self.width)
        return self.r0 + dr, self.c0 + dc, raw_dir


@dataclass(frozen=True)
class MotifSlotHit:
    """One canonical `(motif_id, canon_cell, canon_dir)` hit for an operator placement."""

    motif_id: int
    canon_cell: int
    canon_dir: int
    is_4x3: bool
    is_center: bool
    weight: float


@dataclass(frozen=True)
class PatternMotif:
    """One learned 3x3 or 4x3 tactical tile pattern in the VQ codebook."""

    motif_id: int
    name_kr: str
    description_kr: str
    tactical_role_hint: str
    idf_weight: float
    corpus_count: int
    centroid: np.ndarray  # shape (81,) for 3x3 or (108,) for 4x3
    preview_grid: list[list[str]]  # 3x3 or 3x4 symbolic cell codes: M/R/A/F/W/H/X/B/P
    axis_affinity: np.ndarray  # shape (12,) affinity to Stonefish's 12 CAP_AXIS_NAMES
    patch_shape: tuple[int, int] = (3, 3)  # (3, 3) or (3, 4)

    @property
    def scale_label(self) -> str:
        return "4×3" if self.patch_shape == PATCH_4X3_SHAPE else "3×3"


@dataclass(frozen=True)
class ReconstructedMotifShare:
    """Presence of one codebook motif inside a reconstructed target map."""

    motif: PatternMotif
    patch_count: int
    share_ratio: float  # weighted fraction across reconstructed map patches
    tfidf_weight: float
    matched_centers: list[tuple[int, int]]  # (row, col) centers of matching patches
    matched_footprints: list[tuple[int, int, int, int]] = field(default_factory=list)  # (r0, c0, h, w)

    def matched_cells(self) -> list[tuple[int, int]]:
        """Return all `(row, col)` tiles covered by matched footprints of this motif."""
        cells: set[tuple[int, int]] = set()
        if self.matched_footprints:
            for r0, c0, h, w in self.matched_footprints:
                for dr in range(h):
                    for dc in range(w):
                        cells.add((r0 + dr, c0 + dc))
        else:
            for cr, cc in self.matched_centers:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        cells.add((cr + dr, cc + dc))
        return sorted(cells)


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
    """Full multi-scale (3x3 + 4x3) VQ pattern decomposition & reconstruction report for one map."""

    stage_id: str
    stage_code: str
    total_patches: int
    reconstruction_fidelity: float  # 0..1 (higher = well-explained by known patterns)
    mean_quant_error: float
    motif_histogram: np.ndarray  # shape (K,) scale-balanced normalized frequency
    motif_tfidf: np.ndarray  # shape (K,) L2-normalized scale-balanced TF-IDF vector
    dominant_motifs: list[ReconstructedMotifShare]
    patch_assignments: dict[tuple[int, int], int]  # 3x3 (row, col) -> motif_id
    similar_stages: list[SimilarPatternStage]
    inferred_axis_prior: np.ndarray  # shape (12,) reconstructed purely from tile patterns
    total_patches_3x3: int = 0
    total_patches_4x3: int = 0
    fidelity_3x3: float = 0.0
    fidelity_4x3: float = 0.0
    patch_assignments_4x3: dict[tuple[int, int, int, int], int] = field(default_factory=dict)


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


def canonicalize_patch_d4_with_sym(patch_3x3xC: np.ndarray) -> tuple[np.ndarray, int]:
    """Return `(canonical_vec_81, sym_id)` for a `(3, 3, 9)` patch under D4 symmetry."""
    flat_cells = patch_3x3xC.reshape(9, NUM_CHANNELS)
    best_vec: np.ndarray | None = None
    best_key: tuple[int, ...] | None = None
    best_sym = 0
    for sym_id, perm in enumerate(_D4_PERMS):
        cand = flat_cells[perm].reshape(-1)
        # Quantized integer key guarantees deterministic canonical tie-breaking
        key = tuple(int(round(float(x) * 20.0)) for x in cand)
        if best_key is None or key < best_key:
            best_key = key
            best_vec = cand
            best_sym = sym_id
    assert best_vec is not None
    return best_vec, best_sym


def canonicalize_patch_d4(patch_3x3xC: np.ndarray) -> np.ndarray:
    """Return the D4-symmetry canonical flattened vector `(81,)` of a 3x3x9 patch.

    All 8 rotations/reflections of the same local geometry collapse to the exact same
    canonical orientation, giving rotation- and mirror-invariant tactical pattern discovery.
    """
    vec, _ = canonicalize_patch_d4_with_sym(patch_3x3xC)
    return vec


def canonicalize_patch_4x3_d4_with_sym(patch_rect: np.ndarray) -> tuple[np.ndarray, int]:
    """Return `(canonical_vec_108, sym_id)` for a `(3, 4, 9)` or `(4, 3, 9)` patch."""
    if patch_rect.ndim != 3 or patch_rect.shape[2] != NUM_CHANNELS:
        raise ValueError(f"Expected 3D patch with {NUM_CHANNELS} channels, got {patch_rect.shape}")
    h, w, _ = patch_rect.shape
    if (h, w) == (4, 3):
        rect = np.rot90(patch_rect, 1, axes=(0, 1))
        sym_offset = 4
    elif (h, w) == (3, 4):
        rect = patch_rect
        sym_offset = 0
    else:
        raise ValueError(f"Expected (3, 4, C) or (4, 3, C) patch, got {patch_rect.shape}")

    flat_cells = rect.reshape(12, NUM_CHANNELS)
    best_vec: np.ndarray | None = None
    best_key: tuple[int, ...] | None = None
    best_d2 = 0
    for d2_idx, perm in enumerate(_RECT_4X3_D2_PERMS):
        cand = flat_cells[perm].reshape(-1)
        key = tuple(int(round(float(x) * 20.0)) for x in cand)
        if best_key is None or key < best_key:
            best_key = key
            best_vec = cand
            best_d2 = d2_idx
    assert best_vec is not None
    return best_vec, sym_offset + best_d2


def canonicalize_patch_4x3_d4(patch_rect: np.ndarray) -> np.ndarray:
    """Return the D4-symmetry canonical flattened vector `(108,)` of a `(3, 4, 9)` or `(4, 3, 9)` patch.

    Portrait `(4, 3, 9)` patches are rotated 90° into canonical `(3, 4, 9)` shape before applying
    the 4 rectangular reflections/180° rotations, ensuring exact 8-element D4 invariance across
    both horizontal 3x4 and vertical 4x3 map geometries.
    """
    vec, _ = canonicalize_patch_4x3_d4_with_sym(patch_rect)
    return vec


def _is_playable_subpatch(sub: np.ndarray, *, min_mass: float) -> bool:
    playable_mass = float(
        sub[:, :, 0].sum()
        + sub[:, :, 1].sum()
        + sub[:, :, 3].sum()
        + sub[:, :, 5].sum()
        + sub[:, :, 8].sum()
    )
    return playable_mass >= min_mass


def extract_map_patches(
    grid: Sequence[Sequence[StageTileCell]],
    *,
    _tensor: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Extract all playable overlapping 3x3 D4-canonical patches from a tile grid."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows < PATCH_SIZE or cols < PATCH_SIZE:
        return [], np.zeros((0, PATCH_DIM), dtype=np.float32)

    tensor = _tensor if _tensor is not None else encode_tile_grid(grid)
    centers: list[tuple[int, int]] = []
    patches: list[np.ndarray] = []

    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            sub = tensor[r - 1 : r + 2, c - 1 : c + 2, :]
            if not _is_playable_subpatch(sub, min_mass=1.5):
                continue
            centers.append((r, c))
            patches.append(canonicalize_patch_d4(sub))

    if not patches:
        return [], np.zeros((0, PATCH_DIM), dtype=np.float32)
    return centers, np.stack(patches, axis=0)


def extract_map_patches_4x3(
    grid: Sequence[Sequence[StageTileCell]],
    *,
    _tensor: np.ndarray | None = None,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Extract all playable overlapping 4x3 (horizontal 3x4 AND vertical 4x3) D4-canonical patches.

    Returns `(footprints, patches)` where each footprint is `(r0, c0, height, width)` and
    `patches` has shape `(N, 108)` in canonical `(3, 4, 9)` orientation.
    """
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows < 3 or cols < 3 or (rows < 4 and cols < 4):
        return [], np.zeros((0, PATCH_4X3_DIM), dtype=np.float32)

    tensor = _tensor if _tensor is not None else encode_tile_grid(grid)
    footprints: list[tuple[int, int, int, int]] = []
    patches: list[np.ndarray] = []

    # Horizontal 3x4 windows (height=3, width=4)
    if rows >= 3 and cols >= 4:
        for r0 in range(0, rows - 2):
            for c0 in range(0, cols - 3):
                sub = tensor[r0 : r0 + 3, c0 : c0 + 4, :]
                if not _is_playable_subpatch(sub, min_mass=2.0):
                    continue
                footprints.append((r0, c0, 3, 4))
                patches.append(canonicalize_patch_4x3_d4(sub))

    # Vertical 4x3 windows (height=4, width=3) -> rotated to canonical (3, 4)
    if rows >= 4 and cols >= 3:
        for r0 in range(0, rows - 3):
            for c0 in range(0, cols - 2):
                sub = tensor[r0 : r0 + 4, c0 : c0 + 3, :]
                if not _is_playable_subpatch(sub, min_mass=2.0):
                    continue
                footprints.append((r0, c0, 4, 3))
                patches.append(canonicalize_patch_4x3_d4(sub))

    if not patches:
        return [], np.zeros((0, PATCH_4X3_DIM), dtype=np.float32)
    return footprints, np.stack(patches, axis=0)


def _centroid_to_preview_and_label(
    centroid: np.ndarray,
    motif_id: int,
    *,
    patch_shape: tuple[int, int] = (3, 3),
) -> tuple[str, str, str, list[list[str]], np.ndarray]:
    """Auto-interpret a learned 3x3x9 or 3x4x9 centroid into Korean name, preview grid, and 12-axis affinity."""
    ph, pw = patch_shape
    c_grid = centroid.reshape(ph, pw, NUM_CHANNELS)
    is_4x3 = patch_shape == PATCH_4X3_SHAPE

    # Symbolic preview grid for visual UI thumbnails (3x3 or 3x4)
    preview: list[list[str]] = []
    for r in range(ph):
        row_syms: list[str] = []
        for c in range(pw):
            v = c_grid[r, c]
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

    # Aggregate tactical mass across the patch
    m_melee = float(c_grid[:, :, 0].mean())
    m_ranged = float(c_grid[:, :, 1].mean())
    m_all = float(c_grid[:, :, 2].mean())
    m_walk = float(c_grid[:, :, 3].mean())
    m_wall = float(c_grid[:, :, 4].mean())
    m_pit = float(c_grid[:, :, 5].mean())
    m_haz = float(c_grid[:, :, 6].mean())
    m_buf = float(c_grid[:, :, 7].mean())
    m_port = float(c_grid[:, :, 8].mean())

    center = c_grid[ph // 2, pw // 2]
    # Straight-corridor geometry (walkable central lane flanked by ranged/wall on opposite sides)
    horiz_corridor = (
        float(c_grid[1, :, 3].mean()) >= 0.55
        and (float(c_grid[0, :, 1].mean() + c_grid[0, :, 4].mean()) >= 0.45)
        and (float(c_grid[2, :, 1].mean() + c_grid[2, :, 4].mean()) >= 0.45)
    )
    vert_corridor = (
        not is_4x3
        and float(c_grid[:, 1, 3].mean()) >= 0.55
        and (float(c_grid[:, 0, 1].mean() + c_grid[:, 0, 4].mean()) >= 0.45)
        and (float(c_grid[:, 2, 1].mean() + c_grid[:, 2, 4].mean()) >= 0.45)
    )
    is_corridor = horiz_corridor or vert_corridor

    # 4x3-specific extended tactical geometries:
    # 1) Long 4-tile straight firing lane (classic Ifrit / Schwarz / Horn corridor)
    is_long_straight_lane = is_4x3 and horiz_corridor and float(c_grid[1, :, 3].min()) >= 0.45
    # 2) 3x4 ranged firing envelope (highland anchor on one edge overlooking a 3-tile forward lane)
    left_high = float(c_grid[:, 0, 1].mean()) if is_4x3 else 0.0
    right_high = float(c_grid[:, -1, 1].mean()) if is_4x3 else 0.0
    is_ranged_envelope = (
        is_4x3
        and max(left_high, right_high) >= 0.35
        and m_walk >= 0.30
        and m_ranged >= 0.22
    )

    # 12-axis tactical affinity matching CAP_AXIS_NAMES order:
    # [single, multi, burst, pierce, anti_air, block, tank, heal, dp, cc, gimmick, deploy_flex]
    aff = np.array([0.20, 0.15, 0.15, 0.12, 0.12, 0.18, 0.15, 0.15, 0.15, 0.12, 0.05, 0.15], dtype=np.float32)

    if m_pit >= 0.18:
        if m_walk >= 0.22 or m_melee >= 0.18:
            name = "구멍·수역 연장 낙사 협곡" if is_4x3 else "구멍·수역 인접 낙사/협곡"
            desc = "구멍 또는 수역과 통로가 맞닿아 강제이동·원거리 교란에 유리한 지형"
            role = "강제이동 · 원거리/감속"
            aff += np.array([0.15, 0.10, 0.10, 0.10, 0.20, 0.10, 0.05, 0.05, 0.05, 0.45, 0.85, 0.20], dtype=np.float32)
        else:
            name = "광역 심해·절벽 외곽 지대" if is_4x3 else "심해·절벽 외곽 지대"
            desc = "대규모 수역·구멍으로 지상 배치가 제한되어 원거리·비행 대응 비중이 높은 지형"
            role = "원거리 화력 · 대공"
            aff += np.array([0.25, 0.20, 0.15, 0.15, 0.45, 0.00, 0.00, 0.10, 0.05, 0.25, 0.40, 0.35], dtype=np.float32)
    elif m_haz >= 0.17:
        name = "확장 위험 장판·오염 구역" if is_4x3 else "위험 장판·활성 오리지늄 구역"
        desc = "지속 피해·부식·오염 타일이 밀집해 힐러 유지력 또는 자힐 탱커가 필수인 구역"
        role = "치유/유지 · 자힐 탱커"
        aff += np.array([0.10, 0.15, 0.25, 0.20, 0.10, 0.15, 0.45, 0.80, 0.10, 0.20, 0.30, 0.15], dtype=np.float32)
    elif m_buf >= 0.17:
        name = "확장 특수 룬·은신 거점" if is_4x3 else "특수 룬·은신 거점 지형"
        desc = "방어·의료·대공 룬 또는 수풀/갈대가 배치된 핵심 거점 구역"
        role = "거점 탱킹 · 은신/대공 활용"
        aff += np.array([0.25, 0.15, 0.20, 0.15, 0.30, 0.30, 0.35, 0.25, 0.15, 0.20, 0.35, 0.35], dtype=np.float32)
    elif m_port >= 0.08:
        if m_ranged >= 0.18:
            name = "출현·방어선 장거리 킬존" if is_4x3 else "출현·방어선 인접 킬존"
            desc = "적 출현구 또는 방어선 바로 앞 고지대 지원이 가능한 핵심 방어·스폰킬 지형"
            role = "초반 전개 · 저지 + 고지대 화력"
            aff += np.array([0.30, 0.35, 0.30, 0.25, 0.25, 0.45, 0.35, 0.25, 0.55, 0.25, 0.15, 0.20], dtype=np.float32)
        else:
            name = "출현·방어선 연장 진입로" if is_4x3 else "출현·방어선 직선 진입로"
            desc = "초반 적 유입이나 방어선 직전 차단이 중요한 코스트/저지 압박 구역"
            role = "뱅가드 · 다저지 디펜더"
            aff += np.array([0.20, 0.30, 0.20, 0.15, 0.10, 0.55, 0.40, 0.20, 0.65, 0.15, 0.10, 0.15], dtype=np.float32)
    elif m_all >= 0.22:
        name = "확장 근·원거리 자유 배치대" if is_4x3 else "근·원거리 겸용 자유 배치 구역"
        desc = "근거리와 원거리를 모두 배치할 수 있어 화력 조합 자유도가 매우 높은 지형"
        role = "자유 화력 · 광역 집중"
        aff += np.array([0.35, 0.35, 0.30, 0.25, 0.30, 0.20, 0.15, 0.20, 0.20, 0.20, 0.10, 0.50], dtype=np.float32)
    elif is_long_straight_lane:
        name = "4칸 직선 화력 회랑(일직선 각)"
        desc = "4타일 연속 직선 통로와 양옆 고지대·벽이 맞물려 직선 광역/관통 화력 효율이 극대화되는 지형"
        role = "직선 광역/마딜 · 핵심 저지 탱커"
        aff += np.array([0.30, 0.68, 0.42, 0.45, 0.20, 0.45, 0.35, 0.30, 0.20, 0.38, 0.15, 0.20], dtype=np.float32)
    elif is_ranged_envelope:
        name = "3×4 사거리 고지대 화력망"
        desc = "표준 원거리 사거리(3×4) 전체로 적 접근로를 덮을 수 있는 핵심 언덕 사격 구역"
        role = "명사수/코어캐스터 · 대공·감속"
        aff += np.array([0.45, 0.40, 0.35, 0.32, 0.52, 0.22, 0.20, 0.32, 0.20, 0.35, 0.10, 0.28], dtype=np.float32)
    elif is_corridor and m_ranged >= 0.22:
        name = "고지대 인접 병목 통로"
        desc = "적 이동로 양옆에 고지대가 붙은 전형적인 광역·직선 화력 집중(킬박스) 지형"
        role = "광역 딜러 · 핵심 저지 탱커"
        aff += np.array([0.30, 0.60, 0.35, 0.35, 0.25, 0.45, 0.35, 0.30, 0.20, 0.35, 0.10, 0.20], dtype=np.float32)
    elif m_ranged >= 0.42 and m_melee < 0.22:
        name = "광역 고지대 사격 플랫폼" if is_4x3 else "고지대 밀집 사격 플랫폼"
        desc = "원거리 타일 비중이 압도적으로 높아 스나이퍼·캐스터·메딕 전개에 최적화된 구역"
        role = "원거리 화력 · 대공/마딜"
        aff += np.array([0.40, 0.35, 0.35, 0.35, 0.55, 0.00, 0.05, 0.35, 0.10, 0.30, 0.10, 0.35], dtype=np.float32)
    elif center[1] >= 0.38 and m_walk >= 0.28:
        name = "통로 둘러싼 중앙 고지대 섬"
        desc = "사방의 적 경로를 감시할 수 있는 중앙 언덕 거점(다방향 사거리/힐러 핵심 위치)"
        role = "중앙 메딕 · 광역 원거리"
        aff += np.array([0.35, 0.40, 0.30, 0.30, 0.40, 0.10, 0.10, 0.45, 0.15, 0.35, 0.10, 0.30], dtype=np.float32)
    elif m_melee >= 0.48 and m_ranged < 0.15:
        name = "광역 개활지 근거리 평원" if is_4x3 else "개활지 근거리 평원"
        desc = "고지대 지원이 적은 넓은 지상 통로로 근거리 가드·자힐·다저지 라인전 비중이 높음"
        role = "근거리 광역/자힐 · 디펜더"
        aff += np.array([0.30, 0.45, 0.25, 0.25, 0.05, 0.55, 0.55, 0.20, 0.30, 0.20, 0.05, 0.25], dtype=np.float32)
    elif m_wall >= 0.38 and m_walk >= 0.20:
        name = "외곽 벽면·장거리 우회로" if is_4x3 else "외곽 벽면·우회 통로"
        desc = "외곽 벽면이 한쪽을 막고 있어 단일 전선 집중·좁은 길목 저지에 적합한 구역"
        role = "단일 돌파 · 좁은 길목 저지"
        aff += np.array([0.35, 0.30, 0.30, 0.30, 0.15, 0.40, 0.35, 0.20, 0.20, 0.25, 0.10, 0.25], dtype=np.float32)
    elif m_walk >= 0.48 and m_melee < 0.30:
        name = "배치 불가 장거리 접근로" if is_4x3 else "배치 불가 접근로 · 전선 입구"
        desc = "적이 배치 불가 타일을 지나 아군 저지선으로 진입하는 원거리 선제 사격 구간"
        role = "원거리 선제 화력 · 감속/제어"
        aff += np.array([0.35, 0.35, 0.25, 0.25, 0.30, 0.20, 0.20, 0.20, 0.25, 0.40, 0.10, 0.20], dtype=np.float32)
    elif m_melee >= 0.24 and m_ranged >= 0.20:
        name = "지상·고지대 확장 교전 구역" if is_4x3 else "지상·고지대 균형 교차로"
        desc = "근거리 저지선과 원거리 지원 타일이 균형 있게 맞물린 표준 전술 교전 지형"
        role = "탱커 + 원딜 + 메딕 표준 조합"
        aff += np.array([0.35, 0.35, 0.30, 0.25, 0.30, 0.35, 0.30, 0.30, 0.25, 0.25, 0.10, 0.25], dtype=np.float32)
    else:
        prefix = "4×3 " if is_4x3 else ""
        name = f"{prefix}복합 외곽 전술 지형 #{motif_id + 1}"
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


def _combine_scale_vectors(
    vec_3x3: np.ndarray,
    vec_4x3: np.ndarray,
    *,
    has_3x3: bool,
    has_4x3: bool,
    l2_normalize: bool,
) -> np.ndarray:
    """Combine per-scale motif vectors cleanly with fixed scale weights (or single-scale fallback)."""
    if vec_4x3.size == 0:
        out = vec_3x3.astype(np.float32)
    elif has_3x3 and has_4x3:
        if l2_normalize:
            n3 = float(np.linalg.norm(vec_3x3))
            n4 = float(np.linalg.norm(vec_4x3))
            u3 = vec_3x3 / n3 if n3 > 1e-8 else vec_3x3
            u4 = vec_4x3 / n4 if n4 > 1e-8 else vec_4x3
            out = np.concatenate(
                [u3 * float(np.sqrt(SCALE_WEIGHT_3X3)), u4 * float(np.sqrt(SCALE_WEIGHT_4X3))]
            ).astype(np.float32)
        else:
            out = np.concatenate(
                [vec_3x3 * SCALE_WEIGHT_3X3, vec_4x3 * SCALE_WEIGHT_4X3]
            ).astype(np.float32)
    elif has_3x3:
        out = np.concatenate([vec_3x3, np.zeros_like(vec_4x3)]).astype(np.float32)
    elif has_4x3:
        out = np.concatenate([np.zeros_like(vec_3x3), vec_4x3]).astype(np.float32)
    else:
        out = np.zeros(vec_3x3.size + vec_4x3.size, dtype=np.float32)

    if l2_normalize:
        nrm = float(np.linalg.norm(out))
        if nrm > 1e-8:
            out = (out / nrm).astype(np.float32)
    return out


class MapPatternCodebook:
    """Compressed multi-scale (3x3 + 4x3) tactical pattern dictionary + corpus stage index."""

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

        m_3x3 = [m for m in motifs if m.patch_shape == (3, 3)]
        m_4x3 = [m for m in motifs if m.patch_shape == PATCH_4X3_SHAPE]
        self.k_3x3 = len(m_3x3)
        self.k_4x3 = len(m_4x3)

        self.centroids_3x3 = (
            np.stack([m.centroid for m in m_3x3], axis=0).astype(np.float32)
            if m_3x3
            else np.zeros((0, PATCH_DIM), dtype=np.float32)
        )
        self.c_norm2_3x3 = np.sum(self.centroids_3x3 * self.centroids_3x3, axis=1, keepdims=True).T

        self.centroids_4x3 = (
            np.stack([m.centroid for m in m_4x3], axis=0).astype(np.float32)
            if m_4x3
            else np.zeros((0, PATCH_4X3_DIM), dtype=np.float32)
        )
        self.c_norm2_4x3 = np.sum(self.centroids_4x3 * self.centroids_4x3, axis=1, keepdims=True).T

        # Backward-compatible aliases pointing to the 3x3 centroid table
        self.centroids = self.centroids_3x3
        self.c_norm2 = self.c_norm2_3x3

        self.idf = np.array([m.idf_weight for m in motifs], dtype=np.float32)
        self.idf_3x3 = self.idf[: self.k_3x3]
        self.idf_4x3 = self.idf[self.k_3x3 :]
        self.axis_matrix = np.stack([m.axis_affinity for m in motifs], axis=0).astype(np.float32)  # (K, 12)
        self.corpus_stage_ids = corpus_stage_ids
        self.corpus_stage_codes = corpus_stage_codes
        self.corpus_stage_names = corpus_stage_names
        self.corpus_tfidf = corpus_tfidf.astype(np.float32)

    @property
    def has_4x3(self) -> bool:
        return self.k_4x3 > 0

    def save(
        self,
        npz_path: Path = PATTERN_CODEBOOK_NPZ,
        json_path: Path = PATTERN_CODEBOOK_JSON,
    ) -> None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            centroids=self.centroids_3x3.astype(np.float32),
            centroids_3x3=self.centroids_3x3.astype(np.float32),
            centroids_4x3=self.centroids_4x3.astype(np.float32),
            idf=self.idf.astype(np.float32),
            axis_matrix=self.axis_matrix.astype(np.float32),
            corpus_tfidf=self.corpus_tfidf.astype(np.float32),
        )
        meta = {
            "schema_version": CODEBOOK_SCHEMA_VERSION,
            "k": self.k,
            "k_3x3": self.k_3x3,
            "k_4x3": self.k_4x3,
            "motifs": [
                {
                    "motif_id": m.motif_id,
                    "patch_shape": [int(m.patch_shape[0]), int(m.patch_shape[1])],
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
            axis_matrix = arrs["axis_matrix"].astype(np.float32)
            corpus_tfidf = arrs["corpus_tfidf"].astype(np.float32)

            if "centroids_3x3" in arrs:
                centroids_3x3 = arrs["centroids_3x3"].astype(np.float32)
                centroids_4x3 = (
                    arrs["centroids_4x3"].astype(np.float32)
                    if "centroids_4x3" in arrs
                    else np.zeros((0, PATCH_4X3_DIM), dtype=np.float32)
                )
            else:
                # Backward-compatible load for legacy v1 3x3-only codebooks
                centroids_3x3 = arrs["centroids"].astype(np.float32)
                centroids_4x3 = np.zeros((0, PATCH_4X3_DIM), dtype=np.float32)

            motifs: list[PatternMotif] = []
            idx_3 = 0
            idx_4 = 0
            for idx, m_info in enumerate(meta["motifs"]):
                raw_shape = m_info.get("patch_shape", [3, 3])
                p_shape = (int(raw_shape[0]), int(raw_shape[1]))
                if p_shape == PATCH_4X3_SHAPE:
                    centroid = centroids_4x3[idx_4]
                    idx_4 += 1
                else:
                    p_shape = (3, 3)
                    centroid = centroids_3x3[idx_3]
                    idx_3 += 1
                motifs.append(
                    PatternMotif(
                        motif_id=int(m_info["motif_id"]),
                        name_kr=str(m_info["name_kr"]),
                        description_kr=str(m_info["description_kr"]),
                        tactical_role_hint=str(m_info["tactical_role_hint"]),
                        idf_weight=float(m_info["idf_weight"]),
                        corpus_count=int(m_info["corpus_count"]),
                        centroid=centroid,
                        preview_grid=m_info["preview_grid"],
                        axis_affinity=axis_matrix[idx],
                        patch_shape=p_shape,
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
        """Assign each 3x3 patch `(N, 81)` to its nearest 3x3 motif and return `(ids, sq_errors)`."""
        if patches.shape[0] == 0 or self.k_3x3 == 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
        p_norm2 = np.sum(patches * patches, axis=1, keepdims=True)
        dists = np.maximum(0.0, p_norm2 + self.c_norm2_3x3 - 2.0 * (patches @ self.centroids_3x3.T))
        ids = np.argmin(dists, axis=1).astype(np.int32)
        errs = dists[np.arange(patches.shape[0]), ids].astype(np.float32)
        return ids, errs

    def quantize_patches_4x3(self, patches_4x3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Assign each 4x3 patch `(N, 108)` to its nearest 4x3 motif (global motif_id offset by `k_3x3`)."""
        if patches_4x3.shape[0] == 0 or self.k_4x3 == 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
        p_norm2 = np.sum(patches_4x3 * patches_4x3, axis=1, keepdims=True)
        dists = np.maximum(
            0.0, p_norm2 + self.c_norm2_4x3 - 2.0 * (patches_4x3 @ self.centroids_4x3.T)
        )
        local_ids = np.argmin(dists, axis=1).astype(np.int32)
        errs = dists[np.arange(patches_4x3.shape[0]), local_ids].astype(np.float32)
        return (local_ids + self.k_3x3).astype(np.int32), errs

    def extract_patch_motif_instances(
        self,
        stage_or_layout: StageProfile | StageMapLayout,
    ) -> list[PatchMotifInstance]:
        """Extract all 3x3 & 4x3 quantized motif instances with exact D4 symmetry transforms."""
        grid = stage_or_layout.tile_grid
        rows = len(grid)
        cols = len(grid[0]) if rows else 0
        if rows < 3 or cols < 3:
            return []

        tensor = encode_tile_grid(grid)
        instances: list[PatchMotifInstance] = []

        # 3x3 patches
        if self.k_3x3 > 0:
            coords_3: list[tuple[int, int, int]] = []
            vecs_3: list[np.ndarray] = []
            for r in range(1, rows - 1):
                for c in range(1, cols - 1):
                    sub = tensor[r - 1 : r + 2, c - 1 : c + 2, :]
                    if not _is_playable_subpatch(sub, min_mass=1.5):
                        continue
                    v, sym_id = canonicalize_patch_d4_with_sym(sub)
                    coords_3.append((r - 1, c - 1, sym_id))
                    vecs_3.append(v)
            if vecs_3:
                ids_3, _ = self.quantize_patches(np.stack(vecs_3, axis=0))
                for (r0, c0, sym_id), mid in zip(coords_3, ids_3.tolist()):
                    instances.append(
                        PatchMotifInstance(
                            r0=r0, c0=c0, height=3, width=3,
                            motif_id=int(mid), sym_id=sym_id, is_4x3=False,
                        )
                    )

        # 4x3 (horizontal 3x4 & vertical 4x3) patches
        if self.k_4x3 > 0 and (rows >= 4 or cols >= 4):
            coords_4: list[tuple[int, int, int, int, int]] = []
            vecs_4: list[np.ndarray] = []
            if rows >= 3 and cols >= 4:
                for r0 in range(0, rows - 2):
                    for c0 in range(0, cols - 3):
                        sub = tensor[r0 : r0 + 3, c0 : c0 + 4, :]
                        if not _is_playable_subpatch(sub, min_mass=2.0):
                            continue
                        v, sym_id = canonicalize_patch_4x3_d4_with_sym(sub)
                        coords_4.append((r0, c0, 3, 4, sym_id))
                        vecs_4.append(v)
            if rows >= 4 and cols >= 3:
                for r0 in range(0, rows - 3):
                    for c0 in range(0, cols - 2):
                        sub = tensor[r0 : r0 + 4, c0 : c0 + 3, :]
                        if not _is_playable_subpatch(sub, min_mass=2.0):
                            continue
                        v, sym_id = canonicalize_patch_4x3_d4_with_sym(sub)
                        coords_4.append((r0, c0, 4, 3, sym_id))
                        vecs_4.append(v)
            if vecs_4:
                ids_4, _ = self.quantize_patches_4x3(np.stack(vecs_4, axis=0))
                for (r0, c0, h, w, sym_id), mid in zip(coords_4, ids_4.tolist()):
                    instances.append(
                        PatchMotifInstance(
                            r0=r0, c0=c0, height=h, width=w,
                            motif_id=int(mid), sym_id=sym_id, is_4x3=True,
                        )
                    )

        return instances

    @staticmethod
    def map_placement_to_motif_slots(
        instances: Sequence[PatchMotifInstance],
        row: int,
        col: int,
        direction: int,
    ) -> list[MotifSlotHit]:
        """Map one `(row, col, direction)` placement to all canonical `(motif_id, cell, dir)` hits."""
        hits: list[MotifSlotHit] = []
        for inst in instances:
            if not inst.contains(row, col):
                continue
            canon_cell, canon_dir = inst.raw_to_canon(row, col, direction)
            is_center = (not inst.is_4x3) and (row == inst.r0 + 1 and col == inst.c0 + 1)
            # Prioritize center-aligned 3x3 patches (strongest local context) & 4x3 corridor footprints
            weight = 1.0 if is_center else (0.55 if inst.is_4x3 else 0.30)
            hits.append(
                MotifSlotHit(
                    motif_id=inst.motif_id,
                    canon_cell=canon_cell,
                    canon_dir=canon_dir,
                    is_4x3=inst.is_4x3,
                    is_center=is_center,
                    weight=weight,
                )
            )
        return hits

    def reconstruct_map(
        self,
        stage_or_layout: StageProfile | StageMapLayout,
        *,
        top_motifs: int = 8,
        top_similar_stages: int = 5,
    ) -> MapPatternReconstruction:
        """Decompose & reconstruct any (including brand-new unseen) map via the learned 3x3 + 4x3 codebook."""
        stage_id = stage_or_layout.stage_id
        stage_code = stage_or_layout.code
        grid = stage_or_layout.tile_grid

        tensor = encode_tile_grid(grid)
        centers_3, patches_3 = extract_map_patches(grid, _tensor=tensor)
        footprints_4, patches_4 = (
            extract_map_patches_4x3(grid, _tensor=tensor)
            if self.k_4x3 > 0
            else ([], np.zeros((0, PATCH_4X3_DIM), dtype=np.float32))
        )

        n3 = len(centers_3)
        n4 = len(footprints_4)
        n_total = n3 + n4
        if n_total == 0:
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
                total_patches_3x3=0,
                total_patches_4x3=0,
                fidelity_3x3=0.0,
                fidelity_4x3=0.0,
                patch_assignments_4x3={},
            )

        # Quantize 3x3 scale
        if n3 > 0 and self.k_3x3 > 0:
            ids_3, sq_errs_3 = self.quantize_patches(patches_3)
            mean_err_3 = float(np.mean(sq_errs_3))
            mean_en_3 = float(np.mean(np.sum(patches_3 * patches_3, axis=1))) + 1e-6
            fid_3 = float(np.clip(1.0 - (mean_err_3 / mean_en_3), 0.0, 1.0))
            counts_3 = np.bincount(ids_3, minlength=self.k_3x3).astype(np.float32)
            hist_3 = counts_3 / float(n3)
            tfidf_raw_3 = hist_3 * self.idf_3x3
        else:
            ids_3 = np.zeros((0,), dtype=np.int32)
            mean_err_3 = 0.0
            fid_3 = 0.0
            counts_3 = np.zeros(self.k_3x3, dtype=np.float32)
            hist_3 = np.zeros(self.k_3x3, dtype=np.float32)
            tfidf_raw_3 = np.zeros(self.k_3x3, dtype=np.float32)

        # Quantize 4x3 scale
        if n4 > 0 and self.k_4x3 > 0:
            ids_4, sq_errs_4 = self.quantize_patches_4x3(patches_4)
            mean_err_4 = float(np.mean(sq_errs_4))
            mean_en_4 = float(np.mean(np.sum(patches_4 * patches_4, axis=1))) + 1e-6
            fid_4 = float(np.clip(1.0 - (mean_err_4 / mean_en_4), 0.0, 1.0))
            counts_4 = np.bincount(ids_4 - self.k_3x3, minlength=self.k_4x3).astype(np.float32)
            hist_4 = counts_4 / float(n4)
            tfidf_raw_4 = hist_4 * self.idf_4x3
        else:
            ids_4 = np.zeros((0,), dtype=np.int32)
            mean_err_4 = 0.0
            fid_4 = 0.0
            counts_4 = np.zeros(self.k_4x3, dtype=np.float32)
            hist_4 = np.zeros(self.k_4x3, dtype=np.float32)
            tfidf_raw_4 = np.zeros(self.k_4x3, dtype=np.float32)

        has_3 = n3 > 0 and self.k_3x3 > 0
        has_4 = n4 > 0 and self.k_4x3 > 0
        if has_3 and has_4:
            fidelity = SCALE_WEIGHT_3X3 * fid_3 + SCALE_WEIGHT_4X3 * fid_4
            mean_err = SCALE_WEIGHT_3X3 * mean_err_3 + SCALE_WEIGHT_4X3 * mean_err_4
        elif has_3:
            fidelity = fid_3
            mean_err = mean_err_3
        else:
            fidelity = fid_4
            mean_err = mean_err_4

        counts_all = np.concatenate([counts_3, counts_4]).astype(np.float32)
        hist = _combine_scale_vectors(hist_3, hist_4, has_3x3=has_3, has_4x3=has_4, l2_normalize=False)
        tfidf_raw = _combine_scale_vectors(
            tfidf_raw_3, tfidf_raw_4, has_3x3=has_3, has_4x3=has_4, l2_normalize=False
        )
        tfidf = _combine_scale_vectors(
            tfidf_raw_3, tfidf_raw_4, has_3x3=has_3, has_4x3=has_4, l2_normalize=True
        )

        # Group matched centers & footprints per motif across both 3x3 and 4x3 scales
        centers_by_motif: dict[int, list[tuple[int, int]]] = {}
        footprints_by_motif: dict[int, list[tuple[int, int, int, int]]] = {}
        patch_assignments: dict[tuple[int, int], int] = {}
        patch_assignments_4x3: dict[tuple[int, int, int, int], int] = {}

        for rc, mid_np in zip(centers_3, ids_3):
            mid = int(mid_np)
            patch_assignments[rc] = mid
            centers_by_motif.setdefault(mid, []).append(rc)
            footprints_by_motif.setdefault(mid, []).append((rc[0] - 1, rc[1] - 1, 3, 3))

        for fp, mid_np in zip(footprints_4, ids_4):
            mid = int(mid_np)
            r0, c0, h, w = fp
            patch_assignments_4x3[fp] = mid
            centers_by_motif.setdefault(mid, []).append((r0 + h // 2, c0 + w // 2))
            footprints_by_motif.setdefault(mid, []).append(fp)

        # Rank dominant motifs by scale-balanced TF-IDF importance (surfaces both 3x3 and 4x3 motifs)
        within_scale_hist = np.concatenate([hist_3, hist_4]).astype(np.float32)
        order = np.argsort(-(tfidf_raw + 0.35 * hist))
        dominant: list[ReconstructedMotifShare] = []
        for mid_np in order:
            mid = int(mid_np)
            cnt = int(counts_all[mid])
            if cnt <= 0:
                continue
            dominant.append(
                ReconstructedMotifShare(
                    motif=self.motifs[mid],
                    patch_count=cnt,
                    share_ratio=round(float(within_scale_hist[mid]), 4),
                    tfidf_weight=round(float(tfidf[mid]), 4),
                    matched_centers=centers_by_motif.get(mid, []),
                    matched_footprints=footprints_by_motif.get(mid, []),
                )
            )
            if len(dominant) >= top_motifs:
                break

        # Find structurally most similar known stages in compressed multi-scale TF-IDF space
        similar: list[SimilarPatternStage] = []
        if self.corpus_tfidf.shape[0] > 0 and self.corpus_tfidf.shape[1] == self.k:
            sims = self.corpus_tfidf @ tfidf  # shape (S,)
            s_order = np.argsort(-sims)
            for s_idx_np in s_order:
                s_idx = int(s_idx_np)
                sid = self.corpus_stage_ids[s_idx]
                if sid == stage_id:
                    continue
                sim_val = float(np.clip(sims[s_idx], 0.0, 1.0))
                overlap = self.corpus_tfidf[s_idx] * tfidf
                top_ov = [
                    f"[{self.motifs[int(m_i)].scale_label}] {self.motifs[int(m_i)].name_kr}"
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

        # Reconstruct 12-axis tactical capability prior from multi-scale weighted motifs
        tfidf_sum = max(1e-6, float(tfidf_raw.sum()))
        inferred_axis = (hist @ self.axis_matrix) * 0.60 + ((tfidf_raw / tfidf_sum) @ self.axis_matrix) * 0.40
        inferred_axis = np.maximum(0.05, inferred_axis.astype(np.float32))

        return MapPatternReconstruction(
            stage_id=stage_id,
            stage_code=stage_code,
            total_patches=n_total,
            reconstruction_fidelity=round(fidelity, 4),
            mean_quant_error=round(mean_err, 4),
            motif_histogram=hist,
            motif_tfidf=tfidf,
            dominant_motifs=dominant,
            patch_assignments=patch_assignments,
            similar_stages=similar,
            inferred_axis_prior=inferred_axis,
            total_patches_3x3=n3,
            total_patches_4x3=n4,
            fidelity_3x3=round(fid_3, 4),
            fidelity_4x3=round(fid_4, 4),
            patch_assignments_4x3=patch_assignments_4x3,
        )


def _fit_scale_clusters(
    per_stage_patches: Sequence[np.ndarray],
    k: int,
    *,
    max_subsample: int = 24000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[bool]]:
    """Cluster one scale's patches across corpus stages and compute counts, IDF, and per-stage histograms."""
    non_empty = [p for p in per_stage_patches if p.shape[0] > 0]
    if not non_empty or k <= 0:
        d = per_stage_patches[0].shape[1] if per_stage_patches else 0
        return (
            np.zeros((0, d), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            [np.zeros((0,), dtype=np.float32) for _ in per_stage_patches],
            [False for _ in per_stage_patches],
        )

    all_patches = np.vstack(non_empty)
    if all_patches.shape[0] > max_subsample:
        rng = np.random.default_rng(seed)
        idx_sub = rng.choice(all_patches.shape[0], size=max_subsample, replace=False)
        fit_data = all_patches[idx_sub]
    else:
        fit_data = all_patches

    centroids, _ = _kmeans_pp_fit(fit_data, k=k, max_iter=28, seed=seed)
    actual_k = centroids.shape[0]
    c_norm2 = np.sum(centroids * centroids, axis=1, keepdims=True).T

    corpus_counts = np.zeros(actual_k, dtype=np.int64)
    doc_freq = np.zeros(actual_k, dtype=np.int64)
    stage_hists: list[np.ndarray] = []
    stage_has: list[bool] = []

    for p_mat in per_stage_patches:
        if p_mat.shape[0] == 0:
            stage_hists.append(np.zeros(actual_k, dtype=np.float32))
            stage_has.append(False)
            continue
        p_norm2 = np.sum(p_mat * p_mat, axis=1, keepdims=True)
        dists = p_norm2 + c_norm2 - 2.0 * (p_mat @ centroids.T)
        ids = np.argmin(dists, axis=1)
        cnts = np.bincount(ids, minlength=actual_k)
        corpus_counts += cnts
        doc_freq += (cnts > 0).astype(np.int64)
        stage_hists.append(cnts.astype(np.float32) / float(p_mat.shape[0]))
        stage_has.append(True)

    n_docs = max(1, sum(1 for flag in stage_has if flag))
    idf = (np.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0).astype(np.float32)
    return centroids, corpus_counts, idf, stage_hists, stage_has


def build_pattern_codebook_from_cached_maps(
    stage_repo: StageRepository,
    *,
    k: int = DEFAULT_CODEBOOK_K,
    k_4x3: int = DEFAULT_CODEBOOK_K_4X3,
    max_maps: int = 500,
    save: bool = True,
) -> MapPatternCodebook:
    """Mine all locally cached `level_*.json` maps to build the 3x3 + 4x3 VQ tactical pattern codebook."""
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
    per_stage_3x3: list[np.ndarray] = []
    per_stage_4x3: list[np.ndarray] = []

    for jpath in json_files:
        try:
            rel = jpath.relative_to(levels_root).with_suffix("").as_posix().lower()
            raw = json.loads(jpath.read_text(encoding="utf-8"))
            _, tile_grid, _, _, _ = _extract_tiles_and_routes(raw)
            tensor = encode_tile_grid(tile_grid)
            _, p3 = extract_map_patches(tile_grid, _tensor=tensor)
            _, p4 = extract_map_patches_4x3(tile_grid, _tensor=tensor) if k_4x3 > 0 else ([], np.zeros((0, PATCH_4X3_DIM), dtype=np.float32))
            if p3.shape[0] < 4 and p4.shape[0] < 4:
                continue
        except Exception:
            continue

        sid, code, name = by_level_path.get(rel, (jpath.stem, jpath.stem, jpath.stem))
        stage_ids.append(sid)
        stage_codes.append(code)
        stage_names.append(name)
        per_stage_3x3.append(p3)
        per_stage_4x3.append(p4)

    if not per_stage_3x3:
        raise RuntimeError(f"로컬 캐시 맵을 찾지 못했습니다: {levels_root}")

    c3, counts_3, idf_3, hists_3, has_3 = _fit_scale_clusters(per_stage_3x3, k=k, seed=42)
    c4, counts_4, idf_4, hists_4, has_4 = _fit_scale_clusters(per_stage_4x3, k=k_4x3, seed=137)

    # Compute scale-balanced L2-normalized TF-IDF corpus matrix (S, k_3x3 + k_4x3)
    tfidf_rows: list[np.ndarray] = []
    for h3, h4, f3, f4 in zip(hists_3, hists_4, has_3, has_4):
        t3 = h3 * idf_3 if c3.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
        t4 = h4 * idf_4 if c4.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
        tfidf_rows.append(_combine_scale_vectors(t3, t4, has_3x3=f3, has_4x3=f4, l2_normalize=True))
    corpus_tfidf = np.stack(tfidf_rows, axis=0).astype(np.float32)

    motifs: list[PatternMotif] = []
    used_names: dict[str, int] = {}

    def _append_scale_motifs(
        centroids: np.ndarray,
        counts: np.ndarray,
        idf: np.ndarray,
        patch_shape: tuple[int, int],
        id_offset: int,
    ) -> None:
        for local_mid in range(centroids.shape[0]):
            global_mid = id_offset + local_mid
            name, desc, role, preview, aff = _centroid_to_preview_and_label(
                centroids[local_mid], local_mid, patch_shape=patch_shape
            )
            key = f"{patch_shape}:{name}"
            if key in used_names:
                used_names[key] += 1
                suffix = chr(ord("A") + (used_names[key] - 1) % 26)
                disp_name = f"{name} ({suffix})"
            else:
                used_names[key] = 1
                disp_name = name
            motifs.append(
                PatternMotif(
                    motif_id=global_mid,
                    name_kr=disp_name,
                    description_kr=desc,
                    tactical_role_hint=role,
                    idf_weight=round(float(idf[local_mid]), 4),
                    corpus_count=int(counts[local_mid]),
                    centroid=centroids[local_mid],
                    preview_grid=preview,
                    axis_affinity=aff,
                    patch_shape=patch_shape,
                )
            )

    _append_scale_motifs(c3, counts_3, idf_3, (3, 3), 0)
    _append_scale_motifs(c4, counts_4, idf_4, PATCH_4X3_SHAPE, c3.shape[0])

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
        if loaded is not None and loaded.has_4x3:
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
            scores[lid] = scores.get(lid, 0.0) + w

    if not scores:
        return {}
    max_v = max(scores.values())
    return {lid: round(val / max_v, 4) for lid, val in scores.items()}
