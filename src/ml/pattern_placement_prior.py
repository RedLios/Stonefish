"""D4-Canonicalized Map Pattern-Slot Placement Prior (PMI) for Squad & Placement Transformers.

Bridges `src/sim/map_patterns.py` (3x3 + 4x3 D4-invariant tactical motifs) with human &
self-play placement records (`records/placement_dataset*.jsonl` and `ClearRecord.placements`):

  1. Maps every verified `(loadout, row, col, direction)` placement into D4-invariant
     canonical motif-slot tuples `(motif_id, canon_cell, canon_dir)` so rotated/mirrored
     corridors on brand-new unseen maps share the exact same tactical slot vocabulary.
  2. Estimates Bayesian-smoothed PMI (Pointwise Mutual Information / lift) for:
       - Per-loadout directional motif-slots `(loadout, motif, cell, dir)`
       - Per-loadout positional motif-slots `(loadout, motif, cell)`
       - Per-sub-profession directional backoff `(sub_profession_id, motif, cell, dir)`
       - Global human tile-occupancy density per canonical motif-position
     Because only aggregated statistical matrices are stored (`artifacts/pattern_placement_priors.npz`,
     `allow_pickle=False`), raw third-party clear records are never redistributed.
  3. Provides fast vectorized queries for BOTH:
       - `SynergyTransformer` (squad recommendation): scores how well a candidate operator
         fits unoccupied motif-slots on the target map and supplies 4-dim affinity features +
         human-readable Korean explanations.
       - `PlacementTransformer` (tile placement): supplies D4-invariant human motif-slot
         placement priors for every legal `(row, col, dir)` candidate on seen or unseen maps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from src.core.config import PATTERN_PLACEMENT_PRIOR_NPZ
from src.ml.clear_records import ClearRecord
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.sim.map_patterns import (
    DEFAULT_CODEBOOK_K,
    DEFAULT_CODEBOOK_K_4X3,
    MapPatternCodebook,
    MotifSlotHit,
    PatchMotifInstance,
)
from src.sim.stage import StageProfile

MOTIF_SLOT_FEAT_DIM = 4  # [best_pmi_norm, top3_pmi_norm, avail_slot_ratio, best_is_4x3]


@dataclass(frozen=True)
class MotifSlotAffinityResult:
    """How strongly a candidate operator matches unoccupied D4 motif-slots on a target stage."""

    best_score: float
    top3_mean_score: float
    strong_slot_count: int
    best_motif_id: int
    best_canon_cell: int
    best_canon_dir: int
    best_motif_name_kr: str
    best_is_4x3: bool
    best_map_rc_dir: tuple[int, int, int] | None
    feature_vec: np.ndarray  # (MOTIF_SLOT_FEAT_DIM,) float32
    reason_kr: str


def pos_slot_index(motif_id: int, canon_cell: int, k_3x3: int = DEFAULT_CODEBOOK_K) -> int:
    """Map `(motif_id, canon_cell)` to flat position-slot index `0 .. (k_3x3*9 + k_4x3*12 - 1)`."""
    if motif_id < k_3x3:
        return motif_id * 9 + canon_cell
    return k_3x3 * 9 + (motif_id - k_3x3) * 12 + canon_cell


def dir_slot_index(
    motif_id: int,
    canon_cell: int,
    canon_dir: int,
    k_3x3: int = DEFAULT_CODEBOOK_K,
) -> int:
    """Map `(motif_id, canon_cell, canon_dir)` to flat directional slot index."""
    return pos_slot_index(motif_id, canon_cell, k_3x3) * 4 + (int(canon_dir) % 4)


def index_stage_motif_slots(
    codebook: MapPatternCodebook,
    stage: StageProfile,
) -> dict[tuple[int, int], list[tuple[PatchMotifInstance, float]]]:
    """Pre-index every tile `(row, col)` on `stage` -> list of `(PatchMotifInstance, weight)`."""
    instances = codebook.extract_patch_motif_instances(stage)
    by_tile: dict[tuple[int, int], list[tuple[PatchMotifInstance, float]]] = {}
    for inst in instances:
        for dr in range(inst.height):
            r = inst.r0 + dr
            for dc in range(inst.width):
                c = inst.c0 + dc
                is_center = (not inst.is_4x3) and (dr == 1 and dc == 1)
                w = 1.0 if is_center else (0.55 if inst.is_4x3 else 0.30)
                by_tile.setdefault((r, c), []).append((inst, w))
    return by_tile


def primary_motif_for_placement(
    stage_tile_index: Mapping[tuple[int, int], list[tuple[PatchMotifInstance, float]]],
    row: int,
    col: int,
    *,
    prefer_4x3: bool = False,
) -> int:
    """Return the highest-weight `motif_id` covering `(row, col)` (or `-1` if none)."""
    entries = stage_tile_index.get((row, col))
    if not entries:
        return -1
    best_mid = -1
    best_w = -1.0
    for inst, w in entries:
        eff_w = w * (1.25 if (prefer_4x3 and inst.is_4x3) else 1.0)
        if eff_w > best_w:
            best_w = eff_w
            best_mid = inst.motif_id
    return best_mid


def _compute_smoothed_pmi(
    counts: np.ndarray,
    *,
    shrinkage: float = 8.0,
    clip_min: float = -1.5,
    clip_max: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Bayesian-smoothed PMI matrix `(M, S)` and row total counts `(M,)`."""
    row_sums = counts.sum(axis=1, dtype=np.float64)
    col_sums = counts.sum(axis=0, dtype=np.float64)
    total = float(row_sums.sum())
    if total <= 1e-9:
        return np.zeros_like(counts, dtype=np.float32), row_sums.astype(np.float32)

    p_col = (col_sums + 1e-6) / (total + 1e-6 * counts.shape[1])
    # Empirical-Bayes smoothed P(slot | row) = (count + shrinkage * P(slot)) / (row_sum + shrinkage)
    denom = row_sums[:, None] + shrinkage
    p_cond = (counts.astype(np.float64) + shrinkage * p_col[None, :]) / np.maximum(1e-9, denom)
    lift = p_cond / np.maximum(1e-9, p_col[None, :])
    pmi = np.log(np.maximum(1e-6, lift))
    # Zero out rows with zero observations
    pmi[row_sums <= 0.0] = 0.0
    pmi = np.clip(pmi, clip_min, clip_max).astype(np.float32)
    return pmi, row_sums.astype(np.float32)


class PatternPlacementPriorTable:
    """Compact PMI statistical table linking operators/sub-professions to D4 motif-slots."""

    def __init__(
        self,
        *,
        k_3x3: int,
        k_4x3: int,
        loadout_ids: Sequence[str],
        loadout_dir_pmi: np.ndarray,  # (N_lo, N_dir_slots) float32
        loadout_pos_pmi: np.ndarray,  # (N_lo, N_pos_slots) float32
        loadout_counts: np.ndarray,  # (N_lo,) float32
        subprof_ids: Sequence[str],
        subprof_dir_pmi: np.ndarray,  # (N_sub, N_dir_slots) float32
        subprof_pos_pmi: np.ndarray,  # (N_sub, N_pos_slots) float32
        slot_pos_density: np.ndarray,  # (N_pos_slots,) float32 in [0, 1]
        motif_names_kr: Sequence[str] = (),
        total_examples: int = 0,
        total_placements: int = 0,
    ) -> None:
        self.k_3x3 = int(k_3x3)
        self.k_4x3 = int(k_4x3)
        self.n_pos_slots = self.k_3x3 * 9 + self.k_4x3 * 12
        self.n_dir_slots = self.n_pos_slots * 4

        self.loadout_ids = list(loadout_ids)
        self.loadout_to_idx: dict[str, int] = {lid: i for i, lid in enumerate(self.loadout_ids)}
        self.char_to_indices: dict[str, list[int]] = {}
        for i, lid in enumerate(self.loadout_ids):
            cid = lid.split("#", 1)[0]
            self.char_to_indices.setdefault(cid, []).append(i)

        self.loadout_dir_pmi = loadout_dir_pmi.astype(np.float32, copy=False)
        self.loadout_pos_pmi = loadout_pos_pmi.astype(np.float32, copy=False)
        self.loadout_counts = loadout_counts.astype(np.float32, copy=False)

        self.subprof_ids = list(subprof_ids)
        self.subprof_to_idx: dict[str, int] = {sid: i for i, sid in enumerate(self.subprof_ids)}
        self.subprof_dir_pmi = subprof_dir_pmi.astype(np.float32, copy=False)
        self.subprof_pos_pmi = subprof_pos_pmi.astype(np.float32, copy=False)
        self.slot_pos_density = slot_pos_density.astype(np.float32, copy=False)

        self.motif_names_kr = list(motif_names_kr)
        self.total_examples = int(total_examples)
        self.total_placements = int(total_placements)

    @property
    def is_populated(self) -> bool:
        return self.total_placements > 0 and self.loadout_dir_pmi.shape[0] > 0

    def _effective_pmi_rows(self, loadout: OperatorLoadout) -> tuple[np.ndarray, np.ndarray]:
        """Return `(dir_pmi[N_dir], pos_pmi[N_pos])` with smooth sub-profession zero-shot backoff."""
        sub_idx = self.subprof_to_idx.get(loadout.operator.sub_profession_id)
        if sub_idx is not None:
            sub_dir = self.subprof_dir_pmi[sub_idx]
            sub_pos = self.subprof_pos_pmi[sub_idx]
        else:
            sub_dir = np.zeros(self.n_dir_slots, dtype=np.float32)
            sub_pos = np.zeros(self.n_pos_slots, dtype=np.float32)

        lo_idx = self.loadout_to_idx.get(loadout.loadout_id)
        if lo_idx is None:
            # Fallback to same char_id with highest observation count
            c_indices = self.char_to_indices.get(loadout.operator.char_id)
            if c_indices:
                lo_idx = max(c_indices, key=lambda idx: float(self.loadout_counts[idx]))

        if lo_idx is None or float(self.loadout_counts[lo_idx]) <= 0.0:
            return sub_dir * 0.75, sub_pos * 0.75

        cnt = float(self.loadout_counts[lo_idx])
        # Smooth confidence ramp: 0 obs -> pure subprof backoff; 24+ obs -> ~67%+ operator-specific
        w_op = cnt / (cnt + 12.0)
        eff_dir = w_op * self.loadout_dir_pmi[lo_idx] + (1.0 - w_op) * (sub_dir * 0.75)
        eff_pos = w_op * self.loadout_pos_pmi[lo_idx] + (1.0 - w_op) * (sub_pos * 0.75)
        return eff_dir, eff_pos

    def score_tile_dir(
        self,
        eff_dir: np.ndarray,
        eff_pos: np.ndarray,
        entries: Sequence[tuple[PatchMotifInstance, float]],
        row: int,
        col: int,
        direction: int,
    ) -> tuple[float, int, int, int, bool]:
        """Compute weighted D4 motif-slot affinity for one `(row, col, direction)` candidate."""
        if not entries:
            return 0.0, -1, 0, 0, False
        score_sum = 0.0
        w_sum = 0.0
        best_contrib = -1e9
        best_mid = -1
        best_cell = 0
        best_cdir = 0
        best_4x3 = False

        for inst, w in entries:
            if inst.motif_id < 0 or inst.motif_id >= (self.k_3x3 + self.k_4x3):
                continue
            c_cell, c_dir = inst.raw_to_canon(row, col, direction)
            p_idx = pos_slot_index(inst.motif_id, c_cell, self.k_3x3)
            d_idx = p_idx * 4 + c_dir
            if d_idx >= self.n_dir_slots:
                continue
            slot_val = float(eff_dir[d_idx]) + 0.45 * float(eff_pos[p_idx]) + 0.25 * float(self.slot_pos_density[p_idx])
            score_sum += w * slot_val
            w_sum += w
            if (w * slot_val) > best_contrib:
                best_contrib = w * slot_val
                best_mid = inst.motif_id
                best_cell = c_cell
                best_cdir = c_dir
                best_4x3 = inst.is_4x3

        if w_sum <= 1e-9:
            return 0.0, -1, 0, 0, False
        return score_sum / w_sum, best_mid, best_cell, best_cdir, best_4x3

    def score_operator_for_stage(
        self,
        loadout: OperatorLoadout,
        stage: StageProfile,
        stage_tile_index: Mapping[tuple[int, int], list[tuple[PatchMotifInstance, float]]],
        *,
        occupied_tiles: set[tuple[int, int]] | None = None,
    ) -> MotifSlotAffinityResult:
        """Score how well `loadout` fits unoccupied legal D4 motif-slots on `stage`."""
        zero_feat = np.zeros(MOTIF_SLOT_FEAT_DIM, dtype=np.float32)
        if not self.is_populated or not stage.tile_grid or not stage_tile_index:
            return MotifSlotAffinityResult(
                best_score=0.0,
                top3_mean_score=0.0,
                strong_slot_count=0,
                best_motif_id=-1,
                best_canon_cell=0,
                best_canon_dir=0,
                best_motif_name_kr="",
                best_is_4x3=False,
                best_map_rc_dir=None,
                feature_vec=zero_feat,
                reason_kr="",
            )

        eff_dir, eff_pos = self._effective_pmi_rows(loadout)
        occ = occupied_tiles or set()
        grid = stage.tile_grid
        rows = len(grid)
        cols = len(grid[0]) if rows else 0

        f = loadout.features
        is_ranged = f.get("is_ranged", 0.0) >= 0.5
        can_high_melee = f.get("high_ground_melee", 0.0) >= 0.5

        tile_best_scores: list[float] = []
        best_sc = -1e9
        best_mid = -1
        best_cell = 0
        best_cdir = 0
        best_4x3 = False
        best_rc_dir: tuple[int, int, int] | None = None
        legal_tile_cnt = 0

        for r in range(rows):
            for c in range(cols):
                if (r, c) in occ:
                    continue
                bt = grid[r][c].buildable_type
                if bt == "NONE":
                    continue
                if is_ranged and bt not in ("RANGED", "ALL"):
                    continue
                if not is_ranged and bt not in ("MELEE", "ALL") and not (can_high_melee and bt == "RANGED"):
                    continue
                entries = stage_tile_index.get((r, c))
                if not entries:
                    continue
                legal_tile_cnt += 1
                local_best = -1e9
                for d in range(4):
                    sc, mid, cc, cd, is4 = self.score_tile_dir(eff_dir, eff_pos, entries, r, c, d)
                    if sc > local_best:
                        local_best = sc
                    if sc > best_sc:
                        best_sc = sc
                        best_mid = mid
                        best_cell = cc
                        best_cdir = cd
                        best_4x3 = is4
                        best_rc_dir = (r, c, d)
                if local_best > -1e8:
                    tile_best_scores.append(local_best)

        if not tile_best_scores or best_sc <= -1e8:
            return MotifSlotAffinityResult(
                best_score=0.0,
                top3_mean_score=0.0,
                strong_slot_count=0,
                best_motif_id=-1,
                best_canon_cell=0,
                best_canon_dir=0,
                best_motif_name_kr="",
                best_is_4x3=False,
                best_map_rc_dir=None,
                feature_vec=zero_feat,
                reason_kr="",
            )

        tile_best_scores.sort(reverse=True)
        top3_mean = float(np.mean(tile_best_scores[:3]))
        strong_cnt = sum(1 for v in tile_best_scores if v >= 0.45)
        avail_ratio = min(1.0, float(strong_cnt) / max(1.0, float(min(8, legal_tile_cnt))))

        motif_name = (
            self.motif_names_kr[best_mid]
            if 0 <= best_mid < len(self.motif_names_kr)
            else (f"패턴#{best_mid}" if best_mid >= 0 else "")
        )
        reason = ""
        if best_sc >= 0.55 and motif_name:
            reason = f"[{motif_name}] 특화 배치 패턴 친화도 (+{best_sc:.2f})"

        feat = np.array(
            [
                float(np.clip(best_sc / 2.5, -1.0, 1.5)),
                float(np.clip(top3_mean / 2.5, -1.0, 1.5)),
                float(avail_ratio),
                1.0 if best_4x3 else 0.0,
            ],
            dtype=np.float32,
        )
        return MotifSlotAffinityResult(
            best_score=round(float(best_sc), 4),
            top3_mean_score=round(top3_mean, 4),
            strong_slot_count=strong_cnt,
            best_motif_id=best_mid,
            best_canon_cell=best_cell,
            best_canon_dir=best_cdir,
            best_motif_name_kr=motif_name,
            best_is_4x3=best_4x3,
            best_map_rc_dir=best_rc_dir,
            feature_vec=feat,
            reason_kr=reason,
        )

    def score_candidates_for_placement(
        self,
        loadout: OperatorLoadout,
        stage_tile_index: Mapping[tuple[int, int], list[tuple[PatchMotifInstance, float]]],
        candidates: Sequence[object],
    ) -> np.ndarray:
        """Return empirical D4 motif-slot prior score for each `CandidateAction` `(row, col, direction)`."""
        n = len(candidates)
        out = np.zeros(n, dtype=np.float64)
        if not self.is_populated or n == 0 or not stage_tile_index:
            return out

        eff_dir, eff_pos = self._effective_pmi_rows(loadout)
        for i, cand in enumerate(candidates):
            r = int(getattr(cand, "row"))
            c = int(getattr(cand, "col"))
            d = int(getattr(cand, "direction"))
            entries = stage_tile_index.get((r, c))
            if not entries:
                continue
            sc, _, _, _, _ = self.score_tile_dir(eff_dir, eff_pos, entries, r, c, d)
            out[i] = sc
        return out

    def save(self, path: Path = PATTERN_PLACEMENT_PRIOR_NPZ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            meta=np.array(
                [self.k_3x3, self.k_4x3, self.total_examples, self.total_placements],
                dtype=np.int64,
            ),
            loadout_ids=np.array(self.loadout_ids, dtype=str),
            loadout_dir_pmi=self.loadout_dir_pmi.astype(np.float16),
            loadout_pos_pmi=self.loadout_pos_pmi.astype(np.float16),
            loadout_counts=self.loadout_counts.astype(np.float32),
            subprof_ids=np.array(self.subprof_ids, dtype=str),
            subprof_dir_pmi=self.subprof_dir_pmi.astype(np.float16),
            subprof_pos_pmi=self.subprof_pos_pmi.astype(np.float16),
            slot_pos_density=self.slot_pos_density.astype(np.float32),
            motif_names_kr=np.array(self.motif_names_kr, dtype=str),
        )
        return path

    @classmethod
    def load(cls, path: Path = PATTERN_PLACEMENT_PRIOR_NPZ) -> PatternPlacementPriorTable | None:
        path = Path(path)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = data["meta"].tolist()
                k_3x3, k_4x3, total_ex, total_pl = int(meta[0]), int(meta[1]), int(meta[2]), int(meta[3])
                return cls(
                    k_3x3=k_3x3,
                    k_4x3=k_4x3,
                    loadout_ids=[str(x) for x in data["loadout_ids"].tolist()],
                    loadout_dir_pmi=data["loadout_dir_pmi"].astype(np.float32),
                    loadout_pos_pmi=data["loadout_pos_pmi"].astype(np.float32),
                    loadout_counts=data["loadout_counts"].astype(np.float32),
                    subprof_ids=[str(x) for x in data["subprof_ids"].tolist()],
                    subprof_dir_pmi=data["subprof_dir_pmi"].astype(np.float32),
                    subprof_pos_pmi=data["subprof_pos_pmi"].astype(np.float32),
                    slot_pos_density=data["slot_pos_density"].astype(np.float32),
                    motif_names_kr=[str(x) for x in data["motif_names_kr"].tolist()],
                    total_examples=total_ex,
                    total_placements=total_pl,
                )
        except Exception:
            return None


def build_pattern_placement_priors(
    codebook: MapPatternCodebook,
    loadout_engine: LoadoutSimilarityEngine,
    stage_lookup: Mapping[str, StageProfile],
    *,
    placement_examples: Sequence[object] = (),
    clear_records: Sequence[ClearRecord] = (),
    save_path: Path | None = PATTERN_PLACEMENT_PRIOR_NPZ,
) -> PatternPlacementPriorTable:
    """Aggregate D4-canonicalized `(operator, motif, canon_cell, canon_dir)` PMI tables from placements."""
    k_3x3 = codebook.k_3x3
    k_4x3 = codebook.k_4x3
    n_pos = k_3x3 * 9 + k_4x3 * 12
    n_dir = n_pos * 4

    loadouts = loadout_engine.bundle.loadouts
    loadout_ids = [lo.loadout_id for lo in loadouts]
    lo_to_idx = {lid: i for i, lid in enumerate(loadout_ids)}
    char_to_default_idx: dict[str, int] = {}
    for i, lo in enumerate(loadouts):
        char_to_default_idx.setdefault(lo.operator.char_id, i)

    subprof_ids = sorted({lo.operator.sub_profession_id for lo in loadouts})
    sub_to_idx = {sid: i for i, sid in enumerate(subprof_ids)}
    lo_to_sub_idx = [sub_to_idx[lo.operator.sub_profession_id] for lo in loadouts]

    lo_dir_counts = np.zeros((len(loadouts), n_dir), dtype=np.float64)
    lo_pos_counts = np.zeros((len(loadouts), n_pos), dtype=np.float64)
    sub_dir_counts = np.zeros((len(subprof_ids), n_dir), dtype=np.float64)
    sub_pos_counts = np.zeros((len(subprof_ids), n_pos), dtype=np.float64)
    global_pos_counts = np.zeros(n_pos, dtype=np.float64)

    stage_tile_cache: dict[str, dict[tuple[int, int], list[tuple[PatchMotifInstance, float]]]] = {}
    total_examples = 0
    total_placements = 0

    def _get_tile_index(st: StageProfile) -> dict[tuple[int, int], list[tuple[PatchMotifInstance, float]]]:
        idx = stage_tile_cache.get(st.stage_id)
        if idx is None:
            idx = index_stage_motif_slots(codebook, st)
            stage_tile_cache[st.stage_id] = idx
        return idx

    def _record_unit(
        tile_idx_map: Mapping[tuple[int, int], list[tuple[PatchMotifInstance, float]]],
        char_id: str,
        skill_slot: int,
        row: int,
        col: int,
        direction: int,
        example_weight: float,
    ) -> bool:
        lo_i = lo_to_idx.get(f"{char_id}#S{skill_slot}")
        if lo_i is None:
            lo_i = char_to_default_idx.get(char_id)
        if lo_i is None:
            return False
        entries = tile_idx_map.get((row, col))
        if not entries:
            return False
        sub_i = lo_to_sub_idx[lo_i]
        hit_any = False
        for inst, pw in entries:
            if inst.motif_id < 0 or inst.motif_id >= (k_3x3 + k_4x3):
                continue
            c_cell, c_dir = inst.raw_to_canon(row, col, direction)
            p_i = pos_slot_index(inst.motif_id, c_cell, k_3x3)
            d_i = p_i * 4 + c_dir
            if d_i >= n_dir:
                continue
            w = float(example_weight) * float(pw)
            lo_dir_counts[lo_i, d_i] += w
            lo_pos_counts[lo_i, p_i] += w
            sub_dir_counts[sub_i, d_i] += w
            sub_pos_counts[sub_i, p_i] += w
            global_pos_counts[p_i] += w
            hit_any = True
        return hit_any

    # 1) PlacementExample records (human zoot + selfplay/distilled 3★ clears)
    for ex in placement_examples:
        if not getattr(ex, "cleared", False):
            continue
        sid = str(getattr(ex, "stage_id", ""))
        scode = str(getattr(ex, "stage_code", "")).lower()
        st = stage_lookup.get(sid) or stage_lookup.get(scode)
        if st is None or not st.tile_grid:
            continue
        tile_idx_map = _get_tile_index(st)
        ex_w = 1.0 if getattr(ex, "source", "") == "zoot_plus" else 0.85
        added_here = 0
        for u in getattr(ex, "units", ()):
            if getattr(u, "pre_deployed", False):
                continue
            if _record_unit(
                tile_idx_map,
                str(u.char_id),
                int(u.skill_slot),
                int(u.row),
                int(u.col),
                int(u.direction),
                ex_w,
            ):
                added_here += 1
        if added_here > 0:
            total_examples += 1
            total_placements += added_here

    # 2) ClearRecord items with explicit placements (e.g. user clears / copilot imports)
    for rec in clear_records:
        if not rec.cleared or not rec.placements:
            continue
        st = stage_lookup.get(rec.stage_id) or stage_lookup.get(rec.stage_code.lower())
        if st is None or not st.tile_grid:
            continue
        tile_idx_map = _get_tile_index(st)
        sq_slot = {m.char_id: m.skill_slot for m in rec.squad}
        ex_w = float(rec.quality_weight())
        added_here = 0
        for p in rec.placements:
            if _record_unit(
                tile_idx_map,
                p.char_id,
                int(sq_slot.get(p.char_id, 1)),
                int(p.row),
                int(p.col),
                int(p.direction),
                ex_w,
            ):
                added_here += 1
        if added_here > 0:
            total_examples += 1
            total_placements += added_here

    lo_dir_pmi, lo_counts = _compute_smoothed_pmi(lo_dir_counts, shrinkage=8.0)
    lo_pos_pmi, _ = _compute_smoothed_pmi(lo_pos_counts, shrinkage=6.0)
    sub_dir_pmi, _ = _compute_smoothed_pmi(sub_dir_counts, shrinkage=12.0)
    sub_pos_pmi, _ = _compute_smoothed_pmi(sub_pos_counts, shrinkage=10.0)

    # Global normalized log-density per canonical position slot in [0, 1]
    if float(global_pos_counts.max()) > 0.0:
        log_dens = np.log1p(global_pos_counts)
        slot_density = (log_dens / max(1e-6, float(log_dens.max()))).astype(np.float32)
    else:
        slot_density = np.zeros(n_pos, dtype=np.float32)

    motif_names = [m.name_kr for m in codebook.motifs]
    table = PatternPlacementPriorTable(
        k_3x3=k_3x3,
        k_4x3=k_4x3,
        loadout_ids=loadout_ids,
        loadout_dir_pmi=lo_dir_pmi,
        loadout_pos_pmi=lo_pos_pmi,
        loadout_counts=lo_counts,
        subprof_ids=subprof_ids,
        subprof_dir_pmi=sub_dir_pmi,
        subprof_pos_pmi=sub_pos_pmi,
        slot_pos_density=slot_density,
        motif_names_kr=motif_names,
        total_examples=total_examples,
        total_placements=total_placements,
    )
    if save_path is not None:
        table.save(save_path)
    return table


_DEFAULT_PATTERN_PRIOR: PatternPlacementPriorTable | None = None
_DEFAULT_PATTERN_PRIOR_LOADED: bool = False


def get_default_pattern_placement_prior(
    reload: bool = False,
) -> PatternPlacementPriorTable | None:
    """Return cached `PatternPlacementPriorTable` backed by `artifacts/pattern_placement_priors.npz`."""
    global _DEFAULT_PATTERN_PRIOR, _DEFAULT_PATTERN_PRIOR_LOADED
    if reload or not _DEFAULT_PATTERN_PRIOR_LOADED:
        _DEFAULT_PATTERN_PRIOR = PatternPlacementPriorTable.load(PATTERN_PLACEMENT_PRIOR_NPZ)
        _DEFAULT_PATTERN_PRIOR_LOADED = True
    return _DEFAULT_PATTERN_PRIOR
