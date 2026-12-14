"""Geometric surface-to-surface (Normal) and point-to-surface (Advanced) matching engine.

Each promotion phase (E0, E1, E2) of an Arknights operator defines an exact affine
2D parallelogram patch in standardized combat-stat space:

    v_p(t, u) = b0 + t * dL + u * dF,   (t, u) in [0, 1]^2

where:
    - t in [0, 1] interpolates level 1 -> max_level within phase p
    - u in [0, 1] interpolates trust (favor) 0% -> 100%

Two query modes are provided:
    1. Normal mode (`find_closest_surfaces`):
       Minimum weighted Euclidean distance between two operators' E0/E1/E2 surfaces
       using vectorized Projected Coordinate Descent over [0, 1]^4.
    2. Advanced mode (`match_point_to_surfaces`):
       Exact closed-form 5-candidate projection (interior + 4 boundary edges) from
       one fixed `(phase, level, trust)` state onto every operator's E0/E1/E2 surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.config import ARTIFACTS_DIR, SURFACE_FEATURE_WEIGHTS
from src.core.models import OperatorStats
from src.operators.similarity import OperatorLookupError
from src.operators.vectorizer import load_artifacts


@dataclass(frozen=True)
class OperatorStatePoint:
    """Concrete in-game operator build state (promotion phase, integer level, trust 0..100)."""

    operator: OperatorStats
    phase: int
    level: int
    trust: int
    stats: dict[str, float]

    @property
    def label(self) -> str:
        return f"E{self.phase} Lv.{self.level} · 신뢰 {self.trust}%"


@dataclass(frozen=True)
class SurfaceMatch:
    """Closest-point match between a source state/surface and a candidate operator's surface."""

    source: OperatorStatePoint
    target: OperatorStatePoint
    distance: float
    closeness: float  # 1 / (1 + distance), in (0, 1]
    continuous_distance: float
    stat_diffs: dict[str, tuple[float, float, float]]  # feat -> (src, dst, dst - src)


def _to_closeness(distance: float) -> float:
    return float(1.0 / (1.0 + max(0.0, distance)))


def _project_point_to_patches_exact(
    q: np.ndarray,
    b0: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    *,
    a11: np.ndarray | None = None,
    a22: np.ndarray | None = None,
    a12: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form minimum Euclidean distance from point q to M parallelogram patches.

    Uses expanded scalar quadratic evaluation (no 3D temporary tensors).
    """
    r = q[None, :] - b0  # (M, D)
    rr = np.einsum("ij,ij->i", r, r)
    if a11 is None:
        a11 = np.einsum("ij,ij->i", d1, d1)
    if a22 is None:
        a22 = np.einsum("ij,ij->i", d2, d2)
    if a12 is None:
        a12 = np.einsum("ij,ij->i", d1, d2)
    b1 = np.einsum("ij,ij->i", d1, r)
    b2 = np.einsum("ij,ij->i", d2, r)

    has_a11 = a11 > 1e-12
    has_a22 = a22 > 1e-12
    safe_a11 = np.where(has_a11, a11, 1.0)
    safe_a22 = np.where(has_a22, a22, 1.0)

    # Candidate 0: Interior 2x2 normal equation solution (clamped to [0, 1]^2)
    det = a11 * a22 - a12 * a12
    valid_det = np.abs(det) > 1e-12
    safe_det = np.where(valid_det, det, 1.0)
    t_int = np.clip(np.where(valid_det, (a22 * b1 - a12 * b2) / safe_det, 0.0), 0.0, 1.0)
    u_int = np.clip(np.where(valid_det, (a11 * b2 - a12 * b1) / safe_det, 0.0), 0.0, 1.0)

    # Candidate 1: u = 0 edge
    t_u0 = np.where(has_a11, np.clip(b1 / safe_a11, 0.0, 1.0), 0.0)
    u_u0 = np.zeros_like(t_u0)

    # Candidate 2: u = 1 edge
    t_u1 = np.where(has_a11, np.clip((b1 - a12) / safe_a11, 0.0, 1.0), 0.0)
    u_u1 = np.where(has_a22, 1.0, 0.0)

    # Candidate 3: t = 0 edge
    t_t0 = np.zeros_like(t_u0)
    u_t0 = np.where(has_a22, np.clip(b2 / safe_a22, 0.0, 1.0), 0.0)

    # Candidate 4: t = 1 edge
    t_t1 = np.where(has_a11, 1.0, 0.0)
    u_t1 = np.where(has_a22, np.clip((b2 - a12) / safe_a22, 0.0, 1.0), 0.0)

    cand_t = np.stack([t_int, t_u0, t_u1, t_t0, t_t1], axis=0)  # (5, M)
    cand_u = np.stack([u_int, u_u0, u_u1, u_t0, u_t1], axis=0)  # (5, M)

    # ||r - t*d1 - u*d2||^2 = rr + t^2*a11 + u^2*a22 + 2*t*u*a12 - 2*t*b1 - 2*u*b2
    sq_dists = (
        rr[None, :]
        + (cand_t * cand_t) * a11[None, :]
        + (cand_u * cand_u) * a22[None, :]
        + 2.0 * (cand_t * cand_u) * a12[None, :]
        - 2.0 * cand_t * b1[None, :]
        - 2.0 * cand_u * b2[None, :]
    )

    best_k = np.argmin(sq_dists, axis=0)
    idx = np.arange(b0.shape[0])
    best_t = cand_t[best_k, idx]
    best_u = cand_u[best_k, idx]
    best_dist = np.sqrt(np.maximum(sq_dists[best_k, idx], 0.0))
    return best_t, best_u, best_dist


def _closest_patch_pairs_pcd(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    *,
    max_iters: int = 30,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Projected Coordinate Descent for P pairs of 2D parallelogram patches.

    Minimizes ||(a0 + ta*a1 + ua*a2) - (b0 + tb*b1 + ub*b2)||_2^2 over [0, 1]^4.

    Args:
        a0, a1, a2, b0, b1, b2: shape (P, D)

    Returns:
        (ta, ua, tb, ub, dist) each of shape (P,)
    """
    n_pairs = a0.shape[0]
    ta = np.full(n_pairs, 0.5, dtype=np.float64)
    ua = np.full(n_pairs, 0.5, dtype=np.float64)
    tb = np.full(n_pairs, 0.5, dtype=np.float64)
    ub = np.full(n_pairs, 0.5, dtype=np.float64)

    na1 = np.einsum("ij,ij->i", a1, a1)
    na2 = np.einsum("ij,ij->i", a2, a2)
    nb1 = np.einsum("ij,ij->i", b1, b1)
    nb2 = np.einsum("ij,ij->i", b2, b2)

    has_a1 = na1 > 1e-12
    has_a2 = na2 > 1e-12
    has_b1 = nb1 > 1e-12
    has_b2 = nb2 > 1e-12

    safe_na1 = np.where(has_a1, na1, 1.0)
    safe_na2 = np.where(has_a2, na2, 1.0)
    safe_nb1 = np.where(has_b1, nb1, 1.0)
    safe_nb2 = np.where(has_b2, nb2, 1.0)

    # Zero out degenerate axes cleanly
    ta = np.where(has_a1, ta, 0.0)
    ua = np.where(has_a2, ua, 0.0)
    tb = np.where(has_b1, tb, 0.0)
    ub = np.where(has_b2, ub, 0.0)

    # Maintain residual r = (a0 + ta*a1 + ua*a2) - (b0 + tb*b1 + ub*b2)
    r = (
        a0
        + ta[:, None] * a1
        + ua[:, None] * a2
        - b0
        - tb[:, None] * b1
        - ub[:, None] * b2
    )

    for _ in range(max_iters):
        max_change = 0.0

        # Update ta
        dot_a1 = np.einsum("ij,ij->i", r, a1)
        new_ta = np.where(has_a1, np.clip(ta - dot_a1 / safe_na1, 0.0, 1.0), 0.0)
        dta = new_ta - ta
        r = r + dta[:, None] * a1
        ta = new_ta
        max_change = max(max_change, float(np.max(np.abs(dta))) if n_pairs else 0.0)

        # Update ua
        dot_a2 = np.einsum("ij,ij->i", r, a2)
        new_ua = np.where(has_a2, np.clip(ua - dot_a2 / safe_na2, 0.0, 1.0), 0.0)
        dua = new_ua - ua
        r = r + dua[:, None] * a2
        ua = new_ua
        max_change = max(max_change, float(np.max(np.abs(dua))) if n_pairs else 0.0)

        # Update tb
        dot_b1 = np.einsum("ij,ij->i", r, b1)
        new_tb = np.where(has_b1, np.clip(tb + dot_b1 / safe_nb1, 0.0, 1.0), 0.0)
        dtb = new_tb - tb
        r = r - dtb[:, None] * b1
        tb = new_tb
        max_change = max(max_change, float(np.max(np.abs(dtb))) if n_pairs else 0.0)

        # Update ub
        dot_b2 = np.einsum("ij,ij->i", r, b2)
        new_ub = np.where(has_b2, np.clip(ub + dot_b2 / safe_nb2, 0.0, 1.0), 0.0)
        dub = new_ub - ub
        r = r - dub[:, None] * b2
        ub = new_ub
        max_change = max(max_change, float(np.max(np.abs(dub))) if n_pairs else 0.0)

        if max_change < tol:
            break

    sq_dists = np.einsum("ij,ij->i", r, r)
    dists = np.sqrt(np.maximum(sq_dists, 0.0))
    return ta, ua, tb, ub, dists


class SurfaceEngine:
    """Computes surface-to-surface (Normal) and point-to-surface (Advanced) matches."""

    def __init__(
        self,
        operators: list[OperatorStats],
        *,
        feature_weights: dict[str, float] | None = None,
    ):
        if not operators:
            raise ValueError("SurfaceEngine requires at least one operator.")
        self.operators = operators
        self._id_to_index = {op.char_id: idx for idx, op in enumerate(operators)}

        weights_map = feature_weights or SURFACE_FEATURE_WEIGHTS
        self.features: list[str] = list(weights_map.keys())
        self.weights = np.array(
            [float(weights_map[f]) for f in self.features], dtype=np.float64
        )

        # Collect raw patch endpoints (b0, dL, dF) across every operator's promotion phases
        raw_b0_list: list[list[float]] = []
        raw_dl_list: list[list[float]] = []
        raw_df_list: list[list[float]] = []
        op_indices: list[int] = []
        phases: list[int] = []
        max_levels: list[int] = []

        for op_idx, op in enumerate(operators):
            if not op.phases:
                raise ValueError(
                    f"Operator {op.char_id} is missing multi-phase data (`phases`). "
                    "Run `python -m src.main build` to regenerate artifacts."
                )
            for p_spec in op.phases:
                s00 = op.stats_at(p_spec.phase, 1, 0)
                s10 = op.stats_at(p_spec.phase, p_spec.max_level, 0)
                s01 = op.stats_at(p_spec.phase, 1, 100)

                v00 = [s00[f] for f in self.features]
                v_dl = [s10[f] - s00[f] for f in self.features]
                v_df = [s01[f] - s00[f] for f in self.features]

                raw_b0_list.append(v00)
                raw_dl_list.append(v_dl)
                raw_df_list.append(v_df)
                op_indices.append(op_idx)
                phases.append(p_spec.phase)
                max_levels.append(p_spec.max_level)

        raw_b0 = np.array(raw_b0_list, dtype=np.float64)
        raw_dl = np.array(raw_dl_list, dtype=np.float64)
        raw_df = np.array(raw_df_list, dtype=np.float64)

        # Compute z-score mean & std across all four corners of every phase patch
        corners = np.vstack([raw_b0, raw_b0 + raw_dl, raw_b0 + raw_df, raw_b0 + raw_dl + raw_df])
        self.means = corners.mean(axis=0)
        self.stds = corners.std(axis=0)
        self._safe_stds = np.where(self.stds > 1e-12, self.stds, 1.0)
        self._active_mask = self.stds > 1e-12
        self._scale = np.where(self._active_mask, self.weights / self._safe_stds, 0.0)

        # Weighted standardized patch vectors: shape (M, D)
        self.B0 = (raw_b0 - self.means[None, :]) * self._scale[None, :]
        self.DL = raw_dl * self._scale[None, :]
        self.DF = raw_df * self._scale[None, :]

        # Precompute query-invariant Gram terms for O(1) projection overhead
        self._A11 = np.einsum("ij,ij->i", self.DL, self.DL)
        self._A22 = np.einsum("ij,ij->i", self.DF, self.DF)
        self._A12 = np.einsum("ij,ij->i", self.DL, self.DF)

        self.patch_op_idx = np.array(op_indices, dtype=np.int32)
        self.patch_phase = np.array(phases, dtype=np.int32)
        self.patch_max_level = np.array(max_levels, dtype=np.int32)

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path = ARTIFACTS_DIR) -> SurfaceEngine:
        bundle, _ = load_artifacts(artifacts_dir)
        return cls(bundle.operators)

    def resolve_operator(self, query: str) -> tuple[int, OperatorStats]:
        q = query.strip()
        if not q:
            raise OperatorLookupError("Operator query cannot be empty.")
        if q in self._id_to_index:
            idx = self._id_to_index[q]
            return idx, self.operators[idx]

        q_lower = q.lower()
        exact = [
            (idx, op)
            for idx, op in enumerate(self.operators)
            if op.name.lower() == q_lower or op.appellation.lower() == q_lower
        ]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            cands = [op for _, op in exact]
            raise OperatorLookupError(
                f"Multiple operators match '{query}': "
                + ", ".join(f"{o.name} ({o.char_id})" for o in cands),
                candidates=cands,
            )

        partial = [
            (idx, op)
            for idx, op in enumerate(self.operators)
            if q_lower in op.char_id.lower()
            or q_lower in op.name.lower()
            or q_lower in op.appellation.lower()
        ]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            cands = [op for _, op in partial[:10]]
            raise OperatorLookupError(
                f"Ambiguous query '{query}': "
                + ", ".join(f"{o.name} ({o.char_id})" for o in cands),
                candidates=cands,
            )
        raise OperatorLookupError(f"Operator not found: '{query}'")

    def _vector_from_stats(self, stats: dict[str, float]) -> np.ndarray:
        raw = np.array([stats[f] for f in self.features], dtype=np.float64)
        return (raw - self.means) * self._scale

    def _make_state_point(
        self, op: OperatorStats, phase: int, level: int, trust: int
    ) -> OperatorStatePoint:
        spec = op.get_phase_spec(phase)
        lvl = max(1, min(spec.max_level, int(level)))
        tr = max(0, min(100, int(trust)))
        return OperatorStatePoint(
            operator=op,
            phase=phase,
            level=lvl,
            trust=tr,
            stats=op.stats_at(phase, lvl, tr),
        )

    def _build_match(
        self,
        src_pt: OperatorStatePoint,
        dst_pt: OperatorStatePoint,
        continuous_dist: float,
    ) -> SurfaceMatch:
        v_src = self._vector_from_stats(src_pt.stats)
        v_dst = self._vector_from_stats(dst_pt.stats)
        int_dist = float(np.linalg.norm(v_src - v_dst))
        diffs = {
            f: (src_pt.stats[f], dst_pt.stats[f], round(dst_pt.stats[f] - src_pt.stats[f], 2))
            for f in self.features
        }
        return SurfaceMatch(
            source=src_pt,
            target=dst_pt,
            distance=int_dist,
            closeness=_to_closeness(int_dist),
            continuous_distance=float(continuous_dist),
            stat_diffs=diffs,
        )

    def _candidate_patch_mask(
        self,
        src_idx: int,
        src_op: OperatorStats,
        *,
        target_phase: int | None,
        profession: str | None,
        rarity: int | None,
        same_profession: bool,
        exclude_same_profession: bool,
    ) -> np.ndarray:
        mask = self.patch_op_idx != src_idx
        if target_phase is not None:
            mask &= self.patch_phase == target_phase

        prof_upper = profession.upper() if profession else None
        if prof_upper or rarity is not None or same_profession or exclude_same_profession:
            allowed_ops = np.zeros(len(self.operators), dtype=bool)
            for idx, op in enumerate(self.operators):
                if idx == src_idx:
                    continue
                if prof_upper and op.profession != prof_upper:
                    continue
                if rarity is not None and op.rarity != rarity:
                    continue
                if same_profession and op.profession != src_op.profession:
                    continue
                if exclude_same_profession and op.profession == src_op.profession:
                    continue
                allowed_ops[idx] = True
            mask &= allowed_ops[self.patch_op_idx]
        return mask

    # ------------------------------------------------------------------ Advanced Mode: Point vs Surface
    def match_point_to_surfaces(
        self,
        query: str,
        *,
        phase: int,
        level: int,
        trust: int,
        top_k: int = 10,
        target_phase: int | None = None,
        profession: str | None = None,
        rarity: int | None = None,
        same_profession: bool = False,
        exclude_same_profession: bool = False,
    ) -> tuple[OperatorStatePoint, list[SurfaceMatch]]:
        """Advanced mode: project a fixed `(phase, level, trust)` point onto all candidate surfaces."""
        src_idx, src_op = self.resolve_operator(query)
        src_pt = self._make_state_point(src_op, phase, level, trust)
        q_vec = self._vector_from_stats(src_pt.stats)

        mask = self._candidate_patch_mask(
            src_idx,
            src_op,
            target_phase=target_phase,
            profession=profession,
            rarity=rarity,
            same_profession=same_profession,
            exclude_same_profession=exclude_same_profession,
        )
        cand_indices = np.flatnonzero(mask)
        if cand_indices.size == 0:
            return src_pt, []

        best_t, best_u, best_dist = _project_point_to_patches_exact(
            q_vec,
            self.B0[cand_indices],
            self.DL[cand_indices],
            self.DF[cand_indices],
            a11=self._A11[cand_indices],
            a22=self._A22[cand_indices],
            a12=self._A12[cand_indices],
        )

        # Keep the single closest promotion phase per candidate operator
        best_per_op: dict[int, tuple[float, int, float, float]] = {}
        for pos, patch_idx in enumerate(cand_indices):
            op_idx = int(self.patch_op_idx[patch_idx])
            dist = float(best_dist[pos])
            prev = best_per_op.get(op_idx)
            if prev is None or dist < prev[0]:
                best_per_op[op_idx] = (dist, int(patch_idx), float(best_t[pos]), float(best_u[pos]))

        ranked = sorted(best_per_op.items(), key=lambda kv: kv[1][0])[:top_k]
        matches: list[SurfaceMatch] = []
        for op_idx, (cont_dist, patch_idx, t_val, u_val) in ranked:
            dst_op = self.operators[op_idx]
            dst_phase = int(self.patch_phase[patch_idx])
            dst_max_lvl = int(self.patch_max_level[patch_idx])
            dst_lvl = int(round(1.0 + t_val * (dst_max_lvl - 1)))
            dst_trust = int(round(u_val * 100.0))
            dst_pt = self._make_state_point(dst_op, dst_phase, dst_lvl, dst_trust)
            matches.append(self._build_match(src_pt, dst_pt, cont_dist))

        matches.sort(key=lambda m: m.distance)
        return src_pt, matches

    # ------------------------------------------------------------------ Normal Mode: Surface vs Surface
    def find_closest_surfaces(
        self,
        query: str,
        *,
        top_k: int = 10,
        source_phase: int | None = None,
        target_phase: int | None = None,
        profession: str | None = None,
        rarity: int | None = None,
        same_profession: bool = False,
        exclude_same_profession: bool = False,
    ) -> tuple[OperatorStats, list[SurfaceMatch]]:
        """Normal mode: find minimum distance between source's E0..E2 surfaces and all candidates."""
        src_idx, src_op = self.resolve_operator(query)

        src_mask = self.patch_op_idx == src_idx
        if source_phase is not None:
            src_mask &= self.patch_phase == source_phase
        src_patch_indices = np.flatnonzero(src_mask)
        if src_patch_indices.size == 0:
            raise ValueError(
                f"{src_op.name} ({src_op.char_id}) does not have phase E{source_phase}."
            )

        dst_mask = self._candidate_patch_mask(
            src_idx,
            src_op,
            target_phase=target_phase,
            profession=profession,
            rarity=rarity,
            same_profession=same_profession,
            exclude_same_profession=exclude_same_profession,
        )
        dst_patch_indices = np.flatnonzero(dst_mask)
        if dst_patch_indices.size == 0:
            return src_op, []

        # Build Cartesian product of (src_patches x dst_patches) in one vectorized batch
        n_src = src_patch_indices.size
        n_dst = dst_patch_indices.size
        pair_src = np.repeat(src_patch_indices, n_dst)
        pair_dst = np.tile(dst_patch_indices, n_src)

        ta, ua, tb, ub, dists = _closest_patch_pairs_pcd(
            self.B0[pair_src],
            self.DL[pair_src],
            self.DF[pair_src],
            self.B0[pair_dst],
            self.DL[pair_dst],
            self.DF[pair_dst],
        )

        # Keep the closest (phase_A, phase_B) pair per candidate operator
        best_per_op: dict[int, tuple[float, int, int, float, float, float, float]] = {}
        for k in range(pair_src.size):
            dst_patch = int(pair_dst[k])
            op_idx = int(self.patch_op_idx[dst_patch])
            d = float(dists[k])
            prev = best_per_op.get(op_idx)
            if prev is None or d < prev[0]:
                best_per_op[op_idx] = (
                    d,
                    int(pair_src[k]),
                    dst_patch,
                    float(ta[k]),
                    float(ua[k]),
                    float(tb[k]),
                    float(ub[k]),
                )

        ranked = sorted(best_per_op.items(), key=lambda kv: kv[1][0])[:top_k]
        matches: list[SurfaceMatch] = []
        for op_idx, (cont_dist, sp_idx, dp_idx, ta_v, ua_v, tb_v, ub_v) in ranked:
            src_phase = int(self.patch_phase[sp_idx])
            src_max_lvl = int(self.patch_max_level[sp_idx])
            src_lvl = int(round(1.0 + ta_v * (src_max_lvl - 1)))
            src_trust = int(round(ua_v * 100.0))
            src_pt = self._make_state_point(src_op, src_phase, src_lvl, src_trust)

            dst_op = self.operators[op_idx]
            dst_phase = int(self.patch_phase[dp_idx])
            dst_max_lvl = int(self.patch_max_level[dp_idx])
            dst_lvl = int(round(1.0 + tb_v * (dst_max_lvl - 1)))
            dst_trust = int(round(ub_v * 100.0))
            dst_pt = self._make_state_point(dst_op, dst_phase, dst_lvl, dst_trust)

            matches.append(self._build_match(src_pt, dst_pt, cont_dist))

        matches.sort(key=lambda m: m.distance)
        return src_op, matches
