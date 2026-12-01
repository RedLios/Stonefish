"""Cosine similarity search and per-group tactical stat comparison for Arknights operators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from src.config import ARTIFACTS_DIR
from src.models import OperatorStats
from src.vectorizer import VectorBundle, load_artifacts

VectorMode = Literal["full", "stats", "offense", "survivability", "utility", "kit", "custom"]
VALID_VECTOR_MODES: tuple[VectorMode, ...] = (
    "full",
    "stats",
    "offense",
    "survivability",
    "utility",
    "kit",
    "custom",
)


@dataclass(frozen=True)
class SimilarityMatch:
    operator: OperatorStats
    cosine_similarity: float
    euclidean_distance: float
    group_similarities: dict[str, float]


@dataclass(frozen=True)
class PairwiseComparison:
    source: OperatorStats
    target: OperatorStats
    cosine_similarity_full: float
    cosine_similarity_stats: float
    group_similarities: dict[str, float]
    stat_diffs_by_group: dict[str, dict[str, tuple[float, float, float]]]


class OperatorLookupError(LookupError):
    """Raised when an operator query cannot be uniquely resolved."""

    def __init__(self, message: str, candidates: list[OperatorStats] | None = None):
        super().__init__(message)
        self.candidates = candidates or []


class SimilarityEngine:
    """Query similar operators and compare tactical sub-vectors using prebuilt artifacts."""

    def __init__(self, bundle: VectorBundle):
        self.bundle = bundle
        self._id_to_index: dict[str, int] = {
            cid: idx for idx, cid in enumerate(bundle.char_ids)
        }

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path = ARTIFACTS_DIR) -> SimilarityEngine:
        bundle, _ = load_artifacts(artifacts_dir)
        return cls(bundle)

    def resolve_operator(self, query: str) -> tuple[int, OperatorStats]:
        """Resolve an operator by char_id, exact name, appellation, or unique substring."""
        q = query.strip()
        if not q:
            raise OperatorLookupError("Operator query cannot be empty.")

        if q in self._id_to_index:
            idx = self._id_to_index[q]
            return idx, self.bundle.operators[idx]

        q_lower = q.lower()

        exact_matches = [
            (idx, op)
            for idx, op in enumerate(self.bundle.operators)
            if op.name.lower() == q_lower or op.appellation.lower() == q_lower
        ]
        if len(exact_matches) == 1:
            return exact_matches[0]
        if len(exact_matches) > 1:
            candidates = [op for _, op in exact_matches]
            choices = ", ".join(
                f"{op.name} [{op.profession}] ({op.char_id})" for op in candidates
            )
            raise OperatorLookupError(
                f"Multiple operators match '{query}': {choices}. Specify char_id instead.",
                candidates=candidates,
            )

        partial_matches = [
            (idx, op)
            for idx, op in enumerate(self.bundle.operators)
            if q_lower in op.char_id.lower()
            or q_lower in op.name.lower()
            or q_lower in op.appellation.lower()
        ]
        if len(partial_matches) == 1:
            return partial_matches[0]
        if len(partial_matches) > 1:
            candidates = [op for _, op in partial_matches[:10]]
            choices = ", ".join(
                f"{op.name} ({op.appellation}, {op.char_id})" for op in candidates
            )
            raise OperatorLookupError(
                f"Ambiguous query '{query}' ({len(partial_matches)} matches): {choices}",
                candidates=candidates,
            )

        raise OperatorLookupError(f"Operator not found: '{query}'")

    def _matrix_for_mode(
        self,
        mode: VectorMode,
        custom_weights: dict[str, float] | None = None,
    ) -> np.ndarray:
        if mode == "custom":
            if not custom_weights:
                return self.bundle.vectors_full
            blocks: list[np.ndarray] = []
            for g_name, g_mat in self.bundle.group_vectors.items():
                w = float(custom_weights.get(g_name, 0.0))
                if w > 0.0:
                    blocks.append(g_mat * np.sqrt(w))
            if not blocks:
                return self.bundle.vectors_full
            combined = np.hstack(blocks)
            norms = np.linalg.norm(combined, axis=1, keepdims=True)
            safe_norms = np.where(norms > 1e-12, norms, 1.0)
            return np.where(norms > 1e-12, combined / safe_norms, 0.0)
        if mode == "full":
            return self.bundle.vectors_full
        if mode == "stats":
            return self.bundle.vectors_stats_only
        if mode in self.bundle.group_vectors:
            return self.bundle.group_vectors[mode]
        raise ValueError(
            f"Invalid mode '{mode}'. Choose from: {', '.join(VALID_VECTOR_MODES)}."
        )

    def _group_similarities_between(self, idx_a: int, idx_b: int) -> dict[str, float]:
        sims: dict[str, float] = {}
        for g_name, mat in self.bundle.group_vectors.items():
            sims[g_name] = float(np.clip(np.dot(mat[idx_a], mat[idx_b]), -1.0, 1.0))
        return sims

    def find_similar(
        self,
        query: str,
        *,
        top_k: int = 10,
        mode: VectorMode = "full",
        custom_weights: dict[str, float] | None = None,
        profession: str | None = None,
        rarity: int | None = None,
        same_profession: bool = False,
        exclude_same_profession: bool = False,
    ) -> tuple[OperatorStats, list[SimilarityMatch]]:
        """Return the top-K most similar operators along with per-group similarity scores."""
        src_idx, src_op = self.resolve_operator(query)

        # Compute per-group cosine vectors once (4 tiny dot products)
        group_cosines: dict[str, np.ndarray] = {
            g_name: mat @ mat[src_idx]
            for g_name, mat in self.bundle.group_vectors.items()
        }

        if mode == "custom" and custom_weights:
            total_w = 0.0
            cosines = np.zeros(len(self.bundle.operators), dtype=np.float64)
            for g_name, g_cos in group_cosines.items():
                w = float(custom_weights.get(g_name, 0.0))
                if w > 0.0:
                    cosines += w * g_cos
                    total_w += w
            if total_w > 0.0:
                cosines /= total_w
            else:
                cosines = self.bundle.vectors_full @ self.bundle.vectors_full[src_idx]
            # For unit vectors, ||a - b|| = sqrt(2 - 2 * cos(a, b))
            distances = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.clip(cosines, -1.0, 1.0)))
        else:
            matrix = self._matrix_for_mode(mode, custom_weights=custom_weights)
            cosines = matrix @ matrix[src_idx]
            distances = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.clip(cosines, -1.0, 1.0)))

        order = np.argsort(-cosines)
        matches: list[SimilarityMatch] = []
        prof_upper = profession.upper() if profession else None

        for idx in order:
            idx_int = int(idx)
            if idx_int == src_idx:
                continue
            cand = self.bundle.operators[idx_int]
            if prof_upper and cand.profession != prof_upper:
                continue
            if rarity is not None and cand.rarity != rarity:
                continue
            if same_profession and cand.profession != src_op.profession:
                continue
            if exclude_same_profession and cand.profession == src_op.profession:
                continue

            matches.append(
                SimilarityMatch(
                    operator=cand,
                    cosine_similarity=float(np.clip(cosines[idx_int], -1.0, 1.0)),
                    euclidean_distance=float(distances[idx_int]),
                    group_similarities={
                        g_name: float(np.clip(g_cos[idx_int], -1.0, 1.0))
                        for g_name, g_cos in group_cosines.items()
                    },
                )
            )
            if len(matches) >= top_k:
                break

        return src_op, matches

    def compare(self, query_a: str, query_b: str) -> PairwiseComparison:
        """Compare two operators across full, stat-only, and per-group tactical axes."""
        idx_a, op_a = self.resolve_operator(query_a)
        idx_b, op_b = self.resolve_operator(query_b)

        cos_full = float(
            np.clip(
                np.dot(self.bundle.vectors_full[idx_a], self.bundle.vectors_full[idx_b]),
                -1.0,
                1.0,
            )
        )
        cos_stats = float(
            np.clip(
                np.dot(
                    self.bundle.vectors_stats_only[idx_a],
                    self.bundle.vectors_stats_only[idx_b],
                ),
                -1.0,
                1.0,
            )
        )
        group_sims = self._group_similarities_between(idx_a, idx_b)

        stat_diffs_by_group: dict[str, dict[str, tuple[float, float, float]]] = {}
        for g_name, feats in self.bundle.stat_groups.items():
            diffs: dict[str, tuple[float, float, float]] = {}
            for feat in feats:
                val_a = op_a.get_feature_value(feat)
                val_b = op_b.get_feature_value(feat)
                diffs[feat] = (val_a, val_b, round(val_b - val_a, 4))
            stat_diffs_by_group[g_name] = diffs

        return PairwiseComparison(
            source=op_a,
            target=op_b,
            cosine_similarity_full=cos_full,
            cosine_similarity_stats=cos_stats,
            group_similarities=group_sims,
            stat_diffs_by_group=stat_diffs_by_group,
        )
