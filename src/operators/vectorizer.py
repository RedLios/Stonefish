"""Transform validated OperatorStats into group-normalized tactical sub-vectors and save artifacts.

Pipeline:
    1. Apply log1p scaling to skewed stats (HP, ATK, DEF, DPS, respawn_time).
    2. Z-score standardize every numeric feature across all operators.
    3. Split features into tactical groups (offense, survivability, utility) + role (profession/sub-profession),
       apply within-group weights, and L2-normalize each group independently.
    4. Combine unit-normalized sub-vectors scaled by sqrt(group_weight) and L2-normalize so that
       combined cosine similarity equals the exact weighted average of per-group similarities.

Usage:
    python -m src.operators.vectorizer
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_GROUP_WEIGHTS,
    DEFAULT_PROFESSION_WEIGHT,
    DEFAULT_SUBPROFESSION_WEIGHT,
    LOCK_FILE,
    LOG_TRANSFORM_FEATURES,
    METADATA_ARTIFACT,
    NUMERIC_GROUP_NAMES,
    OPERATORS_ARTIFACT,
    PURE_STAT_GROUP_NAMES,
    SCHEMA_VERSION,
    STAT_GROUPS,
    VECTORS_ARTIFACT,
)
from src.operators.loadout import save_loadout_vectors, vectorize_loadouts
from src.core.models import ArtifactMetadata, OperatorStats
from src.core.parser import parse_operators_from_cache
from src.core.sync import load_lock


@dataclass(frozen=True)
class VectorBundle:
    """In-memory representation of operator records and their group-normalized vector matrices."""

    operators: list[OperatorStats]
    char_ids: list[str]
    stat_groups: dict[str, list[str]]
    log_features: list[str]
    group_weights: dict[str, float]
    numeric_features: list[str]
    categorical_features: list[str]
    # Standardized (z-score) numeric matrix in numeric_features order: shape (N, D_num)
    numeric_z: np.ndarray
    # Independently L2-normalized sub-vectors per group: group_name -> shape (N, D_g)
    group_vectors: dict[str, np.ndarray]
    # Combined L2-normalized full vector (offense + survivability + utility + role)
    vectors_full: np.ndarray
    # Combined L2-normalized stat-only vector (offense + survivability + utility)
    vectors_stats_only: np.ndarray
    # Scaling parameters for numeric features (computed after log1p where applicable)
    feature_means: np.ndarray
    feature_stds: np.ndarray
    numeric_weights: np.ndarray


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = matrix / safe_norms
    return np.where(norms > 1e-12, normalized, 0.0)


def _combine_group_vectors(
    group_vectors: dict[str, np.ndarray],
    group_names: list[str],
    group_weights: dict[str, float],
) -> np.ndarray:
    """Concatenate sqrt(W_g)-scaled unit group vectors and L2-normalize."""
    blocks: list[np.ndarray] = []
    for name in group_names:
        weight = float(group_weights.get(name, 1.0))
        if weight < 0.0:
            raise ValueError(f"Group weight must be non-negative: {name}={weight}")
        blocks.append(group_vectors[name] * np.sqrt(weight))
    combined = np.hstack(blocks)
    return _l2_normalize_rows(combined)


def vectorize_operators(
    operators: list[OperatorStats],
    *,
    stat_groups: dict[str, dict[str, float]] | None = None,
    log_features: tuple[str, ...] | list[str] | None = None,
    group_weights: dict[str, float] | None = None,
    profession_weight: float = DEFAULT_PROFESSION_WEIGHT,
    subprofession_weight: float = DEFAULT_SUBPROFESSION_WEIGHT,
) -> VectorBundle:
    """Standardize stats, normalize each tactical group independently, and build combined vectors."""
    if not operators:
        raise ValueError("Cannot vectorize an empty operator list.")

    groups_cfg = stat_groups or STAT_GROUPS
    log_feat_set = set(LOG_TRANSFORM_FEATURES if log_features is None else log_features)
    g_weights = dict(DEFAULT_GROUP_WEIGHTS)
    if group_weights:
        g_weights.update(group_weights)

    numeric_group_names = list(groups_cfg.keys())
    stat_group_feature_lists: dict[str, list[str]] = {
        g: list(feats.keys()) for g, feats in groups_cfg.items()
    }
    numeric_features = [
        feat for feats in stat_group_feature_lists.values() for feat in feats
    ]
    numeric_weights = np.array(
        [float(groups_cfg[g][feat]) for g in numeric_group_names for feat in groups_cfg[g]],
        dtype=np.float64,
    )

    n_ops = len(operators)
    transformed = np.zeros((n_ops, len(numeric_features)), dtype=np.float64)
    for row_idx, op in enumerate(operators):
        for col_idx, feat_name in enumerate(numeric_features):
            val = op.get_feature_value(feat_name)
            if feat_name in log_feat_set:
                val = float(np.log1p(max(val, 0.0)))
            transformed[row_idx, col_idx] = val

    means = transformed.mean(axis=0)
    stds = transformed.std(axis=0)
    safe_stds = np.where(stds > 1e-12, stds, 1.0)
    numeric_z = (transformed - means) / safe_stds
    numeric_z = np.where(stds > 1e-12, numeric_z, 0.0)
    numeric_weighted = numeric_z * numeric_weights

    # Build independently L2-normalized sub-vectors for each numeric tactical group
    group_vectors: dict[str, np.ndarray] = {}
    col_cursor = 0
    for g_name in numeric_group_names:
        width = len(stat_group_feature_lists[g_name])
        sub_matrix = numeric_weighted[:, col_cursor : col_cursor + width]
        group_vectors[g_name] = _l2_normalize_rows(sub_matrix)
        col_cursor += width

    # Build independently L2-normalized categorical 'role' group (profession + sub-profession)
    professions = sorted({op.profession for op in operators})
    subprofs = sorted({op.sub_profession_id for op in operators})
    prof_idx = {p: i for i, p in enumerate(professions)}
    subprof_idx = {sp: i for i, sp in enumerate(subprofs)}

    cat_features = [f"prof:{p}" for p in professions] + [
        f"subprof:{sp}" for sp in subprofs
    ]
    role_matrix = np.zeros((n_ops, len(cat_features)), dtype=np.float64)
    prof_offset = len(professions)
    for row_idx, op in enumerate(operators):
        role_matrix[row_idx, prof_idx[op.profession]] = profession_weight
        role_matrix[row_idx, prof_offset + subprof_idx[op.sub_profession_id]] = (
            subprofession_weight
        )
    group_vectors["role"] = _l2_normalize_rows(role_matrix)

    pure_stat_groups = [g for g in PURE_STAT_GROUP_NAMES if g in group_vectors]
    if not pure_stat_groups:
        pure_stat_groups = numeric_group_names

    vectors_stats_only = _combine_group_vectors(
        group_vectors, pure_stat_groups, g_weights
    )
    vectors_full = _combine_group_vectors(
        group_vectors, [*numeric_group_names, "role"], g_weights
    )

    used_log_features = [f for f in numeric_features if f in log_feat_set]

    return VectorBundle(
        operators=operators,
        char_ids=[op.char_id for op in operators],
        stat_groups=stat_group_feature_lists,
        log_features=used_log_features,
        group_weights={k: float(g_weights[k]) for k in [*numeric_group_names, "role"]},
        numeric_features=numeric_features,
        categorical_features=cat_features,
        numeric_z=numeric_z,
        group_vectors=group_vectors,
        vectors_full=vectors_full,
        vectors_stats_only=vectors_stats_only,
        feature_means=means,
        feature_stds=stds,
        numeric_weights=numeric_weights,
    )


def save_artifacts(
    bundle: VectorBundle,
    *,
    lock_data: dict,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> ArtifactMetadata:
    """Persist lightweight operators.json, vectors.npz (with per-group sub-vectors), and metadata.json."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    operators_path = artifacts_dir / OPERATORS_ARTIFACT.name
    vectors_path = artifacts_dir / VECTORS_ARTIFACT.name
    metadata_path = artifacts_dir / METADATA_ARTIFACT.name

    operators_payload = [op.model_dump(mode="json") for op in bundle.operators]
    operators_path.write_text(
        json.dumps(operators_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    npz_payload: dict[str, np.ndarray] = {
        "char_ids": np.array(bundle.char_ids, dtype=str),
        "numeric_features": np.array(bundle.numeric_features, dtype=str),
        "categorical_features": np.array(bundle.categorical_features, dtype=str),
        "numeric_z": bundle.numeric_z.astype(np.float32),
        "vectors_full": bundle.vectors_full.astype(np.float32),
        "vectors_stats_only": bundle.vectors_stats_only.astype(np.float32),
        "feature_means": bundle.feature_means.astype(np.float64),
        "feature_stds": bundle.feature_stds.astype(np.float64),
        "numeric_weights": bundle.numeric_weights.astype(np.float64),
    }
    for g_name, g_mat in bundle.group_vectors.items():
        npz_payload[f"group_{g_name}"] = g_mat.astype(np.float32)

    np.savez_compressed(vectors_path, **npz_payload)

    loadout_bundle = vectorize_loadouts(bundle.operators)
    save_loadout_vectors(loadout_bundle, artifacts_dir=artifacts_dir)

    metadata = ArtifactMetadata(
        schema_version=SCHEMA_VERSION,
        repo=lock_data["repo"],
        branch=lock_data.get("branch", "master"),
        server=lock_data.get("server", "kr"),
        commit_sha=lock_data["commit_sha"],
        committed_at=lock_data.get("committed_at", ""),
        operator_count=len(bundle.operators),
        loadout_count=len(loadout_bundle.loadouts),
        stat_groups=bundle.stat_groups,
        log_features=bundle.log_features,
        group_weights=bundle.group_weights,
        numeric_features=bundle.numeric_features,
        categorical_features=bundle.categorical_features,
        total_dimensions=int(bundle.vectors_full.shape[1]),
    )
    metadata_path.write_text(
        metadata.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def load_artifacts(
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> tuple[VectorBundle, ArtifactMetadata]:
    """Load preprocessed operator records, group sub-vectors, and metadata from artifacts/."""
    operators_path = artifacts_dir / OPERATORS_ARTIFACT.name
    vectors_path = artifacts_dir / VECTORS_ARTIFACT.name
    metadata_path = artifacts_dir / METADATA_ARTIFACT.name

    for path in (operators_path, vectors_path, metadata_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Artifact not found: {path}. Run `python -m src.operators.vectorizer` first."
            )

    raw_ops = json.loads(operators_path.read_text(encoding="utf-8"))
    operators = [OperatorStats.model_validate(item) for item in raw_ops]
    metadata = ArtifactMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )

    group_keys = [*metadata.stat_groups.keys(), "role"]
    with np.load(vectors_path, allow_pickle=False) as data:
        group_vectors = {
            g_name: data[f"group_{g_name}"].astype(np.float64) for g_name in group_keys
        }
        bundle = VectorBundle(
            operators=operators,
            char_ids=data["char_ids"].tolist(),
            stat_groups=metadata.stat_groups,
            log_features=metadata.log_features,
            group_weights=metadata.group_weights,
            numeric_features=data["numeric_features"].tolist(),
            categorical_features=data["categorical_features"].tolist(),
            numeric_z=data["numeric_z"].astype(np.float64),
            group_vectors=group_vectors,
            vectors_full=data["vectors_full"].astype(np.float64),
            vectors_stats_only=data["vectors_stats_only"].astype(np.float64),
            feature_means=data["feature_means"].astype(np.float64),
            feature_stds=data["feature_stds"].astype(np.float64),
            numeric_weights=data["numeric_weights"].astype(np.float64),
        )

    return bundle, metadata


def build_artifacts(
    *,
    data_dir: Path = DATA_DIR,
    lock_path: Path = LOCK_FILE,
    artifacts_dir: Path = ARTIFACTS_DIR,
    server: str | None = None,
) -> tuple[VectorBundle, ArtifactMetadata]:
    """End-to-end build: parse local cache -> group-vectorize -> persist artifacts."""
    lock_data = dict(load_lock(lock_path))
    if server:
        lock_data["server"] = server.strip().lower()
    operators = parse_operators_from_cache(
        data_dir=data_dir, lock_path=lock_path, server=server
    )
    bundle = vectorize_operators(operators)
    metadata = save_artifacts(bundle, lock_data=lock_data, artifacts_dir=artifacts_dir)
    return bundle, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse synced gamedata and build group-normalized operator vector artifacts."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Output directory for preprocessed artifacts (default: artifacts/).",
    )
    args = parser.parse_args(argv)
    _, metadata = build_artifacts(artifacts_dir=args.artifacts_dir)
    group_dims = ", ".join(
        f"{g}={len(feats)}" for g, feats in metadata.stat_groups.items()
    )
    print(
        f"[BUILT] server={metadata.server} commit={metadata.commit_sha[:10]} "
        f"operators={metadata.operator_count} dims={metadata.total_dimensions} "
        f"({group_dims}, role={len(metadata.categorical_features)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
