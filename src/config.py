"""Central configuration, tactical stat groups, and filesystem paths for Stonefish."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _resolve_project_root() -> Path:
    if _is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resolve_bundled_root() -> Path:
    if _is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return _resolve_project_root()


PROJECT_ROOT = _resolve_project_root()
BUNDLED_ROOT = _resolve_bundled_root()

LOCK_FILE = PROJECT_ROOT / "gamedata.lock.json"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

OPERATORS_ARTIFACT = ARTIFACTS_DIR / "operators.json"
VECTORS_ARTIFACT = ARTIFACTS_DIR / "vectors.npz"
METADATA_ARTIFACT = ARTIFACTS_DIR / "metadata.json"


def ensure_runtime_files() -> None:
    """When running as a frozen .exe, seed lockfile & artifacts next to the executable if absent."""
    if not _is_frozen() or BUNDLED_ROOT == PROJECT_ROOT:
        return

    bundled_lock = BUNDLED_ROOT / "gamedata.lock.json"
    if not LOCK_FILE.exists() and bundled_lock.exists():
        shutil.copy2(bundled_lock, LOCK_FILE)

    bundled_artifacts = BUNDLED_ROOT / "artifacts"
    if bundled_artifacts.exists():
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        for name in (
            OPERATORS_ARTIFACT.name,
            VECTORS_ARTIFACT.name,
            METADATA_ARTIFACT.name,
        ):
            src = bundled_artifacts / name
            dst = ARTIFACTS_DIR / name
            if not dst.exists() and src.exists():
                shutil.copy2(src, dst)

SUPPORTED_SERVERS = ("kr", "cn", "en", "jp", "tw")

DEFAULT_EXCEL_TABLES = (
    "character_table.json",
    "range_table.json",
    "skill_table.json",
    "uniequip_table.json",
    "battle_equip_table.json",
)

# Right-skewed or outlier-heavy stats transformed via log1p(x) prior to z-score scaling.
LOG_TRANSFORM_FEATURES: tuple[str, ...] = (
    "effective_hp",
    "effective_atk",
    "effective_def",
    "dps_raw",
    "respawn_time",
    "kit.avg_sp_cost",
    "kit.min_sp_cost",
    "kit.max_duration",
    "kit.skill_range_expansion",
)

# Tactical stat & kit groups with within-group feature weights.
# Each group is L2-normalized independently before cross-group combination so
# differences in feature count per group never distort overall similarity.
STAT_GROUPS: dict[str, dict[str, float]] = {
    "offense": {
        "effective_atk": 1.2,
        "base_attack_time": 1.0,
        "dps_raw": 1.1,
        "range_tiles": 1.0,
        "range_max_forward": 0.8,
    },
    "survivability": {
        "effective_hp": 1.2,
        "effective_def": 1.1,
        "effective_magic_resistance": 1.0,
        "block_cnt": 1.1,
    },
    "utility": {
        "cost": 1.1,
        "respawn_time": 1.0,
        "is_ranged": 1.3,
        "rarity": 0.6,
    },
    "kit": {
        # Skill cycle & burst structure
        "kit.avg_sp_cost": 0.8,
        "kit.min_sp_cost": 0.6,
        "kit.max_init_sp_ratio": 0.9,
        "kit.max_duration": 0.7,
        "kit.skill_range_expansion": 1.0,
        "kit.max_atk_multiplier": 1.0,
        "kit.max_target_count": 1.0,
        "kit.has_manual_skill": 0.5,
        "kit.has_auto_skill": 0.5,
        "kit.has_passive_skill": 0.7,
        "kit.has_infinite_skill": 1.1,
        "kit.has_ammo_skill": 1.0,
        "kit.has_multi_charge": 0.8,
        "kit.has_attack_sp": 0.9,
        "kit.has_defensive_sp": 0.9,
        # Tactical capabilities
        "kit.cap_arts_damage": 1.2,
        "kit.cap_true_damage": 1.2,
        "kit.cap_elemental": 1.3,
        "kit.cap_healing": 1.3,
        "kit.cap_aoe": 1.1,
        "kit.cap_crowd_control": 1.2,
        "kit.cap_slow": 1.0,
        "kit.cap_debuff": 1.1,
        "kit.cap_buff_support": 1.1,
        "kit.cap_dp_gen": 1.3,
        "kit.cap_fast_redeploy": 1.2,
        "kit.cap_shift": 1.3,
        "kit.cap_summon": 1.3,
        "kit.cap_stealth_reveal": 1.0,
        "kit.cap_survivability_kit": 1.0,
        "kit.module_count": 0.5,
    },
}

PURE_STAT_GROUP_NAMES: tuple[str, ...] = ("offense", "survivability", "utility")
NUMERIC_GROUP_NAMES: tuple[str, ...] = tuple(STAT_GROUPS.keys())
ALL_GROUP_NAMES: tuple[str, ...] = (*NUMERIC_GROUP_NAMES, "role")

# Cross-group weights used when combining unit-normalized sub-vectors.
# Combined cosine similarity equals the exact weighted average of group similarities.
DEFAULT_GROUP_WEIGHTS: dict[str, float] = {
    "offense": 1.0,
    "survivability": 1.0,
    "utility": 0.8,
    "kit": 1.1,
    "role": 0.8,
}

# Within the categorical 'role' group: relative weight of profession vs sub-profession.
DEFAULT_PROFESSION_WEIGHT: float = 1.0
DEFAULT_SUBPROFESSION_WEIGHT: float = 0.75

# Flattened default feature weights for convenience / backward reference.
DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    feat: weight
    for group_feats in STAT_GROUPS.values()
    for feat, weight in group_feats.items()
}

# Linear combat/deployment stat weights used for E0/E1/E2 surface distance calculations.
# Rarity is intentionally omitted so lower-level high-rarity operators can match
# higher-level lower-rarity operators purely on in-game stats.
SURFACE_FEATURE_WEIGHTS: dict[str, float] = {
    "hp": 1.2,
    "atk": 1.3,
    "defense": 1.1,
    "magic_resistance": 1.0,
    "dps_raw": 1.1,
    "cost": 0.9,
    "block_cnt": 1.1,
    "base_attack_time": 1.0,
    "respawn_time": 0.7,
    "range_tiles": 1.0,
    "range_max_forward": 0.8,
    "is_ranged": 1.5,
}

SCHEMA_VERSION = "3.0.0"
