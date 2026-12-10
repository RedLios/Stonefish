"""Optional emulator autoplay addon for Stonefish.

This package is intentionally isolated outside `src/` so Safe distributions of Stonefish
can omit `addons/autoplay/` completely and ship with zero game-input code.
"""

from __future__ import annotations

from addons.autoplay.auto_player import (
    AUTO_SELFPLAY_CONTRIBUTOR_ID,
    AUTO_SELFPLAY_CONTRIBUTOR_NAME,
    AutoPlayBatchSummary,
    AutoPlayBudget,
    AutoPlayer,
    BattleExecutionOutcome,
)
from addons.autoplay.game_controller import (
    AdbController,
    AdbDeviceInfo,
    AdbHealthReport,
    ArknightsUIAnchors,
    ControllerError,
    DryRunController,
    GameController,
    GestureRecord,
    find_adb_executable,
    list_adb_devices,
    parse_adb_devices_output,
)

__all__ = [
    "AUTO_SELFPLAY_CONTRIBUTOR_ID",
    "AUTO_SELFPLAY_CONTRIBUTOR_NAME",
    "AdbController",
    "AdbDeviceInfo",
    "AdbHealthReport",
    "ArknightsUIAnchors",
    "AutoPlayBatchSummary",
    "AutoPlayBudget",
    "AutoPlayer",
    "BattleExecutionOutcome",
    "ControllerError",
    "DryRunController",
    "GameController",
    "GestureRecord",
    "find_adb_executable",
    "list_adb_devices",
    "parse_adb_devices_output",
]
