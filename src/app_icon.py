"""Shared application icon loader for the Stonefish PyQt5 apps."""
from __future__ import annotations

import sys
from pathlib import Path

from PyQt5.QtGui import QIcon

ICON_DIR = Path(__file__).resolve().parent.parent / "icon"
APP_USER_MODEL_ID = "RedLios.Stonefish"


def load_app_icon() -> QIcon:
    for name in ("StonefishIcon.ico", "StonefishIcon.svg", "StonefishIcon.png"):
        path = ICON_DIR / name
        if path.exists():
            icon = QIcon(str(path))
            if not icon.isNull():
                return icon
    return QIcon()


def set_windows_app_id() -> None:
    """Make the Windows taskbar show our icon instead of python(w).exe's."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:
        pass
