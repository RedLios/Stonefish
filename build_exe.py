"""Build standalone Stonefish.exe using PyInstaller.

Usage:
    python build_exe.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_SEP = ";" if os.name == "nt" else ":"


def main() -> int:
    lock_file = ROOT / "gamedata.lock.json"
    artifacts_dir = ROOT / "artifacts"

    if not lock_file.exists() or not (artifacts_dir / "vectors.npz").exists():
        print(
            "Error: gamedata.lock.json or artifacts/vectors.npz missing. "
            "Run `python -m src.main build --sync` first.",
            file=sys.stderr,
        )
        return 1

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        "Stonefish",
        "--paths",
        str(ROOT),
        "--add-data",
        f"{lock_file}{DATA_SEP}.",
        "--add-data",
        f"{artifacts_dir}{DATA_SEP}artifacts",
        "--collect-submodules",
        "pydantic",
        "--collect-data",
        "certifi",
        "--hidden-import",
        "certifi",
        str(ROOT / "src" / "app_entry.py"),
    ]

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    sys.exit(main())
