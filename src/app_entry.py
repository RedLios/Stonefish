"""Top-level entry point for packaging Stonefish GUI into a standalone Windows .exe."""

from __future__ import annotations

import sys

from src.gui import launch_gui


def main() -> int:
    smoke_test = "--smoke-test" in sys.argv
    qt_argv = [arg for arg in sys.argv if arg != "--smoke-test"]
    return launch_gui(qt_argv, smoke_test=smoke_test)


if __name__ == "__main__":
    sys.exit(main())
