from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_core_modules_import_without_pyqt5():
    code = (
        "import sys\n"
        "sys.modules['PyQt5'] = None\n"
        "import src.active_learner, src.danger_zone, src.battle_sim, "
        "src.squad_transformer, src.recommender, src.roguelike, src.roguelike_copilot, "
        "src.action_plan, src.experiment_mutator, src.battle_vision, src.synergy_transformer, "
        "src.api_server, src.main\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


def test_gui_renderer_reexports_geometry_helpers():
    pytest.importorskip("PyQt5")
    import src.geometry as geometry
    import src.gui_map_renderer as renderer

    assert renderer.route_passes_cell is geometry.route_passes_cell
    assert renderer.DIR_VECTORS is geometry.DIR_VECTORS
