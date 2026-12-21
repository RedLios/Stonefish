"""Smoke tests for the Sim-to-Real calibration audit harness."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.sim.native_bridge import is_native_sim_available
from src.sim.sim_to_real_audit import format_report_summary, run_sim_to_real_audit


_ZOOT_PATH = Path("records/contributors/zoot_plus.jsonl")


@pytest.mark.skipif(
    not _ZOOT_PATH.exists() or not is_native_sim_available(),
    reason="Requires local zoot_plus.jsonl cache and compiled Rust stonefish_sim",
)
def test_sim_to_real_audit_small_batch() -> None:
    rep = run_sim_to_real_audit(
        _ZOOT_PATH,
        dt=0.20,
        max_records=30,
        max_per_stage=5,
        include_annihilation=False,
        use_native=True,
    )
    assert rep["engine"] == "rust_stonefish_sim"
    assert rep["overall"]["count"] > 0
    assert 0.0 <= rep["overall"]["clear_recall"] <= 1.0
    summary = format_report_summary(rep)
    assert "Stonefish Sim-to-Real Audit" in summary
