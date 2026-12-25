"""Smoke tests for the Sim-to-Real calibration audit harness."""

from __future__ import annotations

import json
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


def _ledger_records(tmp_path: Path) -> Path:
    from src.core.operator_names import OperatorNameIndex, TokenTrapNameIndex
    from src.ml.copilot import parse_copilot_full
    from src.sim.stage import StageRepository

    doc = {
        "stage_name": "1-7",
        "opers": [{"name": "令", "skill": 3, "skill_usage": 1}],
        "actions": [{"type": "Deploy", "name": "令", "location": [1, 2], "direction": "Right"}],
    }
    rec = parse_copilot_full(
        doc,
        names=OperatorNameIndex.load(),
        token_index=TokenTrapNameIndex.load(),
        char_to_token_ids={},
        stage_repo=StageRepository(),
    ).to_dict()
    rows = [
        {**rec, "record_id": "ok"},
        {**rec, "record_id": "unknown_char", "squad": [{"char_id": "char_999_nobody", "skill_slot": 1}]},
        {**rec, "record_id": "no_deploy", "actions": [{"kind": "skill", "unit_id": rec["squad"][0]["char_id"]}]},
        # row 0 of 1-7 is tile_forbidden; the kernel accepts it (#9), so the ledger has to flag it
        {**rec, "record_id": "forbidden", "actions": [{**rec["actions"][0], "row": 0, "col": 0}]},
    ]
    p = tmp_path / "records.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


@pytest.mark.parametrize("use_native", [True, False])
def test_outcome_ledger_accounts_for_every_record(tmp_path: Path, use_native: bool) -> None:
    from src.sim.sim_to_real_audit import REPLAY_CLASSES

    if use_native and not is_native_sim_available():
        pytest.skip("Requires compiled Rust stonefish_sim")
    out = tmp_path / "ledger.jsonl"
    rep = run_sim_to_real_audit(_ledger_records(tmp_path), max_per_stage=0, use_native=use_native, outcomes_path=out)

    rows = {r["record_id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    assert set(rows) == {"ok", "unknown_char", "no_deploy", "forbidden"}
    assert all(r["replay_class"] in REPLAY_CLASSES for r in rows.values())
    assert rows["unknown_char"]["replay_class"] == "invalid_input"
    assert rows["no_deploy"]["replay_class"] == "invalid_input"
    assert sum(rep["replay_classes"].values()) == 4
    if use_native:
        assert rows["ok"]["engine"] == "rust"
        assert rows["ok"]["replay_class"] != "native_incompatible"
        assert rows["ok"]["has_invalid_tile"] is False
        assert rows["forbidden"]["has_invalid_tile"] is True
    else:
        # full-action timelines only run on the native kernel; they must be reported, not dropped
        assert rows["ok"]["engine"] == "python"
        assert rows["ok"]["replay_class"] == "native_incompatible"
