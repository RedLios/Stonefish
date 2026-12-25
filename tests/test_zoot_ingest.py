from __future__ import annotations

import json
from pathlib import Path

from src.ml.zoot_ingest import assign_split, ingest_zoot_store, split_group

_VALID = {
    "stage_name": "1-7",
    "minimum_required": "v4.0.0",
    "doc": {"title": "1-7 test"},
    "version": 3,
    "opers": [{"name": "令", "skill": 3, "requirements": {"elite": 1}}, {"name": "没有这个干员", "skill": 1}],
    "actions": [{"type": "Deploy", "name": "令", "location": [1, 2], "direction": "Right"}],
}


def _write(p: Path, data: object | str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_split_is_stage_disjoint_and_folds_tough_into_main():
    assert split_group("tough_10-01") == "main_10-01"
    assert assign_split("tough_10-01") == assign_split("main_10-01")
    assert {assign_split(f"main_{i:02d}-01") for i in range(60)} == {"train", "val", "test"}


def test_ingest_keeps_provenance_and_records_every_exclusion(tmp_path: Path):
    store = tmp_path / "store"
    _write(store / "主题曲" / "1-7" / "101.json", _VALID)
    _write(store / "主题曲" / "1-7" / "102.json", _VALID)  # byte-identical copy
    _write(store / "主题曲" / "1-7" / "103.json", "{not json")
    _write(store / "主题曲" / "1-7b" / "101.json", {**_VALID, "doc": {"title": "same file id, other content"}})
    _write(store / "活动关卡" / "XX" / "sub" / "104.json", {**_VALID, "stage_name": "no_such_stage_zz"})
    out = tmp_path / "out.jsonl"
    exc = tmp_path / "exc.jsonl"

    summary = ingest_zoot_store(store, out_path=out, exclusions_path=exc)

    assert summary["files"] == 5
    assert summary["kept"] == 2
    assert summary["excluded"] == {"exact_duplicate": 1, "malformed_json": 1, "unknown_stage": 1}

    rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    assert len({r["record_id"] for r in rows}) == 2
    (row,) = [r for r in rows if r["source_path"] == "主题曲/1-7/101.json"]
    assert row["record_id"] == f"zoot:101:{row['source_sha256'][:8]}"
    assert row["source_path"] == "主题曲/1-7/101.json"
    assert len(row["source_sha256"]) == 64
    assert row["stage_id"] == "main_01-07"
    assert row["split"] == assign_split("main_01-07")
    assert row["minimum_required"] == "v4.0.0"
    assert row["copilot_version"] == 3
    assert row["unresolved_opers"] == ["没有这个干员"]
    assert row["declared_requirements"] == {row["squad"][0]["char_id"]: {"elite": 1}}
    assert any(a["kind"] == "deploy" for a in row["actions"])

    excl = {json.loads(ln)["source_path"]: json.loads(ln) for ln in exc.read_text(encoding="utf-8").splitlines()}
    assert excl["主题曲/1-7/102.json"]["detail"] == row["record_id"]
    assert excl["活动关卡/XX/sub/104.json"]["stage_name"] == "no_such_stage_zz"
