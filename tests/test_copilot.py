from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ml.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.ml.copilot import export_copilot, grid_to_maa, maa_to_grid, parse_copilot
from src.core.models import OperatorLookupError
from src.core.operator_names import OperatorNameIndex
from src.sim.stage import StageRepository

FIXTURE = Path(__file__).parent / "fixtures" / "copilot_sample.json"

NAMES = OperatorNameIndex(
    {
        "char_002_amiya": {"kr": "아미야", "en": "Amiya", "cn": "阿米娅"},
        "char_501_durin": {"kr": "두린", "en": "Durin", "cn": "杜林"},
        "char_124_kroos": {"kr": "크루스", "en": "Kroos", "cn": "克洛丝"},
        "char_009_12fce": {"kr": "12F", "en": "12F", "cn": "12F"},
        "char_123_fang": {"kr": "판", "en": "Fang", "cn": "芬"},
        "char_144_red": {"kr": "레드", "en": "Red", "cn": "红"},
        "char_900_dup1": {"kr": "중복", "en": "Dup", "cn": "重名"},
        "char_900_dup2": {"kr": "중복2", "en": "Other", "cn": "重名"},
    }
)


@pytest.fixture(scope="module")
def repo():
    return StageRepository()


def _load():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_parse_fixture(repo):
    rec = parse_copilot(_load(), names=NAMES, stage_repo=repo)
    assert rec.source == "copilot" and rec.cleared and rec.stars == 3
    assert rec.stage_code == "1-7" and rec.notes == "1-7 샘플 작전"
    assert [(m.char_id, m.skill_slot) for m in rec.squad] == [
        ("char_501_durin", 1),
        ("char_124_kroos", 1),  # skill 0 -> default 1
        ("char_009_12fce", 2),
        ("char_123_fang", 2),  # group resolves to first member
    ]
    assert all(m.phase == 2 and m.level == 90 for m in rec.squad)
    got = [(p.char_id, p.row, p.col, p.direction, p.order) for p in rec.placements]
    assert got == [
        ("char_501_durin", 3, 4, 2, 0),
        ("char_123_fang", 3, 5, 2, 1),
        ("char_124_kroos", 4, 5, 1, 2),
        ("char_501_durin", 3, 6, 0, 3),  # redeploy after retreat kept
    ]


def test_roundtrip(repo):
    stage = repo.load_stage("1-7")
    rec = parse_copilot(_load(), names=NAMES, stage_repo=repo)
    out = export_copilot(stage, rec.squad, rec.placements, names=NAMES)
    assert out["minimum_required"] == "v4.0"
    assert all(o["skill_usage"] == 1 for o in out["opers"])
    back = parse_copilot(out, names=NAMES, stage_repo=repo)
    assert back.squad == rec.squad
    assert back.placements == rec.placements


def test_roundtrip_keeps_elite_zero(repo):
    """An explicit `"elite": 0` requirement means E0, not "unspecified"; both parsers must keep it."""
    from src.core.operator_names import TokenTrapNameIndex
    from src.ml.copilot import parse_copilot_full

    stage = repo.load_stage("1-7")
    rec = parse_copilot(_load(), names=NAMES, stage_repo=repo)
    squad = [rec.squad[0].model_copy(update={"phase": 0, "level": 30}), *rec.squad[1:]]
    out = export_copilot(stage, squad, rec.placements, names=NAMES)
    assert out["opers"][0]["requirements"] == {"elite": 0, "level": 30}

    back = parse_copilot(out, names=NAMES, stage_repo=repo)
    assert (back.squad[0].phase, back.squad[0].level) == (0, 30)
    full = parse_copilot_full(
        out, names=NAMES, token_index=TokenTrapNameIndex.load(), char_to_token_ids={}, stage_repo=repo
    )
    assert (full.squad[0].phase, full.squad[0].level) == (0, 30)


def test_out_of_grid_raises(repo):
    data = _load()
    data["actions"] = [{"name": "杜林", "location": [50, 3], "direction": "Left"}]
    with pytest.raises(ValueError, match=r"50.*7.*11"):
        parse_copilot(data, names=NAMES, stage_repo=repo)


def test_unknown_name_raises(repo):
    data = _load()
    data["opers"].append({"name": "不存在的干员"})
    with pytest.raises(OperatorLookupError, match="不存在的干员"):
        parse_copilot(data, names=NAMES, stage_repo=repo)


def test_name_resolution_and_ambiguity():
    assert NAMES.resolve(" 阿米娅 ") == "char_002_amiya"
    assert NAMES.resolve("아미야") == "char_002_amiya"
    assert NAMES.resolve("aMiYa") == "char_002_amiya"
    with pytest.raises(OperatorLookupError, match="char_900_dup1.*char_900_dup2"):
        NAMES.resolve("重名")


def test_committed_artifact_resolves():
    idx = OperatorNameIndex.load()
    assert idx.resolve("能天使") == idx.resolve("엑시아") == idx.resolve("Exusiai") == "char_103_angel"
    assert idx.cn_name("char_002_amiya") == "阿米娅"


def test_old_jsonl_line_and_hash_unchanged():
    base = {
        "stage_id": "main_01-07",
        "stage_code": "1-7",
        "squad": [{"char_id": "char_002_amiya", "skill_slot": 1}],
    }
    old = ClearRecord.model_validate_json(json.dumps(base))
    assert old.placements == []
    with_pl = ClearRecord.model_validate(
        {**base, "placements": [ClearPlacement(char_id="char_002_amiya", row=1, col=2, direction=3, order=0).model_dump()]}
    )
    assert old.content_hash() == with_pl.content_hash()


def test_coordinate_inverse():
    for rows in (3, 7):
        for x in range(5):
            for y in range(rows):
                r, c = maa_to_grid(x, y, rows)
                assert grid_to_maa(r, c, rows) == [x, y]
    assert maa_to_grid(4, 3, 7) == (3, 4)
    assert maa_to_grid(0, 0, 7) == (0, 0)  # [col, row-from-top], see maa_to_grid docstring
    assert maa_to_grid(5, 4, 7) == (4, 5)


# --------------------------------------------------------------------------- CLI
def _records(tmp_path):
    return str(tmp_path / "records")


def test_copilot_import_twice_skips_duplicate_and_stamps_batch(tmp_path, capsys):
    from src.ml.clear_records import ClearRecordStore
    from src.main import main

    rec_dir = _records(tmp_path)
    assert main(["copilot-import", str(FIXTURE), "--records-file", rec_dir]) == 0
    capsys.readouterr()
    assert main(["copilot-import", str(FIXTURE), "--records-file", rec_dir]) == 0
    assert "중복 건너뜀 1건" in capsys.readouterr().out
    records = ClearRecordStore(Path(rec_dir)).load_all()
    assert len(records) == 1
    batch = records[0].import_batch_id
    assert batch.startswith("imp_")

    assert main(["clear-rollback-batch", batch, "--records-file", rec_dir]) == 0
    assert ClearRecordStore(Path(rec_dir)).load_all() == []


def test_copilot_import_same_squad_different_placements_is_not_duplicate(tmp_path):
    from src.ml.clear_records import ClearRecordStore
    from src.main import main

    other = _load()
    other["actions"] = other["actions"][:1]
    p2 = tmp_path / "other.json"
    p2.write_text(json.dumps(other, ensure_ascii=False), encoding="utf-8")
    rec_dir = _records(tmp_path)
    assert main(["copilot-import", str(FIXTURE), str(p2), "--records-file", rec_dir]) == 0
    assert len(ClearRecordStore(Path(rec_dir)).load_all()) == 2


def test_copilot_import_skips_bad_file_and_continues(tmp_path, capsys):
    from src.ml.clear_records import ClearRecordStore
    from src.main import main

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    rec_dir = _records(tmp_path)
    assert main(["copilot-import", str(bad), str(FIXTURE), "--records-file", rec_dir]) == 0
    captured = capsys.readouterr()
    assert "오류" in captured.err
    assert len(ClearRecordStore(Path(rec_dir)).load_all()) == 1


def test_copilot_export_accepts_name_and_defaults(capsys):
    from src.main import main

    assert main(["copilot-export", "1-7", "--squad", "두린#S0"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["opers"][0]["name"] == "杜林"
    assert data["opers"][0]["requirements"] == {"elite": 2, "level": 90}


def test_copilot_export_malformed_place_shows_format(capsys):
    from src.main import main

    rc = main(["copilot-export", "1-7", "--squad", "char_501_durin#S0", "--place", "char_501_durin@3,4"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "오류" in err and "char_id@row,col,dir" in err


def test_copilot_export_wrong_slot_exits_1(capsys):
    from src.main import main

    assert main(["copilot-export", "1-7", "--squad", "char_501_durin#S2"]) == 1
    err = capsys.readouterr().err
    assert "오류" in err and "S0" in err
