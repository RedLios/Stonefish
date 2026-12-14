"""Model CLI tests: every invocation passes --model-file under tmp_path (never the committed checkpoint)."""

from __future__ import annotations

import pytest

from src.ml.clear_records import ClearRecord, ClearRecordStore, ClearSquadMember
from src.main import main

SQUAD = "char_501_durin#S0,char_124_kroos#S1:2:90"


def _store_with_records(tmp_path, n: int = 2) -> str:
    rec_dir = tmp_path / "records"
    store = ClearRecordStore(rec_dir)
    for i in range(n):
        store.add(
            ClearRecord(
                stage_id="main_01-07",
                stage_code="1-7",
                squad=[
                    ClearSquadMember(char_id="char_501_durin", skill_slot=0),
                    ClearSquadMember(char_id="char_124_kroos", skill_slot=1),
                ],
                cleared=(i % 2 == 0),
            )
        )
    return str(rec_dir)


def test_train_writes_checkpoint_and_info_reports_count(tmp_path, capsys):
    model = tmp_path / "m.pt"
    rec = _store_with_records(tmp_path)
    assert main(["model-train", "--records-file", rec, "--epochs", "2", "--model-file", str(model)]) == 0
    assert model.exists()
    capsys.readouterr()
    assert main(["model-info", "--model-file", str(model)]) == 0
    out = capsys.readouterr().out
    assert "2" in out and "학습 기록" in out

    from src.ml.squad_transformer import SimplexModelManager

    assert SimplexModelManager(model).trained_record_count == 2


def test_train_without_records_fails_and_leaves_checkpoint(tmp_path, capsys):
    empty = tmp_path / "empty"
    model = tmp_path / "m.pt"
    assert main(["model-train", "--records-file", str(empty), "--model-file", str(model)]) == 1
    assert not model.exists()
    assert "기록" in capsys.readouterr().err

    model.write_bytes(b"sentinel")
    assert main(["model-train", "--records-file", str(empty), "--model-file", str(model)]) == 1
    assert model.read_bytes() == b"sentinel"


def test_eval_prints_probability_uncertainty_and_gates(tmp_path, capsys):
    model = tmp_path / "m.pt"
    assert main(["model-eval", "1-7", "--squad", SQUAD, "--model-file", str(model)]) == 0
    out = capsys.readouterr().out
    assert "클리어 확률" in out
    assert "불확실성" in out
    assert "비율" in out and "마진" in out
    assert not model.exists()


def test_eval_unknown_operator_exits_1(tmp_path, capsys):
    rc = main(["model-eval", "1-7", "--squad", "존재하지않는오퍼#S1", "--model-file", str(tmp_path / "m.pt")])
    assert rc == 1
    assert "오류" in capsys.readouterr().err


def test_eval_accepts_operator_name(tmp_path, capsys):
    rc = main(["model-eval", "1-7", "--squad", "두린#S0", "--model-file", str(tmp_path / "m.pt")])
    assert rc == 0
    assert "클리어 확률" in capsys.readouterr().out


def test_reset_deletes_checkpoint(tmp_path, capsys):
    model = tmp_path / "m.pt"
    model.write_bytes(b"x")
    assert main(["model-reset", "--model-file", str(model)]) == 0
    assert not model.exists()
    assert main(["model-reset", "--model-file", str(model)]) == 0


def test_build_stage_lookup_maps_id_and_code():
    from src.ml.active_learner import build_stage_lookup
    from src.sim.stage import StageRepository

    rec = ClearRecord(
        stage_id="main_01-07",
        stage_code="1-7",
        squad=[ClearSquadMember(char_id="char_501_durin", skill_slot=0)],
    )
    lookup = build_stage_lookup([rec], StageRepository())
    assert lookup["main_01-07"] is lookup["1-7"]


@pytest.mark.parametrize("squad", ["char_501_durin#S2,char_124_kroos#S1", "char_nope_xx#S1"])
def test_eval_rejects_members_without_loadout(tmp_path, capsys, squad):
    assert main(["model-eval", "1-7", "--squad", squad, "--model-file", str(tmp_path / "m.pt")]) == 1
    captured = capsys.readouterr()
    assert "오류" in captured.err
    assert "클리어 확률" not in captured.out
    if "durin" in squad:
        assert "S0" in captured.err


def test_train_with_no_usable_records_fails_and_leaves_checkpoint(tmp_path, capsys):
    rec_dir = tmp_path / "records"
    ClearRecordStore(rec_dir).add(
        ClearRecord(
            stage_id="nonexistent_stage_zz",
            stage_code="ZZ-99",
            squad=[ClearSquadMember(char_id="char_501_durin", skill_slot=0)],
        )
    )
    model = tmp_path / "m.pt"
    model.write_bytes(b"sentinel")
    rc = main(["model-train", "--records-file", str(rec_dir), "--epochs", "2", "--model-file", str(model)])
    assert rc == 1
    assert model.read_bytes() == b"sentinel"
    err = capsys.readouterr().err
    assert "오류" in err and "sync" in err
