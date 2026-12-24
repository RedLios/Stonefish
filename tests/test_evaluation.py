"""Scoreboard tests: metric math, fold hygiene, insufficient-data, toy rankers (no heavy models)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.ml.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.ml.evaluation import (
    BaseRateModel,
    PopularityRanker,
    brier,
    log_loss,
    placement_hit,
    recall_at_k,
    run_scoreboard,
    stage_folds,
)


def _rec(stage: str, chars: list[str], cleared: bool = True) -> ClearRecord:
    return ClearRecord(
        stage_id=stage,
        stage_code=stage.upper(),
        squad=[ClearSquadMember(char_id=c, skill_slot=1) for c in chars],
        cleared=cleared,
    )


def _toy(n_stages: int) -> list[ClearRecord]:
    out = []
    for i in range(n_stages):
        out.append(_rec(f"s{i}", ["a", "b", "c"]))
        out.append(_rec(f"s{i}", ["a", "d"], cleared=(i % 2 == 0)))
    return out


def test_metric_math():
    assert brier(0.8, 1) == pytest.approx(0.04)
    assert brier(0.3, 0) == pytest.approx(0.09)
    assert log_loss(0.8, 1) == pytest.approx(-math.log(0.8))
    assert log_loss(0.3, 0) == pytest.approx(-math.log(0.7))
    assert math.isfinite(log_loss(0.0, 1))  # clipped
    assert recall_at_k(["a", "x", "b"], ["a", "b", "c", "d"], 2) == pytest.approx(0.25)
    assert recall_at_k(["a", "x", "b"], ["a", "b"], 3) == 1.0
    assert recall_at_k(["a"], [], 3) == 0.0


def test_placement_hit():
    t = ClearPlacement(char_id="a", row=3, col=3, direction=0, order=0)
    near = ClearPlacement(char_id="a", row=3, col=4, direction=2, order=0)
    far = ClearPlacement(char_id="a", row=4, col=4, direction=0, order=0)
    assert placement_hit(near, t) == (True, False)
    assert placement_hit(far, t) == (False, True)
    assert placement_hit(t, t) == (True, True)


@pytest.mark.parametrize("n_stages,expected_folds", [(2, 2), (8, 8), (10, 10), (12, 5)])
def test_folds_never_share_a_stage(n_stages, expected_folds):
    recs = _toy(n_stages)
    folds = stage_folds(recs)
    assert len(folds) == expected_folds
    tested: list[str] = []
    for train, test in folds:
        assert {r.stage_id for r in train}.isdisjoint({r.stage_id for r in test})
        assert len(train) + len(test) == len(recs)
        tested.extend({r.stage_id for r in test})
    assert sorted(tested) == sorted({r.stage_id for r in recs})  # every stage tested exactly once


def test_single_stage_is_insufficient():
    recs = [_rec("only", ["a"]), _rec("only", ["b"])]
    assert stage_folds(recs) == []
    rep = run_scoreboard(recs, [BaseRateModel()], [PopularityRanker()])
    assert rep.insufficient_data and rep.n_stages == 1 and rep.n_folds == 0 and rep.results == []


def test_popularity_ranker_recall():
    recs = [_rec("s1", ["a", "b"]), _rec("s2", ["a", "c"]), _rec("s3", ["a", "b"])]
    pr = PopularityRanker()
    pr.fit(recs)
    assert pr.rank("any")[:2] == ["a", "b"]
    rep = run_scoreboard(recs, [], [PopularityRanker()], k=1)
    res = rep.results[0]
    # held out s1 -> top1 'a' hits 1/2; s2 -> 'a' 1/2; s3 -> 'a' 1/2
    assert res.metrics["recall@1"] == pytest.approx(0.5)
    assert not rep.insufficient_data and rep.n_records == 3 and rep.n_folds == 3


def test_base_rate_scoreboard():
    rep = run_scoreboard(_toy(4), [BaseRateModel()], [])
    res = rep.results[0]
    assert res.task == "outcome" and res.n == 8 and 0.0 < res.metrics["brier"] < 0.5


def test_outcome_accuracy_threshold_half():
    class Fixed:
        name = "fixed"
        table = {("s1", True): 0.9, ("s1", False): 0.2, ("s2", True): 0.5, ("s2", False): 0.6}

        def fit(self, train):
            pass

        def predict(self, record):
            return self.table[(record.stage_id, record.cleared)]

    recs = [_rec("s1", ["a"]), _rec("s1", ["a"], cleared=False), _rec("s2", ["a"]), _rec("s2", ["a"], cleared=False)]
    res = run_scoreboard(recs, [Fixed()], []).results[0]
    # correct: s1 clear (.9), s1 fail (.2), s2 clear (.5 counts as clear); wrong: s2 fail (.6)
    assert res.metrics["accuracy"] == pytest.approx(0.75)


def test_build_stage_lookup_fallbacks():
    from src.ml.active_learner import build_stage_lookup

    prof = SimpleNamespace(stage_id="main_01", code="1-7")

    class Repo:
        def load_stage(self, key):
            if key in ("main_01", "1-7"):
                return prof
            raise LookupError(key)

    recs = [
        ClearRecord(stage_id="main_01", stage_code="1-7", squad=[ClearSquadMember(char_id="a", skill_slot=0)]),
        ClearRecord(stage_id="gone_id", stage_code="1-7", squad=[ClearSquadMember(char_id="a", skill_slot=0)]),
        ClearRecord(stage_id="gone", stage_code="9-9", squad=[ClearSquadMember(char_id="a", skill_slot=0)]),
    ]
    lookup = build_stage_lookup(recs, Repo())
    assert lookup == {"main_01": prof, "1-7": prof}


def test_heavy_entries_smoke():
    """Smoke (heavy, needs artifacts/ + data/ from `python -m src.main sync`): Simplex + StageRecommender run one fold."""
    from src.ml.clear_records import ClearRecordStore
    from src.ml.evaluation import SimplexOutcomeModel, StageRecommenderRanker

    records, _ = ClearRecordStore().load_for_training()
    stages = sorted({r.stage_id for r in records})
    if len(stages) < 2:
        pytest.skip("real clear records unavailable")
    # Cap smoke sample size so local gitignored bulk shards (e.g. zoot_plus.jsonl) do not stall pytest for minutes.
    if len(records) > 120:
        sampled = []
        per_stage: dict[str, int] = {}
        for r in records:
            cnt = per_stage.get(r.stage_id, 0)
            if cnt < 40 and (r.stage_id in per_stage or len(per_stage) < 3):
                sampled.append(r)
                per_stage[r.stage_id] = cnt + 1
            if len(sampled) >= 120:
                break
        if len(per_stage) >= 2:
            records = sampled
    train, test = stage_folds(records)[0]
    sm = SimplexOutcomeModel(epochs=2)
    sm.fit(train)
    assert 0.0 <= sm.predict(test[0]) <= 1.0
    rk = StageRecommenderRanker(top_k=5)
    rk.fit(train)
    assert len(rk.rank(test[0].stage_id)) == 5


def test_all_failed_records_are_insufficient():
    import json

    from src.ml.evaluation import report_to_jsonable

    recs = [_rec(f"s{i}", ["a", "b"], cleared=False) for i in range(3)]
    rep = run_scoreboard(recs, [BaseRateModel()], [PopularityRanker()])
    assert rep.insufficient_data and rep.reason and rep.results == []
    json.dumps(report_to_jsonable(rep), allow_nan=False)


def test_empty_ranking_entry_is_flagged_not_nan():
    import json

    from src.ml.evaluation import report_to_jsonable

    class NoRank(PopularityRanker):
        name = "norank"

    # Only s0 is cleared: it is the single scored record, and the train side has no cleared squads,
    # so the popularity order is empty and recall must be exactly 0.0.
    recs = [_rec("s0", ["a"]), _rec("s1", ["a"], cleared=False), _rec("s2", ["a"], cleared=False)]
    rep = run_scoreboard(recs, [], [NoRank()], k=3)
    res = rep.results[0]
    assert res.n == 1 and res.error == ""
    assert res.metrics == {"recall@3": 0.0}
    json.dumps(report_to_jsonable(rep), allow_nan=False)


def test_report_json_maps_nan_to_null():
    import json

    from src.ml.evaluation import EntryResult, ScoreboardReport, report_to_jsonable

    rep = ScoreboardReport(1, 2, 2, 10, False, "", [EntryResult("x", "outcome", 0, {"brier": float("nan")})])
    out = json.loads(json.dumps(report_to_jsonable(rep), allow_nan=False))
    assert out["results"][0]["metrics"]["brier"] is None


def test_simplex_entry_forwards_contributor_weights(monkeypatch):
    from src.ml.evaluation import SimplexOutcomeModel

    seen = {}

    class FakeMgr:
        def __init__(self, model_path=None):
            pass

        def train_from_records(self, records, lookup, loadouts, **kw):
            seen.update(kw)

    class FakeCtrl:
        def __init__(self, *a):
            self.loadout_by_id = {}

    import src.ml.active_learner as al
    import src.ml.squad_transformer as st

    monkeypatch.setattr(st, "SimplexModelManager", FakeMgr)
    monkeypatch.setattr(al, "ActiveLearningController", FakeCtrl)
    monkeypatch.setattr(al, "build_stage_lookup", lambda recs, repo, **kw: {})
    m = SimplexOutcomeModel(object(), object(), epochs=1, contributor_weights={"c1": 0.4})
    m.fit([])
    assert seen["contributor_weights"] == {"c1": 0.4}
