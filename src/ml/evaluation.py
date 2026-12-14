"""Scoreboard: one evaluation harness every model (CNN, LLM, diffusion, search, Simplex) is measured on.

Two tasks:
  - outcome:  predict P(cleared) for a record  -> Brier, log-loss, accuracy@0.5
  - ranking:  rank operators for a stage       -> mean recall@k against the cleared squads

Folds are grouped by stage (leave-one-stage-out when there are <= 10 stages), so a model is
never scored on a stage it saw during fitting. Pure metric/fold functions import nothing heavy;
the Simplex / StageRecommender entries import torch & co. lazily.
"""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

from src.ml.clear_records import ClearPlacement, ClearRecord

_EPS = 1e-7
LOSO_MAX_STAGES = 10
ACCURACY_THRESHOLD = 0.5


# --------------------------------------------------------------------------- metrics
def brier(p: float, y: float) -> float:
    return (float(p) - float(y)) ** 2


def log_loss(p: float, y: float) -> float:
    p = min(1.0 - _EPS, max(_EPS, float(p)))
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def recall_at_k(ranked_char_ids: Sequence[str], true_char_ids: Sequence[str], k: int) -> float:
    truth = set(true_char_ids)
    if not truth:
        return 0.0
    return len(truth & set(ranked_char_ids[:k])) / len(truth)


def placement_hit(pred: ClearPlacement, true: ClearPlacement) -> tuple[bool, bool]:
    """(tile_ok, dir_ok): tile_ok = Manhattan distance <= 1; dir_ok = same facing."""
    tile_ok = abs(pred.row - true.row) + abs(pred.col - true.col) <= 1
    return tile_ok, pred.direction == true.direction


# --------------------------------------------------------------------------- folds
def stage_folds(
    records: Sequence[ClearRecord], max_folds: int = 5
) -> list[tuple[list[ClearRecord], list[ClearRecord]]]:
    """(train, test) splits grouped by stage_id; no stage appears on both sides of a fold."""
    by_stage: dict[str, list[ClearRecord]] = {}
    for r in records:
        by_stage.setdefault(r.stage_id, []).append(r)
    stages = sorted(by_stage)
    if len(stages) < 2:
        return []
    if len(stages) <= LOSO_MAX_STAGES:
        groups = [[s] for s in stages]
    else:
        n = max(2, min(max_folds, len(stages)))
        groups = [stages[i::n] for i in range(n)]
    folds = []
    for group in groups:
        held = set(group)
        test = [r for s in group for r in by_stage[s]]
        train = [r for s in stages if s not in held for r in by_stage[s]]
        folds.append((train, test))
    return folds


# --------------------------------------------------------------------------- protocols & entries
class OutcomeModel(Protocol):
    name: str

    def fit(self, train: Sequence[ClearRecord]) -> None: ...

    def predict(self, record: ClearRecord) -> float: ...


class SquadRanker(Protocol):
    name: str

    def fit(self, train: Sequence[ClearRecord]) -> None: ...

    def rank(self, stage_id: str) -> list[str]: ...


class BaseRateModel:
    """Predicts the training clear rate (Laplace-smoothed) for every record."""

    name = "base_rate"

    def __init__(self) -> None:
        self._p = 0.5

    def fit(self, train: Sequence[ClearRecord]) -> None:
        cleared = sum(1 for r in train if r.cleared)
        self._p = (cleared + 1.0) / (len(train) + 2.0)

    def predict(self, record: ClearRecord) -> float:
        return self._p


class PopularityRanker:
    """Stage-agnostic ranking by how often an operator appears in training squads."""

    name = "popularity"

    def __init__(self) -> None:
        self._order: list[str] = []

    def fit(self, train: Sequence[ClearRecord]) -> None:
        counts: Counter[str] = Counter()
        for r in train:
            if r.cleared:
                counts.update({m.char_id for m in r.squad})
        self._order = [c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]

    def rank(self, stage_id: str) -> list[str]:
        return list(self._order)


class SimplexOutcomeModel:
    """Monotonic Multi-Simplex Transformer, trained from the physics prior on each fold's train set."""

    name = "simplex"

    def __init__(
        self,
        loadout_engine=None,
        stage_repo=None,
        *,
        epochs: int = 80,
        batch_size: int = 256,
        cached_only: bool = False,
        seed: int = 0,
        contributor_weights: dict[str, float] | None = None,
    ) -> None:
        self._seed = seed
        self._weights = contributor_weights
        self._engine = loadout_engine
        self._repo = stage_repo
        self._epochs = epochs
        self._batch_size = batch_size
        self._cached_only = cached_only
        self._ctrl = None
        self._lookup: dict = {}
        self._tmp: tempfile.TemporaryDirectory | None = None

    def _ensure_engine(self) -> None:
        if self._engine is None:
            from src.core.config import ARTIFACTS_DIR
            from src.operators.loadout import LoadoutSimilarityEngine

            self._engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        if self._repo is None:
            from src.sim.stage import StageRepository

            self._repo = StageRepository()

    def _reseed(self) -> None:
        import random

        import numpy as np
        import torch

        random.seed(self._seed)
        np.random.seed(self._seed)
        torch.manual_seed(self._seed)

    def fit(self, train: Sequence[ClearRecord]) -> None:
        from src.ml.active_learner import ActiveLearningController, build_stage_lookup
        from src.ml.squad_transformer import SimplexModelManager

        self._reseed()
        self._ensure_engine()
        self._tmp = tempfile.TemporaryDirectory()
        manager = SimplexModelManager(model_path=Path(self._tmp.name) / "fold.pt")  # absent => physics prior
        self._ctrl = ActiveLearningController(self._engine, self._repo, manager)
        self._lookup = build_stage_lookup(train, self._repo, cached_only=self._cached_only)
        manager.train_from_records(
            list(train),
            self._lookup,
            self._ctrl.loadout_by_id,
            contributor_weights=self._weights,
            epochs=self._epochs,
            batch_size=self._batch_size,
        )

    def predict(self, record: ClearRecord) -> float:
        from src.ml.active_learner import build_stage_lookup

        stage = self._lookup.get(record.stage_id) or self._lookup.get(record.stage_code.lower())
        if stage is None:
            self._lookup.update(build_stage_lookup([record], self._repo, cached_only=self._cached_only))
            stage = self._lookup.get(record.stage_id) or self._lookup.get(record.stage_code.lower())
        if stage is None:
            raise LookupError(f"스테이지를 불러올 수 없음: {record.stage_id}")
        self._reseed()  # MC-dropout noise must not depend on prediction order
        ev, _, _ = self._ctrl.evaluate_custom_squad(stage, record.squad, mc_samples=1)
        return float(ev.clear_prob)


class StageRecommenderRanker:
    """Physics + clear-record StageRecommender fed only the fold's train records."""

    name = "stage_recommender"

    def __init__(self, loadout_engine=None, stage_repo=None, *, top_k: int = 50) -> None:
        self._engine = loadout_engine
        self._repo = stage_repo
        self._top_k = top_k
        self._rec = None
        self._tmp: tempfile.TemporaryDirectory | None = None

    def fit(self, train: Sequence[ClearRecord]) -> None:
        from src.ml.clear_records import ClearRecordStore
        from src.ml.recommender import StageRecommender

        if self._engine is None:
            from src.core.config import ARTIFACTS_DIR
            from src.operators.loadout import LoadoutSimilarityEngine

            self._engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        if self._repo is None:
            from src.sim.stage import StageRepository

            self._repo = StageRepository()
        self._tmp = tempfile.TemporaryDirectory()
        store = ClearRecordStore(Path(self._tmp.name) / "train.jsonl")
        store.save_all(train)
        self._rec = StageRecommender(self._engine, clear_store=store, stage_repo=self._repo)

    def rank(self, stage_id: str) -> list[str]:
        report = self._rec.recommend(stage_id, top_k=self._top_k, squad_size=12, unique_operators=True)
        return [x.loadout.operator.char_id for x in report.top_loadouts]


# --------------------------------------------------------------------------- scoreboard
@dataclass
class EntryResult:
    name: str
    task: str  # "outcome" | "ranking"
    n: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    error: str = ""


@dataclass
class ScoreboardReport:
    n_records: int
    n_stages: int
    n_folds: int
    k: int
    insufficient_data: bool
    reason: str = ""
    results: list[EntryResult] = field(default_factory=list)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def run_scoreboard(
    records: Sequence[ClearRecord],
    outcome_models: Sequence[OutcomeModel],
    rankers: Sequence[SquadRanker],
    k: int = 10,
) -> ScoreboardReport:
    records = list(records)
    n_stages = len({r.stage_id for r in records})
    folds = stage_folds(records)
    report = ScoreboardReport(
        n_records=len(records), n_stages=n_stages, n_folds=len(folds), k=k, insufficient_data=n_stages < 2
    )
    if report.insufficient_data:
        report.reason = "서로 다른 스테이지가 2개 이상 필요합니다."
        return report
    if not any(r.cleared for r in records):
        report.insufficient_data = True
        report.reason = "클리어 기록이 없습니다 (모두 실패 기록)."
        return report

    for model in outcome_models:
        res = EntryResult(model.name, "outcome")
        brs: list[float] = []
        lls: list[float] = []
        hits: list[float] = []
        try:
            for train, test in folds:
                model.fit(train)
                for r in test:
                    p, y = model.predict(r), 1.0 if r.cleared else 0.0
                    brs.append(brier(p, y))
                    lls.append(log_loss(p, y))
                    hits.append(1.0 if (p >= ACCURACY_THRESHOLD) == (y == 1.0) else 0.0)
            res.n = len(brs)
            if brs:
                res.metrics = {"brier": _mean(brs), "log_loss": _mean(lls), "accuracy": _mean(hits)}
            else:
                res.error = "데이터 부족"
        except Exception as exc:  # one broken entry must not sink the scoreboard
            res.error = f"{type(exc).__name__}: {exc}"
        report.results.append(res)

    for ranker in rankers:
        res = EntryResult(ranker.name, "ranking")
        recs: list[float] = []
        try:
            for train, test in folds:
                ranker.fit(train)
                ranked_by_stage: dict[str, list[str]] = {}
                for r in test:
                    if not r.cleared:
                        continue
                    if r.stage_id not in ranked_by_stage:
                        ranked_by_stage[r.stage_id] = ranker.rank(r.stage_id)
                    recs.append(
                        recall_at_k(ranked_by_stage[r.stage_id], [m.char_id for m in r.squad], k)
                    )
            res.n = len(recs)
            if recs:
                res.metrics = {f"recall@{k}": _mean(recs)}
            else:
                res.error = "데이터 부족"
        except Exception as exc:
            res.error = f"{type(exc).__name__}: {exc}"
        report.results.append(res)
    return report


def report_to_jsonable(report: ScoreboardReport) -> dict:
    """asdict(report) with NaN/inf mapped to None so json.dumps(allow_nan=False) never fails."""
    from dataclasses import asdict

    def clean(x):
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    return clean(asdict(report))
