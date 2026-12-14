"""Tests for the (mu + lambda) evolutionary placement search & difficulty assessment."""

from __future__ import annotations

from src.core.roster import UserRoster
from src.ml.active_learner import can_place_loadout_on_cell
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository
from src.sim.tactic_evolution import (
    EvolutionGenerationStats,
    assess_evolution_difficulty,
    evolve_placements_with_simulator,
)


def test_evolution_structure_legality_and_difficulty() -> None:
    stage_repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(stage.stage_id)

    lo_melee = eng.resolve_loadout("마운틴#S2")[1]
    lo_ranged = eng.resolve_loadout("위셔델#S3")[1]

    res = evolve_placements_with_simulator(
        stage,
        [lo_melee, lo_ranged],
        level_json=lvl,
        roster=UserRoster(),
        population_size=20,
        elite_count=4,
        offspring_per_elite=4,
        max_generations=3,
        maximize_clears=True,
        target_clear_ratio=0.70,
        plateau_patience=2,
        seed=7,
    )

    assert res.generations_run >= 1
    assert len(res.history) == res.generations_run
    assert res.history[0].population_size == 20
    if res.generations_run >= 2:
        assert res.history[1].population_size == 20
        assert res.cache_hits >= 4
    assert res.total_evals > 0
    assert res.sim_result.frames
    assert res.difficulty is not None
    assert 0.0 <= res.difficulty.difficulty_score <= 100.0
    assert res.difficulty.max_concurrent_3star >= 1
    assert res.difficulty.grade in ("TRIVIAL", "EASY", "NORMAL")

    main_hints = [h for h in res.placements if not h.is_token]
    assert len(main_hints) == 2
    for h in main_hints:
        cell = stage.tile_grid[h.row][h.col]
        ok, reason = can_place_loadout_on_cell(h.loadout, cell)
        assert ok, f"Illegal evolved placement for {h.loadout.operator.name}: ({h.row},{h.col}) {reason}"


def test_difficulty_assessment_monotonicity() -> None:
    def _stat(gen: int, cleared: int, star3: int, best_stars: int = 3, best_kills: int = 45) -> EvolutionGenerationStats:
        return EvolutionGenerationStats(
            generation=gen,
            population_size=100,
            evals_run=90,
            cache_hits=10,
            elapsed_sec=1.0,
            best_cleared=(cleared > 0),
            best_stars=best_stars,
            best_kills=best_kills,
            total_enemies=45,
            best_leaks=0 if best_stars == 3 else 1,
            best_deaths=0,
            best_duration_sec=200.0,
            best_score=100.0,
            top_elites_avg_kills=float(best_kills),
            cleared_count=cleared,
            three_star_count=star3,
            unique_cleared_count=cleared,
            unique_3star_count=star3,
        )

    trivial = assess_evolution_difficulty(
        [_stat(0, 80, 40), _stat(1, 92, 75)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="threshold_reached",
    )
    normal = assess_evolution_difficulty(
        [_stat(0, 3, 1), _stat(1, 20, 12), _stat(2, 55, 45), _stat(3, 62, 54)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="plateau_saturated",
    )
    hard = assess_evolution_difficulty(
        [_stat(0, 0, 0, 0, 22), _stat(1, 2, 1), _stat(2, 12, 8), _stat(3, 25, 18)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="plateau_saturated",
    )
    extreme_2star = assess_evolution_difficulty(
        [_stat(0, 1, 0, 2, 44), _stat(1, 15, 0, 2, 44), _stat(2, 40, 0, 2, 44)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="plateau_saturated",
    )
    impossible = assess_evolution_difficulty(
        [_stat(0, 0, 0, 0, 10), _stat(1, 0, 0, 0, 15), _stat(2, 0, 0, 0, 15)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="plateau_saturated",
    )

    assert trivial.difficulty_score < normal.difficulty_score < hard.difficulty_score < extreme_2star.difficulty_score < impossible.difficulty_score
    assert trivial.grade == "TRIVIAL"
    assert extreme_2star.grade == "EXTREME"
    assert impossible.grade == "IMPOSSIBLE"
