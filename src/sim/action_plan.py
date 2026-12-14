"""Tactical Battle Action Plan IR and compiler from BattleSimResult.

Bridges Stonefish's offline planning/simulation (`BattleSimResult`, `TilePlacementHint`,
`PlacementOptimizationResult`) to optional execution addons (`addons/autoplay/`) and
MAA Copilot JSON export (`src/copilot.py`).

Headless-safe: pure Python + Pydantic, zero PyQt5 dependency.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.ml.clear_records import ClearPlacement, ClearSquadMember

ActionKind = Literal["deploy", "skill", "retreat", "speed_toggle", "pause_toggle", "wait"]
MutationKind = Literal[
    "baseline",
    "frontier",
    "squad_ablation",
    "similar_swap",
    "skill_swap",
    "placement_relocate",
    "direction_rotate",
    "order_swap",
    "sim_disagreement",
]


class ActionTrigger(BaseModel):
    """Live in-battle condition that must be satisfied before executing a `PlannedAction`."""

    model_config = ConfigDict(extra="forbid")

    min_dp: int | None = Field(default=None, ge=0, le=99)
    min_kills: int | None = Field(default=None, ge=0)
    min_elapsed_sec: float | None = Field(default=None, ge=0.0)
    wait_sp_ready: bool = False


class PlannedAction(BaseModel):
    """One atomic in-battle command executed by `AutoPlayer` or exported to Copilot JSON."""

    model_config = ConfigDict(extra="forbid")

    step_id: int = Field(ge=0)
    kind: ActionKind
    char_id: str = ""
    row: int | None = Field(default=None, ge=0)
    col: int | None = Field(default=None, ge=0)
    direction: int = Field(default=0, ge=0, le=3)  # 0=Right, 1=Down, 2=Left, 3=Up
    trigger: ActionTrigger = Field(default_factory=ActionTrigger)
    skill_timing: str = "auto"
    retreat_policy: str = "auto"
    note: str = ""


class SimExpectation(BaseModel):
    """Pre-execution simulation forecast recorded alongside the plan for Sim-vs-Real comparison."""

    model_config = ConfigDict(extra="forbid")

    cleared: bool
    stars: int = Field(ge=0, le=3)
    leaked_count: int = Field(default=0, ge=0)
    ally_deaths: int = Field(default=0, ge=0)
    enemies_killed: int = Field(default=0, ge=0)
    total_enemies: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    bottleneck_summary_kr: str = ""


class BattleActionPlan(BaseModel):
    """Complete self-contained executable battle script for one stage experiment."""

    model_config = ConfigDict(extra="forbid")

    plan_id: str = Field(default_factory=lambda: f"plan_{uuid.uuid4().hex[:10]}")
    stage_id: str = Field(min_length=1)
    stage_code: str = Field(min_length=1)
    practice_mode: bool = True
    challenge_mode: bool = False
    mutation_kind: MutationKind = "baseline"
    mutation_note: str = ""
    # True when outcome validly reflects squad feasibility (eligible for Simplex training).
    # False when placements/directions were intentionally perturbed (Placement dataset only).
    affects_squad_label: bool = True
    squad: list[ClearSquadMember] = Field(min_length=1, max_length=13)
    placements: list[ClearPlacement] = Field(default_factory=list)
    actions: list[PlannedAction] = Field(default_factory=list)
    sim_expectation: SimExpectation | None = None
    simplex_clear_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    info_gain: float = Field(default=0.0, ge=0.0)
    source_query_id: str = ""

    def squad_signature(self) -> tuple[tuple[str, int, int, int], ...]:
        return tuple(
            sorted((m.char_id, m.skill_slot, m.phase, m.level) for m in self.squad)
        )

    def placement_signature(self) -> tuple[tuple[str, int, int, int, int], ...]:
        return tuple(
            (p.char_id, p.row, p.col, p.direction, p.order)
            for p in sorted(self.placements, key=lambda item: item.order)
        )

    def experiment_signature(self) -> str:
        """Deterministic fingerprint used to prevent running duplicate mutated experiments."""
        payload = {
            "stage_id": self.stage_id,
            "challenge_mode": self.challenge_mode,
            "squad": [list(x) for x in self.squad_signature()],
            "placements": [list(x) for x in self.placement_signature()],
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def deploy_actions(self) -> list[PlannedAction]:
        return [a for a in self.actions if a.kind == "deploy"]


def _nearest_snapshot(frames: Sequence[Any], time_sec: float) -> Any | None:
    if not frames:
        return None
    best = frames[0]
    best_dt = abs(float(getattr(best, "time_sec", 0.0)) - time_sec)
    for fr in frames[1:]:
        dt = abs(float(getattr(fr, "time_sec", 0.0)) - time_sec)
        if dt < best_dt:
            best = fr
            best_dt = dt
    return best


def _extract_sim_expectation(sim_result: Any | None) -> SimExpectation | None:
    if sim_result is None:
        return None
    return SimExpectation(
        cleared=bool(getattr(sim_result, "cleared", False)),
        stars=int(getattr(sim_result, "stars", 0)),
        leaked_count=int(getattr(sim_result, "leaked_count", 0)),
        ally_deaths=int(getattr(sim_result, "ally_deaths", 0)),
        enemies_killed=int(getattr(sim_result, "enemies_killed", 0)),
        total_enemies=int(getattr(sim_result, "total_enemies", 0)),
        duration_sec=round(float(getattr(sim_result, "duration_sec", 0.0)), 2),
        bottleneck_summary_kr=str(getattr(sim_result, "bottleneck_summary_kr", "")),
    )


def _normalize_placements(
    placements: Sequence[Any],
) -> tuple[list[ClearPlacement], dict[tuple[int, int], Any]]:
    """Accept either `ClearPlacement` or `TilePlacementHint` objects (skipping tokens/pre-deployed)."""
    normalized: list[ClearPlacement] = []
    hint_by_rc: dict[tuple[int, int], Any] = {}
    for idx, item in enumerate(placements):
        if isinstance(item, ClearPlacement):
            normalized.append(item)
            continue
        # TilePlacementHint duck-typing (avoids circular import with active_learner)
        if bool(getattr(item, "is_token", False)) or bool(getattr(item, "pre_deployed", False)):
            continue
        loadout = getattr(item, "loadout", None)
        if loadout is None or getattr(loadout, "operator", None) is None:
            continue
        char_id = str(loadout.operator.char_id)
        row = int(getattr(item, "row"))
        col = int(getattr(item, "col"))
        direction = int(getattr(item, "direction", 0))
        normalized.append(
            ClearPlacement(
                char_id=char_id,
                row=row,
                col=col,
                direction=direction,
                order=len(normalized),
            )
        )
        hint_by_rc[(row, col)] = item
    normalized.sort(key=lambda p: p.order)
    return normalized, hint_by_rc


def _estimate_unit_cost(hint: Any | None) -> int | None:
    if hint is None:
        return None
    loadout = getattr(hint, "loadout", None)
    if loadout is None:
        return None
    op = getattr(loadout, "operator", None)
    if op is not None and hasattr(op, "cost"):
        try:
            return max(0, min(99, int(round(float(op.cost)))))
        except (TypeError, ValueError):
            return None
    feats = getattr(loadout, "features", None)
    if isinstance(feats, Mapping) and "cost" in feats:
        try:
            return max(0, min(99, int(round(float(feats["cost"])))))
        except (TypeError, ValueError):
            return None
    return None


def _is_manual_skill_hint(hint: Any | None) -> bool:
    if hint is None:
        return False
    loadout = getattr(hint, "loadout", None)
    if loadout is None:
        return False
    feats = getattr(loadout, "features", None)
    if isinstance(feats, Mapping):
        return float(feats.get("is_manual", 0.0)) >= 0.5
    return False


def compile_battle_action_plan(
    *,
    stage_id: str,
    stage_code: str,
    squad: Sequence[ClearSquadMember],
    placements: Sequence[Any],
    sim_result: Any | None = None,
    retreat_policies: Mapping[tuple[int, int], str] | None = None,
    skill_timings: Mapping[tuple[int, int], str] | None = None,
    practice_mode: bool = True,
    challenge_mode: bool = False,
    mutation_kind: MutationKind = "baseline",
    mutation_note: str = "",
    affects_squad_label: bool = True,
    simplex_clear_prob: float | None = None,
    info_gain: float = 0.0,
    source_query_id: str = "",
    include_skill_actions: bool = True,
) -> BattleActionPlan:
    """Compile a squad, tile placements, and optional `BattleSimResult` into a `BattleActionPlan`.

    When `sim_result` is provided, extracts exact deploy/retreat timestamps, kill thresholds,
    DP triggers, and manual skill activation moments from `sim_result.events` and `sim_result.frames`.
    """
    norm_placements, hint_by_rc = _normalize_placements(placements)
    retreat_map = dict(retreat_policies or {})
    skill_map = dict(skill_timings or {})

    placement_by_rc: dict[tuple[int, int], ClearPlacement] = {
        (p.row, p.col): p for p in norm_placements
    }

    frames = list(getattr(sim_result, "frames", ()) or ()) if sim_result is not None else []
    events = list(getattr(sim_result, "events", ()) or ()) if sim_result is not None else []

    # Collect timed candidate actions so deploys, skills, and retreats interleave in chronological order.
    timed_entries: list[tuple[float, int, PlannedAction]] = []
    seen_deploy_rcs: set[tuple[int, int]] = set()

    # 1. Extract DEPLOY / REDEPLOY / RETREAT from simulation event log when present.
    for ev_idx, ev in enumerate(events):
        ev_kind = str(getattr(ev, "kind", "")).upper()
        ev_time = max(0.0, float(getattr(ev, "time_sec", 0.0)))
        pos = getattr(ev, "pos", None)
        if not isinstance(pos, (tuple, list)) or len(pos) != 2:
            continue
        rc = (int(pos[0]), int(pos[1]))
        pl = placement_by_rc.get(rc)
        if pl is None:
            continue

        snap = _nearest_snapshot(frames, ev_time)
        snap_kills = int(getattr(snap, "killed", 0)) if snap is not None else None
        snap_dp = int(getattr(snap, "dp", 0)) if snap is not None else None
        est_cost = _estimate_unit_cost(hint_by_rc.get(rc))

        if ev_kind in ("DEPLOY", "REDEPLOY"):
            min_dp = est_cost if est_cost is not None else snap_dp
            if min_dp is not None:
                min_dp = max(0, min(99, int(min_dp)))
            seen_deploy_rcs.add(rc)
            timed_entries.append(
                (
                    ev_time,
                    0,
                    PlannedAction(
                        step_id=0,
                        kind="deploy",
                        char_id=pl.char_id,
                        row=pl.row,
                        col=pl.col,
                        direction=pl.direction,
                        trigger=ActionTrigger(
                            min_dp=min_dp,
                            min_kills=snap_kills if snap_kills and snap_kills > 0 else None,
                            min_elapsed_sec=round(ev_time, 1) if ev_time > 0.5 else None,
                        ),
                        skill_timing=skill_map.get(rc, "auto"),
                        retreat_policy=retreat_map.get(rc, "auto"),
                        note=str(getattr(ev, "detail", ""))[:80],
                    ),
                )
            )
        elif ev_kind == "RETREAT":
            timed_entries.append(
                (
                    ev_time,
                    2,
                    PlannedAction(
                        step_id=0,
                        kind="retreat",
                        char_id=pl.char_id,
                        row=pl.row,
                        col=pl.col,
                        direction=pl.direction,
                        trigger=ActionTrigger(
                            min_kills=snap_kills if snap_kills and snap_kills > 0 else None,
                            min_elapsed_sec=round(ev_time, 1),
                        ),
                        retreat_policy=retreat_map.get(rc, "auto"),
                        note=str(getattr(ev, "detail", "퇴각"))[:80],
                    ),
                )
            )

    # 2. Ensure every planned placement has a deploy action even if simulation ended early or wasn't run.
    fallback_time = max((t for t, _, _ in timed_entries), default=0.0)
    for pl in norm_placements:
        rc = (pl.row, pl.col)
        if rc in seen_deploy_rcs:
            continue
        fallback_time += 2.0
        est_cost = _estimate_unit_cost(hint_by_rc.get(rc))
        timed_entries.append(
            (
                fallback_time,
                0,
                PlannedAction(
                    step_id=0,
                    kind="deploy",
                    char_id=pl.char_id,
                    row=pl.row,
                    col=pl.col,
                    direction=pl.direction,
                    trigger=ActionTrigger(min_dp=est_cost),
                    skill_timing=skill_map.get(rc, "auto"),
                    retreat_policy=retreat_map.get(rc, "auto"),
                    note="배치 순서 기반 기본 트리거",
                ),
            )
        )

    # 3. Extract manual skill activations from frame transitions (False -> True).
    if include_skill_actions and frames:
        prev_active: dict[tuple[int, int], bool] = {}
        skill_counts: dict[tuple[int, int], int] = {}
        for fr in frames:
            t_sec = max(0.0, float(getattr(fr, "time_sec", 0.0)))
            kills = int(getattr(fr, "killed", 0))
            for ally in getattr(fr, "allies", ()) or ():
                if bool(getattr(ally, "is_token", False)):
                    continue
                rc = (int(getattr(ally, "row", -1)), int(getattr(ally, "col", -1)))
                pl = placement_by_rc.get(rc)
                if pl is None:
                    continue
                is_active = bool(getattr(ally, "skill_active", False))
                was_active = prev_active.get(rc, False)
                prev_active[rc] = is_active
                if not (is_active and not was_active):
                    continue
                # Emit explicit manual skill tap only for manual skills (or explicitly scheduled non-auto skills)
                hint = hint_by_rc.get(rc)
                if hint is not None and not _is_manual_skill_hint(hint):
                    continue
                if skill_counts.get(rc, 0) >= 6:
                    continue
                skill_counts[rc] = skill_counts.get(rc, 0) + 1
                timed_entries.append(
                    (
                        t_sec,
                        1,
                        PlannedAction(
                            step_id=0,
                            kind="skill",
                            char_id=pl.char_id,
                            row=pl.row,
                            col=pl.col,
                            direction=pl.direction,
                            trigger=ActionTrigger(
                                min_kills=kills if kills > 0 else None,
                                min_elapsed_sec=round(t_sec, 1),
                                wait_sp_ready=True,
                            ),
                            skill_timing=skill_map.get(rc, "auto"),
                            note=f"스킬 발동 #{skill_counts[rc]}",
                        ),
                    )
                )

    timed_entries.sort(key=lambda item: (item[0], item[1]))
    final_actions = [
        entry[2].model_copy(update={"step_id": idx})
        for idx, entry in enumerate(timed_entries)
    ]

    return BattleActionPlan(
        stage_id=stage_id,
        stage_code=stage_code,
        practice_mode=practice_mode,
        challenge_mode=challenge_mode,
        mutation_kind=mutation_kind,
        mutation_note=mutation_note,
        affects_squad_label=affects_squad_label,
        squad=list(squad),
        placements=norm_placements,
        actions=final_actions,
        sim_expectation=_extract_sim_expectation(sim_result),
        simplex_clear_prob=simplex_clear_prob,
        info_gain=max(0.0, float(info_gain)),
        source_query_id=source_query_id,
    )
