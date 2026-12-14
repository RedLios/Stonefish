"""Autonomous emulator battle runner with execution integrity verification and self-play data collection.

Executes `BattleActionPlan` queues over a `GameController` (`AdbController` for live 1280x720
Android emulators, or `DryRunController` for offline verification), enforces resource budgets
and a circuit breaker, verifies execution integrity so controller/vision hiccups never corrupt
training records, and stores verified outcomes into:
  1. `ClearRecordStore` under an isolated `auto_selfplay` contributor shard (when `affects_squad_label=True`)
  2. `placement_dataset.jsonl` (`source="auto_selfplay"`) for Placement Transformer learning
  3. `sim_vs_real_log.jsonl` comparing `BattleSimResult` forecasts against live outcomes

Headless-safe: pure Python + OpenCV + NumPy + Pydantic, zero PyQt5 dependency.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np

from src.sim.action_plan import BattleActionPlan, PlannedAction
from src.vision.battle_tracker import BattleDeckTracker, BattleMapHomography
from src.vision.battle_vision import BattleVision, LiveBattleHudState
from src.ml.clear_records import ClearRecord, ClearRecordStore
from src.core.config import PLACEMENT_DATASET_FILE, SIM_VS_REAL_LOG_FILE
from addons.autoplay.game_controller import ControllerError, DryRunController, GameController
from src.vision.live_monitor import (
    ScreenKind,
    classify_arknights_screen,
    parse_battle_outcome_from_words,
)
from src.ml.placement_transformer import (
    PlacementExample,
    PlacementSampleUnit,
    save_placement_examples,
)
from src.sim.stage import StageProfile, StageRepository

AUTO_SELFPLAY_CONTRIBUTOR_ID = "auto_selfplay"
AUTO_SELFPLAY_CONTRIBUTOR_NAME = "자율 변형 실험 (Emulator)"

OutcomeStatus = Literal["ok", "execution_error", "timeout", "budget_skipped", "aborted"]
OutcomeDetectorFn = Callable[[np.ndarray], tuple[bool, int] | None]
DeckLocatorFn = Callable[[np.ndarray, str], tuple[int, int] | None]


@dataclass(frozen=True)
class AutoPlayBudget:
    """Resource and safety guardrails for an autonomous emulator experiment batch."""

    max_experiments: int = 10
    practice_only: bool = True
    max_sanity_spend: int = 0
    max_consecutive_errors: int = 3
    battle_timeout_sec: float = 240.0
    poll_interval_sec: float = 0.5
    max_deploy_card_retries: int = 4
    use_pause_on_deploy: bool = True
    require_full_deploy_integrity: bool = True
    tap_result_continue: bool = True


@dataclass(frozen=True)
class BattleExecutionOutcome:
    """Structured result and telemetry of executing one `BattleActionPlan`."""

    plan_id: str
    stage_id: str
    stage_code: str
    mutation_kind: str
    status: OutcomeStatus
    cleared: bool | None = None
    stars: int = 0
    executed_steps: int = 0
    total_steps: int = 0
    deployed_chars: tuple[str, ...] = ()
    actual_leaks: int = 0
    duration_sec: float = 0.0
    sim_expected_cleared: bool | None = None
    sim_expected_stars: int | None = None
    sim_matched: bool | None = None
    recorded_clear_id: str = ""
    recorded_placement_example: bool = False
    error_detail: str = ""

    def to_sim_vs_real_dict(self) -> dict:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "plan_id": self.plan_id,
            "stage_id": self.stage_id,
            "stage_code": self.stage_code,
            "mutation_kind": self.mutation_kind,
            "status": self.status,
            "actual_cleared": self.cleared,
            "actual_stars": self.stars,
            "actual_leaks": self.actual_leaks,
            "duration_sec": round(float(self.duration_sec), 2),
            "executed_steps": self.executed_steps,
            "total_steps": self.total_steps,
            "sim_expected_cleared": self.sim_expected_cleared,
            "sim_expected_stars": self.sim_expected_stars,
            "sim_matched": self.sim_matched,
            "recorded_clear_id": self.recorded_clear_id,
            "recorded_placement_example": self.recorded_placement_example,
            "error_detail": self.error_detail,
        }


@dataclass(frozen=True)
class AutoPlayBatchSummary:
    """Aggregate report returned after running a queue of mutated experiments."""

    total_requested: int
    completed_ok: int
    execution_errors: int
    skipped_budget: int
    records_saved: int
    placement_examples_saved: int
    sim_matches: int
    sim_mismatches: int
    stopped_by_circuit_breaker: bool
    outcomes: list[BattleExecutionOutcome] = field(default_factory=list)


def _default_outcome_detector(frame_bgr: np.ndarray) -> tuple[bool, int] | None:
    """Detect Victory (1..3 stars) or Defeat on a live frame using `live_monitor`."""
    try:
        cls = classify_arknights_screen(frame_bgr)
        if cls.kind != ScreenKind.BATTLE_RESULT:
            return None
        parsed = parse_battle_outcome_from_words(cls.ocr_words, frame_bgr)
        if parsed is None:
            return None
        return (bool(parsed.cleared), int(parsed.stars))
    except Exception:
        return None


def _trigger_satisfied(
    action: PlannedAction,
    hud: LiveBattleHudState,
    elapsed_sec: float,
    *,
    sp_ready: bool = False,
) -> bool:
    trig = action.trigger
    if trig.min_elapsed_sec is not None and elapsed_sec + 1e-6 < float(trig.min_elapsed_sec):
        return False
    if trig.min_dp is not None:
        if hud.dp is None:
            # Fallback to elapsed time only if OCR cannot read DP and an explicit time trigger exists
            if trig.min_elapsed_sec is None:
                return False
        elif hud.dp < int(trig.min_dp):
            return False
    if trig.min_kills is not None:
        if hud.kills is None:
            if trig.min_elapsed_sec is None:
                return False
        elif hud.kills < int(trig.min_kills):
            return False
    if trig.wait_sp_ready and action.kind == "skill":
        if not sp_ready and trig.min_elapsed_sec is None:
            return False
    return True


def _append_sim_vs_real_log(outcome: BattleExecutionOutcome, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(outcome.to_sim_vs_real_dict(), ensure_ascii=False) + "\n")


class AutoPlayer:
    """Closed-loop Arknights emulator battle executor and verified data collector."""

    def __init__(
        self,
        controller: GameController,
        stage_repo: StageRepository,
        *,
        vision: BattleVision | None = None,
        record_store: ClearRecordStore | None = None,
        placement_dataset_path: Path | None = PLACEMENT_DATASET_FILE,
        sim_vs_real_log_path: Path | None = SIM_VS_REAL_LOG_FILE,
        outcome_detector: OutcomeDetectorFn | None = None,
        deck_locator: DeckLocatorFn | None = None,
        contributor_id: str = AUTO_SELFPLAY_CONTRIBUTOR_ID,
        contributor_name: str = AUTO_SELFPLAY_CONTRIBUTOR_NAME,
    ) -> None:
        self.controller = controller
        self.stage_repo = stage_repo
        self.vision = vision or BattleVision()
        self.record_store = record_store
        self.placement_dataset_path = (
            Path(placement_dataset_path) if placement_dataset_path is not None else None
        )
        self.sim_vs_real_log_path = (
            Path(sim_vs_real_log_path) if sim_vs_real_log_path is not None else None
        )
        self._outcome_detector = outcome_detector or _default_outcome_detector
        self._custom_deck_locator = deck_locator
        self.contributor_id = contributor_id
        self.contributor_name = contributor_name

    def _clock_now(self) -> float:
        if isinstance(self.controller, DryRunController):
            return float(self.controller.virtual_time_sec)
        return time.monotonic()

    def _build_deck_locator(self, plan: BattleActionPlan) -> DeckLocatorFn:
        if self._custom_deck_locator is not None:
            return self._custom_deck_locator
        tracker = BattleDeckTracker(plan.squad)

        def _locate(frame_bgr: np.ndarray, char_id: str) -> tuple[int, int] | None:
            visible = tracker.identify_visible_deck(frame_bgr)
            for box, matched_cid, _conf in visible:
                if matched_cid == char_id:
                    x, y, w, h = box
                    return (int(x + w // 2), int(y + h // 2))
            return None

        return _locate

    def _persist_verified_outcome(
        self,
        plan: BattleActionPlan,
        *,
        cleared: bool,
        stars: int,
        actual_leaks: int,
        duration_sec: float,
    ) -> tuple[str, bool]:
        """Store verified battle results into ClearRecordStore (when squad-eligible) and Placement dataset."""
        recorded_clear_id = ""
        recorded_placement = False

        if plan.affects_squad_label and self.record_store is not None:
            note_parts = [f"mutation={plan.mutation_kind}"]
            if plan.mutation_note:
                note_parts.append(plan.mutation_note)
            if plan.sim_expectation is not None:
                note_parts.append(
                    f"sim={'clear' if plan.sim_expectation.cleared else 'fail'}({plan.sim_expectation.stars}★)"
                )
            fail_reason = ""
            if not cleared:
                fail_reason = "초반 코스트/누수" if actual_leaks > 0 and duration_sec < 45.0 else "배치/화력 총량 부족"
            rec = ClearRecord(
                stage_id=plan.stage_id,
                stage_code=plan.stage_code,
                squad=list(plan.squad),
                cleared=bool(cleared),
                stars=int(stars) if cleared else 0,
                challenge_mode=plan.challenge_mode,
                auto_stable=bool(cleared and stars == 3),
                fail_reason=fail_reason,
                query_id=plan.source_query_id or plan.plan_id,
                source="auto_selfplay",
                notes=" | ".join(note_parts),
                placements=list(plan.placements),
                contributor_id=self.contributor_id,
                contributor_name=self.contributor_name,
            )
            saved = self.record_store.add(rec)
            recorded_clear_id = saved.record_id

        if plan.placements and self.placement_dataset_path is not None:
            member_by_cid = {m.char_id: m for m in plan.squad}
            units = tuple(
                PlacementSampleUnit(
                    char_id=p.char_id,
                    skill_slot=member_by_cid[p.char_id].skill_slot if p.char_id in member_by_cid else 1,
                    phase=member_by_cid[p.char_id].phase if p.char_id in member_by_cid else 2,
                    level=member_by_cid[p.char_id].level if p.char_id in member_by_cid else 90,
                    role_tag="근거리/딜러",
                    row=p.row,
                    col=p.col,
                    direction=p.direction,
                    pre_deployed=False,
                )
                for p in sorted(plan.placements, key=lambda item: item.order)
            )
            score = (100.0 if stars == 3 else (78.0 if stars == 2 else 60.0)) if cleared else max(0.0, 20.0 - 4.0 * actual_leaks)
            example = PlacementExample(
                stage_id=plan.stage_id,
                stage_code=plan.stage_code,
                units=units,
                cleared=bool(cleared),
                stars=int(stars) if cleared else 0,
                leaks=max(0, int(actual_leaks)),
                total_score=round(score, 2),
                source="auto_selfplay",
            )
            save_placement_examples([example], self.placement_dataset_path, append=True)
            recorded_placement = True

        return recorded_clear_id, recorded_placement

    def execute_battle_plan(
        self,
        plan: BattleActionPlan,
        *,
        stage: StageProfile | None = None,
        budget: AutoPlayBudget | None = None,
        debug_overlay_path: Path | None = None,
    ) -> BattleExecutionOutcome:
        """Execute one `BattleActionPlan` inside an active battle and verify execution integrity."""
        cfg = budget or AutoPlayBudget()
        sim_exp = plan.sim_expectation

        if cfg.practice_only and not plan.practice_mode:
            return BattleExecutionOutcome(
                plan_id=plan.plan_id,
                stage_id=plan.stage_id,
                stage_code=plan.stage_code,
                mutation_kind=plan.mutation_kind,
                status="budget_skipped",
                total_steps=len(plan.actions),
                sim_expected_cleared=sim_exp.cleared if sim_exp else None,
                sim_expected_stars=sim_exp.stars if sim_exp else None,
                error_detail="practice_only 예산 설정으로 비연습 작전을 건너뛰었습니다.",
            )

        stage_obj = stage or self.stage_repo.load_stage(plan.stage_id)
        deck_locator = self._build_deck_locator(plan)
        start_t = self._clock_now()

        try:
            first_frame = self.controller.capture_frame()
        except ControllerError as exc:
            return BattleExecutionOutcome(
                plan_id=plan.plan_id,
                stage_id=plan.stage_id,
                stage_code=plan.stage_code,
                mutation_kind=plan.mutation_kind,
                status="execution_error",
                total_steps=len(plan.actions),
                sim_expected_cleared=sim_exp.cleared if sim_exp else None,
                sim_expected_stars=sim_exp.stars if sim_exp else None,
                error_detail=f"초기 화면 캡처 실패: {exc}",
            )

        homography = BattleMapHomography.calibrate_from_frame(first_frame, stage_obj)
        actions = list(plan.actions)
        step_idx = 0
        deployed_chars: list[str] = []
        failed_deploy_chars: list[str] = []
        card_miss_streak = 0
        initial_lp: int | None = None
        min_lp: int | None = None
        detected_outcome: tuple[bool, int] | None = None
        exec_error = ""

        while True:
            elapsed = max(0.0, self._clock_now() - start_t)
            if elapsed > cfg.battle_timeout_sec:
                break

            try:
                frame = first_frame if (elapsed == 0.0 and step_idx == 0) else self.controller.capture_frame()
            except ControllerError as exc:
                exec_error = f"전투 중 캡처 실패: {exc}"
                break

            outcome = self._outcome_detector(frame)
            if outcome is not None:
                detected_outcome = outcome
                if cfg.tap_result_continue:
                    try:
                        self.controller.tap_result_continue()
                    except ControllerError:
                        pass
                break

            hud = self.vision.read_hud(frame, timestamp=elapsed)
            if hud.life_points is not None:
                if initial_lp is None:
                    initial_lp = hud.life_points
                min_lp = hud.life_points if min_lp is None else min(min_lp, hud.life_points)

            if step_idx < len(actions):
                act = actions[step_idx]
                tile_xy: tuple[int, int] | None = None
                if act.row is not None and act.col is not None:
                    sx, sy = homography.tile_to_screen(float(act.row), float(act.col))
                    tile_xy = (int(round(sx)), int(round(sy)))

                sp_ready = False
                if act.kind == "skill" and act.trigger.wait_sp_ready and tile_xy is not None:
                    sp_ready = self.vision.detect_skill_ready_near(frame, tile_xy)

                if _trigger_satisfied(act, hud, elapsed, sp_ready=sp_ready):
                    try:
                        if act.kind == "deploy" and tile_xy is not None:
                            card_xy = deck_locator(frame, act.char_id)
                            if card_xy is None:
                                card_miss_streak += 1
                                if card_miss_streak >= cfg.max_deploy_card_retries:
                                    failed_deploy_chars.append(act.char_id)
                                    exec_error = f"배치 덱에서 오퍼레이터 카드를 찾지 못함: {act.char_id}"
                                    break
                                self.controller.sleep(cfg.poll_interval_sec)
                                continue
                            card_miss_streak = 0
                            self.controller.deploy_operator(
                                card_xy,
                                tile_xy,
                                act.direction,
                                use_pause=cfg.use_pause_on_deploy,
                                label=f"deploy:{act.char_id}",
                            )
                            deployed_chars.append(act.char_id)
                        elif act.kind == "skill" and tile_xy is not None:
                            skill_btn, _ = self.vision.detect_selected_unit_buttons(frame, tile_xy)
                            self.controller.trigger_skill(
                                tile_xy,
                                skill_button_xy=skill_btn,
                                label=f"skill:{act.char_id}",
                            )
                        elif act.kind == "retreat" and tile_xy is not None:
                            _, retreat_btn = self.vision.detect_selected_unit_buttons(frame, tile_xy)
                            self.controller.retreat_unit(
                                tile_xy,
                                retreat_button_xy=retreat_btn,
                                label=f"retreat:{act.char_id}",
                            )
                        elif act.kind == "speed_toggle":
                            self.controller.toggle_speed()
                        elif act.kind == "pause_toggle":
                            self.controller.toggle_pause()
                        step_idx += 1
                        continue
                    except ControllerError as exc:
                        exec_error = f"제스처 실행 오류 (step {act.step_id}, {act.kind}): {exc}"
                        break

            self.controller.sleep(cfg.poll_interval_sec)

        duration = max(0.0, self._clock_now() - start_t)
        actual_leaks = (
            max(0, int(initial_lp - min_lp))
            if (initial_lp is not None and min_lp is not None)
            else 0
        )

        if debug_overlay_path is not None and isinstance(self.controller, DryRunController):
            self.controller.render_debug_overlay(first_frame, output_path=debug_overlay_path)

        # Determine integrity & final status
        planned_deploys = len(plan.deploy_actions())
        if exec_error:
            status: OutcomeStatus = "execution_error"
            cleared_val: bool | None = None
            stars_val = 0
        elif detected_outcome is None:
            status = "timeout"
            cleared_val = None
            stars_val = 0
            exec_error = f"전투 종료 화면 미감지 (제한 시간 {cfg.battle_timeout_sec:.0f}초 초과)"
        else:
            cleared_val, stars_val = detected_outcome
            # Guard against false negative records if intended deploys didn't execute before defeat
            if (
                not cleared_val
                and cfg.require_full_deploy_integrity
                and failed_deploy_chars
                and len(deployed_chars) < planned_deploys
            ):
                status = "execution_error"
                exec_error = f"배치 미완료 상태로 패배 (미탐지: {', '.join(failed_deploy_chars)})"
            else:
                status = "ok"

        sim_matched: bool | None = None
        if status == "ok" and cleared_val is not None and sim_exp is not None:
            sim_matched = bool(cleared_val) == bool(sim_exp.cleared)

        rec_id = ""
        rec_pl = False
        if status == "ok" and cleared_val is not None:
            rec_id, rec_pl = self._persist_verified_outcome(
                plan,
                cleared=cleared_val,
                stars=stars_val,
                actual_leaks=actual_leaks,
                duration_sec=duration,
            )

        outcome_obj = BattleExecutionOutcome(
            plan_id=plan.plan_id,
            stage_id=plan.stage_id,
            stage_code=plan.stage_code,
            mutation_kind=plan.mutation_kind,
            status=status,
            cleared=cleared_val,
            stars=stars_val,
            executed_steps=step_idx,
            total_steps=len(actions),
            deployed_chars=tuple(deployed_chars),
            actual_leaks=actual_leaks,
            duration_sec=round(duration, 2),
            sim_expected_cleared=sim_exp.cleared if sim_exp else None,
            sim_expected_stars=sim_exp.stars if sim_exp else None,
            sim_matched=sim_matched,
            recorded_clear_id=rec_id,
            recorded_placement_example=rec_pl,
            error_detail=exec_error,
        )
        if self.sim_vs_real_log_path is not None:
            _append_sim_vs_real_log(outcome_obj, self.sim_vs_real_log_path)
        return outcome_obj

    def run_experiment_queue(
        self,
        plans: Sequence[BattleActionPlan],
        *,
        budget: AutoPlayBudget | None = None,
        debug_dir: Path | None = None,
        stage_lookup: dict[str, StageProfile] | None = None,
    ) -> AutoPlayBatchSummary:
        """Execute a prioritized queue of `BattleActionPlan`s with budget & circuit-breaker guards."""
        cfg = budget or AutoPlayBudget()
        outcomes: list[BattleExecutionOutcome] = []
        consecutive_errors = 0
        executed_count = 0
        stopped_by_cb = False

        for plan in plans:
            if executed_count >= cfg.max_experiments:
                break
            if cfg.practice_only and not plan.practice_mode:
                outcomes.append(
                    BattleExecutionOutcome(
                        plan_id=plan.plan_id,
                        stage_id=plan.stage_id,
                        stage_code=plan.stage_code,
                        mutation_kind=plan.mutation_kind,
                        status="budget_skipped",
                        total_steps=len(plan.actions),
                        error_detail="practice_only 정책에 따라 건너뜀",
                    )
                )
                continue

            overlay_path = (
                Path(debug_dir) / f"{plan.stage_code}_{plan.plan_id}_overlay.png"
                if debug_dir is not None
                else None
            )
            stage_obj = stage_lookup.get(plan.stage_id) if stage_lookup else None
            outcome = self.execute_battle_plan(
                plan,
                stage=stage_obj,
                budget=cfg,
                debug_overlay_path=overlay_path,
            )
            outcomes.append(outcome)
            executed_count += 1

            if outcome.status == "ok":
                consecutive_errors = 0
            elif outcome.status in ("execution_error", "timeout"):
                consecutive_errors += 1
                if consecutive_errors >= cfg.max_consecutive_errors:
                    stopped_by_cb = True
                    break

        return AutoPlayBatchSummary(
            total_requested=len(plans),
            completed_ok=sum(1 for o in outcomes if o.status == "ok"),
            execution_errors=sum(1 for o in outcomes if o.status in ("execution_error", "timeout")),
            skipped_budget=sum(1 for o in outcomes if o.status == "budget_skipped"),
            records_saved=sum(1 for o in outcomes if bool(o.recorded_clear_id)),
            placement_examples_saved=sum(1 for o in outcomes if o.recorded_placement_example),
            sim_matches=sum(1 for o in outcomes if o.sim_matched is True),
            sim_mismatches=sum(1 for o in outcomes if o.sim_matched is False),
            stopped_by_circuit_breaker=stopped_by_cb,
            outcomes=outcomes,
        )
