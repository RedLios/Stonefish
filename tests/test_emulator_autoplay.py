"""Offline unit & integration tests for the emulator-centered autoplay and self-mutating collector."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from addons.autoplay.auto_player import (
    AUTO_SELFPLAY_CONTRIBUTOR_ID,
    AutoPlayBudget,
    AutoPlayer,
)
from addons.autoplay.game_controller import (
    AdbController,
    ControllerError,
    DryRunController,
    parse_adb_devices_output,
)
from src.sim.action_plan import (
    ActionTrigger,
    BattleActionPlan,
    PlannedAction,
    SimExpectation,
    compile_battle_action_plan,
)
from src.vision.battle_vision import (
    BattleVision,
    parse_dp_text,
    parse_kills_text,
    parse_life_text,
)
from src.ml.clear_records import ClearPlacement, ClearRecord, ClearRecordStore, ClearSquadMember
from src.ml.copilot import export_action_plan_to_copilot
from src.ml.experiment_mutator import (
    ExperimentMutator,
    MutationConfig,
    load_experiment_queue,
    save_experiment_queue,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.core.operator_names import OperatorNameIndex
from src.ml.placement_transformer import load_placement_examples
from src.core.roster import UserRoster
from src.sim.stage import (
    StageEnemySummary,
    StageProfile,
    StageRepository,
    StageTileCell,
    StageTileSummary,
)


def _make_synthetic_stage() -> StageProfile:
    grid: list[list[StageTileCell]] = []
    for r in range(5):
        row_cells: list[StageTileCell] = []
        for c in range(7):
            if (r, c) == (2, 0):
                key, buildable, height, mask = "tile_start", "NONE", "LOWLAND", "ALL"
            elif (r, c) == (2, 6):
                key, buildable, height, mask = "tile_end", "NONE", "LOWLAND", "ALL"
            elif r == 2:
                key, buildable, height, mask = "tile_road", "MELEE", "LOWLAND", "ALL"
            else:
                key, buildable, height, mask = "tile_wall", "RANGED", "HIGHLAND", "FLY_ONLY"
            row_cells.append(
                StageTileCell(
                    row=r,
                    col=c,
                    tile_key=key,
                    buildable_type=buildable,
                    height_type=height,
                    passable_mask=mask,
                )
            )
        grid.append(row_cells)
    return StageProfile(
        stage_id="test_stage_1",
        code="T-1",
        name="테스트 스테이지",
        level_id="obt/main/level_test_01",
        danger_level="Lv.1",
        tiles=StageTileSummary(
            rows=5,
            cols=7,
            total_tiles=35,
            melee_tiles=5,
            ranged_tiles=28,
            spawn_tiles=1,
            goal_tiles=1,
        ),
        enemies=StageEnemySummary(total_enemies=10),
        tile_grid=grid,
    )


# ------------------------------------------------------------------ 1. Action Plan & Copilot Export
def test_compile_action_plan_from_sim_events_and_frames():
    squad = [
        ClearSquadMember(char_id="char_501_durin", skill_slot=0, phase=0, level=30),
        ClearSquadMember(char_id="char_124_kroos", skill_slot=1, phase=1, level=55),
    ]
    placements = [
        ClearPlacement(char_id="char_501_durin", row=1, col=2, direction=1, order=0),
        ClearPlacement(char_id="char_124_kroos", row=3, col=4, direction=3, order=1),
    ]
    sim_res = SimpleNamespace(
        cleared=True,
        stars=3,
        leaked_count=0,
        ally_deaths=0,
        enemies_killed=20,
        total_enemies=20,
        duration_sec=62.5,
        bottleneck_summary_kr="안정 클리어",
        events=[
            SimpleNamespace(time_sec=4.0, kind="DEPLOY", actor="두린", pos=(1, 2), detail="배치"),
            SimpleNamespace(time_sec=11.2, kind="DEPLOY", actor="크루스", pos=(3, 4), detail="배치"),
            SimpleNamespace(time_sec=45.0, kind="RETREAT", actor="두린", pos=(1, 2), detail="라인종료퇴각"),
        ],
        frames=[
            SimpleNamespace(
                time_sec=4.0,
                dp=12.0,
                killed=0,
                allies=(SimpleNamespace(row=1, col=2, is_token=False, skill_active=False),),
            ),
            SimpleNamespace(
                time_sec=11.2,
                dp=15.0,
                killed=3,
                allies=(
                    SimpleNamespace(row=1, col=2, is_token=False, skill_active=False),
                    SimpleNamespace(row=3, col=4, is_token=False, skill_active=False),
                ),
            ),
            SimpleNamespace(
                time_sec=25.0,
                dp=30.0,
                killed=9,
                allies=(
                    SimpleNamespace(row=1, col=2, is_token=False, skill_active=False),
                    SimpleNamespace(row=3, col=4, is_token=False, skill_active=True),
                ),
            ),
            SimpleNamespace(time_sec=45.0, dp=52.0, killed=17, allies=()),
        ],
    )

    plan = compile_battle_action_plan(
        stage_id="main_01-07",
        stage_code="1-7",
        squad=squad,
        placements=placements,
        sim_result=sim_res,
        mutation_kind="frontier",
        mutation_note="기준선 테스트",
    )

    kinds = [a.kind for a in plan.actions]
    assert kinds == ["deploy", "deploy", "skill", "retreat"]
    assert plan.actions[0].char_id == "char_501_durin"
    assert plan.actions[0].trigger.min_dp == 12
    assert plan.actions[1].trigger.min_kills == 3
    assert plan.actions[2].kind == "skill"
    assert plan.actions[2].trigger.wait_sp_ready is True
    assert plan.actions[3].kind == "retreat"
    assert plan.actions[3].trigger.min_kills == 17
    assert plan.sim_expectation is not None
    assert plan.sim_expectation.cleared is True
    assert len(plan.experiment_signature()) == 16

    # Copilot JSON export includes Deploy, Skill, Retreat & triggers
    stage = _make_synthetic_stage()
    names = OperatorNameIndex(
        {
            "char_501_durin": {"kr": "두린", "en": "Durin", "cn": "杜林"},
            "char_124_kroos": {"kr": "크루스", "en": "Kroos", "cn": "克洛丝"},
        }
    )
    cop = export_action_plan_to_copilot(plan, stage, names=names)
    assert [a["type"] for a in cop["actions"]] == ["Deploy", "Deploy", "Skill", "Retreat"]
    assert cop["actions"][0]["costs"] == 12
    assert cop["actions"][3]["kills"] == 17


# ------------------------------------------------------------------ 2. Game Controllers (DryRun + ADB)
def test_dry_run_controller_gestures_scaling_and_overlay(tmp_path: Path):
    ctrl = DryRunController(width=1920, height=1080)
    assert ctrl.scale_point(640, 360) == (960, 540)

    ctrl.deploy_operator((300, 960), (960, 540), direction=0, use_pause=True, label="deploy:test")
    ctrl.trigger_skill((960, 540), label="skill:test")
    ctrl.retreat_unit((960, 540), label="retreat:test")

    labels = [g.label for g in ctrl.gestures]
    assert labels[0] == "pause_toggle"
    assert any(":place" in lb for lb in labels)
    face_g = next(g for g in ctrl.gestures if ":face_Right" in g.label)
    assert face_g.x2 > face_g.x1 and face_g.y2 == face_g.y1
    assert labels[3] == "pause_toggle"
    assert "skill:test:activate" in labels
    assert "retreat:test:confirm" in labels
    assert ctrl.virtual_time_sec > 0.5

    overlay_path = tmp_path / "debug_overlay.png"
    img = ctrl.render_debug_overlay(output_path=overlay_path)
    assert img.shape == (1080, 1920, 3)
    assert overlay_path.exists() and overlay_path.stat().st_size > 1000


def test_adb_controller_parsing_and_mocked_commands(monkeypatch: pytest.MonkeyPatch):
    devices = parse_adb_devices_output(
        "List of devices attached\n"
        "127.0.0.1:16384\tdevice product:cancro model:MuMu12\n"
        "emulator-5554\toffline\n"
    )
    assert len(devices) == 2
    assert devices[0].serial == "127.0.0.1:16384"
    assert devices[0].state == "device"
    assert devices[0].model == "MuMu12"

    # Encode a valid 1280x720 synthetic PNG
    sample = np.full((720, 1280, 3), 64, dtype=np.uint8)
    ok, png_buf = cv2.imencode(".png", sample)
    assert ok
    png_bytes = png_buf.tobytes()

    calls: list[list[str]] = []

    def fake_run(cmd, capture_output=True, timeout=8.0, check=False, **kwargs):
        calls.append(list(cmd))
        if "screencap" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=png_bytes, stderr=b"")
        if "wm" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"Physical size: 720x1280\n", stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr("addons.autoplay.game_controller.subprocess.run", fake_run)
    ctrl = AdbController(serial="127.0.0.1:16384", adb_path="adb")
    assert ctrl.probe_resolution() == (1280, 720)
    frame = ctrl.capture_frame()
    assert frame.shape == (720, 1280, 3)
    ctrl.tap(100, 200)
    ctrl.drag(100, 200, 300, 400, duration_ms=220)
    assert any("tap" in c for c in calls)
    assert any("swipe" in c for c in calls)

    # Error path raises ControllerError cleanly
    def fake_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"device offline")

    monkeypatch.setattr("addons.autoplay.game_controller.subprocess.run", fake_fail)
    with pytest.raises(ControllerError):
        ctrl.tap(10, 10)


# ------------------------------------------------------------------ 3. Battle HUD Vision
def test_battle_vision_parsers_and_visual_detectors():
    assert parse_dp_text("DP 24") == 24
    assert parse_dp_text("O8") == 8
    assert parse_kills_text("12 / 40") == (12, 40)
    assert parse_kills_text("7/25") == (7, 25)
    assert parse_life_text("3") == 3

    vision = BattleVision(ocr_reader=lambda _crop: "15/30")
    frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
    assert vision.detect_paused(frame) is False
    assert vision.detect_2x_speed(frame) is False

    # Draw crimson pause banner in center ROI
    paused_frame = frame.copy()
    paused_frame[320:400, 460:820] = (25, 25, 220)  # vivid BGR red
    assert vision.detect_paused(paused_frame) is True

    # Draw bright cyan 2x highlight in speed ROI (0.848..0.916, 0.014..0.105)
    speed_frame = frame.copy()
    speed_frame[20:65, 1100:1160] = (230, 210, 40)  # bright cyan in BGR
    assert vision.detect_2x_speed(speed_frame) is True

    # Draw gold SP-ready emblem above tile (640, 400)
    sp_frame = frame.copy()
    sp_frame[335:365, 625:655] = (15, 185, 245)  # vivid gold/orange BGR
    assert vision.detect_skill_ready_near(sp_frame, (640, 400)) is True
    assert vision.detect_skill_ready_near(frame, (640, 400)) is False

    # Draw cyan skill button (right) and red retreat button (upper-left) around (640, 400)
    btn_frame = frame.copy()
    cv2.circle(btn_frame, (760, 370), 22, (240, 200, 30), -1)  # cyan skill
    cv2.circle(btn_frame, (540, 310), 22, (20, 20, 230), -1)   # red retreat
    sk_xy, rt_xy = vision.detect_selected_unit_buttons(btn_frame, (640, 400))
    assert sk_xy is not None and abs(sk_xy[0] - 760) <= 5 and abs(sk_xy[1] - 370) <= 5
    assert rt_xy is not None and abs(rt_xy[0] - 540) <= 5 and abs(rt_xy[1] - 310) <= 5


# ------------------------------------------------------------------ 4. AutoPlayer Closed-Loop & Guards
def test_auto_player_executes_verifies_and_isolates_records(tmp_path: Path):
    stage = _make_synthetic_stage()
    repo = SimpleNamespace(load_stage=lambda _sid: stage)

    squad_plan = BattleActionPlan(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        practice_mode=True,
        mutation_kind="squad_ablation",
        mutation_note="1명 축소 테스트",
        affects_squad_label=True,
        squad=[ClearSquadMember(char_id="char_501_durin", skill_slot=0, phase=0, level=30)],
        placements=[ClearPlacement(char_id="char_501_durin", row=1, col=2, direction=1, order=0)],
        actions=[
            PlannedAction(
                step_id=0,
                kind="deploy",
                char_id="char_501_durin",
                row=1,
                col=2,
                direction=1,
                trigger=ActionTrigger(min_dp=10),
            ),
            PlannedAction(
                step_id=1,
                kind="retreat",
                char_id="char_501_durin",
                row=1,
                col=2,
                trigger=ActionTrigger(min_kills=5),
            ),
        ],
        sim_expectation=SimExpectation(cleared=True, stars=3),
    )

    placement_only_plan = squad_plan.model_copy(
        update={
            "plan_id": "plan_place_mut",
            "mutation_kind": "direction_rotate",
            "affects_squad_label": False,
        }
    )

    non_practice_plan = squad_plan.model_copy(
        update={"plan_id": "plan_non_practice", "practice_mode": False}
    )

    ctrl = DryRunController(width=1280, height=720)
    store = ClearRecordStore(tmp_path / "contributors")
    pl_file = tmp_path / "placement_dataset.jsonl"
    sim_log = tmp_path / "sim_vs_real.jsonl"

    # Scripted HUD OCR & battle victory after 4 seconds of virtual time per battle
    battle_start = {"t": 0.0}

    def fake_ocr(crop: np.ndarray) -> str:
        elapsed = ctrl.virtual_time_sec - battle_start["t"]
        h, w = crop.shape[:2]
        if w > h * 1.4:
            return f"{min(10, int(elapsed * 4))}/10"
        return str(min(99, 10 + int(elapsed * 5)))

    def fake_outcome(_frame: np.ndarray) -> tuple[bool, int] | None:
        if (ctrl.virtual_time_sec - battle_start["t"]) >= 3.5:
            battle_start["t"] = ctrl.virtual_time_sec
            return (True, 3)
        return None

    player = AutoPlayer(
        ctrl,
        repo,  # type: ignore[arg-type]
        vision=BattleVision(ocr_reader=fake_ocr),
        record_store=store,
        placement_dataset_path=pl_file,
        sim_vs_real_log_path=sim_log,
        outcome_detector=fake_outcome,
        deck_locator=lambda _f, _cid: (400, 650),
    )

    summary = player.run_experiment_queue(
        [squad_plan, placement_only_plan, non_practice_plan],
        budget=AutoPlayBudget(max_experiments=5, practice_only=True, poll_interval_sec=0.25),
        debug_dir=tmp_path / "overlays",
    )

    assert summary.completed_ok == 2
    assert summary.skipped_budget == 1
    assert summary.execution_errors == 0
    assert summary.records_saved == 1  # Only squad_plan saved to ClearRecordStore!
    assert summary.placement_examples_saved == 2  # Both saved to placement dataset!
    assert summary.sim_matches == 2
    assert summary.stopped_by_circuit_breaker is False

    # Verify isolated contributor shard & placement dataset & sim_vs_real log
    all_records = store.load_all()
    assert len(all_records) == 1
    assert all_records[0].contributor_id == AUTO_SELFPLAY_CONTRIBUTOR_ID
    assert all_records[0].source == "auto_selfplay"

    pl_examples = load_placement_examples(pl_file)
    assert len(pl_examples) == 2
    assert all(ex.source == "auto_selfplay" for ex in pl_examples)

    log_lines = [json.loads(line) for line in sim_log.read_text(encoding="utf-8").splitlines()]
    assert len(log_lines) == 2
    assert all(entry["sim_matched"] is True for entry in log_lines)
    assert len(list((tmp_path / "overlays").glob("*.png"))) == 2


def test_auto_player_integrity_filter_and_circuit_breaker(tmp_path: Path):
    stage = _make_synthetic_stage()
    repo = SimpleNamespace(load_stage=lambda _sid: stage)

    plans = [
        BattleActionPlan(
            plan_id=f"plan_err_{i}",
            stage_id=stage.stage_id,
            stage_code=stage.code,
            practice_mode=True,
            squad=[ClearSquadMember(char_id="char_501_durin", skill_slot=0, phase=0, level=30)],
            placements=[ClearPlacement(char_id="char_501_durin", row=1, col=2, direction=1, order=0)],
            actions=[
                PlannedAction(
                    step_id=0,
                    kind="deploy",
                    char_id="char_501_durin",
                    row=1,
                    col=2,
                    direction=1,
                    trigger=ActionTrigger(min_dp=0),
                )
            ],
        )
        for i in range(4)
    ]

    ctrl = DryRunController()
    store = ClearRecordStore(tmp_path / "contributors")
    pl_file = tmp_path / "placement_dataset.jsonl"
    sim_log = tmp_path / "sim_vs_real.jsonl"

    # Card is never found in deck -> must trigger execution_error, zero records saved, circuit breaker trips at 2!
    player = AutoPlayer(
        ctrl,
        repo,  # type: ignore[arg-type]
        vision=BattleVision(ocr_reader=lambda _c: "20"),
        record_store=store,
        placement_dataset_path=pl_file,
        sim_vs_real_log_path=sim_log,
        outcome_detector=lambda _f: None,
        deck_locator=lambda _f, _cid: None,
    )

    summary = player.run_experiment_queue(
        plans,
        budget=AutoPlayBudget(
            max_experiments=4,
            max_consecutive_errors=2,
            max_deploy_card_retries=2,
            poll_interval_sec=0.1,
        ),
    )

    assert summary.stopped_by_circuit_breaker is True
    assert summary.execution_errors == 2
    assert summary.completed_ok == 0
    assert summary.records_saved == 0
    assert summary.placement_examples_saved == 0
    assert store.load_all() == []
    assert not pl_file.exists()


# ------------------------------------------------------------------ 5. ExperimentMutator Integration (Real Artifacts)
def test_experiment_mutator_generates_diverse_deduped_queue(tmp_path: Path):
    from src.ml.active_learner import ActiveLearningController
    from src.ml.placement_transformer import PlacementModelManager
    from src.ml.squad_transformer import SimplexModelManager

    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    # Isolate from live records/*.pt checkpoints so queue generation is reproducible
    advisor = ActiveLearningController(
        engine,
        repo,
        model_manager=SimplexModelManager(model_path=tmp_path / "simplex_prior.pt"),
        placement_model_manager=PlacementModelManager(model_path=tmp_path / "placement_prior.pt"),
    )
    mutator = ExperimentMutator(engine, repo, advisor=advisor)

    cfg = MutationConfig(
        max_plans_per_stage=6,
        practice_mode=True,
        run_battle_sim=False,  # fast offline check
        optimize_squad_placements=False,
    )
    plans = mutator.generate_stage_experiments("1-7", roster=UserRoster(), config=cfg)
    assert len(plans) >= 3
    kinds = {p.mutation_kind for p in plans}
    assert "frontier" in kinds
    assert any(not p.affects_squad_label for p in plans)
    assert any(p.affects_squad_label for p in plans)
    # All signatures unique
    sigs = [p.experiment_signature() for p in plans]
    assert len(sigs) == len(set(sigs))

    # JSONL persistence roundtrip
    qpath = tmp_path / "queue.jsonl"
    save_experiment_queue(plans, qpath)
    loaded = load_experiment_queue(qpath)
    assert len(loaded) == len(plans)
    assert [p.experiment_signature() for p in loaded] == sigs

    # Existing record deduplicates the frontier squad
    first_squad_plan = next(p for p in plans if p.affects_squad_label)
    existing = [
        ClearRecord(
            stage_id=first_squad_plan.stage_id,
            stage_code=first_squad_plan.stage_code,
            squad=first_squad_plan.squad,
            cleared=True,
            stars=3,
        )
    ]
    plans_after = mutator.generate_stage_experiments(
        "1-7", roster=UserRoster(), existing_records=existing, config=cfg
    )
    assert all(
        not (p.affects_squad_label and p.squad_signature() == first_squad_plan.squad_signature())
        for p in plans_after
    )


# ------------------------------------------------------------------ 6. CLI End-to-End Offline Smoke Test
def test_cli_auto_plan_and_dry_run_end_to_end(tmp_path: Path):
    from src.main import main as cli_main

    queue_file = tmp_path / "exp_queue.jsonl"
    debug_dir = tmp_path / "debug_overlays"

    rc_plan = cli_main(
        [
            "auto-plan",
            "--stage",
            "1-7",
            "--max-per-stage",
            "4",
            "--no-sim",
            "-o",
            str(queue_file),
        ]
    )
    assert rc_plan == 0
    assert queue_file.exists()
    queued = load_experiment_queue(queue_file)
    assert len(queued) >= 2

    rc_run = cli_main(
        [
            "auto-run",
            "--queue",
            str(queue_file),
            "--dry-run",
            "--max-experiments",
            "2",
            "--debug-dir",
            str(debug_dir),
        ]
    )
    assert rc_run == 0
    overlays = list(debug_dir.glob("*.png"))
    assert len(overlays) == 2


# ------------------------------------------------------------------ 7. Safe Edition Isolation Test
def test_safe_mode_without_addons_excludes_autoplay_cli_and_works_cleanly():
    import sys

    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "sys.modules['addons'] = None\n"
        "sys.modules['addons.autoplay'] = None\n"
        "sys.modules['addons.autoplay.cli'] = None\n"
        "import src.sim.action_plan, src.ml.experiment_mutator, src.vision.battle_vision, src.main\n"
        "parser = src.main.build_parser()\n"
        "sub_actions = [a for a in parser._actions if hasattr(a, 'choices') and isinstance(a.choices, dict)]\n"
        "cmds = set().union(*(a.choices.keys() for a in sub_actions))\n"
        "assert 'auto-plan' in cmds, 'Safe core must keep auto-plan'\n"
        "assert 'adb-check' not in cmds, 'Safe core must not register adb-check'\n"
        "assert 'auto-run' not in cmds, 'Safe core must not register auto-run'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
