"""Optional CLI subcommands (`adb-check`, `auto-run`) registered when `addons/autoplay` is installed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.ml.clear_records import ClearRecordStore
from src.core.config import EXPERIMENT_QUEUE_FILE, SIM_VS_REAL_LOG_FILE
from src.sim.stage import StageRepository


def _cmd_adb_check(args: argparse.Namespace) -> int:
    from addons.autoplay.game_controller import AdbController, ControllerError, list_adb_devices

    ctrl = AdbController(serial=args.adb or None, adb_path=args.adb_path or None)
    if args.connect:
        try:
            msg = ctrl.connect(args.connect)
            print(f"ADB 연결 시도 ({args.connect}): {msg}")
        except ControllerError as exc:
            print(f"오류: {exc}", file=sys.stderr)
            return 1

    devices = list_adb_devices(args.adb_path or None)
    if devices:
        print(f"[감지된 ADB 디바이스 {len(devices)}개]")
        for d in devices:
            extra = " ".join(x for x in (d.model, d.product) if x)
            print(f"  - {d.serial:<24} 상태={d.state:<10} {extra}")
    else:
        print("[감지된 ADB 디바이스 없음]")

    report = ctrl.check_health()
    print(f"[상태 점검] ok={report.ok} | serial={report.serial or '-'} | {report.message}")
    return 0 if report.ok else 1


def _cmd_auto_run(args: argparse.Namespace) -> int:
    from addons.autoplay.auto_player import AutoPlayBudget, AutoPlayer
    from addons.autoplay.game_controller import AdbController, ControllerError, DryRunController
    from src.vision.battle_vision import BattleVision
    from src.ml.experiment_mutator import load_experiment_queue

    queue_path = Path(args.queue) if args.queue else EXPERIMENT_QUEUE_FILE
    plans = load_experiment_queue(queue_path)
    if not plans:
        print(f"오류: 실행할 실험 큐가 비어 있거나 파일이 없습니다: {queue_path}", file=sys.stderr)
        return 1

    stage_repo = StageRepository()
    use_dry_run = bool(args.dry_run) or not bool(args.adb or args.connect)
    debug_dir = Path(args.debug_dir) if args.debug_dir else None

    if use_dry_run:
        print("[모드] Dry-Run 오프라인 시뮬레이션 실행 (실제 에뮬레이터 입력·기록 오염 없음)")

        def _synthetic_deck(frame, char_id: str) -> tuple[int, int]:
            h, w = frame.shape[:2]
            slot = abs(hash(char_id)) % 8
            return (int(w * (0.20 + 0.09 * slot)), int(h * 0.90))

        controller = DryRunController()
        battle_t0 = {"start": 0.0}

        def _synthetic_ocr(crop) -> str:
            elapsed = max(0.0, controller.virtual_time_sec - battle_t0["start"])
            h, w = crop.shape[:2]
            if w > h * 1.4:
                kills = min(40, int(elapsed * 0.8))
                return f"{kills}/40"
            return str(min(99, 12 + int(elapsed * 2.0)))

        def _dry_outcome(_frame) -> tuple[bool, int] | None:
            elapsed = max(0.0, controller.virtual_time_sec - battle_t0["start"])
            if elapsed >= 25.0:
                battle_t0["start"] = controller.virtual_time_sec
                return (True, 3)
            return None

        player = AutoPlayer(
            controller,
            stage_repo,
            vision=BattleVision(ocr_reader=_synthetic_ocr),
            record_store=None,
            placement_dataset_path=None,
            sim_vs_real_log_path=Path(args.log_path) if args.log_path else None,
            outcome_detector=_dry_outcome,
            deck_locator=_synthetic_deck,
        )
    else:
        controller = AdbController(serial=args.adb or None, adb_path=args.adb_path or None)
        if args.connect:
            try:
                controller.connect(args.connect)
            except ControllerError as exc:
                print(f"오류: ADB 연결 실패: {exc}", file=sys.stderr)
                return 1
        health = controller.check_health()
        if not health.ok:
            print(f"오류: ADB 상태 점검 실패: {health.message}", file=sys.stderr)
            return 1
        print(f"[모드] ADB 에뮬레이터 실행 ({health.serial}, {health.width}x{health.height})")
        player = AutoPlayer(
            controller,
            stage_repo,
            record_store=ClearRecordStore(),
            sim_vs_real_log_path=Path(args.log_path) if args.log_path else SIM_VS_REAL_LOG_FILE,
        )

    budget = AutoPlayBudget(
        max_experiments=max(1, int(args.max_experiments)),
        practice_only=not bool(args.allow_non_practice),
        max_consecutive_errors=max(1, int(args.max_errors)),
        battle_timeout_sec=float(args.timeout),
        poll_interval_sec=0.25 if use_dry_run else 0.5,
    )
    summary = player.run_experiment_queue(plans, budget=budget, debug_dir=debug_dir)
    print(
        f"[실행 요약] 요청={summary.total_requested} | 정상완료={summary.completed_ok} | "
        f"오류/타임아웃={summary.execution_errors} | 예산스킵={summary.skipped_budget} | "
        f"기록저장={summary.records_saved} | 배치저장={summary.placement_examples_saved} | "
        f"시뮬일치={summary.sim_matches}/{summary.sim_matches + summary.sim_mismatches}"
    )
    if summary.stopped_by_circuit_breaker:
        print("경고: 연속 실행 오류 임계치 도달로 서킷 브레이커가 배치를 중단했습니다.")
    for o in summary.outcomes:
        res_s = (
            f"{'클리어' if o.cleared else '실패'}({o.stars}★)"
            if o.cleared is not None
            else o.status
        )
        err_s = f" | {o.error_detail}" if o.error_detail else ""
        print(
            f"  - {o.stage_code:<8} [{o.mutation_kind:<18}] {res_s:<14} "
            f"steps={o.executed_steps}/{o.total_steps} dur={o.duration_sec:.1f}s{err_s}"
        )
    return 0


def register_cli(sub: argparse._SubParsersAction) -> None:
    """Register optional autoplay subcommands onto Stonefish's CLI parser."""
    p_adb = sub.add_parser(
        "adb-check",
        help="[선택 애드온] 연결된 안드로이드 에뮬레이터 ADB 상태·해상도·캡처 점검",
    )
    p_adb.add_argument("--adb", default="", help="대상 ADB 디바이스 시리얼 (예: 127.0.0.1:16384)")
    p_adb.add_argument("--connect", default="", help="사전 `adb connect` 할 에뮬레이터 주소")
    p_adb.add_argument("--adb-path", default="", help="사용자 지정 adb 실행 파일 경로")
    p_adb.set_defaults(func=_cmd_adb_check)

    p_ar = sub.add_parser(
        "auto-run",
        help="[선택 애드온] 실험 큐를 에뮬레이터(ADB) 또는 오프라인 Dry-Run으로 실행",
    )
    p_ar.add_argument("--queue", default="", help=f"실험 큐 JSONL 경로 (기본 {EXPERIMENT_QUEUE_FILE})")
    p_ar.add_argument("--dry-run", action="store_true", help="실제 입력 없이 오프라인 Dry-Run 검증 실행")
    p_ar.add_argument("--adb", default="", help="대상 ADB 디바이스 시리얼 (미지정 시 안전을 위해 Dry-Run)")
    p_ar.add_argument("--connect", default="", help="사전 `adb connect` 할 에뮬레이터 주소")
    p_ar.add_argument("--adb-path", default="", help="사용자 지정 adb 실행 파일 경로")
    p_ar.add_argument("--max-experiments", type=int, default=10, help="최대 실행 실험 수 (기본 10)")
    p_ar.add_argument("--allow-non-practice", action="store_true", help="비연습 모드 실험 허용")
    p_ar.add_argument("--max-errors", type=int, default=3, help="연속 오류 시 중단 임계치 (기본 3)")
    p_ar.add_argument("--timeout", type=float, default=240.0, help="전투당 제한 시간(초, 기본 240)")
    p_ar.add_argument("--debug-dir", default="", help="Dry-Run 제스처 오버레이 PNG 저장 디렉터리")
    p_ar.add_argument("--log-path", default="", help=f"Sim-vs-Real 로그 경로 (기본 {SIM_VS_REAL_LOG_FILE})")
    p_ar.set_defaults(func=_cmd_auto_run)
