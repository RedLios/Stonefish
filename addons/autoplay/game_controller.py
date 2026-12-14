"""Emulator-first Arknights input & capture controller (`AdbController` + `DryRunController`).

Targets 1280x720 Android emulators (MuMu Player 12, LDPlayer, BlueStacks, etc.) via ADB
so autonomous self-play runs completely in the background without hijacking the host mouse.
Includes `DryRunController` for 100% offline end-to-end testing and visual overlay debugging.

Headless-safe: pure Python + OpenCV + NumPy, zero PyQt5 dependency.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from src.core.geometry import DIR_VECTORS

CANONICAL_W = 1280
CANONICAL_H = 720

_DIR_LABELS = ("Right", "Down", "Left", "Up")


class ControllerError(RuntimeError):
    """Raised when an emulator/ADB command fails or the device disconnects."""


@dataclass(frozen=True)
class ArknightsUIAnchors:
    """Canonical 1280x720 UI coordinates for Arknights battle & menu interactions.

    All coordinates are automatically scaled by `GameController.scale_point()` when the
    connected emulator uses a different 16:9 resolution (e.g. 1920x1080 or 1600x900).
    """

    pause_button: tuple[int, int] = (1216, 48)
    speed_button: tuple[int, int] = (1128, 48)
    settings_button: tuple[int, int] = (64, 48)
    stage_start_button: tuple[int, int] = (1160, 650)
    practice_toggle_button: tuple[int, int] = (1015, 650)
    squad_start_button: tuple[int, int] = (1115, 515)
    result_continue_button: tuple[int, int] = (640, 620)
    retreat_stage_confirm: tuple[int, int] = (860, 505)
    # Fallback relative offsets (in 1280x720 px) when radial buttons aren't vision-detected
    operator_skill_offset: tuple[int, int] = (135, -35)
    operator_retreat_offset: tuple[int, int] = (-115, -105)
    deploy_swipe_distance: int = 165


@dataclass(frozen=True)
class GestureRecord:
    """Recorded low-level or high-level gesture emitted by a `GameController`."""

    kind: str  # "tap" | "drag" | "deploy" | "skill" | "retreat" | "pause" | "speed"
    x1: int
    y1: int
    x2: int = 0
    y2: int = 0
    duration_ms: int = 0
    direction: int = -1
    label: str = ""
    timestamp: float = 0.0


@dataclass(frozen=True)
class AdbDeviceInfo:
    """One Android emulator/device entry returned by `adb devices -l`."""

    serial: str
    state: str
    model: str = ""
    product: str = ""


@dataclass(frozen=True)
class AdbHealthReport:
    """Diagnostic status for an ADB emulator connection."""

    ok: bool
    adb_path: str
    serial: str
    width: int = 0
    height: int = 0
    is_standard_16_9: bool = False
    capture_ok: bool = False
    capture_ms: float = 0.0
    message: str = ""


class GameController(ABC):
    """Abstract emulator/game control backend shared by `AdbController` and `DryRunController`."""

    def __init__(
        self,
        *,
        anchors: ArknightsUIAnchors | None = None,
        width: int = CANONICAL_W,
        height: int = CANONICAL_H,
    ) -> None:
        self.anchors = anchors or ArknightsUIAnchors()
        self._width = max(1, int(width))
        self._height = max(1, int(height))

    @property
    def resolution(self) -> tuple[int, int]:
        return (self._width, self._height)

    def scale_point(self, cx: float, cy: float) -> tuple[int, int]:
        """Scale a canonical 1280x720 coordinate to the active device resolution."""
        sx = self._width / float(CANONICAL_W)
        sy = self._height / float(CANONICAL_H)
        x = int(round(cx * sx))
        y = int(round(cy * sy))
        x = max(0, min(self._width - 1, x))
        y = max(0, min(self._height - 1, y))
        return (x, y)

    def scale_delta(self, dx: float, dy: float) -> tuple[int, int]:
        sx = self._width / float(CANONICAL_W)
        sy = self._height / float(CANONICAL_H)
        return (int(round(dx * sx)), int(round(dy * sy)))

    @abstractmethod
    def capture_frame(self) -> np.ndarray:
        """Capture the current game frame as a BGR uint8 OpenCV image."""

    @abstractmethod
    def tap(self, x: int, y: int, *, hold_ms: int = 40, label: str = "") -> None:
        """Tap device pixel `(x, y)`."""

    @abstractmethod
    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 240,
        label: str = "",
    ) -> None:
        """Drag smoothly from `(x1, y1)` to `(x2, y2)` in device pixels."""

    @abstractmethod
    def sleep(self, seconds: float) -> None:
        """Wait `seconds` (real sleep for ADB, virtual clock advance for DryRun)."""

    # ------------------------------------------------------------------ High-Level Arknights Gestures
    def tap_canonical(self, cx: float, cy: float, *, label: str = "") -> None:
        x, y = self.scale_point(cx, cy)
        self.tap(x, y, label=label)

    def toggle_pause(self) -> None:
        self.tap_canonical(*self.anchors.pause_button, label="pause_toggle")

    def toggle_speed(self) -> None:
        self.tap_canonical(*self.anchors.speed_button, label="speed_toggle")

    def tap_stage_start(self, *, practice: bool = True) -> None:
        if practice:
            self.tap_canonical(*self.anchors.practice_toggle_button, label="practice_toggle")
            self.sleep(0.25)
        self.tap_canonical(*self.anchors.stage_start_button, label="stage_start")

    def tap_squad_start(self) -> None:
        self.tap_canonical(*self.anchors.squad_start_button, label="squad_start")

    def tap_result_continue(self) -> None:
        self.tap_canonical(*self.anchors.result_continue_button, label="result_continue")

    def deploy_operator(
        self,
        card_xy: tuple[int, int],
        tile_xy: tuple[int, int],
        direction: int,
        *,
        use_pause: bool = True,
        drag_ms: int = 260,
        swipe_ms: int = 180,
        label: str = "",
    ) -> None:
        """Execute Arknights' 2-step deployment gesture: card -> tile drag, then facing swipe."""
        direction = int(direction) % 4
        # `geometry.DIR_VECTORS` uses (d_col, d_row): Right=(1, 0), Down=(0, 1), Left=(-1, 0), Up=(0, -1)
        d_col, d_row = DIR_VECTORS[direction]
        swipe_dist_x, swipe_dist_y = self.scale_delta(
            d_col * self.anchors.deploy_swipe_distance,
            d_row * self.anchors.deploy_swipe_distance,
        )
        tx, ty = int(tile_xy[0]), int(tile_xy[1])
        end_x = max(0, min(self._width - 1, tx + swipe_dist_x))
        end_y = max(0, min(self._height - 1, ty + swipe_dist_y))

        tag = label or f"deploy:{_DIR_LABELS[direction]}"
        if use_pause:
            self.toggle_pause()
            self.sleep(0.15)

        self.drag(int(card_xy[0]), int(card_xy[1]), tx, ty, duration_ms=drag_ms, label=f"{tag}:place")
        self.sleep(0.18)
        self.drag(tx, ty, end_x, end_y, duration_ms=swipe_ms, label=f"{tag}:face_{_DIR_LABELS[direction]}")
        self.sleep(0.12)

        if use_pause:
            self.toggle_pause()
            self.sleep(0.10)

    def trigger_skill(
        self,
        tile_xy: tuple[int, int],
        *,
        skill_button_xy: tuple[int, int] | None = None,
        label: str = "",
    ) -> None:
        """Tap a deployed operator and activate its manual skill."""
        tx, ty = int(tile_xy[0]), int(tile_xy[1])
        tag = label or "skill"
        self.tap(tx, ty, label=f"{tag}:select")
        self.sleep(0.22)
        if skill_button_xy is not None:
            bx, by = int(skill_button_xy[0]), int(skill_button_xy[1])
        else:
            dx, dy = self.scale_delta(*self.anchors.operator_skill_offset)
            bx = max(0, min(self._width - 1, tx + dx))
            by = max(0, min(self._height - 1, ty + dy))
        self.tap(bx, by, label=f"{tag}:activate")
        self.sleep(0.12)

    def retreat_unit(
        self,
        tile_xy: tuple[int, int],
        *,
        retreat_button_xy: tuple[int, int] | None = None,
        label: str = "",
    ) -> None:
        """Tap a deployed operator and retreat it from the battlefield."""
        tx, ty = int(tile_xy[0]), int(tile_xy[1])
        tag = label or "retreat"
        self.tap(tx, ty, label=f"{tag}:select")
        self.sleep(0.22)
        if retreat_button_xy is not None:
            bx, by = int(retreat_button_xy[0]), int(retreat_button_xy[1])
        else:
            dx, dy = self.scale_delta(*self.anchors.operator_retreat_offset)
            bx = max(0, min(self._width - 1, tx + dx))
            by = max(0, min(self._height - 1, ty + dy))
        self.tap(bx, by, label=f"{tag}:confirm")
        self.sleep(0.12)


class DryRunController(GameController):
    """Offline controller that logs every gesture and renders visual debug overlays.

    Accepts either a fixed frame, a sequence of scripted frames, or a frame provider
    callback `(call_index, virtual_time_sec) -> np.ndarray` so full autonomous battles can
    be tested headlessly with zero emulator or real-time waiting.
    """

    def __init__(
        self,
        *,
        frames: Sequence[np.ndarray] | None = None,
        frame_provider: Callable[[int, float], np.ndarray] | None = None,
        width: int = CANONICAL_W,
        height: int = CANONICAL_H,
        anchors: ArknightsUIAnchors | None = None,
    ) -> None:
        if frames and len(frames) > 0:
            fh, fw = frames[0].shape[:2]
            width, height = fw, fh
        super().__init__(anchors=anchors, width=width, height=height)
        self._frames = list(frames) if frames else []
        self._frame_provider = frame_provider
        self._capture_idx = 0
        self.virtual_time_sec: float = 0.0
        self.gestures: list[GestureRecord] = []

    def capture_frame(self) -> np.ndarray:
        idx = self._capture_idx
        self._capture_idx += 1
        if self._frame_provider is not None:
            frame = self._frame_provider(idx, self.virtual_time_sec)
            self._height, self._width = frame.shape[:2]
            return frame.copy()
        if self._frames:
            frame = self._frames[min(idx, len(self._frames) - 1)]
            self._height, self._width = frame.shape[:2]
            return frame.copy()
        return np.full((self._height, self._width, 3), 24, dtype=np.uint8)

    def tap(self, x: int, y: int, *, hold_ms: int = 40, label: str = "") -> None:
        self.gestures.append(
            GestureRecord(
                kind="tap",
                x1=int(x),
                y1=int(y),
                duration_ms=int(hold_ms),
                label=label,
                timestamp=round(self.virtual_time_sec, 3),
            )
        )
        self.virtual_time_sec += max(0.02, hold_ms / 1000.0)

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 240,
        label: str = "",
    ) -> None:
        self.gestures.append(
            GestureRecord(
                kind="drag",
                x1=int(x1),
                y1=int(y1),
                x2=int(x2),
                y2=int(y2),
                duration_ms=int(duration_ms),
                label=label,
                timestamp=round(self.virtual_time_sec, 3),
            )
        )
        self.virtual_time_sec += max(0.05, duration_ms / 1000.0)

    def sleep(self, seconds: float) -> None:
        self.virtual_time_sec += max(0.0, float(seconds))

    def render_debug_overlay(
        self,
        base_frame: np.ndarray | None = None,
        *,
        output_path: Path | None = None,
    ) -> np.ndarray:
        """Draw all recorded taps and drag arrows onto `base_frame` for offline coordinate verification."""
        if base_frame is not None:
            canvas = base_frame.copy()
        else:
            canvas = np.full((self._height, self._width, 3), 28, dtype=np.uint8)

        for idx, g in enumerate(self.gestures):
            if g.kind == "tap":
                color = (0, 215, 255) if "skill" in g.label else (0, 165, 255)
                cv2.circle(canvas, (g.x1, g.y1), 12, color, 2, cv2.LINE_AA)
                cv2.circle(canvas, (g.x1, g.y1), 3, color, -1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    f"#{idx} {g.label}",
                    (g.x1 + 14, max(18, g.y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            elif g.kind == "drag":
                is_face = ":face_" in g.label
                color = (255, 230, 60) if is_face else (80, 240, 110)
                cv2.arrowedLine(
                    canvas,
                    (g.x1, g.y1),
                    (g.x2, g.y2),
                    color,
                    2,
                    cv2.LINE_AA,
                    tipLength=0.18,
                )
                cv2.putText(
                    canvas,
                    f"#{idx} {g.label}",
                    (g.x2 + 8, max(18, g.y2 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", canvas)
            if ok:
                out.write_bytes(buf.tobytes())
        return canvas


# ------------------------------------------------------------------ ADB Discovery & Emulator Controller
_COMMON_WINDOWS_ADB_PATHS: tuple[str, ...] = (
    r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
    r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    r"C:\Program Files\Netease\MuMu Player 12\shell\adb.exe",
    r"C:\LDPlayer\LDPlayer9\adb.exe",
    r"C:\LDPlayer\LDPlayer4.0\adb.exe",
    r"D:\LDPlayer\LDPlayer9\adb.exe",
    r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe",
)


def find_adb_executable(explicit_path: str | None = None) -> str | None:
    """Locate an `adb` binary from explicit path, env `ADB_PATH`, PATH, or emulator installs."""
    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_adb = os.environ.get("ADB_PATH")
    if env_adb:
        candidates.append(env_adb)
    which_adb = shutil.which("adb")
    if which_adb:
        candidates.append(which_adb)
    candidates.extend(_COMMON_WINDOWS_ADB_PATHS)

    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return str(p)
    return None


def parse_adb_devices_output(stdout: str) -> list[AdbDeviceInfo]:
    """Parse `adb devices -l` text into structured `AdbDeviceInfo` records."""
    devices: list[AdbDeviceInfo] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("List of devices") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        model = ""
        product = ""
        for tok in parts[2:]:
            if tok.startswith("model:"):
                model = tok.split(":", 1)[1]
            elif tok.startswith("product:"):
                product = tok.split(":", 1)[1]
        devices.append(AdbDeviceInfo(serial=serial, state=state, model=model, product=product))
    return devices


def list_adb_devices(adb_path: str | None = None, *, timeout_sec: float = 5.0) -> list[AdbDeviceInfo]:
    """Return all ADB emulator/device entries currently visible to `adb devices -l`."""
    exe = find_adb_executable(adb_path)
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "devices", "-l"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    return parse_adb_devices_output(proc.stdout)


class AdbController(GameController):
    """Android Emulator controller powered by ADB (`screencap` + `input tap/swipe`)."""

    def __init__(
        self,
        serial: str | None = None,
        *,
        adb_path: str | None = None,
        command_timeout_sec: float = 8.0,
        anchors: ArknightsUIAnchors | None = None,
        auto_probe_resolution: bool = False,
    ) -> None:
        super().__init__(anchors=anchors, width=CANONICAL_W, height=CANONICAL_H)
        self.adb_path = find_adb_executable(adb_path) or "adb"
        self.serial = serial or ""
        self.command_timeout_sec = float(command_timeout_sec)
        self.gestures: list[GestureRecord] = []
        if auto_probe_resolution and self.serial:
            self.probe_resolution()

    def _base_cmd(self) -> list[str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def _run_bytes(self, args: Sequence[str], *, timeout_sec: float | None = None) -> bytes:
        cmd = [*self._base_cmd(), *args]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout_sec or self.command_timeout_sec,
                check=False,
            )
        except FileNotFoundError as exc:
            raise ControllerError(f"ADB 실행 파일을 찾을 수 없습니다: {self.adb_path}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ControllerError(f"ADB 명령 시간 초과: {' '.join(args)}") from exc
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ControllerError(f"ADB 명령 실패 ({proc.returncode}): {err or ' '.join(args)}")
        return proc.stdout

    def connect(self, address: str) -> str:
        """Connect to a networked emulator endpoint (e.g. MuMu `127.0.0.1:16384` or `127.0.0.1:5555`)."""
        out = self._run_bytes(["connect", address]).decode("utf-8", errors="replace").strip()
        if not self.serial:
            self.serial = address
        return out

    def probe_resolution(self) -> tuple[int, int]:
        """Query `wm size` (handling landscape orientation) and update controller resolution."""
        out = self._run_bytes(["shell", "wm", "size"]).decode("utf-8", errors="replace")
        w, h = CANONICAL_W, CANONICAL_H
        for line in reversed(out.splitlines()):
            if "x" in line and ":" in line:
                dims = line.split(":", 1)[1].strip().split("x")
                if len(dims) == 2 and dims[0].isdigit() and dims[1].isdigit():
                    a, b = int(dims[0]), int(dims[1])
                    # Arknights runs strictly in landscape orientation
                    w, h = max(a, b), min(a, b)
                    break
        self._width, self._height = w, h
        return (w, h)

    def check_health(self) -> AdbHealthReport:
        """Run a full non-destructive diagnostic check on the ADB emulator connection."""
        exe = find_adb_executable(self.adb_path)
        if not exe:
            return AdbHealthReport(
                ok=False,
                adb_path=self.adb_path,
                serial=self.serial,
                message="ADB 실행 파일이 시스템 PATH나 기본 에뮬레이터 경로에 없습니다.",
            )
        self.adb_path = exe
        devices = list_adb_devices(exe)
        online = [d for d in devices if d.state == "device"]
        if not self.serial:
            if not online:
                return AdbHealthReport(
                    ok=False,
                    adb_path=exe,
                    serial="",
                    message="연결된 온라인 ADB 에뮬레이터가 없습니다. 에뮬레이터 ADB 디버깅을 활성화하세요.",
                )
            self.serial = online[0].serial
        elif not any(d.serial == self.serial and d.state == "device" for d in devices):
            return AdbHealthReport(
                ok=False,
                adb_path=exe,
                serial=self.serial,
                message=f"지정한 ADB 시리얼 '{self.serial}'이 온라인 상태가 아닙니다.",
            )

        t0 = time.perf_counter()
        try:
            frame = self.capture_frame()
        except ControllerError as exc:
            return AdbHealthReport(
                ok=False,
                adb_path=exe,
                serial=self.serial,
                message=f"화면 캡처 실패: {exc}",
            )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        h, w = frame.shape[:2]
        self._width, self._height = w, h
        ratio = w / float(max(1, h))
        is_16_9 = abs(ratio - (16.0 / 9.0)) <= 0.03
        msg = (
            f"정상 연결 ({w}x{h}, 캡처 {dt_ms}ms)"
            if is_16_9
            else f"연결 성공했으나 권장 비율(16:9, 1280x720)이 아닙니다: 현재 {w}x{h}"
        )
        return AdbHealthReport(
            ok=True,
            adb_path=exe,
            serial=self.serial,
            width=w,
            height=h,
            is_standard_16_9=is_16_9,
            capture_ok=True,
            capture_ms=dt_ms,
            message=msg,
        )

    def capture_frame(self) -> np.ndarray:
        raw = self._run_bytes(["exec-out", "screencap", "-p"])
        if not raw:
            raise ControllerError("ADB screencap이 빈 바이트를 반환했습니다.")
        # Handle occasional CRLF translation on legacy Windows ADB builds
        if raw[:8] != b"\x89PNG\r\n\x1a\n" and b"\r\r\n" in raw[:32]:
            raw = raw.replace(b"\r\n", b"\n")
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ControllerError("ADB screencap PNG 디코딩에 실패했습니다.")
        self._height, self._width = frame.shape[:2]
        return frame

    def tap(self, x: int, y: int, *, hold_ms: int = 40, label: str = "") -> None:
        ix, iy = max(0, int(x)), max(0, int(y))
        self._run_bytes(["shell", "input", "tap", str(ix), str(iy)])
        self.gestures.append(
            GestureRecord(kind="tap", x1=ix, y1=iy, duration_ms=int(hold_ms), label=label, timestamp=time.time())
        )

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 240,
        label: str = "",
    ) -> None:
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = max(0, int(x2)), max(0, int(y2))
        dur = max(60, int(duration_ms))
        self._run_bytes(
            ["shell", "input", "swipe", str(ix1), str(iy1), str(ix2), str(iy2), str(dur)]
        )
        self.gestures.append(
            GestureRecord(
                kind="drag",
                x1=ix1,
                y1=iy1,
                x2=ix2,
                y2=iy2,
                duration_ms=dur,
                label=label,
                timestamp=time.time(),
            )
        )

    def sleep(self, seconds: float) -> None:
        if seconds > 0.0:
            time.sleep(float(seconds))
