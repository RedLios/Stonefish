"""Stage 1 Live Arknights Window Monitor (read-only screen capture).

Monitors a running Arknights window (Google Play Games PC, MuMu, LDPlayer,
BlueStacks, scrcpy, or full screen) strictly via read-only pixel capture:

  1. Operator Roster screen (`ROSTER_LIST`):
     Automatically extracts newly visible operators, promotion phase (E0/E1/E2),
     and level via `src/roster_scanner.py` and merges them into the local-only
     `UserRoster` (`records/user_roster.json`, Git-ignored).
  2. Battle Preparation screen (`SQUAD_PREP`):
     Detects the stage code (e.g. `CA-5`, `1-7`, `7-18`), challenge mode flag,
     and squad members (names + skill slots when visible, with phase/level synced
     from the user's local `UserRoster`).
  3. Battle Result screen (`BATTLE_RESULT`):
     Detects Victory (`MISSION ACCOMPLISHED` / `작전 성공`, 1~3★) or Defeat
     (`MISSION FAILED` / `작전 실패`) and produces a ready-to-review `LiveRecordDraft`
     combining the captured squad prep and battle outcome.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import ImageGrab

from src.vision.battle_tracker import BattlePlacementTracker
from src.ml.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.core.models import OperatorStats
from src.vision.portrait_matcher import PortraitMatch, PortraitMatcher, get_default_portrait_matcher
from src.core.roster import UserRoster
from src.vision.skill_matcher import SkillIconMatcher, get_default_skill_icon_matcher
from src.vision.roster_scanner import (
    DetectedCard,
    OcrWord,
    OperatorNameMatcher,
    ScannedRosterItem,
    _assign_lines_to_slots,
    _build_stitched_sheet,
    _clamp_phase_level,
    _estimate_card_phase,
    _extract_card_level,
    _find_tesseract_cmd,
    _has_card_full_gold_max_ring,
    _ocr_freeform_words,
    _prep_card_name_strip,
    _run_winrt_ocr_batch,
    _run_winrt_ocr_images,
    _scan_bgr_frames,
    apply_scanned_roster,
    detect_arknights_card_grid,
    is_windows_ocr_available,
)


# ------------------------------------------------------------------ Window Discovery & Process-Isolated Capture (Windows)
@dataclass(frozen=True)
class WindowInfo:
    """A visible desktop window bound to a specific OS process for isolated read-only monitoring."""

    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int
    pid: int = 0
    process_name: str = ""
    is_game_candidate: bool = False

    @property
    def display_label(self) -> str:
        prefix = "[게임 추천] " if self.is_game_candidate else ""
        proc = f" — {self.process_name}" if self.process_name else ""
        pid_s = f" · PID {self.pid}" if self.pid else ""
        return f"{prefix}{self.title}{proc} ({self.width}×{self.height}{pid_s})"


@dataclass(frozen=True)
class ProcessCaptureResult:
    """Structured result of capturing a single locked OS process window."""

    frame: np.ndarray | None
    status: str  # "ok" | "not_found" | "minimized" | "occluded" | "blank"
    hwnd: int = 0
    pid: int = 0
    process_name: str = ""
    method: str = ""  # "printwindow" | "gpu_unobstructed"
    message: str = ""


_GAME_TITLE_KEYWORDS: tuple[str, ...] = (
    "명일방주",
    "arknights",
    "明日方舟",
    "アークナイツ",
    "google play",
    "mumu",
    "ldplayer",
    "bluestacks",
    "nox",
    "scrcpy",
    "memu",
    "wsa",
)

_GAME_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "arknights.exe",
        "crosvm.exe",
        "mumuplayer.exe",
        "mumunxmain.exe",
        "nemuplayer.exe",
        "dnplayer.exe",
        "hd-player.exe",
        "nox.exe",
        "scrcpy.exe",
        "memu.exe",
        "wsaclient.exe",
    }
)

_IGNORE_TITLE_KEYWORDS: tuple[str, ...] = (
    "stonefish",
    "program manager",
    "windows input experience",
    "settings",
    "설정",
)

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_GW_HWNDPREV = 3


def _is_game_window(title: str, process_name: str = "") -> bool:
    tl = title.lower()
    pl = process_name.lower()
    return (pl in _GAME_PROCESS_NAMES) or any(k in tl for k in _GAME_TITLE_KEYWORDS)


def _is_ignored_title(title: str) -> bool:
    tl = title.lower()
    return any(k in tl for k in _IGNORE_TITLE_KEYWORDS)


def _get_hwnd_pid_and_process(hwnd: int) -> tuple[int, str]:
    """Return `(pid, executable_basename)` for a Win32 window handle."""
    if sys.platform != "win32" or not hwnd:
        return (0, "")
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    pid_val = ctypes.wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid_val))
    pid = int(pid_val.value)
    if pid <= 0:
        return (0, "")
    proc_name = ""
    h_proc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if h_proc:
        try:
            buf_len = ctypes.wintypes.DWORD(512)
            buf = ctypes.create_unicode_buffer(512)
            if kernel32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_len)):
                full_p = buf.value.strip()
                if full_p:
                    proc_name = full_p.replace("\\", "/").rsplit("/", 1)[-1]
        finally:
            kernel32.CloseHandle(h_proc)
    return (pid, proc_name)


def list_visible_windows(
    *,
    exclude_hwnds: Iterable[int] = (),
    exclude_pids: Iterable[int] = (),
) -> list[WindowInfo]:
    """List visible top-level Windows desktop windows with PID & process executable names."""
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    excluded_h = set(int(h) for h in exclude_hwnds)
    excluded_p = set(int(p) for p in exclude_pids)
    found: list[WindowInfo] = []

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _cb(hwnd, _lp) -> bool:
        ih = int(hwnd or 0)
        if not ih or ih in excluded_h:
            return True
        if not user32.IsWindowVisible(ih) or user32.IsIconic(ih):
            return True
        length = user32.GetWindowTextLengthW(ih)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(ih, buf, length + 1)
        title = buf.value.strip()
        if not title or _is_ignored_title(title):
            return True

        pid, proc_name = _get_hwnd_pid_and_process(ih)
        if pid in excluded_p:
            return True

        crect = RECT()
        if not user32.GetClientRect(ih, ctypes.byref(crect)):
            return True
        cw = int(crect.right - crect.left)
        ch = int(crect.bottom - crect.top)
        if cw < 240 or ch < 160:
            return True

        pt = POINT(0, 0)
        user32.ClientToScreen(ih, ctypes.byref(pt))
        found.append(
            WindowInfo(
                hwnd=ih,
                title=title,
                left=int(pt.x),
                top=int(pt.y),
                width=cw,
                height=ch,
                pid=pid,
                process_name=proc_name,
                is_game_candidate=_is_game_window(title, proc_name),
            )
        )
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    found.sort(key=lambda w: (0 if w.is_game_candidate else 1, -(w.width * w.height), w.title.lower()))
    return found


def resolve_process_window(
    *,
    hwnd: int = 0,
    pid: int = 0,
    process_name: str = "",
) -> WindowInfo | None:
    """Resolve the active top-level window strictly belonging to the target process."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32

    # 1. Fast path: existing hwnd still alive and belongs to the same PID (if specified)
    if hwnd > 0 and user32.IsWindow(hwnd) and user32.IsWindowVisible(hwnd):
        cur_pid, cur_proc = _get_hwnd_pid_and_process(hwnd)
        if (pid <= 0 or cur_pid == pid) and (not process_name or cur_proc.lower() == process_name.lower()):
            if user32.IsIconic(hwnd):
                return WindowInfo(
                    hwnd=hwnd,
                    title="",
                    left=0,
                    top=0,
                    width=0,
                    height=0,
                    pid=cur_pid,
                    process_name=cur_proc,
                    is_game_candidate=_is_game_window("", cur_proc),
                )

            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            class RECT(ctypes.Structure):
                _fields_ = [
                    ("left", ctypes.c_long),
                    ("top", ctypes.c_long),
                    ("right", ctypes.c_long),
                    ("bottom", ctypes.c_long),
                ]

            crect = RECT()
            if user32.GetClientRect(hwnd, ctypes.byref(crect)):
                cw = int(crect.right - crect.left)
                ch = int(crect.bottom - crect.top)
                if cw >= 200 and ch >= 120:
                    pt = POINT(0, 0)
                    user32.ClientToScreen(hwnd, ctypes.byref(pt))
                    n_len = user32.GetWindowTextLengthW(hwnd)
                    tbuf = ctypes.create_unicode_buffer(max(1, n_len + 1))
                    if n_len > 0:
                        user32.GetWindowTextW(hwnd, tbuf, n_len + 1)
                    return WindowInfo(
                        hwnd=hwnd,
                        title=tbuf.value.strip(),
                        left=int(pt.x),
                        top=int(pt.y),
                        width=cw,
                        height=ch,
                        pid=cur_pid,
                        process_name=cur_proc,
                        is_game_candidate=_is_game_window(tbuf.value.strip(), cur_proc),
                    )

    # 2. Re-attach by exact PID first, then by exact process executable name
    wins = list_visible_windows()
    if pid > 0:
        same_pid = [w for w in wins if w.pid == pid]
        if same_pid:
            return max(same_pid, key=lambda w: w.width * w.height)
    if process_name:
        pl = process_name.lower()
        same_proc = [w for w in wins if w.process_name.lower() == pl]
        if same_proc:
            return max(same_proc, key=lambda w: w.width * w.height)
    return None


def _is_window_unobstructed_in_z_order(
    hwnd: int,
    target_pid: int,
    bbox: tuple[int, int, int, int],
) -> tuple[bool, str]:
    """Check if ANY visible window from another process overlaps `bbox` above `hwnd` in Z-order.

    Returns `(is_clear, blocking_window_desc)`.
    """
    if sys.platform != "win32":
        return (False, "unsupported")
    user32 = ctypes.windll.user32

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    tx1, ty1, tx2, ty2 = bbox
    t_area = max(1, (tx2 - tx1) * (ty2 - ty1))

    cur = user32.GetWindow(int(hwnd), _GW_HWNDPREV)
    steps = 0
    while cur and steps < 256:
        steps += 1
        ih = int(cur)
        if user32.IsWindowVisible(ih) and not user32.IsIconic(ih):
            o_pid, o_proc = _get_hwnd_pid_and_process(ih)
            # Ignore windows belonging to the same game process
            if target_pid <= 0 or o_pid != target_pid:
                # Ignore tiny tool/overlay windows with zero title or minimal size
                n_len = user32.GetWindowTextLengthW(ih)
                if n_len > 0:
                    orect = RECT()
                    if user32.GetWindowRect(ih, ctypes.byref(orect)):
                        ix1 = max(tx1, int(orect.left))
                        iy1 = max(ty1, int(orect.top))
                        ix2 = min(tx2, int(orect.right))
                        iy2 = min(ty2, int(orect.bottom))
                        if ix2 > ix1 and iy2 > iy1:
                            ov_ratio = ((ix2 - ix1) * (iy2 - iy1)) / float(t_area)
                            # Any >2% overlap from another process blocks screen-region grab!
                            if ov_ratio >= 0.02:
                                buf = ctypes.create_unicode_buffer(n_len + 1)
                                user32.GetWindowTextW(ih, buf, n_len + 1)
                                return (False, f"{buf.value.strip()} ({o_proc or '외부 창'})")
        cur = user32.GetWindow(ih, _GW_HWNDPREV)
    return (True, "")


def _capture_hwnd_printwindow(hwnd: int) -> np.ndarray | None:
    """Capture a window's client area via Win32 PrintWindow (strictly isolated to that window)."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", ctypes.wintypes.DWORD),
            ("biWidth", ctypes.c_long),
            ("biHeight", ctypes.c_long),
            ("biPlanes", ctypes.wintypes.WORD),
            ("biBitCount", ctypes.wintypes.WORD),
            ("biCompression", ctypes.wintypes.DWORD),
            ("biSizeImage", ctypes.wintypes.DWORD),
            ("biXPelsPerMeter", ctypes.c_long),
            ("biYPelsPerMeter", ctypes.c_long),
            ("biClrUsed", ctypes.wintypes.DWORD),
            ("biClrImportant", ctypes.wintypes.DWORD),
        ]

    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    crect = RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(crect)):
        return None
    w = int(crect.right - crect.left)
    h = int(crect.bottom - crect.top)
    if w < 100 or h < 80:
        return None

    hwnd_dc = user32.GetDC(hwnd)
    if not hwnd_dc:
        return None
    mfc_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    old_obj = gdi32.SelectObject(mfc_dc, bmp)
    try:
        # PW_CLIENTONLY (1) | PW_RENDERFULLCONTENT (2) = 3
        ok = user32.PrintWindow(hwnd, mfc_dc, 3)
        if not ok:
            ok = user32.PrintWindow(hwnd, mfc_dc, 2)
        if not ok:
            return None
        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0  # BI_RGB
        buf = ctypes.create_string_buffer(w * h * 4)
        got = gdi32.GetDIBits(mfc_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
        if got == 0:
            return None
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
        bgr = arr[:, :, :3].copy()
        return bgr
    finally:
        gdi32.SelectObject(mfc_dc, old_obj)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mfc_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)


def _is_effectively_blank(bgr: np.ndarray | None) -> bool:
    if bgr is None or bgr.size == 0:
        return True
    sample = bgr[::8, ::8]
    return float(sample.mean()) < 2.5 and float(sample.std()) < 1.5


def capture_screen_bgr(bbox: tuple[int, int, int, int] | None = None) -> np.ndarray | None:
    """Capture an explicit screen bbox as a BGR numpy array."""
    if bbox is None:
        return None
    try:
        pil_img = ImageGrab.grab(bbox=bbox, all_screens=True)
        rgb = np.array(pil_img)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            return None
        return cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def capture_process_window(
    *,
    hwnd: int = 0,
    pid: int = 0,
    process_name: str = "",
    prefer_gpu_compat: bool = False,
) -> ProcessCaptureResult:
    """Strictly capture ONLY the target OS process's window — NEVER falls back to full display.

    1. Resolves the active window handle for `(hwnd, pid, process_name)`.
    2. Tries Win32 `PrintWindow` first (captures only that process's compositor surface even
       when partially behind other windows).
    3. If `prefer_gpu_compat=True` or `PrintWindow` yields a blank GPU surface, checks the
       Win32 Z-order first and ONLY grabs the window's exact client bbox if NO other process
       overlaps it (`status="occluded"` otherwise — zero cross-window contamination!).
    """
    win = resolve_process_window(hwnd=hwnd, pid=pid, process_name=process_name)
    if win is None:
        tag = process_name or (f"PID {pid}" if pid else "선택된 창")
        return ProcessCaptureResult(
            frame=None,
            status="not_found",
            pid=pid,
            process_name=process_name,
            message=f"대상 프로세스({tag}) 창을 찾을 수 없습니다 (종료되었거나 재실행 대기 중)",
        )
    if win.width <= 0 or win.height <= 0:
        return ProcessCaptureResult(
            frame=None,
            status="minimized",
            hwnd=win.hwnd,
            pid=win.pid,
            process_name=win.process_name,
            message=f"대상 프로세스({win.process_name or win.title})가 최소화되어 스캔 일시정지 중",
        )

    # 1. Process-isolated PrintWindow (zero bleed from overlapping windows!)
    if not prefer_gpu_compat:
        pw_img = _capture_hwnd_printwindow(win.hwnd)
        if not _is_effectively_blank(pw_img):
            return ProcessCaptureResult(
                frame=pw_img,
                status="ok",
                hwnd=win.hwnd,
                pid=win.pid,
                process_name=win.process_name,
                method="printwindow",
            )

    # 2. GPU-compatible client-rect capture — STRICTLY guarded by Z-order occlusion check!
    bbox = (win.left, win.top, win.left + win.width, win.top + win.height)
    is_clear, blocker = _is_window_unobstructed_in_z_order(win.hwnd, win.pid, bbox)
    if not is_clear:
        return ProcessCaptureResult(
            frame=None,
            status="occluded",
            hwnd=win.hwnd,
            pid=win.pid,
            process_name=win.process_name,
            message=f"다른 창({blocker})이 게임 화면을 가려 오인식 방지 대기 중",
        )

    gpu_img = capture_screen_bgr(bbox=bbox)
    if _is_effectively_blank(gpu_img):
        return ProcessCaptureResult(
            frame=None,
            status="blank",
            hwnd=win.hwnd,
            pid=win.pid,
            process_name=win.process_name,
            message=f"대상 프로세스({win.process_name or win.title}) 화면이 비어 있습니다",
        )
    return ProcessCaptureResult(
        frame=gpu_img,
        status="ok",
        hwnd=win.hwnd,
        pid=win.pid,
        process_name=win.process_name,
        method="gpu_unobstructed",
    )


def capture_window_bgr(hwnd: int, *, prefer_screen_grab: bool = False) -> np.ndarray | None:
    """Backward-compatible helper returning only the captured BGR frame for a single window."""
    if hwnd <= 0:
        return None
    return capture_process_window(hwnd=hwnd, prefer_gpu_compat=prefer_screen_grab).frame


# ------------------------------------------------------------------ Screen Detection Models
class ScreenKind(str, Enum):
    UNKNOWN = "unknown"
    ROSTER_LIST = "roster_list"
    SQUAD_PREP = "squad_prep"
    IN_BATTLE = "in_battle"
    BATTLE_RESULT = "battle_result"
    STAGE_SELECT = "stage_select"
    OTHER_MENU = "other_menu"


SCREEN_KIND_KR: dict[ScreenKind, str] = {
    ScreenKind.UNKNOWN: "대기 / 미분류",
    ScreenKind.ROSTER_LIST: "오퍼레이터 목록",
    ScreenKind.SQUAD_PREP: "전투 편성 대기",
    ScreenKind.IN_BATTLE: "전투 진행 중",
    ScreenKind.BATTLE_RESULT: "전투 결과",
    ScreenKind.STAGE_SELECT: "스테이지 선택",
    ScreenKind.OTHER_MENU: "로비 / 일반 메뉴",
}


@dataclass
class ScreenClassification:
    """Explicit result of classifying which Arknights screen the game is currently showing."""

    kind: ScreenKind
    confidence: float
    reason: str
    cards: list[DetectedCard] = field(default_factory=list)
    ocr_words: list[OcrWord] = field(default_factory=list)
    header_text: str = ""


@dataclass
class DetectedSquadPrep:
    """Squad & stage snapshot captured from the pre-battle preparation screen."""

    stage_code: str
    stage_id: str
    challenge_mode: bool
    members: list[ClearSquadMember]
    operator_names: list[str]
    captured_at: float


@dataclass
class DetectedBattleOutcome:
    """Victory/defeat outcome parsed from the post-battle result screen."""

    cleared: bool
    stars: int
    stage_code: str
    stage_id: str
    challenge_mode: bool
    raw_banner: str
    captured_at: float


@dataclass
class LiveRecordDraft:
    """Auto-captured battle clear/fail draft awaiting user confirmation or direct save."""

    draft_id: str
    stage_id: str
    stage_code: str
    cleared: bool
    stars: int
    challenge_mode: bool
    squad: list[ClearSquadMember]
    operator_names: list[str]
    captured_at: str
    notes: str = ""
    saved: bool = False
    placements: list[ClearPlacement] = field(default_factory=list)

    def to_clear_record(self) -> ClearRecord:
        return ClearRecord(
            stage_id=self.stage_id or self.stage_code,
            stage_code=self.stage_code,
            squad=list(self.squad),
            cleared=self.cleared,
            stars=self.stars if self.cleared else 0,
            challenge_mode=self.challenge_mode,
            fail_reason="" if self.cleared else "실시간 모니터 자동 감지",
            source="live_monitor",
            notes=self.notes or "실시간 창 모니터 자동 기록",
            placements=list(self.placements),
        )


@dataclass
class LiveMonitorEvent:
    """Event emitted by `LiveMonitorSession.process_frame`."""

    kind: str  # "state_change" | "roster_update" | "squad_prep" | "record_draft" | "stage_hint" | "info"
    message: str
    screen_kind: ScreenKind = ScreenKind.UNKNOWN
    classification: ScreenClassification | None = None
    roster_items: list[ScannedRosterItem] = field(default_factory=list)
    squad_prep: DetectedSquadPrep | None = None
    record_draft: LiveRecordDraft | None = None


# ------------------------------------------------------------------ Stage / Outcome / Squad Parsers
_STAGE_CODE_RE = re.compile(
    r"\b([A-Z]{1,4}\d{0,2}-\d{1,2}|[0-9]{1,2}-\d{1,2}|TR-\d{1,2}|H\d{1,2}-\d{1,2}|S\d-\d{1,2})\b",
    re.IGNORECASE,
)

# Markers exclusive to the Stage Select detail panel (distinguishes STAGE_SELECT from SQUAD_PREP!)
_STAGE_SELECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"추천\s*평균"),
    re.compile(r"적\s*정보"),
    re.compile(r"대리\s*지[휘위]"),
    re.compile(r"하드\s*모드"),
    re.compile(r"RECOMMENDED\s*AVG", re.IGNORECASE),
    re.compile(r"ENEMY\s*INFO", re.IGNORECASE),
    re.compile(r"AUTO\s*DEPLOY", re.IGNORECASE),
)

_VICTORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"MISSION\s*RESULTS", re.IGNORECASE),
    re.compile(r"MISSION\s*ACCOMPLISHED", re.IGNORECASE),
    re.compile(r"\bACCOMPLISHED\b", re.IGNORECASE),
    re.compile(r"OPERATION\s*CLEARED", re.IGNORECASE),
    re.compile(r"신뢰도\s*상승"),
    re.compile(r"작전\s*성공"),
    re.compile(r"작전\s*완료"),
    re.compile(r"임무\s*완료"),
    re.compile(r"작전\s*종료"),
)

_DEFEAT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"MISSION\s*FAILED", re.IGNORECASE),
    re.compile(r"OPERATION\s*FAILED", re.IGNORECASE),
    re.compile(r"이성\s*반환"),
    re.compile(r"SANITY\s*REFUND", re.IGNORECASE),
    re.compile(r"작전\s*실패"),
    re.compile(r"임무\s*실패"),
    re.compile(r"작전\s*중단"),
)

_PREP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"작전\s*개시"),
    re.compile(r"전투\s*개시"),
    re.compile(r"MISSION\s*START", re.IGNORECASE),
    re.compile(r"START\s*OPERATION", re.IGNORECASE),
    re.compile(r"편성\s*선택"),
    re.compile(r"지원\s*유닛"),
)

_CM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"강습\s*작전"),
    re.compile(r"강습"),
    re.compile(r"CHALLENGE\s*MODE", re.IGNORECASE),
)

# Positive sort-bar keywords present on Arknights' Operator List top-right bar
_ROSTER_HEADER_POS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"레어도"),
    re.compile(r"포지[션선]"),
    re.compile(r"정[렬밀]"),
    re.compile(r"레벨"),
    re.compile(r"신뢰도"),
    re.compile(r"획득"),
    re.compile(r"\bRARITY\b", re.IGNORECASE),
    re.compile(r"\bLEVEL\b", re.IGNORECASE),
    re.compile(r"\bSORT\b", re.IGNORECASE),
    re.compile(r"\bCLASS\b", re.IGNORECASE),
    re.compile(r"\bTRUST\b", re.IGNORECASE),
    re.compile(r"レベル|レア|等级|稀有度"),
)

# Negative keywords that indicate non-roster screens (squad select, shop, depot, base, gacha, lobby)
_ROSTER_HEADER_NEG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"편성\s*선택"),
    re.compile(r"선택\s*해제"),
    re.compile(r"지원\s*유닛"),
    re.compile(r"작전\s*개시"),
    re.compile(r"작전\s*성공"),
    re.compile(r"작전\s*실패"),
    re.compile(r"공개\s*모집"),
    re.compile(r"헤드헌팅"),
    re.compile(r"기반\s*시설"),
    re.compile(r"구매\s*센터"),
    re.compile(r"창고"),
    re.compile(r"MISSION\s*(?:START|ACCOMPLISHED|FAILED)", re.IGNORECASE),
)

_IN_BATTLE_COUNTER_RE = re.compile(r"\b\d{1,3}\s*/\s*\d{1,3}\b")
_IN_BATTLE_SPEED_RE = re.compile(r"\b[12]X\b", re.IGNORECASE)


def _ocr_header_strip(bgr: np.ndarray, tess_cmd: str | None) -> str:
    """Fast OCR on ONLY the top-right header strip (`y: 0..11%, x: 52..100%`)."""
    import os
    import tempfile
    from pathlib import Path

    H, W = bgr.shape[:2]
    roi = bgr[0 : max(24, int(H * 0.11)), int(W * 0.52) : W]
    if roi.size == 0:
        return ""
    scale = max(1.5, min(3.0, 140.0 / max(1.0, float(roi.shape[0]))))
    up = cv2.resize(roi, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if is_windows_ocr_available():
        batch = _run_winrt_ocr_images([up], mode="both")
        if batch:
            ko = str(batch[0].get("ko") or "").strip()
            en = str(batch[0].get("en") or "").strip()
            return f"{ko} {en}".strip()
        return ""

    if tess_cmd:
        try:
            import pytesseract  # type: ignore

            pytesseract.pytesseract.tesseract_cmd = tess_cmd
            rgb = cv2.cvtColor(up, cv2.COLOR_BGR2RGB)
            return pytesseract.image_to_string(rgb, config="--psm 6").strip()
        except Exception:
            return ""
    return ""


def _count_valid_lv_badge_cards(bgr: np.ndarray, cards: Sequence[DetectedCard]) -> int:
    """Count how many detected cards exhibit Arknights' circular LV badge (max-level gold or non-max dark+white)."""
    if not cards:
        return 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]
    valid = 0
    for c in cards:
        cw = c.x2 - c.x1
        ch = c.y2 - c.y1
        ly1 = max(0, c.y1 + int(ch * 0.72))
        ly2 = min(H, c.y1 + int(ch * 0.91))
        lx1 = max(0, c.x1 + int(cw * 0.02))
        lx2 = min(W, c.x1 + int(cw * 0.42))
        lh = hsv[ly1:ly2, lx1:lx2]
        lg = gray[ly1:ly2, lx1:lx2]
        if lg.size == 0:
            continue
        dark_ratio = float((lg < 72).mean())
        gold_ring = float(
            (
                (lh[:, :, 0] >= 12)
                & (lh[:, :, 0] <= 42)
                & (lh[:, :, 1] >= 75)
                & (lh[:, :, 2] >= 95)
            ).mean()
        )
        white_digits = float(((lg > 175) & (lh[:, :, 1] < 65)).mean())
        body_s = hsv[c.y1 + int(ch * 0.12) : c.y1 + int(ch * 0.60), c.x1 + int(cw * 0.08) : c.x2 - int(cw * 0.08), 1]
        has_portrait_color = bool(body_s.size > 0 and float(body_s.mean()) >= 16.0)
        if dark_ratio >= 0.35 and (gold_ring >= 0.025 or (white_digits >= 0.04 and has_portrait_color)):
            valid += 1
    return valid


def classify_arknights_screen(
    frame_bgr: np.ndarray,
    *,
    known_stage_map: dict[str, tuple[str, str]] | None = None,
    known_stage_names: dict[str, tuple[str, str, str]] | None = None,
    tess_cmd: str | None = None,
    require_roster_header_ocr: bool = True,
    ocr_words_override: Sequence[OcrWord] | None = None,
    header_text_override: str | None = None,
) -> ScreenClassification:
    """Classify the current Arknights game screen BEFORE running any state-specific action.

    Guarantees strict isolation between states:
      - `SQUAD_PREP` detects the authentic bright-canvas Battle Prep screen via the vertical
        orange-red `작전 개시 / OPERATION START` card + blue `빠른 편성` bar (or explicit prep OCR).
      - `ROSTER_LIST` requires NO orange Start button + light top canvas + uniform card grid (>=4 cards) +
        >=70% valid LV circle badges + positive top-right sort-bar OCR confirmation.
      - `STAGE_SELECT`, `BATTLE_RESULT`, `IN_BATTLE`, and `OTHER_MENU` are strictly separated.
    """
    H, W = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_mean = float(gray.mean())
    top_bright_ratio = float((gray[: max(16, int(H * 0.15)), :] > 185).mean())

    # ---- Gate 0: Authentic Arknights Battle Prep / Squad Edit Screen (Bright Canvas + Orange START Card) ----
    orange_start = _find_orange_start_button(frame_bgr)
    if orange_start is not None and top_bright_ratio >= 0.18:
        has_quick_blue = _has_blue_quick_squad_button(frame_bgr)
        squad_cards = detect_squad_prep_cards(frame_bgr)
        if has_quick_blue or squad_cards:
            return ScreenClassification(
                kind=ScreenKind.SQUAD_PREP,
                confidence=0.97,
                reason=(
                    f"전투 편성 대기 화면 확인 (작전개시 버튼 · 편성 대원 {len(squad_cards)}명"
                    + (" · 빠른편성" if has_quick_blue else "")
                    + ")"
                ),
                cards=squad_cards,
                ocr_words=list(ocr_words_override) if ocr_words_override is not None else [],
            )

    # ---- Gate 1: Strict Operator Roster Screen check ----
    if top_bright_ratio >= 0.20 and orange_start is None:
        cards = detect_arknights_card_grid(frame_bgr)
        if len(cards) >= 4:
            lv_valid = _count_valid_lv_badge_cards(frame_bgr, cards)
            lv_ratio = lv_valid / float(len(cards))
            if lv_ratio >= 0.70:
                hdr_txt = (
                    header_text_override
                    if header_text_override is not None
                    else (_ocr_header_strip(frame_bgr, tess_cmd) if require_roster_header_ocr else "레벨 레어도 정렬")
                )
                neg_hits = [p.pattern for p in _ROSTER_HEADER_NEG_PATTERNS if p.search(hdr_txt)]
                pos_hits = [m.group(0) for p in _ROSTER_HEADER_POS_PATTERNS for m in [p.search(hdr_txt)] if m]
                if neg_hits:
                    return ScreenClassification(
                        kind=ScreenKind.OTHER_MENU,
                        confidence=0.80,
                        reason=f"오퍼레이터 목록 제외 화면 감지 ({hdr_txt[:28]})",
                        header_text=hdr_txt,
                    )
                if pos_hits or not require_roster_header_ocr:
                    tag = "/".join(dict.fromkeys(pos_hits)) if pos_hits else "CV검증"
                    return ScreenClassification(
                        kind=ScreenKind.ROSTER_LIST,
                        confidence=0.96 if pos_hits else 0.85,
                        reason=f"오퍼레이터 목록 확인 (카드 {len(cards)}장 · LV배지 {lv_valid}/{len(cards)} · 상단바 '{tag}')",
                        cards=cards,
                        header_text=hdr_txt,
                    )
                return ScreenClassification(
                    kind=ScreenKind.OTHER_MENU,
                    confidence=0.70,
                    reason=f"카드 유사 격자 감지되었으나 로스터 상단 정렬바 미확인 ('{hdr_txt[:24] or '없음'}') — 오동기화 차단",
                    header_text=hdr_txt,
                )

    # ---- Gate 2: Battle Result / Squad Prep / In-Battle / Stage Select ----
    has_start_btn = _has_cyan_start_button(frame_bgr)
    has_red_banner = _has_red_defeat_banner(frame_bgr)

    should_ocr = (
        ocr_words_override is not None
        or has_start_btn
        or has_red_banner
        or (gray_mean < 122.0)
    )
    if not should_ocr:
        return ScreenClassification(
            kind=ScreenKind.OTHER_MENU,
            confidence=0.75,
            reason="로비 / 일반 메뉴 화면 (자동 동기화 대기)",
        )

    words = list(ocr_words_override) if ocr_words_override is not None else _ocr_freeform_words(frame_bgr, tess_cmd)[0]
    if not words:
        return ScreenClassification(
            kind=ScreenKind.OTHER_MENU,
            confidence=0.60,
            reason="텍스트 미감지 일반 화면 (대기)",
        )

    full_text = " ".join(w.text for w in words if w.text.strip())

    # 2a. Battle Result (Victory / Defeat) — highest priority on dark overlays
    for pat in _VICTORY_PATTERNS:
        m = pat.search(full_text)
        if m:
            return ScreenClassification(
                kind=ScreenKind.BATTLE_RESULT,
                confidence=0.97,
                reason=f"전투 승리 결과 화면 감지 ('{m.group(0)}')",
                ocr_words=words,
            )
    for pat in _DEFEAT_PATTERNS:
        m = pat.search(full_text)
        if m:
            return ScreenClassification(
                kind=ScreenKind.BATTLE_RESULT,
                confidence=0.97,
                reason=f"전투 실패 결과 화면 감지 ('{m.group(0)}')",
                ocr_words=words,
            )

    # 2b. Stage Select screen (has right-side detail panel: 추천 평균 / 적 정보 / 대리 지휘 / 하드 모드)
    # MUST be checked BEFORE SQUAD_PREP because Stage Select also has a cyan '작전개시' button!
    right_panel_txt = " ".join(w.text for w in words if w.x >= W * 0.48 and w.text.strip())
    stage_sel_hits = [
        m.group(0)
        for p in _STAGE_SELECT_PATTERNS
        for m in [p.search(right_panel_txt or full_text)]
        if m
    ]
    if stage_sel_hits:
        # Strictly read the fixed right-anchored Stage Select header (code + Korean title)
        sel_id, sel_code = _ocr_selected_stage_code_roi(
            frame_bgr,
            tess_cmd,
            known_stage_map=known_stage_map,
            known_stage_names=known_stage_names,
        )
        if not sel_code:
            # Only fallback to words INSIDE the right-hand panel (never left-side map nodes!)
            sel_id, sel_code = extract_stage_code_from_text(right_panel_txt, known_stage_map)
        tag = "/".join(dict.fromkeys(stage_sel_hits[:3]))
        st_lbl = f" [{sel_code}]" if sel_code else ""
        return ScreenClassification(
            kind=ScreenKind.STAGE_SELECT,
            confidence=0.95,
            reason=f"스테이지 선택 화면 감지{st_lbl} ({tag})",
            ocr_words=words,
            header_text=sel_code,
        )

    # 2c. Battle Preparation / Squad Edit screen
    prep_hit = next((m.group(0) for p in _PREP_PATTERNS for m in [p.search(full_text)] if m), None)
    if prep_hit is not None or (has_start_btn and gray_mean < 130.0):
        return ScreenClassification(
            kind=ScreenKind.SQUAD_PREP,
            confidence=0.92 if (prep_hit and has_start_btn) else 0.82,
            reason=f"전투 편성 대기 화면 감지 ({prep_hit or '작전 개시 버튼'})",
            ocr_words=words,
        )

    # 2d. Active In-Battle detection:
    # Speed button (1X/2X) on top-right + enemy counter (N/M) strictly at TOP-CENTER (x: 32..68%)
    # so top-right Sanity (e.g. '161/210' at x≈90%) is NEVER mistaken for an enemy counter!
    top_right_txt = " ".join(w.text for w in words if w.y <= H * 0.16 and w.x >= W * 0.72)
    top_center_txt = " ".join(w.text for w in words if w.y <= H * 0.16 and W * 0.30 <= w.x <= W * 0.70)
    has_speed = bool(_IN_BATTLE_SPEED_RE.search(top_right_txt))
    has_counter = bool(_IN_BATTLE_COUNTER_RE.search(top_center_txt))
    bottom_dark = float((gray[int(H * 0.80) :, :] < 80).mean()) >= 0.35
    if (has_speed and bottom_dark) or (has_counter and bottom_dark and not has_start_btn):
        return ScreenClassification(
            kind=ScreenKind.IN_BATTLE,
            confidence=0.88,
            reason="전투 진행 중 화면 감지 (종료 결과 대기)",
            ocr_words=words,
        )

    # 2e. Fallback Stage Select (stage code visible without start/result/battle)
    st_id, st_code = extract_stage_code_from_text(full_text, known_stage_map)
    if st_code:
        return ScreenClassification(
            kind=ScreenKind.STAGE_SELECT,
            confidence=0.78,
            reason=f"스테이지 선택 화면 감지 ({st_code})",
            ocr_words=words,
            header_text=st_code,
        )

    return ScreenClassification(
        kind=ScreenKind.OTHER_MENU,
        confidence=0.65,
        reason="로비 / 일반 메뉴 화면 (자동 동기화 비활성)",
        ocr_words=words,
    )


_STAGE_CHAR_CONFUSABLES: set[frozenset[str]] = {
    frozenset(("I", "J")),
    frozenset(("I", "1")),
    frozenset(("I", "L")),
    frozenset(("O", "0")),
    frozenset(("S", "5")),
    frozenset(("B", "8")),
    frozenset(("Z", "2")),
    frozenset(("G", "6")),
    frozenset(("T", "7")),
}


def _match_known_stage_fuzzy(
    cand_upper: str,
    known_stage_map: dict[str, tuple[str, str]],
) -> tuple[str, str] | None:
    """Resolve exact or 1-char OCR-lookalike stage codes (e.g. `IT8-2` -> `JT8-2`)."""
    hit = known_stage_map.get(cand_upper.lower())
    if hit is not None:
        return hit
    if "-" not in cand_upper:
        return None
    c_prefix, c_num = cand_upper.rsplit("-", 1)
    best: tuple[float, tuple[str, str]] | None = None
    for k_low, pair in known_stage_map.items():
        k_up = k_low.upper()
        if "-" not in k_up:
            continue
        k_prefix, k_num = k_up.rsplit("-", 1)
        if k_num != c_num or len(k_prefix) != len(c_prefix):
            continue
        diffs = [(a, b) for a, b in zip(c_prefix, k_prefix) if a != b]
        if len(diffs) == 1:
            a, b = diffs[0]
            score = 0.95 if frozenset((a, b)) in _STAGE_CHAR_CONFUSABLES else 0.78
            if best is None or score > best[0]:
                best = (score, pair)
    if best is not None and best[0] >= 0.90:
        return best[1]
    return None


def extract_stage_code_from_text(
    text: str,
    known_stage_map: dict[str, tuple[str, str]] | None = None,
) -> tuple[str, str]:
    """Extract `(stage_id, stage_code)` from OCR text, preferring known stages in repository."""
    if not text:
        return ("", "")
    # Normalize common OCR confusions around hyphens (e.g. 'CA—5', 'CA - 5', '1_7')
    cleaned = re.sub(r"[—–_]", "-", text)
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    candidates = [m.group(1).upper() for m in _STAGE_CODE_RE.finditer(cleaned)]
    if known_stage_map:
        for cand in candidates:
            hit = known_stage_map.get(cand.lower())
            if hit is not None:
                return hit
        for cand in candidates:
            fuzzy = _match_known_stage_fuzzy(cand, known_stage_map)
            if fuzzy is not None:
                return fuzzy
    if candidates:
        return (candidates[0], candidates[0])
    return ("", "")


def _match_stage_by_korean_title(
    raw_title: str,
    known_stage_names: dict[str, tuple[str, str, str]] | None,
) -> tuple[str, str, str] | None:
    """Fuzzy-match a Korean stage title (e.g. '눈, 해질녘에 떠진') against known stage names."""
    if not raw_title or not known_stage_names:
        return None
    from src.vision.roster_scanner import jamo_weighted_similarity

    q = re.sub(r"[\s.,!?'\"()\[\]<>·•\-_]", "", raw_title)
    if len(q) < 2:
        return None
    best_sc = 0.0
    best_hit: tuple[str, str, str] | None = None
    for norm_name, (st_id, st_code, disp_name) in known_stage_names.items():
        if q == norm_name:
            return (st_id, st_code, disp_name)
        if len(q) >= 3 and (q in norm_name or norm_name in q):
            ratio = min(len(q), len(norm_name)) / float(max(len(q), len(norm_name)))
            if ratio >= 0.65:
                sc = 0.85 + 0.14 * ratio
                if sc > best_sc:
                    best_sc = sc
                    best_hit = (st_id, st_code, disp_name)
                continue
        sc = jamo_weighted_similarity(q, norm_name)
        if sc > best_sc:
            best_sc = sc
            best_hit = (st_id, st_code, disp_name)
    if best_hit is not None and best_sc >= 0.82:
        return best_hit
    return None


def _ocr_selected_stage_code_roi(
    bgr: np.ndarray,
    tess_cmd: str | None,
    known_stage_map: dict[str, tuple[str, str]] | None = None,
    known_stage_names: dict[str, tuple[str, str, str]] | None = None,
) -> tuple[str, str]:
    """Extract the currently selected stage from the fixed right-anchored Stage Select header.

    Uses height-relative right-anchored coordinates so it stays locked onto
    `OPERATION <STAGE_CODE>` + `<Korean Stage Title>` across 16:9, 16:10, 19.5:9, and 21:9
    resolutions, combining Windows WinRT OCR (`en-US` + `ko`) with Tesseract fallback.
    """
    import os
    import tempfile

    H, W = bgr.shape[:2]
    # Height-anchored from right edge: right medal/star block occupies ~0.26*H..0.30*H on the far right,
    # and OPERATION + STAGE CODE sits directly left of it!
    cx1_code = max(int(W * 0.48), int(W - 0.72 * H))
    cx2_code = min(W, int(W - 0.25 * H))
    code_roi = bgr[int(H * 0.084) : int(H * 0.150), cx1_code:cx2_code]
    title_roi = bgr[int(H * 0.140) : int(H * 0.198), max(int(W * 0.48), int(W - 0.74 * H)) : cx2_code]
    if code_roi.size == 0:
        return ("", "")

    def _prep_white(roi: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Keep crisp pure-white header text (erases cyan medals, orange/red accents, and dark bg)
        white = np.where((hsv[:, :, 1] < 72) & (gray > 138), gray, 0).astype(np.uint8)
        scale = max(2.0, min(4.0, 108.0 / max(1.0, float(white.shape[0]))))
        up = cv2.resize(white, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        inv = 255 - up
        inv = np.where(inv > 165, 255, inv).astype(np.uint8)
        return cv2.copyMakeBorder(inv, 24, 24, 32, 32, cv2.BORDER_CONSTANT, value=255)

    p_code = _prep_white(code_roi)
    p_title = _prep_white(title_roi) if title_roi.size > 0 else None

    code_cands: list[str] = []
    title_cands: list[str] = []

    if is_windows_ocr_available():
        imgs = [p_code] if p_title is None else [p_code, p_title]
        batch = _run_winrt_ocr_images(imgs, mode="both")
        if batch:
            for key in ("en", "ko"):
                txt = str(batch[0].get(key) or "").strip()
                if txt:
                    code_cands.append(txt)
        if len(batch) >= 2:
            for key in ("ko", "en"):
                txt = str(batch[1].get(key) or "").strip()
                if txt:
                    title_cands.append(txt)

    # Check WinRT code candidates first (strip any 'OPERATION' prefix)
    for raw in code_cands:
        cleaned = re.sub(r"(?i)OPERATION\s*", " ", raw).strip()
        st_id, st_code = extract_stage_code_from_text(cleaned, known_stage_map)
        if st_code and (not known_stage_map or st_code.lower() in known_stage_map):
            return (st_id, st_code)

    # Cross-check / rescue using official Korean stage title directly below the stage code!
    for raw_t in title_cands:
        hit_t = _match_stage_by_korean_title(raw_t, known_stage_names)
        if hit_t is not None:
            return (hit_t[0], hit_t[1])

    # Fallback: unverified regex code from WinRT or tight Tesseract crop on right side of code_roi
    for raw in code_cands:
        cleaned = re.sub(r"(?i)OPERATION\s*", " ", raw).strip()
        st_id, st_code = extract_stage_code_from_text(cleaned, known_stage_map)
        if st_code:
            return (st_id, st_code)

    if tess_cmd:
        try:
            import pytesseract  # type: ignore

            pytesseract.pytesseract.tesseract_cmd = tess_cmd
            # Focus right 65% of code_roi to skip 'OPERATION' text for Tesseract
            tight = code_roi[:, int(code_roi.shape[1] * 0.35) :]
            if tight.size > 0:
                pt = _prep_white(tight)
                for psm in (7, 6):
                    raw = pytesseract.image_to_string(
                        pt,
                        lang="eng",
                        config=f"--psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
                    ).strip()
                    if raw:
                        st_id, st_code = extract_stage_code_from_text(raw, known_stage_map)
                        if st_code:
                            return (st_id, st_code)
        except Exception:
            pass

    return ("", "")


def _find_orange_start_button(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate Arknights' vertical orange-red '작전 개시 / OPERATION START' card on the Squad Prep screen.

    The button sits in slot `(row=1, col=6)` of the 2x7 squad grid, so its bounding box
    `(x1, y1, x2, y2)` also gives the exact `(card_w, card_h)` of every squad card on screen!
    """
    H, W = bgr.shape[:2]
    if H < 240 or W < 400:
        return None
    y0 = int(H * 0.46)
    x0 = int(W * 0.64)
    roi = bgr[y0 : int(H * 0.98), x0:W]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    omask = (
        ((hsv[:, :, 0] <= 18) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= 130)
        & (hsv[:, :, 2] >= 120)
    )
    if float(omask.mean()) < 0.08:
        return None
    oy = np.where(omask.mean(axis=1) >= 0.08)[0]
    ox = np.where(omask.mean(axis=0) >= 0.25)[0]
    if oy.size < int(H * 0.24) or ox.size < int(W * 0.05):
        return None
    sx1 = x0 + int(ox[0])
    sx2 = x0 + int(ox[-1]) + 1
    sy1 = y0 + int(oy[0])
    sy2 = y0 + int(oy[-1]) + 1
    cw = sx2 - sx1
    ch = sy2 - sy1
    aspect = cw / max(1.0, float(ch))
    if not (0.34 <= aspect <= 0.68):
        return None
    # Verify high orange-red fill inside the candidate button box itself
    inner = omask[int(oy[0]) : int(oy[-1]) + 1, int(ox[0]) : int(ox[-1]) + 1]
    if inner.size == 0 or float(inner.mean()) < 0.42:
        return None
    return (sx1, sy1, sx2, sy2)


def _has_blue_quick_squad_button(bgr: np.ndarray) -> bool:
    """Detect the bright cyan-blue '빠른 편성' icon in the top-right bar of the Squad Prep screen."""
    H, W = bgr.shape[:2]
    roi = bgr[int(H * 0.005) : int(H * 0.11), int(W * 0.65) : int(W * 0.85)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    bmask = (
        (hsv[:, :, 0] >= 88)
        & (hsv[:, :, 0] <= 118)
        & (hsv[:, :, 1] >= 120)
        & (hsv[:, :, 2] >= 120)
    )
    return float(bmask.mean()) >= 0.08


def _has_cyan_start_button(bgr: np.ndarray) -> bool:
    """Fast HSV heuristic checking for Arknights' bright cyan/blue '작전 개시' button (bottom-right)."""
    H, W = bgr.shape[:2]
    roi = bgr[int(H * 0.68) : int(H * 0.96), int(W * 0.72) : int(W * 0.98)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Arknights cyan/blue button: H in [88..118], S >= 115, V >= 130
    cyan_mask = (
        (hsv[:, :, 0] >= 86)
        & (hsv[:, :, 0] <= 120)
        & (hsv[:, :, 1] >= 110)
        & (hsv[:, :, 2] >= 125)
    )
    return float(cyan_mask.mean()) >= 0.08


def _has_red_defeat_banner(bgr: np.ndarray) -> bool:
    """Fast HSV heuristic for dark crimson/red banner typical of 'MISSION FAILED'."""
    H, W = bgr.shape[:2]
    roi = bgr[int(H * 0.25) : int(H * 0.72), int(W * 0.04) : int(W * 0.96)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red_mask = (
        ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 168))
        & (hsv[:, :, 1] >= 110)
        & (hsv[:, :, 2] >= 75)
        & (hsv[:, :, 2] <= 220)
    )
    return float(red_mask.mean()) >= 0.05


def _estimate_victory_stars(bgr: np.ndarray, words: Sequence[OcrWord]) -> int:
    """Count clear stars (1..3) from glowing cyan hexagonal clear badges (or golden stars) on victory screen."""
    H, W = bgr.shape[:2]

    # 1. Authentic Arknights Victory screen: 1..3 glowing cyan hexagonal badges at x: 0.03..0.28, y: 0.38..0.55
    c_roi = bgr[int(H * 0.38) : int(H * 0.55), int(W * 0.03) : int(W * 0.28)]
    if c_roi.size > 0:
        c_hsv = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
        c_mask = (
            (c_hsv[:, :, 0] >= 80)
            & (c_hsv[:, :, 0] <= 108)
            & (c_hsv[:, :, 1] >= 100)
            & (c_hsv[:, :, 2] >= 155)
        )
        if float(c_mask.mean()) >= 0.015:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            closed = cv2.morphologyEx(c_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            n_lbl, _lbls, stats, _cent = cv2.connectedComponentsWithStats(closed)
            min_a = max(40, int(c_roi.shape[0] * c_roi.shape[1] * 0.01))
            max_a = int(c_roi.shape[0] * c_roi.shape[1] * 0.30)
            c_blobs = 0
            for i in range(1, n_lbl):
                area = int(stats[i, cv2.CC_STAT_AREA])
                bw = int(stats[i, cv2.CC_STAT_WIDTH])
                bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                if min_a <= area <= max_a and 0.55 <= (bw / max(1.0, float(bh))) <= 1.75:
                    c_blobs += 1
            if 1 <= c_blobs <= 3:
                return c_blobs

    # 2. Fallback: golden star markers (used in some alternate/synthetic result overlays)
    roi = bgr[int(H * 0.18) : int(H * 0.52), int(W * 0.04) : int(W * 0.48)]
    if roi.size == 0:
        return 3
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    star_mask = ((hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 115) & (hsv[:, :, 2] >= 170))
    if float(star_mask.mean()) < 0.002:
        return 3
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(star_mask.astype(np.uint8))
    min_area = max(16, int(roi.shape[0] * roi.shape[1] * 0.0005))
    max_area = int(roi.shape[0] * roi.shape[1] * 0.06)
    blobs = 0
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if min_area <= area <= max_area and 0.55 <= (bw / max(1.0, float(bh))) <= 1.8:
            blobs += 1
    if 1 <= blobs <= 3:
        return blobs
    return 3


def parse_battle_outcome_from_words(
    words: Sequence[OcrWord],
    bgr: np.ndarray,
    *,
    known_stage_map: dict[str, tuple[str, str]] | None = None,
    fallback_stage: tuple[str, str] = ("", ""),
    fallback_cm: bool = False,
    now_ts: float | None = None,
) -> DetectedBattleOutcome | None:
    """Detect Victory / Defeat banner from OCR words on a frame."""
    if not words:
        return None
    full_text = " ".join(w.text for w in words if w.text.strip())
    if not full_text:
        return None

    cleared: bool | None = None
    banner = ""
    for pat in _VICTORY_PATTERNS:
        m = pat.search(full_text)
        if m:
            cleared = True
            banner = m.group(0)
            break
    if cleared is None:
        for pat in _DEFEAT_PATTERNS:
            m = pat.search(full_text)
            if m:
                cleared = False
                banner = m.group(0)
                break
    if cleared is None:
        return None

    st_id, st_code = extract_stage_code_from_text(full_text, known_stage_map)
    if not st_code:
        st_id, st_code = fallback_stage
    is_cm = fallback_cm or any(p.search(full_text) for p in _CM_PATTERNS)
    stars = _estimate_victory_stars(bgr, words) if cleared else 0

    return DetectedBattleOutcome(
        cleared=cleared,
        stars=stars,
        stage_code=st_code,
        stage_id=st_id or st_code,
        challenge_mode=is_cm,
        raw_banner=banner,
        captured_at=time.time() if now_ts is None else now_ts,
    )


def detect_squad_prep_cards(img_bgr: np.ndarray) -> list[DetectedCard]:
    """Detect FILLED operator cards on Arknights' Battle Prep (2x6 + Support) screen.

    Uses the vertical orange-red `작전 개시 / OPERATION START` card at slot `(row=1, col=6)`
    as an exact pixel-scale anchor `(card_w, card_h)` across any resolution, detects the
    2 rows x 6 columns + Support slot, and filters out empty desaturated `+` slots (`sat < 18`).
    """
    H, W = img_bgr.shape[:2]
    if H < 240 or W < 400:
        return []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Primary path: Authentic bright-canvas Battle Prep screen anchored by the orange START card
    anchor = _find_orange_start_button(img_bgr)
    if anchor is not None:
        sx1, sy1, sx2, sy2 = anchor
        cw = sx2 - sx1
        ch = sy2 - sy1
        grid_x_end = max(int(W * 0.45), sx1 - 4)

        # Find the 2 dark footer bands across the 6 squad columns (present on BOTH filled & empty '+' slots!)
        dark_row_frac = (gray[:, :grid_x_end] < 65).mean(axis=1)
        foot_bands: list[tuple[int, int]] = []
        fs: int | None = None
        for y in range(int(H * 0.34), int(H * 0.98)):
            if dark_row_frac[y] >= 0.32 and fs is None:
                fs = y
            elif dark_row_frac[y] < 0.32 and fs is not None:
                if y - fs >= max(8, int(H * 0.025)):
                    foot_bands.append((fs, y))
                fs = None
        if fs is not None and (int(H * 0.98) - fs) >= max(8, int(H * 0.025)):
            foot_bands.append((fs, int(H * 0.98)))

        # Locate exact left edge `x1` of each of the 6 card columns from the dark footer bands
        col_dark = np.zeros(grid_x_end, dtype=bool)
        for fy1, fy2 in foot_bands[:2]:
            col_dark |= np.percentile(gray[fy1:fy2, :grid_x_end], 20, axis=0) < 75
        col_starts: list[int] = []
        cs: int | None = None
        for x, v in enumerate(col_dark):
            if v and cs is None:
                cs = x
            elif not v and cs is not None:
                if x - cs >= int(cw * 0.55):
                    col_starts.append(cs)
                cs = None
        if cs is not None and (grid_x_end - cs) >= int(cw * 0.55):
            col_starts.append(cs)

        # Fallback uniform pitch from orange START anchor if dark footer detection yielded fewer than 6 cols
        if len(col_starts) < 6:
            pitch = int(round(cw * 1.152))
            col_starts = [max(0, sx1 - (6 - k) * pitch) for k in range(6)]
        cols = [(x1, min(W, x1 + cw)) for x1 in col_starts[:6]]

        row0_y2 = foot_bands[0][1] if foot_bands else max(ch + 4, sy1 - max(6, int(ch * 0.06)))
        row_ys = [
            (max(0, row0_y2 - ch), row0_y2),
            (sy1, sy2),
        ]

        filled: list[DetectedCard] = []
        for ri, (ry1, ry2) in enumerate(row_ys):
            row_cols = list(cols) + ([(sx1, sx2)] if ri == 0 else [])  # Include Support Unit slot in Row 0
            for ci, (cx1, cx2) in enumerate(row_cols):
                c_w = cx2 - cx1
                c_h = ry2 - ry1
                if c_w < 24 or c_h < 48:
                    continue
                body_h = hsv[
                    ry1 + int(c_h * 0.12) : ry1 + int(c_h * 0.60),
                    cx1 + int(c_w * 0.08) : cx2 - int(c_w * 0.08),
                ]
                if body_h.size == 0:
                    continue
                # Filled operator cards have rich artwork saturation (~60..140);
                # empty '+' / Support slots are desaturated gray/white (~3..8)!
                if float(body_h[:, :, 1].mean()) < 18.0:
                    continue
                filled.append(DetectedCard(row_idx=ri, col_idx=ci, x1=cx1, y1=ry1, x2=cx2, y2=ry2))
        return filled

    return []


def scan_squad_prep_cards(
    img_bgr: np.ndarray,
    matcher: OperatorNameMatcher,
    roster: UserRoster,
    *,
    portrait_matcher: PortraitMatcher | None = None,
    tess_cmd: str | None = None,
    skill_matcher: SkillIconMatcher | None = None,
    detected_skills_out: dict[str, int] | None = None,
) -> list[tuple[OperatorStats, int, int]]:
    """Recognize filled operator cards on a Battle Prep screen using PortraitMatcher + stitched OCR.

    Returns ordered list of `(OperatorStats, phase, level)`.
    """
    import os
    import tempfile

    cards = detect_squad_prep_cards(img_bgr)
    if not cards:
        return []

    pm_inst = portrait_matcher if portrait_matcher is not None else get_default_portrait_matcher()
    op_by_cid: dict[str, OperatorStats] = {o.char_id: o for o in matcher.operators}
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. Visual portrait matching first (wide vertical offset search for squad card framing!)
    pms: list[PortraitMatch | None] = [None for _ in cards]
    if pm_inst is not None and pm_inst.count > 0:
        pms = pm_inst.match_cards_batch(
            img_bgr,
            [(c.x1, c.y1, c.x2, c.y2) for c in cards],
            wide_search=True,
        )

    matched_ops: list[tuple[OperatorStats | None, float]] = [(None, 0.0) for _ in cards]
    ocr_indices: list[int] = []
    for idx, pm in enumerate(pms):
        pm_op = op_by_cid.get(pm.char_id) if pm is not None else None
        if pm is not None and pm_op is not None and pm.score >= 0.60 and pm.margin >= 0.07:
            matched_ops[idx] = (pm_op, min(0.99, pm.score + 0.14))
        else:
            ocr_indices.append(idx)

    # 2. Stitched clean footer-name OCR for any cards not resolved by portrait DB (progressive 2-pass)
    if ocr_indices and is_windows_ocr_available():
        sub_cards = [cards[i] for i in ocr_indices]
        strips_a = [_prep_card_name_strip(gray, c, binary=False, tight_x=False, target_h=54.0) for c in sub_cards]
        sheet_a, pad_a, step_a = _build_stitched_sheet(strips_a, slot_h=66, pad=34, bg_value=255)
        batch1 = _run_winrt_ocr_images([sheet_a], mode="lines_ko")
        ko_s1 = (
            _assign_lines_to_slots(batch1[0].get("lines_ko") or [], len(sub_cards), pad_a, step_a)
            if batch1
            else [""] * len(sub_cards)
        )
        unresolved_li: list[int] = []
        for li, cand in enumerate(ko_s1):
            orig_idx = ocr_indices[li]
            if cand:
                op, conf = matcher.match(cand, isolated_card=True)
                if op is not None:
                    matched_ops[orig_idx] = (op, conf)
                if op is None or conf < 0.86:
                    unresolved_li.append(li)
            else:
                unresolved_li.append(li)

        if unresolved_li:
            rem_cards = [sub_cards[li] for li in unresolved_li]
            rem_a = [strips_a[li] for li in unresolved_li]
            rem_b = [_prep_card_name_strip(gray, c, binary=True, tight_x=True, target_h=54.0) for c in rem_cards]
            sa2, pa2, sta2 = _build_stitched_sheet(rem_a, slot_h=66, pad=34, bg_value=255)
            sb2, pb2, stb2 = _build_stitched_sheet(rem_b, slot_h=66, pad=34, bg_value=255)
            batch2 = _run_winrt_ocr_images([sa2, sb2], mode="lines")
            cands_per_slot: list[list[str]] = [[] for _ in rem_cards]
            for bi, (pt, st) in enumerate(((pa2, sta2), (pb2, stb2))):
                if bi >= len(batch2):
                    continue
                ko_s = _assign_lines_to_slots(batch2[bi].get("lines_ko") or [], len(rem_cards), pt, st)
                en_s = _assign_lines_to_slots(batch2[bi].get("lines_en") or [], len(rem_cards), pt, st)
                for si in range(len(rem_cards)):
                    if ko_s[si]:
                        cands_per_slot[si].append(ko_s[si])
                    if en_s[si] and en_s[si] != ko_s[si]:
                        cands_per_slot[si].append(en_s[si])
            for si, cands in enumerate(cands_per_slot):
                orig_idx = ocr_indices[unresolved_li[si]]
                best_op, best_c = matched_ops[orig_idx]
                for cand in cands:
                    op, conf = matcher.match(cand, isolated_card=True)
                    if op is not None and conf > best_c:
                        best_op, best_c = op, conf
                if best_op is not None:
                    matched_ops[orig_idx] = (best_op, best_c)

    # 3. Secondary portrait rescue for borderline cards & resolve (phase, level, equipped skill icon)
    sk_matcher = skill_matcher if skill_matcher is not None else get_default_skill_icon_matcher()
    out: list[tuple[OperatorStats, int, int]] = []
    seen_cids: set[str] = set()
    for idx, card in enumerate(cards):
        op, _conf = matched_ops[idx]
        pm = pms[idx]
        if op is None and pm is not None:
            pm_op = op_by_cid.get(pm.char_id)
            if pm_op is not None and ((pm.score >= 0.56 and pm.margin >= 0.035) or pm.score >= 0.68):
                op = pm_op
        if op is None or op.char_id in seen_cids:
            continue
        seen_cids.add(op.char_id)

        if detected_skills_out is not None:
            sk_m = sk_matcher.match_squad_card_skill(
                img_bgr, (card.x1, card.y1, card.x2, card.y2), op
            )
            if sk_m is not None and sk_m.skill_slot > 0:
                detected_skills_out[op.char_id] = sk_m.skill_slot

        if op.char_id in roster.entries:
            eff_p, eff_lv = roster.effective_phase_level(op)
        else:
            lv_val, raw_lv = _extract_card_level(img_bgr, gray, hsv, card, tess_cmd, op=op)
            est_p, _unc = _estimate_card_phase(gray, hsv, card, op, lv_val)
            if pm is not None and pm.is_e2_art and pm.score >= 0.58 and op.max_phase >= 2:
                est_p = 2
            if _has_card_full_gold_max_ring(hsv, card) and lv_val is not None and "->max(" in raw_lv:
                try:
                    lv_val = op.get_phase_spec(est_p).max_level
                except ValueError:
                    lv_val = op.max_level
            eff_p, eff_lv = _clamp_phase_level(op, est_p, lv_val)
        out.append((op, eff_p, eff_lv))
    return out


def parse_squad_prep_from_words(
    words: Sequence[OcrWord],
    matcher: OperatorNameMatcher,
    roster: UserRoster,
    *,
    known_stage_map: dict[str, tuple[str, str]] | None = None,
    fallback_stage: tuple[str, str] = ("", ""),
    has_start_button: bool = False,
    now_ts: float | None = None,
) -> DetectedSquadPrep | None:
    """Extract stage code and squad members from a battle preparation / squad edit screen."""
    if not words:
        return None
    full_text = " ".join(w.text for w in words if w.text.strip())
    is_prep_text = any(p.search(full_text) for p in _PREP_PATTERNS)
    if not (is_prep_text or has_start_button):
        return None

    st_id, st_code = extract_stage_code_from_text(full_text, known_stage_map)
    if not st_code:
        st_id, st_code = fallback_stage
    is_cm = any(p.search(full_text) for p in _CM_PATTERNS)

    # Group words into horizontal lines and match operator names (1..4 word spans)
    sorted_w = sorted(words, key=lambda w: (w.y, w.x))
    lines: list[list[OcrWord]] = []
    for w in sorted_w:
        cy = w.y + w.h * 0.5
        placed = False
        for ln in lines:
            ly = sum(it.y + it.h * 0.5 for it in ln) / len(ln)
            lh = max(10.0, sum(it.h for it in ln) / len(ln))
            if abs(cy - ly) <= max(lh * 0.65, w.h * 0.65):
                ln.append(w)
                placed = True
                break
        if not placed:
            lines.append([w])
    for ln in lines:
        ln.sort(key=lambda w: w.x)

    found_ops: dict[str, OperatorStats] = {}
    ordered_ops: list[OperatorStats] = []
    skill_slot_by_cid: dict[str, int] = {}
    skill_re = re.compile(r"\b(?:S([123])|([123])스킬?)\b", re.IGNORECASE)
    non_name_tok_re = re.compile(r"^(?:S[123]|E[012]|LV\.?\d*|\d{1,3}|[012]정예?)$", re.IGNORECASE)

    for ln in lines:
        n = len(ln)
        i = 0
        while i < n:
            if non_name_tok_re.match(ln[i].text.strip()):
                i += 1
                continue
            best: tuple[int, OperatorStats, float] | None = None
            for span in range(min(4, n - i), 0, -1):
                sub = ln[i : i + span]
                if span >= 2 and any(non_name_tok_re.match(w.text.strip()) for w in sub):
                    continue
                too_wide = any(
                    (sub[k + 1].x - (sub[k].x + sub[k].w)) > max(sub[k].h, sub[k + 1].h) * 2.4
                    for k in range(len(sub) - 1)
                )
                if too_wide:
                    continue
                cand = " ".join(w.text for w in sub)
                op, conf = matcher.match(cand, isolated_card=False, min_score=0.76)
                if op is not None:
                    if best is None or conf > best[2] + 0.03 or (abs(conf - best[2]) <= 0.03 and span > best[0]):
                        best = (span, op, conf)
                    if conf >= 0.95:
                        break
            if best is None:
                i += 1
                continue

            span, op, _conf = best
            if op.char_id not in found_ops:
                found_ops[op.char_id] = op
                ordered_ops.append(op)
                # Look for an explicit S1/S2/S3 tag right beside the name
                tail_txt = " ".join(w.text for w in ln[i + span : min(n, i + span + 2)])
                m_sk = skill_re.search(tail_txt)
                if m_sk:
                    g = next((x for x in m_sk.groups() if x is not None), None)
                    if g is not None:
                        skill_slot_by_cid[op.char_id] = int(g)
            i += span

    if not ordered_ops and not st_code:
        return None

    members: list[ClearSquadMember] = []
    names: list[str] = []
    for op in ordered_ops[:13]:
        eff_p, eff_lv = roster.effective_phase_level(op)
        max_slot = len(op.skills) if op.skills else 0
        default_slot = min(max_slot, eff_p + 1) if max_slot > 0 else 0
        sk_slot = skill_slot_by_cid.get(op.char_id, default_slot)
        if max_slot > 0:
            sk_slot = max(1, min(max_slot, sk_slot))
        else:
            sk_slot = 0
        members.append(
            ClearSquadMember(
                char_id=op.char_id,
                skill_slot=sk_slot,
                phase=eff_p,
                level=eff_lv,
            )
        )
        names.append(op.name)

    return DetectedSquadPrep(
        stage_code=st_code,
        stage_id=st_id or st_code,
        challenge_mode=is_cm,
        members=members,
        operator_names=names,
        captured_at=time.time() if now_ts is None else now_ts,
    )


# ------------------------------------------------------------------ Stateful Live Monitor Session
class LiveMonitorSession:
    """Stateful frame-by-frame monitor turning captured game frames into roster & battle events.

    Purely operates on BGR numpy arrays so it can be driven by either a real Windows
    window capture loop OR deterministic unit tests.
    """

    def __init__(
        self,
        operators: Sequence[OperatorStats],
        roster: UserRoster,
        *,
        known_stage_map: dict[str, tuple[str, str]] | None = None,
        known_stage_names: dict[str, tuple[str, str, str]] | None = None,
        enable_roster_watch: bool = True,
        enable_battle_watch: bool = True,
        enable_battle_placement_watch: bool = True,
        stage_repo: object | None = None,
        require_roster_header_ocr: bool = True,
        min_scene_diff: float = 5.0,
        max_motion_diff: float = 5.5,
        outcome_cooldown_sec: float = 15.0,
    ):
        self.operators = list(operators)
        self._op_by_id: dict[str, OperatorStats] = {o.char_id: o for o in self.operators}
        self.matcher = OperatorNameMatcher(self.operators)
        self.roster = roster.model_copy(deep=True)
        self.known_stage_map: dict[str, tuple[str, str]] = dict(known_stage_map or {})
        self.known_stage_names: dict[str, tuple[str, str, str]] = dict(known_stage_names or {})
        self.enable_roster_watch = enable_roster_watch
        self.enable_battle_watch = enable_battle_watch
        self.enable_battle_placement_watch = enable_battle_placement_watch
        self.stage_repo = stage_repo
        self.require_roster_header_ocr = require_roster_header_ocr
        self.min_scene_diff = min_scene_diff
        self.max_motion_diff = max_motion_diff
        self.outcome_cooldown_sec = outcome_cooldown_sec

        self._tess_cmd = _find_tesseract_cmd()
        self._prev_thumb: np.ndarray | None = None
        self._last_analyzed_thumb: np.ndarray | None = None
        self.last_frame_changed: bool = False
        self.last_screen_kind: ScreenKind = ScreenKind.UNKNOWN
        self.last_classification: ScreenClassification = ScreenClassification(
            kind=ScreenKind.UNKNOWN,
            confidence=0.0,
            reason="대기 중",
        )
        self.last_stage_hint: tuple[str, str] = ("", "")
        self.active_squad_prep: DetectedSquadPrep | None = None
        self.active_battle_tracker: BattlePlacementTracker | None = None
        self.placement_examples: list = []
        self._last_outcome_key: tuple[str, bool] | None = None
        self._last_outcome_ts: float = -1e9
        self._draft_seq: int = 0

        self.scanned_roster_items: dict[str, ScannedRosterItem] = {}
        self._roster_undo_stack: list[UserRoster] = []
        self.drafts: list[LiveRecordDraft] = []

    @property
    def can_undo_roster(self) -> bool:
        return bool(self._roster_undo_stack)

    def undo_last_roster_update(self) -> UserRoster | None:
        """Revert the most recent auto-sync roster mutation."""
        if not self._roster_undo_stack:
            return None
        self.roster = self._roster_undo_stack.pop()
        return self.roster.model_copy(deep=True)

    @staticmethod
    def _thumb(bgr: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)

    def reset_capture_diff(self) -> None:
        self._prev_thumb = None
        self._last_analyzed_thumb = None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        now_ts: float | None = None,
        force_analyze: bool = False,
        ocr_words_override: Sequence[OcrWord] | None = None,
        header_text_override: str | None = None,
    ) -> list[LiveMonitorEvent]:
        """Classify the current game state FIRST, then execute ONLY that state's handler."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        ts = time.time() if now_ts is None else float(now_ts)
        th = self._thumb(frame_bgr)

        # 1. Motion & change gate (skip mid-scroll blur and idle duplicate frames)
        if not force_analyze:
            if self._prev_thumb is not None:
                motion = float(np.mean(np.abs(th - self._prev_thumb)))
                if motion > self.max_motion_diff:
                    self._prev_thumb = th
                    self.last_frame_changed = True
                    return []
            if self._last_analyzed_thumb is not None:
                abs_d = np.abs(th - self._last_analyzed_thumb)
                # Also monitor right-panel changes (e.g. clicking between stages on the same map!)
                right_d = abs_d[:, abs_d.shape[1] // 2 :]
                changed = (
                    float(np.mean(abs_d)) >= self.min_scene_diff
                    or float(np.percentile(abs_d, 95)) >= self.min_scene_diff * 2.8
                    or float(np.mean(right_d)) >= max(3.0, self.min_scene_diff * 0.65)
                )
                if not changed:
                    deck_changed = (
                        self.last_screen_kind == ScreenKind.IN_BATTLE
                        and self.active_battle_tracker is not None
                        and self.active_battle_tracker.deck_tracker.deck_strip_changed(frame_bgr)
                    )
                    if not deck_changed:
                        self._prev_thumb = th
                        self.last_frame_changed = False
                        return []

        self._prev_thumb = th
        self._last_analyzed_thumb = th
        self.last_frame_changed = True
        events: list[LiveMonitorEvent] = []

        # 2. Explicit Screen State Classification FIRST!
        cls = classify_arknights_screen(
            frame_bgr,
            known_stage_map=self.known_stage_map,
            known_stage_names=self.known_stage_names,
            tess_cmd=self._tess_cmd,
            require_roster_header_ocr=self.require_roster_header_ocr,
            ocr_words_override=ocr_words_override,
            header_text_override=header_text_override,
        )
        prev_kind = self.last_screen_kind
        self.last_screen_kind = cls.kind
        self.last_classification = cls
        if cls.kind != prev_kind or force_analyze:
            events.append(
                LiveMonitorEvent(
                    kind="state_change",
                    screen_kind=cls.kind,
                    classification=cls,
                    message=f"화면 상태: [{SCREEN_KIND_KR.get(cls.kind, cls.kind.value)}] — {cls.reason}",
                )
            )

        # 3. Dispatch strictly by classified game state!
        if cls.kind == ScreenKind.ROSTER_LIST:
            if not self.enable_roster_watch:
                return events
            res = _scan_bgr_frames(
                [("실시간 화면", frame_bgr)],
                self.operators,
                matcher=self.matcher,
            )
            # Post-scan quality gate: prevent partial/glitch frames from polluting local roster
            strong_items = [
                it
                for it in res.items
                if it.confidence >= 0.80
                and not any("레벨 미인식" in w for w in it.warnings)
            ]
            min_required = max(3, int(len(cls.cards) * 0.45)) if cls.cards else 3
            if len(strong_items) < min_required:
                events.append(
                    LiveMonitorEvent(
                        kind="info",
                        screen_kind=cls.kind,
                        classification=cls,
                        message=(
                            f"로스터 품질 기준 미달로 반영 보류 "
                            f"(확실 인식 {len(strong_items)}/{len(cls.cards)}장 < 최소 {min_required}장)"
                        ),
                    )
                )
                return events

            changed_items: list[ScannedRosterItem] = []
            commit_items: list[ScannedRosterItem] = []
            for it in strong_items:
                prev_entry = self.roster.entries.get(it.char_id)
                # In Arknights, an operator's elite promotion phase and level NEVER decrease.
                # Guard against transient noisy/scrolling-frame downgrades (e.g. E2 Lv90 -> E1 Lv80 / E2 Lv70 / E2 Lv9)
                # while still allowing genuine monotonic upgrades (e.g. E1 Lv70 -> E2 Lv90 or healing stale entries).
                if prev_entry is not None and prev_entry.owned:
                    if it.phase < prev_entry.phase:
                        continue
                    if it.phase == prev_entry.phase and it.level < prev_entry.level:
                        continue
                commit_items.append(it)
                prev_scan = self.scanned_roster_items.get(it.char_id)
                self.scanned_roster_items[it.char_id] = it
                if (
                    prev_entry is None
                    or not prev_entry.owned
                    or prev_entry.phase != it.phase
                    or prev_entry.level != it.level
                    or prev_scan is None
                ):
                    changed_items.append(it)

            if changed_items:
                self._roster_undo_stack.append(self.roster.model_copy(deep=True))
                self._roster_undo_stack = self._roster_undo_stack[-10:]
                self.roster = apply_scanned_roster(
                    self.roster,
                    commit_items,
                    operators=self.operators,
                    replace_owned=False,
                    enable_restrict=True,
                )
                preview = ", ".join(f"{x.name}(E{x.phase} Lv{x.level})" for x in changed_items[:5])
                if len(changed_items) > 5:
                    preview += f" 외 {len(changed_items) - 5}명"
                events.append(
                    LiveMonitorEvent(
                        kind="roster_update",
                        screen_kind=ScreenKind.ROSTER_LIST,
                        classification=cls,
                        message=f"로스터 자동 감지 +{len(changed_items)}명: {preview}",
                        roster_items=changed_items,
                    )
                )
            return events

        # Non-roster states NEVER touch `self.roster`!
        if not self.enable_battle_watch:
            return events

        if cls.kind == ScreenKind.STAGE_SELECT:
            hint_id, hint_code = ("", "")
            if cls.header_text:
                hint_id, hint_code = extract_stage_code_from_text(cls.header_text, self.known_stage_map)
            if not hint_code:
                # Only search right-panel OCR words so neighboring map stages on the left are never picked
                H_f, W_f = frame_bgr.shape[:2]
                right_txt = " ".join(w.text for w in cls.ocr_words if w.x >= W_f * 0.48 and w.text.strip())
                hint_id, hint_code = extract_stage_code_from_text(right_txt, self.known_stage_map)
            if hint_code and (hint_code != self.last_stage_hint[1] or force_analyze):
                self.last_stage_hint = (hint_id or hint_code, hint_code)
                events.append(
                    LiveMonitorEvent(
                        kind="stage_hint",
                        screen_kind=ScreenKind.STAGE_SELECT,
                        classification=cls,
                        message=f"선택된 스테이지 감지: {hint_code}",
                    )
                )
            return events

        if cls.kind == ScreenKind.BATTLE_RESULT:
            fallback_st = (
                (self.active_squad_prep.stage_id, self.active_squad_prep.stage_code)
                if (self.active_squad_prep is not None and self.active_squad_prep.stage_code)
                else self.last_stage_hint
            )
            fallback_cm = bool(self.active_squad_prep.challenge_mode) if self.active_squad_prep else False
            outcome = parse_battle_outcome_from_words(
                cls.ocr_words,
                frame_bgr,
                known_stage_map=self.known_stage_map,
                fallback_stage=fallback_st,
                fallback_cm=fallback_cm,
                now_ts=ts,
            )
            if outcome is None:
                return events
            out_key = (outcome.stage_code, outcome.cleared)
            if (
                self._last_outcome_key == out_key
                and (ts - self._last_outcome_ts) < self.outcome_cooldown_sec
            ):
                return events
            self._last_outcome_key = out_key
            self._last_outcome_ts = ts

            prep = self.active_squad_prep
            if prep is not None and (ts - prep.captured_at) > 1500.0:
                prep = None
            squad = [m.model_copy() for m in prep.members] if prep is not None else []
            op_names = list(prep.operator_names) if prep is not None else []

            tracked_placements: list[ClearPlacement] = []
            if self.active_battle_tracker is not None:
                tracked_placements = self.active_battle_tracker.to_clear_placements()
                pl_ex = self.active_battle_tracker.to_placement_example(
                    cleared=outcome.cleared,
                    stars=outcome.stars,
                )
                if pl_ex is not None:
                    self.placement_examples.insert(0, pl_ex)
                self.active_battle_tracker = None

            self._draft_seq += 1
            now_iso = datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S")
            res_txt = f"성공 {outcome.stars}★" if outcome.cleared else "실패"
            draft = LiveRecordDraft(
                draft_id=f"live_{self._draft_seq:03d}",
                stage_id=outcome.stage_id or outcome.stage_code or "UNKNOWN",
                stage_code=outcome.stage_code or "(스테이지 미인식)",
                cleared=outcome.cleared,
                stars=outcome.stars,
                challenge_mode=outcome.challenge_mode,
                squad=squad,
                operator_names=op_names,
                captured_at=now_iso,
                notes=f"실시간 감지 ({outcome.raw_banner})",
                placements=tracked_placements,
            )
            self.drafts.insert(0, draft)
            sq_txt = f"편성 {len(squad)}명" if squad else "편성 미감지(편집 필요)"
            pl_txt = f" · 배치 {len(tracked_placements)}건" if tracked_placements else ""
            events.append(
                LiveMonitorEvent(
                    kind="record_draft",
                    screen_kind=ScreenKind.BATTLE_RESULT,
                    classification=cls,
                    message=f"전투 결과 감지: [{draft.stage_code}] {res_txt} · {sq_txt}{pl_txt}",
                    record_draft=draft,
                )
            )
            return events

        if cls.kind == ScreenKind.SQUAD_PREP:
            # 1. Text/word-based extraction (stage code, CM flag, explicit S1/S2/S3 tags, fallback names)
            prep = parse_squad_prep_from_words(
                cls.ocr_words,
                self.matcher,
                self.roster,
                known_stage_map=self.known_stage_map,
                fallback_stage=self.last_stage_hint,
                has_start_button=True,
                now_ts=ts,
            )
            # 2. Visual 2x6 Squad Card scan (PortraitMatcher 1346 skins + SkillIconMatcher + clean footer OCR!)
            #    Dramatically outperforms raw whole-image OCR on dark battle-prep screens.
            visual_skills: dict[str, int] = {}
            card_hits = scan_squad_prep_cards(
                frame_bgr,
                self.matcher,
                self.roster,
                tess_cmd=self._tess_cmd,
                detected_skills_out=visual_skills,
            )
            if card_hits:
                existing_skill = {m.char_id: m.skill_slot for m in (prep.members if prep else [])}
                fused_members: list[ClearSquadMember] = []
                fused_names: list[str] = []
                seen_cids: set[str] = set()
                for op, eff_p, eff_lv in card_hits[:13]:
                    seen_cids.add(op.char_id)
                    max_slot = len(op.skills) if op.skills else 0
                    def_slot = min(max_slot, eff_p + 1) if max_slot > 0 else 0
                    sk_slot = visual_skills.get(op.char_id, existing_skill.get(op.char_id, def_slot))
                    if max_slot > 0:
                        sk_slot = max(1, min(max_slot, sk_slot))
                    else:
                        sk_slot = 0
                    fused_members.append(
                        ClearSquadMember(
                            char_id=op.char_id,
                            skill_slot=sk_slot,
                            phase=eff_p,
                            level=eff_lv,
                        )
                    )
                    fused_names.append(op.name)
                # Append any additional operator matched by freeform OCR that wasn't in card boxes
                if prep is not None:
                    for m, nm in zip(prep.members, prep.operator_names):
                        if m.char_id not in seen_cids and len(fused_members) < 13:
                            seen_cids.add(m.char_id)
                            fused_members.append(m)
                            fused_names.append(nm)
                st_id = (prep.stage_id if prep and prep.stage_code else self.last_stage_hint[0])
                st_code = (prep.stage_code if prep and prep.stage_code else self.last_stage_hint[1])
                prep = DetectedSquadPrep(
                    stage_code=st_code,
                    stage_id=st_id or st_code,
                    challenge_mode=bool(prep.challenge_mode) if prep is not None else False,
                    members=fused_members,
                    operator_names=fused_names,
                    captured_at=ts,
                )

            if prep is not None and (prep.members or prep.stage_code):
                self.active_squad_prep = prep
                self.active_battle_tracker = None
                if prep.stage_code:
                    self.last_stage_hint = (prep.stage_id or prep.stage_code, prep.stage_code)
                nm_preview = ", ".join(prep.operator_names[:6])
                if len(prep.operator_names) > 6:
                    nm_preview += f" 외 {len(prep.operator_names) - 6}명"
                events.append(
                    LiveMonitorEvent(
                        kind="squad_prep",
                        screen_kind=ScreenKind.SQUAD_PREP,
                        classification=cls,
                        message=(
                            f"전투 편성 대기 감지: [{prep.stage_code or '?'}] "
                            f"{len(prep.members)}명 ({nm_preview or '대원 미인식'})"
                        ),
                        squad_prep=prep,
                    )
                )
            return events

        # Stage 2 In-Battle Placement Tracking (when stage_repo & active_squad_prep are available)
        if (
            cls.kind == ScreenKind.IN_BATTLE
            and self.enable_battle_watch
            and self.enable_battle_placement_watch
            and self.active_squad_prep is not None
            and self.active_squad_prep.members
            and self.stage_repo is not None
        ):
            if self.active_battle_tracker is None:
                st_query = self.active_squad_prep.stage_id or self.active_squad_prep.stage_code
                if st_query:
                    try:
                        stage_prof = self.stage_repo.load_stage(st_query)  # type: ignore[attr-defined]
                        self.active_battle_tracker = BattlePlacementTracker(
                            stage_prof,
                            self.active_squad_prep.members,
                            self._op_by_id,
                        )
                    except Exception:
                        self.active_battle_tracker = None
            if self.active_battle_tracker is not None:
                new_pls = self.active_battle_tracker.process_battle_frame(frame_bgr, ts)
                for tp in new_pls:
                    op_nm = self._op_by_id[tp.char_id].name if tp.char_id in self._op_by_id else tp.char_id
                    events.append(
                        LiveMonitorEvent(
                            kind="placement_detected",
                            screen_kind=ScreenKind.IN_BATTLE,
                            classification=cls,
                            message=(
                                f"배치 #{tp.order} 감지: {op_nm} → ({tp.col},{tp.row}) "
                                f"dir={tp.direction} [{tp.direction_source}]"
                            ),
                        )
                    )
            return events

        # OTHER_MENU / UNKNOWN: intentional no-op
        return events


def compute_adaptive_poll_interval(
    screen_kind: ScreenKind,
    *,
    idle_sec: float = 0.0,
    had_events: bool = False,
    track_placements: bool = False,
) -> float:
    """Return an adaptive polling interval (seconds) balancing responsiveness and low CPU usage."""
    if screen_kind == ScreenKind.IN_BATTLE:
        return 0.20 if track_placements else 3.0
    if had_events and screen_kind in (ScreenKind.ROSTER_LIST, ScreenKind.SQUAD_PREP):
        return 0.35
    if idle_sec >= 5.0:
        return 2.0
    if screen_kind in (ScreenKind.ROSTER_LIST, ScreenKind.SQUAD_PREP):
        return 0.40
    if screen_kind == ScreenKind.BATTLE_RESULT:
        return 1.0
    return 0.75

