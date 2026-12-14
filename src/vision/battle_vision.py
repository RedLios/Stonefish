"""Real-time Arknights in-battle HUD vision readers (DP, kills, LP, speed, pause, SP icon).

Complements `src/live_monitor.py` (screen classification & result parsing) and
`src/battle_tracker.py` (homography + deployment deck tracking) for read-only
HUD telemetry and optional closed-loop addons (`addons/autoplay/`).

Headless-safe: OpenCV + NumPy + optional OCR callable, zero PyQt5 dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from src.vision.ocr_backend import is_winrt_ocr_supported, run_winrt_ocr_images

_INT_RE = re.compile(r"\d+")
_FRAC_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


@dataclass(frozen=True)
class BattleHudROIs:
    """Normalized `[0, 1]` `(x1, y1, x2, y2)` HUD bounding boxes for 16:9 Arknights frames."""

    # Bottom-right DP cost readout directly above the deployment card strip
    dp_roi: tuple[float, float, float, float] = (0.905, 0.715, 0.992, 0.805)
    # Top-center enemy kill counter (e.g. "12/40")
    kills_roi: tuple[float, float, float, float] = (0.370, 0.008, 0.490, 0.072)
    # Top-center objective Life Points counter (e.g. "3")
    life_roi: tuple[float, float, float, float] = (0.520, 0.008, 0.625, 0.072)
    # Top-right pause icon
    pause_roi: tuple[float, float, float, float] = (0.925, 0.014, 0.986, 0.105)
    # Top-right 1x / 2x speed icon
    speed_roi: tuple[float, float, float, float] = (0.848, 0.014, 0.916, 0.105)
    # Center pause banner strip shown when battle is paused
    pause_banner_roi: tuple[float, float, float, float] = (0.350, 0.430, 0.650, 0.570)


@dataclass(frozen=True)
class LiveBattleHudState:
    """Parsed real-time HUD snapshot from one in-battle frame."""

    dp: int | None = None
    kills: int | None = None
    total_enemies: int | None = None
    life_points: int | None = None
    is_paused: bool = False
    is_2x_speed: bool = False
    timestamp: float = 0.0


def crop_normalized_roi(
    frame_bgr: np.ndarray,
    roi: tuple[float, float, float, float],
) -> np.ndarray:
    """Crop a normalized `(x1, y1, x2, y2)` box from `frame_bgr` safely."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(roi[0] * w))))
    y1 = max(0, min(h - 1, int(round(roi[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(roi[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(roi[3] * h))))
    return frame_bgr[y1:y2, x1:x2]


def _preprocess_hud_digits(crop_bgr: np.ndarray) -> np.ndarray:
    """Upscale and high-contrast threshold bright white Arknights HUD digits for clean OCR."""
    if crop_bgr.size == 0:
        return crop_bgr
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(scaled, 185, 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def _default_ocr_text(crop_bgr: np.ndarray) -> str:
    """Read short numeric text from a HUD crop using Stonefish's WinRT OCR worker when available."""
    if crop_bgr.size == 0 or not is_winrt_ocr_supported():
        return ""
    try:
        prep = _preprocess_hud_digits(crop_bgr)
        results = run_winrt_ocr_images([prep], mode="card", timeout_sec=4.0)
        if not results:
            return ""
        first = results[0]
        if isinstance(first, dict):
            if first.get("text"):
                return str(first["text"]).strip()
            words = first.get("words") or first.get("lines") or []
            parts: list[str] = []
            for w in words:
                if isinstance(w, dict) and w.get("text"):
                    parts.append(str(w["text"]))
                elif isinstance(w, str):
                    parts.append(w)
            return " ".join(parts).strip()
        return ""
    except Exception:
        return ""


def parse_dp_text(text: str) -> int | None:
    """Extract a valid Arknights DP cost integer (`0..99`) from OCR text."""
    cleaned = text.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
    nums = [int(m.group(0)) for m in _INT_RE.finditer(cleaned)]
    valid = [n for n in nums if 0 <= n <= 99]
    return valid[-1] if valid else None


def parse_kills_text(text: str) -> tuple[int | None, int | None]:
    """Extract `(kills, total_enemies)` from strings like `'12/40'` or `'12 / 40'`."""
    cleaned = text.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
    m = _FRAC_RE.search(cleaned)
    if m:
        k, tot = int(m.group(1)), int(m.group(2))
        if 0 <= k <= max(tot, 999) and 1 <= tot <= 999:
            return (k, tot)
    nums = [int(x.group(0)) for x in _INT_RE.finditer(cleaned)]
    if len(nums) >= 2 and nums[1] >= nums[0] and nums[1] <= 999:
        return (nums[0], nums[1])
    if len(nums) == 1 and 0 <= nums[0] <= 999:
        return (nums[0], None)
    return (None, None)


def parse_life_text(text: str) -> int | None:
    """Extract objective Life Points (`0..99`) from OCR text."""
    cleaned = text.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
    nums = [int(m.group(0)) for m in _INT_RE.finditer(cleaned)]
    valid = [n for n in nums if 0 <= n <= 99]
    return valid[0] if valid else None


class BattleVision:
    """Closed-loop battle HUD, SP-ready, and radial button detector for emulator play."""

    def __init__(
        self,
        *,
        rois: BattleHudROIs | None = None,
        ocr_reader: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        self.rois = rois or BattleHudROIs()
        self._ocr_reader = ocr_reader or _default_ocr_text

    def read_dp(self, frame_bgr: np.ndarray) -> int | None:
        crop = crop_normalized_roi(frame_bgr, self.rois.dp_roi)
        return parse_dp_text(self._ocr_reader(crop))

    def read_kills(self, frame_bgr: np.ndarray) -> tuple[int | None, int | None]:
        crop = crop_normalized_roi(frame_bgr, self.rois.kills_roi)
        return parse_kills_text(self._ocr_reader(crop))

    def read_life_points(self, frame_bgr: np.ndarray) -> int | None:
        crop = crop_normalized_roi(frame_bgr, self.rois.life_roi)
        return parse_life_text(self._ocr_reader(crop))

    def detect_paused(self, frame_bgr: np.ndarray) -> bool:
        """Detect Arknights' crimson/red pause stripe or highlighted pause icon."""
        banner = crop_normalized_roi(frame_bgr, self.rois.pause_banner_roi)
        if banner.size == 0:
            return False
        hsv = cv2.cvtColor(banner, cv2.COLOR_BGR2HSV)
        # Arknights pause banner uses high-saturation crimson red (hue near 0 or 175)
        red_mask = ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 168)) & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 110)
        red_ratio = float(np.mean(red_mask))
        return red_ratio >= 0.14

    def detect_2x_speed(self, frame_bgr: np.ndarray) -> bool:
        """Detect active 2x speed icon (high bright-white/cyan pixel ratio inside `speed_roi`)."""
        crop = crop_normalized_roi(frame_bgr, self.rois.speed_roi)
        if crop.size == 0:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # 2x mode lights up with bright cyan/white highlight relative to muted 1x gray
        bright_cyan = (hsv[:, :, 0] >= 80) & (hsv[:, :, 0] <= 115) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 170)
        return float(np.mean(bright_cyan)) >= 0.08

    def read_hud(self, frame_bgr: np.ndarray, *, timestamp: float = 0.0) -> LiveBattleHudState:
        """Read all real-time HUD signals from a single battle frame."""
        dp = self.read_dp(frame_bgr)
        kills, total_enemies = self.read_kills(frame_bgr)
        lp = self.read_life_points(frame_bgr)
        return LiveBattleHudState(
            dp=dp,
            kills=kills,
            total_enemies=total_enemies,
            life_points=lp,
            is_paused=self.detect_paused(frame_bgr),
            is_2x_speed=self.detect_2x_speed(frame_bgr),
            timestamp=float(timestamp),
        )

    def detect_skill_ready_near(
        self,
        frame_bgr: np.ndarray,
        tile_xy: tuple[int, int],
        *,
        radius_frac: float = 0.045,
    ) -> bool:
        """Check for the bright orange/gold SP-ready emblem hovering above a deployed operator."""
        h, w = frame_bgr.shape[:2]
        rad = max(14, int(round(radius_frac * w)))
        tx, ty = int(tile_xy[0]), int(tile_xy[1])
        # SP-ready bubble sits directly above the operator sprite
        x1 = max(0, tx - rad)
        x2 = min(w, tx + rad)
        y1 = max(0, ty - int(rad * 1.9))
        y2 = min(h, ty - int(rad * 0.2))
        if x2 <= x1 or y2 <= y1:
            return False
        patch = frame_bgr[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # Vivid orange-gold SP emblem (H in [10, 32], S >= 150, V >= 180)
        gold_mask = (
            (hsv[:, :, 0] >= 10)
            & (hsv[:, :, 0] <= 32)
            & (hsv[:, :, 1] >= 150)
            & (hsv[:, :, 2] >= 180)
        )
        return float(np.mean(gold_mask)) >= 0.045

    def detect_selected_unit_buttons(
        self,
        frame_bgr: np.ndarray,
        tile_xy: tuple[int, int],
        *,
        search_radius_frac: float = 0.20,
    ) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        """Locate `(skill_button_xy, retreat_button_xy)` around a selected deployed operator.

        Returns `(None, None)` when buttons are not confidently visible so callers can fall
        back cleanly to canonical offset coordinates.
        """
        h, w = frame_bgr.shape[:2]
        rad = max(40, int(round(search_radius_frac * w)))
        tx, ty = int(tile_xy[0]), int(tile_xy[1])
        x1 = max(0, tx - rad)
        x2 = min(w, tx + rad)
        y1 = max(0, ty - rad)
        y2 = min(h, ty + rad)
        if x2 <= x1 or y2 <= y1:
            return (None, None)

        patch = frame_bgr[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

        # Skill activation button: vivid cyan/sky-blue circular glow to the right of operator
        skill_mask = (
            (hsv[:, :, 0] >= 85)
            & (hsv[:, :, 0] <= 115)
            & (hsv[:, :, 1] >= 140)
            & (hsv[:, :, 2] >= 170)
        )
        # Retreat button: vivid crimson-red circular icon to the upper-left of operator
        retreat_mask = (
            ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 150)
            & (hsv[:, :, 2] >= 150)
        )

        skill_xy = _mask_centroid_global(skill_mask, x1, y1, min_pixels=80)
        retreat_xy = _mask_centroid_global(retreat_mask, x1, y1, min_pixels=80)
        return (skill_xy, retreat_xy)


def _mask_centroid_global(
    mask: np.ndarray,
    offset_x: int,
    offset_y: int,
    *,
    min_pixels: int = 80,
) -> tuple[int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return None
    return (int(round(float(np.mean(xs)))) + offset_x, int(round(float(np.mean(ys)))) + offset_y)
