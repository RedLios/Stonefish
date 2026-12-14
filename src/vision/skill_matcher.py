"""Visual per-operator skill icon matcher (`S1`/`S2`/`S3`) for Squad Prep scanning.

Uses locally cached official skill icons from `ArknightsGameResource/skill`
(`data/skill_icons/{icon_key}.png`). Because the operator is already identified
on each Squad Prep card, matching the cropped skill badge against ONLY that
operator's 1–3 candidate skills achieves very high accuracy in <0.2ms per card.

Pure Python + OpenCV + NumPy (zero PyQt5 dependency).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.core.config import DATA_DIR, SKILL_ICON_CACHE_DIR
from src.core.models import OperatorStats
from src.core.unit_icons import load_skill_icon_id_map, sanitize_icon_id

_W_LAB = 0.54
_W_GRAD = 0.30
_W_HIST = 0.16
_SKILL_DESC_DIM = (16 * 16 * 3) + (12 * 12 * 2) + (8 * 6)  # 768 + 288 + 48 = 1104


@dataclass(frozen=True)
class SkillIconMatch:
    """Matched skill slot (`0..3`) for an operator card's equipped skill icon."""

    skill_slot: int
    skill_id: str
    score: float
    margin: float


def _composite_rgba_dark(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        bg = np.array([28.0, 30.0, 34.0], dtype=np.float32)
        return np.clip(bgr * alpha + bg[None, None, :] * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
    return img[:, :, :3]


def extract_skill_icon_descriptor(roi_bgr: np.ndarray) -> np.ndarray:
    """Compute a compact 1,104-D L2-normalized descriptor (Lab + Sobel Gradient + HSV Hist)."""
    if roi_bgr is None or roi_bgr.size == 0:
        return np.zeros(_SKILL_DESC_DIM, dtype=np.float32)

    # Trim outer 6% border to ignore dark/white frame edges around the square skill badge
    H, W = roi_bgr.shape[:2]
    m_y = max(0, int(H * 0.06))
    m_x = max(0, int(W * 0.06))
    inner = roi_bgr[m_y : max(m_y + 4, H - m_y), m_x : max(m_x + 4, W - m_x)]
    if inner.size == 0:
        inner = roi_bgr

    small16 = cv2.resize(inner, (16, 16), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small16, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab -= lab.mean(axis=(0, 1), keepdims=True)
    v_lab = lab.reshape(-1)
    n_lab = float(np.linalg.norm(v_lab))
    if n_lab > 1e-6:
        v_lab /= n_lab

    gray24 = cv2.cvtColor(cv2.resize(inner, (24, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(
        np.float32
    )
    gx = cv2.resize(cv2.Sobel(gray24, cv2.CV_32F, 1, 0, ksize=3), (12, 12), interpolation=cv2.INTER_AREA)
    gy = cv2.resize(cv2.Sobel(gray24, cv2.CV_32F, 0, 1, ksize=3), (12, 12), interpolation=cv2.INTER_AREA)
    v_grad = np.concatenate([gx.reshape(-1), gy.reshape(-1)])
    n_grad = float(np.linalg.norm(v_grad))
    if n_grad > 1e-6:
        v_grad /= n_grad

    hsv = cv2.cvtColor(cv2.resize(inner, (24, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 6], [0, 180, 0, 256]).astype(np.float32).reshape(-1)
    hist = np.sqrt(np.maximum(0.0, hist))
    n_hist = float(np.linalg.norm(hist))
    if n_hist > 1e-6:
        hist /= n_hist

    vec = np.concatenate(
        [
            v_lab * np.sqrt(_W_LAB),
            v_grad * np.sqrt(_W_GRAD),
            hist * np.sqrt(_W_HIST),
        ]
    ).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


class SkillIconMatcher:
    """Lazy-cached visual matcher identifying which skill (`S1`/`S2`/`S3`) is equipped on a card."""

    def __init__(
        self,
        *,
        skill_dir: Path = SKILL_ICON_CACHE_DIR,
        data_dir: Path = DATA_DIR,
        server: str = "kr",
    ):
        self.skill_dir = Path(skill_dir)
        self._lock = threading.Lock()
        self._icon_key_map: dict[str, str] = load_skill_icon_id_map(data_dir=data_dir, server=server)
        self._desc_cache: dict[str, np.ndarray | None] = {}

    def resolve_icon_path(self, skill_id: str) -> Path | None:
        key = sanitize_icon_id(self._icon_key_map.get(skill_id, skill_id))
        if not key:
            return None
        for cand in (key, sanitize_icon_id(skill_id)):
            if not cand:
                continue
            p = self.skill_dir / f"{cand}.png"
            if p.is_file() and p.stat().st_size > 32:
                return p
        return None

    def _descriptor_for_skill(self, skill_id: str) -> np.ndarray | None:
        with self._lock:
            if skill_id in self._desc_cache:
                return self._desc_cache[skill_id]
        path = self.resolve_icon_path(skill_id)
        desc: np.ndarray | None = None
        if path is not None:
            try:
                raw = np.fromfile(str(path), dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
                if img is not None and img.size > 0:
                    bgr = _composite_rgba_dark(img)
                    v = extract_skill_icon_descriptor(bgr)
                    if float(np.linalg.norm(v)) > 0.5:
                        desc = v
            except Exception:
                desc = None
        with self._lock:
            self._desc_cache[skill_id] = desc
        return desc

    def match_operator_skill_roi(
        self,
        roi_bgr: np.ndarray,
        op: OperatorStats,
        *,
        min_score: float = 0.42,
    ) -> SkillIconMatch | None:
        """Identify which of `op`'s skills (`S1`/`S2`/`S3`) matches `roi_bgr`."""
        skills = list(op.skills or ())
        if not skills:
            return SkillIconMatch(skill_slot=0, skill_id="", score=1.0, margin=1.0)
        if len(skills) == 1:
            return SkillIconMatch(skill_slot=skills[0].slot, skill_id=skills[0].skill_id, score=1.0, margin=1.0)

        q = extract_skill_icon_descriptor(roi_bgr)
        if float(np.linalg.norm(q)) < 0.5:
            return None

        scored: list[tuple[float, int, str]] = []
        for sk in skills:
            ref = self._descriptor_for_skill(sk.skill_id)
            if ref is None:
                continue
            sim = float(np.dot(q, ref))
            scored.append((sim, int(sk.slot), sk.skill_id))

        if not scored:
            return None
        scored.sort(key=lambda x: x[0], reverse=True)
        best_s, best_slot, best_sid = scored[0]
        second_s = scored[1][0] if len(scored) >= 2 else 0.0
        if best_s < min_score:
            return None
        return SkillIconMatch(
            skill_slot=best_slot,
            skill_id=best_sid,
            score=round(best_s, 4),
            margin=round(best_s - second_s, 4),
        )

    def match_squad_card_skill(
        self,
        img_bgr: np.ndarray,
        card_bbox: tuple[int, int, int, int],
        op: OperatorStats,
        *,
        min_score: float = 0.45,
    ) -> SkillIconMatch | None:
        """Locate & match the square skill icon badge on an Arknights Squad Prep card."""
        skills = list(op.skills or ())
        if not skills:
            return SkillIconMatch(skill_slot=0, skill_id="", score=1.0, margin=1.0)
        if len(skills) == 1:
            return SkillIconMatch(skill_slot=skills[0].slot, skill_id=skills[0].skill_id, score=1.0, margin=1.0)

        x1, y1, x2, y2 = card_bbox
        H, W = img_bgr.shape[:2]
        cw = max(1, x2 - x1)
        ch = max(1, y2 - y1)

        # In Arknights Squad Prep, the equipped skill square sits on the lower-right side of the card
        # (and in some aspect ratios slightly higher). Evaluate 3 tight square candidate boxes and keep best margin.
        side = max(14, int(round(cw * 0.27)))
        cand_anchors = (
            (x2 - side - int(cw * 0.05), y1 + int(ch * 0.64)),
            (x2 - side - int(cw * 0.04), y1 + int(ch * 0.70)),
            (x1 + int(cw * 0.06), y1 + int(ch * 0.68)),
        )
        best: SkillIconMatch | None = None
        for rx1, ry1 in cand_anchors:
            cx1 = max(0, min(W - 4, rx1))
            cy1 = max(0, min(H - 4, ry1))
            cx2 = max(cx1 + 4, min(W, cx1 + side))
            cy2 = max(cy1 + 4, min(H, cy1 + side))
            roi = img_bgr[cy1:cy2, cx1:cx2]
            m = self.match_operator_skill_roi(roi, op, min_score=min_score)
            if m is not None and (best is None or (m.score + 0.35 * m.margin) > (best.score + 0.35 * best.margin)):
                best = m
        return best


_DEFAULT_SKILL_MATCHER: SkillIconMatcher | None = None


def get_default_skill_icon_matcher() -> SkillIconMatcher:
    global _DEFAULT_SKILL_MATCHER
    if _DEFAULT_SKILL_MATCHER is None:
        _DEFAULT_SKILL_MATCHER = SkillIconMatcher()
    return _DEFAULT_SKILL_MATCHER
