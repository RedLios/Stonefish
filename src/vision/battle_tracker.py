"""Stage 2 In-Battle Placement Extractor (Homography + Deck Tracker + Tile/Direction Inference).

Extracts `(char_id, row, col, direction, order)` purely from read-only battle
frames during live play (or recorded gameplay replay), producing:
  - `list[ClearPlacement]` for `ClearRecord.placements`
  - `PlacementExample` directly compatible with `PlacementPolicyValueTransformer`

Architecture:
  1. `BattleMapHomography`: maps `StageProfile.tile_grid (row, col)` <-> screen
     pixels using landmark calibration (red spawn + blue goal boxes) with a
     canonical Arknights 3D perspective camera prior fallback.
  2. `BattleDeckTracker`: monitors the bottom deployment card bar against ONLY
     the known <=12 squad members (via cached `data/avatars/{char_id}.png`
     descriptors), detecting exact deployment order (`READY -> DEPLOYED`) and
     retreat events (`DEPLOYED -> REDEPLOY_CD`).
  3. `BattlePlacementTracker`: combines pre-deploy frame diff inside legal
     buildable tile polygons with cyan attack-range highlight matching (and
     route-geometry fallback) to infer `(row, col, direction)` per deployed unit.

Pure Python + OpenCV + NumPy (headless-safe, zero PyQt5 dependency).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from src.ml.clear_records import ClearPlacement, ClearSquadMember
from src.core.config import AVATAR_CACHE_DIR
from src.core.models import OperatorStats
from src.core.ranges import get_range_offsets_by_id, project_range_to_grid
from src.sim.stage import StageProfile, infer_ground_routes_from_grid

# ------------------------------------------------------------------ Data Models
@dataclass(frozen=True)
class DeckTransitionEvent:
    """Detected operator card transition in the bottom in-battle deployment deck."""

    kind: str  # "deployed" | "retreated"
    char_id: str
    deploy_order: int
    timestamp: float
    confidence: float


@dataclass(frozen=True)
class TrackedPlacement:
    """One automatically extracted in-battle operator deployment."""

    char_id: str
    skill_slot: int
    phase: int
    level: int
    row: int
    col: int
    direction: int  # 0=Right, 1=Down, 2=Left, 3=Up
    order: int
    tile_confidence: float
    direction_source: str  # "range_highlight" | "route_prior"
    timestamp: float

    def to_clear_placement(self) -> ClearPlacement:
        return ClearPlacement(
            char_id=self.char_id,
            row=self.row,
            col=self.col,
            direction=self.direction,
            order=self.order,
        )


# ------------------------------------------------------------------ 1. Map Homography Calibration
class BattleMapHomography:
    """3x3 perspective homography between `StageProfile.tile_grid` and battle screen pixels."""

    def __init__(
        self,
        H_grid_to_screen: np.ndarray,
        *,
        rows: int,
        cols: int,
        frame_w: int,
        frame_h: int,
        source: str = "canonical",
    ):
        self.H_grid_to_screen = np.asarray(H_grid_to_screen, dtype=np.float64).reshape(3, 3)
        self.H_screen_to_grid = np.linalg.inv(self.H_grid_to_screen)
        self.rows = int(rows)
        self.cols = int(cols)
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.source = source

    @classmethod
    def from_canonical_camera(
        cls,
        stage: StageProfile,
        frame_w: int,
        frame_h: int,
        *,
        top_margin_frac: float = 0.13,
        bottom_margin_frac: float = 0.20,
        top_width_frac: float = 0.66,
        bottom_width_frac: float = 0.84,
    ) -> "BattleMapHomography":
        """Build a canonical Arknights-like 3D trapezoid perspective mapping for `stage`."""
        rows = max(1, len(stage.tile_grid))
        cols = max(1, len(stage.tile_grid[0]) if rows else 1)

        # Fit aspect cleanly inside the upper battle viewport (above bottom deck bar)
        avail_h = frame_h * (1.0 - top_margin_frac - bottom_margin_frac)
        cx = frame_w * 0.50
        top_y = frame_h * top_margin_frac
        bot_y = top_y + avail_h

        # Respect map aspect ratio so narrow/tall stages aren't over-stretched horizontally
        aspect_scale = min(1.0, (cols / max(1.0, float(rows))) / 1.55)
        aspect_scale = max(0.55, aspect_scale)
        tw = frame_w * top_width_frac * aspect_scale
        bw = frame_w * bottom_width_frac * aspect_scale

        src = np.array(
            [
                [0.0, 0.0],
                [float(cols), 0.0],
                [float(cols), float(rows)],
                [0.0, float(rows)],
            ],
            dtype=np.float32,
        )
        dst = np.array(
            [
                [cx - tw * 0.5, top_y],
                [cx + tw * 0.5, top_y],
                [cx + bw * 0.5, bot_y],
                [cx - bw * 0.5, bot_y],
            ],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(src, dst)
        return cls(H, rows=rows, cols=cols, frame_w=frame_w, frame_h=frame_h, source="canonical")

    @classmethod
    def from_point_correspondences(
        cls,
        grid_pts: Sequence[tuple[float, float]],
        screen_pts: Sequence[tuple[float, float]],
        *,
        rows: int,
        cols: int,
        frame_w: int,
        frame_h: int,
        source: str = "calibrated",
    ) -> "BattleMapHomography | None":
        if len(grid_pts) < 4 or len(grid_pts) != len(screen_pts):
            return None
        src = np.asarray(grid_pts, dtype=np.float32).reshape(-1, 1, 2)
        dst = np.asarray(screen_pts, dtype=np.float32).reshape(-1, 1, 2)
        H, _mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
        if H is None or abs(float(np.linalg.det(H))) < 1e-8:
            return None
        return cls(H, rows=rows, cols=cols, frame_w=frame_w, frame_h=frame_h, source=source)

    @classmethod
    def calibrate_from_frame(
        cls,
        frame_bgr: np.ndarray,
        stage: StageProfile,
    ) -> "BattleMapHomography":
        """Attempt landmark calibration from red spawn (`START`) & blue goal (`END`) tiles.

        Falls back gracefully to `from_canonical_camera` when fewer than 4 distinct
        non-collinear landmarks are reliably visible.
        """
        H_img, W_img = frame_bgr.shape[:2]
        base = cls.from_canonical_camera(stage, W_img, H_img)
        rows = base.rows
        cols = base.cols

        spawn_tiles: list[tuple[int, int]] = []
        goal_tiles: list[tuple[int, int]] = []
        for r in range(rows):
            for c in range(cols):
                tk = stage.tile_grid[r][c].tile_key
                if tk in ("tile_start", "tile_flystart"):
                    spawn_tiles.append((r, c))
                elif tk == "tile_end":
                    goal_tiles.append((r, c))

        if len(spawn_tiles) + len(goal_tiles) < 2:
            return base

        # Inspect only upper 80% battle viewport (exclude bottom deck bar)
        vp_h = int(H_img * 0.80)
        hsv = cv2.cvtColor(frame_bgr[:vp_h, :], cv2.COLOR_BGR2HSV)

        # Red spawn boxes (H in [0..10] or [168..180], high S & V)
        red_mask = (
            (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 168)) & (hsv[:, :, 1] >= 135) & (hsv[:, :, 2] >= 130))
        ).astype(np.uint8) * 255
        # Blue defense boxes (H in [100..124], high S & V)
        blue_mask = (
            ((hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 124) & (hsv[:, :, 1] >= 135) & (hsv[:, :, 2] >= 130))
        ).astype(np.uint8) * 255

        def _extract_centroids(mask: np.ndarray) -> list[tuple[float, float]]:
            k = np.ones((5, 5), np.uint8)
            clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
            n_lbl, _lbls, stats, cents = cv2.connectedComponentsWithStats(clean)
            min_a = max(60, int(W_img * H_img * 0.00025))
            max_a = int(W_img * H_img * 0.03)
            out: list[tuple[float, float]] = []
            for i in range(1, n_lbl):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if min_a <= area <= max_a:
                    out.append((float(cents[i][0]), float(cents[i][1])))
            return out

        red_pts = _extract_centroids(red_mask)
        blue_pts = _extract_centroids(blue_mask)

        # Greedy nearest-neighbor landmark pairing under canonical prior
        grid_corr: list[tuple[float, float]] = []
        scr_corr: list[tuple[float, float]] = []
        max_dist = math.hypot(W_img, H_img) * 0.22

        for tile_list, det_pts in ((spawn_tiles, red_pts), (goal_tiles, blue_pts)):
            used_det: set[int] = set()
            for r, c in tile_list:
                px, py = base.tile_to_screen(r + 0.5, c + 0.5)
                best_i = -1
                best_d = max_dist
                for di, (dx, dy) in enumerate(det_pts):
                    if di in used_det:
                        continue
                    d = math.hypot(dx - px, dy - py)
                    if d < best_d:
                        best_d = d
                        best_i = di
                if best_i >= 0:
                    used_det.add(best_i)
                    grid_corr.append((c + 0.5, r + 0.5))
                    scr_corr.append(det_pts[best_i])

        if len(grid_corr) >= 4:
            # Verify points aren't degenerate/collinear before full homography
            g_arr = np.asarray(grid_corr, dtype=np.float64)
            if (float(np.ptp(g_arr[:, 0])) >= 1.5) and (float(np.ptp(g_arr[:, 1])) >= 1.5):
                cand = cls.from_point_correspondences(
                    grid_corr,
                    scr_corr,
                    rows=rows,
                    cols=cols,
                    frame_w=W_img,
                    frame_h=H_img,
                    source="landmark_homography",
                )
                if cand is not None:
                    # Sanity check: map corners must stay within reasonable viewport bounds
                    c0 = cand.tile_to_screen(0.5, 0.5)
                    c1 = cand.tile_to_screen(rows - 0.5, cols - 0.5)
                    if (
                        -0.25 * W_img <= c0[0] <= 1.25 * W_img
                        and -0.25 * H_img <= c0[1] <= 1.25 * H_img
                        and -0.25 * W_img <= c1[0] <= 1.25 * W_img
                        and -0.25 * H_img <= c1[1] <= 1.25 * H_img
                    ):
                        return cand

        if len(grid_corr) >= 2:
            # 2-3 landmarks: refine translation offset cleanly on top of canonical perspective
            dx_list: list[float] = []
            dy_list: list[float] = []
            for (gx, gy), (sx, sy) in zip(grid_corr, scr_corr):
                bx, by = base.tile_to_screen(gy, gx)
                dx_list.append(sx - bx)
                dy_list.append(sy - by)
            tx = float(np.median(dx_list))
            ty = float(np.median(dy_list))
            T = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
            return cls(
                T @ base.H_grid_to_screen,
                rows=rows,
                cols=cols,
                frame_w=W_img,
                frame_h=H_img,
                source="landmark_shift",
            )

        return base

    def tile_to_screen(self, row_f: float, col_f: float) -> tuple[float, float]:
        """Project continuous `(row_f, col_f)` grid coordinate to `(x, y)` screen pixels."""
        v = self.H_grid_to_screen @ np.array([col_f, row_f, 1.0], dtype=np.float64)
        w = v[2] if abs(v[2]) > 1e-8 else 1e-8
        return (float(v[0] / w), float(v[1] / w))

    def screen_to_tile(self, x: float, y: float) -> tuple[int, int] | None:
        """Inverse-project screen pixel `(x, y)` to integer `(row, col)` tile, or None if outside grid."""
        v = self.H_screen_to_grid @ np.array([x, y, 1.0], dtype=np.float64)
        w = v[2] if abs(v[2]) > 1e-8 else 1e-8
        col = int(math.floor(v[0] / w))
        row = int(math.floor(v[1] / w))
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return (row, col)
        return None

    def tile_polygon(self, row: int, col: int, *, inset: float = 0.08) -> np.ndarray:
        """Return `(4, 2)` int32 screen polygon for tile `(row, col)`."""
        a = inset
        b = 1.0 - inset
        pts = [
            self.tile_to_screen(row + a, col + a),
            self.tile_to_screen(row + a, col + b),
            self.tile_to_screen(row + b, col + b),
            self.tile_to_screen(row + b, col + a),
        ]
        arr = np.round(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        arr[:, 0] = np.clip(arr[:, 0], 0, max(0, self.frame_w - 1))
        arr[:, 1] = np.clip(arr[:, 1], 0, max(0, self.frame_h - 1))
        return arr


# ------------------------------------------------------------------ 2. Bottom Deployment Deck Tracker
def _extract_avatar_descriptor(roi_bgr: np.ndarray) -> np.ndarray:
    """Compact 840-D L2-normalized descriptor (16x16 Lab + 8x9 HSV hist) for deck card matching."""
    if roi_bgr is None or roi_bgr.size == 0:
        return np.zeros(768 + 72, dtype=np.float32)
    small = cv2.resize(roi_bgr, (16, 16), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab -= lab.mean(axis=(0, 1), keepdims=True)
    v_lab = lab.reshape(-1)
    n1 = float(np.linalg.norm(v_lab))
    if n1 > 1e-6:
        v_lab /= n1

    hsv = cv2.cvtColor(cv2.resize(roi_bgr, (24, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [9, 8], [0, 180, 0, 256]).astype(np.float32).reshape(-1)
    hist = np.sqrt(np.maximum(0.0, hist))
    n2 = float(np.linalg.norm(hist))
    if n2 > 1e-6:
        hist /= n2

    vec = np.concatenate([v_lab * math.sqrt(0.70), hist * math.sqrt(0.30)]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    if n > 1e-6:
        vec /= n
    return vec


def _extract_avatar_luma_descriptor(roi_bgr: np.ndarray) -> np.ndarray:
    """Color-invariant 544-D descriptor (16x16 zero-mean luminance + 12x12 Sobel) for dimmed/cooldown cards."""
    if roi_bgr is None or roi_bgr.size == 0:
        return np.zeros(256 + 288, dtype=np.float32)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g16 = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    g16 -= g16.mean()
    v_luma = g16.reshape(-1)
    n1 = float(np.linalg.norm(v_luma))
    if n1 > 1e-6:
        v_luma /= n1

    g24 = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA)
    gx = cv2.resize(cv2.Sobel(g24, cv2.CV_32F, 1, 0, ksize=3), (12, 12), interpolation=cv2.INTER_AREA)
    gy = cv2.resize(cv2.Sobel(g24, cv2.CV_32F, 0, 1, ksize=3), (12, 12), interpolation=cv2.INTER_AREA)
    v_grad = np.concatenate([gx.reshape(-1), gy.reshape(-1)])
    n2 = float(np.linalg.norm(v_grad))
    if n2 > 1e-6:
        v_grad /= n2

    vec = np.concatenate([v_luma * math.sqrt(0.55), v_grad * math.sqrt(0.45)]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    if n > 1e-6:
        vec /= n
    return vec


class BattleDeckTracker:
    """Monitors the bottom deployment deck bar against the <=12 squad operators."""

    def __init__(
        self,
        squad_char_ids: Sequence[str],
        *,
        avatar_dir: Path = AVATAR_CACHE_DIR,
        custom_avatars: Mapping[str, np.ndarray] | None = None,
        min_match_score: float = 0.56,
        confirm_missing_frames: int = 1,
    ):
        self.squad_char_ids: list[str] = list(dict.fromkeys(squad_char_ids))
        self.avatar_dir = Path(avatar_dir)
        self.min_match_score = float(min_match_score)
        self.confirm_missing_frames = max(1, int(confirm_missing_frames))

        self._refs: dict[str, np.ndarray] = {}
        self._luma_refs: dict[str, np.ndarray] = {}
        self._load_references(custom_avatars=custom_avatars)

        # Per-operator state: "in_deck" | "deployed"
        self._state: dict[str, str] = {}
        self._missing_streak: dict[str, int] = {}
        self._deploy_counter: int = 0
        self._last_deck_thumb: np.ndarray | None = None

    def _load_references(self, *, custom_avatars: Mapping[str, np.ndarray] | None = None) -> None:
        for cid in self.squad_char_ids:
            if custom_avatars and cid in custom_avatars:
                self._refs[cid] = _extract_avatar_descriptor(custom_avatars[cid])
                self._luma_refs[cid] = _extract_avatar_luma_descriptor(custom_avatars[cid])
                continue
            p = self.avatar_dir / f"{cid}.png"
            if not p.is_file():
                continue
            try:
                raw = np.fromfile(str(p), dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
                if img is None or img.size == 0:
                    continue
                if img.ndim == 3 and img.shape[2] == 4:
                    alpha = img[:, :, 3:4].astype(np.float32) / 255.0
                    bgr = np.clip(img[:, :, :3].astype(np.float32) * alpha + 42.0 * (1.0 - alpha), 0, 255).astype(
                        np.uint8
                    )
                elif img.ndim == 2:
                    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                else:
                    bgr = img[:, :, :3]
                self._refs[cid] = _extract_avatar_descriptor(bgr)
                self._luma_refs[cid] = _extract_avatar_luma_descriptor(bgr)
            except Exception:
                continue

    @property
    def ready_reference_count(self) -> int:
        return len(self._refs)

    def deck_strip_changed(self, frame_bgr: np.ndarray, *, min_diff: float = 3.0) -> bool:
        """Ultra-fast (~0.2ms) check whether the bottom deployment deck strip changed."""
        H, W = frame_bgr.shape[:2]
        roi = frame_bgr[int(H * 0.80) : H, int(W * 0.08) : W]
        if roi.size == 0:
            return False
        th = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (128, 20), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        if self._last_deck_thumb is None:
            self._last_deck_thumb = th
            return True
        diff = float(np.mean(np.abs(th - self._last_deck_thumb)))
        if diff >= min_diff:
            self._last_deck_thumb = th
            return True
        return False

    @staticmethod
    def detect_deck_card_boxes(frame_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect deployment card bounding boxes along the bottom bar (`y: 80%..99%`)."""
        H, W = frame_bgr.shape[:2]
        y1 = int(H * 0.81)
        y2 = int(H * 0.99)
        if y2 - y1 < 24 or W < 120:
            return []

        strip = frame_bgr[y1:y2, :]
        sh, sw = strip.shape[:2]
        # Arknights battle deployment cards are roughly square/slightly tall (~0.85..1.05 * strip_h)
        # anchored along the bottom-right edge.
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV).astype(np.float32)
        # Estimate dark bar baseline from the lowest-brightness columns (immune to dark-pixel HSV S noise)
        col_mean = np.mean(gray, axis=0)
        bg_level = float(np.percentile(col_mean, 20))
        bright_sat = np.where(gray > bg_level + 18.0, hsv[:, :, 1], 0.0)
        col_energy = (
            np.std(gray, axis=0)
            + 0.55 * np.maximum(0.0, col_mean - bg_level)
            + 0.15 * np.mean(bright_sat, axis=0)
        )
        active = col_energy >= max(16.0, float(np.percentile(col_energy, 25)) + 14.0)

        # Find contiguous horizontal card spans (or subdivide wide merged spans by expected card width)
        est_card_w = max(28, int(round(sh * 0.88)))
        boxes: list[tuple[int, int, int, int]] = []
        in_seg = False
        seg_start = 0
        for x in range(sw + 1):
            val = bool(active[x]) if x < sw else False
            if val and not in_seg:
                in_seg = True
                seg_start = x
            elif not val and in_seg:
                in_seg = False
                seg_w = x - seg_start
                if seg_w >= int(est_card_w * 0.65):
                    n_cards = max(1, int(round(seg_w / float(est_card_w))))
                    step = seg_w / float(n_cards)
                    for k in range(n_cards):
                        cx1 = int(round(seg_start + k * step))
                        cx2 = int(round(seg_start + (k + 1) * step))
                        if cx2 - cx1 >= 20:
                            boxes.append((cx1, y1, cx2, y2))
        return boxes

    def identify_visible_deck(
        self,
        frame_bgr: np.ndarray,
        *,
        card_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    ) -> dict[str, tuple[float, bool]]:
        """Return `{char_id: (match_score, is_on_cooldown_or_dim)}` for cards currently visible in the deck."""
        if not self._refs:
            return {}
        boxes = list(card_boxes) if card_boxes is not None else self.detect_deck_card_boxes(frame_bgr)
        if not boxes:
            return {}

        cids = list(self._refs.keys())
        ref_mat = np.stack([self._refs[c] for c in cids], axis=0)
        luma_mat = np.stack([self._luma_refs[c] for c in cids], axis=0)

        # Greedy best-score unique assignment of detected boxes to squad operators
        candidates: list[tuple[float, int, str, bool]] = []
        for bi, (x1, y1, x2, y2) in enumerate(boxes):
            roi = frame_bgr[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            # Crop central portrait band (avoiding top DP cost badge & bottom class bar)
            rh, rw = roi.shape[:2]
            inner = roi[int(rh * 0.08) : max(4, int(rh * 0.88)), int(rw * 0.05) : max(4, int(rw * 0.95))]
            hsv_i = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
            is_dim = float(hsv_i[:, :, 1].mean()) < 35.0 and float(hsv_i[:, :, 2].mean()) < 110.0
            if is_dim:
                # Redeploy cooldown / insufficient DP cards are grayscaled -> use color-invariant luma+gradient!
                q_l = _extract_avatar_luma_descriptor(inner)
                sims = luma_mat @ q_l
            else:
                q = _extract_avatar_descriptor(inner)
                sims = ref_mat @ q
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if best_sim >= self.min_match_score:
                candidates.append((best_sim, bi, cids[best_idx], is_dim))

        candidates.sort(key=lambda x: x[0], reverse=True)
        used_boxes: set[int] = set()
        found: dict[str, tuple[float, bool]] = {}
        for sim, bi, cid, is_dim in candidates:
            if bi in used_boxes or cid in found:
                continue
            used_boxes.add(bi)
            found[cid] = (sim, is_dim)
        return found

    def update(
        self,
        frame_bgr: np.ndarray,
        ts: float,
        *,
        card_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    ) -> list[DeckTransitionEvent]:
        """Process one battle frame and return any newly detected deploy/retreat events."""
        visible = self.identify_visible_deck(frame_bgr, card_boxes=card_boxes)
        events: list[DeckTransitionEvent] = []

        # First observation initializes known deck residents
        if not self._state:
            for cid in visible:
                self._state[cid] = "in_deck"
                self._missing_streak[cid] = 0
            return []

        # 1) Any newly spotted squad operator not yet tracked joins as "in_deck"
        #    If previously "deployed" and now back in deck -> RETREATED!
        for cid, (score, _is_dim) in visible.items():
            prev = self._state.get(cid)
            if prev is None:
                self._state[cid] = "in_deck"
                self._missing_streak[cid] = 0
            elif prev == "deployed":
                self._state[cid] = "in_deck"
                self._missing_streak[cid] = 0
                events.append(
                    DeckTransitionEvent(
                        kind="retreated",
                        char_id=cid,
                        deploy_order=0,
                        timestamp=ts,
                        confidence=round(score, 4),
                    )
                )
            else:
                self._missing_streak[cid] = 0

        # 2) Any operator previously "in_deck" that disappeared -> DEPLOYED!
        for cid in list(self._state.keys()):
            if self._state[cid] == "in_deck" and cid not in visible:
                self._missing_streak[cid] = self._missing_streak.get(cid, 0) + 1
                if self._missing_streak[cid] >= self.confirm_missing_frames:
                    self._state[cid] = "deployed"
                    self._missing_streak[cid] = 0
                    self._deploy_counter += 1
                    events.append(
                        DeckTransitionEvent(
                            kind="deployed",
                            char_id=cid,
                            deploy_order=self._deploy_counter,
                            timestamp=ts,
                            confidence=0.90,
                        )
                    )

        return events


# ------------------------------------------------------------------ 3. Tile & Direction Inference
def _tile_cyan_activation_map(frame_bgr: np.ndarray, homography: BattleMapHomography) -> np.ndarray:
    """Measure per-tile cyan/blue attack-range highlight ratio in `[0, 1]` across `(rows, cols)`."""
    H_img, W_img = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Arknights aiming attack-range highlight is translucent bright cyan/sky-blue (H ~ 84..116)
    cyan = (
        (hsv[:, :, 0] >= 82)
        & (hsv[:, :, 0] <= 118)
        & (hsv[:, :, 1] >= 85)
        & (hsv[:, :, 2] >= 120)
    ).astype(np.uint8)

    grid = np.zeros((homography.rows, homography.cols), dtype=np.float32)
    mask = np.zeros((H_img, W_img), dtype=np.uint8)
    for r in range(homography.rows):
        for c in range(homography.cols):
            poly = homography.tile_polygon(r, c, inset=0.14)
            x0, y0 = int(poly[:, 0].min()), int(poly[:, 1].min())
            x1, y1 = int(poly[:, 0].max()) + 1, int(poly[:, 1].max()) + 1
            if x1 <= x0 or y1 <= y0:
                continue
            sub_m = mask[y0:y1, x0:x1]
            sub_m.fill(0)
            cv2.fillConvexPoly(sub_m, poly - np.array([x0, y0], dtype=np.int32), 1)
            area = int(sub_m.sum())
            if area > 0:
                grid[r, c] = float((cyan[y0:y1, x0:x1] & sub_m).sum()) / float(area)
    return grid


def _tile_diff_map(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    homography: BattleMapHomography,
) -> np.ndarray:
    """Compute per-tile mean RGB visual change inside each projected tile polygon."""
    if before_bgr.shape != after_bgr.shape:
        after_bgr = cv2.resize(after_bgr, (before_bgr.shape[1], before_bgr.shape[0]))
    H_img, W_img = before_bgr.shape[:2]
    diff = np.mean(np.abs(after_bgr.astype(np.float32) - before_bgr.astype(np.float32)), axis=2)

    grid = np.zeros((homography.rows, homography.cols), dtype=np.float32)
    mask = np.zeros((H_img, W_img), dtype=np.uint8)
    for r in range(homography.rows):
        for c in range(homography.cols):
            poly = homography.tile_polygon(r, c, inset=0.10)
            x0, y0 = int(poly[:, 0].min()), int(poly[:, 1].min())
            x1, y1 = int(poly[:, 0].max()) + 1, int(poly[:, 1].max()) + 1
            if x1 <= x0 or y1 <= y0:
                continue
            sub_m = mask[y0:y1, x0:x1]
            sub_m.fill(0)
            cv2.fillConvexPoly(sub_m, poly - np.array([x0, y0], dtype=np.int32), 1)
            pts = sub_m > 0
            if np.any(pts):
                grid[r, c] = float(diff[y0:y1, x0:x1][pts].mean())
    return grid


class BattlePlacementTracker:
    """End-to-end Stage 2 battle placement & direction tracker for one live battle."""

    def __init__(
        self,
        stage: StageProfile,
        squad: Sequence[ClearSquadMember],
        operator_by_id: Mapping[str, OperatorStats],
        *,
        avatar_dir: Path = AVATAR_CACHE_DIR,
        custom_avatars: Mapping[str, np.ndarray] | None = None,
        homography: BattleMapHomography | None = None,
        confirm_missing_frames: int = 1,
    ):
        self.stage = stage
        self.squad_by_cid: dict[str, ClearSquadMember] = {m.char_id: m for m in squad}
        self.operator_by_id = operator_by_id
        self.homography: BattleMapHomography | None = homography

        self.deck_tracker = BattleDeckTracker(
            [m.char_id for m in squad],
            avatar_dir=avatar_dir,
            custom_avatars=custom_avatars,
            confirm_missing_frames=confirm_missing_frames,
        )

        # Precompute enemy path heat for route-prior direction fallback
        rows = len(stage.tile_grid)
        cols = len(stage.tile_grid[0]) if rows else 0
        self._route_heat = np.zeros((rows, cols), dtype=np.float32)
        routes = list(stage.routes_preview or ()) or infer_ground_routes_from_grid(stage.tile_grid)
        for rt in routes:
            pts = getattr(rt, "points", rt)
            for pt in pts:
                rr, cc = int(pt[1]), int(pt[0])
                if 0 <= rr < rows and 0 <= cc < cols:
                    self._route_heat[rr, cc] += 1.0

        self._pre_deploy_frame: np.ndarray | None = None
        self._base_cyan_map: np.ndarray | None = None
        self._recent_cyan_map: np.ndarray | None = None
        self._recent_cyan_ts: float = -1e9
        self._occupied_by_cid: dict[str, tuple[int, int]] = {}
        self.placements: list[TrackedPlacement] = []
        self.retreats: list[tuple[str, float]] = []

    def _legal_tiles_for(self, char_id: str) -> list[tuple[int, int]]:
        op = self.operator_by_id.get(char_id)
        pos = op.position if op is not None else "ALL"
        occ = set(self._occupied_by_cid.values())
        out: list[tuple[int, int]] = []
        for r, row in enumerate(self.stage.tile_grid):
            for c, cell in enumerate(row):
                if (r, c) in occ:
                    continue
                bt = cell.buildable_type
                if bt == "NONE":
                    continue
                if pos == "MELEE" and bt not in ("MELEE", "ALL"):
                    continue
                if pos == "RANGED" and bt not in ("RANGED", "ALL"):
                    continue
                out.append((r, c))
        return out

    def _range_cells_for(self, char_id: str, row: int, col: int, direction: int) -> list[tuple[int, int]]:
        op = self.operator_by_id.get(char_id)
        rid = op.range_id if (op is not None and op.range_id) else "1-1"
        offsets = get_range_offsets_by_id(rid)
        rows = len(self.stage.tile_grid)
        cols = len(self.stage.tile_grid[0]) if rows else 0
        return project_range_to_grid(row, col, direction, offsets, rows, cols)

    def _infer_direction(
        self,
        char_id: str,
        row: int,
        col: int,
        cyan_map: np.ndarray | None,
    ) -> tuple[int, str]:
        """Infer facing direction (`0..3`) from cyan range highlight (primary) or enemy route heat (fallback)."""
        if cyan_map is not None and float(cyan_map.max()) >= 0.20:
            dir_scores: list[tuple[float, int]] = []
            for d in range(4):
                cells = self._range_cells_for(char_id, row, col, d)
                # Exclude the anchor tile itself so symmetric tiles don't mask directionality
                non_self = [(rr, cc) for rr, cc in cells if (rr, cc) != (row, col)]
                if not non_self:
                    dir_scores.append((0.0, d))
                    continue
                in_vals = [float(cyan_map[rr, cc]) for rr, cc in non_self]
                in_set = set(cells)
                out_vals = [
                    float(cyan_map[rr, cc])
                    for rr in range(cyan_map.shape[0])
                    for cc in range(cyan_map.shape[1])
                    if (rr, cc) not in in_set and cyan_map[rr, cc] >= 0.20
                ]
                score = float(np.mean(in_vals)) - 0.35 * (float(np.mean(out_vals)) if out_vals else 0.0)
                dir_scores.append((score, d))
            dir_scores.sort(key=lambda x: x[0], reverse=True)
            if dir_scores[0][0] >= 0.16 and (dir_scores[0][0] - dir_scores[1][0]) >= 0.05:
                return (dir_scores[0][1], "range_highlight")

        # Fallback: direction whose attack range covers the most enemy route tiles
        best_d = 0
        best_heat = -1.0
        for d in range(4):
            cells = self._range_cells_for(char_id, row, col, d)
            heat = sum(float(self._route_heat[rr, cc]) for rr, cc in cells if (rr, cc) != (row, col))
            if heat > best_heat:
                best_heat = heat
                best_d = d
        return (best_d, "route_prior")

    def process_battle_frame(
        self,
        frame_bgr: np.ndarray,
        ts: float,
        *,
        card_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    ) -> list[TrackedPlacement]:
        """Process one `IN_BATTLE` frame; returns any newly finalized `TrackedPlacement` objects."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        if self.homography is None:
            self.homography = BattleMapHomography.calibrate_from_frame(frame_bgr, self.stage)

        # Measure cyan range highlight relative to static stage baseline (immune to blue goals/water/ice tiles!)
        cyan_raw = _tile_cyan_activation_map(frame_bgr, self.homography)
        if self._base_cyan_map is None:
            self._base_cyan_map = cyan_raw.copy()
        if self._pre_deploy_frame is None:
            self._pre_deploy_frame = frame_bgr.copy()
        cyan_now = np.maximum(0.0, cyan_raw - self._base_cyan_map)
        if float(cyan_now.max()) >= 0.22:
            self._recent_cyan_map = cyan_now
            self._recent_cyan_ts = ts

        events = self.deck_tracker.update(frame_bgr, ts, card_boxes=card_boxes)
        new_placements: list[TrackedPlacement] = []

        if events:
            diff_grid = (
                _tile_diff_map(self._pre_deploy_frame, frame_bgr, self.homography)
                if self._pre_deploy_frame is not None
                else np.zeros((self.homography.rows, self.homography.cols), dtype=np.float32)
            )
            active_cyan = self._recent_cyan_map if (ts - self._recent_cyan_ts) <= 2.5 else None

            for ev in events:
                if ev.kind == "retreated":
                    self._occupied_by_cid.pop(ev.char_id, None)
                    self.retreats.append((ev.char_id, ts))
                    continue

                if ev.kind == "deployed":
                    legal = self._legal_tiles_for(ev.char_id)
                    if not legal:
                        continue
                    best_rc = max(legal, key=lambda rc: float(diff_grid[rc[0], rc[1]]))
                    best_diff = float(diff_grid[best_rc[0], best_rc[1]])
                    other_diffs = [float(diff_grid[r, c]) for r, c in legal if (r, c) != best_rc]
                    med_diff = float(np.median(other_diffs)) if other_diffs else 0.0
                    tile_conf = float(np.clip((best_diff - med_diff) / max(12.0, best_diff + 1e-6), 0.1, 0.99))

                    direction, dir_src = self._infer_direction(
                        ev.char_id, best_rc[0], best_rc[1], active_cyan
                    )
                    mem = self.squad_by_cid.get(ev.char_id)
                    tp = TrackedPlacement(
                        char_id=ev.char_id,
                        skill_slot=mem.skill_slot if mem else 1,
                        phase=mem.phase if mem else 2,
                        level=mem.level if mem else 60,
                        row=best_rc[0],
                        col=best_rc[1],
                        direction=direction,
                        order=ev.deploy_order,
                        tile_confidence=round(tile_conf, 4),
                        direction_source=dir_src,
                        timestamp=ts,
                    )
                    self._occupied_by_cid[ev.char_id] = best_rc
                    self.placements.append(tp)
                    new_placements.append(tp)
                    # Consume aiming snapshot once matched to this deploy
                    self._recent_cyan_map = None

            # Update baseline reference frame after settling deploy/retreat change
            self._pre_deploy_frame = frame_bgr.copy()
        elif float(cyan_now.max()) < 0.18:
            # Only refresh clean pre-deploy baseline when no aiming overlay is active
            self._pre_deploy_frame = frame_bgr.copy()

        return new_placements

    def to_clear_placements(self) -> list[ClearPlacement]:
        return [p.to_clear_placement() for p in self.placements]

    def to_placement_example(
        self,
        *,
        cleared: bool,
        stars: int,
        leaks: int = 0,
        source: str = "live_battle_tracker",
    ):
        """Export tracked deployments directly as a `PlacementExample` for `PlacementPolicyValueTransformer`."""
        from src.ml.placement_transformer import PlacementExample, PlacementSampleUnit

        if not self.placements:
            return None

        units: list[PlacementSampleUnit] = []
        for p in self.placements:
            op = self.operator_by_id.get(p.char_id)
            prof = op.profession if op is not None else "WARRIOR"
            role_tag = {
                "PIONEER": "뱅가드",
                "TANK": "탱커",
                "MEDIC": "힐러",
                "SNIPER": "대공/원딜",
                "CASTER": "원거리/마딜",
                "SPECIAL": "강제이동",
            }.get(prof, "근거리/딜러")
            units.append(
                PlacementSampleUnit(
                    char_id=p.char_id,
                    skill_slot=p.skill_slot,
                    phase=p.phase,
                    level=p.level,
                    role_tag=role_tag,
                    row=p.row,
                    col=p.col,
                    direction=p.direction,
                    pre_deployed=False,
                )
            )

        total_score = (100.0 + 10.0 * stars) if cleared else max(0.0, 40.0 - 10.0 * leaks)
        return PlacementExample(
            stage_id=self.stage.stage_id,
            stage_code=self.stage.code,
            units=tuple(units),
            cleared=bool(cleared),
            stars=int(stars),
            leaks=int(leaks),
            total_score=total_score,
            source=source,
        )
