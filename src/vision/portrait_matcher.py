"""Visual operator portrait indexer & matcher using `yuanyan3060/ArknightsGameResource/portrait`.

Builds a compact (~3-4 MB) local descriptor index (`data/portrait_index.npz`, Git-ignored)
covering every operator's E0, E2, and skin portraits (`180x360` PNGs), enabling:
  1. Visual rescue of cards missed by OCR (e.g., short 1-3 char Korean names on low-res JPEGs)
  2. Cross-verification of fuzzy OCR matches & skin-aware recognition
  3. Automatic E2 promotion confirmation whenever an operator's `*_2.png` E2 artwork matches
"""

from __future__ import annotations

import json
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from src.core.config import (
    PORTRAIT_CACHE_DIR,
    PORTRAIT_IMAGE_BASE_URL,
    PORTRAIT_INDEX_FILE,
    PORTRAIT_TREE_API_URL,
)
from src.core.models import OperatorStats

# Multi-cue descriptor weights (sum to 1.0 in L2 energy)
_W_LAB = 0.56
_W_GRAD = 0.30
_W_HIST = 0.14
_DESC_DIM = (16 * 16 * 3) + (14 * 14 * 2) + (8 * 7)  # 768 + 392 + 56 = 1216

# Neutral light-metallic backing matching the Arknights card portrait canvas behind alpha pixels
_DEFAULT_BACKING_BGR = np.array([168.0, 172.0, 178.0], dtype=np.float32)


@dataclass(frozen=True)
class PortraitMatch:
    """Best visual match from the portrait index for one detected card."""

    char_id: str
    variant: str
    is_e2_art: bool
    score: float
    margin: float
    filename: str


@dataclass(frozen=True)
class PortraitSyncSummary:
    """Result summary after syncing portraits from ArknightsGameResource."""

    total_available: int
    indexed_count: int
    newly_downloaded: int
    reused_count: int
    failed_count: int
    index_path: Path


def parse_portrait_filename(
    filename: str,
    known_char_ids_desc: Sequence[str],
) -> tuple[str, str, bool] | None:
    """Map an ArknightsGameResource portrait filename to `(char_id, variant, is_e2_art)`.

    `known_char_ids_desc` MUST be sorted by length descending so alter IDs like
    `char_1013_chen2` match before `char_010_chen`.
    """
    stem = Path(filename).stem
    if not stem:
        return None
    for cid in known_char_ids_desc:
        if stem == cid:
            return (cid, "1", False)
        if stem.startswith(cid + "_"):
            variant = stem[len(cid) + 1 :]
            is_e2 = variant == "2"
            return (cid, variant, is_e2)
    return None


def _composite_rgba_to_bgr(img: np.ndarray) -> np.ndarray:
    """Composite a 4-channel RGBA/BGRA portrait PNG over a neutral card-backing color."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        alpha = (img[:, :, 3:4].astype(np.float32)) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        comp = bgr * alpha + _DEFAULT_BACKING_BGR[None, None, :] * (1.0 - alpha)
        return np.clip(comp, 0.0, 255.0).astype(np.uint8)
    return img[:, :, :3]


def extract_roi_descriptor(roi_bgr: np.ndarray) -> np.ndarray:
    """Compute a compact 1,216-D L2-normalized multi-cue descriptor (Lab + Gradient + HSV Hist)."""
    if roi_bgr is None or roi_bgr.size == 0:
        return np.zeros(_DESC_DIM, dtype=np.float32)

    # 1. Spatial CIELAB color (16x16x3 = 768), zero-mean per channel for lighting/gamma invariance
    small16 = cv2.resize(roi_bgr, (16, 16), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small16, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab -= lab.mean(axis=(0, 1), keepdims=True)
    v_lab = lab.reshape(-1)
    n_lab = float(np.linalg.norm(v_lab))
    if n_lab > 1e-6:
        v_lab = v_lab / n_lab

    # 2. Spatial Sobel gradient structure (14x14x2 = 392)
    gray32 = cv2.cvtColor(cv2.resize(roi_bgr, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(
        np.float32
    )
    gx = cv2.Sobel(gray32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray32, cv2.CV_32F, 0, 1, ksize=3)
    gx14 = cv2.resize(gx, (14, 14), interpolation=cv2.INTER_AREA)
    gy14 = cv2.resize(gy, (14, 14), interpolation=cv2.INTER_AREA)
    v_grad = np.concatenate([gx14.reshape(-1), gy14.reshape(-1)])
    n_grad = float(np.linalg.norm(v_grad))
    if n_grad > 1e-6:
        v_grad = v_grad / n_grad

    # 3. 2D Hue x Saturation histogram (8x7 = 56) for hair/outfit palette signature
    small32 = cv2.resize(roi_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small32, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 7], [0, 180, 0, 256]).astype(np.float32).reshape(-1)
    hist = np.sqrt(np.maximum(0.0, hist))  # Hellinger root-histogram improves cosine discrimination
    n_hist = float(np.linalg.norm(hist))
    if n_hist > 1e-6:
        hist = hist / n_hist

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


def extract_reference_portrait_descriptor(portrait_img: np.ndarray) -> np.ndarray:
    """Extract descriptor from an official `ArknightsGameResource/portrait/*.png` (`180x360`).

    Crops the clean upper-middle face/bust band (`y: 0.11..0.60, x: 0.06..0.94`), which
    avoids both the top class/rarity banner and the bottom elite/LV/module/name overlays.
    """
    bgr = _composite_rgba_to_bgr(portrait_img)
    H, W = bgr.shape[:2]
    y1 = int(round(H * 0.11))
    y2 = max(y1 + 8, int(round(H * 0.60)))
    x1 = int(round(W * 0.06))
    x2 = max(x1 + 8, int(round(W * 0.94)))
    return extract_roi_descriptor(bgr[y1:y2, x1:x2])


def extract_card_query_descriptors(
    img_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    wide_search: bool = False,
) -> np.ndarray:
    """Extract vertical-offset query descriptors from a detected operator card.

    Testing slight vertical offsets absorbs framing differences between raw
    `180x360` portrait assets, roster cards, and battle-prep squad cards.
    """
    H, W = img_bgr.shape[:2]
    cw = max(8, x2 - x1)
    ch = max(8, y2 - y1)
    qx1 = max(0, x1 + int(round(cw * 0.06)))
    qx2 = min(W, x1 + int(round(cw * 0.94)))
    offsets = (-0.06, -0.03, 0.0, 0.03, 0.06) if wide_search else (-0.03, 0.0, 0.035)
    descs: list[np.ndarray] = []
    for dy in offsets:
        qy1 = max(0, y1 + int(round(ch * (0.10 + dy))))
        qy2 = min(H, y1 + int(round(ch * (0.55 + dy))))
        if qy2 - qy1 < 8 or qx2 - qx1 < 8:
            descs.append(np.zeros(_DESC_DIM, dtype=np.float32))
        else:
            descs.append(extract_roi_descriptor(img_bgr[qy1:qy2, qx1:qx2]))
    return np.stack(descs, axis=0)


# ------------------------------------------------------------------ Portrait Matcher Class
class PortraitMatcher:
    """Fast vectorized cosine matcher over all indexed operator/skin portraits."""

    def __init__(
        self,
        descriptors: np.ndarray,
        char_ids: Sequence[str],
        variants: Sequence[str],
        is_e2_flags: Sequence[bool],
        filenames: Sequence[str],
    ):
        mat = np.asarray(descriptors, dtype=np.float32)
        if mat.ndim == 1:
            mat = mat.reshape(0, _DESC_DIM)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-6, norms, 1.0)
        self._mat = mat / norms
        self.char_ids = list(char_ids)
        self.variants = list(variants)
        self.is_e2_flags = [bool(x) for x in is_e2_flags]
        self.filenames = list(filenames)

    @property
    def count(self) -> int:
        return len(self.char_ids)

    def save(self, path: Path = PORTRAIT_INDEX_FILE) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            descriptors=self._mat.astype(np.float16),
            char_ids=np.array(self.char_ids, dtype=str),
            variants=np.array(self.variants, dtype=str),
            is_e2_flags=np.array(self.is_e2_flags, dtype=np.bool_),
            filenames=np.array(self.filenames, dtype=str),
        )
        return path

    @classmethod
    def load(cls, path: Path = PORTRAIT_INDEX_FILE) -> "PortraitMatcher | None":
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                mat = data["descriptors"].astype(np.float32)
                char_ids = [str(x) for x in data["char_ids"].tolist()]
                variants = [str(x) for x in data["variants"].tolist()]
                is_e2 = [bool(x) for x in data["is_e2_flags"].tolist()]
                filenames = [str(x) for x in data["filenames"].tolist()]
            if len(char_ids) == 0 or mat.shape[0] != len(char_ids):
                return None
            return cls(mat, char_ids, variants, is_e2, filenames)
        except Exception:
            return None

    def match_card(
        self,
        img_bgr: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        wide_search: bool = False,
    ) -> PortraitMatch | None:
        """Match a single detected card box against all indexed portraits."""
        if self.count == 0:
            return None
        queries = extract_card_query_descriptors(img_bgr, x1, y1, x2, y2, wide_search=wide_search)
        sims = queries @ self._mat.T  # (K, N)
        best_per_portrait = sims.max(axis=0)  # (N,)
        top_idx = int(np.argmax(best_per_portrait))
        top_score = float(best_per_portrait[top_idx])
        top_cid = self.char_ids[top_idx]

        # Margin against best portrait belonging to a DIFFERENT operator
        second_score = -1.0
        order = np.argsort(best_per_portrait)[::-1]
        for idx in order[:25]:
            i = int(idx)
            if self.char_ids[i] != top_cid:
                second_score = float(best_per_portrait[i])
                break
        margin = max(0.0, top_score - max(0.0, second_score))
        return PortraitMatch(
            char_id=top_cid,
            variant=self.variants[top_idx],
            is_e2_art=self.is_e2_flags[top_idx],
            score=round(top_score, 4),
            margin=round(margin, 4),
            filename=self.filenames[top_idx],
        )

    def match_cards_batch(
        self,
        img_bgr: np.ndarray,
        boxes: Sequence[tuple[int, int, int, int]],
        *,
        wide_search: bool = False,
    ) -> list[PortraitMatch | None]:
        """Batch-match multiple card boxes in one fast vectorized call."""
        if self.count == 0 or not boxes:
            return [None for _ in boxes]
        return [self.match_card(img_bgr, x1, y1, x2, y2, wide_search=wide_search) for (x1, y1, x2, y2) in boxes]


# ------------------------------------------------------------------ Process-Wide Lazy Cache
_DEFAULT_MATCHER_LOCK = threading.Lock()
_DEFAULT_MATCHER_CACHE: tuple[float, PortraitMatcher | None] | None = None


def get_default_portrait_matcher(index_path: Path = PORTRAIT_INDEX_FILE) -> PortraitMatcher | None:
    """Return a cached `PortraitMatcher` for `data/portrait_index.npz` (auto-reloads on mtime change)."""
    global _DEFAULT_MATCHER_CACHE
    if not index_path.is_file():
        return None
    mtime = index_path.stat().st_mtime
    with _DEFAULT_MATCHER_LOCK:
        if _DEFAULT_MATCHER_CACHE is not None and _DEFAULT_MATCHER_CACHE[0] == mtime:
            return _DEFAULT_MATCHER_CACHE[1]
        matcher = PortraitMatcher.load(index_path)
        _DEFAULT_MATCHER_CACHE = (mtime, matcher)
        return matcher


def invalidate_portrait_matcher_cache() -> None:
    global _DEFAULT_MATCHER_CACHE
    with _DEFAULT_MATCHER_LOCK:
        _DEFAULT_MATCHER_CACHE = None


# ------------------------------------------------------------------ Offline / Online Index Builders
def build_portrait_index_from_dir(
    portrait_dir: Path,
    operators: Sequence[OperatorStats],
    *,
    output_path: Path = PORTRAIT_INDEX_FILE,
) -> PortraitMatcher:
    """Build and save a `PortraitMatcher` index from local PNG files in `portrait_dir`."""
    known_cids = sorted({o.char_id for o in operators}, key=len, reverse=True)
    descs: list[np.ndarray] = []
    cids: list[str] = []
    variants: list[str] = []
    e2s: list[bool] = []
    fnames: list[str] = []

    for png in sorted(portrait_dir.glob("*.png")):
        parsed = parse_portrait_filename(png.name, known_cids)
        if parsed is None:
            continue
        cid, var, is_e2 = parsed
        raw = np.fromfile(str(png), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        descs.append(extract_reference_portrait_descriptor(img))
        cids.append(cid)
        variants.append(var)
        e2s.append(is_e2)
        fnames.append(png.name)

    mat = np.stack(descs, axis=0) if descs else np.zeros((0, _DESC_DIM), dtype=np.float32)
    matcher = PortraitMatcher(mat, cids, variants, e2s, fnames)
    matcher.save(output_path)
    invalidate_portrait_matcher_cache()
    return matcher


def fetch_remote_portrait_filenames(
    *,
    tree_api_url: str = PORTRAIT_TREE_API_URL,
    timeout_sec: int = 20,
) -> list[str]:
    """Fetch the complete list of `portrait/*.png` filenames from `yuanyan3060/ArknightsGameResource`."""
    req = urllib.request.Request(tree_api_url, headers={"User-Agent": "Stonefish/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out: list[str] = []
    for entry in data.get("tree", []):
        p = str(entry.get("path") or "")
        if p.startswith("portrait/") and p.endswith(".png"):
            out.append(p.split("/", 1)[1])
    return sorted(out)


def sync_portrait_index(
    operators: Sequence[OperatorStats],
    *,
    index_path: Path = PORTRAIT_INDEX_FILE,
    cache_dir: Path = PORTRAIT_CACHE_DIR,
    keep_png: bool = False,
    max_workers: int = 16,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> PortraitSyncSummary:
    """Download & index all matching operator/skin portraits from `ArknightsGameResource/portrait`.

    Incremental: reuses already-indexed filenames in `index_path` so updates only download
    newly added skins or operators.
    """
    known_cids = sorted({o.char_id for o in operators}, key=len, reverse=True)
    remote_files = fetch_remote_portrait_filenames()

    targets: list[tuple[str, str, str, bool]] = []  # (filename, char_id, variant, is_e2)
    for fn in remote_files:
        parsed = parse_portrait_filename(fn, known_cids)
        if parsed is not None:
            cid, var, is_e2 = parsed
            targets.append((fn, cid, var, is_e2))

    # Reuse existing descriptors if index already exists
    existing_by_fn: dict[str, tuple[np.ndarray, str, str, bool]] = {}
    existing = PortraitMatcher.load(index_path)
    if existing is not None:
        for i, fn in enumerate(existing.filenames):
            existing_by_fn[fn] = (
                existing._mat[i].copy(),
                existing.char_ids[i],
                existing.variants[i],
                existing.is_e2_flags[i],
            )

    if keep_png:
        cache_dir.mkdir(parents=True, exist_ok=True)

    total = len(targets)
    reused = 0
    downloaded = 0
    failed = 0
    done_cnt = 0

    results: dict[str, tuple[np.ndarray, str, str, bool]] = {}
    to_fetch: list[tuple[str, str, str, bool]] = []

    for fn, cid, var, is_e2 in targets:
        if fn in existing_by_fn:
            results[fn] = existing_by_fn[fn]
            reused += 1
            done_cnt += 1
        else:
            local_png = cache_dir / fn
            if local_png.is_file():
                raw = np.fromfile(str(local_png), dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
                if img is not None:
                    results[fn] = (extract_reference_portrait_descriptor(img), cid, var, is_e2)
                    reused += 1
                    done_cnt += 1
                    continue
            to_fetch.append((fn, cid, var, is_e2))

    if progress_cb is not None:
        progress_cb(done_cnt, total, f"기존 {reused}종 재사용, 신규 {len(to_fetch)}종 다운로드 중...")

    def _download_one(item: tuple[str, str, str, bool]) -> tuple[str, np.ndarray | None, str, str, bool]:
        fn, cid, var, is_e2 = item
        url = f"{PORTRAIT_IMAGE_BASE_URL}/{urllib.parse.quote(fn)}"
        req = urllib.request.Request(url, headers={"User-Agent": "Stonefish/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_bytes = resp.read()
            if keep_png:
                (cache_dir / fn).write_bytes(raw_bytes)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if img is None:
                return (fn, None, cid, var, is_e2)
            return (fn, extract_reference_portrait_descriptor(img), cid, var, is_e2)
        except Exception:
            return (fn, None, cid, var, is_e2)

    if to_fetch:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = [pool.submit(_download_one, t) for t in to_fetch]
            for fut in as_completed(futs):
                fn, desc, cid, var, is_e2 = fut.result()
                done_cnt += 1
                if desc is not None:
                    results[fn] = (desc, cid, var, is_e2)
                    downloaded += 1
                else:
                    failed += 1
                if progress_cb is not None and (done_cnt % 25 == 0 or done_cnt == total):
                    progress_cb(done_cnt, total, f"초상화 인덱싱 중 ({done_cnt}/{total})")

    ordered_fns = sorted(results.keys())
    mat = (
        np.stack([results[fn][0] for fn in ordered_fns], axis=0)
        if ordered_fns
        else np.zeros((0, _DESC_DIM), dtype=np.float32)
    )
    matcher = PortraitMatcher(
        mat,
        [results[fn][1] for fn in ordered_fns],
        [results[fn][2] for fn in ordered_fns],
        [results[fn][3] for fn in ordered_fns],
        ordered_fns,
    )
    matcher.save(index_path)
    invalidate_portrait_matcher_cache()

    return PortraitSyncSummary(
        total_available=total,
        indexed_count=len(ordered_fns),
        newly_downloaded=downloaded,
        reused_count=reused,
        failed_count=failed,
        index_path=index_path,
    )
