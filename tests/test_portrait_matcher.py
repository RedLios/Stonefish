"""Tests for ArknightsGameResource portrait visual indexer & OCR+Portrait scanner fusion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.core.models import OperatorStats
from src.vision.portrait_matcher import (
    PortraitMatcher,
    build_portrait_index_from_dir,
    extract_reference_portrait_descriptor,
    parse_portrait_filename,
)
from src.vision.roster_scanner import scan_roster_image
from tests.test_roster_scanner import _render_synthetic_roster_frame

ARTIFACTS_OPS = Path(__file__).resolve().parents[1] / "artifacts" / "operators.json"


@pytest.fixture(scope="module")
def all_operators() -> list[OperatorStats]:
    raw = json.loads(ARTIFACTS_OPS.read_text(encoding="utf-8"))
    return [OperatorStats.model_validate(item) for item in raw]


def test_parse_portrait_filename_variants_and_alters(all_operators: list[OperatorStats]) -> None:
    known_desc = sorted({o.char_id for o in all_operators}, key=len, reverse=True)

    assert parse_portrait_filename("char_350_surtr_1.png", known_desc) == ("char_350_surtr", "1", False)
    assert parse_portrait_filename("char_350_surtr_2.png", known_desc) == ("char_350_surtr", "2", True)
    assert parse_portrait_filename("char_350_surtr_summer#9.png", known_desc) == ("char_350_surtr", "summer#9", False)
    assert parse_portrait_filename("char_010_chen_nian#2.png", known_desc) == ("char_010_chen", "nian#2", False)
    assert parse_portrait_filename("char_1013_chen2_2.png", known_desc) == ("char_1013_chen2", "2", True)
    assert parse_portrait_filename("char_002_amiya_1+.png", known_desc) == ("char_002_amiya", "1+", False)
    assert parse_portrait_filename("unknown_npc_1.png", known_desc) is None


def _make_distinct_portrait_rgba(seed: int, *, w: int = 180, h: int = 360) -> np.ndarray:
    """Create a distinctive synthetic RGBA operator portrait with hair/face/outfit patterns."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 4), dtype=np.uint8)
    # Alpha silhouette
    cv2.ellipse(img, (w // 2, int(h * 0.52)), (int(w * 0.42), int(h * 0.44)), 0, 0, 360, (0, 0, 0, 255), -1)
    # Distinct hair & outfit colors
    hair_col = tuple(int(x) for x in rng.integers(30, 240, size=3)) + (255,)
    outfit_col = tuple(int(x) for x in rng.integers(30, 240, size=3)) + (255,)
    accent_col = tuple(int(x) for x in rng.integers(40, 250, size=3)) + (255,)
    # Hair dome
    cv2.circle(img, (w // 2, int(h * 0.27)), int(w * 0.34), hair_col, -1)
    # Face oval
    cv2.ellipse(img, (w // 2, int(h * 0.31)), (int(w * 0.22), int(h * 0.10)), 0, 0, 360, (215, 224, 245, 255), -1)
    # Outfit shoulders & diagonal stripe unique per operator
    cv2.rectangle(img, (int(w * 0.14), int(h * 0.42)), (int(w * 0.86), int(h * 0.88)), outfit_col, -1)
    pt1 = (int(rng.integers(20, 80)), int(rng.integers(50, 140)))
    pt2 = (int(rng.integers(100, 165)), int(rng.integers(150, 220)))
    cv2.line(img, pt1, pt2, accent_col, 14)
    return img


def test_offline_portrait_index_build_and_visual_rescue(
    all_operators: list[OperatorStats],
    tmp_path: Path,
) -> None:
    by_name = {o.name: o for o in all_operators}
    surtr = by_name["수르트"]
    chen = by_name["첸"]
    mudrock = by_name["머드락"]

    # Build a local portrait directory with E2 + skin artworks
    pdir = tmp_path / "portraits"
    pdir.mkdir()
    p_surtr = _make_distinct_portrait_rgba(101)
    p_chen = _make_distinct_portrait_rgba(202)
    p_mudrock = _make_distinct_portrait_rgba(303)
    cv2.imwrite(str(pdir / f"{surtr.char_id}_2.png"), p_surtr)
    cv2.imwrite(str(pdir / f"{chen.char_id}_nian#2.png"), p_chen)
    cv2.imwrite(str(pdir / f"{mudrock.char_id}_2.png"), p_mudrock)

    idx_path = tmp_path / "portrait_index.npz"
    matcher = build_portrait_index_from_dir(pdir, all_operators, output_path=idx_path)
    assert matcher.count == 3
    reloaded = PortraitMatcher.load(idx_path)
    assert reloaded is not None and reloaded.count == 3

    # Synthesize a full 6-card roster row whose first two card footers have BLANK names
    # (forcing pure PortraitMatcher visual rescue!) and paste the exact portraits onto the cards.
    frame = _render_synthetic_roster_frame(
        [
            ("   ", 2, 90),  # Surtr card with blank name -> must be rescued visually + confirmed E2!
            ("   ", 2, 80),  # Ch'en card with blank name -> rescued via nian#2 skin portrait!
            ("머드락", 2, 90),
            ("백파이프", 2, 90),
            ("실버애쉬", 2, 90),
            ("사리아", 2, 90),
        ]
    )
    # Composite synthetic portraits onto cards 0, 1, 2
    card_specs = [(40, 104, p_surtr), (40 + 184, 104, p_chen), (40 + 368, 104, p_mudrock)]
    for cx1, cy1, p_rgba in card_specs:
        # Card portrait sits at y: cy1..cy1+254, x: cx1..cx1+160
        rz = cv2.resize(p_rgba, (160, 254), interpolation=cv2.INTER_AREA)
        alpha = rz[:, :, 3:4].astype(np.float32) / 255.0
        patch = frame[cy1 + 22 : cy1 + 162, cx1 : cx1 + 160].astype(np.float32)
        src = rz[22:162, :, :3].astype(np.float32)
        a_sub = alpha[22:162, :, :]
        frame[cy1 + 22 : cy1 + 162, cx1 : cx1 + 160] = np.clip(src * a_sub + patch * (1.0 - a_sub), 0, 255).astype(np.uint8)

    img_path = tmp_path / "visual_rescue.png"
    cv2.imwrite(str(img_path), frame)

    res = scan_roster_image(img_path, all_operators, portrait_matcher=reloaded)
    by_cid = {it.char_id: it for it in res.items}
    assert surtr.char_id in by_cid, f"Surtr was not rescued visually! Got: {[i.name for i in res.items]}"
    assert by_cid[surtr.char_id].phase == 2
    assert chen.char_id in by_cid, f"Ch'en skin was not rescued visually! Got: {[i.name for i in res.items]}"
    assert mudrock.char_id in by_cid
