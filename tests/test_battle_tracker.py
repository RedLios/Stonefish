"""Tests for Stage 1 SkillIconMatcher and Stage 2 BattlePlacementTracker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.vision.battle_tracker import (
    BattleDeckTracker,
    BattleMapHomography,
    BattlePlacementTracker,
)
from src.ml.clear_records import ClearSquadMember
from src.vision.live_monitor import (
    LiveMonitorSession,
    ScreenKind,
    compute_adaptive_poll_interval,
)
from src.core.models import OperatorStats
from src.core.ranges import get_range_offsets_by_id, project_range_to_grid
from src.core.roster import UserRoster
from src.vision.roster_scanner import OcrWord
from src.vision.skill_matcher import SkillIconMatcher
from src.sim.stage import StageProfile, StageRepository

ARTIFACTS_OPS = Path(__file__).resolve().parents[1] / "artifacts" / "operators.json"


@pytest.fixture(scope="module")
def all_operators() -> list[OperatorStats]:
    raw = json.loads(ARTIFACTS_OPS.read_text(encoding="utf-8"))
    return [OperatorStats.model_validate(item) for item in raw]


def _make_distinct_pattern(seed: int, size: int = 96) -> np.ndarray:
    """Create a rich, uniquely colored/textured BGR icon image for deterministic offline matching tests."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    bg = rng.integers(30, 210, size=3, dtype=np.uint8)
    img[:, :] = bg
    for _ in range(5):
        col = tuple(int(x) for x in rng.integers(20, 245, size=3))
        p1 = (int(rng.integers(6, size - 6)), int(rng.integers(6, size - 6)))
        p2 = (int(rng.integers(6, size - 6)), int(rng.integers(6, size - 6)))
        cv2.rectangle(img, p1, p2, col, -1)
    cx, cy = int(rng.integers(22, size - 22)), int(rng.integers(22, size - 22))
    col_c = tuple(int(x) for x in rng.integers(40, 250, size=3))
    cv2.circle(img, (cx, cy), size // 5, col_c, -1)
    return img


def _render_battle_scene(
    stage: StageProfile,
    homography: BattleMapHomography,
    deck_order: list[str],
    avatars: dict[str, np.ndarray],
    *,
    deployed_sprites: dict[tuple[int, int], np.ndarray] | None = None,
    cyan_range_cells: list[tuple[int, int]] | None = None,
    dim_deck_cids: set[str] | None = None,
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """Synthesize a clean 3D perspective battle frame with map tiles, landmarks, sprites, range highlights, and bottom deck."""
    frame = np.full((height, width, 3), (34, 38, 44), dtype=np.uint8)

    # 1) Draw perspective map tiles + red spawn / blue goal landmarks
    for r, row in enumerate(stage.tile_grid):
        for c, cell in enumerate(row):
            poly = homography.tile_polygon(r, c, inset=0.04)
            if cell.tile_key in ("tile_start", "tile_flystart"):
                col = (36, 40, 215)  # Red spawn (BGR)
            elif cell.tile_key == "tile_end":
                col = (215, 110, 36)  # Blue goal (BGR)
            elif cell.buildable_type == "RANGED":
                col = (92, 98, 108)
            elif cell.buildable_type == "MELEE":
                col = (68, 72, 78)
            else:
                col = (44, 48, 54)
            cv2.fillConvexPoly(frame, poly, col)
            cv2.polylines(frame, [poly], True, (24, 26, 30), 1)

    # 2) Optional cyan aiming range highlight tiles
    if cyan_range_cells:
        overlay = frame.copy()
        for rr, cc in cyan_range_cells:
            poly = homography.tile_polygon(rr, cc, inset=0.06)
            cv2.fillConvexPoly(overlay, poly, (245, 200, 30))  # Bright cyan-blue (BGR)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0)

    # 3) Deployed operator sprites painted cleanly inside their tile polygons
    if deployed_sprites:
        for (r, c), spr in deployed_sprites.items():
            poly = homography.tile_polygon(r, c, inset=0.14)
            x0, y0 = int(poly[:, 0].min()), int(poly[:, 1].min())
            x1, y1 = int(poly[:, 0].max()), int(poly[:, 1].max())
            if x1 > x0 + 4 and y1 > y0 + 4:
                resized = cv2.resize(spr, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
                frame[y0:y1, x0:x1] = resized

    # 4) Bottom-right deployment deck bar (y: 81%..99%)
    y1, y2 = int(height * 0.81), int(height * 0.99)
    frame[y1:height, :] = (16, 18, 22)
    card_w = int(round((y2 - y1) * 0.88))
    gap = 10
    dim_set = dim_deck_cids or set()
    right_x = width - 16
    for idx, cid in enumerate(reversed(deck_order)):
        cx2 = right_x - idx * (card_w + gap)
        cx1 = cx2 - card_w
        if cx1 < 20:
            break
        av = cv2.resize(avatars[cid], (card_w, y2 - y1), interpolation=cv2.INTER_AREA)
        if cid in dim_set:
            g = cv2.cvtColor(av, cv2.COLOR_BGR2GRAY)
            av = cv2.cvtColor((g.astype(np.float32) * 0.45).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        frame[y1:y2, cx1:cx2] = av

    return frame


def test_skill_icon_matcher_identifies_s1_s2_s3_under_resize_and_jpeg(
    all_operators: list[OperatorStats], tmp_path: Path
) -> None:
    by_name = {o.name: o for o in all_operators}
    exu = by_name["엑시아"]
    assert len(exu.skills) == 3

    sk_dir = tmp_path / "skill_icons"
    sk_dir.mkdir(parents=True, exist_ok=True)
    patterns: dict[int, np.ndarray] = {}
    for sk in exu.skills:
        img = _make_distinct_pattern(100 + sk.slot * 37, size=128)
        patterns[sk.slot] = img
        cv2.imwrite(str(sk_dir / f"{sk.skill_id}.png"), img)

    matcher = SkillIconMatcher(skill_dir=sk_dir)
    for slot, ref_img in patterns.items():
        # Simulate downscaled & JPEG-compressed Squad Prep card skill icon
        small = cv2.resize(ref_img, (44, 44), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        assert ok
        noisy = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        m = matcher.match_operator_skill_roi(noisy, exu)
        assert m is not None
        assert m.skill_slot == slot
        assert m.score >= 0.70
        assert m.margin >= 0.15


def test_battle_map_homography_roundtrip_and_landmark_calibration() -> None:
    repo = StageRepository()
    stage = repo.load_stage("1-7")
    base_h = BattleMapHomography.from_canonical_camera(stage, 1280, 720)

    # Exact grid -> screen -> grid round-trip for every tile center
    for r in range(base_h.rows):
        for c in range(base_h.cols):
            sx, sy = base_h.tile_to_screen(r + 0.5, c + 0.5)
            assert base_h.screen_to_tile(sx, sy) == (r, c)

    # Landmark calibration recovers a shifted battlefield cleanly
    shift_T = np.array([[1.0, 0.0, 18.0], [0.0, 1.0, -14.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    shifted_h = BattleMapHomography(
        shift_T @ base_h.H_grid_to_screen,
        rows=base_h.rows,
        cols=base_h.cols,
        frame_w=1280,
        frame_h=720,
    )
    frame = _render_battle_scene(stage, shifted_h, [], {})
    cal = BattleMapHomography.calibrate_from_frame(frame, stage)
    # Calibrated projection should closely match the shifted tile centers
    errs = []
    for r in range(base_h.rows):
        for c in range(base_h.cols):
            tx, ty = shifted_h.tile_to_screen(r + 0.5, c + 0.5)
            cx, cy = cal.tile_to_screen(r + 0.5, c + 0.5)
            errs.append(float(np.hypot(tx - cx, ty - cy)))
    assert float(np.median(errs)) < 6.0


def test_battle_placement_tracker_extracts_order_tile_direction_retreat_and_example(
    all_operators: list[OperatorStats],
) -> None:
    repo = StageRepository()
    stage = repo.load_stage("1-7")
    by_name = {o.name: o for o in all_operators}
    op_by_id = {o.char_id: o for o in all_operators}

    exu = by_name["엑시아"]
    saria = by_name["사리아"]
    sa = by_name["실버애쉬"]
    squad = [
        ClearSquadMember(char_id=exu.char_id, skill_slot=3, phase=2, level=90),
        ClearSquadMember(char_id=saria.char_id, skill_slot=2, phase=2, level=80),
        ClearSquadMember(char_id=sa.char_id, skill_slot=3, phase=2, level=90),
    ]
    avatars = {
        exu.char_id: _make_distinct_pattern(11),
        saria.char_id: _make_distinct_pattern(47),
        sa.char_id: _make_distinct_pattern(89),
    }

    hom = BattleMapHomography.from_canonical_camera(stage, 1280, 720)
    tracker = BattlePlacementTracker(
        stage,
        squad,
        op_by_id,
        custom_avatars=avatars,
        homography=hom,
        confirm_missing_frames=1,
    )

    ranged_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED" and 2 <= c.col <= stage.tiles.cols - 3
    )
    melee_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "MELEE" and 2 <= c.col <= stage.tiles.cols - 3
    )

    # Frame 0: initial battle frame, all 3 ops in deck
    f0 = _render_battle_scene(stage, hom, [exu.char_id, saria.char_id, sa.char_id], avatars)
    assert tracker.process_battle_frame(f0, ts=1.0) == []

    # Frame 1: aiming Exusiai on ranged_cell facing LEFT (direction=2) -> cyan attack range highlight
    exu_offsets = get_range_offsets_by_id(exu.range_id or "3-1")
    exu_range_left = project_range_to_grid(
        ranged_cell.row, ranged_cell.col, 2, exu_offsets, stage.tiles.rows, stage.tiles.cols
    )
    f1_aim = _render_battle_scene(
        stage,
        hom,
        [exu.char_id, saria.char_id, sa.char_id],
        avatars,
        cyan_range_cells=exu_range_left,
    )
    assert tracker.process_battle_frame(f1_aim, ts=1.4) == []

    # Frame 2: Exusiai deployed on ranged_cell (card disappears from deck, sprite appears on tile)
    sprites = {(ranged_cell.row, ranged_cell.col): _make_distinct_pattern(501, size=64)}
    f2_dep = _render_battle_scene(
        stage,
        hom,
        [saria.char_id, sa.char_id],
        avatars,
        deployed_sprites=sprites,
    )
    new1 = tracker.process_battle_frame(f2_dep, ts=1.8)
    assert len(new1) == 1
    assert new1[0].char_id == exu.char_id
    assert new1[0].order == 1
    assert (new1[0].row, new1[0].col) == (ranged_cell.row, ranged_cell.col)
    assert new1[0].direction == 2
    assert new1[0].direction_source == "range_highlight"

    # Frame 3: aiming Saria on melee_cell facing RIGHT (direction=0)
    saria_offsets = get_range_offsets_by_id(saria.range_id or "1-1")
    saria_range_right = project_range_to_grid(
        melee_cell.row, melee_cell.col, 0, saria_offsets, stage.tiles.rows, stage.tiles.cols
    )
    f3_aim = _render_battle_scene(
        stage,
        hom,
        [saria.char_id, sa.char_id],
        avatars,
        deployed_sprites=sprites,
        cyan_range_cells=saria_range_right,
    )
    assert tracker.process_battle_frame(f3_aim, ts=4.0) == []

    # Frame 4: Saria deployed on melee_cell
    sprites[(melee_cell.row, melee_cell.col)] = _make_distinct_pattern(709, size=64)
    f4_dep = _render_battle_scene(
        stage,
        hom,
        [sa.char_id],
        avatars,
        deployed_sprites=sprites,
    )
    new2 = tracker.process_battle_frame(f4_dep, ts=4.4)
    assert len(new2) == 1
    assert new2[0].char_id == saria.char_id
    assert new2[0].order == 2
    assert (new2[0].row, new2[0].col) == (melee_cell.row, melee_cell.col)
    assert new2[0].direction == 0

    # Frame 5: Exusiai retreats -> reappears dimmed in deck
    sprites.pop((ranged_cell.row, ranged_cell.col))
    f5_ret = _render_battle_scene(
        stage,
        hom,
        [sa.char_id, exu.char_id],
        avatars,
        deployed_sprites=sprites,
        dim_deck_cids={exu.char_id},
    )
    tracker.process_battle_frame(f5_ret, ts=9.0)
    assert any(cid == exu.char_id for cid, _t in tracker.retreats)

    # Export both ClearPlacement list and PlacementExample for PlacementPolicyValueTransformer
    clear_pls = tracker.to_clear_placements()
    assert len(clear_pls) == 2
    assert clear_pls[0].char_id == exu.char_id and clear_pls[0].order == 1
    assert clear_pls[1].char_id == saria.char_id and clear_pls[1].order == 2

    pl_ex = tracker.to_placement_example(cleared=True, stars=3)
    assert pl_ex is not None
    assert pl_ex.stage_id == stage.stage_id
    assert pl_ex.cleared is True and pl_ex.stars == 3
    assert len(pl_ex.units) == 2
    assert pl_ex.units[0].row == ranged_cell.row and pl_ex.units[0].direction == 2


def test_live_monitor_stage2_adaptive_interval_and_draft_placements(
    all_operators: list[OperatorStats],
) -> None:
    assert compute_adaptive_poll_interval(ScreenKind.IN_BATTLE, track_placements=False) == 3.0
    assert compute_adaptive_poll_interval(ScreenKind.IN_BATTLE, track_placements=True) == 0.20

    repo = StageRepository()
    stage = repo.load_stage("1-7")
    by_name = {o.name: o for o in all_operators}
    exu = by_name["엑시아"]

    session = LiveMonitorSession(
        all_operators,
        UserRoster(),
        known_stage_map={"1-7": (stage.stage_id, "1-7")},
        stage_repo=repo,
        enable_battle_placement_watch=True,
    )

    # 1) Squad Prep sets active_squad_prep
    prep_bgr = np.full((720, 1280, 3), (30, 28, 26), dtype=np.uint8)
    prep_bgr[int(720 * 0.78) : int(720 * 0.93), int(1280 * 0.78) : int(1280 * 0.96)] = (230, 185, 20)
    prep_words = [
        OcrWord("1-7", 40, 24, 60, 26),
        OcrWord("엑시아", 100, 260, 80, 24),
        OcrWord("S3", 186, 260, 32, 24),
        OcrWord("작전", 1040, 620, 50, 28),
        OcrWord("개시", 1096, 620, 50, 28),
    ]
    evs_prep = session.process_frame(prep_bgr, now_ts=10.0, force_analyze=True, ocr_words_override=prep_words)
    assert any(e.kind == "squad_prep" for e in evs_prep)

    # 2) Enter IN_BATTLE -> lazily instantiates BattlePlacementTracker
    hom = BattleMapHomography.from_canonical_camera(stage, 1280, 720)
    avatars = {exu.char_id: _make_distinct_pattern(11)}
    f_b0 = _render_battle_scene(stage, hom, [exu.char_id], avatars)
    battle_words = [OcrWord("0/30", 600, 18, 60, 24), OcrWord("2X", 1120, 18, 40, 24)]
    session.process_frame(f_b0, now_ts=12.0, force_analyze=True, ocr_words_override=battle_words)
    assert session.active_battle_tracker is not None

    # Inject synthetic avatar refs & simulate Exusiai deploying on a ranged tile
    session.active_battle_tracker.deck_tracker = BattleDeckTracker(
        [exu.char_id], custom_avatars=avatars, confirm_missing_frames=1
    )
    session.active_battle_tracker.process_battle_frame(f_b0, ts=12.2)

    ranged_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED" and 2 <= c.col <= stage.tiles.cols - 3
    )
    sprites = {(ranged_cell.row, ranged_cell.col): _make_distinct_pattern(999, size=64)}
    f_b1 = _render_battle_scene(stage, hom, [], avatars, deployed_sprites=sprites)
    evs_b1 = session.process_frame(f_b1, now_ts=14.0, force_analyze=True, ocr_words_override=battle_words)
    assert any(e.kind == "placement_detected" for e in evs_b1)

    # 3) Victory screen -> LiveRecordDraft automatically carries placements AND creates PlacementExample!
    vic_bgr = np.full((720, 1280, 3), (22, 22, 24), dtype=np.uint8)
    for k in range(3):
        cv2.circle(vic_bgr, (int(1280 * (0.12 + k * 0.07)), int(720 * 0.34)), 14, (30, 215, 245), -1)
    vic_words = [OcrWord("작전", 80, 140, 70, 36), OcrWord("성공", 160, 140, 70, 36), OcrWord("1-7", 80, 200, 90, 30)]
    evs_vic = session.process_frame(vic_bgr, now_ts=40.0, force_analyze=True, ocr_words_override=vic_words)
    draft_ev = next(e for e in evs_vic if e.kind == "record_draft")
    assert draft_ev.record_draft is not None
    assert len(draft_ev.record_draft.placements) == 1
    assert draft_ev.record_draft.placements[0].char_id == exu.char_id
    rec = draft_ev.record_draft.to_clear_record()
    assert len(rec.placements) == 1
    assert len(session.placement_examples) == 1
    assert session.placement_examples[0].stage_id == stage.stage_id
