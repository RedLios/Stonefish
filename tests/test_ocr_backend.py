"""Tests for zero-cold-start WinRT OCR backend and ultrafast in-process LV digit recognizer."""

from __future__ import annotations

import time

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("PIL")

from src.vision.ocr_backend import (
    _WINRT_WORKER,
    LvDigitRecognizer,
    is_winrt_ocr_supported,
    run_winrt_ocr_images,
)
from src.vision.roster_scanner import _extract_card_level, detect_arknights_card_grid
from tests.test_roster_scanner import _render_synthetic_roster_frame


def test_lv_digit_recognizer_all_levels_1_to_90_fast_and_accurate() -> None:
    """Verify the in-process LV recognizer reads every level 1..90 accurately without Tesseract."""
    rec = LvDigitRecognizer()
    # Warm up template bank once
    rec._ensure_templates()

    wrong: list[tuple[int, int | None, str]] = []
    t0 = time.perf_counter()
    # Test every level 1..90 in 12-card synthetic roster batches (8 batches = 90 cards)
    all_levels = list(range(1, 91))
    for start in range(0, len(all_levels), 12):
        chunk = all_levels[start : start + 12]
        specs = [(f"오퍼{lv}", 2 if lv >= 60 else (1 if lv >= 30 else 0), lv) for lv in chunk]
        bgr = _render_synthetic_roster_frame(specs)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        cards = detect_arknights_card_grid(bgr)
        assert len(cards) == len(chunk)
        for card, exp_lv in zip(cards, chunk):
            got_lv, raw = _extract_card_level(bgr, gray, hsv, card, tess_cmd=None)
            if got_lv != exp_lv:
                wrong.append((exp_lv, got_lv, raw))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_card_ms = elapsed_ms / len(all_levels)

    assert len(wrong) == 0, f"Misread levels (expected, got, raw): {wrong}"
    # Including synthetic rendering + grid detection + LV recognition, must stay fast
    assert per_card_ms < 40.0, f"Too slow: {per_card_ms:.2f} ms/card"


def test_persistent_winrt_worker_reuses_process_and_runs_in_memory() -> None:
    """Verify WinRT OCR worker stays warm across sequential in-memory calls (same PID)."""
    if not is_winrt_ocr_supported():
        pytest.skip("Windows WinRT OCR not available on this OS")

    bgr = _render_synthetic_roster_frame(
        [("엑시아", 2, 90), ("사리아", 2, 80), ("실버애쉬", 2, 90)]
    )
    out1 = run_winrt_ocr_images([bgr], mode="words")
    assert out1 and len(out1[0].get("words", [])) > 0
    pid1 = _WINRT_WORKER._proc.pid if _WINRT_WORKER._proc is not None else None
    assert pid1 is not None

    t0 = time.perf_counter()
    out2 = run_winrt_ocr_images([bgr], mode="words")
    warm_ms = (time.perf_counter() - t0) * 1000.0
    pid2 = _WINRT_WORKER._proc.pid if _WINRT_WORKER._proc is not None else None

    assert pid2 == pid1, "Persistent WinRT worker must stay alive across calls"
    assert out2 and len(out2[0].get("words", [])) > 0
    # Warm in-memory WinRT call should be well under cold PowerShell spawn (~900ms)
    assert warm_ms < 500.0, f"Warm WinRT call took too long: {warm_ms:.1f} ms"
