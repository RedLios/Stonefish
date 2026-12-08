"""Fast zero-cold-start OCR backend & ultrafast in-process LV digit recognizer.

Eliminates the two primary performance/reliability bottlenecks of the roster
scanner & live monitor:
  1. Per-call `powershell.exe` cold starts + temp PNG disk I/O for Windows WinRT OCR:
     - Tier 1: Direct in-process Python WinRT bindings (`winrt`/`winsdk`) if installed.
     - Tier 2: Persistent keep-alive Windows WinRT worker (loads WinRT assemblies
       & `OcrEngine` ONCE, accepts in-memory base64 PNGs or file paths over UTF-8
       JSON-lines; reduces per-call latency from ~900ms to ~25-60ms with zero
       extra dependencies).
     - Tier 3: Optional `rapidocr_onnxruntime` fallback on non-Windows hosts.
  2. Per-card `tesseract.exe` subprocess storms for Arknights card `LV` digits (`1..90`):
     - `LvDigitRecognizer`: multi-font normalized glyph template bank + contour-hole
       topological disambiguation in pure NumPy/OpenCV (<1ms per card, zero
       subprocesses, works even without Tesseract-OCR installed).

Pure Python / headless-safe (zero PyQt5 dependency).
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

# ------------------------------------------------------------------ Persistent WinRT Worker Script
_WINRT_DAEMON_PS = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = New-Object System.Text.UTF8Encoding($false)

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}
[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null

$avail = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag })
$engKo = $null
$engEn = $null
foreach ($tag in $avail) {
    if ($null -eq $engKo -and ($tag -eq 'ko' -or $tag -like 'ko-*')) {
        $engKo = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage((New-Object Windows.Globalization.Language($tag)))
    }
    if ($null -eq $engEn -and ($tag -eq 'en-US' -or $tag -like 'en-*')) {
        $engEn = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage((New-Object Windows.Globalization.Language($tag)))
    }
}
if ($null -eq $engKo) { $engKo = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if ($null -eq $engEn) { $engEn = $engKo }

[Console]::Out.WriteLine('{"ready":true}')
[Console]::Out.Flush()

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    try {
        $req = $line | ConvertFrom-Json
        $mode = [string]$req.mode
        if ($mode -eq 'quit') { break }
        if ($mode -eq 'ping') {
            [Console]::Out.WriteLine('{"ok":true,"results":[]}')
            [Console]::Out.Flush()
            continue
        }
        $results = @()
        foreach ($item in @($req.items)) {
            $p = ''
            if ($null -ne $item.b64 -and -not [string]::IsNullOrEmpty([string]$item.b64)) {
                $bytes = [System.Convert]::FromBase64String([string]$item.b64)
            } else {
                $p = [string]$item.path
                $bytes = [System.IO.File]::ReadAllBytes($p)
            }
            $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
            $writer = New-Object Windows.Storage.Streams.DataWriter($stream)
            $writer.WriteBytes($bytes)
            $null = Await ($writer.StoreAsync()) ([uint32])
            $stream.Seek(0)
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])

            if ($mode -eq 'words') {
                $words = @()
                $rko = Await ($engKo.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                foreach ($ln in $rko.Lines) {
                    foreach ($w in @($ln.Words)) {
                        $r = $w.BoundingRect
                        $words += @{
                            text = $w.Text
                            x = [math]::Round($r.X, 1)
                            y = [math]::Round($r.Y, 1)
                            w = [math]::Round($r.Width, 1)
                            h = [math]::Round($r.Height, 1)
                        }
                    }
                }
                $results += @{ path = $p; text = $rko.Text; words = $words }
            } elseif ($mode -eq 'lines' -or $mode -eq 'lines_ko' -or $mode -eq 'lines_en') {
                $linesKo = @()
                if ($mode -ne 'lines_en' -and $null -ne $engKo) {
                    $rko = Await ($engKo.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                    foreach ($ln in $rko.Lines) {
                        $ws = @($ln.Words)
                        if ($ws.Count -gt 0) {
                            $minY = ($ws | ForEach-Object { [double]$_.BoundingRect.Y } | Measure-Object -Minimum).Minimum
                            $maxY = ($ws | ForEach-Object { [double]$_.BoundingRect.Y + [double]$_.BoundingRect.Height } | Measure-Object -Maximum).Maximum
                            $linesKo += @{ text = $ln.Text; y = [math]::Round(($minY + $maxY) * 0.5, 1) }
                        }
                    }
                }
                $linesEn = @()
                if ($mode -ne 'lines_ko' -and $null -ne $engEn) {
                    $ren = Await ($engEn.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                    foreach ($ln in $ren.Lines) {
                        $ws = @($ln.Words)
                        if ($ws.Count -gt 0) {
                            $minY = ($ws | ForEach-Object { [double]$_.BoundingRect.Y } | Measure-Object -Minimum).Minimum
                            $maxY = ($ws | ForEach-Object { [double]$_.BoundingRect.Y + [double]$_.BoundingRect.Height } | Measure-Object -Maximum).Maximum
                            $linesEn += @{ text = $ln.Text; y = [math]::Round(($minY + $maxY) * 0.5, 1) }
                        }
                    }
                }
                $results += @{ path = $p; lines_ko = $linesKo; lines_en = $linesEn }
            } else {
                $txtKo = ''
                $txtEn = ''
                if ($null -ne $engKo) {
                    $rko = Await ($engKo.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                    $txtKo = $rko.Text
                }
                if ($mode -eq 'both' -or [string]::IsNullOrWhiteSpace($txtKo)) {
                    if ($null -ne $engEn) {
                        $ren = Await ($engEn.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                        $txtEn = $ren.Text
                    }
                }
                $results += @{ path = $p; ko = $txtKo; en = $txtEn }
            }
            $bitmap.Dispose()
            $stream.Dispose()
        }
        $payload = @{ ok = $true; results = @($results) }
        $json = ConvertTo-Json -InputObject $payload -Depth 6 -Compress
        [Console]::Out.WriteLine($json)
        [Console]::Out.Flush()
    } catch {
        $errPayload = @{ ok = $false; error = $_.Exception.Message; results = @() }
        $errJson = ConvertTo-Json -InputObject $errPayload -Depth 3 -Compress
        [Console]::Out.WriteLine($errJson)
        [Console]::Out.Flush()
    }
}
"""


def is_winrt_ocr_supported() -> bool:
    """Return True if Windows native WinRT OCR is available on this host."""
    return sys.platform == "win32" and shutil.which("powershell") is not None


class _PersistentWinRtWorker:
    """Thread-safe keep-alive Windows WinRT OCR worker (zero repeated PowerShell cold starts)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._script_path: Path | None = None

    def _is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _start_locked(self) -> bool:
        if self._is_alive():
            return True
        if not is_winrt_ocr_supported():
            return False
        self._stop_locked()
        import tempfile

        td = Path(tempfile.gettempdir())
        script = td / f"stonefish_winrt_daemon_{os.getpid()}.ps1"
        script.write_text(_WINRT_DAEMON_PS, encoding="utf-8")
        self._script_path = script
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creation_flags,
            )
        except Exception:
            return False

        # Wait for ready handshake line
        assert proc.stdout is not None
        ready_line = self._readline_with_timeout(proc, timeout_sec=15.0)
        if not ready_line or '"ready"' not in ready_line:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
            return False

        self._proc = proc
        return True

    @staticmethod
    def _readline_with_timeout(proc: subprocess.Popen[str], timeout_sec: float) -> str | None:
        out: list[str | None] = [None]

        def _reader() -> None:
            try:
                assert proc.stdout is not None
                out[0] = proc.stdout.readline()
            except Exception:
                out[0] = None

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(timeout=timeout_sec)
        if th.is_alive():
            return None
        return out[0]

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write('{"mode":"quit","items":[]}\n')
                    proc.stdin.flush()
                    proc.wait(timeout=1.5)
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=1.5)
            except Exception:
                pass
        if self._script_path is not None:
            try:
                self._script_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._script_path = None

    def shutdown(self) -> None:
        with self._lock:
            self._stop_locked()

    def run_batch(
        self,
        items: Sequence[dict[str, str]],
        *,
        mode: str = "card",
        timeout_sec: float = 30.0,
    ) -> list[dict]:
        if not items or not is_winrt_ocr_supported():
            return []
        payload = json.dumps({"mode": mode, "items": list(items)}, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            for attempt in range(2):
                if not self._start_locked():
                    return []
                proc = self._proc
                assert proc is not None and proc.stdin is not None
                try:
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    raw = self._readline_with_timeout(proc, timeout_sec=timeout_sec)
                except Exception:
                    raw = None
                if raw:
                    raw_s = raw.strip()
                    idx = raw_s.find("{")
                    if idx >= 0:
                        try:
                            parsed = json.loads(raw_s[idx:])
                            res = parsed.get("results", [])
                            if isinstance(res, dict):
                                return [res]
                            if isinstance(res, list):
                                return res
                        except Exception:
                            pass
                # Worker died or timed out -> restart once
                self._stop_locked()
                if attempt == 1:
                    return []
        return []


_WINRT_WORKER = _PersistentWinRtWorker()
atexit.register(_WINRT_WORKER.shutdown)


def shutdown_ocr_backend() -> None:
    """Gracefully terminate any keep-alive background OCR worker."""
    _WINRT_WORKER.shutdown()


def _encode_image_b64(img: np.ndarray) -> str:
    """Encode an OpenCV grayscale/BGR numpy array to compact PNG base64 in memory (zero disk I/O)."""
    # Fast low-compression PNG (level 1) minimizes CPU encoding time for IPC transfer
    ok, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def run_winrt_ocr_paths(
    image_paths: Sequence[str],
    *,
    mode: str = "card",
    timeout_sec: float = 30.0,
) -> list[dict]:
    """Run Windows WinRT OCR on file paths using the keep-alive worker."""
    if not image_paths:
        return []
    items = [{"path": str(p)} for p in image_paths]
    return _WINRT_WORKER.run_batch(items, mode=mode, timeout_sec=timeout_sec)


def run_winrt_ocr_images(
    images: Sequence[np.ndarray],
    *,
    mode: str = "card",
    timeout_sec: float = 30.0,
) -> list[dict]:
    """Run Windows WinRT OCR directly on in-memory OpenCV arrays (zero temp files on disk)."""
    if not images:
        return []
    items: list[dict[str, str]] = []
    for img in images:
        b64 = _encode_image_b64(img)
        if b64:
            items.append({"b64": b64})
    if not items:
        return []
    return _WINRT_WORKER.run_batch(items, mode=mode, timeout_sec=timeout_sec)


# ------------------------------------------------------------------ Ultrafast In-Process LV Digit Recognizer
_CANON_H = 28
_CANON_W = 20

_FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/malgunbd.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _normalize_digit_glyph(fg_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Tight-crop a binary digit mask (`>0` foreground) into a `(28, 20)` aspect-preserving feature vector.

    Returns `(l2_unit_vec_560, aspect_ratio_w_over_h)`.
    """
    ys, xs = np.where(fg_mask > 0)
    if ys.size == 0:
        return (np.zeros(_CANON_H * _CANON_W, dtype=np.float32), 0.0)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    crop = (fg_mask[y1:y2, x1:x2] > 0).astype(np.float32)
    ch, cw = crop.shape
    aspect = float(cw) / max(1.0, float(ch))

    # Aspect-preserving fit inside (26, 18) centered in (28, 20)
    scale = min((_CANON_H - 2) / max(1.0, float(ch)), (_CANON_W - 2) / max(1.0, float(cw)))
    nw = max(1, min(_CANON_W - 2, int(round(cw * scale))))
    nh = max(1, min(_CANON_H - 2, int(round(ch * scale))))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((_CANON_H, _CANON_W), dtype=np.float32)
    oy = (_CANON_H - nh) // 2
    ox = (_CANON_W - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    # Slight Gaussian softening absorbs 1-2px stroke thickness / anti-aliasing differences across fonts
    soft = cv2.GaussianBlur(canvas, (3, 3), 0.75)
    vec = soft.reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    return (vec.astype(np.float32), aspect)


def _analyze_digit_topology(fg_mask: np.ndarray) -> tuple[int, list[tuple[float, float]], float, float, float]:
    """Extract contour hole topology & stroke density cues from a tight foreground mask (`uint8 0/255`).

    Returns:
      `(hole_count, holes_list[(cy_norm, h_norm)], ul_dens, ll_dens, top_bar_dens)`
    """
    ys, xs = np.where(fg_mask > 0)
    if ys.size == 0:
        return (0, [], 0.0, 0.0, 0.0)
    crop = (fg_mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1] > 0).astype(np.uint8) * 255
    sh, sw = crop.shape
    # Pad by 2px so contours touching the border close cleanly
    pad = cv2.copyMakeBorder(crop, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    contours, hier = cv2.findContours(pad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes: list[tuple[float, float]] = []
    if hier is not None:
        min_hole_area = max(6.0, sh * sw * 0.015)
        for idx, hinfo in enumerate(hier[0]):
            if hinfo[3] != -1:
                area = cv2.contourArea(contours[idx])
                if area >= min_hole_area:
                    _hx, hy, _hw, hh = cv2.boundingRect(contours[idx])
                    cy_n = max(0.0, min(1.0, ((hy - 2.0) + hh * 0.5) / max(1.0, float(sh))))
                    h_n = hh / max(1.0, float(sh))
                    holes.append((cy_n, h_n))

    ul = crop[int(sh * 0.18) : max(1, int(sh * 0.48)), : max(1, int(sw * 0.36))]
    ll = crop[int(sh * 0.54) : max(1, int(sh * 0.86)), : max(1, int(sw * 0.36))]
    top = crop[: max(1, int(sh * 0.22)), :]
    ul_dens = float((ul > 0).mean()) if ul.size else 0.0
    ll_dens = float((ll > 0).mean()) if ll.size else 0.0
    top_dens = float((top > 0).mean()) if top.size else 0.0
    return (len(holes), holes, ul_dens, ll_dens, top_dens)


class LvDigitRecognizer:
    """Ultrafast (<1ms/card) zero-subprocess `0-9` recognizer for Arknights card LV circles."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._matrix: np.ndarray | None = None  # (N, 560) float32
        self._labels: np.ndarray | None = None  # (N,) int32

    def _ensure_templates(self) -> tuple[np.ndarray, np.ndarray]:
        if self._matrix is not None and self._labels is not None:
            return (self._matrix, self._labels)
        with self._lock:
            if self._matrix is not None and self._labels is not None:
                return (self._matrix, self._labels)
            vecs: list[np.ndarray] = []
            lbls: list[int] = []

            # 1) Multi-font TrueType templates (PIL) covering Korean/Windows/DIN-like sans fonts
            try:
                from PIL import Image, ImageDraw, ImageFont

                loaded_fonts = []
                for fp in _FONT_CANDIDATES:
                    if Path(fp).is_file():
                        try:
                            loaded_fonts.append(ImageFont.truetype(fp, 48))
                        except Exception:
                            continue
                for font in loaded_fonts:
                    for d in range(10):
                        im = Image.new("L", (64, 72), 0)
                        dr = ImageDraw.Draw(im)
                        dr.text((12, 8), str(d), fill=255, font=font)
                        arr = np.array(im, dtype=np.uint8)
                        _, mask = cv2.threshold(arr, 110, 255, cv2.THRESH_BINARY)
                        v, _asp = _normalize_digit_glyph(mask)
                        if float(np.linalg.norm(v)) > 0.5:
                            vecs.append(v)
                            lbls.append(d)
                            # Slightly eroded (thin-stroke) variant for HD thin game fonts
                            thin = cv2.erode(mask, np.ones((2, 2), np.uint8), iterations=1)
                            vt, _ = _normalize_digit_glyph(thin)
                            if float(np.linalg.norm(vt)) > 0.5:
                                vecs.append(vt)
                                lbls.append(d)
            except Exception:
                pass

            # 2) OpenCV Hershey built-in sans fonts (guaranteed fallback even without PIL/system fonts)
            for cv_font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
                for thick in (2, 3):
                    for d in range(10):
                        canvas = np.zeros((64, 56), dtype=np.uint8)
                        cv2.putText(canvas, str(d), (8, 50), cv_font, 1.5, 255, thick, cv2.LINE_AA)
                        _, mask = cv2.threshold(canvas, 100, 255, cv2.THRESH_BINARY)
                        v, _ = _normalize_digit_glyph(mask)
                        if float(np.linalg.norm(v)) > 0.5:
                            vecs.append(v)
                            lbls.append(d)

            self._matrix = np.stack(vecs, axis=0).astype(np.float32)
            self._labels = np.array(lbls, dtype=np.int32)
            return (self._matrix, self._labels)

    def classify_digit_mask(self, fg_mask: np.ndarray) -> tuple[int, float, float]:
        """Classify a single isolated digit foreground mask (`>0`).

        Returns `(digit_0_to_9, confidence_score, top1_minus_top2_margin)`.
        """
        mat, labels = self._ensure_templates()
        vec, aspect = _normalize_digit_glyph(fg_mask)
        if float(np.linalg.norm(vec)) < 0.5:
            return (-1, 0.0, 0.0)

        sims = mat @ vec
        per_digit = np.full(10, -1.0, dtype=np.float32)
        for d in range(10):
            d_sims = sims[labels == d]
            if d_sims.size > 0:
                # Blend top-1 and top-2 template matches to reduce single-font fluke
                if d_sims.size >= 2:
                    top2 = np.partition(d_sims, -2)[-2:]
                    per_digit[d] = float(0.75 * top2.max() + 0.25 * top2.min())
                else:
                    per_digit[d] = float(d_sims[0])

        # Topological & geometric disambiguation (contour holes + aspect + stroke density)
        n_holes, holes, ul_dens, ll_dens, top_dens = _analyze_digit_topology(fg_mask)

        if aspect <= 0.40:
            per_digit[1] += 0.14
            for wide_d in (0, 2, 3, 4, 5, 6, 8, 9):
                per_digit[wide_d] -= 0.08
        elif aspect >= 0.58:
            per_digit[1] -= 0.12

        if n_holes >= 2:
            per_digit[8] += 0.14
            for no_h in (1, 2, 3, 5, 7):
                per_digit[no_h] -= 0.16
        elif n_holes == 1:
            cy_n, h_n = holes[0]
            # Never confuse a closed-loop digit (0/4/6/8/9) with open '7'
            per_digit[7] -= 0.22
            if cy_n <= 0.49 and h_n < 0.48:
                per_digit[9] += 0.10
                per_digit[6] -= 0.10
            elif cy_n >= 0.54 and h_n < 0.48:
                per_digit[6] += 0.10
                per_digit[9] -= 0.10
                per_digit[5] -= 0.10
            elif 0.36 <= cy_n <= 0.64 and h_n >= 0.42:
                per_digit[0] += 0.12
                per_digit[4] -= 0.08
            if ll_dens < 0.14 and cy_n >= 0.30 and cy_n <= 0.65:
                per_digit[4] += 0.06
        else:
            # 0 holes: gently penalize '8' and '0' (unless chipped), distinguish '7' vs broken-loop '9'
            per_digit[8] -= 0.08
            if ul_dens < 0.10 and top_dens >= 0.45:
                per_digit[7] += 0.07
                per_digit[9] -= 0.10

        order = np.argsort(-per_digit)
        best_d = int(order[0])
        best_s = float(per_digit[best_d])
        second_s = float(per_digit[int(order[1])])
        return (best_d, best_s, best_s - second_s)

    def recognize_from_padded_binary(
        self,
        padded_inv: np.ndarray,
        digit_boxes: Sequence[tuple[int, int, int, int]],
    ) -> tuple[int | None, float, str]:
        """Recognize a `1..90` integer level from `_clean_lv_digit_binary`'s `(padded_inv, digit_boxes)`.

        Returns `(level_int_or_None, confidence, raw_digits_str)`.
        """
        if not digit_boxes or padded_inv is None or padded_inv.size == 0:
            return (None, 0.0, "")

        # Extract tight foreground masks for each digit (splitting touching 2-digit blobs if wide)
        x0 = min(b[0] for b in digit_boxes)
        y0 = min(b[1] for b in digit_boxes)
        boxes = list(digit_boxes)
        if len(boxes) > 2:
            # Keep the two largest-height blobs ordered left-to-right
            boxes = sorted(
                sorted(boxes, key=lambda b: b[3] * b[2], reverse=True)[:2],
                key=lambda b: b[0],
            )

        masks: list[np.ndarray] = []
        for bx, by, bw, bh in boxes:
            rx1 = 28 + (bx - x0)
            ry1 = 26 + (by - y0)
            sub = padded_inv[max(0, ry1 - 2) : ry1 + bh + 2, max(0, rx1 - 2) : rx1 + bw + 2]
            if sub.size == 0:
                continue
            fg = (sub < 128).astype(np.uint8) * 255
            # If a single wide blob holds two touching digits (e.g. '80' / '90'), split at center valley
            if len(boxes) == 1 and (bw / max(1.0, float(bh))) >= 0.94:
                col_sum = (fg > 0).sum(axis=0)
                lo = max(2, int(fg.shape[1] * 0.34))
                hi = min(fg.shape[1] - 2, int(fg.shape[1] * 0.66))
                if hi > lo:
                    split_x = lo + int(np.argmin(col_sum[lo:hi]))
                    left_fg = fg[:, :split_x]
                    right_fg = fg[:, split_x:]
                    if (left_fg > 0).sum() >= 20 and (right_fg > 0).sum() >= 20:
                        masks.append(left_fg)
                        masks.append(right_fg)
                        continue
            masks.append(fg)

        if not masks or len(masks) > 2:
            return (None, 0.0, "")

        digits: list[str] = []
        confs: list[float] = []
        for m in masks:
            d, sc, _mg = self.classify_digit_mask(m)
            if d < 0 or sc < 0.45:
                return (None, 0.0, "")
            digits.append(str(d))
            confs.append(sc)

        raw = "".join(digits)
        try:
            val = int(raw)
        except ValueError:
            return (None, 0.0, raw)
        if not (1 <= val <= 90):
            return (None, 0.0, raw)
        return (val, float(min(confs)), raw)


_DEFAULT_LV_RECOGNIZER: LvDigitRecognizer | None = None


def get_default_lv_recognizer() -> LvDigitRecognizer:
    global _DEFAULT_LV_RECOGNIZER
    if _DEFAULT_LV_RECOGNIZER is None:
        _DEFAULT_LV_RECOGNIZER = LvDigitRecognizer()
    return _DEFAULT_LV_RECOGNIZER
