"""Render StonefishIcon.svg into a multi-resolution Windows .ico (and a 256px PNG).

Usage:  .venv\\Scripts\\python icon\\build_icon.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image
from PyQt5.QtCore import QBuffer, QIODevice, Qt
from PyQt5.QtGui import QGuiApplication, QImage, QPainter
from PyQt5.QtSvg import QSvgRenderer

HERE = Path(__file__).resolve().parent
SVG = HERE / "StonefishIcon.svg"
ICO = HERE / "StonefishIcon.ico"
PNG = HERE / "StonefishIcon.png"
SIZES = [16, 24, 32, 48, 64, 128, 256]


def render(renderer: QSvgRenderer, size: int) -> Image.Image:
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    renderer.render(p)
    p.end()
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA")


def main() -> int:
    _app = QGuiApplication(sys.argv)
    renderer = QSvgRenderer(str(SVG))
    if not renderer.isValid():
        print(f"SVG load failed: {SVG}")
        return 1
    images = {s: render(renderer, s) for s in SIZES}
    images[256].save(PNG)
    images[256].save(ICO, sizes=[(s, s) for s in SIZES], append_images=[images[s] for s in SIZES[:-1]])
    print(f"wrote {ICO.name} ({', '.join(map(str, SIZES))}) and {PNG.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
