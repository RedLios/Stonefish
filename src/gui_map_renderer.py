"""Procedural 3D perspective Arknights tactical map renderer and interactive tile canvas.

Projects every `level_*.json` tile grid through a calibrated Arknights-style tilted
battle camera (~60 deg pitch, perspective trapezoid foreshortening, true 3D highland
prisms, recessed 3D pits, glowing 3D red/blue wireframe spawn/defense cubes, and
floating aerial routes) so the map looks like the real game while every tile stays
100% interactive (exact 3D polygon hit-testing, hover, route highlight, placement markers).
"""

from __future__ import annotations

import math
from typing import Mapping

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt5.QtWidgets import QWidget

from src.stage import (
    BUFF_TILE_KEYS,
    HAZARD_TILE_KEYS,
    StageMapLayout,
    StageProfile,
    StageRoutePreview,
    StageTileCell,
)

# Fallback Korean tile metadata (overridden by official `stage_table.json["tileInfo"]`)
TILE_CATALOG: dict[str, tuple[str, str]] = {
    "tile_road": ("일반 지상 통로", "근거리 오퍼레이터 배치 가능 · 지상 적 이동 경로"),
    "tile_wall": ("고지대 타일", "원거리 오퍼레이터 배치 가능(배치 가능 시) · 지상 적 우회"),
    "tile_floor": ("배치 불가 위치", "유닛 배치 불가, 적이 통과 가능"),
    "tile_forbidden": ("진입·배치 불가 구역", "오퍼레이터 배치 및 지상 이동이 모두 차단된 벽/외곽"),
    "tile_start": ("적 출현 포인트", "지상 적 웨이브가 등장하는 붉은 출현 포인트"),
    "tile_flystart": ("비행 적 출현 포인트", "드론·비행 유닛이 등장하는 공중 출현 포인트"),
    "tile_end": ("방어 포인트", "파란색 방어 포인트, 적이 진입 시 스테이지 HP 차감"),
    "tile_hole": ("구멍", "강제이동으로 무게가 가벼운 적을 즉사시킬 수 있는 구멍"),
    "tile_volcano": ("활성 오리지늄/화산", "주기적으로 화산 분출 피해가 발생하는 위험 타일"),
    "tile_infection": ("활성 오리지늄", "통과·배치 유닛의 공격력/공속이 증가하고 지속 피해를 입음"),
    "tile_corrosion": ("부식된 지표면", "배치된 오퍼레이터의 방어력 감소"),
    "tile_healing": ("의료 룬", "배치된 오퍼레이터의 체력을 지속적으로 회복"),
    "tile_defup": ("방어 룬", "배치된 오퍼레이터가 추가 방어력 획득"),
    "tile_grass": ("수풀", "배치된 오퍼레이터가 원거리 공격의 대상이 되지 않음"),
    "tile_sp_recovery": ("SP 회복 타일", "배치된 오퍼레이터의 SP 회복 속도 증가"),
    "tile_bigforce": ("스페셜리스트 작전 포인트", "배치된 오퍼레이터가 적을 밀고 당길 때의 강도가 증가"),
}

BUILDABLE_KR: dict[str, str] = {
    "MELEE": "근거리 배치 가능",
    "RANGED": "원거리(고지대) 배치 가능",
    "ALL": "근·원거리 겸용 배치",
    "NONE": "배치 불가",
}

HEIGHT_KR: dict[str, str] = {
    "LOWLAND": "지상 (Lowland)",
    "HIGHLAND": "고지대 (Highland)",
}

PASSABLE_KR: dict[str, str] = {
    "ALL": "지상·공중 통과",
    "FLY_ONLY": "공중(비행)만 통과",
    "NONE": "통과 불가",
}

DIR_LABELS: tuple[str, ...] = ("우 (→)", "하 (↓)", "좌 (←)", "상 (↑)")
DIR_VECTORS: tuple[tuple[float, float], ...] = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))

DEFAULT_PITCH_DEG = 60.0  # Calibrated from official Arknights battle map perspective (e.g. 7-18)
TOPDOWN_PITCH_DEG = 89.5


def describe_tile(
    cell: StageTileCell,
    tile_info: Mapping[str, Mapping[str, object]] | None = None,
) -> tuple[str, str]:
    """Return `(korean_title, korean_description)` prioritizing official `stage_table.json` `tileInfo`."""
    if tile_info and cell.tile_key in tile_info:
        entry = tile_info[cell.tile_key]
        t_name = str(entry.get("name") or cell.tile_key)
        t_desc = str(entry.get("description") or "")
        if t_name:
            return (t_name, t_desc or TILE_CATALOG.get(cell.tile_key, ("", ""))[1])
    if cell.tile_key in TILE_CATALOG:
        return TILE_CATALOG[cell.tile_key]
    if cell.tile_key in HAZARD_TILE_KEYS:
        return (f"위험 타일 ({cell.tile_key})", "지속 피해 또는 디버프가 발생하는 위험 지형")
    if cell.tile_key in BUFF_TILE_KEYS:
        return (f"특수 버프 타일 ({cell.tile_key})", "아군 강화 또는 특수 기믹이 발동하는 타일")
    if cell.buildable_type == "RANGED":
        return (f"고지대 ({cell.tile_key or 'tile'})", "원거리 오퍼레이터 배치 가능")
    if cell.buildable_type == "MELEE":
        return (f"지상 통로 ({cell.tile_key or 'tile'})", "근거리 오퍼레이터 배치 가능")
    if cell.buildable_type == "ALL":
        return (f"겸용 타일 ({cell.tile_key or 'tile'})", "근·원거리 오퍼레이터 모두 배치 가능")
    return (f"기타 지형 ({cell.tile_key or 'none'})", "배치 불가 지형")


def route_passes_cell(route: StageRoutePreview, col: int, row: int) -> bool:
    """Return True if a route polyline vertex or orthogonal segment passes through `(col, row)`."""
    pts = route.points
    if not pts:
        return False
    for px, py in pts:
        if px == col and py == row:
            return True
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        if x1 == x2 == col and min(y1, y2) <= row <= max(y1, y2):
            return True
        if y1 == y2 == row and min(x1, x2) <= col <= max(x1, x2):
            return True
    return False


class MapCamera3D:
    """Pinhole 3D perspective camera calibrated to Arknights' tilted tactical view.

    World coordinate system:
      - `x = col - cols / 2.0` (left -> right)
      - `y = row - rows / 2.0` (far/top -> near/bottom)
      - `z >= 0` (elevation above ground plane)
    """

    def __init__(
        self,
        cols: int,
        rows: int,
        bounds: QRectF,
        *,
        pitch_deg: float = DEFAULT_PITCH_DEG,
        zoom: float = 1.0,
        pan: QPointF = QPointF(0.0, 0.0),
        is_thumbnail: bool = False,
    ):
        self.cols = max(1, cols)
        self.rows = max(1, rows)
        self.pitch_deg = max(35.0, min(89.8, pitch_deg))
        self.pitch_rad = math.radians(self.pitch_deg)
        self._cos_p = math.cos(self.pitch_rad)
        self._sin_p = math.sin(self.pitch_rad)

        # Camera sits south (+y) and above (+z) looking at map center (0, 0, 0).
        # Distance tuned so top-row width / bottom-row width ~= 0.79 at 60 deg pitch!
        span = max(float(self.cols) * 0.92, float(self.rows) * 1.48)
        self.dist = max(12.0, span * 1.72)
        self.cam_y = self.dist * self._cos_p
        self.cam_z = self.dist * self._sin_p

        # Project map bounding box at unit scale to auto-fit smoothly inside `bounds`
        hw = self.cols / 2.0
        hh = self.rows / 2.0
        sample_pts = [
            (-hw, -hh, 0.0),
            (hw, -hh, 0.0),
            (-hw, hh, 0.0),
            (hw, hh, 0.0),
            (-hw, -hh, 0.92),
            (hw, -hh, 0.92),
            (-hw, hh, 0.42),
            (hw, hh, 0.42),
        ]
        raw_pts = [self._project_unit(x, y, z) for (x, y, z) in sample_pts]
        min_x = min(p[0] for p in raw_pts)
        max_x = max(p[0] for p in raw_pts)
        min_y = min(p[1] for p in raw_pts)
        max_y = max(p[1] for p in raw_pts)
        raw_w = max(1e-5, max_x - min_x)
        raw_h = max(1e-5, max_y - min_y)

        pad = 6.0 if is_thumbnail else 22.0
        avail_w = max(20.0, bounds.width() - 2.0 * pad)
        avail_h = max(20.0, bounds.height() - 2.0 * pad)
        base_scale = min(avail_w / raw_w, avail_h / raw_h)
        self.scale = base_scale * zoom
        self.raw_cx = (min_x + max_x) * 0.5
        self.raw_cy = (min_y + max_y) * 0.5
        self.screen_cx = bounds.center().x() + pan.x()
        self.screen_cy = bounds.center().y() + pan.y()

        # Approximate pixel width of one center tile (for stroke & font sizing)
        p_a = self.project(0.0, 0.0, 0.0)
        p_b = self.project(1.0, 0.0, 0.0)
        self.approx_cell_px = max(6.0, math.hypot(p_b.x() - p_a.x(), p_b.y() - p_a.y()))

    def _project_unit(self, wx: float, wy: float, wz: float) -> tuple[float, float]:
        ry = wy - self.cam_y
        rz = wz - self.cam_z
        # Forward vector F = (0, -cos_p, -sin_p)
        depth = max(0.5, -(ry * self._cos_p + rz * self._sin_p))
        # Up vector U = (0, -sin_p, +cos_p)
        up = -ry * self._sin_p + rz * self._cos_p
        return (wx / depth, -up / depth)

    def project(self, wx: float, wy: float, wz: float = 0.0) -> QPointF:
        ux, uy = self._project_unit(wx, wy, wz)
        return QPointF(
            self.screen_cx + (ux - self.raw_cx) * self.scale,
            self.screen_cy + (uy - self.raw_cy) * self.scale,
        )

    def tile_pt(self, col_f: float, row_f: float, z: float = 0.0) -> QPointF:
        return self.project(col_f - self.cols / 2.0, row_f - self.rows / 2.0, z)

    def tile_quad(self, col: int, row: int, z: float = 0.0, inset: float = 0.0) -> QPolygonF:
        x0 = col + inset
        x1 = col + 1.0 - inset
        y0 = row + inset
        y1 = row + 1.0 - inset
        return QPolygonF(
            [
                self.tile_pt(x0, y0, z),
                self.tile_pt(x1, y0, z),
                self.tile_pt(x1, y1, z),
                self.tile_pt(x0, y1, z),
            ]
        )


def _is_border_cell(row: int, col: int, rows: int, cols: int) -> bool:
    return row == 0 or row == rows - 1 or col == 0 or col == cols - 1


def _tile_elevation(cell: StageTileCell, row: int, col: int, rows: int, cols: int) -> float:
    """Return 3D top-face elevation `z` in tile units."""
    tk = cell.tile_key
    if tk in ("tile_hole", "tile_empty"):
        return 0.0
    if cell.height_type == "HIGHLAND":
        if tk == "tile_forbidden" and _is_border_cell(row, col, rows, cols):
            return 0.24
        if tk == "tile_forbidden":
            return 0.34
        return 0.38
    return 0.0


def _tile_3d_palette(
    cell: StageTileCell, *, is_border: bool
) -> tuple[QColor, QColor, QColor, QColor]:
    """Return `(top_light, top_dark, front_wall, side_wall)` colors inspired by Arknights."""
    tk = cell.tile_key
    if tk == "tile_start":
        return QColor("#633336"), QColor("#4d2528"), QColor("#36191b"), QColor("#452023")
    if tk == "tile_flystart":
        return QColor("#662d4b"), QColor("#4e2038"), QColor("#361527"), QColor("#451b32")
    if tk == "tile_end":
        return QColor("#29456b"), QColor("#1f3554"), QColor("#15253b"), QColor("#1b2f4a")
    if tk == "tile_hole":
        return QColor("#0d1118"), QColor("#070a0f"), QColor("#1a212c"), QColor("#242d3b")
    if tk in HAZARD_TILE_KEYS:
        if "ice" in tk:
            return QColor("#4fa3b8"), QColor("#357e91"), QColor("#215361"), QColor("#2b6778")
        if "deepsea" in tk:
            return QColor("#484682"), QColor("#343363"), QColor("#222142"), QColor("#2c2b54")
        if "corrosion" in tk:
            return QColor("#7c6e46"), QColor("#615534"), QColor("#423922"), QColor("#52472b")
        return QColor("#8f4a2e"), QColor("#6e351f"), QColor("#4a2213"), QColor("#5c2b18")
    if tk in BUFF_TILE_KEYS:
        if tk in ("tile_telin", "tile_telout"):
            return QColor("#5d4185"), QColor("#473069"), QColor("#2f1f47"), QColor("#3b2759")
        return QColor("#3f7a68"), QColor("#2e5e50"), QColor("#1e3f35"), QColor("#275044")

    if cell.buildable_type == "ALL":
        return QColor("#3a938d"), QColor("#2b736e"), QColor("#1a4a47"), QColor("#225e5a")

    if cell.buildable_type == "RANGED":
        # Iconic Arknights light silver-concrete raised highland slab!
        return QColor("#c2c7ce"), QColor("#a5acb5"), QColor("#454c54"), QColor("#69717a")

    if cell.buildable_type == "MELEE":
        # Warm tactical concrete road tile (matching 7-18 ground!)
        return QColor("#7a8185"), QColor("#6a7175"), QColor("#3e4449"), QColor("#50575d")

    # Non-deployable tiles
    if tk == "tile_floor":
        return QColor("#5e656a"), QColor("#52585d"), QColor("#34393e"), QColor("#444a50")
    if tk == "tile_forbidden" or tk == "tile_empty":
        if is_border:
            return QColor("#2d3238"), QColor("#23282e"), QColor("#14171c"), QColor("#1c2026")
        # Interior dark bunker/pillar block (like the dark chamfered blocks in 7-18!)
        return QColor("#484e56"), QColor("#363b42"), QColor("#1e2228"), QColor("#2c3139")
    if cell.height_type == "HIGHLAND":
        return QColor("#585f68"), QColor("#474d55"), QColor("#262b32"), QColor("#383e46")
    return QColor("#535a60"), QColor("#474d53"), QColor("#2d3237"), QColor("#3b4147")


def _draw_3d_box_sides(
    painter: QPainter,
    cam: MapCamera3D,
    col: int,
    row: int,
    z_bot: float,
    z_top: float,
    front_color: QColor,
    side_color: QColor,
    *,
    is_thumbnail: bool = False,
) -> None:
    """Draw visible vertical walls of a 3D tile prism (side face + front south face)."""
    if z_top <= z_bot + 1e-4 or cam.pitch_deg >= 89.0:
        return

    center_x = col + 0.5 - cam.cols / 2.0
    stroke_pen = QPen(QColor(15, 19, 25, 150), 0.7 if is_thumbnail else 1.0)

    # Left side wall visible if tile is to the right of camera center
    if center_x > 0.05:
        left_poly = QPolygonF(
            [
                cam.tile_pt(col, row, z_top),
                cam.tile_pt(col, row + 1.0, z_top),
                cam.tile_pt(col, row + 1.0, z_bot),
                cam.tile_pt(col, row, z_bot),
            ]
        )
        painter.setBrush(side_color)
        painter.setPen(stroke_pen)
        painter.drawPolygon(left_poly)

    # Right side wall visible if tile is to the left of camera center
    if center_x < -0.05:
        right_poly = QPolygonF(
            [
                cam.tile_pt(col + 1.0, row, z_top),
                cam.tile_pt(col + 1.0, row + 1.0, z_top),
                cam.tile_pt(col + 1.0, row + 1.0, z_bot),
                cam.tile_pt(col + 1.0, row, z_bot),
            ]
        )
        painter.setBrush(side_color.darker(108))
        painter.setPen(stroke_pen)
        painter.drawPolygon(right_poly)

    # Front (south) wall is always facing the tilted camera
    front_poly = QPolygonF(
        [
            cam.tile_pt(col, row + 1.0, z_top),
            cam.tile_pt(col + 1.0, row + 1.0, z_top),
            cam.tile_pt(col + 1.0, row + 1.0, z_bot),
            cam.tile_pt(col, row + 1.0, z_bot),
        ]
    )
    painter.setBrush(front_color)
    painter.setPen(stroke_pen)
    painter.drawPolygon(front_poly)


def _draw_3d_hole(
    painter: QPainter,
    cam: MapCamera3D,
    col: int,
    row: int,
    *,
    is_thumbnail: bool = False,
) -> QPolygonF:
    """Render a true recessed 3D pit (`tile_hole`) descending below `z = 0`."""
    rim = cam.tile_quad(col, row, 0.0)
    z_pit = -0.46
    pit_floor = cam.tile_quad(col, row, z_pit, inset=0.06)

    painter.save()
    clip = QPainterPath()
    clip.addPolygon(rim)
    painter.setClipPath(clip)

    # Pit floor
    painter.setBrush(QColor("#05070b"))
    painter.setPen(Qt.NoPen)
    painter.drawPolygon(rim)

    # Back (north) inner wall visible from south camera
    north_wall = QPolygonF(
        [
            cam.tile_pt(col, row, 0.0),
            cam.tile_pt(col + 1.0, row, 0.0),
            cam.tile_pt(col + 0.94, row + 0.06, z_pit),
            cam.tile_pt(col + 0.06, row + 0.06, z_pit),
        ]
    )
    painter.setBrush(QColor("#1e2530"))
    painter.drawPolygon(north_wall)

    # Inner side walls
    center_x = col + 0.5 - cam.cols / 2.0
    if center_x < 0.05:
        west_wall = QPolygonF(
            [
                cam.tile_pt(col, row, 0.0),
                cam.tile_pt(col, row + 1.0, 0.0),
                cam.tile_pt(col + 0.06, row + 0.94, z_pit),
                cam.tile_pt(col + 0.06, row + 0.06, z_pit),
            ]
        )
        painter.setBrush(QColor("#151a22"))
        painter.drawPolygon(west_wall)
    if center_x > -0.05:
        east_wall = QPolygonF(
            [
                cam.tile_pt(col + 1.0, row, 0.0),
                cam.tile_pt(col + 1.0, row + 1.0, 0.0),
                cam.tile_pt(col + 0.94, row + 0.94, z_pit),
                cam.tile_pt(col + 0.94, row + 0.06, z_pit),
            ]
        )
        painter.setBrush(QColor("#151a22"))
        painter.drawPolygon(east_wall)

    painter.setBrush(QColor("#04060a"))
    painter.setPen(QPen(QColor("#2c3645"), 0.8))
    painter.drawPolygon(pit_floor)
    painter.restore()

    # Caution rim around hole opening
    rim_pen = QPen(QColor("#d99b26"), 1.0 if is_thumbnail else 1.5, Qt.DashLine)
    painter.setBrush(Qt.NoBrush)
    painter.setPen(rim_pen)
    painter.drawPolygon(cam.tile_quad(col, row, 0.0, inset=0.05))
    painter.setPen(QPen(QColor("#0f141b"), 1.0))
    painter.drawPolygon(rim)
    return rim


def _draw_3d_wireframe_cube(
    painter: QPainter,
    cam: MapCamera3D,
    col: int,
    row: int,
    color: QColor,
    kind: str,  # "start" | "flystart" | "end"
    *,
    is_thumbnail: bool = False,
) -> None:
    """Draw the iconic Arknights glowing 3D wireframe Spawn (red) / Defense (blue) cube!"""
    inset = 0.06
    h = 0.88 if cam.pitch_deg < 85.0 else 0.12
    x0, x1 = col + inset, col + 1.0 - inset
    y0, y1 = row + inset, row + 1.0 - inset

    b0 = cam.tile_pt(x0, y0, 0.02)
    b1 = cam.tile_pt(x1, y0, 0.02)
    b2 = cam.tile_pt(x1, y1, 0.02)
    b3 = cam.tile_pt(x0, y1, 0.02)

    t0 = cam.tile_pt(x0, y0, h)
    t1 = cam.tile_pt(x1, y0, h)
    t2 = cam.tile_pt(x1, y1, h)
    t3 = cam.tile_pt(x0, y1, h)

    # Soft translucent tinted faces
    fill_soft = QColor(color.red(), color.green(), color.blue(), 34)
    fill_top = QColor(color.red(), color.green(), color.blue(), 46)
    painter.setPen(Qt.NoPen)
    painter.setBrush(fill_soft)
    painter.drawPolygon(QPolygonF([b0, b1, t1, t0]))  # back
    painter.drawPolygon(QPolygonF([b3, b2, t2, t3]))  # front
    painter.setBrush(fill_top)
    painter.drawPolygon(QPolygonF([t0, t1, t2, t3]))  # top

    # Back/lower wireframe edges (dimmer)
    w_thin = 1.0 if is_thumbnail else 1.4
    w_bright = 1.4 if is_thumbnail else 2.1
    painter.setBrush(Qt.NoBrush)
    painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 130), w_thin))
    painter.drawLine(b0, b1)
    painter.drawLine(b0, b3)
    painter.drawLine(b1, b2)
    painter.drawLine(b0, t0)
    painter.drawLine(b1, t1)

    # Front/top glowing wireframe edges (bright!)
    painter.setPen(QPen(color, w_bright))
    painter.drawLine(b3, b2)
    painter.drawLine(b3, t3)
    painter.drawLine(b2, t2)
    painter.drawPolygon(QPolygonF([t0, t1, t2, t3]))

    # Iconic emblem projected on top face
    painter.setPen(QPen(color.lighter(135), w_bright * 0.9))
    if kind == "end":
        # Blue defense triangle/chevron inside top square
        tri = QPolygonF(
            [
                cam.tile_pt(col + 0.50, row + 0.25, h),
                cam.tile_pt(col + 0.74, row + 0.70, h),
                cam.tile_pt(col + 0.26, row + 0.70, h),
            ]
        )
        painter.setBrush(QColor(color.red(), color.green(), color.blue(), 80))
        painter.drawPolygon(tri)
    elif kind == "flystart":
        dia = QPolygonF(
            [
                cam.tile_pt(col + 0.50, row + 0.22, h),
                cam.tile_pt(col + 0.78, row + 0.50, h),
                cam.tile_pt(col + 0.50, row + 0.78, h),
                cam.tile_pt(col + 0.22, row + 0.50, h),
            ]
        )
        painter.setBrush(QColor(color.red(), color.green(), color.blue(), 80))
        painter.drawPolygon(dia)
    else:
        # Red spawn inward arrow/X emblem on top face
        p_tl = cam.tile_pt(col + 0.28, row + 0.28, h)
        p_tr = cam.tile_pt(col + 0.72, row + 0.28, h)
        p_br = cam.tile_pt(col + 0.72, row + 0.72, h)
        p_bl = cam.tile_pt(col + 0.28, row + 0.72, h)
        painter.drawLine(p_tl, p_br)
        painter.drawLine(p_tr, p_bl)


def _draw_tile_top_details(
    painter: QPainter,
    cam: MapCamera3D,
    col: int,
    row: int,
    z: float,
    cell: StageTileCell,
    *,
    is_border: bool,
    is_thumbnail: bool = False,
) -> None:
    """Draw projected surface markings directly on the tile's 3D top face."""
    tk = cell.tile_key

    # Iconic Arknights yellow dashed frame on undeployable ground (`tile_floor`)!
    if tk == "tile_floor":
        pen = QPen(QColor(217, 155, 38, 195), 0.9 if is_thumbnail else 1.5, Qt.DashLine)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(pen)
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.005, inset=0.10))
        return

    # Raised inner concrete slab bevel on RANGED highland tiles
    if cell.buildable_type == "RANGED":
        inner = cam.tile_quad(col, row, z + 0.005, inset=0.09)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(235, 242, 250, 110 if not is_thumbnail else 75), 0.9))
        painter.drawPolygon(inner)
        # Subtle bright specular top edge
        painter.setPen(QPen(QColor(255, 255, 255, 110), 1.1 if not is_thumbnail else 0.7))
        painter.drawLine(cam.tile_pt(col + 0.03, row + 0.03, z), cam.tile_pt(col + 0.97, row + 0.03, z))
        return

    # Chamfered dark cap on interior non-deployable highland bunker blocks
    if tk == "tile_forbidden" and not is_border and cell.height_type == "HIGHLAND":
        cap = cam.tile_quad(col, row, z + 0.08, inset=0.18)
        painter.setBrush(QColor("#525963"))
        painter.setPen(QPen(QColor("#23282f"), 0.8))
        painter.drawPolygon(cap)
        if not is_thumbnail:
            # Reddish-brown crate X detail like 7-18's dark bunker tops
            inner_cap = cam.tile_quad(col, row, z + 0.085, inset=0.28)
            painter.setBrush(QColor("#383e46"))
            painter.setPen(QPen(QColor("#252a30"), 0.8))
            painter.drawPolygon(inner_cap)
        return

    # Hazard / Buff tile surface glyphs projected in 3D
    if tk in HAZARD_TILE_KEYS:
        ring = cam.tile_quad(col, row, z + 0.01, inset=0.22)
        accent = (
            QColor("#67e8f9")
            if "ice" in tk
            else (QColor("#a5b4fc") if "deepsea" in tk else QColor("#fb923c"))
        )
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 85))
        painter.setPen(QPen(accent, 1.0 if is_thumbnail else 1.5))
        painter.drawPolygon(ring)
        return

    if tk in BUFF_TILE_KEYS:
        accent = QColor("#d8b4fe") if tk in ("tile_telin", "tile_telout") else QColor("#6ee7b7")
        painter.setPen(QPen(accent, 1.1 if is_thumbnail else 1.8))
        if tk in ("tile_telin", "tile_telout"):
            painter.setBrush(QColor(192, 132, 252, 65))
            painter.drawPolygon(cam.tile_quad(col, row, z + 0.01, inset=0.22))
        else:
            # Projected 3D '+' buff emblem
            painter.drawLine(
                cam.tile_pt(col + 0.25, row + 0.50, z + 0.01),
                cam.tile_pt(col + 0.75, row + 0.50, z + 0.01),
            )
            painter.drawLine(
                cam.tile_pt(col + 0.50, row + 0.25, z + 0.01),
                cam.tile_pt(col + 0.50, row + 0.75, z + 0.01),
            )
        return

    # Subtle tactical corner ticks on MELEE ground tiles (detail view only)
    if not is_thumbnail and cell.buildable_type == "MELEE" and cam.approx_cell_px >= 28.0:
        painter.setPen(QPen(QColor(226, 232, 240, 68), 1.0))
        m, s = 0.14, 0.16
        for (ax, ay, bx, by, cx_, cy_) in (
            (m, m, m + s, m, m, m + s),
            (1 - m, m, 1 - m - s, m, 1 - m, m + s),
            (m, 1 - m, m + s, 1 - m, m, 1 - m - s),
            (1 - m, 1 - m, 1 - m - s, 1 - m, 1 - m, 1 - m - s),
        ):
            p0 = cam.tile_pt(col + ax, row + ay, z + 0.005)
            painter.drawLine(p0, cam.tile_pt(col + bx, row + by, z + 0.005))
            painter.drawLine(p0, cam.tile_pt(col + cx_, row + cy_, z + 0.005))


def paint_stage_map(
    painter: QPainter,
    bounds: QRectF,
    layout: StageMapLayout,
    *,
    pitch_deg: float = DEFAULT_PITCH_DEG,
    zoom: float = 1.0,
    pan: QPointF = QPointF(0.0, 0.0),
    show_routes: bool = True,
    show_coords: bool = False,
    hover_rc: tuple[int, int] | None = None,
    selected_rc: tuple[int, int] | None = None,
    placed_markers: Mapping[tuple[int, int], int] | None = None,
    is_thumbnail: bool = False,
) -> list[tuple[int, int, QPolygonF]]:
    """Render the stage in tilted 3D perspective and return `(row, col, top_poly)` hit list."""
    painter.setRenderHint(QPainter.Antialiasing, True)

    # Dark atmospheric Arknights battlefield backdrop
    bg = QLinearGradient(bounds.topLeft(), bounds.bottomLeft())
    bg.setColorAt(0.0, QColor("#181c23"))
    bg.setColorAt(0.45, QColor("#10141b"))
    bg.setColorAt(1.0, QColor("#090c11"))
    painter.fillRect(bounds, bg)

    grid = layout.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        return []

    cam = MapCamera3D(
        cols,
        rows,
        bounds,
        pitch_deg=pitch_deg,
        zoom=zoom,
        pan=pan,
        is_thumbnail=is_thumbnail,
    )

    # Ground base slab shadow underneath the entire tilted battlefield
    slab_top = QPolygonF(
        [
            cam.tile_pt(0.0, 0.0, 0.0),
            cam.tile_pt(float(cols), 0.0, 0.0),
            cam.tile_pt(float(cols), float(rows), 0.0),
            cam.tile_pt(0.0, float(rows), 0.0),
        ]
    )
    slab_front = QPolygonF(
        [
            cam.tile_pt(0.0, float(rows), 0.0),
            cam.tile_pt(float(cols), float(rows), 0.0),
            cam.tile_pt(float(cols), float(rows), -0.30),
            cam.tile_pt(0.0, float(rows), -0.30),
        ]
    )
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(0, 0, 0, 120))
    painter.drawPolygon(slab_top.translated(0.0, 6.0 if not is_thumbnail else 2.5))
    if cam.pitch_deg < 88.0:
        painter.setBrush(QColor("#14181f"))
        painter.drawPolygon(slab_front)

    # Painter's Algorithm order: far-to-near rows (0 -> rows-1), outside-in columns!
    col_order = sorted(range(cols), key=lambda c: -abs((c + 0.5) - cols / 2.0))
    hit_polys: list[tuple[int, int, QPolygonF]] = []
    elev_cache: dict[tuple[int, int], float] = {}

    coord_font = QFont()
    coord_font.setPixelSize(max(8, int(cam.approx_cell_px * 0.21)))

    # Pass 1: Ground tiles & shadows first so elevated prisms cast clean drop shadows onto ground
    for r in range(rows):
        for c in col_order:
            cell = grid[r][c]
            z = _tile_elevation(cell, r, c, rows, cols)
            elev_cache[(r, c)] = z
            if z > 0.01:
                continue
            if cell.tile_key == "tile_hole":
                poly = _draw_3d_hole(painter, cam, c, r, is_thumbnail=is_thumbnail)
                hit_polys.append((r, c, poly))
                continue

            is_b = _is_border_cell(r, c, rows, cols)
            top_l, top_d, _, _ = _tile_3d_palette(cell, is_border=is_b)
            poly = cam.tile_quad(c, r, 0.0)
            grad = QLinearGradient(poly[0], poly[2])
            grad.setColorAt(0.0, top_l)
            grad.setColorAt(1.0, top_d)
            painter.setBrush(QBrush(grad))
            painter.setPen(QPen(QColor(22, 26, 32, 165), 0.7 if is_thumbnail else 1.0))
            painter.drawPolygon(poly)

            _draw_tile_top_details(
                painter, cam, c, r, 0.0, cell, is_border=is_b, is_thumbnail=is_thumbnail
            )
            hit_polys.append((r, c, poly))

    # Pass 2: Soft ambient drop shadows cast by elevated highland blocks onto ground plane
    if cam.pitch_deg < 88.0:
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 68))
        for r in range(rows):
            for c in col_order:
                if elev_cache[(r, c)] > 0.01:
                    sh = QPolygonF(
                        [
                            cam.tile_pt(c + 0.06, r + 0.06, 0.002),
                            cam.tile_pt(c + 1.12, r + 0.06, 0.002),
                            cam.tile_pt(c + 1.12, r + 1.14, 0.002),
                            cam.tile_pt(c + 0.06, r + 1.14, 0.002),
                        ]
                    )
                    painter.drawPolygon(sh)

    # Pass 3: Ground enemy routes (`WALK`, hovering cleanly at z=0.05 above roads!)
    sel_col = selected_rc[1] if selected_rc is not None else -1
    sel_row = selected_rc[0] if selected_rc is not None else -1
    any_sel_hit = (
        selected_rc is not None
        and any(route_passes_cell(rt, sel_col, sel_row) for rt in layout.routes_preview)
    )

    def _draw_routes(fly_only: bool) -> None:
        if not show_routes or not layout.routes_preview:
            return
        max_routes = 8 if is_thumbnail else 24
        z_rt = 0.62 if fly_only else 0.05
        for rt in layout.routes_preview[:max_routes]:
            is_fly = rt.motion_mode == "FLY"
            if is_fly != fly_only or len(rt.points) < 2:
                continue
            hits_sel = selected_rc is not None and route_passes_cell(rt, sel_col, sel_row)
            if any_sel_hit and not hits_sel:
                alpha = 36
                width = max(1.1, cam.approx_cell_px * 0.04)
            elif hits_sel:
                alpha = 240
                width = max(2.6, cam.approx_cell_px * 0.085)
            else:
                alpha = 140 if is_thumbnail else 175
                width = max(1.2, cam.approx_cell_px * (0.075 if is_thumbnail else 0.06))

            col_rgb = (56, 189, 248) if is_fly else (251, 191, 36)
            pen = QPen(QColor(*col_rgb, alpha), width, Qt.DashLine if is_fly else Qt.SolidLine)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)

            for i in range(len(rt.points) - 1):
                c1, r1 = rt.points[i]
                c2, r2 = rt.points[i + 1]
                p1 = cam.tile_pt(c1 + 0.5, r1 + 0.5, z_rt)
                p2 = cam.tile_pt(c2 + 0.5, r2 + 0.5, z_rt)
                painter.drawLine(p1, p2)

                if not is_thumbnail and (hits_sel or not any_sel_hit):
                    dx = p2.x() - p1.x()
                    dy = p2.y() - p1.y()
                    seg_len = math.hypot(dx, dy)
                    if seg_len >= cam.approx_cell_px * 0.75:
                        ux, uy = dx / seg_len, dy / seg_len
                        mid = QPointF((p1.x() + p2.x()) * 0.5, (p1.y() + p2.y()) * 0.5)
                        ah = max(4.5, cam.approx_cell_px * 0.13)
                        aw = ah * 0.65
                        tip = QPointF(mid.x() + ux * ah * 0.6, mid.y() + uy * ah * 0.6)
                        lp = QPointF(mid.x() - ux * ah * 0.5 - uy * aw, mid.y() - uy * ah * 0.5 + ux * aw)
                        rp = QPointF(mid.x() - ux * ah * 0.5 + uy * aw, mid.y() - uy * ah * 0.5 - ux * aw)
                        painter.setBrush(QColor(*col_rgb, min(255, alpha + 20)))
                        painter.setPen(Qt.NoPen)
                        painter.drawPolygon(QPolygonF([tip, lp, rp]))
                        painter.setPen(pen)

    _draw_routes(fly_only=False)

    # Pass 4: Elevated 3D Highland Prisms + 3D Spawn/Defense Wireframe Cubes (back-to-front!)
    for r in range(rows):
        for c in col_order:
            cell = grid[r][c]
            z = elev_cache[(r, c)]

            if z > 0.01:
                is_b = _is_border_cell(r, c, rows, cols)
                top_l, top_d, front_c, side_c = _tile_3d_palette(cell, is_border=is_b)
                _draw_3d_box_sides(
                    painter, cam, c, r, 0.0, z, front_c, side_c, is_thumbnail=is_thumbnail
                )
                top_poly = cam.tile_quad(c, r, z)
                grad = QLinearGradient(top_poly[0], top_poly[2])
                grad.setColorAt(0.0, top_l)
                grad.setColorAt(1.0, top_d)
                painter.setBrush(QBrush(grad))
                painter.setPen(QPen(QColor(25, 30, 38, 175), 0.7 if is_thumbnail else 1.0))
                painter.drawPolygon(top_poly)

                _draw_tile_top_details(
                    painter, cam, c, r, z, cell, is_border=is_b, is_thumbnail=is_thumbnail
                )
                hit_polys.append((r, c, top_poly))

            # Draw glowing 3D wireframe cubes for spawn & defense portals in exact depth order!
            if cell.tile_key == "tile_start":
                _draw_3d_wireframe_cube(
                    painter, cam, c, r, QColor("#ef4444"), "start", is_thumbnail=is_thumbnail
                )
            elif cell.tile_key == "tile_flystart":
                _draw_3d_wireframe_cube(
                    painter, cam, c, r, QColor("#ec4899"), "flystart", is_thumbnail=is_thumbnail
                )
            elif cell.tile_key == "tile_end":
                _draw_3d_wireframe_cube(
                    painter, cam, c, r, QColor("#38bdf8"), "end", is_thumbnail=is_thumbnail
                )

    # Pass 5: Flying enemy routes (`FLY`, floating in 3D above highland blocks at z=0.62!)
    _draw_routes(fly_only=True)

    # Pass 6: Optional coordinate labels projected onto tile faces
    if show_coords and not is_thumbnail and cam.approx_cell_px >= 30.0:
        painter.setFont(coord_font)
        for r in range(rows):
            for c in range(cols):
                z = elev_cache[(r, c)]
                pt = cam.tile_pt(c + 0.14, r + 0.30, z + 0.01)
                unity_row = (rows - 1) - r
                is_light = grid[r][c].buildable_type == "RANGED"
                painter.setPen(QColor(15, 23, 42, 185) if is_light else QColor(226, 232, 240, 140))
                painter.drawText(pt, f"{c},{unity_row}")

    # Pass 7: Interactive 3D placed deployment markers (projected at tile's actual elevation!)
    if placed_markers and not is_thumbnail:
        for (mr, mc), direction in placed_markers.items():
            if not (0 <= mr < rows and 0 <= mc < cols):
                continue
            mcell = grid[mr][mc]
            mz = elev_cache.get((mr, mc), 0.0) + 0.03
            is_rng = mcell.buildable_type == "RANGED"
            accent = QColor("#0284c7") if is_rng else QColor("#f59e0b")

            vx, vy = DIR_VECTORS[direction % 4]
            # Perspective directional facing cone in world space
            cone_tip_l = cam.tile_pt(mc + 0.5 + vx * 1.35 - vy * 0.55, mr + 0.5 + vy * 1.35 + vx * 0.55, mz)
            cone_tip_r = cam.tile_pt(mc + 0.5 + vx * 1.35 + vy * 0.55, mr + 0.5 + vy * 1.35 - vx * 0.55, mz)
            center_p = cam.tile_pt(mc + 0.5, mr + 0.5, mz)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 75))
            painter.drawPolygon(QPolygonF([center_p, cone_tip_l, cone_tip_r]))

            # Elevated operator marker disc
            rad = max(7.0, cam.approx_cell_px * 0.25)
            disc_c = cam.tile_pt(mc + 0.5, mr + 0.5, mz + 0.10)
            painter.setBrush(QColor("#0f172a"))
            painter.setPen(QPen(accent.lighter(120), 2.3))
            painter.drawEllipse(disc_c, rad, rad * 0.86)

            arrow_tip = cam.tile_pt(mc + 0.5 + vx * 0.24, mr + 0.5 + vy * 0.24, mz + 0.11)
            arrow_l = cam.tile_pt(mc + 0.5 - vx * 0.12 - vy * 0.16, mr + 0.5 - vy * 0.12 + vx * 0.16, mz + 0.11)
            arrow_r = cam.tile_pt(mc + 0.5 - vx * 0.12 + vy * 0.16, mr + 0.5 - vy * 0.12 - vx * 0.16, mz + 0.11)
            painter.setBrush(accent.lighter(130))
            painter.setPen(Qt.NoPen)
            painter.drawPolygon(QPolygonF([arrow_tip, arrow_l, arrow_r]))

    # Pass 8: Hover & Selection 3D polygon highlights
    if not is_thumbnail:
        if hover_rc is not None and hover_rc != selected_rc:
            hr, hc = hover_rc
            if 0 <= hr < rows and 0 <= hc < cols:
                hz = elev_cache.get((hr, hc), 0.0) + 0.015
                hpoly = cam.tile_quad(hc, hr, hz, inset=0.02)
                painter.setBrush(QColor(56, 189, 248, 45))
                painter.setPen(QPen(QColor("#7dd3fc"), 2.0))
                painter.drawPolygon(hpoly)

        if selected_rc is not None:
            sr, sc = selected_rc
            if 0 <= sr < rows and 0 <= sc < cols:
                sz = elev_cache.get((sr, sc), 0.0) + 0.02
                spoly = cam.tile_quad(sc, sr, sz, inset=0.015)
                painter.setBrush(QColor(56, 189, 248, 62))
                painter.setPen(QPen(QColor("#38bdf8"), 2.8))
                painter.drawPolygon(spoly)

    return hit_polys


def render_stage_thumbnail(
    layout: StageMapLayout,
    *,
    width: int = 240,
    height: int = 135,
    show_routes: bool = True,
    pitch_deg: float = DEFAULT_PITCH_DEG,
) -> QPixmap:
    """Render a crisp tilted 3D perspective graphic thumbnail of a stage layout."""
    pix = QPixmap(width, height)
    pix.fill(QColor("#0f141b"))
    painter = QPainter(pix)
    try:
        paint_stage_map(
            painter,
            QRectF(0.0, 0.0, float(width), float(height)),
            layout,
            pitch_deg=pitch_deg,
            show_routes=show_routes,
            is_thumbnail=True,
        )
    finally:
        painter.end()
    return pix


class InteractiveMapCanvas(QWidget):
    """Full interactive 3D perspective tactical map canvas supporting exact 3D polygon
    hover/click selection, route highlighting, right-click deployment markers, zoom & pan.
    """

    tile_hovered = pyqtSignal(str)
    tile_selected = pyqtSignal(object, int, int)  # StageTileCell | None, route_hits, marker_dir
    markers_changed = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._layout: StageMapLayout | None = None
        self._pitch_deg: float = DEFAULT_PITCH_DEG
        self._show_routes: bool = True
        self._show_coords: bool = False
        self._zoom: float = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._hit_polys: list[tuple[int, int, QPolygonF]] = []
        self._hover_rc: tuple[int, int] | None = None
        self._selected_rc: tuple[int, int] | None = None
        self._placed_markers: dict[tuple[int, int], int] = {}
        self._tile_info: Mapping[str, Mapping[str, object]] | None = None
        self._panning = False
        self._pan_last = QPointF(0.0, 0.0)

        self.setMouseTracking(True)
        self.setMinimumSize(360, 260)
        self.setCursor(Qt.PointingHandCursor)

    def set_tile_info(self, tile_info: Mapping[str, Mapping[str, object]] | None) -> None:
        self._tile_info = tile_info

    def set_pitch_deg(self, pitch_deg: float) -> None:
        self._pitch_deg = max(35.0, min(89.8, pitch_deg))
        self.update()

    def set_stage(self, stage: StageProfile | StageMapLayout | None) -> None:
        if stage is None:
            self._layout = None
        elif isinstance(stage, StageProfile):
            self._layout = stage.to_map_layout()
        else:
            self._layout = stage
        self._hover_rc = None
        self._selected_rc = None
        self._placed_markers.clear()
        self._hit_polys.clear()
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.markers_changed.emit(0)
        self.tile_selected.emit(None, 0, -1)
        self.update()

    def set_show_routes(self, show: bool) -> None:
        self._show_routes = show
        self.update()

    def set_show_coords(self, show: bool) -> None:
        self._show_coords = show
        self.update()

    def set_zoom(self, zoom: float) -> None:
        self._zoom = max(0.6, min(3.2, zoom))
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def clear_markers(self) -> None:
        if not self._placed_markers:
            return
        self._placed_markers.clear()
        self.markers_changed.emit(0)
        self._emit_selected_state()
        self.update()

    def toggle_or_rotate_selected_marker(self) -> None:
        if self._layout is None or self._selected_rc is None:
            return
        self._toggle_marker_at(*self._selected_rc)

    def remove_selected_marker(self) -> None:
        if self._selected_rc is not None and self._selected_rc in self._placed_markers:
            del self._placed_markers[self._selected_rc]
            self.markers_changed.emit(len(self._placed_markers))
            self._emit_selected_state()
            self.update()

    def _toggle_marker_at(self, r: int, c: int) -> None:
        if self._layout is None:
            return
        cell = self._layout.tile_grid[r][c]
        if cell.buildable_type == "NONE":
            return
        key = (r, c)
        if key not in self._placed_markers:
            self._placed_markers[key] = 0
        elif self._placed_markers[key] < 3:
            self._placed_markers[key] += 1
        else:
            del self._placed_markers[key]
        self.markers_changed.emit(len(self._placed_markers))
        self._emit_selected_state()
        self.update()

    def _hit_test(self, pos: QPointF) -> tuple[int, int] | None:
        """Exact reverse painter-order 3D top-face polygon hit test."""
        for r, c, poly in reversed(self._hit_polys):
            if poly.containsPoint(pos, Qt.OddEvenFill):
                return (r, c)
        return None

    def _emit_selected_state(self) -> None:
        if self._layout is None or self._selected_rc is None:
            self.tile_selected.emit(None, 0, -1)
            return
        r, c = self._selected_rc
        cell = self._layout.tile_grid[r][c]
        hits = sum(1 for rt in self._layout.routes_preview if route_passes_cell(rt, c, r))
        mdir = self._placed_markers.get((r, c), -1)
        self.tile_selected.emit(cell, hits, mdir)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        if self._layout is None or not self._layout.tile_grid:
            painter.fillRect(self.rect(), QColor("#0f141b"))
            painter.setPen(QColor("#64748b"))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "스테이지를 선택하면 3D 경사 인터랙티브 타일 맵이 렌더링됩니다.",
            )
            painter.end()
            return

        self._hit_polys = paint_stage_map(
            painter,
            QRectF(self.rect()),
            self._layout,
            pitch_deg=self._pitch_deg,
            zoom=self._zoom,
            pan=self._pan,
            show_routes=self._show_routes,
            show_coords=self._show_coords,
            hover_rc=self._hover_rc,
            selected_rc=self._selected_rc,
            placed_markers=self._placed_markers,
            is_thumbnail=False,
        )
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = QPointF(event.pos())
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and bool(event.modifiers() & Qt.ShiftModifier)
        ):
            self._panning = True
            self._pan_last = pos
            self.setCursor(Qt.ClosedHandCursor)
            return

        rc = self._hit_test(pos)
        if event.button() == Qt.LeftButton:
            self._selected_rc = rc
            self._emit_selected_state()
            self.update()
        elif event.button() == Qt.RightButton and rc is not None:
            self._selected_rc = rc
            self._toggle_marker_at(rc[0], rc[1])

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = QPointF(event.pos())
        if self._panning:
            delta = pos - self._pan_last
            self._pan += delta
            self._pan_last = pos
            self.update()
            return

        rc = self._hit_test(pos)
        if rc != self._hover_rc:
            self._hover_rc = rc
            if rc is not None and self._layout is not None:
                r, c = rc
                cell = self._layout.tile_grid[r][c]
                rows = len(self._layout.tile_grid)
                unity_row = (rows - 1) - r
                title, _ = describe_tile(cell, self._tile_info)
                b_kr = BUILDABLE_KR.get(cell.buildable_type, cell.buildable_type)
                hits = sum(1 for rt in self._layout.routes_preview if route_passes_cell(rt, c, r))
                route_txt = f" · 통과 경로 {hits}개" if hits > 0 else ""
                self.tile_hovered.emit(
                    f"좌표 ({c}, {unity_row})  |  {title} [{cell.tile_key}]  |  {b_kr}{route_txt}"
                    "  |  좌클릭: 선택 · 우클릭: 배치 마커/회전 · 휠: 확대/축소"
                )
            else:
                self.tile_hovered.emit(
                    "타일을 좌클릭해 상세 정보·통과 경로를 확인하거나, 배치 가능 타일을 우클릭해 방향 마커를 놓으세요."
                )
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._panning:
            self._panning = False
            self.setCursor(Qt.PointingHandCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and self._hit_test(QPointF(event.pos())) is None:
            self.reset_view()
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.12 if delta > 0 else (1.0 / 1.12)
        self.set_zoom(self._zoom * factor)
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        if self._hover_rc is not None:
            self._hover_rc = None
            self.tile_hovered.emit(
                "타일을 좌클릭해 상세 정보·통과 경로를 확인하거나, 배치 가능 타일을 우클릭해 방향 마커를 놓으세요."
            )
            self.update()
