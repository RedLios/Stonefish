"""Procedural 3D perspective Arknights tactical map renderer and interactive tile canvas.

Projects every `level_*.json` tile grid through a calibrated Arknights-style tilted
battle camera (~60 deg pitch, perspective trapezoid foreshortening, true 3D highland
prisms, recessed 3D pits, glowing 3D red/blue wireframe spawn/defense cubes, and
floating aerial routes) so the map looks like the real game while every tile stays
100% interactive (exact 3D polygon hit-testing, hover, route highlight, placement markers).
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import Callable, Mapping

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt5.QtWidgets import QWidget

from src.core.geometry import DIR_VECTORS, route_passes_cell  # noqa: F401  (re-exported)
from src.sim.stage import (
    BUFF_TILE_KEYS,
    HAZARD_TILE_KEYS,
    StageEnemyEntry,
    StageMapLayout,
    StagePredefinedDevice,
    StageProfile,
    StageRoutePreview,
    StageTileCell,
)
from src.core.unit_icons import UnitIconCache, get_default_unit_icon_cache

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
LOADOUT_MIME_TYPE = "application/x-stonefish-loadout"

DEFAULT_PITCH_DEG = 60.0  # Calibrated from official Arknights battle map perspective (e.g. 7-18)
TOPDOWN_PITCH_DEG = 89.5

WATER_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_deepwater", "tile_deepsea", "tile_shallowwater", "tile_water", "tile_puddle"}
)

START_CUBE_KEYS: frozenset[str] = frozenset(
    {"tile_start", "tile_ftstart", "tile_start_cooperate", "tile_act6fun_start", "tile_mpprts_enemy_born"}
)
END_CUBE_KEYS: frozenset[str] = frozenset(
    {"tile_end", "tile_end_cooperate", "tile_act6fun_end"}
)
GREEN_CUBE_KEYS: frozenset[str] = frozenset({"tile_green"})

ICE_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_icef", "tile_icestr", "tile_icetur_lb", "tile_icetur_lt", "tile_icetur_rb", "tile_icetur_rt"}
)
FENCE_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_fence", "tile_fence_bound", "tile_wooden_wall"}
)
TOXIC_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_toxic", "tile_toxichill", "tile_toxicroad", "tile_toxicwall", "tile_pollution_road", "tile_pollution_roadf"}
)
LAVA_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_volcano", "tile_volcano_emp", "tile_volcano_strife", "tile_volspread", "tile_steam"}
)
CORROSION_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_corrosion", "tile_corrosion_2", "tile_defbreak"}
)
REED_TILE_KEYS: frozenset[str] = frozenset({"tile_reed", "tile_reedf", "tile_reedw"})
YINYANG_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_yinyang_road", "tile_yinyang_wall", "tile_yinyang_switch"}
)
CREEP_TILE_KEYS: frozenset[str] = frozenset({"tile_creep", "tile_creepf"})
ROPE_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_merope", "tile_rarope", "tile_sandrope", "tile_sandrope_2"}
)


def _water_depth(tile_key: str) -> float:
    """Return recessed surface height (< 0) for water tiles."""
    if tile_key in ("tile_deepwater", "tile_deepsea"):
        return -0.22
    if tile_key in ("tile_shallowwater", "tile_water", "tile_puddle"):
        return -0.12
    return 0.0

ENEMY_DMG_KR: dict[str, str] = {
    "PHYSIC": "물리",
    "MAGIC": "마법",
    "HEAL": "치유",
    "NO_DAMAGE": "비공격",
}

ENEMY_LEVEL_KR: dict[str, str] = {
    "BOSS": "보스",
    "ELITE": "정예",
    "NORMAL": "일반",
}


def format_enemy_detail_html(ent: StageEnemyEntry) -> str:
    """Format an enemy's official handbook stats, immunities, abilities, and lore as rich HTML."""
    esc = html.escape
    lvl_kr = ENEMY_LEVEL_KR.get(ent.level_type, ent.level_type)
    accent = "#fb7185" if ent.level_type == "BOSS" else ("#fbbf24" if ent.level_type == "ELITE" else "#7dd3fc")
    motion_kr = "비행" if ent.motion == "FLY" else "지상"
    apply_kr = {"MELEE": "근거리", "RANGED": "원거리", "ALL": "근·원거리", "NONE": "비공격"}.get(
        ent.apply_way, ent.apply_way
    )
    dmg_list = [ENEMY_DMG_KR.get(d, d) for d in ent.damage_types]
    if ent.deals_true_damage and "트루" not in dmg_list:
        dmg_list.append("트루")
    if ent.deals_elemental and "원소손상" not in dmg_list:
        dmg_list.append("원소손상")
    dmg_txt = "/".join(dmg_list) if dmg_list else ("마법" if ent.deals_arts else "물리")
    race_txt = f" · {'/'.join(ent.races)}" if ent.races else ""

    parts: list[str] = [
        f"<div style='font-size:13px;font-weight:700;color:{accent};'>"
        f"[{esc(lvl_kr)}] {esc(ent.name)} "
        f"<span style='color:#94a3b8;font-size:11px;font-weight:400;'>"
        f"({esc(ent.enemy_id)} · ×{ent.count}{esc(race_txt)})</span></div>",
        f"<div style='color:#cbd5e1;font-size:11px;margin-top:3px;'>"
        f"<b>HP</b> {ent.max_hp:,.0f} · <b>ATK</b> {ent.atk:,.0f} ({esc(dmg_txt)}) · "
        f"<b>DEF</b> {ent.defense:,.0f} · <b>RES</b> {ent.magic_resistance:.0f}</div>",
        f"<div style='color:#94a3b8;font-size:11px;margin-top:1px;'>"
        f"{esc(motion_kr)}/{esc(apply_kr)} · 공속 {ent.base_attack_time:g}s · "
        f"이속 {ent.move_speed:g} · 무게 {ent.mass_level} · "
        f"사거리 {ent.range_radius:g} · 목표HP -{ent.life_point_reduce}</div>",
    ]

    # Tactical gimmick + immunity badges
    badges: list[str] = []
    for tag in ent.gimmick_tags:
        bg = "#14532d" if tag == "침묵가능" else ("#7f1d1d" if tag in ("트루딜", "부활/2페이즈") else "#1e293b")
        fg = "#86efac" if tag == "침묵가능" else ("#fca5a5" if tag in ("트루딜", "부활/2페이즈") else "#7dd3fc")
        badges.append(
            f"<span style='background:{bg};color:{fg};border:1px solid #334155;"
            f"border-radius:3px;padding:1px 5px;font-size:10px;margin-right:3px;'>{esc(tag)}</span>"
        )
    imm_list = [
        lbl
        for cond, lbl in (
            (ent.stun_immune, "기절면역"),
            (ent.frozen_immune, "빙결면역"),
            (ent.sleep_immune, "수면면역"),
            (ent.silence_immune, "침묵면역"),
            (ent.levitate_immune, "부양면역"),
        )
        if cond
    ]
    for lbl in imm_list:
        badges.append(
            f"<span style='background:#292524;color:#fdba74;border:1px solid #57534e;"
            f"border-radius:3px;padding:1px 5px;font-size:10px;margin-right:3px;'>{esc(lbl)}</span>"
        )
    if badges:
        parts.append(f"<div style='margin-top:5px;line-height:1.7;'>{''.join(badges)}</div>")

    # Concrete simulated enemy parameters extracted from enemy_database.json
    sim_notes: list[str] = []
    if ent.phase1_def_bonus > 0.0 or ent.phase1_res_bonus > 0.0:
        sim_notes.append(f"1P 강화(DEF+{int(ent.phase1_def_bonus*100)}%/RES+{int(ent.phase1_res_bonus*100)}%)")
    if ent.halfhp_def_bonus > 0.0 or ent.halfhp_res_bonus > 0.0:
        sim_notes.append(f"HP50%이하(DEF+{int(ent.halfhp_def_bonus*100)}%/RES+{int(ent.halfhp_res_bonus*100)}%)")
    if ent.ep_damage_ratio > 0.0 and ent.elemental_type:
        sim_notes.append(f"{ent.elemental_type} {int(ent.ep_damage_ratio*100)}%")
    if ent.cold_duration > 0.0:
        sim_notes.append(f"냉기 {ent.cold_duration:g}s")
    if ent.freeze_on_death_sec > 0.0:
        sim_notes.append(f"사망냉기 {ent.freeze_on_death_sec:g}s")
    if ent.skill_aspd_debuff < 0.0:
        sim_notes.append(f"공속{ent.skill_aspd_debuff:g}")
    if ent.enemy_shield_stacks > 0:
        sim_notes.append(f"피격실드 ×{ent.enemy_shield_stacks}")
    if ent.reflect_damage_scale > 0.0:
        sim_notes.append(f"반사 {int(ent.reflect_damage_scale*100)}%")
    if ent.is_enemy_healer:
        sim_notes.append(f"적치유 ×{ent.heal_scale:g}")
    if ent.power_skill_atk_scale > 0.0:
        sim_notes.append(f"강공격 ×{ent.power_skill_atk_scale:g}/{ent.power_skill_cooldown:g}s")
    if ent.dot_skill_dps > 0.0:
        sim_notes.append(f"화상DoT {ent.dot_skill_dps:g}/s")
    if ent.bind_duration > 0.0:
        sim_notes.append(f"속박 {ent.bind_duration:g}s")
    if ent.def_down_flat > 0.0:
        sim_notes.append(f"영구방깎 -{ent.def_down_flat:g}")
    if ent.summon_enemy_id:
        sim_notes.append(f"소환 ×{ent.summon_count}/{ent.summon_cooldown:g}s")
    if sim_notes:
        parts.append(
            f"<div style='color:#a7f3d0;font-size:10px;margin-top:4px;'>"
            f"⚙ 시뮬 반영: {esc(' · '.join(sim_notes))}</div>"
        )

    # Official structured abilityList
    if ent.abilities:
        parts.append("<div style='color:#38bdf8;font-weight:700;font-size:11px;margin-top:6px;'>특수 기믹 / 능력</div>")
        for ab in ent.abilities:
            if ab.text_format == "TITLE":
                parts.append(
                    f"<div style='color:#f8fafc;font-weight:700;font-size:11px;margin-top:4px;'>"
                    f"▸ {esc(ab.text)}</div>"
                )
            elif ab.text_format == "SILENCE":
                parts.append(
                    f"<div style='color:#a7f3d0;font-size:11px;margin-top:2px;'>"
                    f"• <b style='color:#34d399;'>[침묵 가능]</b> {esc(ab.text)}</div>"
                )
            else:
                parts.append(
                    f"<div style='color:#e2e8f0;font-size:11px;margin-top:2px;'>• {esc(ab.text)}</div>"
                )
    else:
        parts.append("<div style='color:#64748b;font-size:11px;margin-top:5px;'>등록된 특수 기믹 없음</div>")

    if ent.description:
        parts.append(
            f"<div style='color:#94a3b8;font-size:11px;margin-top:6px;border-top:1px solid #243041;padding-top:5px;'>"
            f"{esc(ent.description)}</div>"
        )
    return "".join(parts)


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
    """Return 3D top-face elevation `z` in tile units (`< 0` for recessed water/quicksand)."""
    tk = cell.tile_key
    if tk in WATER_TILE_KEYS:
        return _water_depth(tk)
    if tk == "tile_quicksand":
        return -0.10
    if tk in ("tile_hole", "tile_empty"):
        return 0.0
    if tk in ("tile_balloon", "tile_balloon_fbd"):
        return 0.44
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
    """Return `(top_light, top_dark, front_wall, side_wall)` calibrated to official Arknights maps."""
    tk = cell.tile_key
    if tk in START_CUBE_KEYS:
        return QColor("#633336"), QColor("#4d2528"), QColor("#36191b"), QColor("#452023")
    if tk == "tile_flystart":
        return QColor("#662d4b"), QColor("#4e2038"), QColor("#361527"), QColor("#451b32")
    if tk in END_CUBE_KEYS:
        return QColor("#29456b"), QColor("#1f3554"), QColor("#15253b"), QColor("#1b2f4a")
    if tk in GREEN_CUBE_KEYS:
        return QColor("#1f5a44"), QColor("#164332"), QColor("#0d2c20"), QColor("#12382a")
    if tk == "tile_hole":
        return QColor("#0d1118"), QColor("#070a0f"), QColor("#1a212c"), QColor("#242d3b")

    # Reference-calibrated special surfaces
    if tk == "tile_grass":
        # Lush bright olive-yellow-green grass tufts (ref: 3-1)
        return QColor("#aebf4c"), QColor("#869c35"), QColor("#4f5e1e"), QColor("#697d29")
    if tk in REED_TILE_KEYS:
        # Golden-tan dried reed stalks (ref: FC-5)
        return QColor("#baa97a"), QColor("#918056"), QColor("#574c32"), QColor("#736544")
    if tk in ("tile_ftplant_road", "tile_ftplant_roadf", "tile_ftplant_wall"):
        return QColor("#64824c"), QColor("#496336"), QColor("#2e4021"), QColor("#3c522c")
    if tk in ICE_TILE_KEYS:
        # Glossy glacier ice (ref: BI-5)
        return QColor("#8be0f7"), QColor("#4cb8dc"), QColor("#246a87"), QColor("#348cad")
    if tk == "tile_mire":
        # Dark muddy bog (ref: FC-5)
        return QColor("#54493b"), QColor("#3b3329"), QColor("#26201a"), QColor("#302921")
    if tk == "tile_quicksand":
        # Swirling sunken salt-desert sand
        return QColor("#c4a162"), QColor("#99783f"), QColor("#614b26"), QColor("#7d6132")
    if tk == "tile_woodrd":
        # Warm timber plank bridge over pit (ref: HE-5)
        return QColor("#8c613b"), QColor("#6b4728"), QColor("#3d2715"), QColor("#54361d")
    if tk in FENCE_TILE_KEYS:
        # Concrete deck with raised guardrail (ref: 2-7, SN-5, CW-5)
        return QColor("#626970"), QColor("#50565d"), QColor("#31363c"), QColor("#41474e")
    if tk in ("tile_telin", "tile_telout"):
        # Dark recessed passage entrance/exit (ref: JT8-2, BI-5)
        return QColor("#303845"), QColor("#202630"), QColor("#14181f"), QColor("#1c222b")
    if tk in LAVA_TILE_KEYS:
        # Industrial thermal vent / magma grate (ref: JT8-2)
        return QColor("#4c3a34"), QColor("#362824"), QColor("#241916"), QColor("#2e211d")
    if tk in YINYANG_TILE_KEYS:
        # Pale ink-marble courtyard stone (ref: WR-5)
        return QColor("#cfd5dd"), QColor("#b3bac4"), QColor("#5e6670"), QColor("#7c8591")
    if tk in ("tile_passable_wall", "tile_passable_wall_forbidden", "tile_stairs"):
        # Warm ochre-trimmed elevated walkway / ramp (ref: WB-5)
        return QColor("#91877b"), QColor("#736a60"), QColor("#453f39"), QColor("#5c544c")
    if tk in CREEP_TILE_KEYS:
        # Bioluminescent dark marine Nethersea Brand (ref: SN-5)
        return QColor("#315066"), QColor("#20384a"), QColor("#142430"), QColor("#1b2f3f")
    if tk in ("tile_sleep_road", "tile_sleep_wall"):
        return QColor("#675a91"), QColor("#4c416e"), QColor("#2f2847"), QColor("#3e355c")
    if tk in ("tile_balloon", "tile_balloon_fbd"):
        return QColor("#a6c9eb"), QColor("#7ca6d1"), QColor("#3f6387"), QColor("#5881ab")
    if tk in ("tile_ristar_road", "tile_ristar_road_forbidden"):
        return QColor("#767d85"), QColor("#616870"), QColor("#3a3f45"), QColor("#4d535b")

    # Tiles that keep natural concrete road / silver highland base so their glowing rune/vein pops
    # (ref: CE-5 healing, 3-8 defup, 2-9 gazebo, JT8-2 infection, 14-4 toxic, CW-5 grvtybtn)
    if cell.buildable_type == "ALL":
        # Neutral slate-concrete with subtle cool cyan undertone (ref: CE-5)
        return QColor("#7c8c90"), QColor("#69787d"), QColor("#3c464a"), QColor("#4f5b60")

    if cell.buildable_type == "RANGED":
        return QColor("#c2c7ce"), QColor("#a5acb5"), QColor("#454c54"), QColor("#69717a")

    if cell.buildable_type == "MELEE":
        return QColor("#7a8185"), QColor("#6a7175"), QColor("#3e4449"), QColor("#50575d")

    if tk == "tile_floor":
        return QColor("#5e656a"), QColor("#52585d"), QColor("#34393e"), QColor("#444a50")
    if tk == "tile_forbidden" or tk == "tile_empty":
        if is_border:
            return QColor("#2d3238"), QColor("#23282e"), QColor("#14171c"), QColor("#1c2026")
        return QColor("#484e56"), QColor("#363b42"), QColor("#1e2228"), QColor("#2c3139")
    if cell.height_type == "HIGHLAND":
        return QColor("#585f68"), QColor("#474d55"), QColor("#262b32"), QColor("#383e46")
    return QColor("#535a60"), QColor("#474d53"), QColor("#2d3237"), QColor("#3b4147")


def _prism_silhouette_polygons(
    cam: MapCamera3D,
    col: int,
    row: int,
    z_top: float,
) -> list[QPolygonF]:
    """Return the visible 2D screen-space polygons of an elevated 3D tile prism."""
    polys: list[QPolygonF] = [cam.tile_quad(col, row, z_top)]
    if z_top <= 1e-4 or cam.pitch_deg >= 89.0:
        return polys
    center_x = col + 0.5 - cam.cols / 2.0
    if center_x > 0.05:
        polys.append(
            QPolygonF(
                [
                    cam.tile_pt(col, row, z_top),
                    cam.tile_pt(col, row + 1.0, z_top),
                    cam.tile_pt(col, row + 1.0, 0.0),
                    cam.tile_pt(col, row, 0.0),
                ]
            )
        )
    if center_x < -0.05:
        polys.append(
            QPolygonF(
                [
                    cam.tile_pt(col + 1.0, row, z_top),
                    cam.tile_pt(col + 1.0, row + 1.0, z_top),
                    cam.tile_pt(col + 1.0, row + 1.0, 0.0),
                    cam.tile_pt(col + 1.0, row, 0.0),
                ]
            )
        )
    polys.append(
        QPolygonF(
            [
                cam.tile_pt(col, row + 1.0, z_top),
                cam.tile_pt(col + 1.0, row + 1.0, z_top),
                cam.tile_pt(col + 1.0, row + 1.0, 0.0),
                cam.tile_pt(col, row + 1.0, 0.0),
            ]
        )
    )
    return polys


def _build_occluder_path(
    cam: MapCamera3D,
    target_rc: tuple[int, int],
    target_z: float,
    rows: int,
    col_order: list[int],
    elev_cache: Mapping[tuple[int, int], float],
) -> QPainterPath:
    """Build exact screen-space union path of all elevated highland prisms that draw
    strictly in front of `target_rc` in 3D depth order."""
    tr, tc = target_rc
    col_rank = {c: i for i, c in enumerate(col_order)}
    t_rank = col_rank.get(tc, 0)

    path = QPainterPath()
    path.setFillRule(Qt.WindingFill)
    for r in range(tr, rows):
        for c in col_order:
            z = elev_cache.get((r, c), 0.0)
            if z <= 0.01:
                continue
            if r == tr and c == tc:
                continue
            # A ground tile (target_z <= 0.01) is drawn in Pass 1 before ALL Pass-4 prisms;
            # an elevated tile is occluded only by Pass-4 prisms drawn strictly after it.
            if target_z > 0.01:
                if r == tr and col_rank[c] <= t_rank:
                    continue
            for poly in _prism_silhouette_polygons(cam, c, r, z):
                path.addPolygon(poly)
    return path


def _draw_tile_highlight(
    painter: QPainter,
    cam: MapCamera3D,
    rc: tuple[int, int],
    z: float,
    *,
    is_selected: bool,
    occluded_style: bool = False,
) -> None:
    """Draw hover or selection highlight polygon (normal visible or occluded X-ray dashed)."""
    r, c = rc
    inset = 0.015 if is_selected else 0.02
    poly = cam.tile_quad(c, r, z + (0.02 if is_selected else 0.015), inset=inset)
    if occluded_style:
        fill_alpha = 24 if is_selected else 16
        pen_alpha = 145 if is_selected else 115
        pen_color = QColor(56, 189, 248, pen_alpha) if is_selected else QColor(125, 211, 252, pen_alpha)
        pen = QPen(pen_color, 1.7 if is_selected else 1.35, Qt.DashLine)
        pen.setDashPattern([4.0, 3.0])
        painter.setBrush(QColor(56, 189, 248, fill_alpha))
        painter.setPen(pen)
        painter.drawPolygon(poly)
    else:
        painter.setBrush(QColor(56, 189, 248, 62 if is_selected else 45))
        painter.setPen(QPen(QColor("#38bdf8" if is_selected else "#7dd3fc"), 2.8 if is_selected else 2.0))
        painter.drawPolygon(poly)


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


def _draw_3d_water(
    painter: QPainter,
    cam: MapCamera3D,
    grid: list[list[StageTileCell]],
    col: int,
    row: int,
    cell: StageTileCell,
    *,
    is_thumbnail: bool = False,
) -> QPolygonF:
    """Render a slightly recessed 3D water basin (`tile_deepwater`, `tile_deepsea`, etc.)
    with neighbor-aware shoreline embankment walls, underwater shadow, and specular ripples.
    """
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    tk = cell.tile_key
    z_w = _water_depth(tk)
    rim = cam.tile_quad(col, row, 0.0)
    water_poly = cam.tile_quad(col, row, z_w)

    def _is_water(rr: int, cc: int) -> bool:
        if 0 <= rr < rows and 0 <= cc < cols:
            return grid[rr][cc].tile_key in WATER_TILE_KEYS
        return False

    has_north_bank = not _is_water(row - 1, col)
    has_south_bank = not _is_water(row + 1, col)
    has_west_bank = not _is_water(row, col - 1)
    has_east_bank = not _is_water(row, col + 1)

    # Palette per water type (calibrated to DH-1 / DH-9 tropical cyan-teal water)
    if tk == "tile_deepsea":
        c_top, c_bot = QColor("#1f748d"), QColor("#10445a")
        c_ripple = QColor(165, 243, 252, 105)
        c_foam = QColor(224, 247, 255, 165)
    elif tk == "tile_deepwater":
        c_top, c_bot = QColor("#2589a1"), QColor("#12556e")
        c_ripple = QColor(207, 250, 254, 120)
        c_foam = QColor(240, 252, 255, 185)
    else:
        # Shallow / clean water / puddle (lighter turquoise)
        c_top, c_bot = QColor("#2da4ba"), QColor("#186c82")
        c_ripple = QColor(224, 242, 254, 130)
        c_foam = QColor(240, 249, 255, 190)

    painter.save()
    clip = QPainterPath()
    clip.addPolygon(rim)
    painter.setClipPath(clip)

    # 1) Recessed water surface fill (covers full clipped tile down at z_w)
    if is_thumbnail:
        painter.setBrush(c_top)
    else:
        wgrad = QLinearGradient(rim[0], rim[2])
        wgrad.setColorAt(0.0, c_top)
        wgrad.setColorAt(1.0, c_bot)
        painter.setBrush(QBrush(wgrad))
    painter.setPen(Qt.NoPen)
    painter.drawPolygon(rim)

    # Subtle ambient underwater depth tint along north shoreline
    if has_north_bank:
        shadow_strip = QPolygonF(
            [
                cam.tile_pt(col, row, z_w),
                cam.tile_pt(col + 1.0, row, z_w),
                cam.tile_pt(col + 1.0, row + 0.24, z_w),
                cam.tile_pt(col, row + 0.24, z_w),
            ]
        )
        painter.setBrush(QColor(4, 18, 32, 72))
        painter.drawPolygon(shadow_strip)

    # 2) Neighbor-aware recessed shoreline embankment walls (z=0.0 down to z_w)
    if cam.pitch_deg < 89.0:
        center_x = col + 0.5 - cam.cols / 2.0

        # North embankment wall (always visible facing the tilted camera!)
        if has_north_bank:
            north_wall = QPolygonF(
                [
                    cam.tile_pt(col, row, 0.0),
                    cam.tile_pt(col + 1.0, row, 0.0),
                    cam.tile_pt(col + 1.0, row, z_w),
                    cam.tile_pt(col, row, z_w),
                ]
            )
            painter.setBrush(QColor("#3c4652"))
            painter.setPen(QPen(QColor("#1c232b"), 0.8))
            painter.drawPolygon(north_wall)
            # Wet waterline darker band + subtle pale foam line along base of north wall
            painter.setPen(QPen(c_foam, 1.0 if is_thumbnail else 1.6))
            painter.drawLine(
                cam.tile_pt(col + 0.02, row + 0.02, z_w),
                cam.tile_pt(col + 0.98, row + 0.02, z_w),
            )

        # West inner embankment wall (visible on left half of viewport)
        if has_west_bank and center_x < 0.05:
            west_wall = QPolygonF(
                [
                    cam.tile_pt(col, row, 0.0),
                    cam.tile_pt(col, row + 1.0, 0.0),
                    cam.tile_pt(col, row + 1.0, z_w),
                    cam.tile_pt(col, row, z_w),
                ]
            )
            painter.setBrush(QColor("#2c343f"))
            painter.setPen(QPen(QColor("#181e26"), 0.7))
            painter.drawPolygon(west_wall)
            painter.setPen(QPen(c_foam, 0.9 if is_thumbnail else 1.3))
            painter.drawLine(
                cam.tile_pt(col + 0.02, row + 0.02, z_w),
                cam.tile_pt(col + 0.02, row + 0.98, z_w),
            )

        # East inner embankment wall (visible on right half of viewport)
        if has_east_bank and center_x > -0.05:
            east_wall = QPolygonF(
                [
                    cam.tile_pt(col + 1.0, row, 0.0),
                    cam.tile_pt(col + 1.0, row + 1.0, 0.0),
                    cam.tile_pt(col + 1.0, row + 1.0, z_w),
                    cam.tile_pt(col + 1.0, row, z_w),
                ]
            )
            painter.setBrush(QColor("#2c343f"))
            painter.setPen(QPen(QColor("#181e26"), 0.7))
            painter.drawPolygon(east_wall)
            painter.setPen(QPen(c_foam, 0.9 if is_thumbnail else 1.3))
            painter.drawLine(
                cam.tile_pt(col + 0.98, row + 0.02, z_w),
                cam.tile_pt(col + 0.98, row + 0.98, z_w),
            )

    # 3) Organic 3D water ripples projected onto the recessed surface z_w
    phase = (row * 3 + col * 5) % 3
    ripple_y1 = 0.34 + phase * 0.05
    ripple_y2 = 0.66 + ((phase + 1) % 3) * 0.04
    painter.setPen(QPen(c_ripple, 0.8 if is_thumbnail else 1.35, Qt.SolidLine, Qt.RoundCap))
    painter.drawLine(
        cam.tile_pt(col + 0.16, row + ripple_y1, z_w + 0.004),
        cam.tile_pt(col + 0.54, row + ripple_y1, z_w + 0.004),
    )
    painter.drawLine(
        cam.tile_pt(col + 0.44, row + ripple_y2, z_w + 0.004),
        cam.tile_pt(col + 0.84, row + ripple_y2, z_w + 0.004),
    )
    if not is_thumbnail:
        painter.setPen(QPen(QColor(224, 242, 254, 70), 1.0, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(
            cam.tile_pt(col + 0.62, row + ripple_y1 + 0.12, z_w + 0.004),
            cam.tile_pt(col + 0.82, row + ripple_y1 + 0.12, z_w + 0.004),
        )

    # 4) Seamless subtle tile grid seam ONLY on internal water-to-water edges
    seam_pen = QPen(QColor(125, 211, 252, 42 if not is_thumbnail else 28), 0.7)
    painter.setPen(seam_pen)
    if not has_north_bank:
        painter.drawLine(rim[0], rim[1])
    if not has_west_bank:
        painter.drawLine(rim[3], rim[0])

    # Subtle deployable brackets if this water tile allows deployment (e.g. shallow water / special)
    if not is_thumbnail and cell.buildable_type != "NONE" and cam.approx_cell_px >= 28.0:
        painter.setPen(QPen(QColor(224, 242, 254, 110), 1.0))
        m, s = 0.16, 0.15
        for (ax, ay, bx, by, cx_, cy_) in (
            (m, m, m + s, m, m, m + s),
            (1 - m, m, 1 - m - s, m, 1 - m, m + s),
            (m, 1 - m, m + s, 1 - m, m, 1 - m - s),
            (1 - m, 1 - m, 1 - m - s, 1 - m, 1 - m, 1 - m - s),
        ):
            p0 = cam.tile_pt(col + ax, row + ay, z_w + 0.005)
            painter.drawLine(p0, cam.tile_pt(col + bx, row + by, z_w + 0.005))
            painter.drawLine(p0, cam.tile_pt(col + cx_, row + cy_, z_w + 0.005))

    painter.restore()

    # Crisp shoreline curb border along any edge bordering land
    curb_pen = QPen(QColor("#1e293b"), 1.0 if is_thumbnail else 1.5)
    painter.setPen(curb_pen)
    if has_north_bank:
        painter.drawLine(rim[0], rim[1])
    if has_east_bank:
        painter.drawLine(rim[1], rim[2])
    if has_south_bank:
        painter.drawLine(rim[2], rim[3])
    if has_west_bank:
        painter.drawLine(rim[3], rim[0])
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


_NON_TILE_NPC_TRAP_TOKENS: tuple[str, ...] = (
    "npcsld",
    "bgarm",
    "npc_",
    "civ",
    "hostage",
)

_FLAT_GIMMICK_KINDS = frozenset({"BRIDGE", "MINE"})


def classify_tile_gimmick_device(device_id: str) -> str | None:
    """Classify a `predefines.tokenInsts` device into a tile-like 3D graphic archetype.

    Returns `None` for mobile/NPC combat units (e.g. Shieldguards, Power Armors) that
    are not stationary tile structures.
    """
    k = (device_id or "").lower()
    if not k:
        return None
    if any(tok in k for tok in _NON_TILE_NPC_TRAP_TOKENS):
        return None
    if any(tok in k for tok in ("duelwal", "dyffgd", "dyffdd", "duelcdt", "mufrwl", "mpweak", "bridge", "plat")):
        return "BRIDGE"
    if any(tok in k for tok in ("mine", "bomb", "outset", "rift")):
        return "MINE"
    if any(tok in k for tok in ("frost", "blizzard", "smtree", "ice")):
        return "FROST"
    if any(tok in k for tok in ("tower", "giatow", "giacan")):
        return "GRAMOPHONE"
    if any(tok in k for tok in ("ballis", "gunctrl", "lrlgun", "emp", "electric", "cannon")):
        return "TURRET"
    if any(tok in k for tok in ("bonore", "dqore", "altar", "lrcage", "skztzs", "skzthx", "lhdoor")) or k.endswith("_ore") or "_ore_" in k:
        return "ALTAR"
    if any(tok in k for tok in ("crate", "roadblock", "mufrst", "hstone", "mound", "stone", "nomstn", "dupilr", "wall", "barricade")):
        return "OBSTACLE"
    if any(tok in k for tok in ("tree", "larva", "dhdcr", "mush", "plant")):
        return "FLORA"
    if any(tok in k for tok in ("fowstn", "spawnp", "pollut")):
        return "HAZARD"
    if any(tok in k for tok in ("farm", "neonlamp", "ctrl", "dhtl", "buftrp", "sensor", "condtr", "toolore", "lamp", "beacon")):
        return "TERMINAL"
    return "GENERIC"


def _index_tile_gimmick_devices(
    layout: StageMapLayout,
) -> tuple[
    dict[tuple[int, int], list[tuple[str, StagePredefinedDevice]]],
    dict[tuple[int, int], list[tuple[str, StagePredefinedDevice]]],
]:
    """Partition visible placed tile-like gimmick devices into `(flat_surface_map, tall_3d_map)`."""
    flat_map: dict[tuple[int, int], list[tuple[str, StagePredefinedDevice]]] = {}
    tall_map: dict[tuple[int, int], list[tuple[str, StagePredefinedDevice]]] = {}
    if not layout.devices:
        return flat_map, tall_map
    rows, cols = layout.rows, layout.cols
    for dev in layout.devices:
        if dev.hidden or dev.is_card:
            continue
        if not (0 <= dev.row < rows and 0 <= dev.col < cols):
            continue
        kind = classify_tile_gimmick_device(dev.device_id)
        if kind is None:
            continue
        target = flat_map if kind in _FLAT_GIMMICK_KINDS else tall_map
        target.setdefault((dev.row, dev.col), []).append((kind, dev))
    return flat_map, tall_map


def _draw_3d_mini_box(
    painter: QPainter,
    cam: MapCamera3D,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    top_c: QColor,
    front_c: QColor,
    side_c: QColor,
    border_c: QColor,
    *,
    is_thumbnail: bool = False,
) -> QPolygonF:
    """Draw an extruded 3D box inside a tile footprint and return its top-face QPolygonF."""
    top_poly = QPolygonF(
        [
            cam.tile_pt(x0, y0, z1),
            cam.tile_pt(x1, y0, z1),
            cam.tile_pt(x1, y1, z1),
            cam.tile_pt(x0, y1, z1),
        ]
    )
    pw = 0.7 if is_thumbnail else 1.1
    if cam.pitch_deg < 88.0 and (z1 - z0) > 0.01:
        b0, b1, b2, b3 = (
            cam.tile_pt(x0, y0, z0),
            cam.tile_pt(x1, y0, z0),
            cam.tile_pt(x1, y1, z0),
            cam.tile_pt(x0, y1, z0),
        )
        t0, t1, t2, t3 = top_poly[0], top_poly[1], top_poly[2], top_poly[3]
        painter.setPen(QPen(border_c, pw * 0.85))
        mid_x = (x0 + x1) * 0.5
        if mid_x > cam.cols * 0.5:
            painter.setBrush(side_c)
            painter.drawPolygon(QPolygonF([b0, b3, t3, t0]))
        else:
            painter.setBrush(side_c)
            painter.drawPolygon(QPolygonF([b1, b2, t2, t1]))
        painter.setBrush(front_c)
        painter.drawPolygon(QPolygonF([b3, b2, t2, t3]))

    painter.setBrush(top_c)
    painter.setPen(QPen(border_c, pw))
    painter.drawPolygon(top_poly)
    return top_poly


def _draw_tile_gimmick_device(
    painter: QPainter,
    cam: MapCamera3D,
    col: int,
    row: int,
    z: float,
    kind: str,
    dev: StagePredefinedDevice,
    *,
    is_thumbnail: bool = False,
) -> None:
    """Render one stationary tile-like gimmick device in tilted 2.5D/3D world space."""
    lw = 0.9 if is_thumbnail else 1.5
    h_scale = 1.0 if cam.pitch_deg < 85.0 else 0.18
    cx, cy = col + 0.50, row + 0.50
    did_low = dev.device_id.lower()

    if kind == "BRIDGE":
        is_steel = "mufrwl" in did_low or "mpweak" in did_low or "plat" in did_low
        deck_c = QColor("#475569") if is_steel else QColor("#92623a")
        rail_c = QColor("#38bdf8") if is_steel else QColor("#eab308")
        rib_c = QColor("#1e293b") if is_steel else QColor("#5c3a1e")
        deck = cam.tile_quad(col, row, z + 0.02, inset=0.05)
        painter.setBrush(deck_c)
        painter.setPen(QPen(rail_c, lw))
        painter.drawPolygon(deck)
        painter.setPen(QPen(rib_c, 0.8 if is_thumbnail else 1.2))
        for t in (0.24, 0.42, 0.60, 0.78):
            painter.drawLine(
                cam.tile_pt(col + 0.09, row + t, z + 0.025),
                cam.tile_pt(col + 0.91, row + t, z + 0.025),
            )
        return

    if kind == "MINE":
        is_rift = "rift" in did_low
        core_c = QColor("#c084fc") if is_rift else QColor("#f97316")
        ring_c = QColor("#a855f7") if is_rift else QColor("#ef4444")
        pad = cam.tile_quad(col, row, z + 0.015, inset=0.18)
        painter.setBrush(QColor("#1e293b"))
        painter.setPen(QPen(ring_c, lw))
        painter.drawPolygon(pad)
        dia = QPolygonF(
            [
                cam.tile_pt(cx, row + 0.28, z + 0.025),
                cam.tile_pt(col + 0.72, cy, z + 0.025),
                cam.tile_pt(cx, row + 0.72, z + 0.025),
                cam.tile_pt(col + 0.28, cy, z + 0.025),
            ]
        )
        painter.setBrush(core_c)
        painter.setPen(QPen(QColor("#fef08a"), 0.8 if is_thumbnail else 1.2))
        painter.drawPolygon(dia)
        return

    if kind == "ALTAR":
        is_friend = "friend" in did_low
        glow_c = QColor("#38bdf8") if is_friend else QColor("#f97316")
        core_c = QColor("#7dd3fc") if is_friend else QColor("#fb923c")
        edge_c = QColor("#0284c7") if is_friend else QColor("#dc2626")

        aura = cam.tile_quad(col, row, z + 0.012, inset=0.07)
        painter.setBrush(QColor(glow_c.red(), glow_c.green(), glow_c.blue(), 42))
        painter.setPen(QPen(QColor(glow_c.red(), glow_c.green(), glow_c.blue(), 190), lw))
        painter.drawPolygon(aura)

        pz = z + 0.20 * h_scale
        _draw_3d_mini_box(
            painter,
            cam,
            col + 0.18,
            row + 0.18,
            col + 0.82,
            row + 0.82,
            z + 0.01,
            pz,
            QColor("#3f3a44"),
            QColor("#27232c"),
            QColor("#1c1921"),
            edge_c,
            is_thumbnail=is_thumbnail,
        )

        apex = cam.tile_pt(cx, cy, pz + 0.56 * h_scale)
        p_n = cam.tile_pt(cx, row + 0.30, pz + 0.04 * h_scale)
        p_e = cam.tile_pt(col + 0.70, cy, pz + 0.04 * h_scale)
        p_s = cam.tile_pt(cx, row + 0.70, pz + 0.04 * h_scale)
        p_w = cam.tile_pt(col + 0.30, cy, pz + 0.04 * h_scale)

        painter.setPen(QPen(QColor("#fef3c7"), 0.7 if is_thumbnail else 1.1))
        painter.setBrush(edge_c)
        painter.drawPolygon(QPolygonF([apex, p_e, p_s]))
        painter.setBrush(glow_c)
        painter.drawPolygon(QPolygonF([apex, p_s, p_w]))
        painter.setBrush(core_c)
        painter.drawPolygon(QPolygonF([apex, p_w, p_n]))
        painter.drawPolygon(QPolygonF([apex, p_n, p_e]))
        return

    if kind == "FROST":
        aura = cam.tile_quad(col, row, z + 0.012, inset=0.08)
        painter.setBrush(QColor(56, 189, 248, 42))
        painter.setPen(QPen(QColor("#67e8f9"), lw))
        painter.drawPolygon(aura)

        pz = z + 0.14 * h_scale
        _draw_3d_mini_box(
            painter,
            cam,
            col + 0.22,
            row + 0.22,
            col + 0.78,
            row + 0.78,
            z + 0.01,
            pz,
            QColor("#bae6fd"),
            QColor("#38bdf8"),
            QColor("#0284c7"),
            QColor("#e0f2fe"),
            is_thumbnail=is_thumbnail,
        )
        apex = cam.tile_pt(cx, cy, pz + 0.50 * h_scale)
        p_e = cam.tile_pt(col + 0.68, cy, pz + 0.03 * h_scale)
        p_s = cam.tile_pt(cx, row + 0.68, pz + 0.03 * h_scale)
        p_w = cam.tile_pt(col + 0.32, cy, pz + 0.03 * h_scale)
        painter.setPen(QPen(QColor("#f0f9ff"), 0.7 if is_thumbnail else 1.1))
        painter.setBrush(QColor("#0ea5e9"))
        painter.drawPolygon(QPolygonF([apex, p_e, p_s]))
        painter.setBrush(QColor("#7dd3fc"))
        painter.drawPolygon(QPolygonF([apex, p_s, p_w]))
        return

    if kind == "GRAMOPHONE":
        aura = cam.tile_quad(col, row, z + 0.012, inset=0.08)
        painter.setBrush(QColor(234, 179, 8, 36))
        painter.setPen(QPen(QColor("#facc15"), lw))
        painter.drawPolygon(aura)

        pz = z + 0.28 * h_scale
        _draw_3d_mini_box(
            painter,
            cam,
            col + 0.20,
            row + 0.20,
            col + 0.80,
            row + 0.80,
            z + 0.01,
            pz,
            QColor("#78552b"),
            QColor("#52391b"),
            QColor("#3b2812"),
            QColor("#fbbf24"),
            is_thumbnail=is_thumbnail,
        )
        dish_c = cam.tile_pt(cx, cy, pz + 0.22 * h_scale)
        rad = max(3.2, cam.approx_cell_px * (0.20 if not is_thumbnail else 0.24))
        painter.setBrush(QColor("#f59e0b"))
        painter.setPen(QPen(QColor("#fef08a"), lw))
        painter.drawEllipse(dish_c, rad, rad * 0.82)
        painter.setBrush(QColor("#fef9c3"))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(dish_c, rad * 0.38, rad * 0.32)
        return

    if kind == "TURRET":
        pz = z + 0.34 * h_scale
        _draw_3d_mini_box(
            painter,
            cam,
            col + 0.16,
            row + 0.16,
            col + 0.84,
            row + 0.84,
            z + 0.01,
            pz,
            QColor("#475569"),
            QColor("#334155"),
            QColor("#1e293b"),
            QColor("#f59e0b"),
            is_thumbnail=is_thumbnail,
        )
        vx, vy = DIR_VECTORS[dev.direction % 4]
        tip = cam.tile_pt(cx + vx * 0.42, cy + vy * 0.42, pz + 0.06 * h_scale)
        left = cam.tile_pt(cx - vx * 0.14 - vy * 0.22, cy - vy * 0.14 + vx * 0.22, pz + 0.06 * h_scale)
        right = cam.tile_pt(cx - vx * 0.14 + vy * 0.22, cy - vy * 0.14 - vx * 0.22, pz + 0.06 * h_scale)
        painter.setBrush(QColor("#fbbf24"))
        painter.setPen(QPen(QColor("#dc2626"), 0.8 if is_thumbnail else 1.2))
        painter.drawPolygon(QPolygonF([tip, left, right]))
        return

    if kind == "OBSTACLE":
        is_stone = any(tok in did_low for tok in ("stone", "nomstn", "mound", "dupilr"))
        if is_stone:
            top_c, front_c, side_c, border_c = (
                QColor("#78716c"),
                QColor("#57534e"),
                QColor("#44403c"),
                QColor("#a8a29e"),
            )
        else:
            top_c, front_c, side_c, border_c = (
                QColor("#ca8a04"),
                QColor("#854d0e"),
                QColor("#5c3409"),
                QColor("#facc15"),
            )
        pz = z + 0.42 * h_scale
        _draw_3d_mini_box(
            painter,
            cam,
            col + 0.12,
            row + 0.12,
            col + 0.88,
            row + 0.88,
            z + 0.01,
            pz,
            top_c,
            front_c,
            side_c,
            border_c,
            is_thumbnail=is_thumbnail,
        )
        painter.setPen(QPen(QColor("#1c1917"), lw))
        painter.drawLine(cam.tile_pt(col + 0.22, row + 0.22, pz + 0.01), cam.tile_pt(col + 0.78, row + 0.78, pz + 0.01))
        painter.drawLine(cam.tile_pt(col + 0.78, row + 0.22, pz + 0.01), cam.tile_pt(col + 0.22, row + 0.78, pz + 0.01))
        return

    if kind == "FLORA":
        is_withered = "larva" in did_low
        cap_c = QColor("#7c3aed") if is_withered else QColor("#10b981")
        cap_hi = QColor("#c4b5fd") if is_withered else QColor("#6ee7b7")
        stem_z = z + 0.24 * h_scale
        _draw_3d_mini_box(
            painter,
            cam,
            col + 0.36,
            row + 0.36,
            col + 0.64,
            row + 0.64,
            z + 0.01,
            stem_z,
            QColor("#78552b"),
            QColor("#52391b"),
            QColor("#3b2812"),
            QColor("#291d0e"),
            is_thumbnail=is_thumbnail,
        )
        cap_c_pt = cam.tile_pt(cx, cy, stem_z + 0.20 * h_scale)
        rad = max(3.6, cam.approx_cell_px * (0.28 if not is_thumbnail else 0.31))
        painter.setBrush(cap_c)
        painter.setPen(QPen(cap_hi, lw))
        painter.drawEllipse(cap_c_pt, rad, rad * 0.74)
        return

    if kind == "HAZARD":
        aura = cam.tile_quad(col, row, z + 0.012, inset=0.07)
        painter.setBrush(QColor(168, 85, 247, 45))
        painter.setPen(QPen(QColor("#c084fc"), lw))
        painter.drawPolygon(aura)
        pz = z + 0.38 * h_scale
        _draw_3d_mini_box(
            painter,
            cam,
            col + 0.20,
            row + 0.20,
            col + 0.80,
            row + 0.80,
            z + 0.01,
            pz,
            QColor("#581c87"),
            QColor("#3b0764"),
            QColor("#2e1065"),
            QColor("#e879f9"),
            is_thumbnail=is_thumbnail,
        )
        pt = cam.tile_pt(cx, cy, pz + 0.08 * h_scale)
        rad = max(2.8, cam.approx_cell_px * 0.14)
        painter.setBrush(QColor("#f472b6"))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(pt, rad, rad * 0.85)
        return

    if kind == "TERMINAL":
        pz = z + 0.34 * h_scale
        _draw_3d_mini_box(
            painter,
            cam,
            col + 0.20,
            row + 0.20,
            col + 0.80,
            row + 0.80,
            z + 0.01,
            pz,
            QColor("#1e3a5f"),
            QColor("#172554"),
            QColor("#0f172a"),
            QColor("#38bdf8"),
            is_thumbnail=is_thumbnail,
        )
        core = cam.tile_quad(col, row, pz + 0.02, inset=0.32)
        painter.setBrush(QColor("#2dd4bf"))
        painter.setPen(QPen(QColor("#ccfbf1"), 0.7 if is_thumbnail else 1.1))
        painter.drawPolygon(core)
        return

    pz = z + 0.26 * h_scale
    _draw_3d_mini_box(
        painter,
        cam,
        col + 0.22,
        row + 0.22,
        col + 0.78,
        row + 0.78,
        z + 0.01,
        pz,
        QColor("#475569"),
        QColor("#334155"),
        QColor("#1e293b"),
        QColor("#94a3b8"),
        is_thumbnail=is_thumbnail,
    )
    pt = cam.tile_pt(cx, cy, pz + 0.05 * h_scale)
    rad = max(2.5, cam.approx_cell_px * 0.13)
    painter.setBrush(QColor("#fbbf24"))
    painter.setPen(Qt.NoPen)
    painter.drawEllipse(pt, rad, rad * 0.85)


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
    """Draw reference-calibrated 3D-projected surface markings directly on the tile top face."""
    tk = cell.tile_key
    lw = 1.0 if is_thumbnail else 1.6

    # Always add subtle concrete slab bevel on RANGED highland tiles FIRST (without returning!)
    if cell.buildable_type == "RANGED" and tk not in (
        "tile_grass",
        *REED_TILE_KEYS,
        *ICE_TILE_KEYS,
        *YINYANG_TILE_KEYS,
    ):
        inner = cam.tile_quad(col, row, z + 0.004, inset=0.09)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(235, 242, 250, 95 if not is_thumbnail else 65), 0.85))
        painter.drawPolygon(inner)
        painter.setPen(QPen(QColor(255, 255, 255, 100), 1.0 if not is_thumbnail else 0.7))
        painter.drawLine(cam.tile_pt(col + 0.03, row + 0.03, z), cam.tile_pt(col + 0.97, row + 0.03, z))

    # 1) Iconic Arknights yellow dashed frame on undeployable ground (`tile_floor`)
    if tk == "tile_floor":
        pen = QPen(QColor(217, 155, 38, 195), 0.9 if is_thumbnail else 1.5, Qt.DashLine)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(pen)
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.005, inset=0.10))
        return

    # 2) Chamfered dark bunker cap on interior non-deployable highland blocks
    if tk == "tile_forbidden" and not is_border and cell.height_type == "HIGHLAND":
        cap = cam.tile_quad(col, row, z + 0.08, inset=0.18)
        painter.setBrush(QColor("#525963"))
        painter.setPen(QPen(QColor("#23282f"), 0.8))
        painter.drawPolygon(cap)
        if not is_thumbnail:
            inner_cap = cam.tile_quad(col, row, z + 0.085, inset=0.28)
            painter.setBrush(QColor("#383e46"))
            painter.setPen(QPen(QColor("#252a30"), 0.8))
            painter.drawPolygon(inner_cap)
        return

    # 3) Healing Rune (ref: CE-5 — glowing bright cyan-emerald '+' on concrete tile)
    if tk == "tile_healing":
        c_glow = QColor("#2dd4bf")
        painter.setPen(QPen(QColor(45, 212, 191, 90), 3.6 if not is_thumbnail else 2.0, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(cam.tile_pt(col + 0.27, row + 0.50, z + 0.015), cam.tile_pt(col + 0.73, row + 0.50, z + 0.015))
        painter.drawLine(cam.tile_pt(col + 0.50, row + 0.27, z + 0.015), cam.tile_pt(col + 0.50, row + 0.73, z + 0.015))
        painter.setPen(QPen(c_glow.lighter(135), 1.8 if not is_thumbnail else 1.1, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(cam.tile_pt(col + 0.28, row + 0.50, z + 0.018), cam.tile_pt(col + 0.72, row + 0.50, z + 0.018))
        painter.drawLine(cam.tile_pt(col + 0.50, row + 0.28, z + 0.018), cam.tile_pt(col + 0.50, row + 0.72, z + 0.018))
        return

    # 4) Defense Rune (ref: 3-8 — golden-amber shield crest etched on tile)
    if tk == "tile_defup":
        shield = QPolygonF(
            [
                cam.tile_pt(col + 0.26, row + 0.22, z + 0.015),
                cam.tile_pt(col + 0.74, row + 0.22, z + 0.015),
                cam.tile_pt(col + 0.70, row + 0.62, z + 0.015),
                cam.tile_pt(col + 0.50, row + 0.80, z + 0.015),
                cam.tile_pt(col + 0.30, row + 0.62, z + 0.015),
            ]
        )
        painter.setBrush(QColor(234, 179, 8, 85))
        painter.setPen(QPen(QColor("#facc15"), lw))
        painter.drawPolygon(shield)
        painter.drawLine(cam.tile_pt(col + 0.50, row + 0.30, z + 0.018), cam.tile_pt(col + 0.50, row + 0.68, z + 0.018))
        return

    # 5) Anti-Air Rune / Gazebo (ref: 2-9 — golden-amber anti-air wing/crosshair emblem)
    if tk == "tile_gazebo":
        wing = QPolygonF(
            [
                cam.tile_pt(col + 0.50, row + 0.20, z + 0.015),
                cam.tile_pt(col + 0.80, row + 0.56, z + 0.015),
                cam.tile_pt(col + 0.50, row + 0.44, z + 0.015),
                cam.tile_pt(col + 0.20, row + 0.56, z + 0.015),
            ]
        )
        painter.setBrush(QColor(245, 158, 11, 95))
        painter.setPen(QPen(QColor("#fbbf24"), lw))
        painter.drawPolygon(wing)
        painter.drawLine(cam.tile_pt(col + 0.50, row + 0.44, z + 0.018), cam.tile_pt(col + 0.50, row + 0.78, z + 0.018))
        return

    # 6) Specialist Shift Boost (`tile_bigforce` — cyan double push chevrons << >>)
    if tk == "tile_bigforce":
        painter.setPen(QPen(QColor("#38bdf8"), lw))
        for dx_sign in (-1.0, 1.0):
            p = QPainterPath()
            p.moveTo(cam.tile_pt(col + 0.50 + dx_sign * 0.14, row + 0.28, z + 0.015))
            p.lineTo(cam.tile_pt(col + 0.50 + dx_sign * 0.30, row + 0.50, z + 0.015))
            p.lineTo(cam.tile_pt(col + 0.50 + dx_sign * 0.14, row + 0.72, z + 0.015))
            painter.drawPath(p)
        return

    # 7) Lush Grass (`tile_grass`, ref: 3-1) & Golden Reeds (`tile_reed*`, ref: FC-5) & Overgrown Plant
    if tk == "tile_grass" or tk in REED_TILE_KEYS or tk in ("tile_ftplant_road", "tile_ftplant_roadf", "tile_ftplant_wall"):
        is_reed = tk in REED_TILE_KEYS
        blade_c = QColor("#e5d8a8") if is_reed else (QColor("#d9f99d") if tk == "tile_grass" else QColor("#86efac"))
        blade_dark = QColor("#73653f") if is_reed else QColor("#5d7024")
        painter.setPen(QPen(blade_dark, 1.0 if is_thumbnail else 1.4, Qt.SolidLine, Qt.RoundCap))
        for ry in (0.30, 0.58, 0.80):
            for rx in (0.20, 0.42, 0.64, 0.82):
                lean = 0.07 if is_reed else 0.03
                h_blade = 0.16 if is_reed else 0.11
                painter.drawLine(
                    cam.tile_pt(col + rx, row + ry, z + 0.005),
                    cam.tile_pt(col + rx + lean, row + ry - 0.06, z + h_blade),
                )
        painter.setPen(QPen(blade_c, 0.9 if is_thumbnail else 1.3, Qt.SolidLine, Qt.RoundCap))
        for ry in (0.26, 0.52, 0.76):
            for rx in (0.26, 0.50, 0.74):
                lean = 0.09 if is_reed else -0.02
                h_blade = 0.19 if is_reed else 0.13
                painter.drawLine(
                    cam.tile_pt(col + rx, row + ry, z + 0.008),
                    cam.tile_pt(col + rx + lean, row + ry - 0.08, z + h_blade),
                )
        return

    # 8) Exhaust Vent / Stealth Smog (`tile_smog` — slatted vent grille + soft pale steam wisps)
    if tk == "tile_smog":
        grate = cam.tile_quad(col, row, z + 0.008, inset=0.14)
        painter.setBrush(QColor("#2c3440"))
        painter.setPen(QPen(QColor("#64748b"), 1.0))
        painter.drawPolygon(grate)
        painter.setPen(QPen(QColor("#1e293b"), 1.0))
        for sy in (0.28, 0.44, 0.60, 0.74):
            painter.drawLine(cam.tile_pt(col + 0.18, row + sy, z + 0.01), cam.tile_pt(col + 0.82, row + sy, z + 0.01))
        # Soft translucent stealth mist puffs rising above grate
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(203, 213, 225, 80))
        c1 = cam.tile_pt(col + 0.40, row + 0.45, z + 0.12)
        c2 = cam.tile_pt(col + 0.62, row + 0.52, z + 0.18)
        r_puff = max(3.0, cam.approx_cell_px * 0.18)
        painter.drawEllipse(c1, r_puff, r_puff * 0.75)
        painter.drawEllipse(c2, r_puff * 0.85, r_puff * 0.65)
        return

    # 9) Active Originium (`tile_infection`, ref: JT8-2 — glowing jagged crimson veins across concrete!)
    if tk == "tile_infection":
        # Subtle dark scorched base under active Originium veins
        painter.setBrush(QColor(30, 14, 18, 90))
        painter.setPen(Qt.NoPen)
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.006, inset=0.06))
        vein_paths = (
            ((0.14, 0.24), (0.36, 0.36), (0.52, 0.48), (0.78, 0.26)),
            ((0.20, 0.78), (0.44, 0.62), (0.58, 0.56), (0.84, 0.74)),
            ((0.36, 0.36), (0.44, 0.62)),
            ((0.52, 0.48), (0.68, 0.68)),
        )
        # Outer crimson glow
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(220, 38, 38, 120), 3.4 if not is_thumbnail else 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for seg in vein_paths:
            path = QPainterPath()
            path.moveTo(cam.tile_pt(col + seg[0][0], row + seg[0][1], z + 0.01))
            for sx, sy in seg[1:]:
                path.lineTo(cam.tile_pt(col + sx, row + sy, z + 0.01))
            painter.drawPath(path)
        # Inner bright glowing magma-red hairline core
        painter.setPen(QPen(QColor("#f87171"), 1.2 if not is_thumbnail else 0.9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for seg in vein_paths[:2]:
            path = QPainterPath()
            path.moveTo(cam.tile_pt(col + seg[0][0], row + seg[0][1], z + 0.013))
            for sx, sy in seg[1:]:
                path.lineTo(cam.tile_pt(col + sx, row + sy, z + 0.013))
            painter.drawPath(path)
        return

    # 10) Originium Toxic / Pollution Tiles (`tile_toxic*`, `tile_pollution_*`, ref: 14-4)
    if tk in TOXIC_TILE_KEYS:
        if tk in ("tile_toxicroad", "tile_toxicwall", "tile_pollution_road", "tile_pollution_roadf"):
            # Spreadable Originium-pollution terrain (ref: 14-4 — natural concrete/highland with subtle crimson edge & fissures)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(220, 38, 38, 115 if not is_thumbnail else 95), 1.1 if not is_thumbnail else 0.8))
            painter.drawPolygon(cam.tile_quad(col, row, z + 0.008, inset=0.07))
            painter.setPen(QPen(QColor(239, 68, 68, 130), 1.0 if not is_thumbnail else 0.75, Qt.SolidLine, Qt.RoundCap))
            p_cr = QPainterPath()
            p_cr.moveTo(cam.tile_pt(col + 0.16, row + 0.22, z + 0.01))
            p_cr.lineTo(cam.tile_pt(col + 0.34, row + 0.38, z + 0.01))
            p_cr.lineTo(cam.tile_pt(col + 0.28, row + 0.52, z + 0.01))
            painter.drawPath(p_cr)
            p_cr2 = QPainterPath()
            p_cr2.moveTo(cam.tile_pt(col + 0.82, row + 0.76, z + 0.01))
            p_cr2.lineTo(cam.tile_pt(col + 0.64, row + 0.62, z + 0.01))
            painter.drawPath(p_cr2)
        else:
            # Active dedicated toxic/hazard core (`tile_toxic`, `tile_toxichill`)
            outer = cam.tile_quad(col, row, z + 0.01, inset=0.20)
            painter.setBrush(QColor(185, 28, 28, 125))
            painter.setPen(QPen(QColor("#ef4444"), lw))
            painter.drawPolygon(outer)
            core = cam.tile_pt(col + 0.50, row + 0.50, z + 0.02)
            rc = max(2.5, cam.approx_cell_px * 0.16)
            painter.setBrush(QColor(248, 113, 113, 190))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(core, rc, rc * 0.75)
        return

    # 11) Thermal Vent / Lava / Steam (`tile_volcano*`, `tile_volspread`, `tile_steam`, ref: JT8-2)
    if tk in LAVA_TILE_KEYS:
        frame = cam.tile_quad(col, row, z + 0.01, inset=0.14)
        painter.setBrush(QColor("#291d1a"))
        painter.setPen(QPen(QColor("#78716c"), 1.0))
        painter.drawPolygon(frame)
        hot = cam.tile_quad(col, row, z + 0.015, inset=0.26)
        painter.setBrush(QColor(249, 115, 22, 165))
        painter.setPen(QPen(QColor("#fdba74"), lw))
        painter.drawPolygon(hot)
        return

    # 12) Corrosion / Poison Gas (`tile_corrosion*`, `tile_defbreak`, `tile_poison`)
    if tk in CORROSION_TILE_KEYS or tk == "tile_poison":
        accent = QColor("#84cc16") if tk == "tile_poison" else QColor("#eab308")
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 75))
        painter.setPen(QPen(accent, lw))
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.01, inset=0.18))
        painter.drawLine(cam.tile_pt(col + 0.25, row + 0.25, z + 0.012), cam.tile_pt(col + 0.75, row + 0.75, z + 0.012))
        return

    # 13) Ice & Turn-Ice (`tile_icestr`, `tile_icetur_lb/lt/rb/rt`, ref: BI-5 — glossy sheen + 90-deg turn arrow!)
    if tk in ICE_TILE_KEYS:
        # Glossy white-cyan specular diagonal streaks
        painter.setPen(QPen(QColor(240, 249, 255, 165), 1.0 if is_thumbnail else 1.6, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(cam.tile_pt(col + 0.16, row + 0.34, z + 0.01), cam.tile_pt(col + 0.38, row + 0.14, z + 0.01))
        painter.drawLine(cam.tile_pt(col + 0.54, row + 0.82, z + 0.01), cam.tile_pt(col + 0.84, row + 0.56, z + 0.01))
        # Frosted white inner rim
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(224, 242, 254, 150), 0.9))
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.008, inset=0.07))
        # Curved 90-degree directional deflection indicator on `tile_icetur_*`
        if tk.startswith("tile_icetur_"):
            suffix = tk.rsplit("_", 1)[-1]  # lb, lt, rb, rt
            x_end = 0.20 if "l" in suffix else 0.80
            y_end = 0.20 if "t" in suffix else 0.80
            painter.setPen(QPen(QColor("#0369a1"), 2.0 if not is_thumbnail else 1.2, Qt.SolidLine, Qt.RoundCap))
            p_turn = QPainterPath()
            p_turn.moveTo(cam.tile_pt(col + x_end, row + 0.50, z + 0.015))
            p_turn.quadTo(
                cam.tile_pt(col + 0.50, row + 0.50, z + 0.015),
                cam.tile_pt(col + 0.50, row + y_end, z + 0.015),
            )
            painter.drawPath(p_turn)
        return

    # 14) Fence / Guardrail (`tile_fence`, `tile_fence_bound`, `tile_wooden_wall`, ref: 2-7, SN-5, CW-5)
    if tk in FENCE_TILE_KEYS:
        rail_h = 0.18 if cam.pitch_deg < 85.0 else 0.04
        # Yellow-black caution base strip + raised 3D metal guardrail frame
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(234, 179, 8, 175), 1.0 if is_thumbnail else 1.5, Qt.DashLine))
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.006, inset=0.09))
        # 4 corner posts + elevated guardrail bars
        post_c = QColor("#d97706") if tk == "tile_wooden_wall" else QColor("#94a3b8")
        painter.setPen(QPen(post_c, 1.1 if is_thumbnail else 1.7))
        for px, py in ((0.12, 0.12), (0.88, 0.12), (0.88, 0.88), (0.12, 0.88)):
            painter.drawLine(cam.tile_pt(col + px, row + py, z), cam.tile_pt(col + px, row + py, z + rail_h))
        painter.drawPolygon(cam.tile_quad(col, row, z + rail_h, inset=0.12))
        return

    # 15) Passage Entrance / Exit (`tile_telin`, `tile_telout`, ref: JT8-2, BI-5 — dark chute + glowing chevron!)
    if tk in ("tile_telin", "tile_telout"):
        chute = cam.tile_quad(col, row, z + 0.006, inset=0.14)
        painter.setBrush(QColor("#11161f"))
        painter.setPen(QPen(QColor("#475569"), 1.0))
        painter.drawPolygon(chute)
        accent = QColor("#f97316") if tk == "tile_telin" else QColor("#38bdf8")
        tri = QPolygonF(
            [
                cam.tile_pt(col + 0.50, row + (0.76 if tk == "tile_telin" else 0.24), z + 0.02),
                cam.tile_pt(col + 0.74, row + (0.34 if tk == "tile_telin" else 0.66), z + 0.02),
                cam.tile_pt(col + 0.26, row + (0.34 if tk == "tile_telin" else 0.66), z + 0.02),
            ]
        )
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 170))
        painter.setPen(QPen(accent.lighter(130), lw))
        painter.drawPolygon(tri)
        return

    # 16) Yin-Yang Seals (`tile_yinyang_*`, ref: WR-5 — crisp black/white Taiji medallion)
    if tk in YINYANG_TILE_KEYS:
        frame = cam.tile_quad(col, row, z + 0.008, inset=0.12)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#d97706"), 1.0 if is_thumbnail else 1.4))
        painter.drawPolygon(frame)
        c_pt = cam.tile_pt(col + 0.50, row + 0.50, z + 0.015)
        rad = max(3.0, cam.approx_cell_px * 0.24)
        painter.setBrush(QColor("#f8fafc"))
        painter.setPen(QPen(QColor("#0f172a"), 1.2))
        painter.drawEllipse(c_pt, rad, rad * 0.85)
        painter.setBrush(QColor("#0f172a"))
        painter.drawPie(
            QRectF(c_pt.x() - rad, c_pt.y() - rad * 0.85, rad * 2, rad * 1.7), 90 * 16, 180 * 16
        )
        return

    # 17) Wooden Collapsible Bridge (`tile_woodrd`, ref: HE-5 — timber plank seams)
    if tk == "tile_woodrd":
        painter.setPen(QPen(QColor("#3d2715"), 1.0 if is_thumbnail else 1.4))
        for py in (0.25, 0.50, 0.75):
            painter.drawLine(cam.tile_pt(col + 0.06, row + py, z + 0.008), cam.tile_pt(col + 0.94, row + py, z + 0.008))
        painter.setPen(QPen(QColor("#b8895a"), 0.8))
        painter.drawLine(cam.tile_pt(col + 0.14, row + 0.06, z + 0.01), cam.tile_pt(col + 0.14, row + 0.94, z + 0.01))
        painter.drawLine(cam.tile_pt(col + 0.86, row + 0.06, z + 0.01), cam.tile_pt(col + 0.86, row + 0.94, z + 0.01))
        return

    # 18) Stairs & Passable Elevated Wall (`tile_stairs`, `tile_passable_wall*`, ref: WB-5)
    if tk == "tile_stairs":
        painter.setPen(QPen(QColor("#3b352f"), 1.1 if not is_thumbnail else 0.8))
        for step_y in (0.20, 0.40, 0.60, 0.80):
            z_step = z + (0.04 if z < 0.1 else -0.02)
            painter.drawLine(cam.tile_pt(col + 0.08, row + step_y, z_step), cam.tile_pt(col + 0.92, row + step_y, z_step))
        return
    if tk in ("tile_passable_wall", "tile_passable_wall_forbidden"):
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#d97706"), 1.1 if not is_thumbnail else 0.8))
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.01, inset=0.10))
        return

    # 19) Nethersea Brand (`tile_creep*`, ref: SN-5 — bioluminescent marine tendrils)
    if tk in CREEP_TILE_KEYS:
        painter.setPen(QPen(QColor(56, 189, 248, 120), 1.0 if not is_thumbnail else 0.7))
        painter.drawLine(cam.tile_pt(col + 0.18, row + 0.28, z + 0.01), cam.tile_pt(col + 0.62, row + 0.56, z + 0.01))
        painter.drawLine(cam.tile_pt(col + 0.34, row + 0.76, z + 0.01), cam.tile_pt(col + 0.82, row + 0.38, z + 0.01))
        return

    # 20) Gravity Switch (`tile_grvtybtn`, ref: CW-5) & Sci-Fi Gold Deck (`tile_ristar_road*`)
    if tk == "tile_grvtybtn":
        pad = cam.tile_quad(col, row, z + 0.012, inset=0.16)
        painter.setBrush(QColor("#065f46"))
        painter.setPen(QPen(QColor("#34d399"), lw))
        painter.drawPolygon(pad)
        painter.setBrush(QColor("#6ee7b7"))
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.02, inset=0.34))
        return
    if tk in ("tile_ristar_road", "tile_ristar_road_forbidden"):
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(234, 179, 8, 175), 1.0 if is_thumbnail else 1.4))
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.008, inset=0.09))
        return

    # 21) Bog / Quicksand (`tile_mire`, `tile_quicksand`)
    if tk in ("tile_mire", "tile_quicksand"):
        ring_c = QColor("#fde68a") if tk == "tile_quicksand" else QColor("#292524")
        painter.setBrush(QColor(ring_c.red(), ring_c.green(), ring_c.blue(), 75))
        painter.setPen(QPen(ring_c, 1.0))
        c_pt = cam.tile_pt(col + 0.50, row + 0.50, z + 0.01)
        r_m = max(3.0, cam.approx_cell_px * 0.26)
        painter.drawEllipse(c_pt, r_m, r_m * 0.72)
        return

    # 22) Arcane Magic Circle, Sleep, Fuse, Rope, PRTS Recommended Point
    if tk in ("tile_magic_circle", "tile_magic_circle_h"):
        c_pt = cam.tile_pt(col + 0.50, row + 0.50, z + 0.015)
        rad = max(3.0, cam.approx_cell_px * 0.28)
        painter.setBrush(QColor(245, 158, 11, 55))
        painter.setPen(QPen(QColor("#fbbf24"), lw))
        painter.drawEllipse(c_pt, rad, rad * 0.80)
        painter.drawEllipse(c_pt, rad * 0.52, rad * 0.42)
        return
    if tk in ("tile_cnvfuse", "tile_cnvfuse_fbd"):
        painter.setPen(QPen(QColor("#f97316"), 1.6 if not is_thumbnail else 1.0, Qt.DashLine))
        painter.drawLine(cam.tile_pt(col + 0.10, row + 0.50, z + 0.012), cam.tile_pt(col + 0.90, row + 0.50, z + 0.012))
        return
    if tk in ROPE_TILE_KEYS:
        painter.setPen(QPen(QColor("#fbbf24"), lw))
        painter.setBrush(QColor(251, 191, 36, 70))
        c_pt = cam.tile_pt(col + 0.50, row + 0.50, z + 0.015)
        r_a = max(2.5, cam.approx_cell_px * 0.16)
        painter.drawEllipse(c_pt, r_a, r_a * 0.8)
        return
    if tk in ("tile_rcm_crate", "tile_rcm_operator"):
        col_r = QColor("#38bdf8") if tk == "tile_rcm_operator" else QColor("#fbbf24")
        painter.setBrush(QColor(col_r.red(), col_r.green(), col_r.blue(), 40))
        painter.setPen(QPen(col_r, 1.0 if is_thumbnail else 1.4, Qt.DashLine))
        painter.drawPolygon(cam.tile_quad(col, row, z + 0.01, inset=0.16))
        return
    if tk == "tile_sp_recovery":
        painter.setPen(QPen(QColor("#38bdf8"), lw))
        painter.setBrush(QColor(56, 189, 248, 85))
        dia = QPolygonF(
            [
                cam.tile_pt(col + 0.50, row + 0.22, z + 0.015),
                cam.tile_pt(col + 0.72, row + 0.50, z + 0.015),
                cam.tile_pt(col + 0.50, row + 0.78, z + 0.015),
                cam.tile_pt(col + 0.28, row + 0.50, z + 0.015),
            ]
        )
        painter.drawPolygon(dia)
        return

    # Default subtle tactical corner ticks on MELEE / ALL ground tiles (detail view only)
    if not is_thumbnail and cell.buildable_type in ("MELEE", "ALL") and cam.approx_cell_px >= 28.0:
        tick_c = QColor(103, 232, 249, 130) if cell.buildable_type == "ALL" else QColor(226, 232, 240, 68)
        painter.setPen(QPen(tick_c, 1.15 if cell.buildable_type == "ALL" else 1.0))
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
    flat_devs, tall_devs = _index_tile_gimmick_devices(layout)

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
            if cell.tile_key in WATER_TILE_KEYS:
                poly = _draw_3d_water(painter, cam, grid, c, r, cell, is_thumbnail=is_thumbnail)
                hit_polys.append((r, c, poly))
                continue

            is_b = _is_border_cell(r, c, rows, cols)
            top_l, top_d, _, _ = _tile_3d_palette(cell, is_border=is_b)
            poly = cam.tile_quad(c, r, 0.0)
            if is_thumbnail:
                painter.setBrush(top_l)
            else:
                grad = QLinearGradient(poly[0], poly[2])
                grad.setColorAt(0.0, top_l)
                grad.setColorAt(1.0, top_d)
                painter.setBrush(QBrush(grad))
            painter.setPen(QPen(QColor(22, 26, 32, 165), 0.7 if is_thumbnail else 1.0))
            painter.drawPolygon(poly)

            _draw_tile_top_details(
                painter, cam, c, r, 0.0, cell, is_border=is_b, is_thumbnail=is_thumbnail
            )
            for dk, dev in flat_devs.get((r, c), ()):
                _draw_tile_gimmick_device(painter, cam, c, r, 0.0, dk, dev, is_thumbnail=is_thumbnail)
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

    # Pass 3.5: Depth-true hover & selection highlights for GROUND tiles (z <= 0.01)
    # Drawn BEFORE Pass 4 highland prisms so foreground hills naturally occlude them!
    if not is_thumbnail:
        if hover_rc is not None and hover_rc != selected_rc:
            hr, hc = hover_rc
            if 0 <= hr < rows and 0 <= hc < cols and elev_cache.get((hr, hc), 0.0) <= 0.01:
                _draw_tile_highlight(
                    painter, cam, (hr, hc), elev_cache.get((hr, hc), 0.0), is_selected=False
                )
        if selected_rc is not None:
            sr, sc = selected_rc
            if 0 <= sr < rows and 0 <= sc < cols and elev_cache.get((sr, sc), 0.0) <= 0.01:
                _draw_tile_highlight(
                    painter, cam, (sr, sc), elev_cache.get((sr, sc), 0.0), is_selected=True
                )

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
                if is_thumbnail:
                    painter.setBrush(top_l)
                else:
                    grad = QLinearGradient(top_poly[0], top_poly[2])
                    grad.setColorAt(0.0, top_l)
                    grad.setColorAt(1.0, top_d)
                    painter.setBrush(QBrush(grad))
                painter.setPen(QPen(QColor(25, 30, 38, 175), 0.7 if is_thumbnail else 1.0))
                painter.drawPolygon(top_poly)

                _draw_tile_top_details(
                    painter, cam, c, r, z, cell, is_border=is_b, is_thumbnail=is_thumbnail
                )
                for dk, dev in flat_devs.get((r, c), ()):
                    _draw_tile_gimmick_device(painter, cam, c, r, z, dk, dev, is_thumbnail=is_thumbnail)
                # Depth-true hover / selection highlight for THIS elevated tile
                if not is_thumbnail:
                    if hover_rc == (r, c) and hover_rc != selected_rc:
                        _draw_tile_highlight(painter, cam, (r, c), z, is_selected=False)
                    elif selected_rc == (r, c):
                        _draw_tile_highlight(painter, cam, (r, c), z, is_selected=True)
                hit_polys.append((r, c, top_poly))

            # Draw glowing 3D wireframe cubes for spawn, defense & turning portals in exact depth order!
            if cell.tile_key in START_CUBE_KEYS:
                _draw_3d_wireframe_cube(
                    painter, cam, c, r, QColor("#ef4444"), "start", is_thumbnail=is_thumbnail
                )
            elif cell.tile_key == "tile_flystart":
                _draw_3d_wireframe_cube(
                    painter, cam, c, r, QColor("#ec4899"), "flystart", is_thumbnail=is_thumbnail
                )
            elif cell.tile_key in END_CUBE_KEYS:
                _draw_3d_wireframe_cube(
                    painter, cam, c, r, QColor("#38bdf8"), "end", is_thumbnail=is_thumbnail
                )
            elif cell.tile_key in GREEN_CUBE_KEYS:
                _draw_3d_wireframe_cube(
                    painter, cam, c, r, QColor("#34d399"), "flystart", is_thumbnail=is_thumbnail
                )

            for dk, dev in tall_devs.get((r, c), ()):
                _draw_tile_gimmick_device(painter, cam, c, r, z, dk, dev, is_thumbnail=is_thumbnail)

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

    # Pass 8: Occluded X-ray dashed ghost overlay ONLY where foreground highland prisms cover
    # the hovered/selected tile (unoccluded portions were already rendered at true 3D depth).
    if not is_thumbnail:
        for rc, is_sel in ((hover_rc, False), (selected_rc, True)):
            if rc is None or (not is_sel and rc == selected_rc):
                continue
            tr, tc = rc
            if not (0 <= tr < rows and 0 <= tc < cols):
                continue
            tz = elev_cache.get((tr, tc), 0.0)
            occluder = _build_occluder_path(cam, (tr, tc), tz, rows, col_order, elev_cache)
            if not occluder.isEmpty():
                painter.save()
                painter.setClipPath(occluder)
                _draw_tile_highlight(painter, cam, (tr, tc), tz, is_selected=is_sel, occluded_style=True)
                painter.restore()

    return hit_polys


def render_stage_thumbnail_image(
    layout: StageMapLayout,
    *,
    width: int = 240,
    height: int = 135,
    show_routes: bool = True,
    pitch_deg: float = DEFAULT_PITCH_DEG,
) -> QImage:
    """Thread-safe 3D thumbnail renderer returning a `QImage` (safe on worker threads)."""
    img = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor("#0f141b"))
    painter = QPainter(img)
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
    return img


def render_stage_thumbnail(
    layout: StageMapLayout,
    *,
    width: int = 240,
    height: int = 135,
    show_routes: bool = True,
    pitch_deg: float = DEFAULT_PITCH_DEG,
) -> QPixmap:
    """Render a crisp tilted 3D perspective graphic thumbnail `QPixmap` (GUI thread)."""
    return QPixmap.fromImage(
        render_stage_thumbnail_image(
            layout, width=width, height=height, show_routes=show_routes, pitch_deg=pitch_deg
        )
    )


class _StaticMapCache:
    """Two-layer cached QPixmap backing store for ~1ms hover repaints."""

    def __init__(
        self,
        key: tuple,
        ground_pix: QPixmap,
        fg_pix: QPixmap,
        cam: MapCamera3D,
        rows: int,
        cols: int,
        col_order: list[int],
        elev_cache: dict[tuple[int, int], float],
        hit_polys: list[tuple[int, int, QPolygonF]],
    ):
        self.key = key
        self.ground_pix = ground_pix
        self.fg_pix = fg_pix
        self.cam = cam
        self.rows = rows
        self.cols = cols
        self.col_order = col_order
        self.elev_cache = elev_cache
        self.hit_polys = hit_polys
        self.occluders: dict[tuple[int, int], QPainterPath] = {}

    def get_occluder(self, rc: tuple[int, int]) -> QPainterPath:
        path = self.occluders.get(rc)
        if path is None:
            tz = self.elev_cache.get(rc, 0.0)
            path = _build_occluder_path(self.cam, rc, tz, self.rows, self.col_order, self.elev_cache)
            self.occluders[rc] = path
        return path


@dataclass(frozen=True)
class AiPlacementOverlay:
    """One placed AI operator or summon/trap token with exact rotated range tiles on the 3D map."""

    row: int
    col: int
    direction: int
    label: str
    role_tag: str
    base_cells: tuple[tuple[int, int], ...] = ()
    skill_cells: tuple[tuple[int, int], ...] = ()
    range_summary: str = ""
    is_token: bool = False
    owner_rc: tuple[int, int] | None = None
    icon_id: str = ""


class _UnitIconPixmapStore:
    """In-memory QPixmap cache layered over headless `UnitIconCache` (non-blocking during paintEvent)."""

    def __init__(self, disk_cache: UnitIconCache):
        self.disk_cache = disk_cache
        self._pixmaps: dict[tuple[str, str], QPixmap | None] = {}

    def invalidate(self, icon_id: str, kind: str) -> None:
        self._pixmaps.pop((kind, icon_id), None)

    def clear(self) -> None:
        self._pixmaps.clear()

    def get_pixmap(
        self,
        icon_id: str,
        kind: str = "ally",
        *,
        fetch_if_missing: bool = True,
    ) -> QPixmap | None:
        if not icon_id:
            return None
        norm_kind = "enemy" if kind == "enemy" else "ally"
        key = (norm_kind, icon_id)
        if key in self._pixmaps:
            return self._pixmaps[key]
        path = self.disk_cache.get_cached_path(icon_id, norm_kind, fetch_if_missing=fetch_if_missing)
        if path is None:
            return None
        pix = QPixmap(str(path))
        if pix.isNull():
            self._pixmaps[key] = None
            return None
        self._pixmaps[key] = pix
        return pix


def _draw_clipped_unit_icon(
    painter: QPainter,
    center: QPointF,
    rx: float,
    ry: float,
    pixmap: QPixmap,
    border_pen: QPen,
    *,
    is_diamond: bool = False,
    opacity: float = 1.0,
) -> None:
    """Draw a unit PNG icon aspect-filled inside a circular or diamond 3D badge with a crisp border."""
    clip_path = QPainterPath()
    if is_diamond:
        poly = QPolygonF(
            [
                QPointF(center.x(), center.y() - ry),
                QPointF(center.x() + rx, center.y()),
                QPointF(center.x(), center.y() + ry),
                QPointF(center.x() - rx, center.y()),
            ]
        )
        clip_path.addPolygon(poly)
        clip_path.closeSubpath()
    else:
        clip_path.addEllipse(center, rx, ry)

    # Dark backing + clipped aspect-fill icon
    painter.save()
    if opacity < 0.999:
        painter.setOpacity(opacity)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(15, 23, 42, 240))
    painter.drawPath(clip_path)

    painter.setClipPath(clip_path)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    pw, ph = max(1, pixmap.width()), max(1, pixmap.height())
    target_w = rx * 2.0
    target_h = ry * 2.0
    scale = max(target_w / pw, target_h / ph)
    dw = pw * scale
    dh = ph * scale
    dest = QRectF(center.x() - dw * 0.5, center.y() - dh * 0.5, dw, dh)
    painter.drawPixmap(dest, pixmap, QRectF(0.0, 0.0, float(pw), float(ph)))
    painter.restore()

    # Crisp outer ring on top of clipped avatar
    painter.save()
    painter.setBrush(Qt.NoBrush)
    painter.setPen(border_pen)
    if is_diamond:
        painter.drawPath(clip_path)
    else:
        painter.drawEllipse(center, rx, ry)
    painter.restore()


def _draw_rim_direction_pointer(
    painter: QPainter,
    center: QPointF,
    rx: float,
    ry: float,
    vx: float,
    vy: float,
    accent: QColor,
) -> None:
    """Draw a crisp directional triangle protruding from the outer rim of an avatar badge."""
    base_x = center.x() + vx * (rx * 0.88)
    base_y = center.y() + vy * (ry * 0.88)
    tip_len = max(5.0, min(rx, ry) * 0.44)
    half_w = max(3.6, min(rx, ry) * 0.30)
    tip = QPointF(base_x + vx * tip_len, base_y + vy * tip_len)
    left = QPointF(base_x - vy * half_w, base_y + vx * half_w)
    right = QPointF(base_x + vy * half_w, base_y - vx * half_w)
    painter.save()
    painter.setBrush(accent.lighter(130))
    painter.setPen(QPen(QColor("#0f172a"), 1.0))
    painter.drawPolygon(QPolygonF([tip, left, right]))
    painter.restore()


def _coerce_ai_overlay(item: AiPlacementOverlay | tuple) -> AiPlacementOverlay:
    if isinstance(item, AiPlacementOverlay):
        return item
    r, c, d, lbl, role = item[:5]
    return AiPlacementOverlay(row=int(r), col=int(c), direction=int(d), label=str(lbl), role_tag=str(role))


def _role_accent_color(role_tag: str) -> QColor:
    if role_tag == "힐러":
        return QColor("#34d399")
    if role_tag in ("소환수", "전술포인트", "지원장치"):
        return QColor("#2dd4bf")
    if role_tag == "함정":
        return QColor("#fb923c")
    if role_tag in ("대공/원딜", "원거리/마딜"):
        return QColor("#38bdf8")
    if role_tag in ("뱅가드", "강제이동"):
        return QColor("#c084fc")
    return QColor("#fbbf24")


def _draw_ai_placement_markers(
    painter: QPainter,
    cam: MapCamera3D,
    rows: int,
    cols: int,
    elev_cache: Mapping[tuple[int, int], float],
    ai_placements: tuple[AiPlacementOverlay, ...],
    *,
    selected_rc: tuple[int, int] | None = None,
    range_display_mode: str = "smart",  # "smart" | "focused" | "off"
    icon_store: _UnitIconPixmapStore | None = None,
) -> None:
    """Draw real Arknights attack & skill range tile grids plus elevated operator badges in 3D."""
    if not ai_placements:
        return

    focused_ov: AiPlacementOverlay | None = None
    if selected_rc is not None:
        for ov in ai_placements:
            if (ov.row, ov.col) == selected_rc:
                focused_ov = ov
                break

    # --- Pass A: Exact 3D-projected Attack Range & Skill Range tile grids ---
    if range_display_mode != "off":
        targets_to_draw: list[tuple[AiPlacementOverlay, bool]] = []
        if focused_ov is not None:
            if range_display_mode == "smart":
                for ov in ai_placements:
                    if ov is not focused_ov:
                        targets_to_draw.append((ov, False))
            targets_to_draw.append((focused_ov, True))
        elif range_display_mode == "focused":
            targets_to_draw.append((ai_placements[0], True))
        else:
            # Smart overview: show clean translucent attack + skill ranges for all placed ops
            for ov in ai_placements:
                targets_to_draw.append((ov, False))

        skill_accent = QColor("#f472b6")  # glowing rose-magenta for skill range extensions
        for ov, is_vivid in targets_to_draw:
            accent = _role_accent_color(ov.role_tag)
            b_set = set(ov.base_cells)
            s_set = set(ov.skill_cells)
            s_extra = [pt for pt in ov.skill_cells if pt not in b_set]
            skill_differs = bool(s_set) and (s_set != b_set)

            # 1) Base attack/heal range tiles (solid glowing Arknights tile quads)
            if is_vivid:
                fill_a, pen_a, pen_w = 82, 235, 2.0
            elif focused_ov is not None:
                fill_a, pen_a, pen_w = 18, 70, 0.9
            else:
                fill_a, pen_a, pen_w = 40, 145, 1.25

            painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), fill_a))
            painter.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), pen_a), pen_w))
            for rr, cc in ov.base_cells:
                if 0 <= rr < rows and 0 <= cc < cols:
                    rz = elev_cache.get((rr, cc), 0.0) + 0.018
                    painter.drawPolygon(cam.tile_quad(cc, rr, rz, inset=0.045))

            # 2) Skill range extra tiles (distinct glowing dashed quads!)
            if s_extra:
                if is_vivid:
                    sf_a, sp_a, sp_w = 72, 240, 2.0
                elif focused_ov is not None:
                    sf_a, sp_a, sp_w = 14, 55, 0.85
                else:
                    sf_a, sp_a, sp_w = 34, 150, 1.25
                s_pen = QPen(QColor(skill_accent.red(), skill_accent.green(), skill_accent.blue(), sp_a), sp_w, Qt.DashLine)
                s_pen.setDashPattern([4.0, 3.0])
                painter.setBrush(QColor(skill_accent.red(), skill_accent.green(), skill_accent.blue(), sf_a))
                painter.setPen(s_pen)
                for rr, cc in s_extra:
                    if 0 <= rr < rows and 0 <= cc < cols:
                        rz = elev_cache.get((rr, cc), 0.0) + 0.022
                        painter.drawPolygon(cam.tile_quad(cc, rr, rz, inset=0.055))

            # 3) If skill shrinks/reshapes range (e.g. SilverAsh S2) and operator is focused, outline active skill cells
            if is_vivid and skill_differs and not s_extra:
                s_pen = QPen(QColor("#f472b6"), 2.1, Qt.DashLine)
                s_pen.setDashPattern([4.0, 3.0])
                painter.setBrush(Qt.NoBrush)
                painter.setPen(s_pen)
                for rr, cc in ov.skill_cells:
                    if 0 <= rr < rows and 0 <= cc < cols:
                        rz = elev_cache.get((rr, cc), 0.0) + 0.025
                        painter.drawPolygon(cam.tile_quad(cc, rr, rz, inset=0.11))

    # --- Pass B: Owner-to-Summon dashed tether lines (crisp spatial link!) ---
    for ov in ai_placements:
        if not ov.is_token or ov.owner_rc is None:
            continue
        orr, occ = ov.owner_rc
        if not (0 <= orr < rows and 0 <= occ < cols and 0 <= ov.row < rows and 0 <= ov.col < cols):
            continue
        is_linked_focus = focused_ov is ov or (focused_ov is not None and (focused_ov.row, focused_ov.col) == ov.owner_rc)
        accent = _role_accent_color(ov.role_tag)
        p_own = cam.tile_pt(occ + 0.5, orr + 0.5, elev_cache.get((orr, occ), 0.0) + 0.16)
        p_tok = cam.tile_pt(ov.col + 0.5, ov.row + 0.5, elev_cache.get((ov.row, ov.col), 0.0) + 0.14)
        t_pen = QPen(
            QColor(accent.red(), accent.green(), accent.blue(), 210 if is_linked_focus else 105),
            1.9 if is_linked_focus else 1.2,
            Qt.DashLine,
        )
        t_pen.setDashPattern([4.0, 3.0])
        painter.setPen(t_pen)
        painter.drawLine(p_own, p_tok)

    # --- Pass C: Elevated Operator Badges (circle) & Summon/Trap Badges (diamond) + Name Pills ---
    label_font = QFont("Malgun Gothic", max(8, int(cam.approx_cell_px * 0.19)))
    label_font.setBold(True)
    painter.setFont(label_font)
    fm = painter.fontMetrics()

    for ov in ai_placements:
        mr, mc = ov.row, ov.col
        if not (0 <= mr < rows and 0 <= mc < cols):
            continue
        is_foc = focused_ov is ov
        mz = elev_cache.get((mr, mc), 0.0) + 0.04
        accent = _role_accent_color(ov.role_tag)
        vx, vy = DIR_VECTORS[ov.direction % 4]

        rad = max(7.5, cam.approx_cell_px * ((0.25 if is_foc else 0.22) if ov.is_token else (0.29 if is_foc else 0.26)))
        disc_c = cam.tile_pt(mc + 0.5, mr + 0.5, mz + (0.12 if ov.is_token else 0.14))
        icon_pix = icon_store.get_pixmap(ov.icon_id, "ally") if (icon_store is not None and ov.icon_id) else None
        border_pen = QPen(QColor("#ffffff") if is_foc else accent, 2.7 if is_foc else 2.2)

        if icon_pix is not None:
            icon_rad = max(10.0, cam.approx_cell_px * ((0.30 if is_foc else 0.27) if ov.is_token else (0.37 if is_foc else 0.34)))
            rx = icon_rad * (1.12 if ov.is_token else 1.0)
            ry = icon_rad * (1.06 if ov.is_token else 0.90)
            _draw_clipped_unit_icon(
                painter,
                disc_c,
                rx,
                ry,
                icon_pix,
                border_pen,
                is_diamond=ov.is_token,
            )
            _draw_rim_direction_pointer(painter, disc_c, rx, ry, vx, vy, accent)
        else:
            painter.setBrush(QColor(15, 23, 42, 240))
            painter.setPen(border_pen)
            if ov.is_token:
                # Distinct 3D diamond badge for summons / traps / support devices
                dia = QPolygonF(
                    [
                        QPointF(disc_c.x(), disc_c.y() - rad * 1.05),
                        QPointF(disc_c.x() + rad * 1.10, disc_c.y()),
                        QPointF(disc_c.x(), disc_c.y() + rad * 1.05),
                        QPointF(disc_c.x() - rad * 1.10, disc_c.y()),
                    ]
                )
                painter.drawPolygon(dia)
            else:
                painter.drawEllipse(disc_c, rad, rad * 0.86)

            # Facing arrow inside badge
            arrow_scale = 0.20 if ov.is_token else 0.25
            a_tip = cam.tile_pt(mc + 0.5 + vx * arrow_scale, mr + 0.5 + vy * arrow_scale, mz + 0.15)
            a_l = cam.tile_pt(mc + 0.5 - vx * 0.10 - vy * 0.13, mr + 0.5 - vy * 0.10 + vx * 0.13, mz + 0.15)
            a_r = cam.tile_pt(mc + 0.5 - vx * 0.10 + vy * 0.13, mr + 0.5 - vy * 0.10 - vx * 0.13, mz + 0.15)
            painter.setBrush(accent.lighter(135))
            painter.setPen(Qt.NoPen)
            painter.drawPolygon(QPolygonF([a_tip, a_l, a_r]))

            # Floating crisp dark-glass name pill (text fallback when no icon image is available)
            tw = fm.horizontalAdvance(ov.label)
            th = fm.height()
            pad_x, pad_y = 5.0, 2.0
            pill_h = th + pad_y * 2.0
            pill_rect = QRectF(
                disc_c.x() - tw * 0.5 - pad_x,
                disc_c.y() - rad * 1.05 - pill_h - 3.0,
                tw + pad_x * 2.0,
                pill_h,
            )
            painter.setBrush(QColor(11, 17, 27, 235))
            painter.setPen(QPen(QColor("#ffffff") if is_foc else accent, 1.7 if is_foc else 1.2))
            painter.drawRoundedRect(pill_rect, 4.0, 4.0)
            painter.setPen(accent.lighter(145) if ov.is_token else QColor("#f8fafc"))
            painter.drawText(pill_rect, Qt.AlignCenter, ov.label)


def _build_static_map_cache(
    width: int,
    height: int,
    layout: StageMapLayout,
    *,
    key: tuple,
    pitch_deg: float,
    zoom: float,
    pan: QPointF,
    show_routes: bool,
    show_coords: bool,
    selected_rc: tuple[int, int] | None,
    placed_markers: Mapping[tuple[int, int], int],
    ai_placements: tuple[AiPlacementOverlay, ...] = (),
    range_display_mode: str = "smart",
    pattern_highlights: tuple[tuple[int, int], ...] = (),
    icon_store: _UnitIconPixmapStore | None = None,
) -> _StaticMapCache:
    """Render static ground layer & static foreground highland/cube layer into two QPixmaps."""
    bounds = QRectF(0.0, 0.0, float(width), float(height))
    grid = layout.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    cam = MapCamera3D(cols, rows, bounds, pitch_deg=pitch_deg, zoom=zoom, pan=pan, is_thumbnail=False)
    col_order = sorted(range(cols), key=lambda c: -abs((c + 0.5) - cols / 2.0))
    hit_polys: list[tuple[int, int, QPolygonF]] = []
    elev_cache: dict[tuple[int, int], float] = {}
    flat_devs, tall_devs = _index_tile_gimmick_devices(layout)

    # --- Layer 1: Ground Pixmap (backdrop + ground tiles + shadows + ground routes) ---
    ground_pix = QPixmap(width, height)
    ground_pix.fill(QColor("#0f141b"))
    gp = QPainter(ground_pix)
    gp.setRenderHint(QPainter.Antialiasing, True)

    bg = QLinearGradient(bounds.topLeft(), bounds.bottomLeft())
    bg.setColorAt(0.0, QColor("#181c23"))
    bg.setColorAt(0.45, QColor("#10141b"))
    bg.setColorAt(1.0, QColor("#090c11"))
    gp.fillRect(bounds, bg)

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
    gp.setPen(Qt.NoPen)
    gp.setBrush(QColor(0, 0, 0, 120))
    gp.drawPolygon(slab_top.translated(0.0, 6.0))
    if cam.pitch_deg < 88.0:
        gp.setBrush(QColor("#14181f"))
        gp.drawPolygon(slab_front)

    for r in range(rows):
        for c in col_order:
            cell = grid[r][c]
            z = _tile_elevation(cell, r, c, rows, cols)
            elev_cache[(r, c)] = z
            if z > 0.01:
                continue
            if cell.tile_key == "tile_hole":
                hit_polys.append((r, c, _draw_3d_hole(gp, cam, c, r, is_thumbnail=False)))
                continue
            if cell.tile_key in WATER_TILE_KEYS:
                hit_polys.append((r, c, _draw_3d_water(gp, cam, grid, c, r, cell, is_thumbnail=False)))
                continue
            is_b = _is_border_cell(r, c, rows, cols)
            top_l, top_d, _, _ = _tile_3d_palette(cell, is_border=is_b)
            poly = cam.tile_quad(c, r, 0.0)
            grad = QLinearGradient(poly[0], poly[2])
            grad.setColorAt(0.0, top_l)
            grad.setColorAt(1.0, top_d)
            gp.setBrush(QBrush(grad))
            gp.setPen(QPen(QColor(22, 26, 32, 165), 1.0))
            gp.drawPolygon(poly)
            _draw_tile_top_details(gp, cam, c, r, 0.0, cell, is_border=is_b, is_thumbnail=False)
            for dk, dev in flat_devs.get((r, c), ()):
                _draw_tile_gimmick_device(gp, cam, c, r, 0.0, dk, dev, is_thumbnail=False)
            hit_polys.append((r, c, poly))

    if cam.pitch_deg < 88.0:
        gp.setPen(Qt.NoPen)
        gp.setBrush(QColor(0, 0, 0, 68))
        for r in range(rows):
            for c in col_order:
                if elev_cache[(r, c)] > 0.01:
                    gp.drawPolygon(
                        QPolygonF(
                            [
                                cam.tile_pt(c + 0.06, r + 0.06, 0.002),
                                cam.tile_pt(c + 1.12, r + 0.06, 0.002),
                                cam.tile_pt(c + 1.12, r + 1.14, 0.002),
                                cam.tile_pt(c + 0.06, r + 1.14, 0.002),
                            ]
                        )
                    )

    sel_col = selected_rc[1] if selected_rc is not None else -1
    sel_row = selected_rc[0] if selected_rc is not None else -1
    any_sel_hit = (
        selected_rc is not None
        and any(route_passes_cell(rt, sel_col, sel_row) for rt in layout.routes_preview)
    )

    def _draw_routes_on(target_p: QPainter, fly_only: bool) -> None:
        if not show_routes or not layout.routes_preview:
            return
        z_rt = 0.62 if fly_only else 0.05
        for rt in layout.routes_preview[:24]:
            is_fly = rt.motion_mode == "FLY"
            if is_fly != fly_only or len(rt.points) < 2:
                continue
            hits_sel = selected_rc is not None and route_passes_cell(rt, sel_col, sel_row)
            if any_sel_hit and not hits_sel:
                alpha, width_px = 36, max(1.1, cam.approx_cell_px * 0.04)
            elif hits_sel:
                alpha, width_px = 240, max(2.6, cam.approx_cell_px * 0.085)
            else:
                alpha, width_px = 175, max(1.2, cam.approx_cell_px * 0.06)

            col_rgb = (56, 189, 248) if is_fly else (251, 191, 36)
            pen = QPen(QColor(*col_rgb, alpha), width_px, Qt.DashLine if is_fly else Qt.SolidLine)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            target_p.setPen(pen)
            for i in range(len(rt.points) - 1):
                c1, r1 = rt.points[i]
                c2, r2 = rt.points[i + 1]
                p1 = cam.tile_pt(c1 + 0.5, r1 + 0.5, z_rt)
                p2 = cam.tile_pt(c2 + 0.5, r2 + 0.5, z_rt)
                target_p.drawLine(p1, p2)
                if hits_sel or not any_sel_hit:
                    dx, dy = p2.x() - p1.x(), p2.y() - p1.y()
                    seg_len = math.hypot(dx, dy)
                    if seg_len >= cam.approx_cell_px * 0.75:
                        ux, uy = dx / seg_len, dy / seg_len
                        mid = QPointF((p1.x() + p2.x()) * 0.5, (p1.y() + p2.y()) * 0.5)
                        ah = max(4.5, cam.approx_cell_px * 0.13)
                        aw = ah * 0.65
                        tip = QPointF(mid.x() + ux * ah * 0.6, mid.y() + uy * ah * 0.6)
                        lp = QPointF(mid.x() - ux * ah * 0.5 - uy * aw, mid.y() - uy * ah * 0.5 + ux * aw)
                        rp = QPointF(mid.x() - ux * ah * 0.5 + uy * aw, mid.y() - uy * ah * 0.5 - ux * aw)
                        target_p.setBrush(QColor(*col_rgb, min(255, alpha + 20)))
                        target_p.setPen(Qt.NoPen)
                        target_p.drawPolygon(QPolygonF([tip, lp, rp]))
                        target_p.setPen(pen)

    _draw_routes_on(gp, fly_only=False)
    gp.end()

    # --- Layer 2: Transparent Foreground Pixmap (elevated prisms + cubes + fly routes + coords + markers) ---
    fg_pix = QPixmap(width, height)
    fg_pix.fill(Qt.transparent)
    fp = QPainter(fg_pix)
    fp.setRenderHint(QPainter.Antialiasing, True)

    for r in range(rows):
        for c in col_order:
            cell = grid[r][c]
            z = elev_cache[(r, c)]
            if z > 0.01:
                is_b = _is_border_cell(r, c, rows, cols)
                top_l, top_d, front_c, side_c = _tile_3d_palette(cell, is_border=is_b)
                _draw_3d_box_sides(fp, cam, c, r, 0.0, z, front_c, side_c, is_thumbnail=False)
                top_poly = cam.tile_quad(c, r, z)
                grad = QLinearGradient(top_poly[0], top_poly[2])
                grad.setColorAt(0.0, top_l)
                grad.setColorAt(1.0, top_d)
                fp.setBrush(QBrush(grad))
                fp.setPen(QPen(QColor(25, 30, 38, 175), 1.0))
                fp.drawPolygon(top_poly)
                _draw_tile_top_details(fp, cam, c, r, z, cell, is_border=is_b, is_thumbnail=False)
                for dk, dev in flat_devs.get((r, c), ()):
                    _draw_tile_gimmick_device(fp, cam, c, r, z, dk, dev, is_thumbnail=False)
                hit_polys.append((r, c, top_poly))

            if cell.tile_key in START_CUBE_KEYS:
                _draw_3d_wireframe_cube(fp, cam, c, r, QColor("#ef4444"), "start", is_thumbnail=False)
            elif cell.tile_key == "tile_flystart":
                _draw_3d_wireframe_cube(fp, cam, c, r, QColor("#ec4899"), "flystart", is_thumbnail=False)
            elif cell.tile_key in END_CUBE_KEYS:
                _draw_3d_wireframe_cube(fp, cam, c, r, QColor("#38bdf8"), "end", is_thumbnail=False)
            elif cell.tile_key in GREEN_CUBE_KEYS:
                _draw_3d_wireframe_cube(fp, cam, c, r, QColor("#34d399"), "flystart", is_thumbnail=False)

            for dk, dev in tall_devs.get((r, c), ()):
                _draw_tile_gimmick_device(fp, cam, c, r, z, dk, dev, is_thumbnail=False)

    _draw_routes_on(fp, fly_only=True)

    if show_coords and cam.approx_cell_px >= 30.0:
        coord_font = QFont()
        coord_font.setPixelSize(max(8, int(cam.approx_cell_px * 0.21)))
        fp.setFont(coord_font)
        for r in range(rows):
            for c in range(cols):
                z = elev_cache[(r, c)]
                pt = cam.tile_pt(c + 0.14, r + 0.30, z + 0.01)
                unity_row = (rows - 1) - r
                is_light = grid[r][c].buildable_type == "RANGED"
                fp.setPen(QColor(15, 23, 42, 185) if is_light else QColor(226, 232, 240, 140))
                fp.drawText(pt, f"{c},{unity_row}")

    if placed_markers:
        for (mr, mc), direction in placed_markers.items():
            if not (0 <= mr < rows and 0 <= mc < cols):
                continue
            mcell = grid[mr][mc]
            mz = elev_cache.get((mr, mc), 0.0) + 0.03
            is_rng = mcell.buildable_type == "RANGED"
            accent = QColor("#0284c7") if is_rng else QColor("#f59e0b")
            vx, vy = DIR_VECTORS[direction % 4]
            cone_tip_l = cam.tile_pt(mc + 0.5 + vx * 1.35 - vy * 0.55, mr + 0.5 + vy * 1.35 + vx * 0.55, mz)
            cone_tip_r = cam.tile_pt(mc + 0.5 + vx * 1.35 + vy * 0.55, mr + 0.5 + vy * 1.35 - vx * 0.55, mz)
            center_p = cam.tile_pt(mc + 0.5, mr + 0.5, mz)
            fp.setPen(Qt.NoPen)
            fp.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 75))
            fp.drawPolygon(QPolygonF([center_p, cone_tip_l, cone_tip_r]))

            rad = max(7.0, cam.approx_cell_px * 0.25)
            disc_c = cam.tile_pt(mc + 0.5, mr + 0.5, mz + 0.10)
            fp.setBrush(QColor("#0f172a"))
            fp.setPen(QPen(accent.lighter(120), 2.3))
            fp.drawEllipse(disc_c, rad, rad * 0.86)

            arrow_tip = cam.tile_pt(mc + 0.5 + vx * 0.24, mr + 0.5 + vy * 0.24, mz + 0.11)
            arrow_l = cam.tile_pt(mc + 0.5 - vx * 0.12 - vy * 0.16, mr + 0.5 - vy * 0.12 + vx * 0.16, mz + 0.11)
            arrow_r = cam.tile_pt(mc + 0.5 - vx * 0.12 + vy * 0.16, mr + 0.5 - vy * 0.12 - vx * 0.16, mz + 0.11)
            fp.setBrush(accent.lighter(130))
            fp.setPen(Qt.NoPen)
            fp.drawPolygon(QPolygonF([arrow_tip, arrow_l, arrow_r]))

    if ai_placements:
        _draw_ai_placement_markers(
            fp,
            cam,
            rows,
            cols,
            elev_cache,
            ai_placements,
            selected_rc=selected_rc,
            range_display_mode=range_display_mode,
            icon_store=icon_store,
        )

    if pattern_highlights:
        fp.setBrush(QColor(217, 70, 239, 55))
        fp.setPen(QPen(QColor("#e879f9"), 1.9, Qt.DashLine))
        for pr, pc in pattern_highlights:
            if 0 <= pr < rows and 0 <= pc < cols:
                pz = elev_cache.get((pr, pc), 0.0) + 0.025
                fp.drawPolygon(cam.tile_quad(pc, pr, pz, inset=0.04))

    fp.end()
    return _StaticMapCache(
        key=key,
        ground_pix=ground_pix,
        fg_pix=fg_pix,
        cam=cam,
        rows=rows,
        cols=cols,
        col_order=col_order,
        elev_cache=elev_cache,
        hit_polys=hit_polys,
    )


def _draw_sim_frame_overlay(
    painter: QPainter,
    cache: _StaticMapCache,
    sim_frame: object,
    ai_placements: tuple[AiPlacementOverlay, ...],
    *,
    selected_rc: tuple[int, int] | None = None,
    range_display_mode: str = "smart",
    icon_store: _UnitIconPixmapStore | None = None,
) -> None:
    """Render live 3D battle simulation: deployed ally attack/skill ranges, units, enemies & HUD.

    Static pre-placed AI badges are hidden while simulation is active, so the board
    starts empty at t=0.0s and each operator/summon (and its exact attack/skill range)
    visibly appears only when DP is paid and vanishes immediately on retreat or defeat.
    """
    cam = cache.cam
    cpx = cam.approx_cell_px
    allies = getattr(sim_frame, "allies", ())
    enemies = getattr(sim_frame, "enemies", ())

    deployed_rcs: set[tuple[int, int]] = {(int(a.row), int(a.col)) for a in allies}
    ov_by_rc: dict[tuple[int, int], AiPlacementOverlay] = {(ov.row, ov.col): ov for ov in ai_placements}

    # 0) Live 3D Attack & Skill Range Tiles for CURRENTLY DEPLOYED allies
    if range_display_mode != "off" and allies and ov_by_rc:
        painter.save()
        for a in allies:
            arc = (int(a.row), int(a.col))
            ov = ov_by_rc.get(arc)
            if ov is None:
                continue
            is_sel = selected_rc == arc
            if range_display_mode == "focused" and not is_sel:
                continue
            sk_act = bool(getattr(a, "skill_active", False))
            base_cells = ov.base_cells
            skill_cells = ov.skill_cells or base_cells
            active_cells = skill_cells if sk_act else base_cells
            base_set = set(base_cells)

            if sk_act:
                # Active skill range: warm amber/orange glow (stronger when selected)
                fill_a = 82 if is_sel else 46
                pen_a = 215 if is_sel else 135
                fill_c = QColor(249, 115, 22, fill_a)
                pen_c = QColor(251, 191, 36, pen_a)
                pen_w = 2.0 if is_sel else 1.2
            else:
                # Normal base attack range: crisp Arknights cyan/role tint
                accent = _role_accent_color(ov.role_tag)
                fill_a = 72 if is_sel else 32
                pen_a = 210 if is_sel else 105
                fill_c = QColor(accent.red(), accent.green(), accent.blue(), fill_a)
                pen_c = QColor(accent.red(), accent.green(), accent.blue(), pen_a)
                pen_w = 1.9 if is_sel else 1.0

            painter.setBrush(fill_c)
            painter.setPen(QPen(pen_c, pen_w))
            for rr, cc in active_cells:
                if 0 <= rr < cache.rows and 0 <= cc < cache.cols:
                    tz = cache.elev_cache.get((rr, cc), 0.0)
                    painter.drawPolygon(cam.tile_quad(cc, rr, tz + 0.024, inset=0.05))

            # When selected and skill is not yet active, preview distinct skill-only tiles as dashed amber
            if is_sel and not sk_act and skill_cells:
                extra_sk = [pt for pt in skill_cells if pt not in base_set]
                if extra_sk:
                    painter.setBrush(QColor(251, 191, 36, 48))
                    painter.setPen(QPen(QColor(251, 191, 36, 190), 1.6, Qt.DashLine))
                    for rr, cc in extra_sk:
                        if 0 <= rr < cache.rows and 0 <= cc < cache.cols:
                            tz = cache.elev_cache.get((rr, cc), 0.0)
                            painter.drawPolygon(cam.tile_quad(cc, rr, tz + 0.026, inset=0.06))
        painter.restore()

    # 1) Subtle dashed blueprint outline on planned tiles that are NOT currently deployed
    if ai_placements:
        for ov in ai_placements:
            if (ov.row, ov.col) in deployed_rcs:
                continue
            if not (0 <= ov.row < cache.rows and 0 <= ov.col < cache.cols):
                continue
            oz = cache.elev_cache.get((ov.row, ov.col), 0.0) + 0.02
            accent = _role_accent_color(ov.role_tag)
            painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 16))
            painter.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 85), 1.2, Qt.DotLine))
            painter.drawPolygon(cam.tile_quad(ov.col, ov.row, oz, inset=0.14))

    # 2) Owner-to-summon dashed tethers for currently deployed tokens
    for a in allies:
        if not a.is_token:
            continue
        owner_rc = getattr(a, "owner_rc", None)
        if owner_rc is None or owner_rc not in deployed_rcs:
            continue
        orow, ocol = int(owner_rc[0]), int(owner_rc[1])
        ar, ac = int(a.row), int(a.col)
        oz = cache.elev_cache.get((orow, ocol), 0.0) + 0.14
        az = cache.elev_cache.get((ar, ac), 0.0) + 0.14
        accent = _role_accent_color(getattr(a, "role_tag", "소환수"))
        painter.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 175), 1.6, Qt.DashLine))
        painter.drawLine(cam.tile_pt(ocol + 0.5, orow + 0.5, oz), cam.tile_pt(ac + 0.5, ar + 0.5, az))

    # 3) Currently deployed allies ONLY: badge + direction + active skill glow + HP bar + nameplate
    ally_r = max(9.5, cpx * 0.27)
    bar_w = max(24.0, cpx * 0.56)
    bar_h = max(4.0, cpx * 0.09)
    lbl_font = QFont("Malgun Gothic", 8)
    lbl_font.setPixelSize(max(9, int(cpx * 0.20)))
    lbl_font.setBold(True)

    for a in allies:
        ar, ac = int(a.row), int(a.col)
        if not (0 <= ar < cache.rows and 0 <= ac < cache.cols):
            continue
        az = cache.elev_cache.get((ar, ac), 0.0) + 0.14
        pt = cam.tile_pt(ac + 0.5, ar + 0.5, az)
        role_tag = str(getattr(a, "role_tag", "") or ("소환수" if a.is_token else ""))
        accent = _role_accent_color(role_tag)
        direction = int(getattr(a, "direction", 0)) % 4
        vx, vy = DIR_VECTORS[direction]

        # Subtle skill range tint while skill is actively firing!
        ov = ov_by_rc.get((ar, ac))
        if a.skill_active and ov is not None and ov.skill_cells:
            painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 42))
            painter.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 130), 1.0, Qt.DashLine))
            for sr, sc in ov.skill_cells:
                if 0 <= sr < cache.rows and 0 <= sc < cache.cols:
                    sz = cache.elev_cache.get((sr, sc), 0.0) + 0.024
                    painter.drawPolygon(cam.tile_quad(sc, sr, sz, inset=0.06))

        a_icon_id = str(getattr(a, "icon_id", "") or (ov.icon_id if ov is not None else ""))
        ally_pix = icon_store.get_pixmap(a_icon_id, "ally") if (icon_store is not None and a_icon_id) else None
        cur_ally_r = max(11.5, cpx * (0.29 if a.is_token else 0.34)) if ally_pix is not None else ally_r

        if a.skill_active:
            glow_c = QColor("#fbbf24") if a.is_token else QColor("#38bdf8")
            painter.setBrush(QColor(glow_c.red(), glow_c.green(), glow_c.blue(), 55))
            painter.setPen(QPen(glow_c, 2.8))
            painter.drawEllipse(pt, cur_ally_r * 1.28, cur_ally_r * 1.12)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255, 200), 1.2))
            painter.drawEllipse(pt, cur_ally_r * 1.08, cur_ally_r * 0.94)

        # Operator circle badge vs Summon/Trap diamond badge (in-game icon when available, text fallback otherwise)
        if ally_pix is not None:
            rx = cur_ally_r * (1.10 if a.is_token else 1.0)
            ry = cur_ally_r * (1.04 if a.is_token else 0.90)
            _draw_clipped_unit_icon(
                painter,
                pt,
                rx,
                ry,
                ally_pix,
                QPen(accent, 2.3),
                is_diamond=a.is_token,
            )
            _draw_rim_direction_pointer(painter, pt, rx, ry, vx, vy, accent)
        else:
            if a.is_token:
                dr = ally_r * 0.90
                diamond = QPolygonF(
                    [
                        QPointF(pt.x(), pt.y() - dr),
                        QPointF(pt.x() + dr * 1.08, pt.y()),
                        QPointF(pt.x(), pt.y() + dr),
                        QPointF(pt.x() - dr * 1.08, pt.y()),
                    ]
                )
                painter.setBrush(QColor("#0b1322"))
                painter.setPen(QPen(accent, 2.2))
                painter.drawPolygon(diamond)
            else:
                painter.setBrush(QColor("#0f172a"))
                painter.setPen(QPen(accent, 2.3))
                painter.drawEllipse(pt, ally_r, ally_r * 0.86)

            # Directional chevron inside badge
            arrow_tip = cam.tile_pt(ac + 0.5 + vx * 0.22, ar + 0.5 + vy * 0.22, az + 0.01)
            arrow_l = cam.tile_pt(ac + 0.5 - vx * 0.10 - vy * 0.15, ar + 0.5 - vy * 0.10 + vx * 0.15, az + 0.01)
            arrow_r = cam.tile_pt(ac + 0.5 - vx * 0.10 + vy * 0.15, ar + 0.5 - vy * 0.10 - vx * 0.15, az + 0.01)
            painter.setBrush(accent.lighter(125))
            painter.setPen(Qt.NoPen)
            painter.drawPolygon(QPolygonF([arrow_tip, arrow_l, arrow_r]))

        # Ally HP bar below badge
        hp_ratio = max(0.0, min(1.0, float(a.hp_ratio)))
        bx = pt.x() - bar_w * 0.5
        by = pt.y() + cur_ally_r * 0.92
        painter.setPen(QPen(QColor("#0f172a"), 1.0))
        painter.setBrush(QColor(15, 23, 42, 230))
        painter.drawRoundedRect(QRectF(bx, by, bar_w, bar_h), 1.5, 1.5)
        if hp_ratio > 0.0:
            hp_col = QColor("#22c55e") if hp_ratio > 0.5 else (QColor("#f59e0b") if hp_ratio > 0.25 else QColor("#ef4444"))
            painter.setPen(Qt.NoPen)
            painter.setBrush(hp_col)
            painter.drawRoundedRect(
                QRectF(bx + 0.8, by + 0.8, max(1.5, (bar_w - 1.6) * hp_ratio), max(1.5, bar_h - 1.6)),
                1.0,
                1.0,
            )

        # Absorb barrier overlay bar (e.g., Penance) & Hit-blocking shield orbs (e.g., Mudrock, Nian)
        bar_r = max(0.0, float(getattr(a, "barrier_ratio", 0.0)))
        if bar_r > 0.0:
            bar_frac = min(1.0, bar_r)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(224, 242, 254, 215))
            painter.drawRoundedRect(
                QRectF(bx + 0.8, by - 2.6, max(2.0, (bar_w - 1.6) * bar_frac), 2.2),
                1.0,
                1.0,
            )

        # Arknights-style Skill SP / Active Duration / Ammo Gauge directly below HP bar
        has_sk = bool(getattr(a, "has_skill", False))
        ammo_left = int(getattr(a, "ammo_left", 0))
        ammo_max = int(getattr(a, "ammo_max", 0))
        sp_ratio = max(0.0, min(1.0, float(getattr(a, "sp_ratio", 0.0))))
        sk_ratio = max(0.0, min(1.0, float(getattr(a, "skill_ratio", 0.0))))
        sp_ready = bool(getattr(a, "sp_ready", False))
        is_inf_act = bool(getattr(a, "is_infinite_active", False))

        if has_sk and not a.is_token:
            sy = by + bar_h + 1.2
            sp_h = 3.8
            painter.setPen(QPen(QColor("#0f172a"), 0.9))
            painter.setBrush(QColor(15, 23, 42, 235))
            painter.drawRoundedRect(QRectF(bx, sy, bar_w, sp_h), 1.2, 1.2)

            inner_w = max(1.0, bar_w - 1.6)
            inner_h = max(1.4, sp_h - 1.4)
            if ammo_max > 0 and ammo_left > 0:
                # Active Ammo Skill: segmented orange pips for <=10 rounds (e.g. Wis'adel S3 6 rounds), else smooth bar
                if ammo_max <= 10:
                    gap = 1.0
                    seg_w = max(1.5, (inner_w - gap * (ammo_max - 1)) / ammo_max)
                    painter.setPen(Qt.NoPen)
                    for idx_a in range(ammo_max):
                        sx = bx + 0.8 + idx_a * (seg_w + gap)
                        painter.setBrush(QColor("#fb923c") if idx_a < ammo_left else QColor(51, 65, 85, 160))
                        painter.drawRoundedRect(QRectF(sx, sy + 0.7, seg_w, inner_h), 0.7, 0.7)
                else:
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor("#fb923c"))
                    painter.drawRoundedRect(
                        QRectF(bx + 0.8, sy + 0.7, max(1.5, inner_w * (ammo_left / float(ammo_max))), inner_h),
                        0.8,
                        0.8,
                    )
                # Compact ammo counter badge (e.g., "6/6")
                ammo_txt = f"{ammo_left}/{ammo_max}"
                painter.setFont(QFont("Malgun Gothic", 7, QFont.Bold))
                painter.setPen(QColor("#fdba74"))
                painter.drawText(QRectF(bx + bar_w + 2.0, sy - 3.0, 26.0, 10.0), Qt.AlignLeft | Qt.AlignVCenter, ammo_txt)
            elif is_inf_act:
                # Infinite duration skill active: solid glowing gold bar + ∞
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#facc15"))
                painter.drawRoundedRect(QRectF(bx + 0.8, sy + 0.7, inner_w, inner_h), 0.8, 0.8)
                painter.setFont(QFont("Malgun Gothic", 7, QFont.Bold))
                painter.setPen(QColor("#fde047"))
                painter.drawText(QRectF(bx + bar_w + 2.0, sy - 3.0, 14.0, 10.0), Qt.AlignLeft | Qt.AlignVCenter, "∞")
            elif a.skill_active and sk_ratio > 0.0:
                # Active timed skill: orange draining gauge
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#f97316"))
                painter.drawRoundedRect(
                    QRectF(bx + 0.8, sy + 0.7, max(1.5, inner_w * sk_ratio), inner_h),
                    0.8,
                    0.8,
                )
            elif sp_ratio > 0.0:
                # Charging SP: Arknights lime-green bar (bright glow when ready)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#bef264") if sp_ready else QColor("#84cc16"))
                painter.drawRoundedRect(
                    QRectF(bx + 0.8, sy + 0.7, max(1.5, inner_w * sp_ratio), inner_h),
                    0.8,
                    0.8,
                )

        sh_cnt = int(getattr(a, "shield_stacks", 0))
        if sh_cnt > 0:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(56, 189, 248, 225), 2.0))
            painter.drawEllipse(pt, ally_r + 3.2, ally_r + 3.2)
            for s_i in range(min(4, sh_cnt)):
                ang = -math.pi * 0.5 + (s_i - (min(4, sh_cnt) - 1) * 0.5) * 0.55
                ox = pt.x() + math.cos(ang) * (ally_r + 3.8)
                oy = pt.y() + math.sin(ang) * (ally_r + 3.8)
                painter.setBrush(QColor("#38bdf8"))
                painter.setPen(QPen(QColor("#e0f2fe"), 0.9))
                painter.drawEllipse(QPointF(ox, oy), 2.8, 2.8)

        # Compact nameplate pill above badge ONLY as text fallback when icon image is missing;
        # when icon is shown, render only a minimal deploy-order chip (#1, #2...) on the rim corner.
        d_ord = int(getattr(a, "deploy_order", 0))
        if ally_pix is not None:
            if d_ord > 0 and not a.is_token:
                ord_txt = f"#{d_ord}"
                ord_font = QFont("Malgun Gothic", 7, QFont.Bold)
                painter.setFont(ord_font)
                ofm = painter.fontMetrics()
                ow = ofm.horizontalAdvance(ord_txt) + 6
                oh = ofm.height() + 1
                ox = pt.x() - cur_ally_r * 0.95
                oy = pt.y() - cur_ally_r * 0.95
                painter.setBrush(QColor(15, 23, 42, 230))
                painter.setPen(QPen(accent, 1.0))
                painter.drawRoundedRect(QRectF(ox, oy, ow, oh), 3.0, 3.0)
                painter.setPen(QColor("#f8fafc"))
                painter.drawText(QRectF(ox, oy, ow, oh), Qt.AlignCenter, ord_txt)
        else:
            short_lbl = str(getattr(a, "label", "") or "")[:9]
            tag_lbl = f"#{d_ord} {short_lbl}" if (d_ord > 0 and not a.is_token) else short_lbl
            if tag_lbl:
                painter.setFont(lbl_font)
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(tag_lbl) + 8
                th = fm.height() + 2
                lx = pt.x() - tw * 0.5
                ly = pt.y() - ally_r * 1.10 - th - 1
                painter.setBrush(QColor(15, 23, 42, 215))
                painter.setPen(QPen(accent, 1.0))
                painter.drawRoundedRect(QRectF(lx, ly, tw, th), 3.0, 3.0)
                painter.setPen(QColor("#f8fafc"))
                painter.drawText(QRectF(lx, ly, tw, th), Qt.AlignCenter, tag_lbl)

    # 3) Live moving enemies sorted back-to-front by row
    sorted_enemies = sorted(enemies, key=lambda en: (1 if en.is_fly else 0, float(en.row), float(en.col)))
    boss_font = QFont("Malgun Gothic", 8)
    boss_font.setPixelSize(max(9, int(cpx * 0.21)))
    boss_font.setBold(True)

    for en in sorted_enemies:
        ec = float(en.col)
        er = float(en.row)
        ir = max(0, min(cache.rows - 1, int(round(er))))
        ic = max(0, min(cache.cols - 1, int(round(ec))))
        base_z = cache.elev_cache.get((ir, ic), 0.0)

        e_icon_id = str(getattr(en, "enemy_id", "") or "")
        enemy_pix = icon_store.get_pixmap(e_icon_id, "enemy") if (icon_store is not None and e_icon_id) else None

        if en.is_fly:
            # Ground shadow + vertical tether for flying drones
            sh_pt = cam.tile_pt(ec + 0.5, er + 0.5, 0.02)
            ept = cam.tile_pt(ec + 0.5, er + 0.5, 0.62)
            sh_r = max(4.5, cpx * 0.13)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 95))
            painter.drawEllipse(sh_pt, sh_r, sh_r * 0.55)
            painter.setPen(QPen(QColor(56, 189, 248, 110), 1.1, Qt.DotLine))
            painter.drawLine(sh_pt, ept)

            if enemy_pix is not None:
                rad = max(9.5, cpx * 0.24)
                _draw_clipped_unit_icon(
                    painter,
                    ept,
                    rad * 1.12,
                    rad * 0.98,
                    enemy_pix,
                    QPen(QColor("#38bdf8"), 2.0),
                    is_diamond=True,
                    opacity=0.65 if en.is_stealth else 1.0,
                )
            else:
                rad = max(7.0, cpx * 0.18)
                diamond = QPolygonF(
                    [
                        QPointF(ept.x(), ept.y() - rad),
                        QPointF(ept.x() + rad * 1.15, ept.y()),
                        QPointF(ept.x(), ept.y() + rad * 0.85),
                        QPointF(ept.x() - rad * 1.15, ept.y()),
                    ]
                )
                painter.setBrush(QColor(239, 68, 68, 220))
                painter.setPen(QPen(QColor("#38bdf8"), 1.8))
                painter.drawPolygon(diamond)
        elif en.is_boss:
            ept = cam.tile_pt(ec + 0.5, er + 0.5, base_z + 0.20)
            rad = max(13.0, cpx * 0.33) if enemy_pix is not None else max(10.5, cpx * 0.27)
            # Golden Boss outer aura
            painter.setBrush(QColor(245, 158, 11, 55))
            painter.setPen(QPen(QColor("#fbbf24"), 2.4))
            painter.drawEllipse(ept, rad * 1.24, rad * 1.08)
            if enemy_pix is not None:
                _draw_clipped_unit_icon(
                    painter,
                    ept,
                    rad,
                    rad * 0.90,
                    enemy_pix,
                    QPen(QColor("#fde68a"), 2.2),
                    is_diamond=False,
                    opacity=0.68 if en.is_stealth else 1.0,
                )
            else:
                painter.setBrush(QColor("#b91c1c"))
                painter.setPen(QPen(QColor("#fde68a"), 2.0))
                painter.drawEllipse(ept, rad, rad * 0.86)
                # Boss crown/diamond center
                cr = rad * 0.42
                painter.setBrush(QColor("#fef08a"))
                painter.setPen(Qt.NoPen)
                painter.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(ept.x(), ept.y() - cr),
                            QPointF(ept.x() + cr, ept.y()),
                            QPointF(ept.x(), ept.y() + cr),
                            QPointF(ept.x() - cr, ept.y()),
                        ]
                    )
                )
        else:
            ept = cam.tile_pt(ec + 0.5, er + 0.5, base_z + 0.14)
            rad = max(9.5, cpx * 0.23) if enemy_pix is not None else max(5.5, cpx * 0.155)
            # Subtle ground drop shadow
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 100))
            painter.drawEllipse(QPointF(ept.x() + 1.5, ept.y() + rad * 0.65), rad * 0.9, rad * 0.45)
            if enemy_pix is not None:
                e_pen = (
                    QPen(QColor("#e9d5ff"), 1.8, Qt.DashLine)
                    if en.is_stealth
                    else QPen(QColor("#f87171"), 1.8)
                )
                _draw_clipped_unit_icon(
                    painter,
                    ept,
                    rad,
                    rad * 0.90,
                    enemy_pix,
                    e_pen,
                    is_diamond=False,
                    opacity=0.62 if en.is_stealth else 1.0,
                )
            else:
                if en.is_stealth:
                    painter.setBrush(QColor(147, 51, 234, 155))
                    painter.setPen(QPen(QColor("#e9d5ff"), 1.6, Qt.DashLine))
                else:
                    painter.setBrush(QColor("#dc2626"))
                    painter.setPen(QPen(QColor("#fecaca"), 1.5))
                painter.drawEllipse(ept, rad, rad * 0.85)

        # Enemy HP bar right above marker (white/gold pulsing invulnerable ring during Phase 2 revive)
        is_rev = bool(getattr(en, "is_reviving", False))
        if is_rev:
            painter.setBrush(QColor(254, 240, 138, 65))
            painter.setPen(QPen(QColor("#f8fafc"), 2.2, Qt.DashLine))
            painter.drawEllipse(ept, rad * 1.58, rad * 1.38)

        eb_w = max(32.0, cpx * 0.72) if en.is_boss else max(16.0, cpx * 0.36)
        eb_h = 5.0 if en.is_boss else 3.4
        eb_x = ept.x() - eb_w * 0.5
        eb_y = ept.y() - rad * (1.42 if en.is_boss else 1.25) - eb_h
        e_hp = max(0.0, min(1.0, float(en.hp_ratio)))
        painter.setPen(QPen(QColor("#f8fafc" if is_rev else "#0f172a"), 1.0 if is_rev else 0.9))
        painter.setBrush(QColor(15, 23, 42, 225))
        painter.drawRect(QRectF(eb_x, eb_y, eb_w, eb_h))
        if is_rev:
            painter.setFont(QFont("Malgun Gothic", 7, QFont.Bold))
            painter.setPen(QColor("#fef08a"))
            painter.drawText(QRectF(eb_x - 8.0, eb_y - 12.0, eb_w + 16.0, 11.0), Qt.AlignCenter, "2P 무적")
        if e_hp > 0.0:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#f59e0b") if en.is_boss else QColor("#f87171"))
            painter.drawRect(QRectF(eb_x + 0.7, eb_y + 0.7, max(1.0, (eb_w - 1.4) * e_hp), max(1.0, eb_h - 1.4)))

        # Text nameplate fallback ONLY when enemy icon image is unavailable
        if enemy_pix is None and en.name:
            if en.is_boss:
                painter.setFont(boss_font)
                fm = painter.fontMetrics()
                lbl = en.name[:10]
                tw = fm.horizontalAdvance(lbl) + 10
                th = fm.height() + 3
                lx = ept.x() - tw * 0.5
                ly = eb_y - th - 2
                painter.setBrush(QColor(127, 29, 29, 225))
                painter.setPen(QPen(QColor("#fbbf24"), 1.0))
                painter.drawRoundedRect(QRectF(lx, ly, tw, th), 3.0, 3.0)
                painter.setPen(QColor("#fef08a"))
                painter.drawText(QRectF(lx, ly, tw, th), Qt.AlignCenter, lbl)
            elif cpx >= 34.0:
                en_font = QFont("Malgun Gothic", 7, QFont.Bold)
                painter.setFont(en_font)
                fm = painter.fontMetrics()
                lbl = en.name[:6]
                tw = fm.horizontalAdvance(lbl) + 6
                th = fm.height() + 1
                lx = ept.x() - tw * 0.5
                ly = eb_y - th - 1.5
                painter.setBrush(QColor(69, 10, 10, 210))
                painter.setPen(QPen(QColor("#f87171"), 0.9))
                painter.drawRoundedRect(QRectF(lx, ly, tw, th), 2.5, 2.5)
                painter.setPen(QColor("#fee2e2"))
                painter.drawText(QRectF(lx, ly, tw, th), Qt.AlignCenter, lbl)

    # 3.5) Enemy Splash / AoE Blast Rings (3D perspective ground circles)
    blasts = getattr(sim_frame, "blasts", ())
    for bl in blasts:
        bc = float(getattr(bl, "col", 0.0))
        br = float(getattr(bl, "row", 0.0))
        brad = max(0.6, float(getattr(bl, "radius", 1.2)))
        is_arts = bool(getattr(bl, "is_arts", False))
        ir = max(0, min(cache.rows - 1, int(round(br))))
        ic = max(0, min(cache.cols - 1, int(round(bc))))
        bz = cache.elev_cache.get((ir, ic), 0.0) + 0.05
        ring_pts = [
            cam.tile_pt(
                bc + 0.5 + math.cos(2.0 * math.pi * k / 24.0) * brad,
                br + 0.5 + math.sin(2.0 * math.pi * k / 24.0) * brad,
                bz,
            )
            for k in range(24)
        ]
        ring_poly = QPolygonF(ring_pts)
        fill_c = QColor(168, 85, 247, 58) if is_arts else QColor(249, 115, 22, 62)
        edge_c = QColor("#c084fc") if is_arts else QColor("#fb923c")
        painter.setBrush(fill_c)
        painter.setPen(QPen(edge_c, 2.2, Qt.DashLine))
        painter.drawPolygon(ring_poly)
        # Inner bright shockwave core
        core_pt = cam.tile_pt(bc + 0.5, br + 0.5, bz + 0.04)
        cr = max(4.5, cpx * 0.16)
        painter.setBrush(QColor(edge_c.red(), edge_c.green(), edge_c.blue(), 145))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(core_pt, cr, cr * 0.85)

    # 4) Top-left translucent Battle HUD pill (with live deploy slot & next queued operator!)
    t_sec = float(getattr(sim_frame, "time_sec", 0.0))
    dp_val = int(float(getattr(sim_frame, "dp", 0.0)))
    lp_val = int(getattr(sim_frame, "life_points", 0))
    k_val = int(getattr(sim_frame, "killed", 0))
    tot_val = int(getattr(sim_frame, "total_enemies", 0))
    d_used = int(getattr(sim_frame, "deploy_used", len(allies)))
    d_lim = int(getattr(sim_frame, "deploy_limit", 8))
    nxt_lbl = str(getattr(sim_frame, "next_deploy_label", "") or "")
    nxt_cost = int(getattr(sim_frame, "next_deploy_cost", 0))
    ret_cnt = int(getattr(sim_frame, "retreat_count", 0))
    raw_cds = tuple(getattr(sim_frame, "cooldowns", ()) or ())
    if nxt_lbl:
        nxt_part = f"   |   다음: {nxt_lbl} (DP {nxt_cost})"
    elif raw_cds:
        nxt_part = f"   |   재배치 대기: {raw_cds[0][0]} ({raw_cds[0][1]:.0f}s)"
    else:
        nxt_part = "   |   배치 완료"
    ret_part = f"   |   퇴각 {ret_cnt}" if ret_cnt > 0 else ""
    hud_text = (
        f"SIM {t_sec:5.1f}s   |   DP {dp_val:2d}   |   배치 {d_used}/{d_lim}"
        f"   |   HP {lp_val}   |   처치 {k_val}/{tot_val}{ret_part}{nxt_part}"
    )
    hud_font = QFont("Malgun Gothic", 10)
    hud_font.setBold(True)
    painter.setFont(hud_font)
    fm = painter.fontMetrics()
    hw = fm.horizontalAdvance(hud_text) + 28
    hh = fm.height() + 12
    hud_rect = QRectF(14.0, 14.0, hw, hh)
    painter.setBrush(QColor(15, 23, 42, 222))
    painter.setPen(QPen(QColor("#38bdf8"), 1.5))
    painter.drawRoundedRect(hud_rect, 7.0, 7.0)
    painter.setPen(QColor("#e0f2fe"))
    painter.drawText(hud_rect, Qt.AlignCenter, hud_text)

    if raw_cds:
        cd_text = "재배치 쿨: " + "  ·  ".join(f"{lbl} {sec:.1f}s" for lbl, sec in raw_cds[:4])
        cd_font = QFont("Malgun Gothic", 9)
        cd_font.setBold(True)
        painter.setFont(cd_font)
        cd_fm = painter.fontMetrics()
        cw = cd_fm.horizontalAdvance(cd_text) + 22
        ch = cd_fm.height() + 8
        cd_rect = QRectF(14.0, 14.0 + hh + 6.0, cw, ch)
        painter.setBrush(QColor(30, 27, 46, 215))
        painter.setPen(QPen(QColor("#f59e0b"), 1.2))
        painter.drawRoundedRect(cd_rect, 6.0, 6.0)
        painter.setPen(QColor("#fde68a"))
        painter.drawText(cd_rect, Qt.AlignCenter, cd_text)


class InteractiveMapCanvas(QWidget):
    """Full interactive 3D perspective tactical map canvas supporting exact 3D polygon
    hover/click selection, route highlighting, right-click deployment markers, zoom & pan,
    and Arknights-style drag-and-drop operator placement + directional aiming.
    """

    tile_hovered = pyqtSignal(str)
    tile_selected = pyqtSignal(object, int, int)  # StageTileCell | None, route_hits, marker_dir
    markers_changed = pyqtSignal(int)
    operator_placement_committed = pyqtSignal(str, int, int, int)  # loadout_id, row, col, dir
    operator_retreat_requested = pyqtSignal(int, int)  # row, col
    placement_cancelled = pyqtSignal()
    _icon_ready_signal = pyqtSignal(str, str)  # (icon_id, kind) thread-safe UI refresh

    _RETREAT_BTN_W: float = 72.0
    _RETREAT_BTN_H: float = 26.0

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._layout: StageMapLayout | None = None
        self._pitch_deg: float = DEFAULT_PITCH_DEG
        self._show_routes: bool = True
        self._show_coords: bool = False
        self._zoom: float = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._hit_polys: list[tuple[int, int, QPolygonF]] = []
        self._static_cache: _StaticMapCache | None = None
        self._hover_rc: tuple[int, int] | None = None
        self._selected_rc: tuple[int, int] | None = None
        self._placed_markers: dict[tuple[int, int], int] = {}
        self._ai_placements: tuple[AiPlacementOverlay, ...] = ()
        self._range_display_mode: str = "smart"
        self._pattern_highlights: tuple[tuple[int, int], ...] = ()
        self._danger_map: object | None = None
        self._show_danger_zones: bool = False
        self._sim_frame: object | None = None
        self._tile_info: Mapping[str, Mapping[str, object]] | None = None
        self._panning = False
        self._pan_last = QPointF(0.0, 0.0)

        # In-game unit icon store (async cached PNGs from ArknightsGameResource with text fallback)
        self._icon_revision: int = 0
        self._icon_store = _UnitIconPixmapStore(get_default_unit_icon_cache())
        self._icon_ready_signal.connect(self._on_icon_ready)
        self._icon_cb = self._emit_icon_ready_from_worker
        self._icon_store.disk_cache.add_listener(self._icon_cb)

        # Arknights-style drag-and-drop & direction aiming state
        self._drag_validator: Callable[[str, int, int], tuple[bool, str]] | None = None
        self._range_previewer: Callable[
            [str, int, int, int], tuple[list[tuple[int, int]], list[tuple[int, int]], str]
        ] | None = None
        self._placed_lookup: Callable[[int, int], str | None] | None = None

        self._drag_loadout_id: str | None = None
        self._drag_valid_tiles: set[tuple[int, int]] = set()
        self._drag_hover_rc: tuple[int, int] | None = None
        self._drag_label: str = ""

        self._aim_loadout_id: str | None = None
        self._aim_rc: tuple[int, int] | None = None
        self._aim_dir: int = 0
        self._aim_dragging: bool = False
        self._aim_mouse_pos: QPointF | None = None
        self._aim_base_cells: tuple[tuple[int, int], ...] = ()
        self._aim_skill_cells: tuple[tuple[int, int], ...] = ()
        self._aim_label: str = ""
        self._press_placed_info: tuple[str, int, int, QPointF] | None = None

        # Floating retreat button state for a clicked deployed operator/token
        self._retreat_popup_rc: tuple[int, int] | None = None
        self._retreat_btn_rect: QRectF | None = None
        self._retreat_btn_hovered: bool = False

        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(360, 260)
        self.setCursor(Qt.PointingHandCursor)

    def _emit_icon_ready_from_worker(self, icon_id: str, kind: str) -> None:
        try:
            self._icon_ready_signal.emit(icon_id, kind)
        except RuntimeError:
            pass

    def _on_icon_ready(self, icon_id: str, kind: str) -> None:
        self._icon_store.invalidate(icon_id, kind)
        self._icon_revision += 1
        self.update()

    def set_unit_icon_cache(self, cache: UnitIconCache) -> None:
        """Replace the backing `UnitIconCache` (useful for custom cache dirs or offline tests)."""
        self._icon_store.disk_cache.remove_listener(self._icon_cb)
        self._icon_store = _UnitIconPixmapStore(cache)
        self._icon_store.disk_cache.add_listener(self._icon_cb)
        self._icon_revision += 1
        self.update()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._icon_store.disk_cache.remove_listener(self._icon_cb)
        super().closeEvent(event)

    def set_loadout_drag_callbacks(
        self,
        validator: Callable[[str, int, int], tuple[bool, str]] | None,
        range_previewer: Callable[
            [str, int, int, int], tuple[list[tuple[int, int]], list[tuple[int, int]], str]
        ]
        | None,
        placed_lookup: Callable[[int, int], str | None] | None = None,
    ) -> None:
        self._drag_validator = validator
        self._range_previewer = range_previewer
        self._placed_lookup = placed_lookup

    def is_aiming(self) -> bool:
        return self._aim_loadout_id is not None and self._aim_rc is not None

    def dismiss_retreat_popup(self) -> None:
        had_popup = (
            self._retreat_popup_rc is not None
            or self._retreat_btn_rect is not None
            or self._retreat_btn_hovered
        )
        self._retreat_popup_rc = None
        self._retreat_btn_rect = None
        self._retreat_btn_hovered = False
        if had_popup:
            self.update()

    def _compute_retreat_button_rect(
        self, cache: _StaticMapCache | None = None
    ) -> QRectF | None:
        """Compute screen rect for the floating '✕ 퇴각' button near the clicked unit."""
        if (
            self._retreat_popup_rc is None
            or self._sim_frame is not None
            or self._drag_loadout_id is not None
            or self.is_aiming()
        ):
            return None
        r, c = self._retreat_popup_rc
        if self.get_ai_overlay_at(r, c) is None:
            return None
        active_cache = cache if cache is not None else self._static_cache
        if active_cache is None:
            return None
        tz = active_cache.elev_cache.get((r, c), 0.0)
        ctr = active_cache.cam.tile_pt(c + 0.5, r + 0.5, tz + 0.08)
        bw, bh = self._RETREAT_BTN_W, self._RETREAT_BTN_H
        x = ctr.x() + 26.0
        y = ctr.y() - bh - 14.0
        # Flip to left/below near viewport edges so the button never covers the unit icon
        if x + bw > float(self.width()) - 8.0:
            x = ctr.x() - 26.0 - bw
        if y < 8.0:
            y = ctr.y() + 22.0
        return self._clamp_badge_rect(x, y, bw, bh)

    def cancel_aiming(self) -> None:
        was_aiming = self.is_aiming()
        self._aim_loadout_id = None
        self._aim_rc = None
        self._aim_dir = 0
        self._aim_dragging = False
        self._aim_mouse_pos = None
        self._aim_base_cells = ()
        self._aim_skill_cells = ()
        self._aim_label = ""
        self._press_placed_info = None
        self._clear_drag_state()
        self._retreat_popup_rc = None
        self._retreat_btn_rect = None
        self._retreat_btn_hovered = False
        if was_aiming:
            self.placement_cancelled.emit()
        self.update()

    def _clear_drag_state(self) -> None:
        self._drag_loadout_id = None
        self._drag_valid_tiles.clear()
        self._drag_hover_rc = None
        self._drag_label = ""

    def _begin_aiming(
        self,
        loadout_id: str,
        row: int,
        col: int,
        *,
        initial_dir: int = 0,
        dragging: bool = False,
    ) -> None:
        self._clear_drag_state()
        self._retreat_popup_rc = None
        self._retreat_btn_rect = None
        self._retreat_btn_hovered = False
        self._aim_loadout_id = loadout_id
        self._aim_rc = (row, col)
        self._aim_dir = int(initial_dir) % 4
        self._aim_dragging = dragging
        self._aim_mouse_pos = None
        self._selected_rc = (row, col)
        self._refresh_aim_preview()
        self.setFocus()
        self.tile_hovered.emit(
            f"[배치 방향 지정] {self._aim_label} — 원하는 방향으로 드래그 후 놓거나 클릭하세요 (우클릭/Esc 취소)"
        )
        self.update()

    def _refresh_aim_preview(self) -> None:
        if self._aim_loadout_id is None or self._aim_rc is None or self._range_previewer is None:
            self._aim_base_cells = ()
            self._aim_skill_cells = ()
            return
        r, c = self._aim_rc
        b_cells, s_cells, label = self._range_previewer(self._aim_loadout_id, r, c, self._aim_dir)
        self._aim_base_cells = tuple(b_cells)
        self._aim_skill_cells = tuple(s_cells)
        self._aim_label = label

    def _aim_center_screen(self) -> QPointF | None:
        if self._aim_rc is None or self._static_cache is None:
            return None
        r, c = self._aim_rc
        tz = self._static_cache.elev_cache.get((r, c), 0.0)
        return self._static_cache.cam.tile_pt(c + 0.5, r + 0.5, tz + 0.06)

    def _clamp_badge_rect(self, x: float, y: float, tw: float, th: float, margin: float = 6.0) -> QRectF:
        """Keep floating badge rectangles inside the visible canvas bounds."""
        max_x = max(margin, float(self.width()) - tw - margin)
        max_y = max(margin, float(self.height()) - th - margin)
        cx = max(margin, min(x, max_x))
        cy = max(margin, min(y, max_y))
        return QRectF(cx, cy, tw, th)

    def _direction_from_delta(self, dx: float, dy: float) -> int:
        # Screen coords: +x=Right(0), +y=Down(1), -x=Left(2), -y=Up(3)
        if abs(dx) >= abs(dy):
            return 0 if dx >= 0.0 else 2
        return 1 if dy >= 0.0 else 3

    def _commit_aiming(self) -> None:
        if not self.is_aiming():
            return
        lid = self._aim_loadout_id
        r, c = self._aim_rc  # type: ignore[misc]
        d_idx = int(self._aim_dir) % 4
        self._aim_loadout_id = None
        self._aim_rc = None
        self._aim_dragging = False
        self._aim_mouse_pos = None
        self._aim_base_cells = ()
        self._aim_skill_cells = ()
        self._aim_label = ""
        self._press_placed_info = None
        if lid is not None:
            self.operator_placement_committed.emit(lid, r, c, d_idx)
        self.update()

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
            # Prefetch enemy icons in background so live sim playback shows them immediately
            enemy_ids = [(e.enemy_id, "enemy") for e in stage.enemies.entries if e.enemy_id]
            if enemy_ids:
                self._icon_store.disk_cache.prefetch(enemy_ids)
        else:
            self._layout = stage
        self._hover_rc = None
        self._selected_rc = None
        self._placed_markers.clear()
        self._ai_placements = ()
        self._pattern_highlights = ()
        self._danger_map = None
        self._sim_frame = None
        self._aim_loadout_id = None
        self._aim_rc = None
        self._aim_dragging = False
        self._aim_base_cells = ()
        self._aim_skill_cells = ()
        self._press_placed_info = None
        self._retreat_popup_rc = None
        self._retreat_btn_rect = None
        self._retreat_btn_hovered = False
        self._clear_drag_state()
        self._hit_polys.clear()
        self._static_cache = None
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

    def set_ai_placements(self, placements: list[AiPlacementOverlay | tuple]) -> None:
        """Overlay recommended AI operators & their exact 3D attack/skill range tiles."""
        self._ai_placements = tuple(_coerce_ai_overlay(p) for p in placements)
        if self._retreat_popup_rc is not None and self.get_ai_overlay_at(*self._retreat_popup_rc) is None:
            self._retreat_popup_rc = None
            self._retreat_btn_rect = None
            self._retreat_btn_hovered = False
        ally_ids = [(ov.icon_id, "ally") for ov in self._ai_placements if ov.icon_id]
        if ally_ids:
            self._icon_store.disk_cache.prefetch(ally_ids)
        self.update()

    def set_range_display_mode(self, mode: str) -> None:
        if mode not in ("smart", "focused", "off"):
            mode = "smart"
        self._range_display_mode = mode
        self.update()

    def get_ai_overlay_at(self, row: int, col: int) -> AiPlacementOverlay | None:
        token_hit: AiPlacementOverlay | None = None
        for ov in self._ai_placements:
            if ov.row == row and ov.col == col:
                if not ov.is_token:
                    return ov
                if token_hit is None:
                    token_hit = ov
        return token_hit

    def clear_ai_placements(self) -> None:
        if not self._ai_placements:
            return
        self._ai_placements = ()
        self._retreat_popup_rc = None
        self._retreat_btn_rect = None
        self._retreat_btn_hovered = False
        self.update()

    def set_pattern_highlights(self, cells: list[tuple[int, int]]) -> None:
        """Highlight matched 3x3 / 4x3 motif tiles `(row, col)` on the 3D map."""
        self._pattern_highlights = tuple(sorted(set(cells)))
        self.update()

    def clear_pattern_highlights(self) -> None:
        if not self._pattern_highlights:
            return
        self._pattern_highlights = ()
        self.update()

    def set_danger_map(self, danger_map: object | None) -> None:
        """Attach a computed `StageDangerMap` for 3D Danger Zone heatmap rendering."""
        self._danger_map = danger_map
        self.update()

    def set_show_danger_zones(self, show: bool) -> None:
        self._show_danger_zones = bool(show)
        self.update()

    def set_sim_frame(self, sim_frame: object | None) -> None:
        """Set or clear the active battle simulation frame snapshot for live 3D playback."""
        self._sim_frame = sim_frame
        if sim_frame is not None:
            self._retreat_popup_rc = None
            self._retreat_btn_rect = None
            self._retreat_btn_hovered = False
        self.update()

    def clear_sim_frame(self) -> None:
        if self._sim_frame is None:
            return
        self._sim_frame = None
        self.update()

    def select_tile(self, row: int, col: int) -> None:
        if self._layout is None:
            return
        rows = len(self._layout.tile_grid)
        cols = len(self._layout.tile_grid[0]) if rows else 0
        if 0 <= row < rows and 0 <= col < cols:
            self._selected_rc = (row, col)
            if self._retreat_popup_rc is not None and self._retreat_popup_rc != (row, col):
                self._retreat_popup_rc = None
                self._retreat_btn_rect = None
                self._retreat_btn_hovered = False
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
            painter.fillRect(self.rect(), QColor("#09090c"))
            painter.setPen(QColor("#78716c"))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "스테이지를 선택하면 3D 경사 인터랙티브 타일 맵이 렌더링됩니다.",
            )
            painter.end()
            return

        w, h = max(1, self.width()), max(1, self.height())
        sim_active = self._sim_frame is not None
        static_ai = () if sim_active else self._ai_placements
        cache_key = (
            w,
            h,
            self._layout.stage_id,
            round(self._pitch_deg, 2),
            round(self._zoom, 4),
            round(self._pan.x(), 1),
            round(self._pan.y(), 1),
            self._show_routes,
            self._show_coords,
            self._selected_rc,
            tuple(sorted(self._placed_markers.items())),
            static_ai,
            self._range_display_mode,
            self._pattern_highlights,
            self._icon_revision,
            len(self._layout.devices),
        )
        if self._static_cache is None or self._static_cache.key != cache_key:
            self._static_cache = _build_static_map_cache(
                w,
                h,
                self._layout,
                key=cache_key,
                pitch_deg=self._pitch_deg,
                zoom=self._zoom,
                pan=self._pan,
                show_routes=self._show_routes,
                show_coords=self._show_coords,
                selected_rc=self._selected_rc,
                placed_markers=self._placed_markers,
                ai_placements=static_ai,
                range_display_mode=self._range_display_mode,
                pattern_highlights=self._pattern_highlights,
                icon_store=self._icon_store,
            )
            self._hit_polys = self._static_cache.hit_polys

        cache = self._static_cache
        painter.setRenderHint(QPainter.Antialiasing, True)

        # 1) Blit cached ground layer (backdrop + ground tiles + shadows + ground routes)
        painter.drawPixmap(0, 0, cache.ground_pix)

        # 2) Depth-true visible highlights for GROUND & RECESSED WATER tiles (before foreground hills!)
        for rc, is_sel in ((self._hover_rc, False), (self._selected_rc, True)):
            if rc is None or (not is_sel and rc == self._selected_rc):
                continue
            r, c = rc
            if 0 <= r < cache.rows and 0 <= c < cache.cols and cache.elev_cache.get(rc, 0.0) <= 0.01:
                _draw_tile_highlight(
                    painter, cache.cam, rc, cache.elev_cache.get(rc, 0.0), is_selected=is_sel
                )

        # 3) Blit cached foreground layer (3D highland prisms + cubes + fly routes + coords + markers)
        painter.drawPixmap(0, 0, cache.fg_pix)

        # 4) Depth-true visible highlights for ELEVATED highland tiles + occluded X-ray dashed hints
        full_rect_path: QPainterPath | None = None
        for rc, is_sel in ((self._hover_rc, False), (self._selected_rc, True)):
            if rc is None or (not is_sel and rc == self._selected_rc):
                continue
            r, c = rc
            if not (0 <= r < cache.rows and 0 <= c < cache.cols):
                continue
            tz = cache.elev_cache.get(rc, 0.0)
            occluder = cache.get_occluder(rc)

            if tz > 0.01:
                if occluder.isEmpty():
                    _draw_tile_highlight(painter, cache.cam, rc, tz, is_selected=is_sel)
                else:
                    if full_rect_path is None:
                        full_rect_path = QPainterPath()
                        full_rect_path.addRect(QRectF(self.rect()))
                    painter.save()
                    painter.setClipPath(full_rect_path.subtracted(occluder))
                    _draw_tile_highlight(painter, cache.cam, rc, tz, is_selected=is_sel)
                    painter.restore()

            if not occluder.isEmpty():
                painter.save()
                painter.setClipPath(occluder)
                _draw_tile_highlight(
                    painter, cache.cam, rc, tz, is_selected=is_sel, occluded_style=True
                )
                painter.restore()

        # 4.5) Danger Zone 3D heatmap overlay (dynamic per-frame during sim, static stage map otherwise)
        if self._show_danger_zones and (self._sim_frame is not None or self._danger_map is not None):
            self._paint_danger_zones(painter, cache)

        # 5) Dynamic battle simulation overlay (live deployed ranges, enemies, ally HP/SP/skill halos, HUD)
        if self._sim_frame is not None:
            _draw_sim_frame_overlay(
                painter,
                cache,
                self._sim_frame,
                self._ai_placements,
                selected_rc=self._selected_rc,
                range_display_mode=self._range_display_mode,
                icon_store=self._icon_store,
            )

        # 6) Arknights-style Drag-and-Drop valid tile glow, Direction Aiming Reticle, or Retreat action pill
        if self._drag_loadout_id is not None:
            self._retreat_btn_rect = None
            self._paint_drag_overlay(painter, cache)
        elif self.is_aiming():
            self._retreat_btn_rect = None
            self._paint_aim_overlay(painter, cache)
        elif self._retreat_popup_rc is not None and self._sim_frame is None:
            self._paint_retreat_popup(painter, cache)
        else:
            self._retreat_btn_rect = None

        painter.end()

    def _paint_retreat_popup(self, painter: QPainter, cache: _StaticMapCache) -> None:
        """Draw floating '✕ 퇴각' tactical button beside the clicked deployed operator."""
        rect = self._compute_retreat_button_rect(cache)
        self._retreat_btn_rect = rect
        if rect is None or self._retreat_popup_rc is None:
            return
        r, c = self._retreat_popup_rc
        tz = cache.elev_cache.get((r, c), 0.0)
        ctr = cache.cam.tile_pt(c + 0.5, r + 0.5, tz + 0.08)

        painter.save()
        # Subtle connector line between unit halo and retreat button
        anchor_x = rect.left() if rect.center().x() >= ctr.x() else rect.right()
        anchor_y = rect.center().y()
        painter.setPen(QPen(QColor(248, 113, 113, 185), 1.5))
        painter.drawLine(ctr, QPointF(anchor_x, anchor_y))

        # Drop shadow
        shadow_rect = QRectF(rect.x(), rect.y() + 2.0, rect.width(), rect.height())
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 120))
        painter.drawRoundedRect(shadow_rect, 6.0, 6.0)

        # Action pill
        if self._retreat_btn_hovered:
            bg = QColor("#dc2626")
            border = QColor("#fecaca")
            border_w = 2.0
            fg = QColor("#ffffff")
        else:
            bg = QColor(127, 29, 29, 240)
            border = QColor("#f87171")
            border_w = 1.7
            fg = QColor("#fef2f2")

        painter.setBrush(bg)
        painter.setPen(QPen(border, border_w))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        font = QFont("Malgun Gothic", 9, QFont.Bold)
        painter.setFont(font)
        painter.setPen(fg)
        painter.drawText(rect, Qt.AlignCenter, "✕ 퇴각")
        painter.restore()

    def _paint_danger_zones(self, painter: QPainter, cache: _StaticMapCache) -> None:
        cam = cache.cam
        # Dynamic live Danger Zone during battle simulation playback!
        if self._sim_frame is not None:
            dyn_cells = getattr(self._sim_frame, "danger_cells", ())
            if not dyn_cells:
                return
            painter.save()
            top_spots: list[tuple[float, int, int]] = []
            for r, c, th_n, ex_n in dyn_cells:
                if not (0 <= r < cache.rows and 0 <= c < cache.cols):
                    continue
                val = max(float(th_n), float(ex_n) * 0.9)
                if val < 0.24:
                    continue
                tz = cache.elev_cache.get((r, c), 0.0)
                poly = cam.tile_quad(c, r, tz + 0.020, inset=0.04)
                if val >= 0.78:
                    painter.setBrush(QColor(239, 68, 68, 128))
                    painter.setPen(QPen(QColor(248, 113, 113, 235), 2.1, Qt.DashLine))
                    top_spots.append((val, r, c))
                elif val >= 0.50:
                    painter.setBrush(QColor(249, 115, 22, 92))
                    painter.setPen(QPen(QColor(251, 146, 60, 195), 1.5))
                    top_spots.append((val, r, c))
                else:
                    painter.setBrush(QColor(245, 158, 11, 56))
                    painter.setPen(QPen(QColor(251, 191, 36, 135), 1.1))
                painter.drawPolygon(poly)

            # Badge on top 3 dynamic hotspots right now
            top_spots.sort(key=lambda x: x[0], reverse=True)
            font = QFont("Malgun Gothic", 8, QFont.Bold)
            painter.setFont(font)
            placed_badges: list[tuple[int, int]] = []
            for val, r, c in top_spots:
                if len(placed_badges) >= 3:
                    break
                if any(abs(r - pr) + abs(c - pc) <= 1 for pr, pc in placed_badges):
                    continue
                placed_badges.append((r, c))
                tz = cache.elev_cache.get((r, c), 0.0)
                ctr = cam.tile_pt(c + 0.5, r + 0.5, tz + 0.14)
                txt = "⚠ 극심" if val >= 0.78 else "⚠ 위험"
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(txt) + 10
                th = fm.height() + 4
                rect = self._clamp_badge_rect(ctr.x() - tw / 2.0, ctr.y() - th / 2.0, tw, th)
                b_col = QColor("#ef4444") if val >= 0.78 else QColor("#f97316")
                painter.setBrush(QColor(15, 23, 42, 225))
                painter.setPen(QPen(b_col, 1.4))
                painter.drawRoundedRect(rect, 4.0, 4.0)
                painter.setPen(QColor("#fef2f2"))
                painter.drawText(rect, Qt.AlignCenter, txt)
            painter.restore()
            return

        dmap = self._danger_map
        if dmap is None:
            return
        painter.save()
        for r in range(cache.rows):
            for c in range(cache.cols):
                val = float(dmap.combined_at(r, c))
                if val < 0.30:
                    continue
                tz = cache.elev_cache.get((r, c), 0.0)
                poly = cam.tile_quad(c, r, tz + 0.022, inset=0.04)
                if val >= 0.80:
                    painter.setBrush(QColor(239, 68, 68, 118))
                    painter.setPen(QPen(QColor(248, 113, 113, 225), 2.0, Qt.DashLine))
                elif val >= 0.55:
                    painter.setBrush(QColor(249, 115, 22, 85))
                    painter.setPen(QPen(QColor(251, 146, 60, 185), 1.5))
                else:
                    painter.setBrush(QColor(245, 158, 11, 52))
                    painter.setPen(QPen(QColor(251, 191, 36, 130), 1.1))
                painter.drawPolygon(poly)

        # Draw crisp hotspot badges on top 4 highest-danger zones
        font = QFont("Malgun Gothic", 8, QFont.Bold)
        painter.setFont(font)
        for hs in getattr(dmap, "hotspots", ())[:4]:
            if hs.combined < 0.58:
                continue
            tz = cache.elev_cache.get((hs.row, hs.col), 0.0)
            ctr = cam.tile_pt(hs.col + 0.5, hs.row + 0.5, tz + 0.12)
            txt = f"⚠ {hs.level_kr}"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(txt) + 10
            th = fm.height() + 4
            rect = self._clamp_badge_rect(ctr.x() - tw / 2.0, ctr.y() - th / 2.0, tw, th)
            b_col = QColor("#ef4444") if hs.combined >= 0.80 else QColor("#f97316")
            painter.setBrush(QColor(15, 23, 42, 225))
            painter.setPen(QPen(b_col, 1.4))
            painter.drawRoundedRect(rect, 4.0, 4.0)
            painter.setPen(QColor("#fef2f2"))
            painter.drawText(rect, Qt.AlignCenter, txt)
        painter.restore()

    def _paint_drag_overlay(self, painter: QPainter, cache: _StaticMapCache) -> None:
        cam = cache.cam
        # Highlight all legal deployable tiles in Arknights-style emerald glow
        painter.save()
        for r, c in self._drag_valid_tiles:
            tz = cache.elev_cache.get((r, c), 0.0)
            poly = cam.tile_quad(c, r, tz + 0.025, inset=0.04)
            painter.setBrush(QColor(34, 197, 94, 52))
            painter.setPen(QPen(QColor(74, 222, 128, 175), 1.6))
            painter.drawPolygon(poly)

        if self._drag_hover_rc is not None:
            hr, hc = self._drag_hover_rc
            tz = cache.elev_cache.get((hr, hc), 0.0)
            is_ok = (hr, hc) in self._drag_valid_tiles
            poly = cam.tile_quad(hc, hr, tz + 0.04, inset=0.015)
            if is_ok:
                painter.setBrush(QColor(34, 197, 94, 120))
                painter.setPen(QPen(QColor("#4ade80"), 3.0))
            else:
                painter.setBrush(QColor(239, 68, 68, 105))
                painter.setPen(QPen(QColor("#f87171"), 2.6))
            painter.drawPolygon(poly)

            ctr = cam.tile_pt(hc + 0.5, hr + 0.5, tz + 0.14)
            badge_txt = f"{self._drag_label} · 드롭하여 방향 지정" if is_ok else f"{self._drag_label} · 배치 불가"
            font = QFont("Malgun Gothic", 9, QFont.Bold)
            painter.setFont(font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(badge_txt) + 16
            th = fm.height() + 8
            rect = self._clamp_badge_rect(ctr.x() - tw / 2.0, ctr.y() - th - 12.0, tw, th)
            painter.setBrush(QColor(15, 23, 42, 230))
            painter.setPen(QPen(QColor("#4ade80" if is_ok else "#f87171"), 1.5))
            painter.drawRoundedRect(rect, 5.0, 5.0)
            painter.setPen(QColor("#f8fafc"))
            painter.drawText(rect, Qt.AlignCenter, badge_txt)
        painter.restore()

    def _paint_aim_overlay(self, painter: QPainter, cache: _StaticMapCache) -> None:
        if self._aim_rc is None:
            return
        cam = cache.cam
        ar, ac = self._aim_rc
        base_set = set(self._aim_base_cells)

        painter.save()
        # 1) Live 3D skill-only extra range tiles (amber dashed)
        for rr, cc in self._aim_skill_cells:
            if (rr, cc) in base_set or not (0 <= rr < cache.rows and 0 <= cc < cache.cols):
                continue
            tz = cache.elev_cache.get((rr, cc), 0.0)
            poly = cam.tile_quad(cc, rr, tz + 0.032, inset=0.05)
            painter.setBrush(QColor(251, 191, 36, 70))
            pen = QPen(QColor(251, 191, 36, 215), 1.8, Qt.DashLine)
            painter.setPen(pen)
            painter.drawPolygon(poly)

        # 2) Live 3D base attack range tiles (bright cyan)
        for rr, cc in self._aim_base_cells:
            if not (0 <= rr < cache.rows and 0 <= cc < cache.cols):
                continue
            tz = cache.elev_cache.get((rr, cc), 0.0)
            poly = cam.tile_quad(cc, rr, tz + 0.036, inset=0.04)
            painter.setBrush(QColor(56, 189, 248, 95))
            painter.setPen(QPen(QColor(125, 211, 252, 230), 2.0))
            painter.drawPolygon(poly)

        # 3) Anchor tile highlight + Arknights-style 4-way aiming reticle
        tz_a = cache.elev_cache.get((ar, ac), 0.0)
        a_poly = cam.tile_quad(ac, ar, tz_a + 0.045, inset=0.015)
        painter.setBrush(QColor(244, 114, 182, 110))
        painter.setPen(QPen(QColor("#f472b6"), 3.0))
        painter.drawPolygon(a_poly)

        ctr = cam.tile_pt(ac + 0.5, ar + 0.5, tz_a + 0.06)
        ring_r = 46.0
        painter.setBrush(QColor(15, 23, 42, 155))
        painter.setPen(QPen(QColor(56, 189, 248, 220), 2.0))
        painter.drawEllipse(ctr, ring_r, ring_r)

        # Draw 4 directional arrows around the ring
        arrows = ((0, 1.0, 0.0, "→"), (1, 0.0, 1.0, "↓"), (2, -1.0, 0.0, "←"), (3, 0.0, -1.0, "↑"))
        f_arr = QFont("Malgun Gothic", 12, QFont.Bold)
        painter.setFont(f_arr)
        for d_idx, vx, vy, sym in arrows:
            pt = QPointF(ctr.x() + vx * (ring_r - 14.0), ctr.y() + vy * (ring_r - 14.0))
            is_cur = d_idx == self._aim_dir
            if is_cur:
                painter.setBrush(QColor("#38bdf8"))
                painter.setPen(QPen(QColor("#f8fafc"), 1.6))
                painter.drawEllipse(pt, 12.0, 12.0)
                painter.setPen(QColor("#0f172a"))
            else:
                painter.setPen(QColor(148, 163, 184, 200))
            painter.drawText(QRectF(pt.x() - 12, pt.y() - 12, 24, 24), Qt.AlignCenter, sym)

        # Guide ray toward cursor if dragging
        if self._aim_mouse_pos is not None:
            painter.setPen(QPen(QColor(56, 189, 248, 180), 2.0, Qt.DashLine))
            painter.drawLine(ctr, self._aim_mouse_pos)

        # Floating status badge above reticle
        dir_txt = DIR_LABELS[self._aim_dir % 4]
        badge = f"{self._aim_label} · {dir_txt}  (드래그/클릭 확정 · 우클릭/Esc 취소)"
        f_lbl = QFont("Malgun Gothic", 9, QFont.Bold)
        painter.setFont(f_lbl)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(badge) + 18
        th = fm.height() + 8
        rect = self._clamp_badge_rect(ctr.x() - tw / 2.0, ctr.y() - ring_r - th - 10.0, tw, th)
        painter.setBrush(QColor(15, 23, 42, 235))
        painter.setPen(QPen(QColor("#38bdf8"), 1.6))
        painter.drawRoundedRect(rect, 5.0, 5.0)
        painter.setPen(QColor("#f8fafc"))
        painter.drawText(rect, Qt.AlignCenter, badge)
        painter.restore()

    # ------------------------------------------------------------------ Drag & Drop Events
    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._layout is None or not event.mimeData().hasFormat(LOADOUT_MIME_TYPE):
            event.ignore()
            return
        lid = bytes(event.mimeData().data(LOADOUT_MIME_TYPE)).decode("utf-8", errors="ignore").strip()
        if not lid or self._drag_validator is None:
            event.ignore()
            return
        self.cancel_aiming()
        self._drag_loadout_id = lid
        self._drag_valid_tiles.clear()
        self._drag_label = lid
        rows = len(self._layout.tile_grid)
        cols = len(self._layout.tile_grid[0]) if rows else 0
        for r in range(rows):
            for c in range(cols):
                ok, lbl = self._drag_validator(lid, r, c)
                if lbl:
                    self._drag_label = lbl
                if ok:
                    self._drag_valid_tiles.add((r, c))
        self._drag_hover_rc = self._hit_test(QPointF(event.pos()))
        event.acceptProposedAction()
        self.tile_hovered.emit(
            f"[드래그 배치] {self._drag_label} — 초록색 배치 가능 타일에 놓으면 방향을 지정할 수 있습니다."
        )
        self.update()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_loadout_id is None:
            event.ignore()
            return
        rc = self._hit_test(QPointF(event.pos()))
        if rc != self._drag_hover_rc:
            self._drag_hover_rc = rc
            self.update()
        if rc is not None and rc in self._drag_valid_tiles:
            event.acceptProposedAction()
        else:
            event.accept()

    def dragLeaveEvent(self, _event) -> None:  # noqa: N802
        self._clear_drag_state()
        self.update()

    def dropEvent(self, event) -> None:  # noqa: N802
        if self._drag_loadout_id is None:
            event.ignore()
            return
        lid = self._drag_loadout_id
        rc = self._hit_test(QPointF(event.pos()))
        if rc is not None and rc in self._drag_valid_tiles:
            event.acceptProposedAction()
            self._begin_aiming(lid, rc[0], rc[1], initial_dir=0, dragging=False)
        else:
            self._clear_drag_state()
            self.tile_hovered.emit("배치할 수 없는 위치입니다. 초록색으로 표시된 타일에 드롭하세요.")
            event.ignore()
            self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape:
            if self.is_aiming():
                self.cancel_aiming()
                event.accept()
                return
            if self._retreat_popup_rc is not None:
                self.dismiss_retreat_popup()
                event.accept()
                return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = QPointF(event.pos())
        if self.is_aiming():
            if event.button() == Qt.RightButton:
                self.cancel_aiming()
                return
            if event.button() == Qt.LeftButton:
                self._aim_dragging = True
                self._aim_mouse_pos = pos
                ctr = self._aim_center_screen()
                if ctr is not None:
                    dx, dy = pos.x() - ctr.x(), pos.y() - ctr.y()
                    if math.hypot(dx, dy) >= 14.0:
                        new_dir = self._direction_from_delta(dx, dy)
                        if new_dir != self._aim_dir:
                            self._aim_dir = new_dir
                            self._refresh_aim_preview()
                self.update()
                return

        # Priority 1: Check floating '✕ 퇴각' button click before tile hit-testing
        if event.button() == Qt.LeftButton and self._retreat_popup_rc is not None:
            retreat_rect = self._compute_retreat_button_rect()
            if retreat_rect is not None and retreat_rect.contains(pos):
                target_rc = self._retreat_popup_rc
                self._press_placed_info = None
                self.dismiss_retreat_popup()
                self.operator_retreat_requested.emit(target_rc[0], target_rc[1])
                return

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
            # Show floating retreat button when clicking a deployed operator/token (outside sim playback)
            if rc is not None and self._sim_frame is None and self.get_ai_overlay_at(rc[0], rc[1]) is not None:
                self._retreat_popup_rc = rc
                self._retreat_btn_hovered = False
                self._retreat_btn_rect = self._compute_retreat_button_rect()
            else:
                self._retreat_popup_rc = None
                self._retreat_btn_rect = None
                self._retreat_btn_hovered = False
            # If pressing on an already-placed operator tile, allow drag-to-reaim direction!
            self._press_placed_info = None
            if rc is not None and self._placed_lookup is not None:
                placed_lid = self._placed_lookup(rc[0], rc[1])
                if placed_lid is not None:
                    self._press_placed_info = (placed_lid, rc[0], rc[1], pos)
            self.update()
        elif event.button() == Qt.RightButton and rc is not None:
            self.dismiss_retreat_popup()
            self._selected_rc = rc
            self._toggle_marker_at(rc[0], rc[1])
        elif event.button() == Qt.RightButton:
            self.dismiss_retreat_popup()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = QPointF(event.pos())
        if self.is_aiming():
            self._aim_mouse_pos = pos
            ctr = self._aim_center_screen()
            if ctr is not None:
                dx, dy = pos.x() - ctr.x(), pos.y() - ctr.y()
                if math.hypot(dx, dy) >= 14.0:
                    new_dir = self._direction_from_delta(dx, dy)
                    if new_dir != self._aim_dir:
                        self._aim_dir = new_dir
                        self._refresh_aim_preview()
            self.update()
            return

        if self._press_placed_info is not None and bool(event.buttons() & Qt.LeftButton):
            lid, pr, pc, press_pos = self._press_placed_info
            dx, dy = pos.x() - press_pos.x(), pos.y() - press_pos.y()
            if math.hypot(dx, dy) >= 12.0:
                self._press_placed_info = None
                self._begin_aiming(
                    lid, pr, pc, initial_dir=self._direction_from_delta(dx, dy), dragging=True
                )
                self._aim_mouse_pos = pos
                self.update()
                return

        if self._panning:
            delta = pos - self._pan_last
            self._pan += delta
            self._pan_last = pos
            self.update()
            return

        # Hover feedback for the floating '✕ 퇴각' button
        if self._retreat_popup_rc is not None:
            retreat_rect = self._compute_retreat_button_rect()
            if retreat_rect is not None and retreat_rect.contains(pos):
                if not self._retreat_btn_hovered:
                    self._retreat_btn_hovered = True
                    ov = self.get_ai_overlay_at(*self._retreat_popup_rc)
                    lbl = ov.label if ov is not None else "배치 대원"
                    self.tile_hovered.emit(
                        f"[퇴각] '{lbl}' 클릭 시 맵에서 퇴각합니다. (하단 편성 바에서 다시 배치 가능)"
                    )
                    self.update()
                return
            if self._retreat_btn_hovered:
                self._retreat_btn_hovered = False
                self.update()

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
                    "  |  하단 카드 드래그로 배치 · 배치된 대원 드래그로 방향 변경 · 휠: 확대/축소"
                )
            else:
                self.tile_hovered.emit(
                    "하단 편성 카드를 3D 맵으로 드래그해 배치하고 방향을 지정하세요. (좌클릭: 선택 · Shift+드래그: 이동)"
                )
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._press_placed_info = None
        if self.is_aiming() and event.button() == Qt.LeftButton:
            pos = QPointF(event.pos())
            ctr = self._aim_center_screen()
            if ctr is not None:
                dx, dy = pos.x() - ctr.x(), pos.y() - ctr.y()
                if math.hypot(dx, dy) >= 16.0:
                    self._aim_dir = self._direction_from_delta(dx, dy)
                    self._commit_aiming()
                else:
                    # Released right on the center tile -> cancel aiming (like Arknights)
                    self.cancel_aiming()
            else:
                self._commit_aiming()
            return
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
