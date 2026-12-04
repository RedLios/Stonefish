"""PyQt5 desktop GUI for testing Stonefish operator vectorization and similarity search.

Usage:
    python -m src.gui
    python -m src.main gui
"""

from __future__ import annotations

import html
import sys
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.combat import evaluate_loadout_cycle
from src.config import ARTIFACTS_DIR, LOADOUT_GROUP_WEIGHTS, LOCK_FILE
from src.gui_search import OperatorSearchWidget
from src.gui_stage_map_tab import StageMapViewerTab
from src.gui_surface_tabs import PointSurfaceMatchTab, SurfaceCompareTab
from src.loadout import (
    LoadoutSimilarityEngine,
    LoadoutVectorMode,
    OperatorLoadout,
    load_loadout_bundle,
)
from src.models import ArtifactMetadata, OperatorStats
from src.similarity import OperatorLookupError, SimilarityEngine
from src.surface import SurfaceEngine
from src.sync import load_lock, sync_gamedata
from src.vectorizer import build_artifacts, load_artifacts

PROFESSION_KR: dict[str, str] = {
    "PIONEER": "뱅가드",
    "WARRIOR": "가드",
    "TANK": "디펜더",
    "SNIPER": "스나이퍼",
    "CASTER": "캐스터",
    "MEDIC": "메딕",
    "SUPPORT": "서포터",
    "SPECIAL": "스페셜리스트",
}

GROUP_KR: dict[str, str] = {
    "offense": "화력",
    "survivability": "생존",
    "utility": "운영",
    "skill": "스킬",
    "role": "직군",
}

SKILL_TYPE_KR: dict[str, str] = {
    "MANUAL": "수동",
    "AUTO": "자동",
    "PASSIVE": "패시브",
}

SP_TYPE_KR: dict[str, str] = {
    "INCREASE_WITH_TIME": "자연회복",
    "INCREASE_WHEN_ATTACK": "공격회복",
    "INCREASE_WHEN_TAKEN_DAMAGE": "피격회복",
    "PASSIVE": "패시브",
}

CAPABILITY_KR: dict[str, str] = {
    "cap_arts_damage": "마법딜",
    "cap_true_damage": "트루딜",
    "cap_elemental": "원소피해",
    "cap_healing": "힐링",
    "cap_aoe": "광역/다수",
    "cap_crowd_control": "제어(CC)",
    "cap_slow": "감속/정지",
    "cap_debuff": "디버프",
    "cap_buff_support": "아군지원",
    "cap_dp_gen": "코스트+",
    "cap_fast_redeploy": "쾌속부활",
    "cap_shift": "강제이동",
    "cap_summon": "소환",
    "cap_stealth_reveal": "은신/위장",
    "cap_survivability_kit": "생존유틸",
}

DAMAGE_TYPE_KR: dict[str, str] = {
    "PHYSICAL": "물리",
    "ARTS": "마법",
    "TRUE": "트루",
    "ELEMENTAL": "원소",
    "HEAL": "치유",
}

ARCHETYPE_KR: dict[str, str] = {
    "PASSIVE": "패시브",
    "INFINITE": "무한/전환",
    "AMMO": "탄약제",
    "POWER_STRIKE": "강타/즉발",
    "TIMED": "지속형",
}

TOKEN_KIND_KR: dict[str, str] = {
    "COMBAT_SUMMON": "전투소환",
    "TRAP": "함정/지뢰",
    "SUPPORT_DEVICE": "지원장치",
}

LOADOUT_SKILL_SUMMARY_KEYS: tuple[str, ...] = (
    "sp_cost",
    "init_sp_ratio",
    "first_cast_sec",
    "cycle_sec",
    "active_duration_sec",
    "uptime",
    "max_charge",
    "range_expansion",
    "elemental_injury_dps",
)

FEATURE_KR: dict[str, str] = {
    "inactive_single_dps": "평시(비활성) 단일 DPS",
    "inactive_multi_dps": "평시(비활성) 다수 DPS",
    "active_atk_per_hit": "활성 타당 ATK",
    "active_single_dps": "활성 단일 DPS",
    "active_multi_dps": "활성 다수 DPS",
    "cycle_single_dps": "사이클 평균 단일 DPS",
    "cycle_multi_dps": "사이클 평균 다수 DPS",
    "token_cycle_dps": "소환물 사이클 DPS",
    "combined_cycle_dps": "본체+소환물 합산 DPS",
    "skill_dps_dependency": "스킬 화력 의존도",
    "off_skill_disabled": "비활성 시 공격불가 (1/0)",
    "active_interval": "활성 공격 간격 (초)",
    "hit_count": "연사/드론 타수",
    "max_targets": "동시 타겟 수",
    "active_range_tiles": "활성 사거리 칸 수",
    "range_lateral_width": "좌우 커버 폭",
    "range_back_reach": "후방 사거리",
    "range_has_blind_spot": "근접 사각지대 여부",
    "active_is_arts": "활성 마법 속성",
    "active_is_true": "활성 트루 속성",
    "active_is_elemental": "활성 원소 속성",
    "active_is_heal": "활성 치유 속성",
    "stops_attacking": "스킬 중 공격중지",
    "ground_only_attack": "지상 적 한정 공격 (1/0)",
    "air_priority": "대공 우선/이륙 (1/0)",
    "charge_storage": "공격 에너지 저장 (1/0)",
    "active_hp": "활성 체력 (HP)",
    "inactive_def": "평시 방어력 (DEF)",
    "active_def": "활성 방어력 (DEF)",
    "inactive_res": "평시 마법 저항 (RES)",
    "active_res": "활성 마법 저항 (RES)",
    "inactive_block": "평시 저지 수",
    "active_block": "활성 저지 수",
    "token_hp": "소환물/장치 HP",
    "token_def": "소환물/장치 DEF",
    "token_res": "소환물/장치 RES",
    "token_block": "소환물/장치 저지 수",
    "taunt_level": "도발 수치",
    "cannot_be_healed": "아군 치유 불가 (1/0)",
    "trait_self_hps": "특성 평타 자힐 (HPS)",
    "trait_evasion": "특성 상시 회피율",
    "has_substitute": "대역 교체 불사 (1/0)",
    "self_hp_drain": "지속 자해 (1/0)",
    "cost": "배치 코스트",
    "respawn_time": "재배치 시간 (초)",
    "dps_per_cost": "코스트당 사이클 DPS",
    "hp_per_cost": "코스트당 활성 HP",
    "is_ranged": "원거리 여부 (1/0)",
    "rarity": "레어도 (★)",
    "ongoing_dp_drain": "초당 지속 코스트 소모",
    "dp_refund_ratio": "퇴각 시 코스트 반환율",
    "high_ground_melee": "고지대 배치 가능 (1/0)",
    "can_takeoff": "이륙 가능 (1/0)",
    "uses_deployed_unit": "소환/장치/함정 지원 (1/0)",
    "token_cost": "소환물/함정 배치 코스트",
    "has_combat_summon": "전투 소환수 보유 (1/0)",
    "has_trap_token": "함정/지뢰 보유 (1/0)",
    "has_support_device": "지원 장치 보유 (1/0)",
    "sp_cost": "스킬 소모 SP",
    "init_sp_ratio": "초기 SP 비율",
    "first_cast_sec": "첫 발동 대기 (초)",
    "cycle_sec": "1사이클 주기 (초)",
    "active_duration_sec": "유효 지속시간 (초)",
    "uptime": "스킬 가동률",
    "max_charge": "최대 스택 수",
    "range_expansion": "사거리 확장 칸 수",
    "elemental_injury_dps": "원소 손상 누적 (EPS)",
    "has_zone_dot": "영역/채널링 DoT (1/0)",
    "has_overcharge": "차지/과부하 2단계 (1/0)",
    "has_stacking_ramp": "스택/점진 증감 (1/0)",
    "has_chain_spawn": "연쇄/합체/추가배치 (1/0)",
    "has_execute": "처형/즉사 효과 (1/0)",
}

MODE_ITEMS: list[tuple[str, LoadoutVectorMode]] = [
    ("전체 (화력+생존+운영+스킬+직군)", "full"),
    ("순수 스탯 (화력+생존+운영)", "stats"),
    ("스킬 단독 (Skill)", "skill"),
    ("화력 전용 (Offense)", "offense"),
    ("생존 전용 (Survivability)", "survivability"),
    ("운영 전용 (Utility)", "utility"),
    ("사용자 가중치 (슬라이더)", "custom"),
]

QUICK_PICKS: tuple[str, ...] = (
    "실버애쉬",
    "수르트",
    "호시구마",
    "아미야",
    "엑시아",
    "텍사스",
)

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0f141b;
    color: #e2e8f0;
    font-family: "Malgun Gothic", "Segoe UI", sans-serif;
    font-size: 13px;
}
QFrame#HeaderBar {
    background-color: #151c27;
    border-bottom: 1px solid #263244;
}
QLabel#AppTitle {
    font-size: 17px;
    font-weight: 700;
    color: #38bdf8;
    letter-spacing: 0.5px;
}
QLabel#MetaBadge {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 10px;
    color: #94a3b8;
    font-size: 12px;
}
QGroupBox {
    background-color: #151c27;
    border: 1px solid #263244;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #cbd5e1;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #38bdf8;
}
QComboBox, QSpinBox {
    background-color: #1e2736;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 8px;
    color: #f1f5f9;
    min-height: 22px;
}
QComboBox:focus, QSpinBox:focus {
    border-color: #38bdf8;
}
QComboBox QAbstractItemView {
    background-color: #1e2736;
    color: #f1f5f9;
    selection-background-color: #0284c7;
    border: 1px solid #334155;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 12px;
    color: #e2e8f0;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #293548;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0284c7;
}
QPushButton:disabled {
    color: #64748b;
    background-color: #151c27;
    border-color: #1e293b;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    border-color: #0ea5e9;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#QuickPickBtn {
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 500;
    background-color: #1b2432;
}
QTableWidget {
    background-color: #131a24;
    alternate-background-color: #17202d;
    gridline-color: #243041;
    border: 1px solid #263244;
    border-radius: 6px;
    selection-background-color: #0c4a6e;
    selection-color: #f8fafc;
}
QHeaderView::section {
    background-color: #1a2332;
    color: #94a3b8;
    padding: 6px 6px;
    border: none;
    border-right: 1px solid #263244;
    border-bottom: 1px solid #263244;
    font-weight: 600;
    font-size: 12px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #243041;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #0ea5e9;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #e2e8f0;
    border: 2px solid #0ea5e9;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QProgressBar {
    background-color: #1e2736;
    border: 1px solid #2d3b4e;
    border-radius: 5px;
    text-align: center;
    color: #f8fafc;
    font-size: 11px;
    font-weight: 600;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #0ea5e9;
    border-radius: 4px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QStatusBar {
    background-color: #151c27;
    color: #94a3b8;
    border-top: 1px solid #263244;
}
QSplitter::handle {
    background-color: #263244;
    width: 2px;
}
QTabWidget::pane {
    border: none;
    background-color: #0f141b;
}
QTabBar::tab {
    background-color: #151c27;
    color: #94a3b8;
    padding: 8px 18px;
    border: 1px solid #263244;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #38bdf8;
    border-color: #38bdf8;
}
QTabBar::tab:hover:!selected {
    background-color: #1a2332;
    color: #e2e8f0;
}
"""


class PipelineWorker(QThread):
    """Run upstream sync and/or vector rebuild off the UI thread."""

    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, *, update_lock: bool, run_sync: bool):
        super().__init__()
        self.update_lock = update_lock
        self.run_sync = run_sync

    def run(self) -> None:
        try:
            sync_note = ""
            if self.run_sync:
                res = sync_gamedata(update_lock=self.update_lock)
                tag = "업데이트됨" if res.updated else "최신 상태"
                sync_note = f"동기화 완료({tag}, commit {res.current_sha[:10]}) -> "
            _, meta = build_artifacts(artifacts_dir=ARTIFACTS_DIR)
            self.finished_ok.emit(
                f"{sync_note}벡터 빌드 완료 ({meta.server.upper()}, {meta.operator_count}명, {meta.total_dimensions}차원)"
            )
        except Exception as exc:
            self.failed.emit(str(exc))


def _format_operator_label(op: OperatorStats) -> str:
    prof_kr = PROFESSION_KR.get(op.profession, op.profession)
    app = f" ({op.appellation})" if op.appellation and op.appellation != op.name else ""
    return f"{op.name}{app} [{op.rarity}★ {prof_kr}]"


def _score_to_bar_value(score: float) -> int:
    """Map cosine similarity [-1.0, 1.0] to progress bar [0, 100]."""
    clamped = max(-1.0, min(1.0, score))
    return int(round((clamped + 1.0) * 50.0))


def _score_bar_color(score: float) -> str:
    if score >= 0.85:
        return "#10b981"  # emerald
    if score >= 0.55:
        return "#0ea5e9"  # sky
    if score >= 0.20:
        return "#f59e0b"  # amber
    return "#f43f5e"  # rose


def _similarity_cell_tint(score: float) -> QColor | None:
    if score >= 0.90:
        return QColor(16, 185, 129, 45)
    if score >= 0.70:
        return QColor(14, 165, 233, 30)
    if score < 0.0:
        return QColor(244, 63, 94, 40)
    return None


def _render_operator_kit_html(
    op: OperatorStats,
    badge_prefix: str,
    accent: str,
    *,
    equipped_slot: int | None = None,
) -> str:
    prof_kr = PROFESSION_KR.get(op.profession, op.profession)
    sub_kr = op.sub_profession_name or op.sub_profession_id
    esc = html.escape

    caps = [
        label for field, label in CAPABILITY_KR.items() if getattr(op.kit, field, 0.0) >= 0.5
    ]
    cap_html = "".join(
        f'<span style="background:#1e293b;border:1px solid #334155;color:#7dd3fc;'
        f'padding:1px 6px;border-radius:4px;margin-right:4px;font-size:11px;">{esc(c)}</span>'
        for c in caps
    )

    parts = [
        f'<div style="background:#151c27;border:1px solid #263244;border-left:3px solid {accent};'
        f'border-radius:6px;padding:10px;margin-bottom:10px;">',
        f'<div style="font-size:14px;font-weight:700;color:{accent};">'
        f'{esc(badge_prefix)} {esc(op.name)} <span style="color:#94a3b8;font-size:12px;">'
        f'({op.rarity}★ {esc(prof_kr)} · {esc(sub_kr)})</span></div>',
    ]
    if op.trait_description:
        parts.append(
            f'<div style="color:#cbd5e1;font-size:12px;margin-top:4px;">'
            f'<b style="color:#94a3b8;">특성:</b> {esc(op.trait_description)}</div>'
        )
    if cap_html:
        parts.append(f'<div style="margin-top:6px;line-height:1.7;">{cap_html}</div>')

    if op.talents:
        parts.append('<div style="color:#38bdf8;font-weight:700;font-size:12px;margin-top:8px;">재능</div>')
        for t in op.talents:
            parts.append(
                f'<div style="font-size:12px;color:#e2e8f0;margin-top:2px;">'
                f'<b>• {esc(t.name)}</b>: <span style="color:#cbd5e1;">{esc(t.description)}</span></div>'
            )

    if op.skills:
        parts.append('<div style="color:#38bdf8;font-weight:700;font-size:12px;margin-top:8px;">스킬 (최대 마스터리)</div>')
        for s in op.skills:
            st_kr = SKILL_TYPE_KR.get(s.skill_type, s.skill_type)
            sp_kr = SP_TYPE_KR.get(s.sp_type, s.sp_type)
            if s.is_infinite:
                dur = "무한"
            elif s.is_ammo:
                dur = "탄약"
            elif s.duration > 0:
                dur = f"{s.duration:g}초"
            else:
                dur = "즉발/패시브"
            extra = f" · {s.max_charge}스택" if s.max_charge > 1 else ""
            rng = f" · 사거리 {s.range_tiles}칸" if s.range_tiles > 0 else ""
            is_eq = equipped_slot == s.slot
            border_css = f"border:1px solid {accent};background:#132234;" if is_eq else "border:1px solid #243041;background:#0f141b;"
            eq_badge = f' <span style="color:{accent};">[★ 장착 중]</span>' if is_eq else ""
            parts.append(
                f'<div style="{border_css}border-radius:5px;'
                f'padding:6px 8px;margin-top:4px;font-size:12px;">'
                f'<div style="font-weight:700;color:#f8fafc;">S{s.slot}. {esc(s.name)}{eq_badge} '
                f'<span style="color:#f59e0b;font-weight:600;font-size:11px;">'
                f'[{esc(sp_kr)}/{esc(st_kr)} | SP {s.init_sp}/{s.sp_cost} | {dur}{extra}{rng}]</span></div>'
                f'<div style="color:#cbd5e1;margin-top:2px;line-height:1.4;">{esc(s.description)}</div>'
                f'</div>'
            )

    if op.tokens:
        active_tok = op.token_for_skill(equipped_slot or 0)
        parts.append('<div style="color:#38bdf8;font-weight:700;font-size:12px;margin-top:8px;">소환수 · 함정 · 지원 장치</div>')
        for tok in op.tokens:
            is_cur = active_tok is not None and active_tok.token_id == tok.token_id
            k_kr = TOKEN_KIND_KR.get(tok.kind, tok.kind)
            border_css = f"border:1px solid {accent};background:#132234;" if is_cur else "border:1px solid #243041;background:#0f141b;"
            cur_badge = f' <span style="color:{accent};">[★ 활성]</span>' if is_cur else ""
            if tok.kind == "TRAP":
                stat_line = f"코스트 {tok.cost} · 쿨타임 {tok.respawn_time}s"
            else:
                dmg_kr = DAMAGE_TYPE_KR.get(tok.damage_type, tok.damage_type)
                dps_part = f" · DPS {tok.dps_raw:.0f} ({dmg_kr})" if tok.can_attack else ""
                stat_line = (
                    f"HP {tok.max_hp} / ATK {tok.atk} / DEF {tok.defense} / RES {tok.magic_resistance:g} "
                    f"/ 저지 {tok.block_cnt} / 코스트 {tok.cost}{dps_part}"
                )
            parts.append(
                f'<div style="{border_css}border-radius:5px;padding:5px 8px;margin-top:4px;font-size:12px;">'
                f'<div style="font-weight:700;color:#f8fafc;">{esc(tok.name)} '
                f'<span style="color:#f59e0b;font-size:11px;">[{esc(k_kr)}]</span>{cur_badge}</div>'
                f'<div style="color:#94a3b8;font-size:11px;margin-top:1px;">{esc(stat_line)}</div>'
                + (f'<div style="color:#cbd5e1;font-size:11px;margin-top:2px;">{esc(tok.description)}</div>' if tok.description else "")
                + '</div>'
            )

    if op.modules.count > 0:
        mod_list = ", ".join(
            f"[{t}] {n}" for n, t in zip(op.modules.names, op.modules.type_names)
        )
        parts.append(
            f'<div style="font-size:12px;color:#cbd5e1;margin-top:8px;">'
            f'<b style="color:#38bdf8;">모듈 ({op.modules.count}개):</b> {esc(mod_list)}<br/>'
            f'<span style="color:#94a3b8;">최대 보너스: HP +{op.modules.best_hp_bonus:g} / '
            f'ATK +{op.modules.best_atk_bonus:g} / DEF +{op.modules.best_def_bonus:g} / '
            f'RES +{op.modules.best_res_bonus:g} / ASPD +{op.modules.best_aspd_bonus:g}</span></div>'
        )

    if op.potentials:
        pot_line = " | ".join(f"잠재{p.rank}: {p.description}" for p in op.potentials)
        parts.append(
            f'<div style="font-size:11px;color:#94a3b8;margin-top:6px;">'
            f'<b>잠재:</b> {esc(pot_line)}</div>'
        )

    parts.append("</div>")
    return "".join(parts)


class StonefishWindow(QMainWindow):
    """Interactive Stonefish tactical similarity explorer and comparator."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        super().__init__()
        self.artifacts_dir = artifacts_dir
        self.engine: SimilarityEngine | None = None
        self.loadout_engine: LoadoutSimilarityEngine | None = None
        self.surface_engine: SurfaceEngine | None = None
        self.metadata: ArtifactMetadata | None = None
        self._worker: PipelineWorker | None = None
        self._updating_controls = False
        self._current_source_id: str | None = None
        self._current_source_slot: int | None = None
        self._current_compare_id: str | None = None
        self._current_compare_slot: int | None = None
        self._last_kit_pair: tuple[str, int, str, int] | None = None
        self._last_sim_pair: tuple[str, int, str, int] | None = None
        self._displayed_match_ids: list[str] = []  # loadout_ids ("char_id#S3")
        self._bold_font = QFont()
        self._bold_font.setBold(True)
        self._transparent_brush = QColor(0, 0, 0, 0)

        self._weight_throttle_timer = QTimer(self)
        self._weight_throttle_timer.setSingleShot(True)
        self._weight_throttle_timer.setInterval(35)
        self._weight_throttle_timer.timeout.connect(self._refresh_results)

        self.setWindowTitle("Stonefish — 명일방주 오퍼레이터 스탯 유사도 분석기")
        self.resize(1440, 860)
        self.setMinimumSize(1120, 680)

        self._build_ui()
        self._load_engine(initial=True)

    # ------------------------------------------------------------------ UI setup
    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_header())

        self.tabs = QTabWidget()
        self.tabs.setContentsMargins(6, 6, 6, 6)

        # Tab 1: Max-level cosine similarity (existing)
        max_tab = QWidget()
        max_layout = QVBoxLayout(max_tab)
        max_layout.setContentsMargins(6, 6, 6, 6)
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left_sidebar())
        splitter.addWidget(self._build_center_table())
        splitter.addWidget(self._build_right_compare_panel())
        splitter.setSizes([330, 670, 440])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        max_layout.addWidget(splitter)

        # Tab 2: Normal Mode (Surface vs Surface)
        self.surface_tab = SurfaceCompareTab(self.statusBar().showMessage)

        # Tab 3: Advanced Mode (Point vs Surface)
        self.point_match_tab = PointSurfaceMatchTab(self.statusBar().showMessage)

        # Tab 4: Stage Map Viewer (ArknightsGameResource map preview + tactical tile grid)
        self.stage_map_tab = StageMapViewerTab(self.statusBar().showMessage)

        self.tabs.addTab(max_tab, "로드아웃 유사도 (오퍼×스킬)")
        self.tabs.addTab(self.surface_tab, "일반 모드 (면 vs 면)")
        self.tabs.addTab(self.point_match_tab, "고급 모드 (점 vs 면)")
        self.tabs.addTab(self.stage_map_tab, "스테이지 맵 뷰어")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        root_layout.addWidget(self.tabs, stretch=1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("준비 완료")

    def _on_tab_changed(self, index: int) -> None:
        if self.tabs.widget(index) is self.stage_map_tab:
            self.stage_map_tab.ensure_index_loaded()

    def open_stage_map(self, stage_query: str | None = None) -> None:
        """Switch directly to the Stage Map Viewer tab and optionally load a stage."""
        self.tabs.setCurrentWidget(self.stage_map_tab)
        if stage_query:
            self.stage_map_tab.load_stage_query(stage_query)
        else:
            self.stage_map_tab.ensure_index_loaded()

    def _build_header(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("HeaderBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(12)

        title = QLabel("STONEFISH // 오퍼레이터 스탯 유사도 분석기")
        title.setObjectName("AppTitle")
        layout.addWidget(title)

        self.meta_badge = QLabel("데이터 미로드")
        self.meta_badge.setObjectName("MetaBadge")
        layout.addWidget(self.meta_badge)

        layout.addStretch(1)

        self.btn_rebuild = QPushButton("로컬 벡터 재빌드")
        self.btn_rebuild.setToolTip("캐시된 JSON에서 벡터 아티팩트를 다시 생성합니다.")
        self.btn_rebuild.clicked.connect(lambda: self._start_pipeline(run_sync=False, update_lock=False))
        layout.addWidget(self.btn_rebuild)

        self.btn_sync = QPushButton("업스트림 동기화 & 재빌드")
        self.btn_sync.setObjectName("PrimaryBtn")
        self.btn_sync.setToolTip("ArknightsGamedata 최신 커밋을 확인해 동기화하고 벡터를 갱신합니다.")
        self.btn_sync.clicked.connect(lambda: self._start_pipeline(run_sync=True, update_lock=True))
        layout.addWidget(self.btn_sync)

        return bar

    def _build_left_sidebar(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(315)
        scroll.setMaximumWidth(390)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 0, 8, 4)
        layout.setSpacing(8)

        # 1. Source operator & equipped skill picker
        op_box = QGroupBox("기준 로드아웃 (오퍼레이터 × 장착 스킬)")
        op_layout = QVBoxLayout(op_box)
        op_layout.setSpacing(6)

        self.source_picker = OperatorSearchWidget(
            placeholder="이름 · 초성(ㅅㅂㅇㅅ) · 영문명 입력..."
        )
        self.source_combo = self.source_picker.combo
        self.source_picker.operatorSelected.connect(self._on_source_selected)
        op_layout.addWidget(self.source_picker)

        skill_row = QHBoxLayout()
        skill_row.addWidget(QLabel("장착 스킬"))
        self.source_skill_combo = QComboBox()
        self.source_skill_combo.currentIndexChanged.connect(self._on_source_skill_changed)
        skill_row.addWidget(self.source_skill_combo, stretch=1)
        op_layout.addLayout(skill_row)

        quick_grid = QGridLayout()
        quick_grid.setSpacing(4)
        for idx, op_name in enumerate(QUICK_PICKS):
            btn = QPushButton(op_name)
            btn.setObjectName("QuickPickBtn")
            btn.clicked.connect(lambda _checked=False, name=op_name: self._select_operator_by_query(name))
            quick_grid.addWidget(btn, idx // 3, idx % 3)
        op_layout.addLayout(quick_grid)

        self.source_card_title = QLabel("-")
        self.source_card_title.setStyleSheet("font-weight: 700; color: #f8fafc; font-size: 14px; margin-top: 4px;")
        self.source_card_title.setWordWrap(True)
        op_layout.addWidget(self.source_card_title)

        self.source_card_sub = QLabel("-")
        self.source_card_sub.setStyleSheet("color: #f59e0b; font-size: 12px;")
        self.source_card_sub.setWordWrap(True)
        op_layout.addWidget(self.source_card_sub)

        self.source_stats_label = QLabel("-")
        self.source_stats_label.setStyleSheet(
            "background-color: #0f141b; border: 1px solid #243041; border-radius: 6px; "
            "padding: 8px; color: #cbd5e1; font-size: 12px; line-height: 1.45;"
        )
        self.source_stats_label.setWordWrap(True)
        op_layout.addWidget(self.source_stats_label)

        layout.addWidget(op_box)

        # 2. Search mode & filters
        filter_box = QGroupBox("탐색 모드 및 필터")
        filter_layout = QGridLayout(filter_box)
        filter_layout.setVerticalSpacing(8)
        filter_layout.setHorizontalSpacing(8)

        filter_layout.addWidget(QLabel("비교 모드"), 0, 0)
        self.mode_combo = QComboBox()
        for label, mode_val in MODE_ITEMS:
            self.mode_combo.addItem(label, mode_val)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        filter_layout.addWidget(self.mode_combo, 0, 1)

        filter_layout.addWidget(QLabel("직군 필터"), 1, 0)
        self.prof_combo = QComboBox()
        self.prof_combo.addItem("전체 직군", None)
        for code, kr in PROFESSION_KR.items():
            self.prof_combo.addItem(f"{kr} ({code})", code)
        self.prof_combo.currentIndexChanged.connect(self._refresh_results)
        filter_layout.addWidget(self.prof_combo, 1, 1)

        filter_layout.addWidget(QLabel("레어도"), 2, 0)
        self.rarity_combo = QComboBox()
        self.rarity_combo.addItem("전체 레어도", None)
        for star in range(6, 0, -1):
            self.rarity_combo.addItem(f"{star}★", star)
        self.rarity_combo.currentIndexChanged.connect(self._refresh_results)
        filter_layout.addWidget(self.rarity_combo, 2, 1)

        filter_layout.addWidget(QLabel("표시 개수"), 3, 0)
        self.topk_spin = QSpinBox()
        self.topk_spin.setRange(3, 100)
        self.topk_spin.setValue(20)
        self.topk_spin.valueChanged.connect(self._refresh_results)
        filter_layout.addWidget(self.topk_spin, 3, 1)

        check_row = QHBoxLayout()
        self.chk_same_prof = QCheckBox("같은 직군만")
        self.chk_diff_prof = QCheckBox("다른 직군만")
        self.chk_same_prof.toggled.connect(self._on_same_prof_toggled)
        self.chk_diff_prof.toggled.connect(self._on_diff_prof_toggled)
        check_row.addWidget(self.chk_same_prof)
        check_row.addWidget(self.chk_diff_prof)
        filter_layout.addLayout(check_row, 4, 0, 1, 2)

        self.chk_exclude_same_op = QCheckBox("같은 오퍼레이터의 다른 스킬 제외")
        self.chk_exclude_same_op.setChecked(True)
        self.chk_exclude_same_op.toggled.connect(self._refresh_results)
        filter_layout.addWidget(self.chk_exclude_same_op, 5, 0, 1, 2)

        layout.addWidget(filter_box)

        # 3. Live group weight sliders
        weight_box = QGroupBox("그룹 가중치 실험 (실시간 반영)")
        weight_layout = QVBoxLayout(weight_box)
        weight_layout.setSpacing(6)

        self.weight_sliders: dict[str, QSlider] = {}
        self.weight_value_labels: dict[str, QLabel] = {}

        for g_key in ("offense", "survivability", "utility", "skill", "role"):
            row = QHBoxLayout()
            lbl = QLabel(f"{GROUP_KR[g_key]} ({g_key})")
            lbl.setMinimumWidth(115)
            lbl.setStyleSheet("font-size: 12px; color: #cbd5e1;")

            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 20)  # 0.0 to 2.0 in 0.1 steps
            default_val = int(round(LOADOUT_GROUP_WEIGHTS.get(g_key, 1.0) * 10))
            slider.setValue(default_val)
            slider.valueChanged.connect(self._on_weight_slider_changed)
            slider.sliderReleased.connect(self._flush_weight_slider)

            val_lbl = QLabel(f"{default_val / 10.0:.1f}")
            val_lbl.setMinimumWidth(28)
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            val_lbl.setStyleSheet("color: #38bdf8; font-weight: 700; font-size: 12px;")

            row.addWidget(lbl)
            row.addWidget(slider, stretch=1)
            row.addWidget(val_lbl)
            weight_layout.addLayout(row)

            self.weight_sliders[g_key] = slider
            self.weight_value_labels[g_key] = val_lbl

        btn_reset_weights = QPushButton("기본 가중치로 초기화")
        btn_reset_weights.clicked.connect(self._reset_weights)
        weight_layout.addWidget(btn_reset_weights)

        layout.addWidget(weight_box)
        layout.addStretch(1)

        scroll.setWidget(container)
        return scroll

    def _build_center_table(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(6)

        hint_row = QHBoxLayout()
        self.results_header_label = QLabel("유사 오퍼레이터 랭킹")
        self.results_header_label.setStyleSheet("font-size: 14px; font-weight: 700; color: #f8fafc;")
        hint_row.addWidget(self.results_header_label)
        hint_row.addStretch(1)
        hint = QLabel("클릭: 오른쪽 1:1 비교  |  더블클릭: 기준 오퍼레이터 변경")
        hint.setStyleSheet("color: #64748b; font-size: 12px;")
        hint_row.addWidget(hint)
        layout.addLayout(hint_row)

        columns = [
            "순위",
            "유사도",
            "화력",
            "생존",
            "운영",
            "스킬",
            "직군",
            "오퍼레이터",
            "장착 스킬",
            "레어",
            "직군명",
            "활성DPS",
            "사이클DPS",
            "가동률",
            "의존도",
        ]
        self.results_table = QTableWidget(0, len(columns))
        self.results_table.setHorizontalHeaderLabels(columns)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.verticalHeader().setDefaultSectionSize(28)

        header = self.results_table.horizontalHeader()
        header.setStretchLastSection(False)
        col_widths = [40, 64, 52, 52, 52, 52, 52, 108, 125, 40, 64, 58, 60, 56, 54]
        for col, width in enumerate(col_widths):
            if col in (7, 8):
                header.setSectionResizeMode(col, QHeaderView.Stretch)
            else:
                header.setSectionResizeMode(col, QHeaderView.Interactive)
                self.results_table.setColumnWidth(col, width)

        self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self.results_table.cellDoubleClicked.connect(self._on_table_double_clicked)

        layout.addWidget(self.results_table, stretch=1)
        return panel

    def _build_right_compare_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(360)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 0, 2, 0)
        layout.setSpacing(8)

        cmp_box = QGroupBox("1:1 로드아웃 비교")
        cmp_layout = QVBoxLayout(cmp_box)
        cmp_layout.setSpacing(6)

        self.compare_picker = OperatorSearchWidget(
            placeholder="비교 대상 이름 · 초성 · 영문명 입력...",
            compact=True,
        )
        self.compare_combo = self.compare_picker.combo
        self.compare_picker.operatorSelected.connect(self._on_compare_selected)
        cmp_layout.addWidget(self.compare_picker)

        cmp_skill_row = QHBoxLayout()
        cmp_skill_row.addWidget(QLabel("비교 스킬"))
        self.compare_skill_combo = QComboBox()
        self.compare_skill_combo.currentIndexChanged.connect(self._on_compare_skill_changed)
        cmp_skill_row.addWidget(self.compare_skill_combo, stretch=1)
        cmp_layout.addLayout(cmp_skill_row)

        self.compare_headline = QLabel("왼쪽 표에서 로드아웃을 클릭하세요.")
        self.compare_headline.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.compare_headline.setWordWrap(True)
        cmp_layout.addWidget(self.compare_headline)

        # Axis similarity gauges
        gauge_grid = QGridLayout()
        gauge_grid.setVerticalSpacing(5)
        gauge_grid.setHorizontalSpacing(8)
        self.axis_bars: dict[str, QProgressBar] = {}
        axis_specs = [
            ("full", "전체 (5축 종합)"),
            ("stats", "활성 스탯 종합"),
            ("offense", "화력 (Offense)"),
            ("survivability", "생존 (Survivability)"),
            ("utility", "운영 (Utility)"),
            ("skill", "스킬 단독 (Skill)"),
            ("role", "직군 (Role)"),
        ]
        for row_idx, (key, title) in enumerate(axis_specs):
            lbl = QLabel(title)
            lbl.setStyleSheet("font-size: 12px; color: #cbd5e1;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(50)
            bar.setFormat("-")
            gauge_grid.addWidget(lbl, row_idx, 0)
            gauge_grid.addWidget(bar, row_idx, 1)
            self.axis_bars[key] = bar
        cmp_layout.addLayout(gauge_grid)

        layout.addWidget(cmp_box)

        # Sub-tabs: Stat Diff Table vs Detailed Skill/Talent/Module Viewer
        self.compare_subtabs = QTabWidget()

        self.diff_table = QTableWidget(0, 4)
        self.diff_table.setHorizontalHeaderLabels(["스탯 지표", "기준 (A)", "대상 (B)", "차이 (B-A)"])
        self.diff_table.setAlternatingRowColors(True)
        self.diff_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.diff_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.diff_table.verticalHeader().setVisible(False)
        self.diff_table.verticalHeader().setDefaultSectionSize(25)

        diff_hdr = self.diff_table.horizontalHeader()
        diff_hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for col, width in ((1, 82), (2, 82), (3, 86)):
            diff_hdr.setSectionResizeMode(col, QHeaderView.Interactive)
            self.diff_table.setColumnWidth(col, width)

        self.kit_detail_browser = QTextBrowser()
        self.kit_detail_browser.setOpenExternalLinks(False)
        self.kit_detail_browser.setStyleSheet(
            "QTextBrowser { background-color: #0f141b; border: 1px solid #263244; "
            "border-radius: 6px; padding: 6px; color: #e2e8f0; }"
        )

        self.compare_subtabs.addTab(self.diff_table, "스탯 비교")
        self.compare_subtabs.addTab(self.kit_detail_browser, "스킬·재능·모듈 상세")
        self.compare_subtabs.addTab(self._build_combat_sim_widget(), "실전 전투 계산기")
        layout.addWidget(self.compare_subtabs, stretch=1)
        return panel

    def _build_combat_sim_widget(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 6, 4, 4)
        layout.setSpacing(6)

        skill_grid = QGridLayout()
        skill_grid.setVerticalSpacing(4)
        skill_grid.setHorizontalSpacing(6)

        skill_grid.addWidget(QLabel("A 스킬"), 0, 0)
        self.sim_skill_a = QComboBox()
        self.sim_skill_a.currentIndexChanged.connect(self._refresh_combat_sim)
        skill_grid.addWidget(self.sim_skill_a, 0, 1)

        skill_grid.addWidget(QLabel("B 스킬"), 1, 0)
        self.sim_skill_b = QComboBox()
        self.sim_skill_b.currentIndexChanged.connect(self._refresh_combat_sim)
        skill_grid.addWidget(self.sim_skill_b, 1, 1)
        skill_grid.setColumnStretch(1, 1)
        layout.addLayout(skill_grid)

        ctrl_grid = QGridLayout()
        ctrl_grid.setVerticalSpacing(5)
        ctrl_grid.setHorizontalSpacing(6)

        ctrl_grid.addWidget(QLabel("적 DEF"), 0, 0)
        self.sim_enemy_def = QSpinBox()
        self.sim_enemy_def.setRange(0, 3000)
        self.sim_enemy_def.setSingleStep(50)
        self.sim_enemy_def.setValue(500)
        self.sim_enemy_def.valueChanged.connect(self._refresh_combat_sim)
        ctrl_grid.addWidget(self.sim_enemy_def, 0, 1)

        ctrl_grid.addWidget(QLabel("적 RES"), 0, 2)
        self.sim_enemy_res = QSpinBox()
        self.sim_enemy_res.setRange(0, 100)
        self.sim_enemy_res.setSingleStep(5)
        self.sim_enemy_res.setValue(30)
        self.sim_enemy_res.valueChanged.connect(self._refresh_combat_sim)
        ctrl_grid.addWidget(self.sim_enemy_res, 0, 3)

        ctrl_grid.addWidget(QLabel("일반 취약"), 1, 0)
        self.sim_fragile = QSpinBox()
        self.sim_fragile.setRange(0, 150)
        self.sim_fragile.setSingleStep(5)
        self.sim_fragile.setSuffix("%")
        self.sim_fragile.setValue(0)
        self.sim_fragile.valueChanged.connect(self._refresh_combat_sim)
        ctrl_grid.addWidget(self.sim_fragile, 1, 1)

        ctrl_grid.addWidget(QLabel("원소 취약"), 1, 2)
        self.sim_elem_fragile = QSpinBox()
        self.sim_elem_fragile.setRange(0, 150)
        self.sim_elem_fragile.setSingleStep(5)
        self.sim_elem_fragile.setSuffix("%")
        self.sim_elem_fragile.setValue(0)
        self.sim_elem_fragile.valueChanged.connect(self._refresh_combat_sim)
        ctrl_grid.addWidget(self.sim_elem_fragile, 1, 3)

        rule_note = QLabel("스킬 발동 시 스탯 자동 반영 · 5% 최소 대미지 선적용")
        rule_note.setStyleSheet("color: #64748b; font-size: 11px;")
        rule_note.setWordWrap(True)
        ctrl_grid.addWidget(rule_note, 2, 0, 1, 4)

        layout.addLayout(ctrl_grid)

        self.combat_sim_table = QTableWidget(0, 4)
        self.combat_sim_table.setHorizontalHeaderLabels(["전투 지표", "기준 (A)", "대상 (B)", "차이 (B-A)"])
        self.combat_sim_table.setAlternatingRowColors(True)
        self.combat_sim_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.combat_sim_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.combat_sim_table.verticalHeader().setVisible(False)
        self.combat_sim_table.verticalHeader().setDefaultSectionSize(25)
        hdr = self.combat_sim_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for col, width in ((1, 88), (2, 88), (3, 82)):
            hdr.setSectionResizeMode(col, QHeaderView.Interactive)
            self.combat_sim_table.setColumnWidth(col, width)

        layout.addWidget(self.combat_sim_table, stretch=1)
        return panel

    # ------------------------------------------------------------------ Data loading
    def _load_engine(self, *, initial: bool = False) -> None:
        try:
            bundle, metadata = load_artifacts(self.artifacts_dir)
        except FileNotFoundError:
            self.engine = None
            self.metadata = None
            self.meta_badge.setText("아티팩트 없음 — 상단 [업스트림 동기화 & 재빌드] 클릭")
            self.statusBar().showMessage("아티팩트가 없습니다. 상단 버튼으로 데이터를 동기화해 주세요.")
            return

        self.engine = SimilarityEngine(bundle)
        self.loadout_engine = LoadoutSimilarityEngine(
            load_loadout_bundle(bundle.operators, artifacts_dir=self.artifacts_dir)
        )
        self.surface_engine = (
            SurfaceEngine(bundle.operators)
            if all(op.phases for op in bundle.operators)
            else None
        )
        self.metadata = metadata

        lock_note = ""
        try:
            lock_data = load_lock(LOCK_FILE)
            if lock_data.get("commit_sha") != metadata.commit_sha:
                lock_note = " | Lock 불일치"
        except FileNotFoundError:
            pass

        lo_cnt = len(self.loadout_engine.bundle.loadouts)
        self.meta_badge.setText(
            f"{metadata.server.upper()} | commit {metadata.commit_sha[:10]} | "
            f"{metadata.operator_count}명 ({lo_cnt} 로드아웃) | v{metadata.schema_version}{lock_note}"
        )

        self._populate_operator_combos(bundle.operators, preserve_selection=not initial)

        if initial and not self._current_source_id:
            if not self._select_operator_by_query("실버애쉬", silent=True):
                if bundle.operators:
                    self._set_source_loadout(bundle.operators[0].char_id)
        else:
            self._refresh_results()

        self.surface_tab.set_engine(self.surface_engine, initial=initial)
        self.point_match_tab.set_engine(self.surface_engine, initial=initial)

    def _populate_operator_combos(
        self, operators: list[OperatorStats], *, preserve_selection: bool
    ) -> None:
        prev_src = self._current_source_id if preserve_selection else None
        prev_cmp = self._current_compare_id if preserve_selection else None
        self.source_picker.set_operators(operators, preserve_char_id=prev_src)
        self.compare_picker.set_operators(operators, preserve_char_id=prev_cmp)

    def _populate_loadout_skill_combo(
        self, combo: QComboBox, char_id: str, preferred_slot: int | None
    ) -> int:
        if not self.loadout_engine:
            return 0
        loadouts = self.loadout_engine.loadouts_for_operator(char_id)
        combo.blockSignals(True)
        try:
            combo.clear()
            for lo in loadouts:
                combo.addItem(lo.skill_short_label, lo.skill_slot)
            chosen_idx = len(loadouts) - 1  # default to highest skill (e.g., S3)
            if preferred_slot is not None:
                found = combo.findData(preferred_slot)
                if found >= 0:
                    chosen_idx = found
            combo.setCurrentIndex(max(0, chosen_idx))
            return int(combo.currentData() or 0)
        finally:
            combo.blockSignals(False)

    # ------------------------------------------------------------------ Selection helpers
    def _set_source_loadout(self, char_id: str, skill_slot: int | None = None) -> None:
        if not self.source_picker.set_current_char_id(char_id, emit_signal=False):
            return
        self._current_source_id = char_id
        self._current_source_slot = self._populate_loadout_skill_combo(
            self.source_skill_combo, char_id, skill_slot
        )
        self._refresh_results()

    def _set_compare_loadout(self, char_id: str, skill_slot: int | None = None) -> None:
        if not self.compare_picker.set_current_char_id(char_id, emit_signal=False):
            return
        self._current_compare_id = char_id
        self._current_compare_slot = self._populate_loadout_skill_combo(
            self.compare_skill_combo, char_id, skill_slot
        )
        self._refresh_compare_panel()

    def _set_source_by_char_id(self, char_id: str) -> None:
        self._set_source_loadout(char_id, None)

    def _set_compare_by_char_id(self, char_id: str) -> None:
        self._set_compare_loadout(char_id, None)

    def _select_operator_by_query(self, query: str, *, silent: bool = False) -> bool:
        if not self.loadout_engine:
            return False
        try:
            _, lo = self.loadout_engine.resolve_loadout(query)
        except OperatorLookupError as exc:
            if not silent:
                self.statusBar().showMessage(f"검색 실패: {exc}")
            return False
        self._set_source_loadout(lo.operator.char_id, lo.skill_slot)
        return True

    # ------------------------------------------------------------------ Event slots
    def _on_source_selected(self, char_id: str) -> None:
        if self._updating_controls or not char_id:
            return
        self._set_source_loadout(char_id, None)

    def _on_source_skill_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        slot = self.source_skill_combo.itemData(index)
        if slot is not None:
            self._current_source_slot = int(slot)
            self._refresh_results()

    def _on_compare_selected(self, char_id: str) -> None:
        if self._updating_controls or not char_id:
            return
        self._set_compare_loadout(char_id, None)

    def _on_compare_skill_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        slot = self.compare_skill_combo.itemData(index)
        if slot is not None:
            self._current_compare_slot = int(slot)
            self._refresh_compare_panel()

    def _on_mode_changed(self) -> None:
        if self._updating_controls:
            return
        self._refresh_results()

    def _on_same_prof_toggled(self, checked: bool) -> None:
        if checked and self.chk_diff_prof.isChecked():
            self.chk_diff_prof.setChecked(False)
        self._refresh_results()

    def _on_diff_prof_toggled(self, checked: bool) -> None:
        if checked and self.chk_same_prof.isChecked():
            self.chk_same_prof.setChecked(False)
        self._refresh_results()

    def _on_weight_slider_changed(self) -> None:
        dragging = False
        for g_key, slider in self.weight_sliders.items():
            self.weight_value_labels[g_key].setText(f"{slider.value() / 10.0:.1f}")
            if slider.isSliderDown():
                dragging = True
        if self._updating_controls:
            return
        custom_idx = self.mode_combo.findData("custom")
        if custom_idx >= 0 and self.mode_combo.currentIndex() != custom_idx:
            self._updating_controls = True
            try:
                self.mode_combo.setCurrentIndex(custom_idx)
            finally:
                self._updating_controls = False
        if dragging:
            if not self._weight_throttle_timer.isActive():
                self._weight_throttle_timer.start()
        else:
            self._weight_throttle_timer.stop()
            self._refresh_results()

    def _flush_weight_slider(self) -> None:
        if self._weight_throttle_timer.isActive():
            self._weight_throttle_timer.stop()
        self._refresh_results()

    def _reset_weights(self) -> None:
        self._updating_controls = True
        try:
            for g_key, slider in self.weight_sliders.items():
                val = int(round(LOADOUT_GROUP_WEIGHTS.get(g_key, 1.0) * 10))
                slider.setValue(val)
                self.weight_value_labels[g_key].setText(f"{val / 10.0:.1f}")
            full_idx = self.mode_combo.findData("full")
            if full_idx >= 0:
                self.mode_combo.setCurrentIndex(full_idx)
        finally:
            self._updating_controls = False
        self._refresh_results()

    def _parse_loadout_id(self, loadout_id: str) -> tuple[str, int]:
        char_id, slot_str = loadout_id.rsplit("#S", 1)
        return char_id, int(slot_str)

    def _on_table_selection_changed(self) -> None:
        rows = self.results_table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        if 0 <= row < len(self._displayed_match_ids):
            cid, slot = self._parse_loadout_id(self._displayed_match_ids[row])
            self._set_compare_loadout(cid, slot)

    def _on_table_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._displayed_match_ids):
            cid, slot = self._parse_loadout_id(self._displayed_match_ids[row])
            self._set_source_loadout(cid, slot)

    # ------------------------------------------------------------------ Rendering
    def _current_custom_weights(self) -> dict[str, float]:
        return {g: slider.value() / 10.0 for g, slider in self.weight_sliders.items()}

    def _refresh_results(self) -> None:
        if not self.loadout_engine or not self._current_source_id:
            return

        t0 = time.perf_counter()
        mode: LoadoutVectorMode = self.mode_combo.currentData() or "full"
        custom_weights = self._current_custom_weights() if mode == "custom" else None

        src_lo, matches = self.loadout_engine.find_similar(
            self._current_source_id,
            skill_slot=self._current_source_slot,
            top_k=self.topk_spin.value(),
            mode=mode,
            custom_weights=custom_weights,
            exclude_same_operator=self.chk_exclude_same_op.isChecked(),
            profession=self.prof_combo.currentData(),
            rarity=self.rarity_combo.currentData(),
            same_profession=self.chk_same_prof.isChecked(),
            exclude_same_profession=self.chk_diff_prof.isChecked(),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self._render_source_card(src_lo)
        self._render_results_table(src_lo, matches)

        self.statusBar().showMessage(
            f"기준: {src_lo.display_name} | 모드: {self.mode_combo.currentText()} | "
            f"{len(self.loadout_engine.bundle.loadouts)}개 로드아웃 중 상위 {len(matches)}개 계산 ({elapsed_ms:.2f} ms)"
        )

        if matches:
            cur_cmp_lid = (
                f"{self._current_compare_id}#S{self._current_compare_slot}"
                if self._current_compare_id and self._current_compare_slot is not None
                else None
            )
            target_lid = (
                cur_cmp_lid
                if cur_cmp_lid in self._displayed_match_ids
                else matches[0].loadout.loadout_id
            )
            row_idx = self._displayed_match_ids.index(target_lid)
            self.results_table.blockSignals(True)
            try:
                self.results_table.selectRow(row_idx)
            finally:
                self.results_table.blockSignals(False)
            cid, slot = self._parse_loadout_id(target_lid)
            self._set_compare_loadout(cid, slot)
        else:
            self._refresh_compare_panel()

    def _render_source_card(self, lo: OperatorLoadout) -> None:
        op = lo.operator
        cyc = lo.cycle
        inact = cyc.inactive
        ev = cyc.active
        prof_kr = PROFESSION_KR.get(op.profession, op.profession)
        sub_kr = op.sub_profession_name or op.sub_profession_id
        pos_kr = "원거리" if op.position == "RANGED" else "근거리"
        dmg_kr = DAMAGE_TYPE_KR.get(ev.damage_type, ev.damage_type)
        arch_kr = ARCHETYPE_KR.get(cyc.archetype, cyc.archetype)

        self.source_card_title.setText(lo.display_name)
        self.source_card_sub.setText(
            f"{op.rarity}★  |  {prof_kr} ({sub_kr})  |  {pos_kr} · {dmg_kr} · {arch_kr}"
        )
        caps_line = ", ".join(lo.capabilities[:6]) if lo.capabilities else "-"
        sp_line = (
            f"SP {lo.skill.init_sp}/{lo.skill.sp_cost}"
            if lo.skill is not None
            else "스킬 없음"
        )
        if cyc.archetype in ("PASSIVE", "INFINITE"):
            cyc_txt = f"첫발동 {cyc.first_cast_sec:.1f}s · 상시/무한(100%)"
        else:
            cyc_txt = (
                f"첫발동 {cyc.first_cast_sec:.1f}s · 주기 {cyc.cycle_sec:.1f}s "
                f"(지속 {cyc.active_duration_sec:.1f}s · {cyc.uptime*100:.0f}%)"
            )
        off_txt = "공격불가" if not inact.can_attack else f"평시DPS {inact.inactive_single_dps:.0f}"
        blk_txt = (
            f"{inact.inactive_block}→{ev.active_block}저지"
            if inact.inactive_block != ev.active_block
            else f"{ev.active_block}저지"
        )
        tok_line = ""
        if cyc.token is not None:
            tk = cyc.token
            k_kr = TOKEN_KIND_KR.get(tk.kind, tk.kind)
            if tk.kind == "TRAP":
                dps_str = (
                    f" · 함정DPS {tk.cycle_dps:.0f} (활성 {tk.active_dps:.0f})"
                    if tk.can_attack
                    else ""
                )
                tok_line = f"\n유틸리티: {tk.name} [{k_kr}] 코스트 {tk.cost} · 쿨 {tk.respawn_time}s{dps_str}"
            else:
                dps_str = f" · DPS {tk.cycle_dps:.0f}" if tk.can_attack else ""
                tok_line = (
                    f"\n유틸리티: {tk.name} [{k_kr}] HP {tk.active_hp:.0f} / DEF {tk.active_def:.0f} "
                    f"/ {tk.block_cnt}저지{dps_str}"
                )
        self.source_stats_label.setText(
            f"활성DPS {ev.single_target_dps:.0f} (다수 {ev.multi_target_dps:.0f})  |  사이클DPS {cyc.cycle_single_dps:.0f}\n"
            f"{off_txt}  |  스킬의존 {cyc.skill_dps_dependency*100:.0f}%  |  {blk_txt}\n"
            f"{cyc_txt}  |  {sp_line}{tok_line}\n"
            f"단독 특성: {caps_line}"
        )

    def _render_results_table(self, src_lo: OperatorLoadout, matches: list) -> None:
        self.results_header_label.setText(
            f"'{src_lo.display_name}' 기준 유사 로드아웃 ({self.mode_combo.currentText()})"
        )
        self._displayed_match_ids = [m.loadout.loadout_id for m in matches]

        self.results_table.setUpdatesEnabled(False)
        self.results_table.blockSignals(True)
        try:
            if self.results_table.rowCount() != len(matches):
                self.results_table.setRowCount(len(matches))
            for row, match in enumerate(matches):
                lo = match.loadout
                op = lo.operator
                cyc = lo.cycle
                ev = cyc.active
                gs = match.group_similarities
                prof_kr = PROFESSION_KR.get(op.profession, op.profession)

                values = (
                    str(row + 1),
                    f"{match.cosine_similarity:.4f}",
                    f"{gs.get('offense', 0.0):.3f}",
                    f"{gs.get('survivability', 0.0):.3f}",
                    f"{gs.get('utility', 0.0):.3f}",
                    f"{gs.get('skill', 0.0):.3f}",
                    f"{gs.get('role', 0.0):.3f}",
                    op.name,
                    lo.skill_short_label,
                    f"{op.rarity}★",
                    prof_kr,
                    f"{ev.single_target_dps:.0f}",
                    f"{cyc.cycle_single_dps:.0f}",
                    f"{cyc.uptime*100:.0f}%",
                    f"{cyc.skill_dps_dependency*100:.0f}%",
                )
                scores_for_tint = {
                    1: match.cosine_similarity,
                    2: gs.get("offense", 0.0),
                    3: gs.get("survivability", 0.0),
                    4: gs.get("utility", 0.0),
                    5: gs.get("skill", 0.0),
                    6: gs.get("role", 0.0),
                }

                for col, text in enumerate(values):
                    item = self.results_table.item(row, col)
                    if item is None:
                        item = QTableWidgetItem(text)
                        item.setTextAlignment(
                            (Qt.AlignRight if col in (0, 1, 2, 3, 4, 5, 6, 9, 11, 12, 13, 14) else Qt.AlignLeft)
                            | Qt.AlignVCenter
                        )
                        if col == 1:
                            item.setFont(self._bold_font)
                        self.results_table.setItem(row, col, item)
                    else:
                        item.setText(text)

                    if col in scores_for_tint:
                        tint = _similarity_cell_tint(scores_for_tint[col])
                        item.setBackground(tint if tint is not None else self._transparent_brush)
        finally:
            self.results_table.blockSignals(False)
            self.results_table.setUpdatesEnabled(True)

    def _refresh_compare_panel(self) -> None:
        if not self.loadout_engine or not self._current_source_id or not self._current_compare_id:
            return

        comp = self.loadout_engine.compare(
            self._current_source_id,
            self._current_compare_id,
            skill_slot_a=self._current_source_slot,
            skill_slot_b=self._current_compare_slot,
        )
        lo_a, lo_b = comp.source, comp.target
        a, b = lo_a.operator, lo_b.operator

        self.compare_headline.setText(
            f"A: {lo_a.display_name}   vs   B: {lo_b.display_name}"
        )

        scores = {
            "full": comp.cosine_similarity_full,
            "stats": comp.cosine_similarity_stats,
            "offense": comp.group_similarities.get("offense", 0.0),
            "survivability": comp.group_similarities.get("survivability", 0.0),
            "utility": comp.group_similarities.get("utility", 0.0),
            "skill": comp.group_similarities.get("skill", 0.0),
            "role": comp.group_similarities.get("role", 0.0),
        }
        for key, score in scores.items():
            bar = self.axis_bars[key]
            bar.setValue(_score_to_bar_value(score))
            bar.setFormat(f"{score:+.4f}")
            color = _score_bar_color(score)
            if bar.property("_last_color") != color:
                bar.setProperty("_last_color", color)
                bar.setStyleSheet(
                    f"QProgressBar::chunk {{ background-color: {color}; border-radius: 4px; }}"
                )

        # Populate grouped diff table (concise numeric highlights for skill group)
        rows_data: list[tuple[bool, tuple[str, str, str, str], float]] = []
        for g_name, diffs in comp.feature_diffs_by_group.items():
            g_score = comp.group_similarities.get(g_name, 0.0)
            rows_data.append(
                (True, (f"[{GROUP_KR.get(g_name, g_name)} / {g_name}]", "", "", f"유사도 {g_score:+.3f}"), 0.0)
            )
            feat_iter = (
                ((k, diffs[k]) for k in LOADOUT_SKILL_SUMMARY_KEYS if k in diffs)
                if g_name == "skill"
                else diffs.items()
            )
            for feat, (va, vb, diff) in feat_iter:
                label = FEATURE_KR.get(feat, feat)
                is_float = feat in (
                    "inactive_single_dps",
                    "inactive_multi_dps",
                    "active_interval",
                    "active_single_dps",
                    "active_multi_dps",
                    "cycle_single_dps",
                    "cycle_multi_dps",
                    "token_cycle_dps",
                    "combined_cycle_dps",
                    "skill_dps_dependency",
                    "trait_self_hps",
                    "trait_evasion",
                    "ongoing_dp_drain",
                    "dp_refund_ratio",
                    "dps_per_cost",
                    "init_sp_ratio",
                    "first_cast_sec",
                    "cycle_sec",
                    "active_duration_sec",
                    "uptime",
                )
                fmt = "{:.2f}" if is_float else "{:.0f}"
                diff_fmt = "{:+.2f}" if is_float else "{:+.0f}"
                rows_data.append(
                    (False, (f"  {label}", fmt.format(va), fmt.format(vb), diff_fmt.format(diff)), diff)
                )

        # Update detailed skill/talent/module HTML only when compared loadout pair changes
        pair_key = (a.char_id, lo_a.skill_slot, b.char_id, lo_b.skill_slot)
        if self._last_kit_pair != pair_key:
            self._last_kit_pair = pair_key
            html_content = (
                _render_operator_kit_html(a, "[기준 A]", "#38bdf8", equipped_slot=lo_a.skill_slot)
                + _render_operator_kit_html(b, "[대상 B]", "#34d399", equipped_slot=lo_b.skill_slot)
            )
            self.kit_detail_browser.setHtml(html_content)

        self._refresh_combat_sim()

        self.diff_table.setUpdatesEnabled(False)
        try:
            self.diff_table.setHorizontalHeaderLabels(
                ["활성 지표", f"{a.name}\n(S{lo_a.skill_slot})", f"{b.name}\n(S{lo_b.skill_slot})", "차이 (B-A)"]
            )
            if self.diff_table.rowCount() != len(rows_data):
                self.diff_table.setRowCount(len(rows_data))
            for r_idx, (is_header, cells, diff_val) in enumerate(rows_data):
                for c_idx, text in enumerate(cells):
                    item = self.diff_table.item(r_idx, c_idx)
                    if item is None:
                        item = QTableWidgetItem(text)
                        self.diff_table.setItem(r_idx, c_idx, item)
                    else:
                        item.setText(text)
                    if is_header:
                        item.setFont(self._bold_font)
                        item.setBackground(QColor("#1e293b"))
                        item.setForeground(QColor("#38bdf8"))
                        item.setTextAlignment(
                            (Qt.AlignRight if c_idx == 3 else Qt.AlignLeft) | Qt.AlignVCenter
                        )
                    else:
                        item.setBackground(self._transparent_brush)
                        item.setTextAlignment(
                            (Qt.AlignLeft if c_idx == 0 else Qt.AlignRight) | Qt.AlignVCenter
                        )
                        if c_idx == 3:
                            if diff_val > 0:
                                item.setForeground(QColor("#34d399"))
                            elif diff_val < 0:
                                item.setForeground(QColor("#fb7185"))
                            else:
                                item.setForeground(QColor("#64748b"))
                        else:
                            item.setForeground(QColor("#e2e8f0"))
        finally:
            self.diff_table.setUpdatesEnabled(True)

    def _populate_sim_skill_combo(
        self, combo: QComboBox, op: OperatorStats, default_slot: int = 0
    ) -> None:
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem(f"{op.name} · 평타 (기본)", 0)
            for s in op.skills:
                combo.addItem(f"{op.name} · S{s.slot} {s.name}", s.slot)
            idx = combo.findData(default_slot)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            combo.blockSignals(False)

    def _refresh_combat_sim(self) -> None:
        if not self.engine or not self._current_source_id or not self._current_compare_id:
            return
        _, a = self.engine.resolve_operator(self._current_source_id)
        _, b = self.engine.resolve_operator(self._current_compare_id)

        eq_slot_a = int(self._current_source_slot or 0)
        eq_slot_b = int(self._current_compare_slot or 0)
        pair_key = (a.char_id, eq_slot_a, b.char_id, eq_slot_b)
        if self._last_sim_pair != pair_key:
            prev = self._last_sim_pair
            self._last_sim_pair = pair_key
            if prev is None or (prev[0], prev[1]) != (a.char_id, eq_slot_a):
                self._populate_sim_skill_combo(self.sim_skill_a, a, default_slot=eq_slot_a)
            if prev is None or (prev[2], prev[3]) != (b.char_id, eq_slot_b):
                self._populate_sim_skill_combo(self.sim_skill_b, b, default_slot=eq_slot_b)

        slot_a = int(self.sim_skill_a.currentData() or 0)
        slot_b = int(self.sim_skill_b.currentData() or 0)

        e_def = float(self.sim_enemy_def.value())
        e_res = float(self.sim_enemy_res.value())
        frag = self.sim_fragile.value() / 100.0
        elem_frag = self.sim_elem_fragile.value() / 100.0

        ca = evaluate_loadout_cycle(
            a,
            skill_slot=slot_a,
            enemy_def=e_def,
            enemy_res=e_res,
            fragile_pct=frag,
            elemental_fragile_pct=elem_frag,
        )
        cb = evaluate_loadout_cycle(
            b,
            skill_slot=slot_b,
            enemy_def=e_def,
            enemy_res=e_res,
            fragile_pct=frag,
            elemental_fragile_pct=elem_frag,
        )
        ea, eb = ca.active, cb.active
        ia, ib = ca.inactive, cb.inactive

        a_hit_txt = "공격중지" if ea.stops_attacking else (f"{ea.hit_damage:.1f}" + (" [5%]" if ea.hit_scratch_floor else ""))
        b_hit_txt = "공격중지" if eb.stops_attacking else (f"{eb.hit_damage:.1f}" + (" [5%]" if eb.hit_scratch_floor else ""))
        a_off_txt = "공격불가" if not ia.can_attack else f"{ia.inactive_single_dps:.1f}"
        b_off_txt = "공격불가" if not ib.can_attack else f"{ib.inactive_single_dps:.1f}"
        a_cyc_txt = (
            f"첫{ca.first_cast_sec:.0f}s/상시"
            if ca.archetype in ("PASSIVE", "INFINITE")
            else f"첫{ca.first_cast_sec:.0f}s/{ca.cycle_sec:.1f}s({ca.uptime*100:.0f}%)"
        )
        b_cyc_txt = (
            f"첫{cb.first_cast_sec:.0f}s/상시"
            if cb.archetype in ("PASSIVE", "INFINITE")
            else f"첫{cb.first_cast_sec:.0f}s/{cb.cycle_sec:.1f}s({cb.uptime*100:.0f}%)"
        )

        rows: list[tuple[str, str, str, str, float]] = [
            (
                "스킬 유형 / 속성",
                f"{ARCHETYPE_KR.get(ca.archetype, ca.archetype)} · {DAMAGE_TYPE_KR.get(ea.damage_type, ea.damage_type)}",
                f"{ARCHETYPE_KR.get(cb.archetype, cb.archetype)} · {DAMAGE_TYPE_KR.get(eb.damage_type, eb.damage_type)}",
                "-",
                0.0,
            ),
            (
                "평시(비활성) 단일 DPS",
                a_off_txt,
                b_off_txt,
                f"{ib.inactive_single_dps - ia.inactive_single_dps:+.1f}",
                ib.inactive_single_dps - ia.inactive_single_dps,
            ),
            (
                "활성 타당 ATK / 1타 피해",
                f"{ea.active_atk_per_hit:.0f} / {a_hit_txt}",
                f"{eb.active_atk_per_hit:.0f} / {b_hit_txt}",
                f"{eb.hit_damage - ea.hit_damage:+.1f}",
                eb.hit_damage - ea.hit_damage,
            ),
            (
                "활성 단일 DPS (연사×타겟)",
                f"{ea.single_target_dps:.1f} ({ea.hit_count}×{ea.max_targets})",
                f"{eb.single_target_dps:.1f} ({eb.hit_count}×{eb.max_targets})",
                f"{eb.single_target_dps - ea.single_target_dps:+.1f}",
                eb.single_target_dps - ea.single_target_dps,
            ),
            (
                "활성 다수 타겟 DPS",
                f"{ea.multi_target_dps:.1f}",
                f"{eb.multi_target_dps:.1f}",
                f"{eb.multi_target_dps - ea.multi_target_dps:+.1f}",
                eb.multi_target_dps - ea.multi_target_dps,
            ),
            (
                "사이클 평균 단일 DPS",
                f"{ca.cycle_single_dps:.1f}",
                f"{cb.cycle_single_dps:.1f}",
                f"{cb.cycle_single_dps - ca.cycle_single_dps:+.1f}",
                cb.cycle_single_dps - ca.cycle_single_dps,
            ),
            (
                "사이클 평균 다수 DPS",
                f"{ca.cycle_multi_dps:.1f}",
                f"{cb.cycle_multi_dps:.1f}",
                f"{cb.cycle_multi_dps - ca.cycle_multi_dps:+.1f}",
                cb.cycle_multi_dps - ca.cycle_multi_dps,
            ),
            (
                "첫발동 / 주기 (가동률)",
                a_cyc_txt,
                b_cyc_txt,
                f"{(cb.uptime - ca.uptime)*100:+.0f}%",
                cb.uptime - ca.uptime,
            ),
            (
                "스킬 화력 의존도",
                f"{ca.skill_dps_dependency*100:.0f}%",
                f"{cb.skill_dps_dependency*100:.0f}%",
                f"{(cb.skill_dps_dependency - ca.skill_dps_dependency)*100:+.0f}%",
                0.0,
            ),
            (
                "평시→활성 저지 / DEF",
                f"{ia.inactive_block}→{ea.active_block} / {ia.inactive_def:.0f}→{ea.active_def:.0f}",
                f"{ib.inactive_block}→{eb.active_block} / {ib.inactive_def:.0f}→{eb.active_def:.0f}",
                "-",
                0.0,
            ),
            (
                "활성 공속 / 사거리",
                f"{ea.active_interval:.2f}s / {ea.active_range_tiles}칸",
                f"{eb.active_interval:.2f}s / {eb.active_range_tiles}칸",
                "-",
                0.0,
            ),
            (
                "소환물/장치 (사이클 DPS)",
                (
                    f"{ca.token.name} ({ca.token.cycle_dps:.0f})"
                    if ca.token is not None and ca.token.can_attack
                    else (f"{ca.token.name} [{TOKEN_KIND_KR.get(ca.token.kind, ca.token.kind)}]" if ca.token is not None else "-")
                ),
                (
                    f"{cb.token.name} ({cb.token.cycle_dps:.0f})"
                    if cb.token is not None and cb.token.can_attack
                    else (f"{cb.token.name} [{TOKEN_KIND_KR.get(cb.token.kind, cb.token.kind)}]" if cb.token is not None else "-")
                ),
                f"{(cb.token.cycle_dps if cb.token else 0.0) - (ca.token.cycle_dps if ca.token else 0.0):+.1f}",
                (cb.token.cycle_dps if cb.token else 0.0) - (ca.token.cycle_dps if ca.token else 0.0),
            ),
            (
                "본체+소환물 합산 사이클 DPS",
                f"{ca.combined_cycle_dps:.1f}",
                f"{cb.combined_cycle_dps:.1f}",
                f"{cb.combined_cycle_dps - ca.combined_cycle_dps:+.1f}",
                cb.combined_cycle_dps - ca.combined_cycle_dps,
            ),
        ]

        a_hdr = f"{a.name}\n({'평타' if slot_a == 0 else f'S{slot_a}'})"
        b_hdr = f"{b.name}\n({'평타' if slot_b == 0 else f'S{slot_b}'})"
        self.combat_sim_table.setUpdatesEnabled(False)
        try:
            self.combat_sim_table.setHorizontalHeaderLabels(["전투 지표", a_hdr, b_hdr, "차이 (B-A)"])
            if self.combat_sim_table.rowCount() != len(rows):
                self.combat_sim_table.setRowCount(len(rows))
            for r_idx, (label, va, vb, diff_txt, diff_val) in enumerate(rows):
                for c_idx, text in enumerate((label, va, vb, diff_txt)):
                    item = self.combat_sim_table.item(r_idx, c_idx)
                    if item is None:
                        item = QTableWidgetItem(text)
                        self.combat_sim_table.setItem(r_idx, c_idx, item)
                    else:
                        item.setText(text)
                    item.setTextAlignment(
                        (Qt.AlignLeft if c_idx == 0 else Qt.AlignRight) | Qt.AlignVCenter
                    )
                    if c_idx == 3:
                        if diff_val > 0:
                            item.setForeground(QColor("#34d399"))
                        elif diff_val < 0:
                            item.setForeground(QColor("#fb7185"))
                        else:
                            item.setForeground(QColor("#64748b"))
        finally:
            self.combat_sim_table.setUpdatesEnabled(True)

    # ------------------------------------------------------------------ Async sync/build
    def _start_pipeline(self, *, run_sync: bool, update_lock: bool) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.btn_sync.setEnabled(False)
        self.btn_rebuild.setEnabled(False)
        msg = "업스트림 동기화 및 벡터 재빌드 중..." if run_sync else "로컬 캐시에서 벡터 재빌드 중..."
        self.statusBar().showMessage(msg)

        self._worker = PipelineWorker(update_lock=update_lock, run_sync=run_sync)
        self._worker.finished_ok.connect(self._on_pipeline_done)
        self._worker.failed.connect(self._on_pipeline_failed)
        self._worker.start()

    def _on_pipeline_done(self, summary: str) -> None:
        self.btn_sync.setEnabled(True)
        self.btn_rebuild.setEnabled(True)
        self._load_engine(initial=False)
        self.statusBar().showMessage(summary)

    def _on_pipeline_failed(self, error_msg: str) -> None:
        self.btn_sync.setEnabled(True)
        self.btn_rebuild.setEnabled(True)
        self.statusBar().showMessage(f"작업 실패: {error_msg}")
        QMessageBox.warning(self, "데이터 파이프라인 오류", error_msg)


def launch_gui(
    argv: list[str] | None = None,
    *,
    initial_tab: str | None = None,
    initial_stage: str | None = None,
) -> int:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    from .app_icon import load_app_icon, set_windows_app_id

    set_windows_app_id()
    app = QApplication(argv if argv is not None else sys.argv)
    app.setWindowIcon(load_app_icon())
    app.setStyleSheet(DARK_STYLESHEET)

    window = StonefishWindow()
    if initial_tab == "stage_map" or initial_stage:
        window.open_stage_map(initial_stage)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(launch_gui())
