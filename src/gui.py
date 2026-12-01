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

from src.config import ARTIFACTS_DIR, DEFAULT_GROUP_WEIGHTS, LOCK_FILE, ensure_runtime_files
from src.gui_surface_tabs import PointSurfaceMatchTab, SurfaceCompareTab
from src.models import ArtifactMetadata, OperatorStats
from src.similarity import OperatorLookupError, SimilarityEngine, VectorMode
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
    "kit": "스킬/킷",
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

KIT_NUMERIC_SUMMARY_KEYS: tuple[str, ...] = (
    "kit.avg_sp_cost",
    "kit.max_init_sp_ratio",
    "kit.max_duration",
    "kit.max_atk_multiplier",
    "kit.max_target_count",
    "kit.skill_range_expansion",
    "kit.module_count",
)

FEATURE_KR: dict[str, str] = {
    "effective_atk": "최종 공격력",
    "base_attack_time": "공격 간격 (초)",
    "dps_raw": "평타 DPS",
    "range_tiles": "공격 범위 칸 수",
    "range_max_forward": "정면 최대 사거리",
    "effective_hp": "최종 체력 (HP)",
    "effective_def": "최종 방어력 (DEF)",
    "effective_magic_resistance": "마법 저항 (RES)",
    "block_cnt": "저지 가능 수",
    "cost": "배치 코스트",
    "respawn_time": "재배치 시간 (초)",
    "is_ranged": "원거리 여부 (1/0)",
    "rarity": "레어도 (★)",
    "kit.avg_sp_cost": "평균 스킬 SP",
    "kit.max_init_sp_ratio": "최대 초기 SP 비율",
    "kit.max_duration": "최대 지속시간 (초)",
    "kit.max_atk_multiplier": "최대 공격 배율 (x)",
    "kit.max_target_count": "최대 동시 타겟 수",
    "kit.skill_range_expansion": "스킬 사거리 확장",
    "kit.module_count": "개방 가능 모듈 수",
}

MODE_ITEMS: list[tuple[str, VectorMode]] = [
    ("전체 (스탯 + 스킬/킷 + 직군)", "full"),
    ("순수 스탯 (화력+생존+운영)", "stats"),
    ("스킬/킷 전용 (Kit)", "kit"),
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


def _render_operator_kit_html(op: OperatorStats, badge_prefix: str, accent: str) -> str:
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
            parts.append(
                f'<div style="background:#0f141b;border:1px solid #243041;border-radius:5px;'
                f'padding:6px 8px;margin-top:4px;font-size:12px;">'
                f'<div style="font-weight:700;color:#f8fafc;">S{s.slot}. {esc(s.name)} '
                f'<span style="color:#f59e0b;font-weight:600;font-size:11px;">'
                f'[{esc(sp_kr)}/{esc(st_kr)} | SP {s.init_sp}/{s.sp_cost} | {dur}{extra}{rng}]</span></div>'
                f'<div style="color:#cbd5e1;margin-top:2px;line-height:1.4;">{esc(s.description)}</div>'
                f'</div>'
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
        self.surface_engine: SurfaceEngine | None = None
        self.metadata: ArtifactMetadata | None = None
        self._worker: PipelineWorker | None = None
        self._updating_controls = False
        self._current_source_id: str | None = None
        self._current_compare_id: str | None = None
        self._last_kit_pair: tuple[str, str] | None = None
        self._displayed_match_ids: list[str] = []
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

        self.tabs.addTab(max_tab, "만렙 벡터 유사도")
        self.tabs.addTab(self.surface_tab, "일반 모드 (면 vs 면)")
        self.tabs.addTab(self.point_match_tab, "고급 모드 (점 vs 면)")

        root_layout.addWidget(self.tabs, stretch=1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("준비 완료")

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

        # 1. Source operator picker
        op_box = QGroupBox("기준 오퍼레이터")
        op_layout = QVBoxLayout(op_box)
        op_layout.setSpacing(6)

        self.source_combo = QComboBox()
        self.source_combo.setEditable(True)
        self.source_combo.setInsertPolicy(QComboBox.NoInsert)
        self.source_combo.lineEdit().setPlaceholderText("이름, 영문명 또는 char_id 검색...")
        self.source_combo.currentIndexChanged.connect(self._on_source_index_changed)
        self.source_combo.lineEdit().returnPressed.connect(self._on_source_return_pressed)
        op_layout.addWidget(self.source_combo)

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

        layout.addWidget(filter_box)

        # 3. Live group weight sliders
        weight_box = QGroupBox("그룹 가중치 실험 (실시간 반영)")
        weight_layout = QVBoxLayout(weight_box)
        weight_layout.setSpacing(6)

        self.weight_sliders: dict[str, QSlider] = {}
        self.weight_value_labels: dict[str, QLabel] = {}

        for g_key in ("offense", "survivability", "utility", "kit", "role"):
            row = QHBoxLayout()
            lbl = QLabel(f"{GROUP_KR[g_key]} ({g_key})")
            lbl.setMinimumWidth(115)
            lbl.setStyleSheet("font-size: 12px; color: #cbd5e1;")

            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 20)  # 0.0 to 2.0 in 0.1 steps
            default_val = int(round(DEFAULT_GROUP_WEIGHTS.get(g_key, 1.0) * 10))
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
            "킷",
            "직군",
            "이름",
            "레어",
            "직군명",
            "세부직군",
            "HP",
            "ATK",
            "DEF",
            "RES",
            "코스트",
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
        col_widths = [40, 64, 52, 52, 52, 52, 52, 118, 42, 70, 105, 54, 52, 46, 42, 46]
        for col, width in enumerate(col_widths):
            if col in (7, 10):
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

        cmp_box = QGroupBox("1:1 전술 비교")
        cmp_layout = QVBoxLayout(cmp_box)
        cmp_layout.setSpacing(8)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("비교 대상"))
        self.compare_combo = QComboBox()
        self.compare_combo.setEditable(True)
        self.compare_combo.setInsertPolicy(QComboBox.NoInsert)
        self.compare_combo.currentIndexChanged.connect(self._on_compare_index_changed)
        self.compare_combo.lineEdit().returnPressed.connect(self._on_compare_return_pressed)
        target_row.addWidget(self.compare_combo, stretch=1)
        cmp_layout.addLayout(target_row)

        self.compare_headline = QLabel("왼쪽 표에서 오퍼레이터를 클릭하세요.")
        self.compare_headline.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.compare_headline.setWordWrap(True)
        cmp_layout.addWidget(self.compare_headline)

        # Axis similarity gauges
        gauge_grid = QGridLayout()
        gauge_grid.setVerticalSpacing(5)
        gauge_grid.setHorizontalSpacing(8)
        self.axis_bars: dict[str, QProgressBar] = {}
        axis_specs = [
            ("full", "전체 (스탯+킷+직군)"),
            ("stats", "순수 스탯 종합"),
            ("offense", "화력 (Offense)"),
            ("survivability", "생존 (Survivability)"),
            ("utility", "운영 (Utility)"),
            ("kit", "스킬/킷 (Kit)"),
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
        layout.addWidget(self.compare_subtabs, stretch=1)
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

        self.meta_badge.setText(
            f"{metadata.server.upper()} | commit {metadata.commit_sha[:10]} | "
            f"{metadata.operator_count}명 | {metadata.total_dimensions}차원 | v{metadata.schema_version}{lock_note}"
        )

        self._populate_operator_combos(bundle.operators, preserve_selection=not initial)

        if initial and not self._current_source_id:
            if not self._select_operator_by_query("실버애쉬", silent=True):
                if bundle.operators:
                    self._set_source_by_char_id(bundle.operators[0].char_id)
        else:
            self._refresh_results()

        self.surface_tab.set_engine(self.surface_engine, initial=initial)
        self.point_match_tab.set_engine(self.surface_engine, initial=initial)

    def _populate_operator_combos(
        self, operators: list[OperatorStats], *, preserve_selection: bool
    ) -> None:
        prev_src = self._current_source_id if preserve_selection else None
        prev_cmp = self._current_compare_id if preserve_selection else None

        sorted_ops = sorted(operators, key=lambda o: (-o.rarity, o.name))
        labels = [_format_operator_label(op) for op in sorted_ops]

        self._updating_controls = True
        try:
            for combo in (self.source_combo, self.compare_combo):
                combo.clear()
                for op, label in zip(sorted_ops, labels):
                    combo.addItem(label, op.char_id)
                completer = QCompleter(labels, combo)
                completer.setCaseSensitivity(Qt.CaseInsensitive)
                completer.setFilterMode(Qt.MatchContains)
                combo.setCompleter(completer)

            if prev_src:
                idx = self.source_combo.findData(prev_src)
                if idx >= 0:
                    self.source_combo.setCurrentIndex(idx)
            if prev_cmp:
                idx = self.compare_combo.findData(prev_cmp)
                if idx >= 0:
                    self.compare_combo.setCurrentIndex(idx)
        finally:
            self._updating_controls = False

    # ------------------------------------------------------------------ Selection helpers
    def _set_source_by_char_id(self, char_id: str) -> None:
        idx = self.source_combo.findData(char_id)
        if idx < 0:
            return
        self._updating_controls = True
        try:
            self.source_combo.setCurrentIndex(idx)
            self._current_source_id = char_id
        finally:
            self._updating_controls = False
        self._refresh_results()

    def _set_compare_by_char_id(self, char_id: str) -> None:
        idx = self.compare_combo.findData(char_id)
        if idx < 0:
            return
        self._updating_controls = True
        try:
            self.compare_combo.setCurrentIndex(idx)
            self._current_compare_id = char_id
        finally:
            self._updating_controls = False
        self._refresh_compare_panel()

    def _select_operator_by_query(self, query: str, *, silent: bool = False) -> bool:
        if not self.engine:
            return False
        try:
            _, op = self.engine.resolve_operator(query)
        except OperatorLookupError as exc:
            if not silent:
                self.statusBar().showMessage(f"검색 실패: {exc}")
            return False
        self._set_source_by_char_id(op.char_id)
        return True

    # ------------------------------------------------------------------ Event slots
    def _on_source_index_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        char_id = self.source_combo.itemData(index)
        if char_id:
            self._current_source_id = char_id
            self._refresh_results()

    def _on_source_return_pressed(self) -> None:
        text = self.source_combo.currentText().strip()
        if not text or not self.engine:
            return
        idx = self.source_combo.findText(text)
        if idx >= 0:
            self._set_source_by_char_id(self.source_combo.itemData(idx))
            return
        self._select_operator_by_query(text)

    def _on_compare_index_changed(self, index: int) -> None:
        if self._updating_controls or index < 0:
            return
        char_id = self.compare_combo.itemData(index)
        if char_id:
            self._current_compare_id = char_id
            self._refresh_compare_panel()

    def _on_compare_return_pressed(self) -> None:
        text = self.compare_combo.currentText().strip()
        if not text or not self.engine:
            return
        idx = self.compare_combo.findText(text)
        if idx >= 0:
            self._set_compare_by_char_id(self.compare_combo.itemData(idx))
            return
        try:
            _, op = self.engine.resolve_operator(text)
            self._set_compare_by_char_id(op.char_id)
        except OperatorLookupError as exc:
            self.statusBar().showMessage(f"비교 대상 검색 실패: {exc}")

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
                val = int(round(DEFAULT_GROUP_WEIGHTS.get(g_key, 1.0) * 10))
                slider.setValue(val)
                self.weight_value_labels[g_key].setText(f"{val / 10.0:.1f}")
            full_idx = self.mode_combo.findData("full")
            if full_idx >= 0:
                self.mode_combo.setCurrentIndex(full_idx)
        finally:
            self._updating_controls = False
        self._refresh_results()

    def _on_table_selection_changed(self) -> None:
        rows = self.results_table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        if 0 <= row < len(self._displayed_match_ids):
            self._set_compare_by_char_id(self._displayed_match_ids[row])

    def _on_table_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._displayed_match_ids):
            self._set_source_by_char_id(self._displayed_match_ids[row])

    # ------------------------------------------------------------------ Rendering
    def _current_custom_weights(self) -> dict[str, float]:
        return {g: slider.value() / 10.0 for g, slider in self.weight_sliders.items()}

    def _refresh_results(self) -> None:
        if not self.engine or not self._current_source_id:
            return

        t0 = time.perf_counter()
        mode: VectorMode = self.mode_combo.currentData() or "full"
        custom_weights = self._current_custom_weights() if mode == "custom" else None

        src_op, matches = self.engine.find_similar(
            self._current_source_id,
            top_k=self.topk_spin.value(),
            mode=mode,
            custom_weights=custom_weights,
            profession=self.prof_combo.currentData(),
            rarity=self.rarity_combo.currentData(),
            same_profession=self.chk_same_prof.isChecked(),
            exclude_same_profession=self.chk_diff_prof.isChecked(),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self._render_source_card(src_op)
        self._render_results_table(src_op, matches, mode)

        self.statusBar().showMessage(
            f"기준: {src_op.name} | 모드: {self.mode_combo.currentText()} | "
            f"{len(self.engine.bundle.operators)}명 중 상위 {len(matches)}명 계산 ({elapsed_ms:.2f} ms)"
        )

        if matches:
            target_id = (
                self._current_compare_id
                if self._current_compare_id in self._displayed_match_ids
                else matches[0].operator.char_id
            )
            row_idx = self._displayed_match_ids.index(target_id)
            self.results_table.blockSignals(True)
            try:
                self.results_table.selectRow(row_idx)
            finally:
                self.results_table.blockSignals(False)
            self._set_compare_by_char_id(target_id)
        else:
            self._refresh_compare_panel()

    def _render_source_card(self, op: OperatorStats) -> None:
        prof_kr = PROFESSION_KR.get(op.profession, op.profession)
        sub_kr = op.sub_profession_name or op.sub_profession_id
        pos_kr = "원거리" if op.position == "RANGED" else "근거리"

        app = f" ({op.appellation})" if op.appellation else ""
        self.source_card_title.setText(f"{op.name}{app}")
        self.source_card_sub.setText(
            f"{op.rarity}★  |  {prof_kr} ({sub_kr})  |  {pos_kr}  |  {op.char_id}"
        )
        self.source_stats_label.setText(
            f"HP {op.effective_hp}  |  ATK {op.effective_atk}  |  DEF {op.effective_def}  |  RES {op.effective_magic_resistance:g}\n"
            f"DPS {op.dps_raw:.1f}  |  공속 {op.base_attack_time:.2f}s  |  사거리 {op.range_tiles}칸 (전방 {op.range_max_forward})\n"
            f"코스트 {op.cost}  |  저지 {op.block_cnt}  |  재배치 {op.respawn_time}s  |  모듈 {op.modules.count}개"
        )

    def _render_results_table(self, src_op: OperatorStats, matches: list, mode: VectorMode) -> None:
        self.results_header_label.setText(
            f"'{src_op.name}' 기준 유사 오퍼레이터 ({self.mode_combo.currentText()})"
        )
        self._displayed_match_ids = [m.operator.char_id for m in matches]

        self.results_table.setUpdatesEnabled(False)
        self.results_table.blockSignals(True)
        try:
            if self.results_table.rowCount() != len(matches):
                self.results_table.setRowCount(len(matches))
            for row, match in enumerate(matches):
                op = match.operator
                gs = match.group_similarities
                prof_kr = PROFESSION_KR.get(op.profession, op.profession)
                sub_kr = op.sub_profession_name or op.sub_profession_id

                values = (
                    str(row + 1),
                    f"{match.cosine_similarity:.4f}",
                    f"{gs.get('offense', 0.0):.3f}",
                    f"{gs.get('survivability', 0.0):.3f}",
                    f"{gs.get('utility', 0.0):.3f}",
                    f"{gs.get('kit', 0.0):.3f}",
                    f"{gs.get('role', 0.0):.3f}",
                    op.name,
                    f"{op.rarity}★",
                    prof_kr,
                    sub_kr,
                    str(op.effective_hp),
                    str(op.effective_atk),
                    str(op.effective_def),
                    f"{op.effective_magic_resistance:g}",
                    str(op.cost),
                )
                scores_for_tint = {
                    1: match.cosine_similarity,
                    2: gs.get("offense", 0.0),
                    3: gs.get("survivability", 0.0),
                    4: gs.get("utility", 0.0),
                    5: gs.get("kit", 0.0),
                    6: gs.get("role", 0.0),
                }

                for col, text in enumerate(values):
                    item = self.results_table.item(row, col)
                    if item is None:
                        item = QTableWidgetItem(text)
                        item.setTextAlignment(
                            (Qt.AlignRight if col in (0, 1, 2, 3, 4, 5, 6, 8, 11, 12, 13, 14, 15) else Qt.AlignLeft)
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
        if not self.engine or not self._current_source_id or not self._current_compare_id:
            return

        comp = self.engine.compare(self._current_source_id, self._current_compare_id)
        a, b = comp.source, comp.target

        self.compare_headline.setText(
            f"A: {a.name} ({a.rarity}★ {PROFESSION_KR.get(a.profession, a.profession)})   vs   "
            f"B: {b.name} ({b.rarity}★ {PROFESSION_KR.get(b.profession, b.profession)})"
        )

        scores = {
            "full": comp.cosine_similarity_full,
            "stats": comp.cosine_similarity_stats,
            "offense": comp.group_similarities.get("offense", 0.0),
            "survivability": comp.group_similarities.get("survivability", 0.0),
            "utility": comp.group_similarities.get("utility", 0.0),
            "kit": comp.group_similarities.get("kit", 0.0),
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

        # Populate grouped diff table (keep kit concise with numeric highlights)
        rows_data: list[tuple[bool, tuple[str, str, str, str], float]] = []
        for g_name, diffs in comp.stat_diffs_by_group.items():
            g_score = comp.group_similarities.get(g_name, 0.0)
            rows_data.append(
                (True, (f"[{GROUP_KR.get(g_name, g_name)} / {g_name}]", "", "", f"유사도 {g_score:+.3f}"), 0.0)
            )
            feat_iter = (
                ((k, diffs[k]) for k in KIT_NUMERIC_SUMMARY_KEYS if k in diffs)
                if g_name == "kit"
                else diffs.items()
            )
            for feat, (va, vb, diff) in feat_iter:
                label = FEATURE_KR.get(feat, feat)
                is_float = feat in (
                    "base_attack_time",
                    "dps_raw",
                    "kit.max_init_sp_ratio",
                    "kit.max_atk_multiplier",
                )
                fmt = "{:.2f}" if is_float else "{:.0f}"
                diff_fmt = "{:+.2f}" if is_float else "{:+.0f}"
                rows_data.append(
                    (False, (f"  {label}", fmt.format(va), fmt.format(vb), diff_fmt.format(diff)), diff)
                )

        # Update detailed skill/talent/module HTML only when compared pair changes
        pair_key = (a.char_id, b.char_id)
        if self._last_kit_pair != pair_key:
            self._last_kit_pair = pair_key
            html_content = (
                _render_operator_kit_html(a, "[기준 A]", "#38bdf8")
                + _render_operator_kit_html(b, "[대상 B]", "#34d399")
            )
            self.kit_detail_browser.setHtml(html_content)

        self.diff_table.setUpdatesEnabled(False)
        try:
            self.diff_table.setHorizontalHeaderLabels(["스탯 지표", a.name, b.name, "차이 (B-A)"])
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


def launch_gui(argv: list[str] | None = None, *, smoke_test: bool = False) -> int:
    ensure_runtime_files()
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(argv if argv is not None else sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)

    window = StonefishWindow()
    if smoke_test:
        assert window.engine is not None, "Engine failed to load bundled artifacts"
        assert window.surface_engine is not None, "SurfaceEngine failed to initialize"
        assert window.source_combo.count() >= 300, "Unexpected operator count"
        assert window.results_table.rowCount() > 0, "Results table is empty"
        assert window.surface_tab.table.rowCount() > 0, "Surface tab table is empty"
        assert window.point_match_tab.table.rowCount() > 0, "Point-match tab table is empty"
        window.close()
        return 0

    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(launch_gui())
