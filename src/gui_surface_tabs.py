"""PyQt5 tabs for Normal Mode (Surface vs Surface) and Advanced Mode (Point vs Surface)."""

from __future__ import annotations

import time
from typing import Callable

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QCompleter,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.models import OperatorStats
from src.similarity import OperatorLookupError
from src.surface import SurfaceEngine, SurfaceMatch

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

SURFACE_FEATURE_KR: dict[str, str] = {
    "hp": "체력 (HP)",
    "atk": "공격력 (ATK)",
    "defense": "방어력 (DEF)",
    "magic_resistance": "마법 저항 (RES)",
    "dps_raw": "평타 DPS",
    "cost": "배치 코스트",
    "block_cnt": "저지 가능 수",
    "base_attack_time": "공격 간격 (초)",
    "respawn_time": "재배치 시간 (초)",
    "range_tiles": "공격 범위 칸 수",
    "range_max_forward": "정면 최대 사거리",
    "is_ranged": "원거리 여부 (1/0)",
}

QUICK_PICKS: tuple[str, ...] = (
    "실버애쉬",
    "수르트",
    "호시구마",
    "아미야",
    "엑시아",
    "텍사스",
)


def _format_op_label(op: OperatorStats) -> str:
    prof_kr = PROFESSION_KR.get(op.profession, op.profession)
    app = f" ({op.appellation})" if op.appellation and op.appellation != op.name else ""
    return f"{op.name}{app} [{op.rarity}★ {prof_kr}]"


def _closeness_color(closeness: float) -> str:
    if closeness >= 0.70:
        return "#10b981"
    if closeness >= 0.45:
        return "#0ea5e9"
    if closeness >= 0.25:
        return "#f59e0b"
    return "#f43f5e"


def _closeness_tint(closeness: float) -> QColor | None:
    if closeness >= 0.75:
        return QColor(16, 185, 129, 45)
    if closeness >= 0.50:
        return QColor(14, 165, 233, 30)
    return None


def _populate_combo(combo: QComboBox, operators: list[OperatorStats], prev_id: str | None) -> None:
    sorted_ops = sorted(operators, key=lambda o: (-o.rarity, o.name))
    labels = [_format_op_label(op) for op in sorted_ops]
    combo.clear()
    for op, label in zip(sorted_ops, labels):
        combo.addItem(label, op.char_id)
    completer = QCompleter(labels, combo)
    completer.setCaseSensitivity(Qt.CaseInsensitive)
    completer.setFilterMode(Qt.MatchContains)
    combo.setCompleter(completer)
    if prev_id:
        idx = combo.findData(prev_id)
        if idx >= 0:
            combo.setCurrentIndex(idx)


def _populate_surface_diff_panel(
    match: SurfaceMatch | None,
    headline_label: QLabel,
    closeness_bar: QProgressBar,
    diff_table: QTableWidget,
) -> None:
    if match is None:
        headline_label.setText("왼쪽 표에서 오퍼레이터를 선택하세요.")
        closeness_bar.setValue(0)
        closeness_bar.setFormat("-")
        diff_table.setRowCount(0)
        return

    src, dst = match.source, match.target
    headline_label.setText(
        f"A: {src.operator.name} ({src.label})\n"
        f"B: {dst.operator.name} ({dst.label})\n"
        f"거리 d = {match.distance:.4f}  |  근접도 = {match.closeness:.4f}"
    )

    pct = int(round(match.closeness * 100.0))
    closeness_bar.setValue(max(0, min(100, pct)))
    closeness_bar.setFormat(f"근접도 {match.closeness:.4f} (거리 {match.distance:.3f})")
    color = _closeness_color(match.closeness)
    if closeness_bar.property("_last_color") != color:
        closeness_bar.setProperty("_last_color", color)
        closeness_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {color}; border-radius: 4px; }}"
        )

    diff_table.setUpdatesEnabled(False)
    try:
        diff_table.setHorizontalHeaderLabels(
            [
                "스탯 지표",
                f"{src.operator.name}\n(E{src.phase} Lv.{src.level})",
                f"{dst.operator.name}\n(E{dst.phase} Lv.{dst.level})",
                "차이 (B-A)",
            ]
        )
        items = list(match.stat_diffs.items())
        if diff_table.rowCount() != len(items):
            diff_table.setRowCount(len(items))
        for row_idx, (feat, (va, vb, diff)) in enumerate(items):
            label = SURFACE_FEATURE_KR.get(feat, feat)
            is_float = feat in ("base_attack_time", "dps_raw")
            fmt = "{:.2f}" if is_float else "{:.0f}"
            diff_fmt = "{:+.2f}" if is_float else "{:+.0f}"

            cells = (label, fmt.format(va), fmt.format(vb), diff_fmt.format(diff))
            for col_idx, text in enumerate(cells):
                item = diff_table.item(row_idx, col_idx)
                if item is None:
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(
                        (Qt.AlignLeft if col_idx == 0 else Qt.AlignRight) | Qt.AlignVCenter
                    )
                    diff_table.setItem(row_idx, col_idx, item)
                else:
                    item.setText(text)
                if col_idx == 3:
                    if diff > 0:
                        item.setForeground(QColor("#34d399"))
                    elif diff < 0:
                        item.setForeground(QColor("#fb7185"))
                    else:
                        item.setForeground(QColor("#64748b"))
    finally:
        diff_table.setUpdatesEnabled(True)


class SurfaceCompareTab(QWidget):
    """Normal Mode: Surface-to-Surface minimum distance across E0/E1/E2 level x trust patches."""

    def __init__(self, status_callback: Callable[[str], None]):
        super().__init__()
        self._set_status = status_callback
        self.engine: SurfaceEngine | None = None
        self._updating = False
        self._current_source_id: str | None = None
        self._matches: list[SurfaceMatch] = []
        self._bold_font = QFont()
        self._bold_font.setBold(True)
        self._transparent_brush = QColor(0, 0, 0, 0)

        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_center())
        splitter.addWidget(self._build_right())
        splitter.setSizes([320, 700, 400])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        root_layout.addWidget(splitter)

    def _build_left(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(305)
        scroll.setMaximumWidth(380)

        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(4, 0, 8, 4)
        layout.setSpacing(8)

        desc = QLabel(
            "두 오퍼레이터의 정예화별 육성 면(레벨 × 신뢰도 0~100%) 사이에서 "
            "스펙이 가장 가까이 겹치는 지점을 탐색합니다."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet(
            "background-color: #151c27; border: 1px solid #263244; border-radius: 6px; "
            "padding: 8px; color: #94a3b8; font-size: 12px;"
        )
        layout.addWidget(desc)

        op_box = QGroupBox("기준 오퍼레이터 (면 A)")
        op_layout = QVBoxLayout(op_box)
        self.source_combo = QComboBox()
        self.source_combo.setEditable(True)
        self.source_combo.setInsertPolicy(QComboBox.NoInsert)
        self.source_combo.lineEdit().setPlaceholderText("이름, 영문명 또는 char_id...")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.source_combo.lineEdit().returnPressed.connect(self._on_source_return)
        op_layout.addWidget(self.source_combo)

        quick_grid = QGridLayout()
        quick_grid.setSpacing(4)
        for idx, name in enumerate(QUICK_PICKS):
            btn = QPushButton(name)
            btn.setObjectName("QuickPickBtn")
            btn.clicked.connect(lambda _c=False, n=name: self.select_by_query(n))
            quick_grid.addWidget(btn, idx // 3, idx % 3)
        op_layout.addLayout(quick_grid)
        layout.addWidget(op_box)

        filter_box = QGroupBox("면 탐색 범위 및 필터")
        fg = QGridLayout(filter_box)
        fg.setVerticalSpacing(8)

        fg.addWidget(QLabel("기준 정예화"), 0, 0)
        self.src_phase_combo = QComboBox()
        self.src_phase_combo.addItem("전체 (E0~E2)", None)
        self.src_phase_combo.addItem("E0 (0정예화)", 0)
        self.src_phase_combo.addItem("E1 (1정예화)", 1)
        self.src_phase_combo.addItem("E2 (2정예화)", 2)
        self.src_phase_combo.currentIndexChanged.connect(self.refresh)
        fg.addWidget(self.src_phase_combo, 0, 1)

        fg.addWidget(QLabel("대상 정예화"), 1, 0)
        self.dst_phase_combo = QComboBox()
        self.dst_phase_combo.addItem("전체 (E0~E2)", None)
        self.dst_phase_combo.addItem("E0 (0정예화)", 0)
        self.dst_phase_combo.addItem("E1 (1정예화)", 1)
        self.dst_phase_combo.addItem("E2 (2정예화)", 2)
        self.dst_phase_combo.currentIndexChanged.connect(self.refresh)
        fg.addWidget(self.dst_phase_combo, 1, 1)

        fg.addWidget(QLabel("직군 필터"), 2, 0)
        self.prof_combo = QComboBox()
        self.prof_combo.addItem("전체 직군", None)
        for code, kr in PROFESSION_KR.items():
            self.prof_combo.addItem(f"{kr} ({code})", code)
        self.prof_combo.currentIndexChanged.connect(self.refresh)
        fg.addWidget(self.prof_combo, 2, 1)

        fg.addWidget(QLabel("레어도"), 3, 0)
        self.rarity_combo = QComboBox()
        self.rarity_combo.addItem("전체 레어도", None)
        for star in range(6, 0, -1):
            self.rarity_combo.addItem(f"{star}★", star)
        self.rarity_combo.currentIndexChanged.connect(self.refresh)
        fg.addWidget(self.rarity_combo, 3, 1)

        fg.addWidget(QLabel("표시 개수"), 4, 0)
        self.topk_spin = QSpinBox()
        self.topk_spin.setRange(3, 100)
        self.topk_spin.setValue(20)
        self.topk_spin.valueChanged.connect(self.refresh)
        fg.addWidget(self.topk_spin, 4, 1)

        chk_row = QHBoxLayout()
        self.chk_same = QCheckBox("같은 직군만")
        self.chk_diff = QCheckBox("다른 직군만")
        self.chk_same.toggled.connect(self._on_same_toggled)
        self.chk_diff.toggled.connect(self._on_diff_toggled)
        chk_row.addWidget(self.chk_same)
        chk_row.addWidget(self.chk_diff)
        fg.addLayout(chk_row, 5, 0, 1, 2)

        layout.addWidget(filter_box)
        layout.addStretch(1)
        scroll.setWidget(box)
        return scroll

    def _build_center(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(6)

        hdr = QHBoxLayout()
        self.table_title = QLabel("일반 모드: 두 면의 최단 거리 랭킹")
        self.table_title.setStyleSheet("font-size: 14px; font-weight: 700; color: #f8fafc;")
        hdr.addWidget(self.table_title)
        hdr.addStretch(1)
        hint = QLabel("클릭: 겹침 지점 스탯 비교  |  더블클릭: 기준 변경")
        hint.setStyleSheet("color: #64748b; font-size: 12px;")
        hdr.addWidget(hint)
        layout.addLayout(hdr)

        cols = [
            "순위",
            "근접도",
            "거리(d)",
            "기준 매칭 지점 (A)",
            "대상 오퍼레이터 (B)",
            "대상 매칭 지점 (B)",
            "레어",
            "직군",
            "세부직군",
        ]
        self.table = QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(28)

        hh = self.table.horizontalHeader()
        col_widths = [42, 68, 60, 145, 115, 145, 44, 72, 100]
        for c, width in enumerate(col_widths):
            if c in (3, 4, 5):
                hh.setSectionResizeMode(c, QHeaderView.Stretch)
            else:
                hh.setSectionResizeMode(c, QHeaderView.Interactive)
                self.table.setColumnWidth(c, width)

        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        layout.addWidget(self.table, stretch=1)
        return panel

    def _build_right(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(350)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 0, 2, 0)
        layout.setSpacing(8)

        box = QGroupBox("최단 거리 지점 1:1 스탯 비교")
        bl = QVBoxLayout(box)
        self.headline_label = QLabel("왼쪽 표에서 오퍼레이터를 선택하세요.")
        self.headline_label.setStyleSheet("color: #cbd5e1; font-size: 12px; line-height: 1.4;")
        self.headline_label.setWordWrap(True)
        bl.addWidget(self.headline_label)

        self.closeness_bar = QProgressBar()
        self.closeness_bar.setRange(0, 100)
        self.closeness_bar.setValue(0)
        bl.addWidget(self.closeness_bar)
        layout.addWidget(box)

        self.diff_table = QTableWidget(0, 4)
        self.diff_table.setHorizontalHeaderLabels(["스탯 지표", "기준 (A)", "대상 (B)", "차이 (B-A)"])
        self.diff_table.setAlternatingRowColors(True)
        self.diff_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.diff_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.diff_table.verticalHeader().setVisible(False)
        self.diff_table.verticalHeader().setDefaultSectionSize(26)
        dh = self.diff_table.horizontalHeader()
        dh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c, width in ((1, 86), (2, 86), (3, 80)):
            dh.setSectionResizeMode(c, QHeaderView.Interactive)
            self.diff_table.setColumnWidth(c, width)
        layout.addWidget(self.diff_table, stretch=1)
        return panel

    def set_engine(self, engine: SurfaceEngine | None, *, initial: bool = False) -> None:
        self.engine = engine
        if not engine:
            self._matches = []
            self.table.setRowCount(0)
            _populate_surface_diff_panel(None, self.headline_label, self.closeness_bar, self.diff_table)
            return

        self._updating = True
        try:
            _populate_combo(
                self.source_combo,
                engine.operators,
                None if initial else self._current_source_id,
            )
        finally:
            self._updating = False

        if initial and not self._current_source_id:
            if not self.select_by_query("실버애쉬", silent=True) and engine.operators:
                self._set_source_id(engine.operators[0].char_id)
        else:
            self.refresh()

    def _set_source_id(self, char_id: str) -> None:
        idx = self.source_combo.findData(char_id)
        if idx < 0:
            return
        self._updating = True
        try:
            self.source_combo.setCurrentIndex(idx)
            self._current_source_id = char_id
        finally:
            self._updating = False
        self.refresh()

    def select_by_query(self, query: str, *, silent: bool = False) -> bool:
        if not self.engine:
            return False
        try:
            _, op = self.engine.resolve_operator(query)
        except OperatorLookupError as exc:
            if not silent:
                self._set_status(f"검색 실패: {exc}")
            return False
        self._set_source_id(op.char_id)
        return True

    def _on_source_changed(self, idx: int) -> None:
        if self._updating or idx < 0:
            return
        cid = self.source_combo.itemData(idx)
        if cid:
            self._current_source_id = cid
            self.refresh()

    def _on_source_return(self) -> None:
        text = self.source_combo.currentText().strip()
        if not text:
            return
        idx = self.source_combo.findText(text)
        if idx >= 0:
            self._set_source_id(self.source_combo.itemData(idx))
        else:
            self.select_by_query(text)

    def _on_same_toggled(self, checked: bool) -> None:
        if checked and self.chk_diff.isChecked():
            self.chk_diff.setChecked(False)
        self.refresh()

    def _on_diff_toggled(self, checked: bool) -> None:
        if checked and self.chk_same.isChecked():
            self.chk_same.setChecked(False)
        self.refresh()

    def _on_row_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        r = rows[0].row()
        if 0 <= r < len(self._matches):
            _populate_surface_diff_panel(
                self._matches[r], self.headline_label, self.closeness_bar, self.diff_table
            )

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._matches):
            self._set_source_id(self._matches[row].target.operator.char_id)

    def refresh(self) -> None:
        if not self.engine or not self._current_source_id:
            return
        t0 = time.perf_counter()
        try:
            src_op, matches = self.engine.find_closest_surfaces(
                self._current_source_id,
                top_k=self.topk_spin.value(),
                source_phase=self.src_phase_combo.currentData(),
                target_phase=self.dst_phase_combo.currentData(),
                profession=self.prof_combo.currentData(),
                rarity=self.rarity_combo.currentData(),
                same_profession=self.chk_same.isChecked(),
                exclude_same_profession=self.chk_diff.isChecked(),
            )
        except ValueError as exc:
            self._matches = []
            self.table.setRowCount(0)
            _populate_surface_diff_panel(None, self.headline_label, self.closeness_bar, self.diff_table)
            self._set_status(str(exc))
            return

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._matches = matches
        self.table_title.setText(f"[일반 모드: 면 vs 면] '{src_op.name}' 기준 최단 겹침 랭킹")

        self.table.setUpdatesEnabled(False)
        self.table.blockSignals(True)
        try:
            if self.table.rowCount() != len(matches):
                self.table.setRowCount(len(matches))
            for r, m in enumerate(matches):
                op = m.target.operator
                prof_kr = PROFESSION_KR.get(op.profession, op.profession)
                sub_kr = op.sub_profession_name or op.sub_profession_id
                vals = (
                    str(r + 1),
                    f"{m.closeness:.4f}",
                    f"{m.distance:.3f}",
                    m.source.label,
                    op.name,
                    m.target.label,
                    f"{op.rarity}★",
                    prof_kr,
                    sub_kr,
                )
                tint = _closeness_tint(m.closeness)
                for c, text in enumerate(vals):
                    item = self.table.item(r, c)
                    if item is None:
                        item = QTableWidgetItem(text)
                        item.setTextAlignment(
                            (Qt.AlignRight if c in (0, 1, 2, 6) else Qt.AlignLeft) | Qt.AlignVCenter
                        )
                        if c == 1:
                            item.setFont(self._bold_font)
                        self.table.setItem(r, c, item)
                    else:
                        item.setText(text)
                    if c == 1:
                        item.setBackground(tint if tint is not None else self._transparent_brush)
            if matches:
                self.table.selectRow(0)
        finally:
            self.table.blockSignals(False)
            self.table.setUpdatesEnabled(True)

        _populate_surface_diff_panel(
            matches[0] if matches else None,
            self.headline_label,
            self.closeness_bar,
            self.diff_table,
        )

        self._set_status(
            f"[면 vs 면] 기준: {src_op.name} | {len(matches)}명 계산 ({elapsed_ms:.2f} ms)"
        )


class PointSurfaceMatchTab(QWidget):
    """Advanced Mode: Fixed (phase, level, trust) point projected onto all candidate surfaces."""

    def __init__(self, status_callback: Callable[[str], None]):
        super().__init__()
        self._set_status = status_callback
        self.engine: SurfaceEngine | None = None
        self._updating = False
        self._current_source_id: str | None = None
        self._matches: list[SurfaceMatch] = []
        self._bold_font = QFont()
        self._bold_font.setBold(True)
        self._transparent_brush = QColor(0, 0, 0, 0)

        self._state_throttle_timer = QTimer(self)
        self._state_throttle_timer.setSingleShot(True)
        self._state_throttle_timer.setInterval(35)
        self._state_throttle_timer.timeout.connect(self.refresh)

        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_center())
        splitter.addWidget(self._build_right())
        splitter.setSizes([335, 695, 390])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        root_layout.addWidget(splitter)

    def _build_left(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(315)
        scroll.setMaximumWidth(395)

        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(4, 0, 8, 4)
        layout.setSpacing(8)

        op_box = QGroupBox("기준 오퍼레이터 육성 상태 (고정 점)")
        ol = QVBoxLayout(op_box)
        ol.setSpacing(6)

        self.source_combo = QComboBox()
        self.source_combo.setEditable(True)
        self.source_combo.setInsertPolicy(QComboBox.NoInsert)
        self.source_combo.lineEdit().setPlaceholderText("이름, 영문명 또는 char_id...")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.source_combo.lineEdit().returnPressed.connect(self._on_source_return)
        ol.addWidget(self.source_combo)

        quick_grid = QGridLayout()
        quick_grid.setSpacing(4)
        for idx, name in enumerate(QUICK_PICKS):
            btn = QPushButton(name)
            btn.setObjectName("QuickPickBtn")
            btn.clicked.connect(lambda _c=False, n=name: self.select_by_query(n))
            quick_grid.addWidget(btn, idx // 3, idx % 3)
        ol.addLayout(quick_grid)

        # Phase / Level / Trust controls
        state_grid = QGridLayout()
        state_grid.setVerticalSpacing(8)

        state_grid.addWidget(QLabel("정예화"), 0, 0)
        self.phase_combo = QComboBox()
        self.phase_combo.currentIndexChanged.connect(self._on_phase_changed)
        state_grid.addWidget(self.phase_combo, 0, 1, 1, 2)

        state_grid.addWidget(QLabel("레벨"), 1, 0)
        self.level_slider = QSlider(Qt.Horizontal)
        self.level_slider.setRange(1, 90)
        self.level_slider.setValue(50)
        self.level_slider.valueChanged.connect(self._on_level_slider_changed)
        self.level_slider.sliderReleased.connect(self._flush_state_sliders)
        state_grid.addWidget(self.level_slider, 1, 1)

        self.level_spin = QSpinBox()
        self.level_spin.setRange(1, 90)
        self.level_spin.setValue(50)
        self.level_spin.valueChanged.connect(self._on_level_spin_changed)
        state_grid.addWidget(self.level_spin, 1, 2)

        state_grid.addWidget(QLabel("신뢰도"), 2, 0)
        self.trust_slider = QSlider(Qt.Horizontal)
        self.trust_slider.setRange(0, 100)
        self.trust_slider.setValue(50)
        self.trust_slider.valueChanged.connect(self._on_trust_slider_changed)
        self.trust_slider.sliderReleased.connect(self._flush_state_sliders)
        state_grid.addWidget(self.trust_slider, 2, 1)

        self.trust_spin = QSpinBox()
        self.trust_spin.setRange(0, 100)
        self.trust_spin.setValue(50)
        self.trust_spin.setSuffix("%")
        self.trust_spin.valueChanged.connect(self._on_trust_spin_changed)
        state_grid.addWidget(self.trust_spin, 2, 2)

        ol.addLayout(state_grid)

        self.state_stats_card = QLabel("-")
        self.state_stats_card.setWordWrap(True)
        self.state_stats_card.setStyleSheet(
            "background-color: #0f141b; border: 1px solid #243041; border-radius: 6px; "
            "padding: 8px; color: #cbd5e1; font-size: 12px; line-height: 1.45;"
        )
        ol.addWidget(self.state_stats_card)
        layout.addWidget(op_box)

        filter_box = QGroupBox("대상 면 필터")
        fg = QGridLayout(filter_box)
        fg.setVerticalSpacing(8)

        fg.addWidget(QLabel("대상 정예화"), 0, 0)
        self.dst_phase_combo = QComboBox()
        self.dst_phase_combo.addItem("전체 (E0~E2)", None)
        self.dst_phase_combo.addItem("E0 (0정예화)", 0)
        self.dst_phase_combo.addItem("E1 (1정예화)", 1)
        self.dst_phase_combo.addItem("E2 (2정예화)", 2)
        self.dst_phase_combo.currentIndexChanged.connect(self.refresh)
        fg.addWidget(self.dst_phase_combo, 0, 1)

        fg.addWidget(QLabel("직군 필터"), 1, 0)
        self.prof_combo = QComboBox()
        self.prof_combo.addItem("전체 직군", None)
        for code, kr in PROFESSION_KR.items():
            self.prof_combo.addItem(f"{kr} ({code})", code)
        self.prof_combo.currentIndexChanged.connect(self.refresh)
        fg.addWidget(self.prof_combo, 1, 1)

        fg.addWidget(QLabel("레어도"), 2, 0)
        self.rarity_combo = QComboBox()
        self.rarity_combo.addItem("전체 레어도", None)
        for star in range(6, 0, -1):
            self.rarity_combo.addItem(f"{star}★", star)
        self.rarity_combo.currentIndexChanged.connect(self.refresh)
        fg.addWidget(self.rarity_combo, 2, 1)

        fg.addWidget(QLabel("표시 개수"), 3, 0)
        self.topk_spin = QSpinBox()
        self.topk_spin.setRange(3, 100)
        self.topk_spin.setValue(20)
        self.topk_spin.valueChanged.connect(self.refresh)
        fg.addWidget(self.topk_spin, 3, 1)

        chk_row = QHBoxLayout()
        self.chk_same = QCheckBox("같은 직군만")
        self.chk_diff = QCheckBox("다른 직군만")
        self.chk_same.toggled.connect(self._on_same_toggled)
        self.chk_diff.toggled.connect(self._on_diff_toggled)
        chk_row.addWidget(self.chk_same)
        chk_row.addWidget(self.chk_diff)
        fg.addLayout(chk_row, 4, 0, 1, 2)

        layout.addWidget(filter_box)
        layout.addStretch(1)
        scroll.setWidget(box)
        return scroll

    def _build_center(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(8)

        self.summary_banner = QLabel("오퍼레이터와 정예화·레벨·신뢰도를 설정하세요.")
        self.summary_banner.setWordWrap(True)
        self.summary_banner.setStyleSheet(
            "background-color: #132234; border: 1px solid #0284c7; border-radius: 8px; "
            "padding: 10px 12px; color: #e0f2fe; font-size: 13px; font-weight: 600;"
        )
        layout.addWidget(self.summary_banner)

        cols = [
            "순위",
            "근접도",
            "거리(d)",
            "대상 오퍼레이터",
            "매칭 육성 상태",
            "레어",
            "직군",
            "세부직군",
            "HP",
            "ATK",
            "DEF",
        ]
        self.table = QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(28)

        hh = self.table.horizontalHeader()
        col_widths = [42, 68, 60, 115, 145, 44, 72, 96, 56, 54, 48]
        for c, width in enumerate(col_widths):
            if c in (3, 4):
                hh.setSectionResizeMode(c, QHeaderView.Stretch)
            else:
                hh.setSectionResizeMode(c, QHeaderView.Interactive)
                self.table.setColumnWidth(c, width)

        self.table.itemSelectionChanged.connect(self._on_row_selected)
        layout.addWidget(self.table, stretch=1)
        return panel

    def _build_right(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(350)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 0, 2, 0)
        layout.setSpacing(8)

        box = QGroupBox("투영 매칭 1:1 스탯 비교")
        bl = QVBoxLayout(box)
        self.headline_label = QLabel("왼쪽 표에서 오퍼레이터를 선택하세요.")
        self.headline_label.setStyleSheet("color: #cbd5e1; font-size: 12px; line-height: 1.4;")
        self.headline_label.setWordWrap(True)
        bl.addWidget(self.headline_label)

        self.closeness_bar = QProgressBar()
        self.closeness_bar.setRange(0, 100)
        self.closeness_bar.setValue(0)
        bl.addWidget(self.closeness_bar)
        layout.addWidget(box)

        self.diff_table = QTableWidget(0, 4)
        self.diff_table.setHorizontalHeaderLabels(["스탯 지표", "기준 (A)", "대상 (B)", "차이 (B-A)"])
        self.diff_table.setAlternatingRowColors(True)
        self.diff_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.diff_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.diff_table.verticalHeader().setVisible(False)
        self.diff_table.verticalHeader().setDefaultSectionSize(26)
        dh = self.diff_table.horizontalHeader()
        dh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c, width in ((1, 86), (2, 86), (3, 80)):
            dh.setSectionResizeMode(c, QHeaderView.Interactive)
            self.diff_table.setColumnWidth(c, width)
        layout.addWidget(self.diff_table, stretch=1)
        return panel

    def set_engine(self, engine: SurfaceEngine | None, *, initial: bool = False) -> None:
        self.engine = engine
        if not engine:
            self._matches = []
            self.table.setRowCount(0)
            _populate_surface_diff_panel(None, self.headline_label, self.closeness_bar, self.diff_table)
            return

        self._updating = True
        try:
            _populate_combo(
                self.source_combo,
                engine.operators,
                None if initial else self._current_source_id,
            )
        finally:
            self._updating = False

        if initial and not self._current_source_id:
            if not self.select_by_query("실버애쉬", silent=True) and engine.operators:
                self._set_source_id(engine.operators[0].char_id)
        else:
            self._sync_phase_controls()
            self.refresh()

    def _current_operator(self) -> OperatorStats | None:
        if not self.engine or not self._current_source_id:
            return None
        try:
            _, op = self.engine.resolve_operator(self._current_source_id)
            return op
        except OperatorLookupError:
            return None

    def _sync_phase_controls(self, *, prefer_mid_phase: bool = False) -> None:
        op = self._current_operator()
        if not op:
            return
        prev_phase = self.phase_combo.currentData()
        self._updating = True
        try:
            self.phase_combo.clear()
            for spec in op.phases:
                self.phase_combo.addItem(f"E{spec.phase} ({spec.phase}정예화 · 최대 Lv.{spec.max_level})", spec.phase)

            target_phase = prev_phase
            if prefer_mid_phase or self.phase_combo.findData(target_phase) < 0:
                target_phase = 1 if op.max_phase >= 1 else op.max_phase
            idx = self.phase_combo.findData(target_phase)
            self.phase_combo.setCurrentIndex(max(0, idx))

            spec = op.get_phase_spec(self.phase_combo.currentData())
            self.level_slider.setRange(1, spec.max_level)
            self.level_spin.setRange(1, spec.max_level)
            default_lvl = min(spec.max_level, max(1, spec.max_level // 2 if prefer_mid_phase else self.level_spin.value()))
            self.level_slider.setValue(default_lvl)
            self.level_spin.setValue(default_lvl)
        finally:
            self._updating = False

    def _set_source_id(self, char_id: str, *, prefer_mid: bool = False) -> None:
        idx = self.source_combo.findData(char_id)
        if idx < 0:
            return
        self._updating = True
        try:
            self.source_combo.setCurrentIndex(idx)
            self._current_source_id = char_id
        finally:
            self._updating = False
        self._sync_phase_controls(prefer_mid_phase=prefer_mid)
        self.refresh()

    def select_by_query(self, query: str, *, silent: bool = False) -> bool:
        if not self.engine:
            return False
        try:
            _, op = self.engine.resolve_operator(query)
        except OperatorLookupError as exc:
            if not silent:
                self._set_status(f"검색 실패: {exc}")
            return False
        self._set_source_id(op.char_id, prefer_mid=(self._current_source_id is None))
        return True

    def _on_source_changed(self, idx: int) -> None:
        if self._updating or idx < 0:
            return
        cid = self.source_combo.itemData(idx)
        if cid:
            self._current_source_id = cid
            self._sync_phase_controls()
            self.refresh()

    def _on_source_return(self) -> None:
        text = self.source_combo.currentText().strip()
        if not text:
            return
        idx = self.source_combo.findText(text)
        if idx >= 0:
            self._set_source_id(self.source_combo.itemData(idx))
        else:
            self.select_by_query(text)

    def _on_phase_changed(self) -> None:
        if self._updating:
            return
        op = self._current_operator()
        phase = self.phase_combo.currentData()
        if op and phase is not None:
            spec = op.get_phase_spec(phase)
            self._updating = True
            try:
                self.level_slider.setRange(1, spec.max_level)
                self.level_spin.setRange(1, spec.max_level)
                clamped = min(spec.max_level, self.level_spin.value())
                self.level_slider.setValue(clamped)
                self.level_spin.setValue(clamped)
            finally:
                self._updating = False
        self.refresh()

    def _update_source_card_preview(self) -> None:
        op = self._current_operator()
        phase = self.phase_combo.currentData()
        if not op or phase is None:
            return
        lvl = self.level_spin.value()
        tr = self.trust_spin.value()
        s = op.stats_at(phase, lvl, tr)
        self.state_stats_card.setText(
            f"{op.name} (E{phase} Lv.{lvl} · 신뢰 {tr}%)\n"
            f"HP {s['hp']:.0f}  |  ATK {s['atk']:.0f}  |  DEF {s['defense']:.0f}  |  RES {s['magic_resistance']:g}\n"
            f"DPS {s['dps_raw']:.1f}  |  공속 {s['base_attack_time']:.2f}s  |  사거리 {s['range_tiles']:.0f}칸\n"
            f"코스트 {s['cost']:.0f}  |  저지 {s['block_cnt']:.0f}  |  재배치 {s['respawn_time']:.0f}s"
        )

    def _schedule_state_refresh(self, *, dragging: bool) -> None:
        self._update_source_card_preview()
        if dragging:
            if not self._state_throttle_timer.isActive():
                self._state_throttle_timer.start()
        else:
            self._state_throttle_timer.stop()
            self.refresh()

    def _flush_state_sliders(self) -> None:
        if self._state_throttle_timer.isActive():
            self._state_throttle_timer.stop()
        self.refresh()

    def _on_level_slider_changed(self, val: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.level_spin.setValue(val)
        finally:
            self._updating = False
        self._schedule_state_refresh(dragging=self.level_slider.isSliderDown())

    def _on_level_spin_changed(self, val: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.level_slider.setValue(val)
        finally:
            self._updating = False
        self._schedule_state_refresh(dragging=False)

    def _on_trust_slider_changed(self, val: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.trust_spin.setValue(val)
        finally:
            self._updating = False
        self._schedule_state_refresh(dragging=self.trust_slider.isSliderDown())

    def _on_trust_spin_changed(self, val: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.trust_slider.setValue(val)
        finally:
            self._updating = False
        self._schedule_state_refresh(dragging=False)

    def _on_same_toggled(self, checked: bool) -> None:
        if checked and self.chk_diff.isChecked():
            self.chk_diff.setChecked(False)
        self.refresh()

    def _on_diff_toggled(self, checked: bool) -> None:
        if checked and self.chk_same.isChecked():
            self.chk_same.setChecked(False)
        self.refresh()

    def _on_row_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        r = rows[0].row()
        if 0 <= r < len(self._matches):
            _populate_surface_diff_panel(
                self._matches[r], self.headline_label, self.closeness_bar, self.diff_table
            )

    def refresh(self) -> None:
        if not self.engine or not self._current_source_id:
            return
        phase = self.phase_combo.currentData()
        if phase is None:
            return

        t0 = time.perf_counter()
        src_pt, matches = self.engine.match_point_to_surfaces(
            self._current_source_id,
            phase=phase,
            level=self.level_spin.value(),
            trust=self.trust_spin.value(),
            top_k=self.topk_spin.value(),
            target_phase=self.dst_phase_combo.currentData(),
            profession=self.prof_combo.currentData(),
            rarity=self.rarity_combo.currentData(),
            same_profession=self.chk_same.isChecked(),
            exclude_same_profession=self.chk_diff.isChecked(),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._matches = matches

        s = src_pt.stats
        self.state_stats_card.setText(
            f"{src_pt.operator.name} ({src_pt.label})\n"
            f"HP {s['hp']:.0f}  |  ATK {s['atk']:.0f}  |  DEF {s['defense']:.0f}  |  RES {s['magic_resistance']:g}\n"
            f"DPS {s['dps_raw']:.1f}  |  공속 {s['base_attack_time']:.2f}s  |  사거리 {s['range_tiles']:.0f}칸\n"
            f"코스트 {s['cost']:.0f}  |  저지 {s['block_cnt']:.0f}  |  재배치 {s['respawn_time']:.0f}s"
        )

        if matches:
            best = matches[0]
            self.summary_banner.setText(
                f"'{src_pt.operator.name} ({src_pt.label})' 상태는 "
                f"'{best.target.operator.name} ({best.target.label})'와 가장 비슷합니다 "
                f"(근접도 {best.closeness:.4f}, 거리 {best.distance:.3f})."
            )
        else:
            self.summary_banner.setText("현재 필터 조건에 해당하는 오퍼레이터가 없습니다.")

        self.table.setUpdatesEnabled(False)
        self.table.blockSignals(True)
        try:
            if self.table.rowCount() != len(matches):
                self.table.setRowCount(len(matches))
            for r, m in enumerate(matches):
                op = m.target.operator
                ts = m.target.stats
                prof_kr = PROFESSION_KR.get(op.profession, op.profession)
                sub_kr = op.sub_profession_name or op.sub_profession_id
                vals = (
                    str(r + 1),
                    f"{m.closeness:.4f}",
                    f"{m.distance:.3f}",
                    op.name,
                    m.target.label,
                    f"{op.rarity}★",
                    prof_kr,
                    sub_kr,
                    f"{ts['hp']:.0f}",
                    f"{ts['atk']:.0f}",
                    f"{ts['defense']:.0f}",
                )
                tint = _closeness_tint(m.closeness)
                for c, text in enumerate(vals):
                    item = self.table.item(r, c)
                    if item is None:
                        item = QTableWidgetItem(text)
                        item.setTextAlignment(
                            (Qt.AlignRight if c in (0, 1, 2, 5, 8, 9, 10) else Qt.AlignLeft)
                            | Qt.AlignVCenter
                        )
                        if c == 1:
                            item.setFont(self._bold_font)
                        self.table.setItem(r, c, item)
                    else:
                        item.setText(text)
                    if c == 1:
                        item.setBackground(tint if tint is not None else self._transparent_brush)
            if matches:
                self.table.selectRow(0)
        finally:
            self.table.blockSignals(False)
            self.table.setUpdatesEnabled(True)

        _populate_surface_diff_panel(
            matches[0] if matches else None,
            self.headline_label,
            self.closeness_bar,
            self.diff_table,
        )

        self._set_status(
            f"[점 vs 면] {src_pt.operator.name} ({src_pt.label}) → {len(matches)}명 투영 ({elapsed_ms:.2f} ms)"
        )
