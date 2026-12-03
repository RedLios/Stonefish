"""Stonefish Stage Map Gallery & Interactive Tactical Viewer — standalone PyQt5 app.

Renders every playable Arknights stage procedurally from `level_*.json` tile & route
geometry (no static raster PNG screenshots!) so every single tile is interactive:
  - Gallery Page: responsive paginated grid of 2.5D procedural graphic mini-maps
  - Detail Map Viewer: full-viewport interactive tile canvas (hover inspection, click
    selection with route highlighting, right-click directional deployment markers,
    mouse-wheel zoom & drag pan) alongside stage stats and enemy wave table.

Usage:
    run_map_viewer.bat
    python -m src.map_viewer_app
    python -m src.map_viewer_app 7-18
"""

from __future__ import annotations

import math
import sys

from PyQt5.QtCore import QObject, QRunnable, Qt, QThread, QThreadPool, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.gui_map_renderer import (
    BUILDABLE_KR,
    DEFAULT_PITCH_DEG,
    DIR_LABELS,
    HEIGHT_KR,
    PASSABLE_KR,
    TOPDOWN_PITCH_DEG,
    InteractiveMapCanvas,
    describe_tile,
    render_stage_thumbnail,
)
from src.stage import StageListEntry, StageMapLayout, StageProfile, StageRepository, StageTileCell

STAGE_TYPE_LABELS: dict[str, str] = {
    "ALL": "전체 스테이지",
    "MAIN": "메인 스토리 (MAIN)",
    "SUB": "서브/하드 (SUB)",
    "DAILY": "물자/칩셋 (DAILY)",
    "CAMPAIGN": "섬멸작전 (CAMPAIGN)",
    "ACTIVITY": "이벤트/사이드 (ACTIVITY)",
    "CLIMB_TOWER": "보안파견 (CLIMB_TOWER)",
}

LEVEL_TYPE_KR: dict[str, str] = {
    "BOSS": "보스",
    "ELITE": "정예",
    "NORMAL": "일반",
}

GALLERY_STYLESHEET = """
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
    color: #38bdf8;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.4px;
    background: transparent;
}
QLabel#MetaBadge {
    color: #94a3b8;
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 3px 8px;
    font-size: 11px;
}
QLineEdit, QComboBox {
    background-color: #18212f;
    color: #f8fafc;
    border: 1px solid #2d3b4e;
    border-radius: 5px;
    padding: 5px 8px;
    selection-background-color: #0284c7;
}
QLineEdit:focus, QComboBox:focus {
    border: 1px solid #38bdf8;
}
QComboBox QAbstractItemView {
    background-color: #18212f;
    color: #f8fafc;
    selection-background-color: #0284c7;
    border: 1px solid #2d3b4e;
}
QPushButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 5px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #27364d;
    border-color: #475569;
}
QPushButton:pressed {
    background-color: #16202e;
}
QPushButton:disabled {
    color: #475569;
    background-color: #141b25;
    border-color: #1e293b;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    color: #ffffff;
    border: 1px solid #0ea5e9;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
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
    height: 2px;
}
QFrame#MapCard {
    background-color: #151c27;
    border: 1px solid #263244;
    border-radius: 8px;
}
QFrame#MapCard:hover {
    background-color: #1a2536;
    border: 1px solid #38bdf8;
}
"""


def _format_zone_label(zone_id: str) -> str:
    if not zone_id:
        return "기타 구역"
    low = zone_id.lower()
    if low.startswith("main_"):
        ep = zone_id.split("_", 1)[1]
        return f"메인 EP.{ep}"
    if low.startswith("weekly_"):
        return f"물자/칩 ({zone_id})"
    if low.startswith("campaign"):
        return f"섬멸 ({zone_id})"
    return zone_id


class _IndexWorker(QThread):
    loaded = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, repo: StageRepository):
        super().__init__()
        self.repo = repo

    def run(self) -> None:
        try:
            self.loaded.emit(self.repo.list_playable_stages())
        except Exception as exc:
            self.failed.emit(str(exc))


class _ProfileWorker(QThread):
    loaded = pyqtSignal(int, object)  # seq, StageProfile
    failed = pyqtSignal(int, str)

    def __init__(self, repo: StageRepository, query: str, seq: int):
        super().__init__()
        self.repo = repo
        self.query = query
        self.seq = seq

    def run(self) -> None:
        try:
            profile = self.repo.load_stage(self.query)
            self.loaded.emit(self.seq, profile)
        except Exception as exc:
            self.failed.emit(self.seq, str(exc))


class _LayoutSignals(QObject):
    ready = pyqtSignal(int, str, object)  # page_seq, stage_id, StageMapLayout | None


class _LayoutTask(QRunnable):
    """Fetch/parse lightweight `StageMapLayout` (`level_*.json` only) in background pool."""

    def __init__(
        self,
        repo: StageRepository,
        entry: StageListEntry,
        page_seq: int,
        signals: _LayoutSignals,
    ):
        super().__init__()
        self.repo = repo
        self.entry = entry
        self.page_seq = page_seq
        self.signals = signals

    def run(self) -> None:
        try:
            layout = self.repo.load_stage_layout(
                self.entry.stage_id,
                level_id=self.entry.level_id,
                code=self.entry.code,
                name=self.entry.name,
            )
        except Exception:
            layout = None
        try:
            self.signals.ready.emit(self.page_seq, self.entry.stage_id, layout)
        except RuntimeError:
            pass


class MapGalleryCard(QFrame):
    """Clickable procedural-graphic thumbnail card for one stage in the Gallery."""

    clicked = pyqtSignal(object, object)  # StageListEntry, StageMapLayout | None

    THUMB_W = 240
    THUMB_H = 135

    def __init__(self, entry: StageListEntry, parent: QWidget | None = None):
        super().__init__(parent)
        self.entry = entry
        self.cached_layout: StageMapLayout | None = None
        self.setObjectName("MapCard")
        self.setFixedWidth(self.THUMB_W + 16)
        self.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.thumb_label = QLabel("맵 그래픽 렌더링 중...")
        self.thumb_label.setFixedSize(self.THUMB_W, self.THUMB_H)
        self.thumb_label.setAlignment(Qt.AlignCenter)
        self.thumb_label.setWordWrap(True)
        self.thumb_label.setStyleSheet(
            "background-color: #0b1017; color: #64748b; border: 1px solid #1f2a3a; "
            "border-radius: 5px; font-size: 11px;"
        )
        layout.addWidget(self.thumb_label)

        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        code_lbl = QLabel(entry.code)
        code_lbl.setStyleSheet(
            "background-color: #0c4a6e; color: #e0f2fe; border-radius: 4px; "
            "padding: 1px 6px; font-weight: 700; font-size: 12px;"
        )
        code_lbl.setFixedHeight(20)
        title_row.addWidget(code_lbl, stretch=0)

        name_lbl = QLabel(entry.name or entry.stage_id)
        name_lbl.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 12px; background: transparent;")
        name_lbl.setToolTip(f"{entry.code} {entry.name} [{entry.stage_id}]")
        title_row.addWidget(name_lbl, stretch=1)
        layout.addLayout(title_row)

        self.sub_lbl = QLabel(
            f"{entry.stage_id}" + (f" · {entry.danger_level}" if entry.danger_level else "")
        )
        self.sub_lbl.setStyleSheet("color: #94a3b8; font-size: 11px; background: transparent;")
        layout.addWidget(self.sub_lbl)

    def set_layout_graphic(self, stage_layout: StageMapLayout | None) -> None:
        self.cached_layout = stage_layout
        if stage_layout is None or not stage_layout.tile_grid:
            self.thumb_label.setText("레벨 타일 데이터를\n불러올 수 없습니다")
            return
        pix = render_stage_thumbnail(
            stage_layout, width=self.THUMB_W, height=self.THUMB_H, show_routes=True
        )
        self.thumb_label.setText("")
        self.thumb_label.setPixmap(pix)
        tile_meta = (
            f"{stage_layout.cols}×{stage_layout.rows} · 근 {stage_layout.melee_tiles} / 원 {stage_layout.ranged_tiles}"
        )
        if stage_layout.hole_tiles > 0:
            tile_meta += f" · 구멍 {stage_layout.hole_tiles}"
        self.sub_lbl.setText(tile_meta)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.entry, self.cached_layout)
        super().mousePressEvent(event)


class MapGalleryPage(QWidget):
    """Gallery page displaying procedurally rendered 2.5D stage map cards."""

    stage_selected = pyqtSignal(object, object)  # StageListEntry, StageMapLayout | None

    def __init__(self, repo: StageRepository, parent: QWidget | None = None):
        super().__init__(parent)
        self.repo = repo
        self._all_entries: list[StageListEntry] = []
        self._filtered_entries: list[StageListEntry] = []
        self._page = 0
        self._page_seq = 0
        self._cards: list[MapGalleryCard] = []
        self._card_by_id: dict[str, MapGalleryCard] = {}
        self._current_cols = 4

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(6)
        self._layout_signals = _LayoutSignals(self)
        self._layout_signals.ready.connect(self._on_layout_ready)

        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(80)
        self._resize_timer.timeout.connect(self._relayout_cards)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        # Filter bar
        filter_bar = QFrame()
        filter_bar.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        fb = QHBoxLayout(filter_bar)
        fb.setContentsMargins(10, 8, 10, 8)
        fb.setSpacing(8)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("스테이지 코드·이름·ID 검색 (예: 7-18, 1-7, JT8-3, 패트리어트)")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._on_filter_changed)
        fb.addWidget(self.search_input, stretch=2)

        self.type_combo = QComboBox()
        for key, label in STAGE_TYPE_LABELS.items():
            self.type_combo.addItem(label, key)
        main_idx = self.type_combo.findData("MAIN")
        if main_idx >= 0:
            self.type_combo.setCurrentIndex(main_idx)
        self.type_combo.currentIndexChanged.connect(self._on_type_changed)
        fb.addWidget(self.type_combo, stretch=1)

        self.zone_combo = QComboBox()
        self.zone_combo.addItem("전체 구역", "ALL")
        self.zone_combo.currentIndexChanged.connect(self._on_filter_changed)
        fb.addWidget(self.zone_combo, stretch=1)

        self.page_size_combo = QComboBox()
        for sz in (24, 36, 60):
            self.page_size_combo.addItem(f"{sz}개씩 보기", sz)
        self.page_size_combo.setCurrentIndex(1)
        self.page_size_combo.currentIndexChanged.connect(self._on_page_size_changed)
        fb.addWidget(self.page_size_combo)

        root.addWidget(filter_bar)

        # Scrollable grid
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid_layout = QGridLayout(self.grid_host)
        self.grid_layout.setContentsMargins(4, 4, 4, 12)
        self.grid_layout.setHorizontalSpacing(12)
        self.grid_layout.setVerticalSpacing(12)
        self.grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll.setWidget(self.grid_host)
        root.addWidget(self.scroll, stretch=1)

        # Pagination bar
        pag_bar = QFrame()
        pag_bar.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        pb = QHBoxLayout(pag_bar)
        pb.setContentsMargins(10, 6, 10, 6)
        pb.setSpacing(8)

        self.count_label = QLabel("스테이지 목록을 불러오는 중...")
        self.count_label.setStyleSheet("color: #94a3b8; border: none;")
        pb.addWidget(self.count_label)
        pb.addStretch(1)

        self.btn_first = QPushButton("⏮ 처음")
        self.btn_prev = QPushButton("◀ 이전")
        self.page_label = QLabel("1 / 1")
        self.page_label.setStyleSheet("color: #f8fafc; font-weight: 700; padding: 0 8px; border: none;")
        self.btn_next = QPushButton("다음 ▶")
        self.btn_last = QPushButton("끝 ⏭")

        self.btn_first.clicked.connect(lambda: self._go_page(0))
        self.btn_prev.clicked.connect(lambda: self._go_page(self._page - 1))
        self.btn_next.clicked.connect(lambda: self._go_page(self._page + 1))
        self.btn_last.clicked.connect(lambda: self._go_page(self._total_pages() - 1))

        for w in (self.btn_first, self.btn_prev, self.page_label, self.btn_next, self.btn_last):
            pb.addWidget(w)

        root.addWidget(pag_bar)

    def set_entries(self, entries: list[StageListEntry]) -> None:
        self._all_entries = entries
        self._rebuild_zone_combo()
        self._apply_filter(reset_page=True)

    def filtered_entries(self) -> list[StageListEntry]:
        return self._filtered_entries

    def _page_size(self) -> int:
        return int(self.page_size_combo.currentData() or 36)

    def _total_pages(self) -> int:
        if not self._filtered_entries:
            return 1
        return max(1, math.ceil(len(self._filtered_entries) / self._page_size()))

    def _rebuild_zone_combo(self) -> None:
        selected_type = self.type_combo.currentData() or "ALL"
        zone_names = self.repo.get_zone_names()
        zones = sorted(
            {
                e.zone_id
                for e in self._all_entries
                if e.zone_id and (selected_type == "ALL" or e.stage_type == selected_type)
            }
        )
        self.zone_combo.blockSignals(True)
        self.zone_combo.clear()
        self.zone_combo.addItem("전체 구역", "ALL")
        for z in zones:
            self.zone_combo.addItem(zone_names.get(z) or _format_zone_label(z), z)
        self.zone_combo.blockSignals(False)

    def _on_type_changed(self) -> None:
        self._rebuild_zone_combo()
        self._apply_filter(reset_page=True)

    def _on_filter_changed(self) -> None:
        self._apply_filter(reset_page=True)

    def _on_page_size_changed(self) -> None:
        self._apply_filter(reset_page=True)

    def _apply_filter(self, *, reset_page: bool = True) -> None:
        q = self.search_input.text().strip().lower()
        selected_type = self.type_combo.currentData() or "ALL"
        selected_zone = self.zone_combo.currentData() or "ALL"

        out: list[StageListEntry] = []
        for ent in self._all_entries:
            if selected_type != "ALL" and ent.stage_type != selected_type:
                continue
            if selected_zone != "ALL" and ent.zone_id != selected_zone:
                continue
            if q and (
                q not in ent.code.lower()
                and q not in ent.name.lower()
                and q not in ent.stage_id.lower()
            ):
                continue
            out.append(ent)

        self._filtered_entries = out
        if reset_page:
            self._page = 0
        else:
            self._page = min(self._page, self._total_pages() - 1)
        self._render_current_page()

    def _go_page(self, page_idx: int) -> None:
        target = max(0, min(self._total_pages() - 1, page_idx))
        if target == self._page:
            return
        self._page = target
        self._render_current_page()

    def _compute_columns(self) -> int:
        vp_w = max(560, self.scroll.viewport().width() - 16)
        card_step = MapGalleryCard.THUMB_W + 28
        return max(2, min(7, vp_w // card_step))

    def _clear_grid(self) -> None:
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._cards.clear()
        self._card_by_id.clear()

    def _render_current_page(self) -> None:
        self._page_seq += 1
        seq = self._page_seq
        self._clear_grid()

        total = len(self._filtered_entries)
        psz = self._page_size()
        total_pages = self._total_pages()
        start = self._page * psz
        page_items = self._filtered_entries[start : start + psz]

        self.page_label.setText(f"{self._page + 1} / {total_pages}")
        self.btn_first.setEnabled(self._page > 0)
        self.btn_prev.setEnabled(self._page > 0)
        self.btn_next.setEnabled(self._page < total_pages - 1)
        self.btn_last.setEnabled(self._page < total_pages - 1)

        if total == 0:
            self.count_label.setText("조건에 맞는 스테이지가 없습니다.")
            empty_lbl = QLabel("검색 조건과 일치하는 스테이지가 없습니다.")
            empty_lbl.setStyleSheet("color: #64748b; font-size: 14px; padding: 40px;")
            self.grid_layout.addWidget(empty_lbl, 0, 0)
            return

        self.count_label.setText(
            f"표시 중: {start + 1}~{start + len(page_items)} / 총 {total:,}개 (클릭하여 인터랙티브 맵 열기)"
        )

        cols = self._compute_columns()
        self._current_cols = cols
        for idx, ent in enumerate(page_items):
            card = MapGalleryCard(ent)
            card.clicked.connect(self.stage_selected.emit)
            self._cards.append(card)
            self._card_by_id[ent.stage_id] = card
            self.grid_layout.addWidget(card, idx // cols, idx % cols)

            task = _LayoutTask(self.repo, ent, seq, self._layout_signals)
            self._pool.start(task)

        self.scroll.verticalScrollBar().setValue(0)

    def _on_layout_ready(
        self, page_seq: int, stage_id: str, layout: StageMapLayout | None
    ) -> None:
        if page_seq != self._page_seq:
            return
        card = self._card_by_id.get(stage_id)
        if card is not None:
            card.set_layout_graphic(layout)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._resize_timer.start()

    def _relayout_cards(self) -> None:
        if not self._cards:
            return
        new_cols = self._compute_columns()
        if new_cols == self._current_cols:
            return
        self._current_cols = new_cols
        for card in self._cards:
            self.grid_layout.removeWidget(card)
        for idx, card in enumerate(self._cards):
            self.grid_layout.addWidget(card, idx // new_cols, idx % new_cols)


class MapDetailPage(QWidget):
    """Full-screen Interactive Tactical Map Viewer centered on the selected stage."""

    back_requested = pyqtSignal()
    step_requested = pyqtSignal(int)
    status_changed = pyqtSignal(str)

    def __init__(self, repo: StageRepository, parent: QWidget | None = None):
        super().__init__(parent)
        self.repo = repo
        self._load_seq = 0
        self._worker: _ProfileWorker | None = None
        self._current_stage: StageProfile | None = None
        self._current_rows = 0
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Navigation & interactive toolbar
        nav_frame = QFrame()
        nav_frame.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        nav_outer = QVBoxLayout(nav_frame)
        nav_outer.setContentsMargins(10, 8, 10, 8)
        nav_outer.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self.btn_back = QPushButton("← 갤러리로 돌아가기")
        self.btn_back.setObjectName("PrimaryBtn")
        self.btn_back.setToolTip("단축키: Esc 또는 Alt+←")
        self.btn_back.clicked.connect(self.back_requested.emit)
        row1.addWidget(self.btn_back)

        self.btn_prev_stage = QPushButton("◀ 이전 맵")
        self.btn_prev_stage.clicked.connect(lambda: self.step_requested.emit(-1))
        row1.addWidget(self.btn_prev_stage)

        self.btn_next_stage = QPushButton("다음 맵 ▶")
        self.btn_next_stage.clicked.connect(lambda: self.step_requested.emit(+1))
        row1.addWidget(self.btn_next_stage)

        self.stage_title_label = QLabel("스테이지 로딩 중...")
        self.stage_title_label.setStyleSheet(
            "font-size: 16px; font-weight: 700; color: #f8fafc; padding-left: 6px; border: none;"
        )
        row1.addWidget(self.stage_title_label, stretch=1)

        self.pitch_combo = QComboBox()
        self.pitch_combo.addItem("3D 게임 시점 (60°)", DEFAULT_PITCH_DEG)
        self.pitch_combo.addItem("낮은 3D 시점 (48°)", 48.0)
        self.pitch_combo.addItem("탑다운 평면 (90°)", TOPDOWN_PITCH_DEG)
        self.pitch_combo.currentIndexChanged.connect(self._on_pitch_changed)
        row1.addWidget(self.pitch_combo)

        self.chk_routes = QCheckBox("적 경로 표시")
        self.chk_routes.setChecked(True)
        self.chk_routes.toggled.connect(self._on_toggle_routes)
        row1.addWidget(self.chk_routes)

        self.chk_coords = QCheckBox("좌표 표시")
        self.chk_coords.setChecked(False)
        self.chk_coords.toggled.connect(self._on_toggle_coords)
        row1.addWidget(self.chk_coords)

        self.btn_fit = QPushButton("화면 맞춤")
        self.btn_fit.clicked.connect(self._on_reset_view)
        row1.addWidget(self.btn_fit)

        self.btn_clear_markers = QPushButton("배치 마커 초기화 (0)")
        self.btn_clear_markers.clicked.connect(self._on_clear_markers)
        row1.addWidget(self.btn_clear_markers)
        nav_outer.addLayout(row1)

        # Legend & interaction hint
        legend_row = QHBoxLayout()
        legend = QLabel(
            "<span style='color:#94a3b8;'>■ 근거리 배치</span>  "
            "<span style='color:#60a5fa;'>■ 원거리(고지대)</span>  "
            "<span style='color:#2dd4bf;'>■ 겸용</span>  "
            "<span style='color:#f87171;'>» 출현</span>  "
            "<span style='color:#93c5fd;'>▣ 방어선</span>  "
            "<span style='color:#fb923c;'>▲ 위험</span>  "
            "<span style='color:#34d399;'>＋ 버프</span>  "
            "<span style='color:#fbbf24;'>× 구멍</span>"
        )
        legend.setStyleSheet("font-size: 11px; border: none;")
        legend_row.addWidget(legend)
        legend_row.addStretch(1)
        hint = QLabel("좌클릭: 타일 선택·경로 강조 | 우클릭: 배치 마커 놓기·90° 회전 | 휠: 확대 | Shift+드래그: 이동")
        hint.setStyleSheet("color: #7dd3fc; font-size: 11px; border: none;")
        legend_row.addWidget(hint)
        nav_outer.addLayout(legend_row)
        root.addWidget(nav_frame)

        # Main body: Left/Center = Interactive 2.5D Vector Map Canvas, Right = Tile Inspector + Stage Summary + Enemies
        body_split = QSplitter(Qt.Horizontal)

        canvas_wrap = QWidget()
        cl = QVBoxLayout(canvas_wrap)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(4)

        self.map_canvas = InteractiveMapCanvas()
        self.map_canvas.tile_hovered.connect(self._on_tile_hovered)
        self.map_canvas.tile_selected.connect(self._on_tile_selected)
        self.map_canvas.markers_changed.connect(self._on_markers_changed)
        cl.addWidget(self.map_canvas, stretch=1)

        self.hover_bar = QLabel(
            "타일을 좌클릭해 상세 정보·통과 경로를 확인하거나, 배치 가능 타일을 우클릭해 방향 마커를 놓으세요."
        )
        self.hover_bar.setStyleSheet(
            "background-color: #151c27; border: 1px solid #263244; border-radius: 5px; "
            "color: #cbd5e1; font-size: 12px; padding: 5px 10px;"
        )
        cl.addWidget(self.hover_bar)
        body_split.addWidget(canvas_wrap)

        # Right panel
        right_panel = QFrame()
        right_panel.setMinimumWidth(340)
        rl = QVBoxLayout(right_panel)
        rl.setContentsMargins(6, 0, 0, 0)
        rl.setSpacing(8)

        # 1) Selected Tile Inspector Card
        tile_title = QLabel("선택한 타일 상호작용")
        tile_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #38bdf8;")
        rl.addWidget(tile_title)

        tile_card = QFrame()
        tile_card.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        tcl = QVBoxLayout(tile_card)
        tcl.setContentsMargins(10, 8, 10, 8)
        tcl.setSpacing(6)

        self.tile_info_label = QLabel(
            "맵에서 타일을 클릭하면 좌표·지형 효과·통과 경로 수를 보여줍니다."
        )
        self.tile_info_label.setWordWrap(True)
        self.tile_info_label.setTextFormat(Qt.RichText)
        self.tile_info_label.setStyleSheet("color: #cbd5e1; font-size: 12px; border: none;")
        tcl.addWidget(self.tile_info_label)

        marker_row = QHBoxLayout()
        marker_row.setSpacing(6)
        self.btn_place_marker = QPushButton("배치 마커 놓기 / 회전")
        self.btn_place_marker.setEnabled(False)
        self.btn_place_marker.clicked.connect(self.map_canvas.toggle_or_rotate_selected_marker)
        marker_row.addWidget(self.btn_place_marker, stretch=1)

        self.btn_remove_marker = QPushButton("마커 제거")
        self.btn_remove_marker.setEnabled(False)
        self.btn_remove_marker.clicked.connect(self.map_canvas.remove_selected_marker)
        marker_row.addWidget(self.btn_remove_marker)
        tcl.addLayout(marker_row)
        rl.addWidget(tile_card)

        # 2) Stage Tactical Summary
        s_title = QLabel("스테이지 전술 요약")
        s_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #38bdf8;")
        rl.addWidget(s_title)

        self.summary_box = QLabel("스테이지 데이터를 불러오는 중...")
        self.summary_box.setWordWrap(True)
        self.summary_box.setTextFormat(Qt.RichText)
        self.summary_box.setStyleSheet(
            "background-color: #151c27; border: 1px solid #263244; border-radius: 6px; "
            "padding: 10px; color: #cbd5e1; font-size: 12px; line-height: 1.5;"
        )
        rl.addWidget(self.summary_box)

        # 3) Enemy Table
        e_title = QLabel("등장 적 목록 (스테이지 보정 반영)")
        e_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #38bdf8;")
        rl.addWidget(e_title)

        self.enemy_table = QTableWidget(0, 8)
        self.enemy_table.setHorizontalHeaderLabels(
            ["등급", "적 이름", "수량", "이동", "HP", "ATK", "DEF", "RES"]
        )
        self.enemy_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.enemy_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.enemy_table.setAlternatingRowColors(True)
        self.enemy_table.verticalHeader().setVisible(False)
        hdr = self.enemy_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        for col in range(2, 8):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        rl.addWidget(self.enemy_table, stretch=1)

        body_split.addWidget(right_panel)
        body_split.setSizes([990, 400])
        body_split.setStretchFactor(0, 3)
        body_split.setStretchFactor(1, 1)
        root.addWidget(body_split, stretch=1)

    def set_step_enabled(self, can_prev: bool, can_next: bool) -> None:
        self.btn_prev_stage.setEnabled(can_prev)
        self.btn_next_stage.setEnabled(can_next)

    def load_stage(
        self,
        stage_query: str,
        *,
        instant_layout: StageMapLayout | None = None,
        display_hint: str = "",
    ) -> None:
        self._load_seq += 1
        seq = self._load_seq
        self.stage_title_label.setText(display_hint or f"불러오는 중: {stage_query} ...")
        if instant_layout is not None:
            self._current_rows = instant_layout.rows
            self.map_canvas.set_stage(instant_layout)
        else:
            self.map_canvas.set_stage(None)
        self.summary_box.setText("적군 웨이브와 스탯 정보를 불러오는 중...")
        self.enemy_table.setRowCount(0)
        self.status_changed.emit(f"스테이지 '{stage_query}' 로딩 중...")

        worker = _ProfileWorker(self.repo, stage_query, seq)
        worker.loaded.connect(self._on_profile_loaded)
        worker.failed.connect(self._on_profile_failed)
        self._worker = worker
        worker.start()

    def _on_profile_loaded(self, seq: int, profile: StageProfile) -> None:
        if seq != self._load_seq:
            return
        self._current_stage = profile
        self._current_rows = profile.tiles.rows
        danger = f" · 권장 {profile.danger_level}" if profile.danger_level else ""
        self.stage_title_label.setText(
            f"{profile.code} {profile.name}  [{profile.stage_id}]{danger}"
        )
        # Only reset canvas if we didn't already show this exact layout instantaneously
        if (
            self.map_canvas._layout is None
            or self.map_canvas._layout.stage_id != profile.stage_id
        ):
            self.map_canvas.set_stage(profile)
        self._populate_summary_and_enemies(profile)
        self.status_changed.emit(
            f"{profile.code} {profile.name} 로드 완료 ({profile.tiles.cols}×{profile.tiles.rows}, 적 {profile.enemies.total_enemies}체)"
        )

    def _on_profile_failed(self, seq: int, err: str) -> None:
        if seq != self._load_seq:
            return
        self.stage_title_label.setText("스테이지 로드 오류")
        self.summary_box.setText(f"오류: {err}")
        self.status_changed.emit(f"스테이지 로드 실패: {err}")

    def _populate_summary_and_enemies(self, st: StageProfile) -> None:
        t = st.tiles
        e = st.enemies
        self.summary_box.setText(
            f"<b>기본 설정:</b> 배치 상한 <b>{st.character_limit}명</b> · 방어선 HP <b>{st.max_life_point}</b> · "
            f"초기 DP <b>{st.initial_cost}</b> (최대 {st.max_cost}, {st.cost_increase_time:g}초/1DP)<br/>"
            f"<b>타일 ({t.cols}×{t.rows}):</b> 배치 가능 <b>{t.total_deployable}칸</b> "
            f"(근거리 {t.melee_tiles} [{t.melee_ratio*100:.0f}%] / 원거리 {t.ranged_tiles} [{t.ranged_ratio*100:.0f}%]"
            + (f" / 겸용 {t.all_buildable_tiles}" if t.all_buildable_tiles else "")
            + ")<br/>"
            f"<b>지형 특수:</b> 구멍 {t.hole_tiles} · 위험 {t.hazard_tiles} · 버프 {t.buff_tiles} · "
            f"출현 {t.spawn_tiles} → 방어 {t.goal_tiles} · 경로 {len(st.routes_preview)}개 (비행 {st.fly_route_count})<br/>"
            f"<b>적 웨이브:</b> 총 <b>{e.total_enemies}체</b> "
            f"(보스 {e.boss_count}, 정예 {e.elite_count}, 비행 {e.aerial_count}, 원거리 {e.ranged_enemy_count}, 은신 {e.stealth_count})<br/>"
            f"<b>방어/마저:</b> DEF 평균 {e.avg_def:.0f} / P90 <b>{e.p90_def:.0f}</b> / 최대 {e.max_def:.0f} · "
            f"RES 평균 {e.avg_res:.0f} / P90 <b>{e.p90_res:.0f}</b> / 최대 {e.max_res:.0f}<br/>"
            f"<b>압박도:</b> 최대 HP {e.max_hp:,.0f} · 최대 ATK {e.max_atk:,.0f} · 초반 25초 러시 {e.early_rush_count}체"
        )

        entries = e.entries
        self.enemy_table.setRowCount(len(entries))
        for r_idx, ent in enumerate(entries):
            lt_kr = LEVEL_TYPE_KR.get(ent.level_type, ent.level_type)
            motion_kr = "비행" if ent.motion == "FLY" else "지상"
            vals = [
                lt_kr,
                ent.name,
                str(ent.count),
                motion_kr,
                f"{ent.max_hp:,.0f}",
                f"{ent.atk:,.0f}",
                f"{ent.defense:,.0f}",
                f"{ent.magic_resistance:.0f}",
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(
                    (Qt.AlignLeft if c_idx == 1 else (Qt.AlignCenter if c_idx in (0, 3) else Qt.AlignRight))
                    | Qt.AlignVCenter
                )
                if ent.level_type == "BOSS":
                    item.setForeground(QColor("#fb7185"))
                elif ent.level_type == "ELITE":
                    item.setForeground(QColor("#fbbf24"))
                elif ent.motion == "FLY" and c_idx == 3:
                    item.setForeground(QColor("#38bdf8"))
                self.enemy_table.setItem(r_idx, c_idx, item)

    # ------------------------------------------------------------------ Interactive Handlers
    def _on_tile_hovered(self, text: str) -> None:
        self.hover_bar.setText(text)

    def _on_tile_selected(
        self, cell: StageTileCell | None, route_hits: int, marker_dir: int
    ) -> None:
        if cell is None:
            self.tile_info_label.setText(
                "맵에서 타일을 클릭하면 좌표·지형 효과·통과 경로 수를 보여줍니다."
            )
            self.btn_place_marker.setEnabled(False)
            self.btn_remove_marker.setEnabled(False)
            return

        unity_row = max(0, (self._current_rows - 1) - cell.row) if self._current_rows else cell.row
        title, desc = describe_tile(cell, self.repo.get_tile_info())
        b_kr = BUILDABLE_KR.get(cell.buildable_type, cell.buildable_type)
        h_kr = HEIGHT_KR.get(cell.height_type, cell.height_type)
        p_kr = PASSABLE_KR.get(cell.passable_mask, cell.passable_mask)
        marker_txt = (
            f"<br/><b>배치 마커:</b> <span style='color:#38bdf8;'>활성 — 방향 {DIR_LABELS[marker_dir % 4]}</span>"
            if marker_dir >= 0
            else ""
        )
        self.tile_info_label.setText(
            f"<b style='color:#f8fafc;'>{title}</b> "
            f"<span style='color:#7dd3fc;'>({cell.col}, {unity_row})</span> "
            f"<span style='color:#64748b;'>[{cell.tile_key}]</span><br/>"
            f"<b>배치/높이:</b> {b_kr} · {h_kr}<br/>"
            f"<b>통과 속성:</b> {p_kr} · <b>통과 경로:</b> {route_hits}개<br/>"
            f"<span style='color:#94a3b8;'>{desc}</span>{marker_txt}"
        )
        can_deploy = cell.buildable_type != "NONE"
        self.btn_place_marker.setEnabled(can_deploy)
        self.btn_remove_marker.setEnabled(marker_dir >= 0)

    def _on_markers_changed(self, count: int) -> None:
        self.btn_clear_markers.setText(f"배치 마커 초기화 ({count})")

    def _on_pitch_changed(self) -> None:
        val = float(self.pitch_combo.currentData() or DEFAULT_PITCH_DEG)
        self.map_canvas.set_pitch_deg(val)

    def _on_toggle_routes(self, checked: bool) -> None:
        self.map_canvas.set_show_routes(checked)

    def _on_toggle_coords(self, checked: bool) -> None:
        self.map_canvas.set_show_coords(checked)

    def _on_reset_view(self) -> None:
        self.map_canvas.reset_view()

    def _on_clear_markers(self) -> None:
        self.map_canvas.clear_markers()


class MapGalleryWindow(QMainWindow):
    """Standalone app switching smoothly between Procedural Map Gallery & Interactive Detail Viewer."""

    def __init__(
        self,
        *,
        stage_repo: StageRepository | None = None,
        initial_stage: str | None = None,
    ):
        super().__init__()
        self.repo = stage_repo or StageRepository()
        self._initial_stage = initial_stage
        self._current_stage_id: str | None = None
        self._index_worker: _IndexWorker | None = None

        self.setWindowTitle("Stonefish — 명일방주 인터랙티브 스테이지 맵 갤러리 & 뷰어")
        self.resize(1440, 880)
        self.setMinimumSize(1040, 660)

        self._build_ui()
        self._setup_shortcuts()
        self._load_stage_index()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("HeaderBar")
        hb = QHBoxLayout(bar)
        hb.setContentsMargins(16, 10, 16, 10)
        hb.setSpacing(12)

        title = QLabel("STONEFISH // 인터랙티브 스테이지 맵 뷰어")
        title.setObjectName("AppTitle")
        hb.addWidget(title)

        self.meta_badge = QLabel("2.5D 벡터 타일 렌더러 · 로딩 중...")
        self.meta_badge.setObjectName("MetaBadge")
        hb.addWidget(self.meta_badge)
        hb.addStretch(1)

        self.btn_mode_gallery = QPushButton("갤러리 보기")
        self.btn_mode_gallery.clicked.connect(self.show_gallery)
        self.btn_mode_gallery.setVisible(False)
        hb.addWidget(self.btn_mode_gallery)

        layout.addWidget(bar)

        self.stack = QStackedWidget()
        self.gallery_page = MapGalleryPage(self.repo)
        self.gallery_page.stage_selected.connect(self._open_stage_from_gallery)

        self.detail_page = MapDetailPage(self.repo)
        self.detail_page.back_requested.connect(self.show_gallery)
        self.detail_page.step_requested.connect(self._step_stage)
        self.detail_page.status_changed.connect(self.statusBar().showMessage)

        self.stack.addWidget(self.gallery_page)
        self.stack.addWidget(self.detail_page)
        layout.addWidget(self.stack, stretch=1)

        self.setCentralWidget(root)
        self.statusBar().showMessage("스테이지 목록 불러오는 중...")

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._on_escape)
        QShortcut(QKeySequence("Alt+Left"), self, activated=self._on_escape)

    def _on_escape(self) -> None:
        if self.stack.currentWidget() is self.detail_page:
            self.show_gallery()

    def _load_stage_index(self) -> None:
        self._index_worker = _IndexWorker(self.repo)
        self._index_worker.loaded.connect(self._on_index_loaded)
        self._index_worker.failed.connect(self._on_index_failed)
        self._index_worker.start()

    def _on_index_loaded(self, entries: list[StageListEntry]) -> None:
        self.detail_page.map_canvas.set_tile_info(self.repo.get_tile_info())
        self.gallery_page.set_entries(entries)
        self.meta_badge.setText(f"2.5D 벡터 타일 렌더러 · 총 {len(entries):,}개 스테이지")
        self.statusBar().showMessage(
            f"총 {len(entries):,}개 스테이지 로드 완료 — 맵 카드를 클릭해 인터랙티브 뷰어를 여세요."
        )
        if self._initial_stage:
            q = self._initial_stage
            self._initial_stage = None
            self.open_stage_by_query(q)

    def _on_index_failed(self, err: str) -> None:
        self.meta_badge.setText("로드 오류")
        self.statusBar().showMessage(f"스테이지 목록 로드 실패: {err}")

    def show_gallery(self) -> None:
        self.stack.setCurrentWidget(self.gallery_page)
        self.btn_mode_gallery.setVisible(False)
        self.statusBar().showMessage("갤러리 모드 — 맵 카드를 클릭하면 인터랙티브 맵 뷰어가 열립니다.")

    def _open_stage_from_gallery(
        self, entry: StageListEntry, cached_layout: StageMapLayout | None
    ) -> None:
        self._current_stage_id = entry.stage_id
        self._update_step_buttons()
        self.stack.setCurrentWidget(self.detail_page)
        self.btn_mode_gallery.setVisible(True)
        self.detail_page.load_stage(
            entry.stage_id,
            instant_layout=cached_layout,
            display_hint=f"{entry.code} {entry.name}  [{entry.stage_id}]",
        )

    def open_stage_by_query(self, query: str) -> None:
        self._current_stage_id = query
        self._update_step_buttons()
        self.stack.setCurrentWidget(self.detail_page)
        self.btn_mode_gallery.setVisible(True)
        self.detail_page.load_stage(query)

    def _current_filtered_index(self) -> int:
        if not self._current_stage_id:
            return -1
        items = self.gallery_page.filtered_entries()
        for idx, ent in enumerate(items):
            if (
                ent.stage_id == self._current_stage_id
                or ent.code.lower() == self._current_stage_id.lower()
            ):
                return idx
        return -1

    def _update_step_buttons(self) -> None:
        items = self.gallery_page.filtered_entries()
        idx = self._current_filtered_index()
        self.detail_page.set_step_enabled(idx > 0, 0 <= idx < len(items) - 1)

    def _step_stage(self, delta: int) -> None:
        items = self.gallery_page.filtered_entries()
        idx = self._current_filtered_index()
        if idx < 0:
            return
        nxt = idx + delta
        if 0 <= nxt < len(items):
            self._open_stage_from_gallery(items[nxt], None)


def launch_map_viewer(
    argv: list[str] | None = None, *, initial_stage: str | None = None
) -> int:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    args = argv if argv is not None else sys.argv
    stage_arg = initial_stage
    if stage_arg is None and len(args) >= 2 and not args[1].startswith("-"):
        stage_arg = args[1]

    app = QApplication(args)
    app.setStyleSheet(GALLERY_STYLESHEET)
    window = MapGalleryWindow(initial_stage=stage_arg)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(launch_map_viewer())
