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
import re
import sys
from pathlib import Path
from typing import Callable

from PyQt5.QtCore import QObject, QRunnable, Qt, QThread, QThreadPool, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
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
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.config import MAP_THUMB_CACHE_DIR
from src.danger_zone import StageDangerMap, compute_stage_danger_map
from src.gui_roguelike_copilot import RoguelikeDraftDialog
from src.gui_roguelike_hub import (
    RoguelikeHubPage,
    RoguelikeRelicPickerDialog,
    RoguelikeThemeSessionState,
)
from src.roguelike import (
    RoguelikeRelicAggregate,
    aggregate_relic_buffs,
    apply_relic_debuffs_to_profile,
)
from src.roguelike_copilot import DraftSquadMember
from src.gui_map_renderer import (
    BUILDABLE_KR,
    DEFAULT_PITCH_DEG,
    DIR_LABELS,
    HEIGHT_KR,
    PASSABLE_KR,
    TOPDOWN_PITCH_DEG,
    InteractiveMapCanvas,
    describe_tile,
    format_enemy_detail_html,
    render_stage_thumbnail_image,
)
from src.map_viewer_ai_panel import MapAiCoachPanel, SquadDeploymentDock
from src.stage import StageListEntry, StageMapLayout, StageProfile, StageRepository, StageTileCell

STAGE_TYPE_LABELS: dict[str, str] = {
    "ALL": "전체 스테이지",
    "MAIN": "메인 스토리 (MAIN)",
    "SUB": "서브/하드 (SUB)",
    "DAILY": "물자/칩셋 (DAILY)",
    "CAMPAIGN": "섬멸작전 (CAMPAIGN)",
    "ACTIVITY": "이벤트/사이드 (ACTIVITY)",
    "ROGUELIKE": "통합전략 (록라 IS2~6)",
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

    def __init__(
        self,
        repo: StageRepository,
        query: str,
        seq: int,
        *,
        roguelike_grade: int | None = None,
        roguelike_relics: RoguelikeRelicAggregate | None = None,
    ):
        super().__init__()
        self.repo = repo
        self.query = query
        self.seq = seq
        self.roguelike_grade = roguelike_grade
        self.roguelike_relics = roguelike_relics

    def run(self) -> None:
        try:
            profile = self.repo.load_stage(self.query, roguelike_grade=self.roguelike_grade)
            if self.roguelike_relics is not None:
                profile = apply_relic_debuffs_to_profile(profile, self.roguelike_relics)
            self.loaded.emit(self.seq, profile)
        except Exception as exc:
            self.failed.emit(self.seq, str(exc))


class _LayoutSignals(QObject):
    # page_seq, stage_id, QImage | None, StageMapLayout | None, tile_meta_str
    ready = pyqtSignal(int, str, object, object, str)


_SAFE_FILE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _thumb_cache_path(stage_id: str, thumb_dir: Path = MAP_THUMB_CACHE_DIR) -> Path:
    safe = _SAFE_FILE_RE.sub("_", stage_id.strip())
    return thumb_dir / f"{safe}_v2.png"


class _LayoutTask(QRunnable):
    """Fetch/parse level layout & render 3D QImage thumbnail OFF the UI main thread."""

    def __init__(
        self,
        repo: StageRepository,
        entry: StageListEntry,
        page_seq: int,
        is_stale: Callable[[], bool],
        signals: _LayoutSignals,
        thumb_dir: Path = MAP_THUMB_CACHE_DIR,
    ):
        super().__init__()
        self.repo = repo
        self.entry = entry
        self.page_seq = page_seq
        self.is_stale = is_stale
        self.signals = signals
        self.thumb_dir = thumb_dir

    def run(self) -> None:
        if self.is_stale():
            return

        # Fast path 1: load pre-rendered 3D thumbnail PNG directly from local disk cache (~0.4 ms!)
        tpath = _thumb_cache_path(self.entry.stage_id, self.thumb_dir)
        if tpath.exists():
            qimg = QImage(str(tpath))
            if not qimg.isNull():
                if not self.is_stale():
                    cached_lay = self.repo._layout_cache.get(self.entry.stage_id)
                    meta = _format_layout_meta(cached_lay) if cached_lay else ""
                    try:
                        self.signals.ready.emit(self.page_seq, self.entry.stage_id, qimg, cached_lay, meta)
                    except RuntimeError:
                        pass
                return

        # Slow path: load level JSON (with HTTP keep-alive), render QImage off-thread & persist PNG cache
        try:
            layout = self.repo.load_stage_layout(
                self.entry.stage_id,
                level_id=self.entry.level_id,
                code=self.entry.code,
                name=self.entry.name,
            )
        except Exception:
            layout = None

        if self.is_stale():
            return

        qimg: QImage | None = None
        meta = ""
        if layout is not None and layout.tile_grid:
            qimg = render_stage_thumbnail_image(
                layout,
                width=MapGalleryCard.THUMB_W,
                height=MapGalleryCard.THUMB_H,
                show_routes=True,
            )
            meta = _format_layout_meta(layout)
            try:
                self.thumb_dir.mkdir(parents=True, exist_ok=True)
                qimg.save(str(tpath), "PNG")
            except Exception:
                pass

        if self.is_stale():
            return
        try:
            self.signals.ready.emit(self.page_seq, self.entry.stage_id, qimg, layout, meta)
        except RuntimeError:
            pass


def _format_layout_meta(stage_layout: StageMapLayout) -> str:
    txt = f"{stage_layout.cols}×{stage_layout.rows} · 근 {stage_layout.melee_tiles} / 원 {stage_layout.ranged_tiles}"
    if stage_layout.hole_tiles > 0:
        txt += f" · 구멍 {stage_layout.hole_tiles}"
    return txt


class MapGalleryCard(QFrame):
    """Reusable clickable procedural-graphic thumbnail card for the Map Gallery."""

    clicked = pyqtSignal(object, object)  # StageListEntry, StageMapLayout | None

    THUMB_W = 240
    THUMB_H = 135

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.entry: StageListEntry | None = None
        self.cached_layout: StageMapLayout | None = None
        self.setObjectName("MapCard")
        self.setFixedWidth(self.THUMB_W + 16)
        self.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.thumb_label = QLabel("맵 그래픽 준비 중...")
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
        self.code_lbl = QLabel("")
        self.code_lbl.setStyleSheet(
            "background-color: #0c4a6e; color: #e0f2fe; border-radius: 4px; "
            "padding: 1px 6px; font-weight: 700; font-size: 12px;"
        )
        self.code_lbl.setFixedHeight(20)
        title_row.addWidget(self.code_lbl, stretch=0)

        self.name_lbl = QLabel("")
        self.name_lbl.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 12px; background: transparent;")
        title_row.addWidget(self.name_lbl, stretch=1)
        layout.addLayout(title_row)

        self.sub_lbl = QLabel("")
        self.sub_lbl.setStyleSheet("color: #94a3b8; font-size: 11px; background: transparent;")
        layout.addWidget(self.sub_lbl)

    def bind_entry(
        self,
        entry: StageListEntry,
        *,
        pixmap: QPixmap | None = None,
        layout: StageMapLayout | None = None,
        meta_text: str = "",
    ) -> None:
        self.entry = entry
        self.cached_layout = layout
        self.code_lbl.setText(entry.code)
        self.name_lbl.setText(entry.name or entry.stage_id)
        self.name_lbl.setToolTip(f"{entry.code} {entry.name} [{entry.stage_id}]")
        default_sub = f"{entry.stage_id}" + (f" · {entry.danger_level}" if entry.danger_level else "")
        self.sub_lbl.setText(meta_text or default_sub)
        if pixmap is not None and not pixmap.isNull():
            self.thumb_label.setText("")
            self.thumb_label.setPixmap(pixmap)
        else:
            self.thumb_label.setPixmap(QPixmap())
            self.thumb_label.setText("맵 그래픽 로딩 중...")

    def apply_rendered_thumbnail(
        self,
        pixmap: QPixmap | None,
        stage_layout: StageMapLayout | None = None,
        meta_text: str = "",
    ) -> None:
        if stage_layout is not None:
            self.cached_layout = stage_layout
        if pixmap is None or pixmap.isNull():
            self.thumb_label.setPixmap(QPixmap())
            self.thumb_label.setText("레벨 타일 데이터를\n불러올 수 없습니다")
            return
        self.thumb_label.setText("")
        self.thumb_label.setPixmap(pixmap)
        if meta_text:
            self.sub_lbl.setText(meta_text)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and self.entry is not None:
            self.clicked.emit(self.entry, self.cached_layout)
        super().mousePressEvent(event)


class MapGalleryPage(QWidget):
    """Gallery page displaying cached 3D procedural stage map cards with zero-lag search."""

    stage_selected = pyqtSignal(object, object)  # StageListEntry, StageMapLayout | None

    def __init__(self, repo: StageRepository, parent: QWidget | None = None):
        super().__init__(parent)
        self.repo = repo
        self._all_entries: list[StageListEntry] = []
        self._search_index: list[tuple[StageListEntry, str]] = []
        self._filtered_entries: list[StageListEntry] = []
        self._page = 0
        self._page_seq = 0
        self._card_pool: list[MapGalleryCard] = []
        self._cards: list[MapGalleryCard] = []  # currently visible cards
        self._card_by_id: dict[str, MapGalleryCard] = {}
        self._pixmap_cache: dict[str, QPixmap] = {}
        self._meta_cache: dict[str, str] = {}
        self._current_cols = 4

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(10)
        self._layout_signals = _LayoutSignals(self)
        self._layout_signals.ready.connect(self._on_layout_ready)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(180)
        self._search_timer.timeout.connect(self._on_filter_changed)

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
        self.search_input.textChanged.connect(self._on_search_text_changed)
        self.search_input.returnPressed.connect(self._on_search_enter)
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
        self.empty_lbl = QLabel("검색 조건과 일치하는 스테이지가 없습니다.")
        self.empty_lbl.setStyleSheet("color: #64748b; font-size: 14px; padding: 40px;")
        self.empty_lbl.hide()
        self.grid_layout.addWidget(self.empty_lbl, 0, 0)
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
        self._search_index = [
            (e, f"{e.code} {e.name} {e.stage_id}".lower()) for e in entries
        ]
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

    def _on_search_text_changed(self) -> None:
        self._search_timer.start()

    def _on_search_enter(self) -> None:
        self._search_timer.stop()
        self._apply_filter(reset_page=True)

    def _on_type_changed(self) -> None:
        self._search_timer.stop()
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
        for ent, blob in self._search_index:
            if selected_type != "ALL" and ent.stage_type != selected_type:
                continue
            if selected_zone != "ALL" and ent.zone_id != selected_zone:
                continue
            if q and q not in blob:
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

    def _ensure_card_pool(self, needed: int) -> None:
        while len(self._card_pool) < needed:
            card = MapGalleryCard()
            card.clicked.connect(self.stage_selected.emit)
            card.hide()
            self._card_pool.append(card)

    def _render_current_page(self) -> None:
        self._page_seq += 1
        seq = self._page_seq
        # Immediately drop any queued-but-not-started tasks from older search/page
        self._pool.clear()
        self._card_by_id.clear()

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

        self.grid_host.setUpdatesEnabled(False)
        try:
            for card in self._cards:
                self.grid_layout.removeWidget(card)
                card.hide()
            self._cards.clear()

            if total == 0:
                self.count_label.setText("조건에 맞는 스테이지가 없습니다.")
                self.empty_lbl.show()
                return

            self.empty_lbl.hide()
            self.count_label.setText(
                f"표시 중: {start + 1}~{start + len(page_items)} / 총 {total:,}개 (클릭하여 인터랙티브 맵 열기)"
            )

            self._ensure_card_pool(len(page_items))
            cols = self._compute_columns()
            self._current_cols = cols
            is_stale = lambda s=seq: self._page_seq != s  # noqa: E731

            for idx, ent in enumerate(page_items):
                card = self._card_pool[idx]
                cached_pix = self._pixmap_cache.get(ent.stage_id)
                cached_lay = self.repo._layout_cache.get(ent.stage_id)
                cached_meta = self._meta_cache.get(ent.stage_id, "")
                card.bind_entry(
                    ent,
                    pixmap=cached_pix,
                    layout=cached_lay,
                    meta_text=cached_meta,
                )
                self._cards.append(card)
                self._card_by_id[ent.stage_id] = card
                self.grid_layout.addWidget(card, idx // cols, idx % cols)
                card.show()

                if cached_pix is None:
                    task = _LayoutTask(
                        self.repo, ent, seq, is_stale, self._layout_signals
                    )
                    self._pool.start(task)
        finally:
            self.grid_host.setUpdatesEnabled(True)

        self.scroll.verticalScrollBar().setValue(0)

    def _on_layout_ready(
        self,
        page_seq: int,
        stage_id: str,
        qimg: QImage | None,
        layout: StageMapLayout | None,
        meta_text: str,
    ) -> None:
        pix: QPixmap | None = None
        if qimg is not None and not qimg.isNull():
            pix = QPixmap.fromImage(qimg)
            self._pixmap_cache[stage_id] = pix
        if meta_text:
            self._meta_cache[stage_id] = meta_text

        if page_seq != self._page_seq:
            return
        card = self._card_by_id.get(stage_id)
        if card is not None:
            card.apply_rendered_thumbnail(pix, layout, meta_text)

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
    roguelike_theme_state_changed = pyqtSignal(str, int, list, int)  # topic_id, grade, relic_ids, ingots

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
        self.stage_title_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.stage_title_label.setStyleSheet(
            "font-size: 16px; font-weight: 700; color: #f8fafc; padding-left: 6px; border: none;"
        )
        row1.addWidget(self.stage_title_label, stretch=1)

        # Integrated Strategies (Roguelike) Ascension selector, per-theme Relics & Draft Copilot (visible on IS stages)
        self.is_grade_combo = QComboBox()
        self.is_grade_combo.setToolTip("통합전략 승천 난이도 (적 HP/ATK/DEF/RES 및 구역 스케일링 즉시 반영)")
        self.is_grade_combo.setStyleSheet(
            "QComboBox { background-color: #2e1065; color: #e9d5ff; border: 1px solid #a855f7; "
            "border-radius: 5px; padding: 4px 10px; font-weight: 700; }"
        )
        self.is_grade_combo.setVisible(False)
        self.is_grade_combo.currentIndexChanged.connect(self._on_is_grade_changed)
        row1.addWidget(self.is_grade_combo)
        self._current_is_grade: int = 0
        self._current_is_topic_id: str | None = None
        self._current_is_relic_ids: list[str] = []
        self._current_is_ingots: int = 0

        self.btn_is_relics = QPushButton("소장품 (0)")
        self.btn_is_relics.setToolTip("현재 통합전략 테마의 시작 분대·소장품·각뿔을 설정해 적 디버프와 배치 인원을 반영합니다")
        self.btn_is_relics.setStyleSheet(
            "QPushButton { background-color: #3b0764; color: #f3e8ff; border: 1px solid #a855f7; "
            "border-radius: 5px; padding: 5px 10px; font-weight: 700; } "
            "QPushButton:hover { background-color: #581c87; }"
        )
        self.btn_is_relics.setVisible(False)
        self.btn_is_relics.clicked.connect(self._on_open_is_relics)
        row1.addWidget(self.btn_is_relics)

        self.btn_is_copilot = QPushButton("🎲 록라 픽 추천")
        self.btn_is_copilot.setToolTip("보유 희망·모집권·소장품·분대 버프를 반영해 최적의 모집/2정예화 픽을 추천합니다")
        self.btn_is_copilot.setStyleSheet(
            "QPushButton { background-color: #6b21a8; color: #faf5ff; border: 1px solid #c084fc; "
            "border-radius: 5px; padding: 5px 12px; font-weight: 700; } "
            "QPushButton:hover { background-color: #7e22ce; }"
        )
        self.btn_is_copilot.setVisible(False)
        self.btn_is_copilot.clicked.connect(self._on_open_is_copilot)
        row1.addWidget(self.btn_is_copilot)

        self.btn_toolbar_sim = QPushButton("▶ 전투 시뮬레이션")
        self.btn_toolbar_sim.setToolTip("현재 추천 편성·배치로 실제 웨이브·경로 기반 3D 전투 시뮬레이션 실행")
        self.btn_toolbar_sim.setStyleSheet(
            "QPushButton { background-color: #0369a1; color: #f0f9ff; border: 1px solid #38bdf8; "
            "border-radius: 5px; padding: 5px 14px; font-weight: 700; } "
            "QPushButton:hover { background-color: #0284c7; }"
        )
        self.btn_toolbar_sim.clicked.connect(self._on_toolbar_sim_clicked)
        row1.addWidget(self.btn_toolbar_sim)
        nav_outer.addLayout(row1)

        # Row 2: View controls & compact legend
        row2 = QHBoxLayout()
        row2.setSpacing(8)

        self.pitch_combo = QComboBox()
        self.pitch_combo.addItem("3D 게임 시점 (60°)", DEFAULT_PITCH_DEG)
        self.pitch_combo.addItem("낮은 3D 시점 (48°)", 48.0)
        self.pitch_combo.addItem("탑다운 평면 (90°)", TOPDOWN_PITCH_DEG)
        self.pitch_combo.currentIndexChanged.connect(self._on_pitch_changed)
        row2.addWidget(self.pitch_combo)

        self.chk_routes = QCheckBox("적 경로 표시")
        self.chk_routes.setChecked(True)
        self.chk_routes.toggled.connect(self._on_toggle_routes)
        row2.addWidget(self.chk_routes)

        self.chk_coords = QCheckBox("좌표 표시")
        self.chk_coords.setChecked(False)
        self.chk_coords.toggled.connect(self._on_toggle_coords)
        row2.addWidget(self.chk_coords)

        self.chk_danger_zones = QCheckBox("위험 영역")
        self.chk_danger_zones.setChecked(False)
        self.chk_danger_zones.setToolTip("적 밀집·고위협 구역(화력 집중)과 아군 피격 위험 구역(배치 회피)을 3D 히트맵으로 표시")
        self.chk_danger_zones.toggled.connect(self._on_toggle_danger_zones)
        row2.addWidget(self.chk_danger_zones)

        self.btn_fit = QPushButton("화면 맞춤")
        self.btn_fit.clicked.connect(self._on_reset_view)
        row2.addWidget(self.btn_fit)

        self.btn_clear_markers = QPushButton("배치 마커 초기화 (0)")
        self.btn_clear_markers.clicked.connect(self._on_clear_markers)
        row2.addWidget(self.btn_clear_markers)

        legend = QLabel(
            "<span style='color:#94a3b8;'>■ 근거리</span> "
            "<span style='color:#60a5fa;'>■ 원거리</span> "
            "<span style='color:#2dd4bf;'>■ 겸용</span> "
            "<span style='color:#f87171;'>» 출현</span> "
            "<span style='color:#93c5fd;'>▣ 방어</span> "
            "<span style='color:#fb923c;'>▲ 위험</span> "
            "<span style='color:#34d399;'>＋ 버프</span> "
            "<span style='color:#fbbf24;'>× 구멍</span> "
            "<span style='color:#f97316;'>◆ 기믹</span>"
        )
        legend.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        legend.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        legend.setStyleSheet("font-size: 11px; border: none;")
        row2.addWidget(legend, stretch=1)
        nav_outer.addLayout(row2)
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

        self.squad_dock = SquadDeploymentDock()
        cl.addWidget(self.squad_dock)

        self.hover_bar = QLabel(
            "하단 편성 카드를 3D 맵으로 드래그해 배치하고 방향을 지정하세요. (좌클릭: 선택 · 배치된 대원 드래그: 방향 변경)"
        )
        self.hover_bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.hover_bar.setStyleSheet(
            "background-color: #151c27; border: 1px solid #263244; border-radius: 5px; "
            "color: #cbd5e1; font-size: 12px; padding: 5px 10px;"
        )
        cl.addWidget(self.hover_bar)
        body_split.addWidget(canvas_wrap)

        # Right panel: Tabbed Inspector ("타일 · 적 정보" | "AI 편성 · 능동학습")
        self.right_tabs = QTabWidget()
        self.right_tabs.setMinimumWidth(380)
        self.right_tabs.setStyleSheet(
            "QTabWidget::pane { border: none; background: transparent; }"
            "QTabBar::tab { background: #151c27; color: #94a3b8; padding: 7px 14px; "
            "border: 1px solid #263244; border-bottom: none; border-top-left-radius: 6px; "
            "border-top-right-radius: 6px; font-weight: 700; font-size: 12px; }"
            "QTabBar::tab:selected { background: #1e293b; color: #38bdf8; }"
        )

        right_panel = QFrame()
        rl = QVBoxLayout(right_panel)
        rl.setContentsMargins(4, 6, 0, 0)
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

        # 3) Enemy Table + Clickable Enemy Gimmick Detail Card
        e_title = QLabel("등장 적 목록 (클릭 시 특수 기믹 · 도감 표시)")
        e_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #38bdf8;")
        rl.addWidget(e_title)

        enemy_split = QSplitter(Qt.Vertical)

        self.enemy_table = QTableWidget(0, 8)
        self.enemy_table.setHorizontalHeaderLabels(
            ["등급", "적 이름", "수량", "이동", "HP", "ATK", "DEF", "RES"]
        )
        self.enemy_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.enemy_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.enemy_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.enemy_table.setAlternatingRowColors(True)
        self.enemy_table.verticalHeader().setVisible(False)
        self.enemy_table.currentCellChanged.connect(self._on_enemy_row_changed)
        hdr = self.enemy_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        for col in range(2, 8):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        enemy_split.addWidget(self.enemy_table)

        self.enemy_detail_browser = QTextBrowser()
        self.enemy_detail_browser.setOpenExternalLinks(False)
        self.enemy_detail_browser.setStyleSheet(
            "QTextBrowser { background-color: #151c27; border: 1px solid #263244; "
            "border-radius: 6px; padding: 8px; color: #cbd5e1; font-size: 12px; }"
        )
        self.enemy_detail_browser.setHtml(
            "<span style='color:#64748b;'>적 목록에서 항목을 클릭하면 공식 도감 설명과 특수 기믹(침묵 가능 여부 포함)을 표시합니다.</span>"
        )
        enemy_split.addWidget(self.enemy_detail_browser)
        enemy_split.setSizes([240, 210])
        rl.addWidget(enemy_split, stretch=1)

        self.ai_panel = MapAiCoachPanel(self.repo)
        self.ai_panel.placements_ready.connect(self.map_canvas.set_ai_placements)
        self.ai_panel.squad_dock_changed.connect(self.squad_dock.set_entries)
        self.ai_panel.range_mode_changed.connect(self.map_canvas.set_range_display_mode)
        self.ai_panel.pattern_highlights_ready.connect(self.map_canvas.set_pattern_highlights)
        self.ai_panel.sim_frame_ready.connect(self.map_canvas.set_sim_frame)
        self.ai_panel.tile_focus_requested.connect(self.map_canvas.select_tile)
        self.ai_panel.stage_jump_requested.connect(self._on_ai_stage_jump)
        self.ai_panel.active_query_jump_requested.connect(self._on_ai_active_query_jump)
        self.ai_panel.status_message.connect(self.status_changed)

        self.squad_dock.card_clicked.connect(self.ai_panel.focus_loadout_by_id)
        self.squad_dock.squad_picker_requested.connect(self.ai_panel.open_squad_picker_dialog)
        self.map_canvas.operator_placement_committed.connect(self.ai_panel.place_loadout_by_id)
        self.map_canvas.operator_retreat_requested.connect(self.ai_panel.retreat_placement_at)
        self.map_canvas.set_loadout_drag_callbacks(
            self.ai_panel.validate_loadout_drag_tile,
            self.ai_panel.preview_loadout_range,
            self.ai_panel.get_placed_loadout_id_at,
        )

        self.right_tabs.addTab(right_panel, "타일 · 적 정보")
        self.right_tabs.addTab(self.ai_panel, "편성 · 배치 · AI")

        self._pending_ai_placements: list[tuple[int, int, int, str, str]] | None = None
        self._pending_active_query: object | None = None
        self._pending_auto_recommend: bool = False
        self._current_danger_map: StageDangerMap | None = None

        body_split.addWidget(self.right_tabs)
        body_split.setSizes([930, 460])
        body_split.setStretchFactor(0, 3)
        body_split.setStretchFactor(1, 1)
        root.addWidget(body_split, stretch=1)

    def set_step_enabled(self, can_prev: bool, can_next: bool) -> None:
        self.btn_prev_stage.setEnabled(can_prev)
        self.btn_next_stage.setEnabled(can_next)

    def set_back_button_text(self, text: str) -> None:
        self.btn_back.setText(text)

    def load_stage(
        self,
        stage_query: str,
        *,
        instant_layout: StageMapLayout | None = None,
        display_hint: str = "",
        auto_recommend: bool = False,
        roguelike_grade: int | None = None,
        roguelike_relic_ids: list[str] | tuple[str, ...] | None = None,
        roguelike_ingots: int | None = None,
    ) -> None:
        self._load_seq += 1
        seq = self._load_seq
        self._pending_auto_recommend = bool(auto_recommend)

        rl_info = self.repo.get_roguelike_stage_info(stage_query)
        new_topic = rl_info.topic_id if rl_info is not None else None
        # Isolate per-theme relics: reset if switching to a different theme (or non-IS stage) unless explicitly supplied
        if roguelike_relic_ids is not None:
            self._current_is_relic_ids = list(roguelike_relic_ids)
        elif new_topic != self._current_is_topic_id:
            self._current_is_relic_ids = []
        if roguelike_ingots is not None:
            self._current_is_ingots = max(0, int(roguelike_ingots))
        elif new_topic != self._current_is_topic_id:
            self._current_is_ingots = 0
        self._current_is_topic_id = new_topic

        if roguelike_grade is not None:
            self._current_is_grade = max(0, int(roguelike_grade))
        elif new_topic is None:
            self._current_is_grade = 0

        relic_agg: RoguelikeRelicAggregate | None = None
        if new_topic and self._current_is_relic_ids:
            rl_tbl = self.repo.get_roguelike_table()
            if rl_tbl is not None:
                relic_agg = aggregate_relic_buffs(
                    rl_tbl,
                    new_topic,
                    self._current_is_relic_ids,
                    ingots=self._current_is_ingots,
                    grade=self._current_is_grade,
                )

        self.stage_title_label.setText(display_hint or f"불러오는 중: {stage_query} ...")
        if instant_layout is not None:
            self._current_rows = instant_layout.rows
            self.map_canvas.set_stage(instant_layout)
        else:
            self.map_canvas.set_stage(None)
        self.summary_box.setText("적군 웨이브와 스탯 정보를 불러오는 중...")
        self.enemy_table.setRowCount(0)
        self.enemy_detail_browser.setHtml(
            "<span style='color:#64748b;'>적 도감 및 기믹 정보를 불러오는 중...</span>"
        )
        self.status_changed.emit(f"스테이지 '{stage_query}' 로딩 중...")

        worker = _ProfileWorker(
            self.repo,
            stage_query,
            seq,
            roguelike_grade=self._current_is_grade,
            roguelike_relics=relic_agg,
        )
        worker.loaded.connect(self._on_profile_loaded)
        worker.failed.connect(self._on_profile_failed)
        self._worker = worker
        worker.start()

    def _sync_roguelike_grade_control(self, stage_id: str) -> None:
        rl_info = self.repo.get_roguelike_stage_info(stage_id)
        if rl_info is None:
            self._current_is_topic_id = None
            self.is_grade_combo.setVisible(False)
            self.btn_is_relics.setVisible(False)
            self.btn_is_copilot.setVisible(False)
            return
        self._current_is_topic_id = rl_info.topic_id
        rl_tbl = self.repo.get_roguelike_table()
        topic = rl_tbl.get_topic(rl_info.topic_id) if rl_tbl is not None else None
        max_g = topic.max_grade if topic is not None else 15
        cur_g = min(self._current_is_grade, max_g)
        self.is_grade_combo.blockSignals(True)
        self.is_grade_combo.clear()
        for g in range(max_g + 1):
            self.is_grade_combo.addItem(f"승천 N{g}", g)
        self.is_grade_combo.setCurrentIndex(cur_g)
        self.is_grade_combo.blockSignals(False)
        self.is_grade_combo.setVisible(True)
        t_code = topic.short_code if topic is not None else rl_info.topic_id
        self.btn_is_relics.setText(f"{t_code} 소장품 ({len(self._current_is_relic_ids)})")
        self.btn_is_relics.setVisible(True)
        self.btn_is_copilot.setVisible(True)

    def _on_open_is_relics(self) -> None:
        if not self._current_is_topic_id:
            return
        rl_tbl = self.repo.get_roguelike_table()
        if rl_tbl is None:
            return
        st = RoguelikeThemeSessionState(
            topic_id=self._current_is_topic_id,
            grade=self._current_is_grade,
            relic_ids=list(self._current_is_relic_ids),
            ingots=self._current_is_ingots,
        )
        dlg = RoguelikeRelicPickerDialog(rl_tbl, st, parent=self)
        if dlg.exec_() == QDialog.Accepted:
            self._current_is_relic_ids = dlg.selected_relic_ids()
            self._current_is_ingots = dlg.selected_ingots()
            self.roguelike_theme_state_changed.emit(
                self._current_is_topic_id,
                self._current_is_grade,
                list(self._current_is_relic_ids),
                self._current_is_ingots,
            )
            if self._current_stage is not None:
                self.load_stage(
                    self._current_stage.stage_id,
                    instant_layout=self._current_stage.to_map_layout(),
                    display_hint=f"{self._current_stage.code} {self._current_stage.name} (소장품 반영 중...)",
                    roguelike_grade=self._current_is_grade,
                    roguelike_relic_ids=self._current_is_relic_ids,
                    roguelike_ingots=self._current_is_ingots,
                )

    def _on_open_is_copilot(self) -> None:
        if self.ai_panel.loadout_engine is None:
            return
        sid = self._current_stage.stage_id if self._current_stage is not None else None
        rl_info = self.repo.get_roguelike_stage_info(sid) if sid else None
        tid = rl_info.topic_id if rl_info is not None else self._current_is_topic_id
        init_sq: list[DraftSquadMember] = []
        for lo in self.ai_panel._custom_squad:
            op = lo.operator
            ph = 2 if (lo.skill_slot >= 3 and op.max_phase >= 2) else min(op.max_phase, 1)
            init_sq.append(DraftSquadMember(char_id=op.char_id, skill_slot=lo.skill_slot, phase=ph))
        mm = getattr(self.ai_panel.controller, "model_manager", None)
        dlg = RoguelikeDraftDialog(
            self.repo,
            self.ai_panel.loadout_engine,
            model_manager=mm,
            roster=self.ai_panel.roster,
            initial_topic_id=tid,
            initial_stage_id=sid,
            initial_grade=self._current_is_grade,
            initial_relic_ids=self._current_is_relic_ids,
            initial_ingots=self._current_is_ingots,
            initial_squad=init_sq,
            on_apply_to_map=self.ai_panel.apply_custom_squad,
            parent=self,
        )
        dlg.exec_()

    def _on_is_grade_changed(self, _idx: int) -> None:
        if self._current_stage is None:
            return
        g = int(self.is_grade_combo.currentData() or 0)
        if g == self._current_is_grade:
            return
        self._current_is_grade = g
        if self._current_is_topic_id:
            self.roguelike_theme_state_changed.emit(
                self._current_is_topic_id,
                g,
                list(self._current_is_relic_ids),
                self._current_is_ingots,
            )
        sid = self._current_stage.stage_id
        self.load_stage(
            sid,
            instant_layout=self._current_stage.to_map_layout(),
            display_hint=f"{self._current_stage.code} {self._current_stage.name} (승천 N{g} 계산 중...)",
            roguelike_grade=g,
            roguelike_relic_ids=self._current_is_relic_ids,
            roguelike_ingots=self._current_is_ingots,
        )

    def _on_profile_loaded(self, seq: int, profile: StageProfile) -> None:
        if seq != self._load_seq:
            return
        self._current_stage = profile
        self._current_rows = profile.tiles.rows
        self._sync_roguelike_grade_control(profile.stage_id)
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
        try:
            lvl_json = self.repo.load_level_json_for_stage(profile.stage_id)
        except Exception:
            lvl_json = None
        self._current_danger_map = compute_stage_danger_map(profile, lvl_json)
        self.map_canvas.set_danger_map(self._current_danger_map)

        pending_query = self._pending_active_query
        self._pending_active_query = None
        pending = self._pending_ai_placements
        self._pending_ai_placements = None
        should_auto = bool(self._pending_auto_recommend or self.ai_panel.is_active_learning_mode())
        self._pending_auto_recommend = False

        if pending_query is not None:
            self.ai_panel.set_stage(profile, auto_recommend=False)
            self.ai_panel.apply_active_query(pending_query)
        elif pending:
            self.ai_panel.set_stage(profile, auto_recommend=False)
            self.map_canvas.set_ai_placements(pending)
        else:
            self.ai_panel.set_stage(profile, auto_recommend=should_auto)

        self.status_changed.emit(
            f"{profile.code} {profile.name} 로드 완료 ({profile.tiles.cols}×{profile.tiles.rows}, 적 {profile.enemies.total_enemies}체)"
        )

    def _on_ai_stage_jump(
        self, stage_id: str, placements: list[tuple[int, int, int, str, str]]
    ) -> None:
        self._pending_active_query = None
        self._pending_ai_placements = placements if placements else None
        self.load_stage(stage_id, auto_recommend=self.ai_panel.is_active_learning_mode())

    def _on_ai_active_query_jump(self, query: object) -> None:
        self.ai_panel.set_active_learning_mode(True)
        stage_id = getattr(query, "stage_id", "")
        if not stage_id:
            return
        if self._current_stage is not None and self._current_stage.stage_id == stage_id:
            self.ai_panel.apply_active_query(query)
            return
        self._pending_ai_placements = None
        self._pending_active_query = query
        self.load_stage(stage_id, auto_recommend=False)

    def _on_profile_failed(self, seq: int, err: str) -> None:
        if seq != self._load_seq:
            return
        if "404" in err:
            friendly = (
                "<b>레벨 데이터 미포함 스테이지</b><br/>"
                "종료된 구 이벤트 등 최신 게임 클라이언트에 개별 <code>level_*.json</code> 파일이 "
                "남아 있지 않은 스테이지입니다. (<code>stage_table.json</code> 목록에만 잔존)"
            )
            self.stage_title_label.setText("레벨 JSON 미포함 스테이지 (404)")
            self.summary_box.setText(friendly)
            self.enemy_detail_browser.setHtml(
                "<span style='color:#94a3b8;'>이 스테이지는 최신 클라이언트에 레벨 JSON이 없어 적 웨이브 정보를 불러올 수 없습니다.</span>"
            )
            self.status_changed.emit("최신 클라이언트에 레벨 JSON이 포함되지 않은 스테이지입니다.")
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
            f"(보스 {e.boss_count}, 정예 {e.elite_count}, 비행 {e.aerial_count}, 은신 {e.stealth_count}"
            + (f", 침묵대상 {e.silenceable_enemy_count}" if e.silenceable_enemy_count > 0 else "")
            + ")<br/>"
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
                if ent.gimmick_tags:
                    item.setToolTip("기믹: " + ", ".join(ent.gimmick_tags))
                self.enemy_table.setItem(r_idx, c_idx, item)
        if entries:
            self.enemy_table.selectRow(0)
            self.enemy_detail_browser.setHtml(format_enemy_detail_html(entries[0]))
        else:
            self.enemy_detail_browser.setHtml("<span style='color:#64748b;'>등장 적 없음</span>")

    def _on_enemy_row_changed(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        if self._current_stage is None:
            return
        entries = self._current_stage.enemies.entries
        if 0 <= row < len(entries):
            self.enemy_detail_browser.setHtml(format_enemy_detail_html(entries[row]))

    # ------------------------------------------------------------------ Interactive Handlers
    def _on_tile_hovered(self, text: str) -> None:
        self.hover_bar.setText(text)

    def _on_tile_selected(
        self, cell: StageTileCell | None, route_hits: int, marker_dir: int
    ) -> None:
        self.ai_panel.set_selected_tile(cell)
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
        ai_ov = self.map_canvas.get_ai_overlay_at(cell.row, cell.col)
        ai_txt = (
            f"<br/><b>배치 오퍼레이터:</b> <span style='color:#f472b6;'>{ai_ov.label} ({DIR_LABELS[ai_ov.direction % 4]})</span>"
            f" · <span style='color:#7dd3fc;'>{ai_ov.range_summary}</span>"
            if ai_ov is not None
            else ""
        )
        dz_txt = ""
        if self._current_danger_map is not None:
            th_v = self._current_danger_map.threat_at(cell.row, cell.col) * 100.0
            ex_v = self._current_danger_map.exposure_at(cell.row, cell.col) * 100.0
            th_c = "#fb7185" if th_v >= 65 else ("#fbbf24" if th_v >= 35 else "#94a3b8")
            ex_c = "#fb7185" if ex_v >= 65 else ("#fbbf24" if ex_v >= 35 else "#34d399")
            dz_txt = (
                f"<br/><b>위험 영역:</b> 적 위협도 <span style='color:{th_c};font-weight:700;'>{th_v:.0f}%</span>"
                f" · 아군 피격위험 <span style='color:{ex_c};font-weight:700;'>{ex_v:.0f}%</span>"
            )
        dev_txt = ""
        if self._current_stage is not None and self._current_stage.predefined_devices:
            cell_devs = [
                d
                for d in self._current_stage.predefined_devices
                if not d.hidden and not d.is_card and d.row == cell.row and d.col == cell.col
            ]
            if cell_devs:
                trap_info = self.repo.get_trap_info()
                parts: list[str] = []
                for d in cell_devs:
                    d_name, d_desc = trap_info.get(d.device_id, (d.alias or d.device_id, ""))
                    d_dir = f" ({DIR_LABELS[d.direction % 4]})" if d.direction in (0, 1, 2, 3) else ""
                    line = f"<span style='color:#fb923c;font-weight:700;'>{d_name}</span>{d_dir}"
                    if d_desc:
                        line += f" — <span style='color:#cbd5e1;'>{d_desc}</span>"
                    parts.append(line)
                dev_txt = "<br/><b>기믹 장치:</b> " + "<br/>".join(parts)
        self.tile_info_label.setText(
            f"<b style='color:#f8fafc;'>{title}</b> "
            f"<span style='color:#7dd3fc;'>({cell.col}, {unity_row})</span> "
            f"<span style='color:#64748b;'>[{cell.tile_key}]</span><br/>"
            f"<b>배치/높이:</b> {b_kr} · {h_kr}<br/>"
            f"<b>통과 속성:</b> {p_kr} · <b>통과 경로:</b> {route_hits}개<br/>"
            f"<span style='color:#94a3b8;'>{desc}</span>{dev_txt}{dz_txt}{marker_txt}{ai_txt}"
        )
        can_deploy = cell.buildable_type != "NONE"
        self.btn_place_marker.setEnabled(can_deploy)
        self.btn_remove_marker.setEnabled(marker_dir >= 0)

    def _on_markers_changed(self, count: int) -> None:
        self.btn_clear_markers.setText(f"배치 마커 초기화 ({count})")

    def _on_toolbar_sim_clicked(self) -> None:
        self.right_tabs.setCurrentIndex(1)
        self.ai_panel.trigger_or_queue_battle_sim()

    def _on_pitch_changed(self) -> None:
        val = float(self.pitch_combo.currentData() or DEFAULT_PITCH_DEG)
        self.map_canvas.set_pitch_deg(val)

    def _on_toggle_routes(self, checked: bool) -> None:
        self.map_canvas.set_show_routes(checked)

    def _on_toggle_coords(self, checked: bool) -> None:
        self.map_canvas.set_show_coords(checked)

    def _on_toggle_danger_zones(self, checked: bool) -> None:
        self.map_canvas.set_show_danger_zones(checked)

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
        self._viewer_mode: str = "NORMAL"  # "NORMAL" | "ROGUELIKE"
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

        # Primary Mode Switcher: Normal Operations Gallery (keeps legacy IS filter!) vs Dedicated Integrated Strategies Mode
        self._mode_btn_group = QButtonGroup(self)
        self._mode_btn_group.setExclusive(True)

        self.btn_mode_normal = QPushButton("일반 작전")
        self.btn_mode_normal.setCheckable(True)
        self.btn_mode_normal.setChecked(True)
        self.btn_mode_normal.setToolTip("전체 작전 갤러리 (메인·이벤트·섬멸·기존 방식의 통합전략 필터 포함)")
        self.btn_mode_normal.setStyleSheet(
            "QPushButton { background-color: #1e293b; color: #cbd5e1; border: 1px solid #334155; "
            "border-radius: 5px; padding: 5px 12px; font-weight: 600; } "
            "QPushButton:checked { background-color: #0369a1; color: #f0f9ff; border: 1px solid #38bdf8; font-weight: 700; }"
        )
        self.btn_mode_normal.clicked.connect(self.show_normal_mode)
        self._mode_btn_group.addButton(self.btn_mode_normal)
        hb.addWidget(self.btn_mode_normal)

        self.btn_mode_roguelike = QPushButton("🎲 통합전략 모드")
        self.btn_mode_roguelike.setCheckable(True)
        self.btn_mode_roguelike.setToolTip("IS2~IS6 테마별로 승천·소장품·패시브 컨텍스트를 분리해 탐색·시뮬레이션합니다")
        self.btn_mode_roguelike.setStyleSheet(
            "QPushButton { background-color: #1e293b; color: #d8b4fe; border: 1px solid #4c1d95; "
            "border-radius: 5px; padding: 5px 12px; font-weight: 600; } "
            "QPushButton:hover { background-color: #2e1065; } "
            "QPushButton:checked { background-color: #7e22ce; color: #faf5ff; border: 1px solid #c084fc; font-weight: 700; }"
        )
        self.btn_mode_roguelike.clicked.connect(lambda: self.show_roguelike_mode())
        self._mode_btn_group.addButton(self.btn_mode_roguelike)
        hb.addWidget(self.btn_mode_roguelike)

        hb.addStretch(1)

        self.btn_roster_hdr = QPushButton("로스터 설정")
        self.btn_roster_hdr.clicked.connect(self._open_roster_from_header)
        hb.addWidget(self.btn_roster_hdr)

        self.btn_free_log_hdr = QPushButton("+ 자유 클리어/실패 기록")
        self.btn_free_log_hdr.clicked.connect(self._open_free_log_from_header)
        hb.addWidget(self.btn_free_log_hdr)

        self.btn_al_hdr = QPushButton("AI 능동학습 큐")
        self.btn_al_hdr.setObjectName("PrimaryBtn")
        self.btn_al_hdr.clicked.connect(self._open_active_learning_view)
        hb.addWidget(self.btn_al_hdr)

        self.btn_mode_gallery = QPushButton("목록 보기")
        self.btn_mode_gallery.clicked.connect(self.show_active_browser)
        self.btn_mode_gallery.setVisible(False)
        hb.addWidget(self.btn_mode_gallery)

        layout.addWidget(bar)

        self.stack = QStackedWidget()
        self.gallery_page = MapGalleryPage(self.repo)
        self.gallery_page.stage_selected.connect(self._open_stage_from_gallery)

        self.roguelike_hub_page = RoguelikeHubPage(self.repo)
        self.roguelike_hub_page.stage_selected.connect(self._open_stage_from_roguelike_hub)
        self.roguelike_hub_page.copilot_requested.connect(self._open_copilot_from_hub)

        self.detail_page = MapDetailPage(self.repo)
        self.detail_page.back_requested.connect(self.show_active_browser)
        self.detail_page.step_requested.connect(self._step_stage)
        self.detail_page.status_changed.connect(self.statusBar().showMessage)
        self.detail_page.roguelike_theme_state_changed.connect(self._on_detail_is_state_changed)

        self.stack.addWidget(self.gallery_page)
        self.stack.addWidget(self.roguelike_hub_page)
        self.stack.addWidget(self.detail_page)
        layout.addWidget(self.stack, stretch=1)

        self.setCentralWidget(root)
        self.statusBar().showMessage("스테이지 목록 불러오는 중...")

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._on_escape)
        QShortcut(QKeySequence("Alt+Left"), self, activated=self._on_escape)

    def _on_escape(self) -> None:
        if self.stack.currentWidget() is self.detail_page:
            if self.detail_page.map_canvas.is_aiming():
                self.detail_page.map_canvas.cancel_aiming()
                return
            self.show_active_browser()

    def _load_stage_index(self) -> None:
        self._index_worker = _IndexWorker(self.repo)
        self._index_worker.loaded.connect(self._on_index_loaded)
        self._index_worker.failed.connect(self._on_index_failed)
        self._index_worker.start()

    def _on_index_loaded(self, entries: list[StageListEntry]) -> None:
        self.detail_page.map_canvas.set_tile_info(self.repo.get_tile_info())
        self.gallery_page.set_entries(entries)
        self.roguelike_hub_page.set_entries(entries)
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

    def show_normal_mode(self) -> None:
        self._viewer_mode = "NORMAL"
        self.btn_mode_normal.setChecked(True)
        self.show_gallery()

    def show_roguelike_mode(self, topic_id: str | None = None) -> None:
        self._viewer_mode = "ROGUELIKE"
        self.btn_mode_roguelike.setChecked(True)
        if topic_id:
            self.roguelike_hub_page.select_theme(topic_id)
        self.detail_page.ai_panel.set_active_learning_mode(False)
        self.stack.setCurrentWidget(self.roguelike_hub_page)
        self.btn_mode_gallery.setVisible(False)
        st = self.roguelike_hub_page.active_theme_state()
        t_lbl = st.topic_id if st is not None else ""
        self.statusBar().showMessage(
            f"통합전략 모드 ({t_lbl}) — 테마별로 승천·소장품·패시브가 독립 적용됩니다."
        )

    def show_active_browser(self) -> None:
        if self._viewer_mode == "ROGUELIKE":
            self.show_roguelike_mode()
        else:
            self.show_gallery()

    def show_gallery(self) -> None:
        self.detail_page.ai_panel.set_active_learning_mode(False)
        self.stack.setCurrentWidget(self.gallery_page)
        self.btn_mode_gallery.setVisible(False)
        self.statusBar().showMessage("갤러리 모드 — 맵 카드를 클릭하면 인터랙티브 맵 뷰어가 열립니다.")

    def _open_roster_from_header(self) -> None:
        self.detail_page.ai_panel.open_roster_dialog()

    def _open_free_log_from_header(self) -> None:
        self.detail_page.ai_panel.open_free_record_dialog()

    def _open_active_learning_view(self) -> None:
        self.detail_page.ai_panel.set_active_learning_mode(True)
        was_gallery = self.stack.currentWidget() is not self.detail_page
        if was_gallery:
            target = self._current_stage_id or "1-7"
            self.open_stage_by_query(target, active_learning=True)
        self.detail_page.right_tabs.setCurrentIndex(1)
        self.detail_page.ai_panel.sub_tabs.setCurrentIndex(1)
        if not was_gallery and self.detail_page.ai_panel._current_stage is not None:
            if not self.detail_page.ai_panel._active_placements:
                self.detail_page.ai_panel.run_min_spec_for_current()
        self.detail_page.ai_panel.refresh_active_queries()

    def _open_stage_from_gallery(
        self, entry: StageListEntry, cached_layout: StageMapLayout | None
    ) -> None:
        self._viewer_mode = "NORMAL"
        self.btn_mode_normal.setChecked(True)
        self._current_stage_id = entry.stage_id
        self._update_step_buttons()
        self.detail_page.set_back_button_text("← 갤러리로 돌아가기")
        self.detail_page.ai_panel.set_active_learning_mode(False)
        if hasattr(self.detail_page.ai_panel, "sub_tabs") and self.detail_page.ai_panel.sub_tabs.currentIndex() == 1:
            self.detail_page.ai_panel.sub_tabs.setCurrentIndex(0)
        self.stack.setCurrentWidget(self.detail_page)
        self.btn_mode_gallery.setVisible(True)
        self.detail_page.load_stage(
            entry.stage_id,
            instant_layout=cached_layout,
            display_hint=f"{entry.code} {entry.name}  [{entry.stage_id}]",
            auto_recommend=False,
        )

    def _open_stage_from_roguelike_hub(
        self,
        entry: StageListEntry,
        cached_layout: StageMapLayout | None,
        theme_state: RoguelikeThemeSessionState,
    ) -> None:
        self._viewer_mode = "ROGUELIKE"
        self.btn_mode_roguelike.setChecked(True)
        self._current_stage_id = entry.stage_id
        self._update_step_buttons()
        rl_tbl = self.repo.get_roguelike_table()
        topic = rl_tbl.get_topic(theme_state.topic_id) if rl_tbl is not None else None
        t_code = topic.short_code if topic is not None else theme_state.topic_id
        self.detail_page.set_back_button_text(f"← {t_code} 테마로 돌아가기")
        self.detail_page.ai_panel.set_active_learning_mode(False)
        if hasattr(self.detail_page.ai_panel, "sub_tabs") and self.detail_page.ai_panel.sub_tabs.currentIndex() == 1:
            self.detail_page.ai_panel.sub_tabs.setCurrentIndex(0)
        self.stack.setCurrentWidget(self.detail_page)
        self.btn_mode_gallery.setVisible(True)
        self.detail_page.load_stage(
            entry.stage_id,
            instant_layout=cached_layout,
            display_hint=f"{entry.code} {entry.name}  [{t_code} · N{theme_state.grade}]",
            auto_recommend=False,
            roguelike_grade=theme_state.grade,
            roguelike_relic_ids=theme_state.relic_ids,
            roguelike_ingots=theme_state.ingots,
        )

    def _open_copilot_from_hub(self, theme_state: RoguelikeThemeSessionState) -> None:
        if self.detail_page.ai_panel.loadout_engine is None:
            return
        entries = self.roguelike_hub_page.filtered_entries()
        first_sid = entries[0].stage_id if entries else None
        init_sq: list[DraftSquadMember] = []
        for lo in self.detail_page.ai_panel._custom_squad:
            op = lo.operator
            ph = 2 if (lo.skill_slot >= 3 and op.max_phase >= 2) else min(op.max_phase, 1)
            init_sq.append(DraftSquadMember(char_id=op.char_id, skill_slot=lo.skill_slot, phase=ph))
        mm = getattr(self.detail_page.ai_panel.controller, "model_manager", None)
        dlg = RoguelikeDraftDialog(
            self.repo,
            self.detail_page.ai_panel.loadout_engine,
            model_manager=mm,
            roster=self.detail_page.ai_panel.roster,
            initial_topic_id=theme_state.topic_id,
            initial_stage_id=first_sid,
            initial_grade=theme_state.grade,
            initial_relic_ids=theme_state.relic_ids,
            initial_ingots=theme_state.ingots,
            initial_squad=init_sq,
            on_apply_to_map=self.detail_page.ai_panel.apply_custom_squad,
            parent=self,
        )
        dlg.exec_()

    def _on_detail_is_state_changed(
        self, topic_id: str, grade: int, relic_ids: list, ingots: int
    ) -> None:
        self.roguelike_hub_page.update_theme_state(
            topic_id,
            grade=grade,
            relic_ids=list(relic_ids),
            ingots=ingots,
        )

    def open_stage_by_query(self, query: str, *, active_learning: bool = False) -> None:
        self._current_stage_id = query
        self._update_step_buttons()
        self.detail_page.ai_panel.set_active_learning_mode(active_learning)
        if (
            not active_learning
            and hasattr(self.detail_page.ai_panel, "sub_tabs")
            and self.detail_page.ai_panel.sub_tabs.currentIndex() == 1
        ):
            self.detail_page.ai_panel.sub_tabs.setCurrentIndex(0)
        self.stack.setCurrentWidget(self.detail_page)
        self.btn_mode_gallery.setVisible(True)
        self.detail_page.load_stage(query, auto_recommend=active_learning)

    def _current_browser_entries(self) -> list[StageListEntry]:
        if self._viewer_mode == "ROGUELIKE":
            return self.roguelike_hub_page.filtered_entries()
        return self.gallery_page.filtered_entries()

    def _current_filtered_index(self) -> int:
        if not self._current_stage_id:
            return -1
        items = self._current_browser_entries()
        for idx, ent in enumerate(items):
            if (
                ent.stage_id == self._current_stage_id
                or ent.code.lower() == self._current_stage_id.lower()
            ):
                return idx
        return -1

    def _update_step_buttons(self) -> None:
        items = self._current_browser_entries()
        idx = self._current_filtered_index()
        self.detail_page.set_step_enabled(idx > 0, 0 <= idx < len(items) - 1)

    def _step_stage(self, delta: int) -> None:
        items = self._current_browser_entries()
        idx = self._current_filtered_index()
        if idx < 0:
            return
        nxt = idx + delta
        if 0 <= nxt < len(items):
            in_al = self.detail_page.ai_panel.is_active_learning_mode()
            if in_al:
                self.open_stage_by_query(items[nxt].stage_id, active_learning=True)
            elif self._viewer_mode == "ROGUELIKE":
                st = self.roguelike_hub_page.active_theme_state()
                if st is not None:
                    self._open_stage_from_roguelike_hub(items[nxt], None, st)
                else:
                    self._open_stage_from_gallery(items[nxt], None)
            else:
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

    from .app_icon import load_app_icon, set_windows_app_id

    set_windows_app_id()
    app = QApplication(args)
    app.setWindowIcon(load_app_icon())
    app.setStyleSheet(GALLERY_STYLESHEET)
    window = MapGalleryWindow(initial_stage=stage_arg)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(launch_map_viewer())
