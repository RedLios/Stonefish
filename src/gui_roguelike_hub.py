"""PyQt5 Integrated Strategies (통합전략) Theme Hub Page & Per-Theme Relic Context Picker.

Provides a dedicated Integrated Strategies mode inside the Map Viewer where each
official theme (IS2~IS6) is cleanly isolated with its own:
  - Stage catalog & floor/kind (Normal / Emergency / Boss) filters
  - Ascension grade (`N0..max_grade`)
  - Starting squad band, owned collectibles, and ingot count
so theme-specific relic buffs, enemy debuffs, and passives never bleed across themes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PyQt5.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.config import MAP_THUMB_CACHE_DIR
from src.gui_map_renderer import render_stage_thumbnail_image
from src.roguelike import (
    RoguelikeRelicAggregate,
    RoguelikeRelicInfo,
    RoguelikeStageInfo,
    RoguelikeTable,
    RoguelikeTopicInfo,
    aggregate_relic_buffs,
)
from src.stage import StageListEntry, StageMapLayout, StageRepository

_SAFE_FILE_RE = re.compile(r"[^a-zA-Z0-9._-]+")

# Accent color palette per theme for visual distinction
_THEME_ACCENTS: dict[str, tuple[str, str, str]] = {
    "rogue_1": ("#991b1b", "#ef4444", "#fecaca"),  # IS2 Phantom (crimson)
    "rogue_2": ("#155e75", "#22d3ee", "#cffafe"),  # IS3 Mizuki (abyssal cyan)
    "rogue_3": ("#1e3a8a", "#60a5fa", "#dbeafe"),  # IS4 Sami (frost blue)
    "rogue_4": ("#581c87", "#c084fc", "#f3e8ff"),  # IS5 Sarkaz (violet)
    "rogue_5": ("#065f46", "#34d399", "#d1fae5"),  # IS6 Sui (jade emerald)
}


@dataclass
class RoguelikeThemeSessionState:
    """Isolated per-theme simulation & browsing state for one Integrated Strategies topic."""

    topic_id: str
    grade: int = 0
    relic_ids: list[str] = field(default_factory=list)
    ingots: int = 0
    floor_filter: int = -1  # -1 = all floors, 1..6 = specific floor
    kind_filter: str = "ALL"  # "ALL" | "NORMAL" | "ELITE" | "BOSS"
    search_text: str = ""

    def compute_relic_aggregate(self, table: RoguelikeTable | None) -> RoguelikeRelicAggregate | None:
        if table is None:
            return None
        return aggregate_relic_buffs(
            table,
            self.topic_id,
            self.relic_ids,
            ingots=self.ingots,
            grade=self.grade,
        )


class RoguelikeRelicPickerDialog(QDialog):
    """Per-theme searchable squad-band & collectible picker scoped strictly to one `topic_id`."""

    def __init__(
        self,
        table: RoguelikeTable,
        state: RoguelikeThemeSessionState,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.table = table
        self.topic_id = state.topic_id
        self.grade = state.grade
        topic = table.get_topic(state.topic_id)
        t_label = f"{topic.short_code} · {topic.name}" if topic is not None else state.topic_id
        self.setWindowTitle(f"소장품 · 시작 분대 설정 — {t_label}")
        self.resize(680, 560)
        self.setStyleSheet(
            "QDialog { background-color: #0f172a; color: #e2e8f0; } "
            "QLabel { color: #e2e8f0; } "
            "QLineEdit, QSpinBox { background-color: #1e293b; color: #f8fafc; "
            "  border: 1px solid #334155; border-radius: 4px; padding: 4px 8px; } "
            "QListWidget { background-color: #0b1220; color: #e2e8f0; border: 1px solid #263244; } "
            "QPushButton { background-color: #1e293b; color: #e2e8f0; border: 1px solid #475569; "
            "  border-radius: 5px; padding: 5px 12px; font-weight: 600; } "
            "QPushButton:hover { background-color: #334155; }"
        )

        self._checked_ids: set[str] = set(state.relic_ids)
        all_relics = table.list_relics(self.topic_id)
        self._relics: list[RoguelikeRelicInfo] = sorted(
            all_relics,
            key=lambda r: (0 if "_band_" in r.relic_id else 1, 0 if r.buffs else 1, r.name),
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        hdr = QLabel(
            f"<b>{t_label}</b> 전용 시작 분대 · 소장품 선택 "
            f"(선택한 소장품은 이 테마의 맵 적 디버프·배치 인원·픽 추천에 독립 적용됩니다)"
        )
        hdr.setWordWrap(True)
        hdr.setStyleSheet("color: #e9d5ff;")
        root.addWidget(hdr)

        top = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("분대·소장품 이름 또는 효과 검색 (예: 원거리, 예봉, 공격력, 공격 속도)...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._filter_list)
        top.addWidget(self.search_input, stretch=1)

        top.addWidget(QLabel("보유 각뿔:"))
        self.ingots_spin = QSpinBox()
        self.ingots_spin.setRange(0, 300)
        self.ingots_spin.setValue(max(0, int(state.ingots)))
        self.ingots_spin.valueChanged.connect(self._refresh_summary)
        top.addWidget(self.ingots_spin)

        btn_clear = QPushButton("전체 해제")
        btn_clear.clicked.connect(self._on_clear_all)
        top.addWidget(btn_clear)
        root.addLayout(top)

        self.relic_list = QListWidget()
        self.relic_list.itemChanged.connect(self._on_item_changed)
        root.addWidget(self.relic_list, stretch=1)

        self.summary_lbl = QLabel("")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setStyleSheet(
            "background-color: #151c27; border: 1px solid #263244; border-radius: 5px; "
            "padding: 8px; color: #cbd5e1; font-size: 12px;"
        )
        root.addWidget(self.summary_lbl)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btn_cancel = QPushButton("취소")
        btn_cancel.clicked.connect(self.reject)
        btns.addWidget(btn_cancel)
        btn_ok = QPushButton("적용")
        btn_ok.setStyleSheet(
            "QPushButton { background-color: #7e22ce; color: #faf5ff; border: 1px solid #c084fc; "
            "border-radius: 5px; padding: 5px 16px; font-weight: 700; } "
            "QPushButton:hover { background-color: #9333ea; }"
        )
        btn_ok.clicked.connect(self.accept)
        btns.addWidget(btn_ok)
        root.addLayout(btns)

        self._filter_list("")
        self._refresh_summary()

    def _filter_list(self, text: str) -> None:
        q = (text or "").strip().lower()
        self.relic_list.blockSignals(True)
        self.relic_list.clear()
        for r in self._relics:
            tag = "[분대]" if "_band_" in r.relic_id else "[소장품]"
            hay = f"{r.name} {r.usage} {r.relic_id}".lower()
            if q and q not in hay:
                continue
            usage_short = (r.usage[:64] + "…") if len(r.usage) > 66 else r.usage
            item = QListWidgetItem(f"{tag} {r.name} — {usage_short}" if usage_short else f"{tag} {r.name}")
            item.setData(Qt.UserRole, r.relic_id)
            item.setToolTip(f"{r.name} ({r.relic_id})\n{r.usage}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if r.relic_id in self._checked_ids else Qt.Unchecked)
            self.relic_list.addItem(item)
        self.relic_list.blockSignals(False)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        rid = str(item.data(Qt.UserRole) or "")
        if not rid:
            return
        if item.checkState() == Qt.Checked:
            self._checked_ids.add(rid)
        else:
            self._checked_ids.discard(rid)
        self._refresh_summary()

    def _on_clear_all(self) -> None:
        self._checked_ids.clear()
        self._filter_list(self.search_input.text())
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        agg = aggregate_relic_buffs(
            self.table,
            self.topic_id,
            sorted(self._checked_ids),
            ingots=self.ingots_spin.value(),
            grade=self.grade,
        )
        if not agg.relic_ids:
            self.summary_lbl.setText(
                f"선택된 소장품/분대 없음 · 승천 N{self.grade} 기준 6★ 모집 희망 {agg.effective_recruit_hope(6, 'SNIPER')}"
            )
            return
        eff = " | ".join(agg.summary_lines) if agg.summary_lines else "전투 수치 변화 없음 (특수 유틸)"
        names = ", ".join(agg.relic_names[:5]) + (
            f" 외 {len(agg.relic_names) - 5}개" if len(agg.relic_names) > 5 else ""
        )
        self.summary_lbl.setText(f"선택({len(agg.relic_ids)}): {names}\n효과: {eff}")

    def selected_relic_ids(self) -> list[str]:
        return sorted(self._checked_ids)

    def selected_ingots(self) -> int:
        return int(self.ingots_spin.value())


class _HubLayoutSignals(QObject):
    ready = pyqtSignal(int, str, object, object, str)


class _HubLayoutTask(QRunnable):
    """Background 3D thumbnail loader sharing `MAP_THUMB_CACHE_DIR` with the standard gallery."""

    def __init__(
        self,
        repo: StageRepository,
        entry: StageListEntry,
        page_seq: int,
        is_stale: Callable[[], bool],
        signals: _HubLayoutSignals,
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
        safe = _SAFE_FILE_RE.sub("_", self.entry.stage_id.strip())
        tpath = self.thumb_dir / f"{safe}_v2.png"
        if tpath.exists():
            qimg = QImage(str(tpath))
            if not qimg.isNull():
                if not self.is_stale():
                    cached_lay = self.repo._layout_cache.get(self.entry.stage_id)
                    meta = (
                        f"{cached_lay.cols}×{cached_lay.rows} · 근 {cached_lay.melee_tiles} / 원 {cached_lay.ranged_tiles}"
                        if cached_lay is not None
                        else ""
                    )
                    try:
                        self.signals.ready.emit(self.page_seq, self.entry.stage_id, qimg, cached_lay, meta)
                    except RuntimeError:
                        pass
                return
        try:
            layout = self.repo.load_stage_layout(
                self.entry.stage_id,
                level_id=self.entry.level_id,
                code=self.entry.code,
                name=self.entry.name,
            )
            if layout is not None and layout.tile_grid:
                qimg = render_stage_thumbnail_image(
                    layout,
                    width=_RoguelikeStageCard.THUMB_W,
                    height=_RoguelikeStageCard.THUMB_H,
                )
                meta = f"{layout.cols}×{layout.rows} · 근 {layout.melee_tiles} / 원 {layout.ranged_tiles}"
            else:
                qimg = None
                meta = ""
        except Exception:
            layout = None
            qimg = None
            meta = ""
        if qimg is not None and not qimg.isNull():
            try:
                self.thumb_dir.mkdir(parents=True, exist_ok=True)
                qimg.save(str(tpath), "PNG")
            except Exception:
                pass
        if not self.is_stale():
            try:
                self.signals.ready.emit(self.page_seq, self.entry.stage_id, qimg, layout, meta)
            except RuntimeError:
                pass


class _RoguelikeStageCard(QFrame):
    """Clickable IS stage card with Normal / Emergency / Boss badge styling."""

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
        rl_info: RoguelikeStageInfo | None,
        *,
        pixmap: QPixmap | None = None,
        layout: StageMapLayout | None = None,
        meta_text: str = "",
    ) -> None:
        self.entry = entry
        self.cached_layout = layout
        self.code_lbl.setText(entry.code)
        if rl_info is not None and rl_info.is_boss:
            self.code_lbl.setStyleSheet(
                "background-color: #991b1b; color: #fee2e2; border-radius: 4px; "
                "padding: 1px 6px; font-weight: 700; font-size: 12px;"
            )
        elif rl_info is not None and rl_info.is_elite:
            self.code_lbl.setStyleSheet(
                "background-color: #6b21a8; color: #f3e8ff; border-radius: 4px; "
                "padding: 1px 6px; font-weight: 700; font-size: 12px;"
            )
        else:
            self.code_lbl.setStyleSheet(
                "background-color: #1e3a8a; color: #dbeafe; border-radius: 4px; "
                "padding: 1px 6px; font-weight: 700; font-size: 12px;"
            )

        self.name_lbl.setText(entry.name or entry.stage_id)
        self.name_lbl.setToolTip(f"{entry.code} {entry.name} [{entry.stage_id}]")
        floor_tag = f"{rl_info.floor}층" if (rl_info is not None and rl_info.floor > 0) else ""
        kind_tag = (
            "보스전"
            if (rl_info is not None and rl_info.is_boss)
            else ("긴급작전" if (rl_info is not None and rl_info.is_elite) else "일반작전")
        )
        default_sub = " · ".join(p for p in (floor_tag, kind_tag, entry.stage_id) if p)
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


class RoguelikeHubPage(QWidget):
    """Dedicated Integrated Strategies Mode page with per-theme selection & isolated simulation context."""

    stage_selected = pyqtSignal(object, object, object)  # StageListEntry, StageMapLayout | None, RoguelikeThemeSessionState
    copilot_requested = pyqtSignal(object)  # RoguelikeThemeSessionState

    def __init__(self, repo: StageRepository, parent: QWidget | None = None):
        super().__init__(parent)
        self.repo = repo
        self._rl_table: RoguelikeTable | None = repo.get_roguelike_table()
        self._topics: list[RoguelikeTopicInfo] = self._rl_table.topics() if self._rl_table is not None else []
        self._theme_states: dict[str, RoguelikeThemeSessionState] = {
            t.topic_id: RoguelikeThemeSessionState(topic_id=t.topic_id) for t in self._topics
        }
        self._active_topic_id: str = self._topics[-1].topic_id if self._topics else ""

        self._entries_by_topic: dict[str, list[tuple[StageListEntry, RoguelikeStageInfo | None, str]]] = {}
        self._filtered_entries: list[StageListEntry] = []
        self._page = 0
        self._page_seq = 0
        self._card_pool: list[_RoguelikeStageCard] = []
        self._cards: list[_RoguelikeStageCard] = []
        self._card_by_id: dict[str, _RoguelikeStageCard] = {}
        self._pixmap_cache: dict[str, QPixmap] = {}
        self._meta_cache: dict[str, str] = {}
        self._current_cols = 4

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(10)
        self._layout_signals = _HubLayoutSignals(self)
        self._layout_signals.ready.connect(self._on_layout_ready)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(150)
        self._search_timer.timeout.connect(self._on_filter_changed)

        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(80)
        self._resize_timer.timeout.connect(self._relayout_cards)

        self._theme_buttons: dict[str, QPushButton] = {}
        self._theme_btn_group = QButtonGroup(self)
        self._theme_btn_group.setExclusive(True)

        self._build_ui()
        if self._active_topic_id:
            self.select_theme(self._active_topic_id)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # 1) Theme Selector Cards Bar (IS2 ~ IS6)
        theme_frame = QFrame()
        theme_frame.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        tv = QVBoxLayout(theme_frame)
        tv.setContentsMargins(10, 8, 10, 8)
        tv.setSpacing(6)

        hdr_row = QHBoxLayout()
        hdr_lbl = QLabel("통합전략 테마 선택 (테마별 승천·분대·소장품·패시브 컨텍스트 독립 유지)")
        hdr_lbl.setStyleSheet("color: #e9d5ff; font-weight: 700; font-size: 13px; border: none;")
        hdr_row.addWidget(hdr_lbl)
        hdr_row.addStretch(1)
        tv.addLayout(hdr_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        for topic in self._topics:
            bg, border, fg = _THEME_ACCENTS.get(topic.topic_id, ("#334155", "#94a3b8", "#f8fafc"))
            btn = QPushButton(
                f"{topic.short_code} · {topic.name}\n"
                f"스테이지 {topic.stage_count} · 소장품 {topic.relic_count} · N0~N{topic.max_grade}"
            )
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(52)
            btn.setStyleSheet(
                f"QPushButton {{ background-color: #0f172a; color: #cbd5e1; border: 1px solid #334155; "
                f"border-radius: 6px; padding: 6px 10px; text-align: left; font-size: 11px; font-weight: 600; }} "
                f"QPushButton:hover {{ border-color: {border}; background-color: #1e293b; }} "
                f"QPushButton:checked {{ background-color: {bg}; color: {fg}; border: 2px solid {border}; font-weight: 700; }}"
            )
            btn.clicked.connect(lambda _chk, tid=topic.topic_id: self.select_theme(tid))
            self._theme_btn_group.addButton(btn)
            self._theme_buttons[topic.topic_id] = btn
            btn_row.addWidget(btn, stretch=1)
        tv.addLayout(btn_row)
        root.addWidget(theme_frame)

        # 2) Selected Theme Simulation Context Bar (Ascension + Per-Theme Relics + Draft Copilot)
        ctx_frame = QFrame()
        ctx_frame.setStyleSheet(
            "QFrame { background-color: #1b1530; border: 1px solid #4c1d95; border-radius: 6px; }"
        )
        ch = QHBoxLayout(ctx_frame)
        ch.setContentsMargins(10, 7, 10, 7)
        ch.setSpacing(8)

        self.theme_banner_lbl = QLabel("테마를 선택해주세요")
        self.theme_banner_lbl.setStyleSheet("color: #f3e8ff; font-weight: 700; font-size: 13px; border: none;")
        ch.addWidget(self.theme_banner_lbl)

        ch.addWidget(QLabel("승천:"))
        self.grade_combo = QComboBox()
        self.grade_combo.setStyleSheet(
            "QComboBox { background-color: #2e1065; color: #e9d5ff; border: 1px solid #a855f7; "
            "border-radius: 4px; padding: 3px 8px; font-weight: 700; }"
        )
        self.grade_combo.currentIndexChanged.connect(self._on_grade_changed)
        ch.addWidget(self.grade_combo)

        self.btn_relics = QPushButton("소장품 · 분대 설정 (0)")
        self.btn_relics.setStyleSheet(
            "QPushButton { background-color: #3b0764; color: #f3e8ff; border: 1px solid #a855f7; "
            "border-radius: 5px; padding: 4px 10px; font-weight: 700; } "
            "QPushButton:hover { background-color: #581c87; }"
        )
        self.btn_relics.clicked.connect(self.open_relic_picker)
        ch.addWidget(self.btn_relics)

        self.relic_badge_lbl = QLabel("선택된 소장품 없음")
        self.relic_badge_lbl.setStyleSheet("color: #d8b4fe; font-size: 11px; border: none;")
        ch.addWidget(self.relic_badge_lbl, stretch=1)

        self.btn_open_copilot = QPushButton("🎲 이 테마 픽 코파일럿")
        self.btn_open_copilot.setStyleSheet(
            "QPushButton { background-color: #7e22ce; color: #faf5ff; border: 1px solid #c084fc; "
            "border-radius: 5px; padding: 5px 12px; font-weight: 700; } "
            "QPushButton:hover { background-color: #9333ea; }"
        )
        self.btn_open_copilot.clicked.connect(self._on_copilot_clicked)
        ch.addWidget(self.btn_open_copilot)
        root.addWidget(ctx_frame)

        # 3) Theme-Scoped Stage Filter Bar
        filter_bar = QFrame()
        filter_bar.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        fb = QHBoxLayout(filter_bar)
        fb.setContentsMargins(10, 7, 10, 7)
        fb.setSpacing(8)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("이 테마 내 스테이지 코드·이름 검색 (예: 1-1, 긴급, 보스, 나쁜 이웃)")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._on_search_changed)
        self.search_input.returnPressed.connect(self._on_filter_changed)
        fb.addWidget(self.search_input, stretch=2)

        self.floor_combo = QComboBox()
        self.floor_combo.addItem("전체 층", -1)
        self.floor_combo.currentIndexChanged.connect(self._on_filter_changed)
        fb.addWidget(self.floor_combo)

        self.kind_combo = QComboBox()
        self.kind_combo.addItem("전체 유형", "ALL")
        self.kind_combo.addItem("일반 작전", "NORMAL")
        self.kind_combo.addItem("긴급 작전", "ELITE")
        self.kind_combo.addItem("보스전", "BOSS")
        self.kind_combo.currentIndexChanged.connect(self._on_filter_changed)
        fb.addWidget(self.kind_combo)

        self.page_size_combo = QComboBox()
        for sz in (24, 36, 60):
            self.page_size_combo.addItem(f"{sz}개씩 보기", sz)
        self.page_size_combo.setCurrentIndex(1)
        self.page_size_combo.currentIndexChanged.connect(self._on_filter_changed)
        fb.addWidget(self.page_size_combo)
        root.addWidget(filter_bar)

        # 4) Scrollable Stage Cards Grid
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid_layout = QGridLayout(self.grid_host)
        self.grid_layout.setContentsMargins(4, 4, 4, 12)
        self.grid_layout.setHorizontalSpacing(12)
        self.grid_layout.setVerticalSpacing(12)
        self.grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.empty_lbl = QLabel("선택한 테마·조건과 일치하는 스테이지가 없습니다.")
        self.empty_lbl.setStyleSheet("color: #64748b; font-size: 14px; padding: 40px;")
        self.empty_lbl.hide()
        self.grid_layout.addWidget(self.empty_lbl, 0, 0)
        self.scroll.setWidget(self.grid_host)
        root.addWidget(self.scroll, stretch=1)

        # 5) Pagination Bar
        pag_bar = QFrame()
        pag_bar.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        pb = QHBoxLayout(pag_bar)
        pb.setContentsMargins(10, 6, 10, 6)
        pb.setSpacing(8)

        self.count_label = QLabel("통합전략 스테이지 로딩 중...")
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

    # ------------------------------------------------------------------ Data & Theme State
    def set_entries(self, all_entries: list[StageListEntry]) -> None:
        """Index all `ROGUELIKE` entries partitioned strictly by `topic_id`."""
        self._entries_by_topic.clear()
        for e in all_entries:
            if e.stage_type != "ROGUELIKE":
                continue
            rl_info = self.repo.get_roguelike_stage_info(e.stage_id)
            tid = rl_info.topic_id if rl_info is not None else e.zone_id.replace("roguelike_", "")
            blob = f"{e.code} {e.name} {e.stage_id}".lower()
            self._entries_by_topic.setdefault(tid, []).append((e, rl_info, blob))
        if self._active_topic_id:
            self._rebuild_floor_combo()
            self._apply_filter(reset_page=True)

    def active_topic_id(self) -> str:
        return self._active_topic_id

    def active_theme_state(self) -> RoguelikeThemeSessionState | None:
        return self._theme_states.get(self._active_topic_id)

    def get_theme_state(self, topic_id: str) -> RoguelikeThemeSessionState | None:
        return self._theme_states.get(topic_id)

    def update_theme_state(
        self,
        topic_id: str,
        *,
        grade: int | None = None,
        relic_ids: list[str] | None = None,
        ingots: int | None = None,
    ) -> None:
        st = self._theme_states.get(topic_id)
        if st is None:
            return
        if grade is not None:
            st.grade = max(0, int(grade))
        if relic_ids is not None:
            st.relic_ids = list(relic_ids)
        if ingots is not None:
            st.ingots = max(0, int(ingots))
        if topic_id == self._active_topic_id:
            self._sync_context_bar()

    def filtered_entries(self) -> list[StageListEntry]:
        return self._filtered_entries

    def select_theme(self, topic_id: str) -> None:
        if topic_id not in self._theme_states:
            return
        self._active_topic_id = topic_id
        btn = self._theme_buttons.get(topic_id)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

        st = self._theme_states[topic_id]
        self._sync_context_bar()
        self._rebuild_floor_combo()

        # Restore this theme's isolated filter UI state
        self.search_input.blockSignals(True)
        self.search_input.setText(st.search_text)
        self.search_input.blockSignals(False)

        self.floor_combo.blockSignals(True)
        f_idx = self.floor_combo.findData(st.floor_filter)
        self.floor_combo.setCurrentIndex(f_idx if f_idx >= 0 else 0)
        self.floor_combo.blockSignals(False)

        self.kind_combo.blockSignals(True)
        k_idx = self.kind_combo.findData(st.kind_filter)
        self.kind_combo.setCurrentIndex(k_idx if k_idx >= 0 else 0)
        self.kind_combo.blockSignals(False)

        self._apply_filter(reset_page=True)

    def _sync_context_bar(self) -> None:
        st = self.active_theme_state()
        if st is None:
            return
        topic = self._rl_table.get_topic(st.topic_id) if self._rl_table is not None else None
        if topic is not None:
            self.theme_banner_lbl.setText(f"{topic.short_code} · {topic.name}")
            max_g = topic.max_grade
        else:
            self.theme_banner_lbl.setText(st.topic_id)
            max_g = 15

        st.grade = min(st.grade, max_g)
        self.grade_combo.blockSignals(True)
        self.grade_combo.clear()
        for g in range(max_g + 1):
            self.grade_combo.addItem(f"N{g}", g)
        self.grade_combo.setCurrentIndex(st.grade)
        self.grade_combo.blockSignals(False)

        self.btn_relics.setText(f"소장품 · 분대 설정 ({len(st.relic_ids)})")
        agg = st.compute_relic_aggregate(self._rl_table)
        if agg is None or not agg.relic_ids:
            self.relic_badge_lbl.setText(
                f"선택된 소장품 없음 · 승천 N{st.grade} 적용 대기"
            )
        else:
            eff = " | ".join(agg.summary_lines) if agg.summary_lines else "특수 유틸"
            ing_txt = f" · 각뿔 {st.ingots}" if st.ingots > 0 else ""
            self.relic_badge_lbl.setText(f"{', '.join(agg.relic_names[:3])}{ing_txt}  [{eff}]")

    def _on_grade_changed(self, _idx: int) -> None:
        st = self.active_theme_state()
        if st is None:
            return
        st.grade = int(self.grade_combo.currentData() or 0)
        self._sync_context_bar()

    def open_relic_picker(self) -> bool:
        st = self.active_theme_state()
        if st is None or self._rl_table is None:
            return False
        dlg = RoguelikeRelicPickerDialog(self._rl_table, st, parent=self)
        if dlg.exec_() == QDialog.Accepted:
            st.relic_ids = dlg.selected_relic_ids()
            st.ingots = dlg.selected_ingots()
            self._sync_context_bar()
            return True
        return False

    def _on_copilot_clicked(self) -> None:
        st = self.active_theme_state()
        if st is not None:
            self.copilot_requested.emit(st)

    def _rebuild_floor_combo(self) -> None:
        items = self._entries_by_topic.get(self._active_topic_id, [])
        floors = sorted({info.floor for _, info, _ in items if info is not None and info.floor > 0})
        self.floor_combo.blockSignals(True)
        self.floor_combo.clear()
        self.floor_combo.addItem("전체 층", -1)
        for fl in floors:
            self.floor_combo.addItem(f"{fl}층", fl)
        self.floor_combo.blockSignals(False)

    # ------------------------------------------------------------------ Filtering & Pagination
    def _on_search_changed(self) -> None:
        self._search_timer.start()

    def _on_filter_changed(self) -> None:
        self._search_timer.stop()
        st = self.active_theme_state()
        if st is not None:
            st.search_text = self.search_input.text()
            st.floor_filter = int(self.floor_combo.currentData() if self.floor_combo.currentData() is not None else -1)
            st.kind_filter = str(self.kind_combo.currentData() or "ALL")
        self._apply_filter(reset_page=True)

    def _page_size(self) -> int:
        return int(self.page_size_combo.currentData() or 36)

    def _total_pages(self) -> int:
        if not self._filtered_entries:
            return 1
        return max(1, math.ceil(len(self._filtered_entries) / self._page_size()))

    def _apply_filter(self, *, reset_page: bool = True) -> None:
        items = self._entries_by_topic.get(self._active_topic_id, [])
        q = self.search_input.text().strip().lower()
        fl = int(self.floor_combo.currentData() if self.floor_combo.currentData() is not None else -1)
        kind = str(self.kind_combo.currentData() or "ALL")

        out: list[StageListEntry] = []
        for ent, info, blob in items:
            if fl >= 0 and (info is None or info.floor != fl):
                continue
            if kind == "BOSS" and (info is None or not info.is_boss):
                continue
            if kind == "ELITE" and (info is None or not info.is_elite or info.is_boss):
                continue
            if kind == "NORMAL" and info is not None and (info.is_elite or info.is_boss):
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
        card_step = _RoguelikeStageCard.THUMB_W + 28
        return max(2, min(7, vp_w // card_step))

    def _ensure_card_pool(self, needed: int) -> None:
        while len(self._card_pool) < needed:
            card = _RoguelikeStageCard()
            card.clicked.connect(self._on_card_clicked)
            card.hide()
            self._card_pool.append(card)

    def _on_card_clicked(self, entry: StageListEntry, layout: StageMapLayout | None) -> None:
        st = self.active_theme_state()
        if st is not None:
            self.stage_selected.emit(entry, layout, st)

    def _render_current_page(self) -> None:
        self._page_seq += 1
        seq = self._page_seq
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
                self.count_label.setText("조건에 맞는 통합전략 스테이지가 없습니다.")
                self.empty_lbl.show()
                return

            self.empty_lbl.hide()
            topic = self._rl_table.get_topic(self._active_topic_id) if self._rl_table is not None else None
            t_tag = f"{topic.short_code} " if topic is not None else ""
            self.count_label.setText(
                f"{t_tag}표시 중: {start + 1}~{start + len(page_items)} / 총 {total:,}개 "
                "(클릭하여 현재 테마 승천·소장품 컨텍스트로 맵 열기)"
            )

            self._ensure_card_pool(len(page_items))
            cols = self._compute_columns()
            self._current_cols = cols
            is_stale = lambda s=seq: self._page_seq != s  # noqa: E731

            for idx, ent in enumerate(page_items):
                card = self._card_pool[idx]
                rl_info = self.repo.get_roguelike_stage_info(ent.stage_id)
                cached_pix = self._pixmap_cache.get(ent.stage_id)
                cached_lay = self.repo._layout_cache.get(ent.stage_id)
                cached_meta = self._meta_cache.get(ent.stage_id, "")
                card.bind_entry(
                    ent,
                    rl_info,
                    pixmap=cached_pix,
                    layout=cached_lay,
                    meta_text=cached_meta,
                )
                self._cards.append(card)
                self._card_by_id[ent.stage_id] = card
                self.grid_layout.addWidget(card, idx // cols, idx % cols)
                card.show()

                if cached_pix is None:
                    task = _HubLayoutTask(
                        self.repo,
                        ent,
                        seq,
                        is_stale,
                        self._layout_signals,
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
