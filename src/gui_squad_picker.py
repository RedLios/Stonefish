"""Arknights-style Operator Icon Grid Squad Picker Popup.

Allows selecting up to `max_squad_size` operators visually via local-cached
in-game avatar icons (`data/avatars/{char_id}.png` with text fallback),
instant Korean/chosung/English search, profession filtering, quick per-operator
skill switching, and one-click confirmation.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

from PyQt5.QtCore import QRect, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from src.gui_search import extract_chosung, is_chosung_query
from src.loadout import OperatorLoadout
from src.unit_icons import UnitIconCache, get_default_unit_icon_cache

PROF_FILTER_ITEMS: tuple[tuple[str, str], ...] = (
    ("ALL", "전체"),
    ("PIONEER", "뱅가드"),
    ("WARRIOR", "가드"),
    ("TANK", "디펜더"),
    ("SNIPER", "스나이퍼"),
    ("CASTER", "캐스터"),
    ("MEDIC", "메딕"),
    ("SUPPORT", "서포터"),
    ("SPECIAL", "스페셜"),
)

PROF_SHORT_KR: dict[str, str] = {
    "PIONEER": "뱅가드",
    "WARRIOR": "가드",
    "TANK": "디펜더",
    "SNIPER": "스나이퍼",
    "CASTER": "캐스터",
    "MEDIC": "메딕",
    "SUPPORT": "서포터",
    "SPECIAL": "스페셜",
}

RARITY_ACCENT: dict[int, str] = {
    6: "#f97316",
    5: "#fbbf24",
    4: "#a78bfa",
    3: "#38bdf8",
    2: "#94a3b8",
    1: "#64748b",
}

ROLE_CHAR_ID = Qt.UserRole + 1
ROLE_NAME = Qt.UserRole + 2
ROLE_RARITY = Qt.UserRole + 3
ROLE_PROF = Qt.UserRole + 4
ROLE_COST = Qt.UserRole + 5

CARD_W = 88
CARD_H = 104
AVATAR_SIZE = 64


class _AvatarPixmapCache:
    """Lightweight UI-thread cache scaling `UnitIconCache` PNGs for the icon grid."""

    def __init__(self, disk_cache: UnitIconCache):
        self.disk_cache = disk_cache
        self._pix_cache: dict[tuple[str, int], QPixmap | None] = {}

    def get(self, char_id: str, size: int = AVATAR_SIZE) -> QPixmap | None:
        key = (char_id, size)
        if key in self._pix_cache:
            return self._pix_cache[key]
        path: Path | None = self.disk_cache.get_cached_path(
            char_id, "ally", fetch_if_missing=True
        )
        if path is None:
            return None
        raw = QPixmap(str(path))
        if raw.isNull():
            self._pix_cache[key] = None
            return None
        scaled = raw.scaled(
            size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
        )
        if scaled.width() != size or scaled.height() != size:
            x0 = max(0, (scaled.width() - size) // 2)
            y0 = max(0, (scaled.height() - size) // 2)
            scaled = scaled.copy(x0, y0, size, size)
        self._pix_cache[key] = scaled
        return scaled

    def invalidate(self, char_id: str) -> None:
        stale = [k for k in self._pix_cache if k[0] == char_id]
        for k in stale:
            self._pix_cache.pop(k, None)


class _OperatorIconDelegate(QStyledItemDelegate):
    """Paints each operator tile as a crisp portrait icon card with selection badges."""

    def __init__(self, dialog: "SquadPickerDialog", parent: QWidget | None = None):
        super().__init__(parent)
        self._dialog = dialog

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(CARD_W, CARD_H)

    def paint(self, painter: QPainter, option, index) -> None:  # noqa: N802
        char_id = str(index.data(ROLE_CHAR_ID) or "")
        name = str(index.data(ROLE_NAME) or char_id)
        rarity = int(index.data(ROLE_RARITY) or 3)
        prof = str(index.data(ROLE_PROF) or "")
        cost = int(index.data(ROLE_COST) or 0)

        sel_order = self._dialog.selection_order_of(char_id)
        is_selected = sel_order > 0
        is_full = self._dialog.is_squad_full()
        is_hover = bool(option.state & QStyle.State_MouseOver)

        rect = QRectF(option.rect).adjusted(3.0, 3.0, -3.0, -3.0)
        accent = QColor(RARITY_ACCENT.get(rarity, "#64748b"))

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        if not is_selected and is_full:
            painter.setOpacity(0.46)

        # Card background & border
        if is_selected:
            bg = QColor("#172940")
            border_pen = QPen(QColor("#38bdf8"), 2.2)
        elif is_hover:
            bg = QColor("#1e293b")
            border_pen = QPen(QColor("#64748b"), 1.4)
        else:
            bg = QColor("#151c27")
            border_pen = QPen(QColor("#263244"), 1.0)

        painter.setBrush(bg)
        painter.setPen(border_pen)
        painter.drawRoundedRect(rect, 7.0, 7.0)

        # Portrait area
        av_x = rect.center().x() - AVATAR_SIZE / 2.0
        av_y = rect.top() + 7.0
        av_rect = QRectF(av_x, av_y, AVATAR_SIZE, AVATAR_SIZE)

        pix = self._dialog._avatar_cache.get(char_id, AVATAR_SIZE)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(av_rect, 6.0, 6.0)
        painter.save()
        painter.setClipPath(clip_path)
        if pix is not None and not pix.isNull():
            painter.drawPixmap(av_rect.toRect(), pix)
        else:
            # Crisp text fallback if icon is missing or still downloading
            painter.fillRect(av_rect, QColor("#1e293b"))
            f_fb = QFont("Malgun Gothic", 11, QFont.Bold)
            painter.setFont(f_fb)
            painter.setPen(QColor("#e2e8f0"))
            short_txt = name.replace(" ", "")[:3]
            painter.drawText(av_rect, Qt.AlignCenter, short_txt)

        # Subtle rarity accent strip along bottom of portrait
        strip_rect = QRectF(av_rect.left(), av_rect.bottom() - 3.5, av_rect.width(), 3.5)
        painter.fillRect(strip_rect, accent)
        painter.restore()

        # Portrait frame border
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#38bdf8") if is_selected else QColor(51, 65, 85, 190), 1.1))
        painter.drawRoundedRect(av_rect, 6.0, 6.0)

        # Top-left badge: skill tag when selected, else rarity/DP badge
        if is_selected:
            sk_tag = self._dialog.selected_skill_tag(char_id)
            pill = QRectF(av_rect.left() + 2.0, av_rect.top() + 2.0, 26.0, 15.0)
            painter.setBrush(QColor(15, 23, 42, 225))
            painter.setPen(QPen(QColor("#38bdf8"), 1.0))
            painter.drawRoundedRect(pill, 4.0, 4.0)
            painter.setFont(QFont("Malgun Gothic", 7, QFont.Bold))
            painter.setPen(QColor("#e0f2fe"))
            painter.drawText(pill, Qt.AlignCenter, sk_tag)
        else:
            badge_txt = f"{rarity}★"
            pill = QRectF(av_rect.left() + 2.0, av_rect.top() + 2.0, 22.0, 14.0)
            painter.setBrush(QColor(15, 23, 42, 200))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(pill, 3.0, 3.0)
            painter.setFont(QFont("Malgun Gothic", 7, QFont.Bold))
            painter.setPen(accent)
            painter.drawText(pill, Qt.AlignCenter, badge_txt)

            # Bottom-right DP chip on portrait
            dp_pill = QRectF(av_rect.right() - 20.0, av_rect.bottom() - 17.0, 18.0, 13.0)
            painter.setBrush(QColor(15, 23, 42, 200))
            painter.drawRoundedRect(dp_pill, 3.0, 3.0)
            painter.setPen(QColor("#fbbf24"))
            painter.drawText(dp_pill, Qt.AlignCenter, str(cost))

        # Top-right circular selection order badge (1..13)
        if is_selected:
            badge_r = 10.0
            cx = rect.right() - badge_r - 3.0
            cy = rect.top() + badge_r + 3.0
            painter.setBrush(QColor("#0ea5e9"))
            painter.setPen(QPen(QColor("#f8fafc"), 1.4))
            painter.drawEllipse(QRectF(cx - badge_r, cy - badge_r, badge_r * 2, badge_r * 2))
            painter.setFont(QFont("Malgun Gothic", 8, QFont.Bold))
            painter.setPen(QColor("#ffffff"))
            painter.drawText(
                QRectF(cx - badge_r, cy - badge_r, badge_r * 2, badge_r * 2),
                Qt.AlignCenter,
                str(sel_order),
            )

        # Operator name centered below portrait
        name_rect = QRect(
            int(rect.left() + 3),
            int(av_rect.bottom() + 2),
            int(rect.width() - 6),
            int(rect.bottom() - av_rect.bottom() - 3),
        )
        f_name = QFont("Malgun Gothic", 8, QFont.Bold)
        painter.setFont(f_name)
        fm = QFontMetrics(f_name)
        elided = fm.elidedText(name, Qt.ElideRight, name_rect.width())
        painter.setPen(QColor("#f8fafc") if is_selected else QColor("#cbd5e1"))
        painter.drawText(name_rect, Qt.AlignHCenter | Qt.AlignVCenter, elided)

        painter.restore()


class SquadPickerDialog(QDialog):
    """Modal icon-grid dialog for building a squad up to `max_squad_size` operators."""

    _icon_ready_signal = pyqtSignal(str, str)

    def __init__(
        self,
        loadouts: Iterable[OperatorLoadout],
        *,
        initial_squad: Iterable[OperatorLoadout] = (),
        max_squad_size: int = 13,
        deploy_limit: int | None = None,
        owned_char_ids: set[str] | None = None,
        default_owned_only: bool = False,
        icon_cache: UnitIconCache | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("편성 오퍼레이터 선택")
        self.resize(860, 640)
        self.setMinimumSize(640, 480)
        self.setStyleSheet(
            "QDialog { background:#0f1621; color:#e2e8f0; }"
            "QLineEdit { background:#151c27; color:#f8fafc; border:1px solid #334155; "
            "border-radius:6px; padding:6px 10px; font-size:12px; }"
            "QLineEdit:focus { border-color:#38bdf8; }"
            "QCheckBox { color:#cbd5e1; font-size:11px; spacing:5px; }"
            "QPushButton { background:#1b2535; color:#e2e8f0; border:1px solid #334155; "
            "border-radius:5px; padding:5px 10px; font-size:11px; font-weight:600; }"
            "QPushButton:hover { background:#243349; border-color:#64748b; }"
            "QPushButton#PrimaryConfirmBtn { background:#0284c7; color:#ffffff; "
            "border:1px solid #38bdf8; font-weight:700; padding:6px 16px; font-size:12px; }"
            "QPushButton#PrimaryConfirmBtn:hover { background:#0369a1; }"
        )

        self.max_squad_size = max(1, int(max_squad_size))
        self.deploy_limit = deploy_limit
        self._owned_char_ids: set[str] = set(owned_char_ids or ())
        self._active_prof: str = "ALL"

        disk_cache = icon_cache if icon_cache is not None else get_default_unit_icon_cache()
        self._avatar_cache = _AvatarPixmapCache(disk_cache)
        self._icon_ready_signal.connect(self._on_icon_ready)
        self._icon_cb = self._emit_icon_ready_from_worker
        disk_cache.add_listener(self._icon_cb)

        # Group all available skill loadouts by char_id
        by_char: dict[str, list[OperatorLoadout]] = defaultdict(list)
        for lo in loadouts:
            by_char[lo.operator.char_id].append(lo)

        self._loadouts_by_char: dict[str, list[OperatorLoadout]] = {}
        self._default_loadout_by_char: dict[str, OperatorLoadout] = {}
        for cid, los in by_char.items():
            los_sorted = sorted(los, key=lambda x: x.skill_slot)
            self._loadouts_by_char[cid] = los_sorted
            # Default to highest skill slot (S3 for 6*, S2 for 5*/4*, etc.)
            self._default_loadout_by_char[cid] = los_sorted[-1]

        # Build sorted operator catalog: highest rarity -> lowest cost -> name
        self._catalog: list[tuple[str, str, str, str, str, int, int]] = []
        for cid, lo in self._default_loadout_by_char.items():
            op = lo.operator
            self._catalog.append(
                (
                    cid,
                    op.name,
                    op.name.lower(),
                    extract_chosung(op.name),
                    (op.appellation or "").lower(),
                    int(op.rarity),
                    int(op.cost),
                )
            )
        self._catalog.sort(key=lambda x: (-x[5], x[6], x[1]))

        # Ordered selection state: list of char_ids + chosen loadout per char_id
        self._selected_order: list[str] = []
        self._chosen_loadout: dict[str, OperatorLoadout] = {}
        for lo in initial_squad:
            cid = lo.operator.char_id
            if cid in self._loadouts_by_char and cid not in self._chosen_loadout:
                if len(self._selected_order) < self.max_squad_size:
                    self._selected_order.append(cid)
                    self._chosen_loadout[cid] = lo

        self._item_by_char: dict[str, QListWidgetItem] = {}
        self._prof_buttons: dict[str, QPushButton] = {}
        self._build_ui(default_owned_only=bool(default_owned_only and self._owned_char_ids))
        self._populate_grid()
        self._apply_filters()
        self._refresh_selection_ui()
        self.search_input.setFocus()

    def _emit_icon_ready_from_worker(self, icon_id: str, kind: str) -> None:
        if kind != "ally":
            return
        try:
            self._icon_ready_signal.emit(icon_id, kind)
        except RuntimeError:
            pass

    def _on_icon_ready(self, icon_id: str, _kind: str) -> None:
        self._avatar_cache.invalidate(icon_id)
        if icon_id in self._item_by_char:
            self.grid_list.viewport().update()
            if icon_id in self._chosen_loadout:
                self._rebuild_selected_strip()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._avatar_cache.disk_cache.remove_listener(self._icon_cb)
        super().closeEvent(event)

    def _build_ui(self, *, default_owned_only: bool) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # 1) Header + Search row
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(
            "오퍼레이터 검색 (이름 / 초성 / 영문, 예: ㅅㅂㅇㅅ, 엑시아, surtr)..."
        )
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(lambda _t: self._apply_filters())
        top_row.addWidget(self.search_input, stretch=1)

        self.chk_owned_only = QCheckBox("보유만")
        self.chk_owned_only.setEnabled(bool(self._owned_char_ids))
        self.chk_owned_only.setChecked(default_owned_only)
        self.chk_owned_only.setToolTip("로컬 로스터에 보유 등록된 오퍼레이터만 표시")
        self.chk_owned_only.toggled.connect(lambda _b: self._apply_filters())
        top_row.addWidget(self.chk_owned_only)

        self.chk_selected_only = QCheckBox("선택됨만")
        self.chk_selected_only.setToolTip("현재 선택한 오퍼레이터만 보기")
        self.chk_selected_only.toggled.connect(lambda _b: self._apply_filters())
        top_row.addWidget(self.chk_selected_only)
        root.addLayout(top_row)

        # 2) Profession filter pill bar
        prof_row = QHBoxLayout()
        prof_row.setSpacing(4)
        for prof_code, prof_lbl in PROF_FILTER_ITEMS:
            btn = QPushButton(prof_lbl)
            btn.setCheckable(True)
            btn.setChecked(prof_code == "ALL")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda _b, code=prof_code: self.set_profession_filter(code))
            self._prof_buttons[prof_code] = btn
            prof_row.addWidget(btn)
        prof_row.addStretch(1)
        self.count_match_lbl = QLabel("")
        self.count_match_lbl.setStyleSheet("color:#94a3b8; font-size:11px;")
        prof_row.addWidget(self.count_match_lbl)
        root.addLayout(prof_row)
        self._style_prof_buttons()

        # 3) Selected squad horizontal preview strip (with skill cycle + quick remove)
        strip_frame = QFrame()
        strip_frame.setFixedHeight(54)
        strip_frame.setStyleSheet(
            "QFrame { background:#111824; border:1px solid #263244; border-radius:6px; }"
        )
        sf_lay = QHBoxLayout(strip_frame)
        sf_lay.setContentsMargins(6, 4, 6, 4)
        sf_lay.setSpacing(6)

        self.sel_scroll = QScrollArea()
        self.sel_scroll.setWidgetResizable(True)
        self.sel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.sel_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sel_scroll.setFrameShape(QFrame.NoFrame)
        self.sel_scroll.setStyleSheet("QScrollArea { background:transparent; }")

        self._sel_inner = QWidget()
        self._sel_inner.setStyleSheet("background:transparent;")
        self._sel_row = QHBoxLayout(self._sel_inner)
        self._sel_row.setContentsMargins(0, 0, 0, 0)
        self._sel_row.setSpacing(5)
        self.sel_scroll.setWidget(self._sel_inner)
        sf_lay.addWidget(self.sel_scroll, stretch=1)
        root.addWidget(strip_frame)

        # 4) Main Operator Icon Grid (QListWidget in IconMode + custom delegate)
        self.grid_list = QListWidget()
        self.grid_list.setViewMode(QListView.IconMode)
        self.grid_list.setResizeMode(QListView.Adjust)
        self.grid_list.setMovement(QListView.Static)
        self.grid_list.setWrapping(True)
        self.grid_list.setUniformItemSizes(True)
        self.grid_list.setGridSize(QSize(CARD_W + 4, CARD_H + 4))
        self.grid_list.setSpacing(2)
        self.grid_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.grid_list.setMouseTracking(True)
        self.grid_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.grid_list.setStyleSheet(
            "QListWidget { background:#111824; border:1px solid #263244; border-radius:6px; padding:4px; }"
        )
        self.grid_list.setItemDelegate(_OperatorIconDelegate(self, self.grid_list))
        self.grid_list.itemClicked.connect(self._on_grid_item_clicked)
        root.addWidget(self.grid_list, stretch=1)

        # 5) Footer: Counter, Clear, Cancel, Confirm
        footer = QHBoxLayout()
        footer.setSpacing(8)

        self.sel_counter_lbl = QLabel("")
        self.sel_counter_lbl.setStyleSheet("color:#7dd3fc; font-size:12px; font-weight:700;")
        footer.addWidget(self.sel_counter_lbl)

        self.limit_hint_lbl = QLabel("")
        self.limit_hint_lbl.setStyleSheet("color:#f87171; font-size:11px; font-weight:600;")
        footer.addWidget(self.limit_hint_lbl)
        footer.addStretch(1)

        self.btn_clear = QPushButton("전체 해제")
        self.btn_clear.clicked.connect(self.clear_selection)
        footer.addWidget(self.btn_clear)

        self.btn_cancel = QPushButton("취소")
        self.btn_cancel.clicked.connect(self.reject)
        footer.addWidget(self.btn_cancel)

        self.btn_confirm = QPushButton("확인")
        self.btn_confirm.setObjectName("PrimaryConfirmBtn")
        self.btn_confirm.setDefault(True)
        self.btn_confirm.clicked.connect(self.accept)
        footer.addWidget(self.btn_confirm)

        root.addLayout(footer)

    def _style_prof_buttons(self) -> None:
        for code, btn in self._prof_buttons.items():
            active = code == self._active_prof
            btn.setChecked(active)
            if active:
                btn.setStyleSheet(
                    "QPushButton { background:#0284c7; color:#ffffff; border:1px solid #38bdf8; "
                    "border-radius:5px; padding:3px 9px; font-size:11px; font-weight:700; }"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background:#151c27; color:#94a3b8; border:1px solid #263244; "
                    "border-radius:5px; padding:3px 9px; font-size:11px; font-weight:600; }"
                    "QPushButton:hover { background:#1e293b; color:#e2e8f0; }"
                )

    def _populate_grid(self) -> None:
        self.grid_list.clear()
        self._item_by_char.clear()
        for cid, name, _low, _cho, _app, rarity, cost in self._catalog:
            lo = self._default_loadout_by_char[cid]
            op = lo.operator
            item = QListWidgetItem()
            item.setData(ROLE_CHAR_ID, cid)
            item.setData(ROLE_NAME, name)
            item.setData(ROLE_RARITY, rarity)
            item.setData(ROLE_PROF, op.profession)
            item.setData(ROLE_COST, cost)
            item.setSizeHint(QSize(CARD_W, CARD_H))
            prof_kr = PROF_SHORT_KR.get(op.profession, op.profession)
            item.setToolTip(
                f"{name} ({rarity}★ · {prof_kr} · DP {cost})\n"
                "클릭하여 편성에 추가/해제 (선택 바에서 스킬 전환 가능)"
            )
            self.grid_list.addItem(item)
            self._item_by_char[cid] = item

    # ------------------------------------------------------------------ Public API
    def selection_order_of(self, char_id: str) -> int:
        try:
            return self._selected_order.index(char_id) + 1
        except ValueError:
            return 0

    def is_squad_full(self) -> bool:
        return len(self._selected_order) >= self.max_squad_size

    def selected_skill_tag(self, char_id: str) -> str:
        lo = self._chosen_loadout.get(char_id) or self._default_loadout_by_char.get(char_id)
        if lo is None:
            return ""
        return f"S{lo.skill_slot}" if lo.skill_slot > 0 else "평타"

    def selected_char_ids(self) -> list[str]:
        return list(self._selected_order)

    def selected_loadouts(self) -> list[OperatorLoadout]:
        return [
            self._chosen_loadout[cid]
            for cid in self._selected_order
            if cid in self._chosen_loadout
        ]

    def set_search_text(self, text: str) -> None:
        self.search_input.setText(text)

    def set_profession_filter(self, profession: str) -> None:
        self._active_prof = profession if profession in self._prof_buttons else "ALL"
        self._style_prof_buttons()
        self._apply_filters()

    def visible_char_ids(self) -> list[str]:
        out: list[str] = []
        for idx in range(self.grid_list.count()):
            it = self.grid_list.item(idx)
            if it is not None and not it.isHidden():
                out.append(str(it.data(ROLE_CHAR_ID) or ""))
        return out

    def toggle_operator(self, char_id: str) -> bool:
        if char_id not in self._loadouts_by_char:
            return False
        if char_id in self._chosen_loadout:
            self._selected_order = [c for c in self._selected_order if c != char_id]
            self._chosen_loadout.pop(char_id, None)
            self.limit_hint_lbl.setText("")
            self._refresh_selection_ui()
            if self.chk_selected_only.isChecked():
                self._apply_filters()
            return False

        if len(self._selected_order) >= self.max_squad_size:
            self.limit_hint_lbl.setText(
                f"최대 편성 인원({self.max_squad_size}명)에 도달했습니다."
            )
            return False

        self._selected_order.append(char_id)
        self._chosen_loadout[char_id] = self._default_loadout_by_char[char_id]
        self.limit_hint_lbl.setText("")
        self._refresh_selection_ui()
        return True

    def cycle_operator_skill(self, char_id: str) -> int:
        los = self._loadouts_by_char.get(char_id)
        if not los or char_id not in self._chosen_loadout:
            return 0
        cur = self._chosen_loadout[char_id]
        try:
            idx = next(i for i, lo in enumerate(los) if lo.loadout_id == cur.loadout_id)
        except StopIteration:
            idx = len(los) - 1
        nxt = los[(idx + 1) % len(los)]
        self._chosen_loadout[char_id] = nxt
        self._refresh_selection_ui()
        return int(nxt.skill_slot)

    def clear_selection(self) -> None:
        self._selected_order.clear()
        self._chosen_loadout.clear()
        self.limit_hint_lbl.setText("")
        self._refresh_selection_ui()
        if self.chk_selected_only.isChecked():
            self._apply_filters()

    # ------------------------------------------------------------------ Internal slots
    def _on_grid_item_clicked(self, item: QListWidgetItem) -> None:
        cid = str(item.data(ROLE_CHAR_ID) or "")
        if cid:
            self.toggle_operator(cid)

    def _apply_filters(self) -> None:
        q = self.search_input.text().strip().lower()
        q_cho = is_chosung_query(q) if q else False
        owned_only = self.chk_owned_only.isChecked() and bool(self._owned_char_ids)
        sel_only = self.chk_selected_only.isChecked()
        prof_filter = self._active_prof

        visible_cnt = 0
        for cid, _name, low, cho, app, _rar, _cost in self._catalog:
            it = self._item_by_char.get(cid)
            if it is None:
                continue
            lo = self._default_loadout_by_char[cid]
            show = True
            if owned_only and cid not in self._owned_char_ids:
                show = False
            elif sel_only and cid not in self._chosen_loadout:
                show = False
            elif prof_filter != "ALL" and lo.operator.profession != prof_filter:
                show = False
            elif q:
                if q_cho:
                    show = (q in cho) or (q in low)
                else:
                    show = (q in low) or (q in app) or (q in cid.lower())
            it.setHidden(not show)
            if show:
                visible_cnt += 1

        self.count_match_lbl.setText(f"{visible_cnt} / {len(self._catalog)}명 표시")

    def _refresh_selection_ui(self) -> None:
        cnt = len(self._selected_order)
        deploy_note = (
            f"  ·  동시 배치 상한 {self.deploy_limit}명"
            if self.deploy_limit is not None and self.deploy_limit > 0
            else ""
        )
        self.sel_counter_lbl.setText(f"선택됨: {cnt} / {self.max_squad_size}명{deploy_note}")
        self.btn_confirm.setText(f"확인 ({cnt}명 편성 적용)" if cnt > 0 else "확인 (편성 비우기)")
        self.btn_clear.setEnabled(cnt > 0)
        self._rebuild_selected_strip()
        self.grid_list.viewport().update()

    def _rebuild_selected_strip(self) -> None:
        while self._sel_row.count():
            item = self._sel_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not self._selected_order:
            hint = QLabel(
                f"아래 아이콘을 클릭해 최대 {self.max_squad_size}명까지 편성할 오퍼레이터를 선택하세요."
            )
            hint.setStyleSheet("color:#64748b; font-size:11px; padding-left:4px; border:none;")
            self._sel_row.addWidget(hint)
            self._sel_row.addStretch(1)
            return

        for idx, cid in enumerate(self._selected_order, start=1):
            lo = self._chosen_loadout[cid]
            op = lo.operator
            chip = QFrame()
            chip.setStyleSheet(
                "QFrame { background:#172538; border:1px solid #38bdf8; border-radius:6px; }"
            )
            cl = QHBoxLayout(chip)
            cl.setContentsMargins(5, 3, 4, 3)
            cl.setSpacing(4)

            # Mini avatar icon (24x24)
            ico_lbl = QLabel()
            ico_lbl.setFixedSize(24, 24)
            ico_lbl.setAlignment(Qt.AlignCenter)
            ico_lbl.setStyleSheet("border:none; background:#1e293b; border-radius:4px;")
            pix = self._avatar_cache.get(cid, 24)
            if pix is not None and not pix.isNull():
                ico_lbl.setPixmap(pix)
            else:
                ico_lbl.setText(op.name.replace(" ", "")[:2])
                ico_lbl.setStyleSheet(
                    "border:none; background:#1e293b; color:#e2e8f0; "
                    "font-size:9px; font-weight:700; border-radius:4px;"
                )
            cl.addWidget(ico_lbl)

            nm_lbl = QLabel(f"{idx}. {op.name}")
            nm_lbl.setStyleSheet(
                "color:#f8fafc; font-size:11px; font-weight:700; border:none; background:transparent;"
            )
            cl.addWidget(nm_lbl)

            # Skill cycle button (if operator has multiple skills)
            los_for_op = self._loadouts_by_char.get(cid, [])
            sk_txt = f"S{lo.skill_slot}" if lo.skill_slot > 0 else "평타"
            btn_sk = QPushButton(sk_txt)
            btn_sk.setFixedHeight(20)
            btn_sk.setCursor(Qt.PointingHandCursor)
            btn_sk.setEnabled(len(los_for_op) > 1)
            btn_sk.setToolTip(
                f"{lo.skill_short_label} — 클릭 시 스킬 전환"
                if len(los_for_op) > 1
                else lo.skill_short_label
            )
            btn_sk.setStyleSheet(
                "QPushButton { background:#0f172a; color:#7dd3fc; border:1px solid #0284c7; "
                "border-radius:4px; padding:1px 5px; font-size:10px; font-weight:700; }"
                "QPushButton:hover { background:#0369a1; color:#ffffff; }"
                "QPushButton:disabled { color:#64748b; border-color:#334155; }"
            )
            btn_sk.clicked.connect(lambda _b, c=cid: self.cycle_operator_skill(c))
            cl.addWidget(btn_sk)

            btn_x = QPushButton("×")
            btn_x.setFixedSize(18, 18)
            btn_x.setCursor(Qt.PointingHandCursor)
            btn_x.setToolTip(f"{op.name} 선택 해제")
            btn_x.setStyleSheet(
                "QPushButton { background:transparent; color:#94a3b8; border:none; "
                "font-size:12px; font-weight:700; padding:0px; }"
                "QPushButton:hover { color:#f87171; }"
            )
            btn_x.clicked.connect(lambda _b, c=cid: self.toggle_operator(c))
            cl.addWidget(btn_x)

            self._sel_row.addWidget(chip)

        self._sel_row.addStretch(1)
