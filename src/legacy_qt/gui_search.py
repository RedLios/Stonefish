"""Dedicated typing search widget for Arknights operators (Korean IME-safe + chosung search)."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.models import OperatorStats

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

_CHOSUNG_LIST = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ",
    "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_CHOSUNG_SET = frozenset(_CHOSUNG_LIST)


def extract_chosung(text: str) -> str:
    """Extract Korean initial consonants (초성) from Hangul syllables; keep other chars lowercased."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = (code - 0xAC00) // 588
            out.append(_CHOSUNG_LIST[idx])
        elif not ch.isspace():
            out.append(ch.lower())
    return "".join(out)


def is_chosung_query(query: str) -> bool:
    stripped = "".join(ch for ch in query if not ch.isspace())
    return bool(stripped) and all(ch in _CHOSUNG_SET for ch in stripped)


def format_operator_label(op: OperatorStats) -> str:
    prof_kr = PROFESSION_KR.get(op.profession, op.profession)
    app = f" ({op.appellation})" if op.appellation and op.appellation != op.name else ""
    return f"{op.name}{app} [{op.rarity}★ {prof_kr}]"


@dataclass(frozen=True)
class _IndexedOperator:
    op: OperatorStats
    label: str
    name_norm: str
    app_norm: str
    id_norm: str
    subprof_norm: str
    chosung: str


def rank_operator_search(
    indexed: list[_IndexedOperator],
    query: str,
    *,
    limit: int = 12,
) -> list[_IndexedOperator]:
    """Return operators matching `query` (Hangul, chosung, English, char_id, sub-profession)."""
    raw = query.strip()
    if not raw:
        return []

    q_norm = "".join(raw.lower().split())
    chosung_only = is_chosung_query(raw)
    scored: list[tuple[int, int, str, _IndexedOperator]] = []

    for entry in indexed:
        priority: int | None = None
        if entry.name_norm == q_norm or entry.app_norm == q_norm or entry.id_norm == q_norm:
            priority = 0
        elif entry.name_norm.startswith(q_norm) or entry.app_norm.startswith(q_norm):
            priority = 1
        elif q_norm in entry.name_norm or q_norm in entry.app_norm:
            priority = 2
        elif chosung_only and entry.chosung.startswith(q_norm):
            priority = 3
        elif chosung_only and q_norm in entry.chosung:
            priority = 4
        elif q_norm in entry.id_norm or q_norm in entry.subprof_norm:
            priority = 5

        if priority is not None:
            scored.append((priority, -entry.op.rarity, entry.op.name, entry))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored[:limit]]


class OperatorSearchWidget(QWidget):
    """Reusable Korean IME-friendly search box + inline live results + synchronized dropdown."""

    operatorSelected = pyqtSignal(str)  # emits char_id

    def __init__(
        self,
        *,
        placeholder: str = "이름·초성(ㅅㅂㅇㅅ)·영문명 입력...",
        compact: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._indexed: list[_IndexedOperator] = []
        self._updating = False
        self._current_char_id: str | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(placeholder)
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setStyleSheet(
            "QLineEdit { background-color: #131317; border: 1px solid #eab308; "
            "border-radius: 3px; padding: 5px 8px; color: #fafaf9; }"
            "QLineEdit:focus { border: 1px solid #fde047; background-color: #1a170e; }"
        )
        self.search_input.textChanged.connect(self._on_text_changed)
        self.search_input.returnPressed.connect(self._select_highlighted_or_first)
        self.search_input.installEventFilter(self)
        layout.addWidget(self.search_input)

        self.results_list = QListWidget()
        self.results_list.setVisible(False)
        self.results_list.setMaximumHeight(140 if compact else 180)
        self.results_list.setStyleSheet(
            "QListWidget { background-color: #0e0e12; border: 1px solid #ca8a04; "
            "border-radius: 3px; padding: 2px; color: #e7e5e4; font-size: 12px; }"
            "QListWidget::item { padding: 4px 6px; border-radius: 2px; }"
            "QListWidget::item:selected { background-color: #ca8a04; color: #09090c; font-weight: 700; }"
            "QListWidget::item:hover:!selected { background-color: #211d11; color: #fef08a; }"
        )
        self.results_list.itemClicked.connect(self._on_result_item_clicked)
        layout.addWidget(self.results_list)

        self.combo = QComboBox()
        self.combo.setEditable(False)
        self.combo.currentIndexChanged.connect(self._on_combo_changed)
        layout.addWidget(self.combo)

    def set_operators(
        self,
        operators: list[OperatorStats],
        *,
        preserve_char_id: str | None = None,
    ) -> None:
        sorted_ops = sorted(operators, key=lambda o: (-o.rarity, o.name))
        self._indexed = [
            _IndexedOperator(
                op=op,
                label=format_operator_label(op),
                name_norm="".join(op.name.lower().split()),
                app_norm="".join((op.appellation or "").lower().split()),
                id_norm=op.char_id.lower(),
                subprof_norm="".join((op.sub_profession_name or op.sub_profession_id).lower().split()),
                chosung=extract_chosung(op.name),
            )
            for op in sorted_ops
        ]

        self._updating = True
        try:
            self.combo.clear()
            for entry in self._indexed:
                self.combo.addItem(entry.label, entry.op.char_id)
            if preserve_char_id:
                idx = self.combo.findData(preserve_char_id)
                if idx >= 0:
                    self.combo.setCurrentIndex(idx)
                    self._current_char_id = preserve_char_id
        finally:
            self._updating = False

        self.results_list.clear()
        self.results_list.setVisible(False)

    def set_current_char_id(self, char_id: str, *, emit_signal: bool = False) -> bool:
        idx = self.combo.findData(char_id)
        if idx < 0:
            return False
        self._updating = True
        try:
            self.combo.setCurrentIndex(idx)
            self._current_char_id = char_id
        finally:
            self._updating = False
        if emit_signal:
            self.operatorSelected.emit(char_id)
        return True

    def current_char_id(self) -> str | None:
        idx = self.combo.currentIndex()
        if idx < 0:
            return self._current_char_id
        return self.combo.itemData(idx)

    def count(self) -> int:
        return self.combo.count()

    # ------------------------------------------------------------------ Keyboard navigation
    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.search_input and event.type() == QEvent.KeyPress:
            key = event.key()
            list_open = not self.results_list.isHidden()
            if key == Qt.Key_Down and list_open and self.results_list.count() > 0:
                cur = self.results_list.currentRow()
                nxt = (cur + 1) % self.results_list.count()
                self.results_list.setCurrentRow(nxt)
                return True
            if key == Qt.Key_Up and list_open and self.results_list.count() > 0:
                cur = self.results_list.currentRow()
                prev = (cur - 1) % self.results_list.count()
                self.results_list.setCurrentRow(prev)
                return True
            if key == Qt.Key_Escape and list_open:
                self.search_input.clear()
                return True
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------ Slots
    def _on_text_changed(self, text: str) -> None:
        query = text.strip()
        self.results_list.clear()
        if not query:
            self.results_list.setVisible(False)
            return

        matches = rank_operator_search(self._indexed, query, limit=12)
        if not matches:
            empty_item = QListWidgetItem(f"'{query}'에 일치하는 오퍼레이터 없음")
            empty_item.setFlags(Qt.NoItemFlags)
            self.results_list.addItem(empty_item)
            self.results_list.setVisible(True)
            return

        for entry in matches:
            sub_kr = entry.op.sub_profession_name or entry.op.sub_profession_id
            item = QListWidgetItem(f"{entry.label} · {sub_kr}")
            item.setData(Qt.UserRole, entry.op.char_id)
            self.results_list.addItem(item)

        self.results_list.setCurrentRow(0)
        self.results_list.setVisible(True)

    def _commit_char_id(self, char_id: str) -> None:
        self.set_current_char_id(char_id, emit_signal=False)
        self.search_input.blockSignals(True)
        try:
            self.search_input.clear()
        finally:
            self.search_input.blockSignals(False)
        self.results_list.clear()
        self.results_list.setVisible(False)
        self.operatorSelected.emit(char_id)

    def _on_result_item_clicked(self, item: QListWidgetItem) -> None:
        char_id = item.data(Qt.UserRole)
        if char_id:
            self._commit_char_id(char_id)

    def _select_highlighted_or_first(self) -> None:
        if self.results_list.isHidden() or self.results_list.count() == 0:
            return
        item = self.results_list.currentItem() or self.results_list.item(0)
        if item is None:
            return
        char_id = item.data(Qt.UserRole)
        if char_id:
            self._commit_char_id(char_id)

    def _on_combo_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        char_id = self.combo.itemData(index)
        if char_id:
            self._current_char_id = char_id
            self.operatorSelected.emit(char_id)
