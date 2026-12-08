"""PyQt5 Interactive Dialog for Integrated Strategies (통합전략) Phase 2 Draft Copilot.

Allows players to pick an IS theme (IS2~IS6), target floor & ending boss stage(s),
Ascension grade (N0..N18), Hope budget, Ingot count, owned squad band & collectibles,
current E1/E2 squad, and recruitment ticket profession — then runs `RoguelikeDraftCopilot`
to rank every affordable Recruit and E2-Promotion action with 1-click squad application.
"""

from __future__ import annotations

from typing import Callable

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.roguelike import (
    RoguelikeRelicInfo,
    RoguelikeStageInfo,
    RoguelikeTable,
    aggregate_relic_buffs,
)
from src.roguelike_copilot import (
    PROFESSION_KR_LABELS,
    DraftPickCandidate,
    DraftRecommendationResult,
    DraftSquadMember,
    RoguelikeDraftCopilot,
)
from src.roster import UserRoster
from src.squad_transformer import SimplexModelManager
from src.stage import StageRepository

_TICKET_CHOICES: tuple[tuple[str, str], ...] = (
    ("ALL", "전체 직군 (전술/자유 모집)"),
    ("PIONEER", "뱅가드 모집권"),
    ("WARRIOR", "가드 모집권"),
    ("TANK", "디펜더 모집권"),
    ("SNIPER", "스나이퍼 모집권"),
    ("CASTER", "캐스터 모집권"),
    ("MEDIC", "메딕 모집권"),
    ("SUPPORT", "서포터 모집권"),
    ("SPECIAL", "스페셜리스트 모집권"),
)


class RoguelikeDraftDialog(QDialog):
    """Interactive Integrated Strategies Recruitment & Promotion Copilot Dialog."""

    def __init__(
        self,
        stage_repo: StageRepository,
        loadout_engine: LoadoutSimilarityEngine,
        *,
        model_manager: SimplexModelManager | None = None,
        roster: UserRoster | None = None,
        initial_topic_id: str | None = None,
        initial_stage_id: str | None = None,
        initial_grade: int = 0,
        initial_relic_ids: list[str] | tuple[str, ...] | None = None,
        initial_ingots: int = 0,
        initial_squad: list[DraftSquadMember] | None = None,
        on_apply_to_map: Callable[[list[OperatorLoadout]], None] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("통합전략 (록라) 모집 · 2정예화 코파일럿")
        self.resize(1120, 760)
        self.setStyleSheet(
            "QDialog { background-color: #0f172a; color: #e2e8f0; } "
            "QLabel { color: #e2e8f0; } "
            "QLineEdit, QComboBox, QSpinBox { "
            "  background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; "
            "  border-radius: 4px; padding: 4px 8px; } "
            "QListWidget, QTableWidget { "
            "  background-color: #0b1220; color: #e2e8f0; border: 1px solid #263244; "
            "  gridline-color: #1e293b; alternate-background-color: #111b2e; } "
            "QHeaderView::section { "
            "  background-color: #1e293b; color: #93c5fd; border: 1px solid #263244; "
            "  padding: 4px; font-weight: 700; } "
            "QPushButton { "
            "  background-color: #1e293b; color: #e2e8f0; border: 1px solid #475569; "
            "  border-radius: 5px; padding: 5px 10px; font-weight: 600; } "
            "QPushButton:hover { background-color: #334155; }"
        )

        self.stage_repo = stage_repo
        self.loadout_engine = loadout_engine
        self.roster = roster
        self.on_apply_to_map = on_apply_to_map
        self.copilot = RoguelikeDraftCopilot(
            loadout_engine=loadout_engine,
            stage_repo=stage_repo,
            model_manager=model_manager,
        )
        self.rl_table: RoguelikeTable | None = stage_repo.get_roguelike_table()

        self._squad: list[DraftSquadMember] = list(initial_squad or [])
        self._checked_relic_ids: set[str] = set()
        self._topic_relics: list[RoguelikeRelicInfo] = []
        self._topic_stages: list[RoguelikeStageInfo] = []
        self._last_result: DraftRecommendationResult | None = None

        # Pre-index operators for quick search/add
        self._ops_sorted = sorted(
            self.copilot._op_by_char.values(),
            key=lambda o: (-o.rarity, o.name),
        )

        self._build_ui()
        self._populate_topics(initial_topic_id=initial_topic_id, initial_stage_id=initial_stage_id)
        if initial_grade > 0:
            self.grade_spin.setValue(min(self.grade_spin.maximum(), int(initial_grade)))
        if initial_ingots > 0:
            self.ingots_spin.setValue(min(self.ingots_spin.maximum(), int(initial_ingots)))
        if initial_relic_ids:
            valid_ids = {r.relic_id for r in self._topic_relics}
            self._checked_relic_ids = {rid for rid in initial_relic_ids if rid in valid_ids}
            self._filter_relic_list(self.relic_search.text())
        self._refresh_squad_table()
        self._refresh_relic_summary()

    # ------------------------------------------------------------------ UI setup
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Row 1: Theme, Target Stage, Boss Stage, Ascension
        top_card = QFrame()
        top_card.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        top_v = QVBoxLayout(top_card)
        top_v.setContentsMargins(10, 8, 10, 8)
        top_v.setSpacing(6)

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(QLabel("테마:"))
        self.topic_combo = QComboBox()
        self.topic_combo.setMinimumWidth(155)
        self.topic_combo.currentIndexChanged.connect(self._on_topic_changed)
        r1.addWidget(self.topic_combo)

        r1.addWidget(QLabel("대상 스테이지:"))
        self.stage_combo = QComboBox()
        self.stage_combo.setMinimumWidth(250)
        r1.addWidget(self.stage_combo, stretch=1)

        r1.addWidget(QLabel("병행 보스전:"))
        self.boss_combo = QComboBox()
        self.boss_combo.setMinimumWidth(200)
        self.boss_combo.setToolTip("현재 층 스테이지와 함께 엔딩 보스전 클리어 확률을 동시에 평가합니다.")
        r1.addWidget(self.boss_combo)

        r1.addWidget(QLabel("승천:"))
        self.grade_spin = QSpinBox()
        self.grade_spin.setRange(0, 18)
        self.grade_spin.setPrefix("N")
        self.grade_spin.valueChanged.connect(self._refresh_relic_summary)
        r1.addWidget(self.grade_spin)
        top_v.addLayout(r1)

        # Row 2: Ticket, Hope, Ingots, Roster toggle, Run button
        r2 = QHBoxLayout()
        r2.setSpacing(8)
        r2.addWidget(QLabel("모집권:"))
        self.ticket_combo = QComboBox()
        for code, label in _TICKET_CHOICES:
            self.ticket_combo.addItem(label, code)
        self.ticket_combo.setMinimumWidth(185)
        r2.addWidget(self.ticket_combo)

        r2.addWidget(QLabel("보유 희망:"))
        self.hope_spin = QSpinBox()
        self.hope_spin.setRange(0, 40)
        self.hope_spin.setValue(6)
        r2.addWidget(self.hope_spin)

        r2.addWidget(QLabel("각뿔:"))
        self.ingots_spin = QSpinBox()
        self.ingots_spin.setRange(0, 300)
        self.ingots_spin.setValue(0)
        self.ingots_spin.setToolTip("각뿔 비례 공속/공격력 소장품(5각뿔당 스택)에 반영됩니다.")
        self.ingots_spin.valueChanged.connect(self._refresh_relic_summary)
        r2.addWidget(self.ingots_spin)

        self.chk_roster_only = QCheckBox("내 보유 로스터만")
        has_owned = self.roster is not None and bool(getattr(self.roster, "entries", None))
        self.chk_roster_only.setEnabled(has_owned)
        self.chk_roster_only.setChecked(
            bool(has_owned and getattr(self.roster, "restrict_to_owned", False))
        )
        r2.addWidget(self.chk_roster_only)

        r2.addStretch(1)

        self.btn_recommend = QPushButton("🎲 모집 · 2정예 추천 계산")
        self.btn_recommend.setStyleSheet(
            "QPushButton { background-color: #7e22ce; color: #faf5ff; border: 1px solid #c084fc; "
            "border-radius: 5px; padding: 6px 16px; font-weight: 700; } "
            "QPushButton:hover { background-color: #9333ea; }"
        )
        self.btn_recommend.clicked.connect(self.run_recommendation)
        r2.addWidget(self.btn_recommend)
        top_v.addLayout(r2)
        root.addWidget(top_card)

        # Middle Splitter: Current Squad (Left) | Relics & Squad Bands (Right)
        mid_split = QSplitter(Qt.Horizontal)

        # Left pane: Current IS Squad
        sq_box = QFrame()
        sq_box.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        sq_v = QVBoxLayout(sq_box)
        sq_v.setContentsMargins(8, 8, 8, 8)
        sq_v.setSpacing(6)

        sq_hdr = QLabel("현재 통합전략 분대 (E1 오퍼레이터는 자동으로 2정예화 후보에도 포함)")
        sq_hdr.setStyleSheet("font-weight: 700; color: #38bdf8; border: none;")
        sq_v.addWidget(sq_hdr)

        add_row = QHBoxLayout()
        add_row.setSpacing(4)
        self.op_search_combo = QComboBox()
        self.op_search_combo.setEditable(True)
        self.op_search_combo.setInsertPolicy(QComboBox.NoInsert)
        for op in self._ops_sorted:
            p_kr = PROFESSION_KR_LABELS.get(op.profession, op.profession)
            self.op_search_combo.addItem(f"{op.name} ({op.rarity}★ {p_kr})", op.char_id)
        add_row.addWidget(self.op_search_combo, stretch=1)

        self.btn_add_e1 = QPushButton("+ E1 추가")
        self.btn_add_e1.clicked.connect(lambda: self._on_add_operator(phase=1))
        add_row.addWidget(self.btn_add_e1)

        self.btn_add_e2 = QPushButton("+ E2 추가")
        self.btn_add_e2.clicked.connect(lambda: self._on_add_operator(phase=2))
        add_row.addWidget(self.btn_add_e2)
        sq_v.addLayout(add_row)

        self.squad_table = QTableWidget(0, 4)
        self.squad_table.setHorizontalHeaderLabels(["오퍼레이터", "직군", "정예화", "스킬"])
        self.squad_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.squad_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.squad_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.squad_table.verticalHeader().setVisible(False)
        shdr = self.squad_table.horizontalHeader()
        shdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            shdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        sq_v.addWidget(self.squad_table, stretch=1)

        sq_btns = QHBoxLayout()
        self.btn_toggle_e2 = QPushButton("E1 ↔ E2 전환")
        self.btn_toggle_e2.clicked.connect(self._on_toggle_selected_phase)
        sq_btns.addWidget(self.btn_toggle_e2)

        self.btn_cycle_skill = QPushButton("스킬 순환")
        self.btn_cycle_skill.clicked.connect(self._on_cycle_selected_skill)
        sq_btns.addWidget(self.btn_cycle_skill)

        self.btn_remove_sq = QPushButton("제거")
        self.btn_remove_sq.clicked.connect(self._on_remove_selected_member)
        sq_btns.addWidget(self.btn_remove_sq)

        self.btn_clear_sq = QPushButton("전체 비우기")
        self.btn_clear_sq.clicked.connect(self._on_clear_squad)
        sq_btns.addWidget(self.btn_clear_sq)
        sq_v.addLayout(sq_btns)
        mid_split.addWidget(sq_box)

        # Right pane: Squad Band & Collectibles picker
        rel_box = QFrame()
        rel_box.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        rel_v = QVBoxLayout(rel_box)
        rel_v.setContentsMargins(8, 8, 8, 8)
        rel_v.setSpacing(6)

        rel_hdr = QLabel("시작 분대 · 보유 소장품 선택 (공격력/공속/적 디버프/희망 할인 자동 반영)")
        rel_hdr.setStyleSheet("font-weight: 700; color: #c084fc; border: none;")
        rel_v.addWidget(rel_hdr)

        rel_top = QHBoxLayout()
        self.relic_search = QLineEdit()
        self.relic_search.setPlaceholderText("분대·소장품 이름 또는 효과 검색 (예: 원거리, 강습, 공격력, 공격 속도)...")
        self.relic_search.textChanged.connect(self._filter_relic_list)
        rel_top.addWidget(self.relic_search, stretch=1)

        self.btn_clear_relics = QPushButton("소장품 해제")
        self.btn_clear_relics.clicked.connect(self._on_clear_relics)
        rel_top.addWidget(self.btn_clear_relics)
        rel_v.addLayout(rel_top)

        self.relic_list = QListWidget()
        self.relic_list.itemChanged.connect(self._on_relic_item_changed)
        rel_v.addWidget(self.relic_list, stretch=1)

        self.relic_summary_label = QLabel("선택된 분대/소장품 없음")
        self.relic_summary_label.setWordWrap(True)
        self.relic_summary_label.setStyleSheet(
            "color: #cbd5e1; font-size: 11px; background-color: #0b1220; "
            "border: 1px solid #1e293b; border-radius: 4px; padding: 5px;"
        )
        rel_v.addWidget(self.relic_summary_label)
        mid_split.addWidget(rel_box)
        mid_split.setSizes([520, 560])

        # Bottom pane: Ranked Draft Recommendations
        bot_box = QFrame()
        bot_box.setStyleSheet(
            "QFrame { background-color: #151c27; border: 1px solid #263244; border-radius: 6px; }"
        )
        bot_v = QVBoxLayout(bot_box)
        bot_v.setContentsMargins(8, 8, 8, 8)
        bot_v.setSpacing(6)

        self.baseline_label = QLabel(
            "상단에서 모집권·희망·대상 스테이지를 설정한 뒤 [모집 · 2정예 추천 계산]을 눌러주세요."
        )
        self.baseline_label.setWordWrap(True)
        self.baseline_label.setStyleSheet("color: #f8fafc; font-weight: 600; border: none;")
        bot_v.addWidget(self.baseline_label)

        self.result_table = QTableWidget(0, 9)
        self.result_table.setHorizontalHeaderLabels(
            ["순위", "행동", "오퍼레이터", "스킬", "희망", "예상 클리어율", "Δ변화", "희망효율", "추천 근거"]
        )
        self.result_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.result_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.result_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.result_table.setAlternatingRowColors(True)
        self.result_table.verticalHeader().setVisible(False)
        rhdr = self.result_table.horizontalHeader()
        for c in range(8):
            rhdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        rhdr.setSectionResizeMode(8, QHeaderView.Stretch)
        bot_v.addWidget(self.result_table, stretch=1)

        footer = QHBoxLayout()
        self.btn_apply_pick = QPushButton("✓ 선택한 픽 분대에 반영 (희망 차감)")
        self.btn_apply_pick.setEnabled(False)
        self.btn_apply_pick.setStyleSheet(
            "QPushButton { background-color: #0f766e; color: #f0fdfa; border: 1px solid #2dd4bf; "
            "border-radius: 5px; padding: 5px 12px; font-weight: 700; } "
            "QPushButton:hover { background-color: #0d9488; } "
            "QPushButton:disabled { background-color: #1e293b; color: #64748b; border-color: #334155; }"
        )
        self.btn_apply_pick.clicked.connect(self._on_apply_selected_pick)
        footer.addWidget(self.btn_apply_pick)

        if self.on_apply_to_map is not None:
            self.btn_send_map = QPushButton("현재 분대 → 맵 뷰어 편성 적용")
            self.btn_send_map.clicked.connect(self._on_send_squad_to_map)
            footer.addWidget(self.btn_send_map)

        footer.addStretch(1)
        btn_close = QPushButton("닫기")
        btn_close.clicked.connect(self.accept)
        footer.addWidget(btn_close)
        bot_v.addLayout(footer)

        main_split = QSplitter(Qt.Vertical)
        main_split.addWidget(mid_split)
        main_split.addWidget(bot_box)
        main_split.setSizes([340, 310])
        root.addWidget(main_split, stretch=1)

    # ------------------------------------------------------------------ Topic / Stage / Relic population
    def _populate_topics(
        self,
        *,
        initial_topic_id: str | None = None,
        initial_stage_id: str | None = None,
    ) -> None:
        if self.rl_table is None:
            return
        resolved_topic = initial_topic_id
        if not resolved_topic and initial_stage_id:
            sinfo = self.stage_repo.get_roguelike_stage_info(initial_stage_id)
            if sinfo is not None:
                resolved_topic = sinfo.topic_id

        self.topic_combo.blockSignals(True)
        self.topic_combo.clear()
        sel_idx = 0
        for idx, t in enumerate(self.rl_table.topics()):
            self.topic_combo.addItem(f"{t.short_code} · {t.name}", t.topic_id)
            if resolved_topic and t.topic_id == resolved_topic:
                sel_idx = idx
        self.topic_combo.setCurrentIndex(sel_idx)
        self.topic_combo.blockSignals(False)
        self._on_topic_changed(sel_idx, select_stage_id=initial_stage_id)

    def _on_topic_changed(self, _idx: int, select_stage_id: str | None = None) -> None:
        if self.rl_table is None:
            return
        tid = str(self.topic_combo.currentData() or "")
        if not tid:
            return
        topic = self.rl_table.get_topic(tid)
        max_g = topic.max_grade if topic is not None else 15
        self.grade_spin.setRange(0, max_g)
        if self.grade_spin.value() > max_g:
            self.grade_spin.setValue(max_g)

        # Populate stages & boss combo
        self._topic_stages = self.rl_table.stages(tid)
        self.stage_combo.blockSignals(True)
        self.stage_combo.clear()
        self.boss_combo.blockSignals(True)
        self.boss_combo.clear()
        self.boss_combo.addItem("병행 평가 없음 (선택 스테이지만)", "")

        sel_st_idx = 0
        for idx, st in enumerate(self._topic_stages):
            kind_tag = "[보스] " if st.is_boss else ("[긴급] " if st.is_elite else "")
            lbl = f"{st.code} {kind_tag}{st.name} ({st.floor}층)"
            self.stage_combo.addItem(lbl, st.stage_id)
            if select_stage_id and st.stage_id == select_stage_id:
                sel_st_idx = idx
            if st.is_boss:
                self.boss_combo.addItem(f"{st.code} {st.name}", st.stage_id)

        self.stage_combo.setCurrentIndex(sel_st_idx)
        self.stage_combo.blockSignals(False)
        self.boss_combo.blockSignals(False)

        # Populate relics (squad bands first, then collectibles with buffs first)
        self._checked_relic_ids.clear()
        all_relics = self.rl_table.list_relics(tid)
        self._topic_relics = sorted(
            all_relics,
            key=lambda r: (0 if "_band_" in r.relic_id else 1, 0 if r.buffs else 1, r.name),
        )
        self._filter_relic_list(self.relic_search.text())
        self._refresh_relic_summary()

    def _filter_relic_list(self, text: str) -> None:
        q = (text or "").strip().lower()
        self.relic_list.blockSignals(True)
        self.relic_list.clear()
        for r in self._topic_relics:
            tag = "[분대]" if "_band_" in r.relic_id else "[소장품]"
            hay = f"{r.name} {r.usage} {r.relic_id}".lower()
            if q and q not in hay:
                continue
            short_usage = (r.usage[:56] + "…") if len(r.usage) > 58 else r.usage
            item = QListWidgetItem(f"{tag} {r.name} — {short_usage}" if short_usage else f"{tag} {r.name}")
            item.setData(Qt.UserRole, r.relic_id)
            item.setToolTip(f"{r.name} ({r.relic_id})\n{r.usage}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if r.relic_id in self._checked_relic_ids else Qt.Unchecked)
            self.relic_list.addItem(item)
        self.relic_list.blockSignals(False)

    def _on_relic_item_changed(self, item: QListWidgetItem) -> None:
        rid = str(item.data(Qt.UserRole) or "")
        if not rid:
            return
        if item.checkState() == Qt.Checked:
            self._checked_relic_ids.add(rid)
        else:
            self._checked_relic_ids.discard(rid)
        self._refresh_relic_summary()

    def _on_clear_relics(self) -> None:
        self._checked_relic_ids.clear()
        self._filter_relic_list(self.relic_search.text())
        self._refresh_relic_summary()

    def _refresh_relic_summary(self) -> None:
        if self.rl_table is None:
            return
        tid = str(self.topic_combo.currentData() or "")
        if not tid:
            return
        agg = aggregate_relic_buffs(
            self.rl_table,
            tid,
            sorted(self._checked_relic_ids),
            ingots=self.ingots_spin.value(),
            grade=self.grade_spin.value(),
        )
        if not agg.relic_ids:
            self.relic_summary_label.setText(
                f"선택된 분대/소장품 없음 · 승천 N{self.grade_spin.value()} 기준 6★ 모집 희망 {agg.effective_recruit_hope(6, 'SNIPER')}"
            )
            return
        eff = " | ".join(agg.summary_lines) if agg.summary_lines else "전투 수치 변화 없음 (특수 유틸)"
        names = ", ".join(agg.relic_names[:4]) + (f" 외 {len(agg.relic_names)-4}개" if len(agg.relic_names) > 4 else "")
        self.relic_summary_label.setText(f"선택({len(agg.relic_ids)}): {names}\n효과: {eff}")

    # ------------------------------------------------------------------ Squad Editing
    def _on_add_operator(self, phase: int = 1) -> None:
        cid = str(self.op_search_combo.currentData() or "")
        if not cid:
            # Try matching typed text
            txt = self.op_search_combo.currentText().strip().lower()
            for op in self._ops_sorted:
                if op.name.lower() == txt or op.char_id.lower() == txt:
                    cid = op.char_id
                    break
        if not cid or cid not in self.copilot._op_by_char:
            return
        op = self.copilot._op_by_char[cid]
        eff_p = min(op.max_phase, max(0, phase))
        max_slot = min(len(op.skills or ()), max(1, eff_p + 1))
        for i, m in enumerate(self._squad):
            if m.char_id == cid:
                self._squad[i] = DraftSquadMember(char_id=cid, skill_slot=max_slot, phase=eff_p)
                self._refresh_squad_table()
                return
        self._squad.append(DraftSquadMember(char_id=cid, skill_slot=max_slot, phase=eff_p))
        self._refresh_squad_table()

    def _refresh_squad_table(self) -> None:
        self.squad_table.setRowCount(len(self._squad))
        for row, m in enumerate(self._squad):
            op = self.copilot._op_by_char.get(m.char_id)
            name = op.name if op is not None else m.char_id
            prof = PROFESSION_KR_LABELS.get(op.profession, op.profession) if op is not None else "-"
            star = f"{op.rarity}★ " if op is not None else ""
            self.squad_table.setItem(row, 0, QTableWidgetItem(f"{star}{name}"))
            self.squad_table.setItem(row, 1, QTableWidgetItem(prof))
            p_item = QTableWidgetItem(f"E{m.phase}")
            p_item.setForeground(QColor("#34d399" if m.phase >= 2 else "#fbbf24"))
            self.squad_table.setItem(row, 2, p_item)
            self.squad_table.setItem(row, 3, QTableWidgetItem(f"S{m.skill_slot}" if m.skill_slot else "-"))

    def _on_toggle_selected_phase(self) -> None:
        row = self.squad_table.currentRow()
        if not (0 <= row < len(self._squad)):
            return
        m = self._squad[row]
        op = self.copilot._op_by_char.get(m.char_id)
        if op is None or op.max_phase < 2:
            return
        new_p = 1 if m.phase >= 2 else 2
        max_s = min(len(op.skills or ()), max(1, new_p + 1))
        self._squad[row] = DraftSquadMember(
            char_id=m.char_id,
            skill_slot=min(m.skill_slot, max_s) if new_p < 2 else max_s,
            phase=new_p,
        )
        self._refresh_squad_table()
        self.squad_table.selectRow(row)

    def _on_cycle_selected_skill(self) -> None:
        row = self.squad_table.currentRow()
        if not (0 <= row < len(self._squad)):
            return
        m = self._squad[row]
        op = self.copilot._op_by_char.get(m.char_id)
        if op is None or not op.skills:
            return
        max_s = min(len(op.skills), max(1, m.phase + 1))
        next_s = (m.skill_slot % max_s) + 1
        self._squad[row] = DraftSquadMember(char_id=m.char_id, skill_slot=next_s, phase=m.phase)
        self._refresh_squad_table()
        self.squad_table.selectRow(row)

    def _on_remove_selected_member(self) -> None:
        row = self.squad_table.currentRow()
        if 0 <= row < len(self._squad):
            self._squad.pop(row)
            self._refresh_squad_table()

    def _on_clear_squad(self) -> None:
        self._squad.clear()
        self._refresh_squad_table()

    # ------------------------------------------------------------------ Run Copilot & Apply Pick
    def run_recommendation(self) -> DraftRecommendationResult | None:
        tid = str(self.topic_combo.currentData() or "")
        sid = str(self.stage_combo.currentData() or "")
        if not tid or not sid:
            QMessageBox.warning(self, "통합전략 코파일럿", "테마와 대상 스테이지를 먼저 선택해주세요.")
            return None

        target_ids = [sid]
        boss_id = str(self.boss_combo.currentData() or "")
        if boss_id and boss_id != sid:
            target_ids.append(boss_id)

        ticket_code = str(self.ticket_combo.currentData() or "ALL")
        eff_roster = self.roster if self.chk_roster_only.isChecked() else None

        res = self.copilot.recommend_draft_picks(
            topic_id=tid,
            target_stage_ids=target_ids,
            ticket_professions=(ticket_code,),
            current_squad=self._squad,
            hope=self.hope_spin.value(),
            grade=self.grade_spin.value(),
            relic_ids=sorted(self._checked_relic_ids),
            ingots=self.ingots_spin.value(),
            roster=eff_roster,
            top_k=15,
        )
        self._last_result = res
        self._render_result(res)
        return res

    def _render_result(self, res: DraftRecommendationResult) -> None:
        stages_txt = " + ".join(res.target_stage_codes)
        relic_txt = f" · 소장품 {len(res.relics.relic_ids)}개 적용" if res.relics.relic_ids else ""
        self.baseline_label.setText(
            f"[{res.topic_name} · N{res.grade}] 대상: {stages_txt} | {res.ticket_label} | "
            f"희망 {res.available_hope}{relic_txt}  ⇒  "
            f"현재 예상 클리어율 {res.baseline_clear_prob * 100:.1f}% (주요 병목: {res.baseline_bottleneck_gate})"
        )

        self.result_table.setRowCount(len(res.picks))
        for idx, p in enumerate(res.picks):
            act_txt = "★ 2정예" if p.action == "PROMOTE" else ("+ 즉시E2" if p.target_phase >= 2 else "+ 모집")
            act_item = QTableWidgetItem(act_txt)
            act_item.setForeground(QColor("#fbbf24" if p.action == "PROMOTE" else "#38bdf8"))
            d_item = QTableWidgetItem(f"{p.delta_clear_prob * 100:+.1f}%p")
            d_item.setForeground(QColor("#34d399" if p.delta_clear_prob > 0.005 else "#94a3b8"))

            self.result_table.setItem(idx, 0, QTableWidgetItem(str(idx + 1)))
            self.result_table.setItem(idx, 1, act_item)
            self.result_table.setItem(
                idx,
                2,
                QTableWidgetItem(f"{p.rarity}★ {p.name} ({PROFESSION_KR_LABELS.get(p.profession, p.profession)})"),
            )
            self.result_table.setItem(idx, 3, QTableWidgetItem(p.skill_label))
            self.result_table.setItem(idx, 4, QTableWidgetItem(str(p.hope_cost)))
            self.result_table.setItem(idx, 5, QTableWidgetItem(f"{p.new_clear_prob * 100:.1f}%"))
            self.result_table.setItem(idx, 6, d_item)
            self.result_table.setItem(idx, 7, QTableWidgetItem(f"{p.value_per_hope * 100:+.1f}%/희망"))
            self.result_table.setItem(idx, 8, QTableWidgetItem(p.reason))

        self.btn_apply_pick.setEnabled(bool(res.picks))
        if res.picks:
            self.result_table.selectRow(0)

    def _on_apply_selected_pick(self) -> None:
        if self._last_result is None:
            return
        row = self.result_table.currentRow()
        if not (0 <= row < len(self._last_result.picks)):
            return
        pick: DraftPickCandidate = self._last_result.picks[row]
        if pick.action == "PROMOTE":
            for i, m in enumerate(self._squad):
                if m.char_id == pick.char_id:
                    self._squad[i] = DraftSquadMember(
                        char_id=pick.char_id,
                        skill_slot=pick.skill_slot,
                        phase=pick.target_phase,
                        level=pick.target_level,
                    )
                    break
        else:
            self._squad.append(
                DraftSquadMember(
                    char_id=pick.char_id,
                    skill_slot=pick.skill_slot,
                    phase=pick.target_phase,
                    level=pick.target_level,
                )
            )
        self.hope_spin.setValue(max(0, self.hope_spin.value() - pick.hope_cost))
        self._refresh_squad_table()
        self.run_recommendation()

    def get_current_squad_loadouts(self) -> list[OperatorLoadout]:
        out: list[OperatorLoadout] = []
        for m in self._squad:
            los = self.copilot._loadouts_by_char.get(m.char_id) or []
            chosen = next((lo for lo in los if lo.skill_slot == m.skill_slot), los[-1] if los else None)
            if chosen is not None:
                out.append(chosen)
        return out

    def _on_send_squad_to_map(self) -> None:
        if self.on_apply_to_map is None:
            return
        los = self.get_current_squad_loadouts()
        if not los:
            QMessageBox.information(self, "통합전략 코파일럿", "적용할 분대원이 없습니다.")
            return
        self.on_apply_to_map(los)
        QMessageBox.information(
            self,
            "통합전략 코파일럿",
            f"현재 통합전략 분대 {len(los)}명을 맵 뷰어 편성에 적용했습니다.",
        )
