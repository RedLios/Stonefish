"""AI Minimum-Spec Squad Coach, Tactical Tile Placement, Active Learning & Roster UI for Map Viewer.

Integrates the Monotonic Multi-Simplex PyTorch Transformer (`src/squad_transformer.py`)
and Active Learning Engine (`src/active_learner.py`) directly into `src/map_viewer_app.py`.
"""

from __future__ import annotations

import html
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.active_learner import (
    ActiveExperimentQuery,
    ActiveLearningController,
    MinSpecRecommendation,
    PatternInferredRecommendation,
    RecommendedSquadMember,
    TilePlacementHint,
    infer_squad_from_patterns,
)
from src.battle_sim import (
    RETREAT_POLICY_OPTIONS,
    BattleSimResult,
    compute_default_deploy_order,
    simulate_stage_battle,
)
from src.clear_records import (
    FAIL_REASON_OPTIONS,
    ClearRecord,
    ClearRecordStore,
    ClearSquadMember,
)
from src.gui_map_renderer import DIR_LABELS, AiPlacementOverlay
from src.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.map_patterns import (
    MapPatternCodebook,
    MapPatternReconstruction,
    build_pattern_codebook_from_cached_maps,
    get_or_build_pattern_codebook,
)
from src.models import OperatorStats
from src.roster import RosterEntry, UserRoster, UserRosterStore
from src.squad_transformer import SquadSimplexEvaluation, TrainingSummary
from src.stage import StageProfile, StageRepository

_MOTIF_SYM_COLOR: dict[str, str] = {
    "M": "#7a8185",  # Melee road
    "R": "#c2c7ce",  # Ranged highland
    "A": "#2dd4bf",  # Dual deployable
    "F": "#52585d",  # Walkable floor
    "W": "#23282e",  # Wall / blocked
    "H": "#0ea5e9",  # Hole / Water
    "X": "#ef4444",  # Hazard
    "B": "#eab308",  # Buff / Stealth / Rune
    "P": "#ec4899",  # Portal (spawn / goal / tel)
}


def _make_motif_icon(preview_grid: list[list[str]], cell_px: int = 9) -> QIcon:
    """Render a crisp 3x3 miniature color-coded tile patch icon."""
    size = cell_px * 3 + 2
    pix = QPixmap(size, size)
    pix.fill(QColor("#0f141b"))
    p = QPainter(pix)
    for r in range(min(3, len(preview_grid))):
        for c in range(min(3, len(preview_grid[r]))):
            sym = preview_grid[r][c]
            col = QColor(_MOTIF_SYM_COLOR.get(sym, "#334155"))
            p.fillRect(1 + c * cell_px, 1 + r * cell_px, cell_px - 1, cell_px - 1, col)
    p.end()
    return QIcon(pix)


class _CodebookWorker(QThread):
    finished_cb = pyqtSignal(object)  # MapPatternCodebook
    failed = pyqtSignal(str)

    def __init__(self, repo: StageRepository, force_rebuild: bool):
        super().__init__()
        self.repo = repo
        self.force_rebuild = force_rebuild

    def run(self) -> None:
        try:
            cb = get_or_build_pattern_codebook(self.repo, force_rebuild=self.force_rebuild)
            self.finished_cb.emit(cb)
        except Exception as exc:
            self.failed.emit(str(exc))


class _BattleSimWorker(QThread):
    finished_sim = pyqtSignal(int, object)  # seq, BattleSimResult
    failed = pyqtSignal(int, str)

    def __init__(
        self,
        stage: StageProfile,
        placements: list[TilePlacementHint],
        stage_repo: StageRepository,
        roster: UserRoster,
        seq: int,
        *,
        respect_input_order: bool = True,
        retreat_policies: dict[tuple[int, int], str] | None = None,
    ):
        super().__init__()
        self.stage = stage
        self.placements = placements
        self.stage_repo = stage_repo
        self.roster = roster
        self.seq = seq
        self.respect_input_order = respect_input_order
        self.retreat_policies = dict(retreat_policies or {})

    def run(self) -> None:
        try:
            res = simulate_stage_battle(
                self.stage,
                self.placements,
                stage_repo=self.stage_repo,
                roster=self.roster,
                respect_input_order=self.respect_input_order,
                retreat_policies=self.retreat_policies,
            )
            self.finished_sim.emit(self.seq, res)
        except Exception as exc:
            self.failed.emit(self.seq, str(exc))

PROF_KR: dict[str, str] = {
    "PIONEER": "뱅가드",
    "WARRIOR": "가드",
    "TANK": "디펜더",
    "SNIPER": "스나이퍼",
    "CASTER": "캐스터",
    "MEDIC": "메딕",
    "SUPPORT": "서포터",
    "SPECIAL": "스페셜리스트",
}


def placements_to_canvas_tuples(
    placements: list[TilePlacementHint],
) -> list[AiPlacementOverlay]:
    out: list[AiPlacementOverlay] = []
    for p in placements:
        b_cnt = len(p.base_range_cells)
        s_cnt = len(p.skill_range_cells)
        if p.is_token:
            short_tok = p.token_name.replace(" ", "")[:5]
            num = f"#{p.token_index}" if p.token_total > 1 else ""
            label = f"{short_tok}{num}"
            slot_txt = "배치-1" if p.uses_deploy_limit else "배치0"
            r_sum = f"{p.loadout.operator.name} [{p.token_name}] · 사거리 {p.base_range_id}({b_cnt}칸) · {slot_txt}"
        else:
            skill_tag = f"S{p.loadout.skill_slot}" if p.loadout.skill_slot > 0 else "평타"
            label = f"{p.loadout.operator.name} {skill_tag}"
            if p.skill_range_label and p.skill_range_label != p.base_range_id:
                r_sum = f"기본 {p.base_range_id}({b_cnt}칸) → 스킬 {p.skill_range_label}({s_cnt}칸)"
            else:
                r_sum = f"공격 사거리 {p.base_range_id}({b_cnt}칸)"
        out.append(
            AiPlacementOverlay(
                row=p.row,
                col=p.col,
                direction=p.direction,
                label=label,
                role_tag=p.role_tag,
                base_cells=p.base_range_cells,
                skill_cells=p.skill_range_cells,
                range_summary=r_sum,
                is_token=p.is_token,
                owner_rc=p.owner_rc,
            )
        )
    return out


def format_simplex_dashboard_html(
    ev: SquadSimplexEvaluation,
    *,
    total_spec_cost: float,
    member_count: int,
    avg_rarity: float,
) -> str:
    """Render an interpretable Multi-Simplex Gate clearance summary as rich HTML."""
    prob_pct = ev.clear_prob * 100.0
    unc_pct = ev.uncertainty * 100.0
    p_color = "#34d399" if prob_pct >= 58.0 else ("#fbbf24" if prob_pct >= 42.0 else "#fb7185")

    parts: list[str] = [
        f"<div style='font-size:13px;font-weight:700;color:#f8fafc;'>"
        f"예측 클리어 확률: <span style='color:{p_color};'>{prob_pct:.1f}%</span> "
        f"<span style='color:#94a3b8;font-size:11px;font-weight:400;'>(±{unc_pct:.1f}% · "
        f"{member_count}명 · 평균 {avg_rarity:.1f}★ · 스펙비용 {total_spec_cost:.1f})</span></div>",
        f"<div style='color:#94a3b8;font-size:11px;margin-top:2px;margin-bottom:6px;'>"
        f"현재 병목 관문: <b style='color:#fbbf24;'>{html.escape(ev.bottleneck_gate_name)}</b> "
        f"(다중 심플렉스 여유도 {ev.bottleneck_margin:+.2f})</div>",
    ]

    for g in ev.gates:
        if not g.active:
            continue
        pct_bar = int(max(4, min(100, round((g.ratio / 1.4) * 100))))
        if g.ratio >= 1.05:
            bar_c, badge = "#22c55e", "통과"
        elif g.ratio >= 0.95:
            bar_c, badge = "#f59e0b", "경계"
        else:
            bar_c, badge = "#ef4444", "부족"
        is_bot = " ◀ 병목" if g.gate_idx == ev.bottleneck_gate_idx else ""
        vert_str = " · ".join(f"{html.escape(ax)}≤{val:g}" for ax, val in g.top_vertices[:2])
        parts.append(
            f"<div style='margin-top:4px;font-size:11px;'>"
            f"<span style='color:#e2e8f0;font-weight:600;'>{html.escape(g.gate_name)}</span> "
            f"<span style='color:{bar_c};font-weight:700;'>{g.ratio:.2f}/1.00 [{badge}]{is_bot}</span>"
            f"<div style='color:#64748b;font-size:10px;'>심플렉스 꼭짓점(필요치): {vert_str}</div>"
            f"<div style='background:#1e293b;height:5px;border-radius:3px;margin-top:2px;'>"
            f"<div style='background:{bar_c};width:{pct_bar}%;height:5px;border-radius:3px;'></div></div>"
            f"</div>"
        )
    return "".join(parts)


# ------------------------------------------------------------------ Background Workers
class _MinSpecWorker(QThread):
    finished_rec = pyqtSignal(int, object)  # seq, MinSpecRecommendation
    failed = pyqtSignal(int, str)

    def __init__(
        self,
        ctrl: ActiveLearningController,
        stage: StageProfile,
        roster: UserRoster,
        seq: int,
        *,
        target_prob: float,
        max_rarity: int | None,
        cost_mode: str = "pure_spec",
    ):
        super().__init__()
        self.ctrl = ctrl
        self.stage = stage
        self.roster = roster
        self.seq = seq
        self.target_prob = target_prob
        self.max_rarity = max_rarity
        self.cost_mode = cost_mode

    def run(self) -> None:
        try:
            rec = self.ctrl.find_min_spec_squad(
                self.stage,
                roster=self.roster,
                target_prob=self.target_prob,
                max_rarity=self.max_rarity,
                cost_mode=self.cost_mode,
                mc_samples=8,
            )
            self.finished_rec.emit(self.seq, rec)
        except Exception as exc:
            self.failed.emit(self.seq, str(exc))


class _ActiveQueryWorker(QThread):
    finished_queries = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(
        self,
        ctrl: ActiveLearningController,
        records: list[ClearRecord],
        roster: UserRoster,
        current_stage: StageProfile | None,
    ):
        super().__init__()
        self.ctrl = ctrl
        self.records = records
        self.roster = roster
        self.current_stage = current_stage

    def run(self) -> None:
        try:
            qs = self.ctrl.generate_experiment_queries(
                self.records,
                roster=self.roster,
                current_stage=self.current_stage,
                top_k=5,
                max_stages=7,
            )
            self.finished_queries.emit(qs)
        except Exception as exc:
            self.failed.emit(str(exc))


class _TrainWorker(QThread):
    finished_train = pyqtSignal(object)  # TrainingSummary
    failed = pyqtSignal(str)

    def __init__(
        self,
        ctrl: ActiveLearningController,
        records: list[ClearRecord],
        roster: UserRoster,
    ):
        super().__init__()
        self.ctrl = ctrl
        self.records = records
        self.roster = roster

    def run(self) -> None:
        try:
            stage_lookup: dict[str, StageProfile] = {}
            for rec in self.records:
                if rec.stage_id in stage_lookup:
                    continue
                try:
                    st = self.ctrl.stage_repo.load_stage(rec.stage_id)
                except Exception:
                    try:
                        st = self.ctrl.stage_repo.load_stage(rec.stage_code)
                    except Exception:
                        continue
                stage_lookup[st.stage_id] = st
                stage_lookup[st.code.lower()] = st
            summary = self.ctrl.model_manager.train_from_records(
                self.records,
                stage_lookup,
                self.ctrl.loadout_by_id,
                roster=self.roster,
                epochs=80,
            )
            self.finished_train.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))


# ------------------------------------------------------------------ Roster Config Dialog
class RosterConfigDialog(QDialog):
    """Editable user roster dialog (default: all operators available at max level)."""

    def __init__(
        self,
        operators: list[OperatorStats],
        roster: UserRoster,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("보유 오퍼레이터 로스터 설정 (테스트 기본값: 전체 최고레벨)")
        self.resize(760, 580)
        self._operators = sorted(operators, key=lambda o: (-o.rarity, o.profession, o.name))
        self._roster = roster.model_copy(deep=True)
        self._filtered: list[OperatorStats] = list(self._operators)
        self._building = False
        self._build_ui()
        self._apply_filter()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        info = QLabel(
            "테스트 단계 기본값은 <b>전체 오퍼레이터 최고레벨</b>입니다. "
            "보유 제한을 켜거나 특정 오퍼레이터의 정예화·레벨을 조정하면 최저 스펙 추천과 실험 요청에 즉시 반영됩니다."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #94a3b8; font-size: 12px;")
        root.addWidget(info)

        opt_row = QHBoxLayout()
        self.chk_restrict = QCheckBox("체크된 보유 오퍼레이터만 추천에 포함")
        self.chk_restrict.setChecked(self._roster.restrict_to_owned)
        self.chk_restrict.toggled.connect(self._on_restrict_toggled)
        opt_row.addWidget(self.chk_restrict)

        self.chk_default_max = QCheckBox("미설정 오퍼레이터 최고레벨 기본 적용")
        self.chk_default_max.setChecked(self._roster.default_max_level)
        opt_row.addWidget(self.chk_default_max)
        opt_row.addStretch(1)
        root.addLayout(opt_row)

        # Search & quick presets
        flt_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("오퍼레이터 이름 검색...")
        self.search_input.textChanged.connect(self._apply_filter)
        flt_row.addWidget(self.search_input, stretch=2)

        self.rarity_combo = QComboBox()
        self.rarity_combo.addItem("전체 성급", 0)
        for r in (6, 5, 4, 3, 2, 1):
            self.rarity_combo.addItem(f"{r}★", r)
        self.rarity_combo.currentIndexChanged.connect(self._apply_filter)
        flt_row.addWidget(self.rarity_combo)

        btn_all_max = QPushButton("전원 최고레벨 초기화")
        btn_all_max.clicked.connect(self._reset_all_max)
        flt_row.addWidget(btn_all_max)

        btn_budget = QPushButton("3~4성 위주 필터")
        btn_budget.clicked.connect(self._preset_budget_only)
        flt_row.addWidget(btn_budget)
        root.addLayout(flt_row)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["보유", "성급", "직군", "이름", "정예화", "레벨"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        root.addWidget(self.table, stretch=1)

        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

    def _on_restrict_toggled(self, checked: bool) -> None:
        self._roster.restrict_to_owned = checked
        self._apply_filter()

    def _reset_all_max(self) -> None:
        self._roster.restrict_to_owned = False
        self._roster.default_max_level = True
        self._roster.entries.clear()
        self.chk_restrict.setChecked(False)
        self.chk_default_max.setChecked(True)
        self._apply_filter()

    def _preset_budget_only(self) -> None:
        self._roster.restrict_to_owned = True
        self._roster.default_max_level = True
        self._roster.entries.clear()
        for op in self._operators:
            if op.rarity in (3, 4):
                self._roster.entries[op.char_id] = RosterEntry(
                    char_id=op.char_id, owned=True, phase=op.max_phase, level=op.max_level
                )
        self.chk_restrict.setChecked(True)
        self._apply_filter()

    def _apply_filter(self) -> None:
        q = self.search_input.text().strip().lower()
        rar = int(self.rarity_combo.currentData() or 0)
        self._filtered = [
            op
            for op in self._operators
            if (rar == 0 or op.rarity == rar)
            and (not q or q in op.name.lower() or q in op.char_id.lower())
        ][:120]

        self._building = True
        self.table.setRowCount(len(self._filtered))
        for r_idx, op in enumerate(self._filtered):
            avail = self._roster.is_available(op.char_id)
            phase, level = self._roster.effective_phase_level(op)

            chk = QCheckBox()
            chk.setChecked(avail)
            chk.toggled.connect(lambda checked, o=op: self._update_entry(o, owned=checked))
            chk_wrap = QWidget()
            cl = QHBoxLayout(chk_wrap)
            cl.setContentsMargins(6, 0, 6, 0)
            cl.setAlignment(Qt.AlignCenter)
            cl.addWidget(chk)
            self.table.setCellWidget(r_idx, 0, chk_wrap)

            it_r = QTableWidgetItem(f"{op.rarity}★")
            it_r.setTextAlignment(Qt.AlignCenter)
            it_r.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(r_idx, 1, it_r)

            it_p = QTableWidgetItem(PROF_KR.get(op.profession, op.profession))
            it_p.setTextAlignment(Qt.AlignCenter)
            it_p.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(r_idx, 2, it_p)

            it_n = QTableWidgetItem(op.name)
            it_n.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(r_idx, 3, it_n)

            p_combo = QComboBox()
            for p_i in range(op.max_phase + 1):
                p_combo.addItem(f"E{p_i}", p_i)
            p_combo.setCurrentIndex(min(phase, op.max_phase))
            self.table.setCellWidget(r_idx, 4, p_combo)

            lv_spin = QSpinBox()
            try:
                max_lv = op.get_phase_spec(phase).max_level
            except ValueError:
                max_lv = op.max_level
            lv_spin.setRange(1, max(1, max_lv))
            lv_spin.setValue(min(level, max_lv))
            self.table.setCellWidget(r_idx, 5, lv_spin)

            def _on_phase_chg(_i: int, o=op, pc=p_combo, ls=lv_spin) -> None:
                if self._building:
                    return
                np_val = int(pc.currentData() or 0)
                try:
                    n_max = o.get_phase_spec(np_val).max_level
                except ValueError:
                    n_max = o.max_level
                ls.blockSignals(True)
                ls.setRange(1, max(1, n_max))
                ls.setValue(n_max)
                ls.blockSignals(False)
                self._update_entry(o, phase=np_val, level=n_max)

            p_combo.currentIndexChanged.connect(_on_phase_chg)
            lv_spin.valueChanged.connect(lambda val, o=op: self._update_entry(o, level=int(val)))
        self._building = False

    def _update_entry(
        self,
        op: OperatorStats,
        *,
        owned: bool | None = None,
        phase: int | None = None,
        level: int | None = None,
    ) -> None:
        if self._building:
            return
        cur_owned = self._roster.is_available(op.char_id)
        cur_p, cur_lv = self._roster.effective_phase_level(op)
        self._roster.entries[op.char_id] = RosterEntry(
            char_id=op.char_id,
            owned=cur_owned if owned is None else owned,
            phase=cur_p if phase is None else phase,
            level=cur_lv if level is None else level,
        )

    def result_roster(self) -> UserRoster:
        self._roster.restrict_to_owned = self.chk_restrict.isChecked()
        self._roster.default_max_level = self.chk_default_max.isChecked()
        return self._roster


# ------------------------------------------------------------------ Clear / Fail Record Dialog
class RecordLogDialog(QDialog):
    """Dialog for recording either Active-Learning feedback OR free-form user clear/fail runs."""

    def __init__(
        self,
        loadouts: list[OperatorLoadout],
        *,
        stage_id: str = "",
        stage_code: str = "",
        initial_members: list[ClearSquadMember] | None = None,
        initial_cleared: bool = True,
        query_id: str = "",
        source: str = "manual",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("실제 플레이 결과 기록 (클리어 성공 / 경계 실패)")
        self.resize(680, 560)
        self._loadouts = loadouts
        self._loadout_by_id = {lo.loadout_id: lo for lo in loadouts}
        self._op_by_char: dict[str, OperatorStats] = {lo.operator.char_id: lo.operator for lo in loadouts}
        self._query_id = query_id
        self._source = source
        self._squad: list[ClearSquadMember] = list(initial_members or [])
        self._stage_id = stage_id
        self._build_ui(stage_code, initial_cleared)
        self._refresh_squad_table()

    def _build_ui(self, stage_code: str, initial_cleared: bool) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        top = QHBoxLayout()
        top.addWidget(QLabel("스테이지 코드:"))
        self.stage_edit = QLineEdit(stage_code)
        self.stage_edit.setPlaceholderText("예: 1-7, 3-8, 7-18, CE-5")
        top.addWidget(self.stage_edit, stretch=1)

        top.addWidget(QLabel("결과:"))
        self.result_combo = QComboBox()
        self.result_combo.addItem("클리어 성공 (상한)", True)
        self.result_combo.addItem("클리어 실패 (경계 하한)", False)
        self.result_combo.setCurrentIndex(0 if initial_cleared else 1)
        self.result_combo.currentIndexChanged.connect(self._on_result_changed)
        top.addWidget(self.result_combo)

        top.addWidget(QLabel("별점:"))
        self.stars_spin = QSpinBox()
        self.stars_spin.setRange(0, 3)
        self.stars_spin.setValue(3 if initial_cleared else 0)
        top.addWidget(self.stars_spin)
        root.addLayout(top)

        fail_row = QHBoxLayout()
        fail_row.addWidget(QLabel("실패 원인 (실패 시 병목 관문 학습):"))
        self.fail_combo = QComboBox()
        for opt in FAIL_REASON_OPTIONS:
            self.fail_combo.addItem(opt or "(선택 안 함)", opt)
        fail_row.addWidget(self.fail_combo, stretch=1)
        self.chk_cm = QCheckBox("강습(CM)")
        fail_row.addWidget(self.chk_cm)
        root.addLayout(fail_row)

        # Operator picker row
        add_box = QFrame()
        add_box.setStyleSheet("QFrame { background:#151c27; border:1px solid #263244; border-radius:6px; }")
        al = QHBoxLayout(add_box)
        al.setContentsMargins(8, 6, 8, 6)
        self.op_search = QLineEdit()
        self.op_search.setPlaceholderText("편성에 추가할 오퍼레이터 검색 (예: 크루스, 스팟, 수수로)...")
        self.op_search.textChanged.connect(self._filter_op_combo)
        al.addWidget(self.op_search, stretch=2)

        self.op_combo = QComboBox()
        self._filter_op_combo("")
        al.addWidget(self.op_combo, stretch=2)

        btn_add = QPushButton("+ 추가")
        btn_add.setObjectName("PrimaryBtn")
        btn_add.clicked.connect(self._add_selected_loadout)
        al.addWidget(btn_add)
        root.addWidget(add_box)

        # Current squad table
        self.sq_table = QTableWidget(0, 6)
        self.sq_table.setHorizontalHeaderLabels(["오퍼레이터", "스킬", "정예화", "레벨", "핵심", "삭제"])
        self.sq_table.verticalHeader().setVisible(False)
        self.sq_table.setAlternatingRowColors(True)
        hdr = self.sq_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, 6):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        root.addWidget(self.sq_table, stretch=1)

        note_row = QHBoxLayout()
        note_row.addWidget(QLabel("메모:"))
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("예: 45초 드론 1기 누수 / 2인 배치로 안정 클리어")
        note_row.addWidget(self.notes_edit, stretch=1)
        root.addLayout(note_row)

        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._validate_and_accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)
        self._on_result_changed()

    def _on_result_changed(self) -> None:
        cleared = bool(self.result_combo.currentData())
        self.fail_combo.setEnabled(not cleared)
        self.stars_spin.setEnabled(cleared)
        if not cleared:
            self.stars_spin.setValue(0)
        elif self.stars_spin.value() == 0:
            self.stars_spin.setValue(3)

    def _filter_op_combo(self, text: str) -> None:
        q = text.strip().lower()
        self.op_combo.clear()
        count = 0
        for lo in self._loadouts:
            if q and q not in lo.operator.name.lower() and q not in lo.loadout_id.lower():
                continue
            self.op_combo.addItem(f"{lo.operator.name} [{lo.skill_short_label}] ({lo.operator.rarity}★)", lo.loadout_id)
            count += 1
            if count >= 40:
                break

    def _add_selected_loadout(self) -> None:
        lid = str(self.op_combo.currentData() or "")
        lo = self._loadout_by_id.get(lid)
        if lo is None:
            return
        if len(self._squad) >= 13:
            QMessageBox.warning(self, "편성 초과", "편성은 최대 13명까지 등록할 수 있습니다.")
            return
        # Replace if same operator already in squad
        self._squad = [m for m in self._squad if m.char_id != lo.operator.char_id]
        self._squad.append(
            ClearSquadMember(
                char_id=lo.operator.char_id,
                skill_slot=lo.skill_slot,
                phase=lo.operator.max_phase,
                level=lo.operator.max_level,
                is_core=False,
            )
        )
        self._refresh_squad_table()

    def _refresh_squad_table(self) -> None:
        self.sq_table.setRowCount(len(self._squad))
        for idx, mem in enumerate(self._squad):
            op = self._op_by_char.get(mem.char_id)
            name = op.name if op else mem.char_id
            max_p = op.max_phase if op else 2
            max_lv = op.max_level if op else 90

            it_n = QTableWidgetItem(name)
            it_n.setFlags(Qt.ItemIsEnabled)
            self.sq_table.setItem(idx, 0, it_n)

            it_s = QTableWidgetItem(f"S{mem.skill_slot}" if mem.skill_slot > 0 else "평타")
            it_s.setTextAlignment(Qt.AlignCenter)
            it_s.setFlags(Qt.ItemIsEnabled)
            self.sq_table.setItem(idx, 1, it_s)

            p_sp = QSpinBox()
            p_sp.setRange(0, max_p)
            p_sp.setValue(min(mem.phase, max_p))
            p_sp.valueChanged.connect(lambda v, i=idx: self._set_member_field(i, phase=int(v)))
            self.sq_table.setCellWidget(idx, 2, p_sp)

            lv_sp = QSpinBox()
            lv_sp.setRange(1, max(1, max_lv))
            lv_sp.setValue(min(mem.level, max_lv))
            lv_sp.valueChanged.connect(lambda v, i=idx: self._set_member_field(i, level=int(v)))
            self.sq_table.setCellWidget(idx, 3, lv_sp)

            c_chk = QCheckBox()
            c_chk.setChecked(mem.is_core)
            c_chk.toggled.connect(lambda b, i=idx: self._set_member_field(i, is_core=bool(b)))
            cw = QWidget()
            cl = QHBoxLayout(cw)
            cl.setContentsMargins(4, 0, 4, 0)
            cl.setAlignment(Qt.AlignCenter)
            cl.addWidget(c_chk)
            self.sq_table.setCellWidget(idx, 4, cw)

            btn_del = QPushButton("×")
            btn_del.setFixedWidth(28)
            btn_del.clicked.connect(lambda _b, i=idx: self._remove_member(i))
            self.sq_table.setCellWidget(idx, 5, btn_del)

    def _set_member_field(self, idx: int, **kwargs) -> None:
        if 0 <= idx < len(self._squad):
            self._squad[idx] = self._squad[idx].model_copy(update=kwargs)

    def _remove_member(self, idx: int) -> None:
        if 0 <= idx < len(self._squad):
            self._squad.pop(idx)
            self._refresh_squad_table()

    def _validate_and_accept(self) -> None:
        if not self.stage_edit.text().strip():
            QMessageBox.warning(self, "입력 필요", "스테이지 코드를 입력해 주세요.")
            return
        if not self._squad:
            QMessageBox.warning(self, "편성 필요", "최소 1명 이상의 오퍼레이터를 추가해 주세요.")
            return
        self.accept()

    def build_record(self, resolved_stage_id: str, resolved_stage_code: str) -> ClearRecord:
        cleared = bool(self.result_combo.currentData())
        return ClearRecord(
            stage_id=resolved_stage_id,
            stage_code=resolved_stage_code,
            squad=self._squad,
            cleared=cleared,
            stars=int(self.stars_spin.value()) if cleared else 0,
            challenge_mode=self.chk_cm.isChecked(),
            fail_reason="" if cleared else str(self.fail_combo.currentData() or ""),
            query_id=self._query_id,
            source=self._source,
            notes=self.notes_edit.text().strip(),
        )


# ------------------------------------------------------------------ Main AI Coach Panel
class MapAiCoachPanel(QWidget):
    """Right-side AI Coach tab inside `MapDetailPage`: Min-Spec, Tile Placements, Active Learning."""

    placements_ready = pyqtSignal(list)  # list[AiPlacementOverlay]
    range_mode_changed = pyqtSignal(str)  # "smart" | "focused" | "off"
    pattern_highlights_ready = pyqtSignal(list)  # list[(r, c)]
    sim_frame_ready = pyqtSignal(object)  # SimFrameSnapshot | None
    tile_focus_requested = pyqtSignal(int, int)
    stage_jump_requested = pyqtSignal(str, list)  # stage_id, list[(r, c, dir, label, role)]
    status_message = pyqtSignal(str)

    def __init__(
        self,
        stage_repo: StageRepository,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.repo = stage_repo
        self.clear_store = ClearRecordStore()
        self.roster_store = UserRosterStore()
        self.roster = self.roster_store.load()

        self.loadout_engine: LoadoutSimilarityEngine | None = None
        self.controller: ActiveLearningController | None = None
        self._init_error: str = ""
        try:
            self.loadout_engine = LoadoutSimilarityEngine.from_artifacts()
            self.controller = ActiveLearningController(self.loadout_engine, self.repo)
        except Exception as exc:
            self._init_error = str(exc)

        self._current_stage: StageProfile | None = None
        self._current_rec: MinSpecRecommendation | None = None
        self._active_placements: list[TilePlacementHint] = []
        self._retreat_policies: dict[tuple[int, int], str] = {}
        self._current_queries: list[ActiveExperimentQuery] = []
        self._pattern_codebook: MapPatternCodebook | None = MapPatternCodebook.load()
        self._current_recon: MapPatternReconstruction | None = None
        self._rec_seq: int = 0
        self._sim_seq: int = 0
        self._auto_sim_after_rec: bool = False
        self._sim_result: BattleSimResult | None = None
        self._sim_frame_idx: int = 0
        self._sim_timer = QTimer(self)
        self._sim_timer.setInterval(120)
        self._sim_timer.timeout.connect(self._on_sim_tick)
        self._rec_worker: _MinSpecWorker | None = None
        self._sim_worker: _BattleSimWorker | None = None
        self._query_worker: _ActiveQueryWorker | None = None
        self._train_worker: _TrainWorker | None = None
        self._cb_worker: _CodebookWorker | None = None

        self._build_ui()
        self._refresh_model_badge()
        self._refresh_records_table()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(6)

        # Header status & action bar
        status_card = QFrame()
        status_card.setStyleSheet(
            "QFrame { background:#151c27; border:1px solid #263244; border-radius:6px; }"
        )
        scl = QVBoxLayout(status_card)
        scl.setContentsMargins(8, 6, 8, 6)
        scl.setSpacing(5)

        self.model_badge = QLabel("모델 상태 로딩 중...")
        self.model_badge.setWordWrap(True)
        self.model_badge.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:600; border:none;")
        scl.addWidget(self.model_badge)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.btn_roster = QPushButton("로스터 설정")
        self.btn_roster.clicked.connect(self.open_roster_dialog)
        btn_row.addWidget(self.btn_roster)

        self.btn_free_log = QPushButton("+ 자유 기록")
        self.btn_free_log.clicked.connect(self.open_free_record_dialog)
        btn_row.addWidget(self.btn_free_log)

        self.btn_retrain = QPushButton("모델 재학습")
        self.btn_retrain.clicked.connect(self.retrain_model)
        btn_row.addWidget(self.btn_retrain)
        scl.addLayout(btn_row)
        root.addWidget(status_card)

        if self._init_error:
            err_lbl = QLabel(f"오퍼레이터 아티팩트 로드 실패: {self._init_error}")
            err_lbl.setWordWrap(True)
            err_lbl.setStyleSheet("color:#fb7185; padding:8px;")
            root.addWidget(err_lbl)
            return

        # 3 sub-tabs
        self.sub_tabs = QTabWidget()
        self.sub_tabs.setStyleSheet(
            "QTabWidget::pane { border: 1px solid #263244; border-radius: 6px; background: #101620; }"
            "QTabBar::tab { background: #151c27; color: #94a3b8; padding: 6px 10px; border: 1px solid #263244; border-bottom: none; border-top-left-radius: 5px; border-top-right-radius: 5px; font-size: 11px; font-weight: 600; }"
            "QTabBar::tab:selected { background: #1e293b; color: #38bdf8; }"
        )

        # --- Sub-tab 1: Current Stage Min-Spec & Tile Placements ---
        t_rec = QWidget()
        trl = QVBoxLayout(t_rec)
        trl.setContentsMargins(6, 6, 6, 6)
        trl.setSpacing(6)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(4)
        self.preset_combo = QComboBox()
        self.preset_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumContentsLength(10)
        self.preset_combo.addItem("최저 스펙 (순수 성능·레어도 무관)", (0.60, None, "pure_spec"))
        self.preset_combo.addItem("육성·획득 접근성 우선 (저성)", (0.58, None, "accessibility"))
        self.preset_combo.addItem("초저성 제한 (≤4★)", (0.55, 4, "accessibility"))
        self.preset_combo.addItem("안정 클리어 (순수 성능)", (0.76, None, "pure_spec"))
        ctrl_row.addWidget(self.preset_combo, stretch=1)

        self.btn_run_rec = QPushButton("최저 스펙 추천")
        self.btn_run_rec.setObjectName("PrimaryBtn")
        self.btn_run_rec.clicked.connect(self.run_min_spec_for_current)
        ctrl_row.addWidget(self.btn_run_rec)

        self.chk_show_place = QCheckBox("맵 배치")
        self.chk_show_place.setChecked(True)
        self.chk_show_place.toggled.connect(self._on_toggle_placements)
        ctrl_row.addWidget(self.chk_show_place)
        trl.addLayout(ctrl_row)

        rng_row = QHBoxLayout()
        rng_row.setSpacing(4)
        rng_lbl = QLabel("공격/스킬 범위:")
        rng_lbl.setStyleSheet("color:#94a3b8; font-size:11px;")
        rng_row.addWidget(rng_lbl)
        self.range_mode_combo = QComboBox()
        self.range_mode_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.range_mode_combo.setMinimumContentsLength(10)
        self.range_mode_combo.addItem("전체 + 선택 대원 강조 (기본+스킬)", "smart")
        self.range_mode_combo.addItem("선택 대원만 (공격+스킬 점선)", "focused")
        self.range_mode_combo.addItem("사거리 숨김", "off")
        self.range_mode_combo.currentIndexChanged.connect(
            lambda _i: self.range_mode_changed.emit(str(self.range_mode_combo.currentData() or "smart"))
        )
        rng_row.addWidget(self.range_mode_combo, stretch=1)
        trl.addLayout(rng_row)

        self.btn_run_sim = QPushButton("▶ 전투 시뮬레이션 실행 (3D 리플레이)")
        self.btn_run_sim.setEnabled(False)
        self.btn_run_sim.setMinimumHeight(30)
        self.btn_run_sim.setToolTip("현재 추천 배치로 실제 웨이브·경로·스킬 기반 0.2초 틱 전투 시뮬레이션 실행")
        self.btn_run_sim.setStyleSheet(
            "QPushButton { background:#0c4a6e; color:#e0f2fe; border:1px solid #38bdf8; border-radius:5px; font-weight:700; padding:5px 10px; } "
            "QPushButton:hover { background:#0369a1; } "
            "QPushButton:disabled { background:#141b25; color:#475569; border-color:#1e293b; }"
        )
        self.btn_run_sim.clicked.connect(self.trigger_or_queue_battle_sim)
        trl.addWidget(self.btn_run_sim)

        # Collapsible Battle Simulation Verdict & Interactive 3D Timeline Player
        self.sim_panel = QFrame()
        self.sim_panel.setVisible(False)
        self.sim_panel.setStyleSheet(
            "QFrame { background:#111c2b; border:1px solid #0284c7; border-radius:6px; }"
        )
        spl = QVBoxLayout(self.sim_panel)
        spl.setContentsMargins(8, 6, 8, 6)
        spl.setSpacing(4)

        sim_top = QHBoxLayout()
        sim_top.setSpacing(4)
        self.sim_verdict_lbl = QLabel("시뮬레이션 대기 중...")
        self.sim_verdict_lbl.setWordWrap(True)
        self.sim_verdict_lbl.setStyleSheet("color:#e0f2fe; font-size:11px; font-weight:700; border:none;")
        sim_top.addWidget(self.sim_verdict_lbl, stretch=1)

        self.btn_sim_close = QPushButton("✕ 종료")
        self.btn_sim_close.setFixedHeight(22)
        self.btn_sim_close.setStyleSheet(
            "QPushButton { background:#1e293b; color:#94a3b8; border:1px solid #334155; font-size:10px; padding:1px 6px; } "
            "QPushButton:hover { color:#f8fafc; border-color:#64748b; }"
        )
        self.btn_sim_close.clicked.connect(self._stop_and_clear_sim)
        sim_top.addWidget(self.btn_sim_close)
        spl.addLayout(sim_top)

        sim_ctrl = QHBoxLayout()
        sim_ctrl.setSpacing(5)
        self.btn_sim_play = QPushButton("▶ 재생")
        self.btn_sim_play.setFixedWidth(68)
        self.btn_sim_play.clicked.connect(self._toggle_sim_play)
        sim_ctrl.addWidget(self.btn_sim_play)

        self.sim_speed_combo = QComboBox()
        self.sim_speed_combo.addItem("1×", 300)
        self.sim_speed_combo.addItem("2×", 150)
        self.sim_speed_combo.addItem("4×", 75)
        self.sim_speed_combo.setCurrentIndex(1)
        self.sim_speed_combo.setFixedWidth(54)
        self.sim_speed_combo.currentIndexChanged.connect(self._on_sim_speed_changed)
        sim_ctrl.addWidget(self.sim_speed_combo)

        self.sim_slider = QSlider(Qt.Horizontal)
        self.sim_slider.setMinimum(0)
        self.sim_slider.setMaximum(0)
        self.sim_slider.valueChanged.connect(self._on_sim_slider_changed)
        sim_ctrl.addWidget(self.sim_slider, stretch=1)

        self.sim_time_lbl = QLabel("0.0s")
        self.sim_time_lbl.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:600; border:none;")
        self.sim_time_lbl.setFixedWidth(74)
        self.sim_time_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        sim_ctrl.addWidget(self.sim_time_lbl)
        spl.addLayout(sim_ctrl)

        self.sim_events_lbl = QLabel("")
        self.sim_events_lbl.setWordWrap(True)
        self.sim_events_lbl.setStyleSheet("color:#94a3b8; font-size:10px; border:none;")
        spl.addWidget(self.sim_events_lbl)
        trl.addWidget(self.sim_panel)

        self.simplex_browser = QTextBrowser()
        self.simplex_browser.setMaximumHeight(215)
        self.simplex_browser.setStyleSheet(
            "QTextBrowser { background:#151c27; border:1px solid #263244; border-radius:6px; padding:6px; font-size:11px; }"
        )
        self.simplex_browser.setHtml(
            "<span style='color:#64748b;'>스테이지를 열면 다중 심플렉스 트랜스포머가 최저 스펙 편성과 배치 위치를 계산합니다.</span>"
        )
        trl.addWidget(self.simplex_browser)

        ord_row = QHBoxLayout()
        ord_row.setSpacing(4)
        ord_lbl = QLabel("배치 순서 · 퇴각 조작:")
        ord_lbl.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:700;")
        ord_row.addWidget(ord_lbl, stretch=1)

        self.btn_ord_up = QPushButton("▲ 먼저")
        self.btn_ord_up.setFixedHeight(22)
        self.btn_ord_up.setToolTip("선택한 오퍼레이터의 배치 순서를 앞당깁니다")
        self.btn_ord_up.clicked.connect(lambda: self._move_selected_deploy_order(-1))
        ord_row.addWidget(self.btn_ord_up)

        self.btn_ord_down = QPushButton("▼ 나중")
        self.btn_ord_down.setFixedHeight(22)
        self.btn_ord_down.setToolTip("선택한 오퍼레이터의 배치 순서를 뒤로 미룹니다 (후배치 어그로 활용)")
        self.btn_ord_down.clicked.connect(lambda: self._move_selected_deploy_order(+1))
        ord_row.addWidget(self.btn_ord_down)

        self.btn_ord_auto = QPushButton("자동 순서")
        self.btn_ord_auto.setFixedHeight(22)
        self.btn_ord_auto.setToolTip("초반 웨이브 도착 시각과 원거리 어그로를 반영해 배치 순서를 자동 정렬합니다")
        self.btn_ord_auto.clicked.connect(self._reset_auto_deploy_order)
        ord_row.addWidget(self.btn_ord_auto)
        trl.addLayout(ord_row)

        self.squad_table = QTableWidget(0, 6)
        self.squad_table.setHorizontalHeaderLabels(["순서", "오퍼레이터", "스펙·DP", "역할", "배치", "퇴각 정책"])
        self.squad_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.squad_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.squad_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.squad_table.setAlternatingRowColors(True)
        self.squad_table.verticalHeader().setVisible(False)
        self.squad_table.cellClicked.connect(self._on_squad_row_clicked)
        shdr = self.squad_table.horizontalHeader()
        shdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        shdr.setSectionResizeMode(1, QHeaderView.Stretch)
        shdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        shdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        shdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        shdr.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        trl.addWidget(self.squad_table, stretch=1)

        fb_row = QHBoxLayout()
        fb_row.setSpacing(6)
        self.btn_mark_clear = QPushButton("✓ 이 편성 성공 기록")
        self.btn_mark_clear.setEnabled(False)
        self.btn_mark_clear.setStyleSheet(
            "QPushButton { background:#14532d; color:#bbf7d0; border:1px solid #22c55e; } "
            "QPushButton:hover { background:#166534; } QPushButton:disabled { background:#141b25; color:#475569; border-color:#1e293b; }"
        )
        self.btn_mark_clear.clicked.connect(lambda: self._log_current_rec(cleared=True))
        fb_row.addWidget(self.btn_mark_clear, stretch=1)

        self.btn_mark_fail = QPushButton("✕ 실패 기록 (하한 학습)")
        self.btn_mark_fail.setEnabled(False)
        self.btn_mark_fail.setStyleSheet(
            "QPushButton { background:#7f1d1d; color:#fecaca; border:1px solid #ef4444; } "
            "QPushButton:hover { background:#991b1b; } QPushButton:disabled { background:#141b25; color:#475569; border-color:#1e293b; }"
        )
        self.btn_mark_fail.clicked.connect(lambda: self._log_current_rec(cleared=False))
        fb_row.addWidget(self.btn_mark_fail, stretch=1)
        trl.addLayout(fb_row)

        self.sub_tabs.addTab(t_rec, "최저 스펙 · 배치")

        # --- Sub-tab 2: Active Learning Experiment Queue ---
        t_al = QWidget()
        tal = QVBoxLayout(t_al)
        tal.setContentsMargins(6, 6, 6, 6)
        tal.setSpacing(6)

        al_top = QHBoxLayout()
        al_desc = QLabel("모델 경계면(P≈50%)을 가장 빨리 좁힐 플레이 실험 요청")
        al_desc.setWordWrap(True)
        al_desc.setStyleSheet("color:#94a3b8; font-size:11px;")
        al_top.addWidget(al_desc, stretch=1)

        self.btn_refresh_al = QPushButton("요청 계산")
        self.btn_refresh_al.setObjectName("PrimaryBtn")
        self.btn_refresh_al.clicked.connect(self.refresh_active_queries)
        al_top.addWidget(self.btn_refresh_al)
        tal.addLayout(al_top)

        self.al_scroll = QScrollArea()
        self.al_scroll.setWidgetResizable(True)
        self.al_container = QWidget()
        self.al_layout = QVBoxLayout(self.al_container)
        self.al_layout.setContentsMargins(0, 0, 0, 0)
        self.al_layout.setSpacing(6)
        self.al_layout.addWidget(
            QLabel("<span style='color:#64748b;'>'요청 계산' 버튼을 누르면 지금 가장 가치 있는 실험 스테이지·편성을 추천합니다.</span>")
        )
        self.al_layout.addStretch(1)
        self.al_scroll.setWidget(self.al_container)
        tal.addWidget(self.al_scroll, stretch=1)

        self.sub_tabs.addTab(t_al, "능동 학습 요청")

        # --- Sub-tab 3: Cumulative Records ---
        t_log = QWidget()
        tll = QVBoxLayout(t_log)
        tll.setContentsMargins(6, 6, 6, 6)
        tll.setSpacing(6)

        log_btns = QHBoxLayout()
        btn_imp = QPushButton("JSON 임포트")
        btn_imp.clicked.connect(self._import_records_json)
        log_btns.addWidget(btn_imp)

        btn_del = QPushButton("선택 삭제")
        btn_del.clicked.connect(self._delete_selected_record)
        log_btns.addWidget(btn_del)

        btn_reset_m = QPushButton("모델 초기화")
        btn_reset_m.clicked.connect(self._reset_model)
        log_btns.addWidget(btn_reset_m)
        tll.addLayout(log_btns)

        self.rec_table = QTableWidget(0, 5)
        self.rec_table.setHorizontalHeaderLabels(["스테이지", "결과", "편성", "원인/출처", "ID"])
        self.rec_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.rec_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.rec_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.rec_table.setAlternatingRowColors(True)
        self.rec_table.verticalHeader().setVisible(False)
        rhdr = self.rec_table.horizontalHeader()
        rhdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        rhdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        rhdr.setSectionResizeMode(2, QHeaderView.Stretch)
        rhdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        rhdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        tll.addWidget(self.rec_table, stretch=1)

        self.sub_tabs.addTab(t_log, "누적 기록")

        # --- Sub-tab 4: Spatial 3x3 Pattern Codebook & Unseen-Map Inference ---
        t_pat = QWidget()
        tpl = QVBoxLayout(t_pat)
        tpl.setContentsMargins(6, 6, 6, 6)
        tpl.setSpacing(6)

        pat_top = QHBoxLayout()
        pat_top.setSpacing(4)
        self.pat_status_lbl = QLabel("코드북 상태 확인 중...")
        self.pat_status_lbl.setStyleSheet("color:#94a3b8; font-size:11px;")
        pat_top.addWidget(self.pat_status_lbl, stretch=1)

        self.btn_rebuild_cb = QPushButton("코드북 재학습")
        self.btn_rebuild_cb.clicked.connect(lambda: self._load_or_build_codebook(force=True))
        pat_top.addWidget(self.btn_rebuild_cb)
        tpl.addLayout(pat_top)

        pat_act = QHBoxLayout()
        pat_act.setSpacing(4)
        self.btn_pat_infer = QPushButton("패턴만으로 신규 맵 편성 추론")
        self.btn_pat_infer.setObjectName("PrimaryBtn")
        self.btn_pat_infer.clicked.connect(self._run_pattern_only_inference)
        pat_act.addWidget(self.btn_pat_infer, stretch=1)

        self.btn_pat_clear_hl = QPushButton("패턴 강조 해제")
        self.btn_pat_clear_hl.clicked.connect(lambda: self.pattern_highlights_ready.emit([]))
        pat_act.addWidget(self.btn_pat_clear_hl)
        tpl.addLayout(pat_act)

        self.pat_summary_browser = QTextBrowser()
        self.pat_summary_browser.setMaximumHeight(135)
        self.pat_summary_browser.setStyleSheet(
            "QTextBrowser { background:#151c27; border:1px solid #263244; border-radius:6px; padding:6px; font-size:11px; }"
        )
        self.pat_summary_browser.setHtml(
            "<span style='color:#64748b;'>스테이지를 열면 3×3 타일 조각을 대표 패턴 코드북으로 압축 재해석합니다.</span>"
        )
        tpl.addWidget(self.pat_summary_browser)

        m_lbl = QLabel("이 맵을 구성하는 주요 3×3 전술 패턴 (클릭 시 3D 맵에서 위치 강조)")
        m_lbl.setStyleSheet("color:#e879f9; font-size:11px; font-weight:700;")
        tpl.addWidget(m_lbl)

        self.motif_table = QTableWidget(0, 4)
        self.motif_table.setHorizontalHeaderLabels(["3×3", "패턴 이름", "비중", "추천 역할"])
        self.motif_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.motif_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.motif_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.motif_table.setAlternatingRowColors(True)
        self.motif_table.verticalHeader().setVisible(False)
        self.motif_table.cellClicked.connect(self._on_motif_row_clicked)
        mhdr = self.motif_table.horizontalHeader()
        mhdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        mhdr.setSectionResizeMode(1, QHeaderView.Stretch)
        mhdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        mhdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        tpl.addWidget(self.motif_table, stretch=3)

        sim_lbl = QLabel("패턴 조합이 가장 비슷한 기존 맵 (더블클릭 시 해당 맵으로 이동)")
        sim_lbl.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:700;")
        tpl.addWidget(sim_lbl)

        self.sim_stage_table = QTableWidget(0, 3)
        self.sim_stage_table.setHorizontalHeaderLabels(["스테이지", "유사도", "공유 핵심 패턴"])
        self.sim_stage_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.sim_stage_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.sim_stage_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.sim_stage_table.setAlternatingRowColors(True)
        self.sim_stage_table.verticalHeader().setVisible(False)
        self.sim_stage_table.setMaximumHeight(130)
        self.sim_stage_table.cellDoubleClicked.connect(self._on_sim_stage_double_clicked)
        smhdr = self.sim_stage_table.horizontalHeader()
        smhdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        smhdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        smhdr.setSectionResizeMode(2, QHeaderView.Stretch)
        tpl.addWidget(self.sim_stage_table, stretch=2)

        self.sub_tabs.addTab(t_pat, "맵 패턴 분석")
        root.addWidget(self.sub_tabs, stretch=1)
        self._update_codebook_status_label()

    # ------------------------------------------------------------------ Public Hooks
    def set_stage(self, stage: StageProfile | None, *, auto_recommend: bool = True) -> None:
        self._stop_and_clear_sim()
        self._current_stage = stage
        self._current_rec = None
        self._active_placements = []
        self._retreat_policies = {}
        self.squad_table.setRowCount(0)
        self.btn_mark_clear.setEnabled(False)
        self.btn_mark_fail.setEnabled(False)
        self.btn_run_sim.setEnabled(stage is not None)
        if stage is None or self.controller is None:
            return
        self.pattern_highlights_ready.emit([])
        self._refresh_pattern_analysis_for_current()
        if auto_recommend:
            self.run_min_spec_for_current()

    def _refresh_model_badge(self) -> None:
        records = self.clear_store.load_all()
        clears = sum(1 for r in records if r.cleared)
        fails = len(records) - clears
        roster_mode = (
            f"보유 필터 ON({sum(1 for e in self.roster.entries.values() if e.owned)}명)"
            if self.roster.restrict_to_owned
            else "전체 최고레벨(기본)"
        )
        if self.controller is None:
            self.model_badge.setText("오퍼레이터 아티팩트 없음")
            return
        mm = self.controller.model_manager
        if mm.trained_record_count > 0:
            self.model_badge.setText(
                f"심플렉스 트랜스포머 학습됨 · 기록 {len(records)}건 (성공 {clears}/실패 {fails} · "
                f"적합도 {mm.last_accuracy*100:.0f}%) · 로스터: {roster_mode}"
            )
        else:
            self.model_badge.setText(
                f"심플렉스 트랜스포머 [물리 초기값] · 기록 {len(records)}건 (성공 {clears}/실패 {fails}) · 로스터: {roster_mode}"
            )

    # ------------------------------------------------------------------ Min-Spec Recommendation
    def run_min_spec_for_current(self) -> None:
        if self._current_stage is None or self.controller is None:
            return
        self._rec_seq += 1
        seq = self._rec_seq
        target_prob, max_rarity, cost_mode = self.preset_combo.currentData() or (0.60, None, "pure_spec")
        self.btn_run_rec.setEnabled(False)
        self.simplex_browser.setHtml(
            f"<span style='color:#7dd3fc;'>[{html.escape(self._current_stage.code)}] 다중 심플렉스 최저 스펙 편성 & 배치 위치 계산 중...</span>"
        )
        worker = _MinSpecWorker(
            self.controller,
            self._current_stage,
            self.roster,
            seq,
            target_prob=float(target_prob),
            max_rarity=max_rarity,
            cost_mode=str(cost_mode),
        )
        worker.finished_rec.connect(self._on_min_spec_ready)
        worker.failed.connect(self._on_min_spec_failed)
        self._rec_worker = worker
        worker.start()

    def _on_min_spec_ready(self, seq: int, rec: MinSpecRecommendation) -> None:
        if seq != self._rec_seq:
            return
        self._stop_and_clear_sim()
        self.btn_run_rec.setEnabled(True)
        self._current_rec = rec
        if self._current_stage is not None and rec.placements:
            self._active_placements = compute_default_deploy_order(
                self._current_stage,
                rec.placements,
                stage_repo=self.repo,
                roster=self.roster,
            )
        else:
            self._active_placements = list(rec.placements)
        self._retreat_policies = {}
        self.btn_mark_clear.setEnabled(True)
        self.btn_mark_fail.setEnabled(True)
        self.btn_run_sim.setEnabled(bool(self._active_placements))

        self.simplex_browser.setHtml(
            format_simplex_dashboard_html(
                rec.evaluation,
                total_spec_cost=rec.total_spec_cost,
                member_count=len(rec.members),
                avg_rarity=rec.avg_rarity,
            )
        )
        self._populate_squad_table()

        if self.chk_show_place.isChecked():
            self.placements_ready.emit(placements_to_canvas_tuples(self._active_placements))
        self.status_message.emit(
            f"[{rec.stage_code}] 최저 스펙 추천 완료: {len(rec.members)}명 · 예측 {rec.evaluation.clear_prob*100:.0f}%"
        )
        if self._auto_sim_after_rec:
            self._auto_sim_after_rec = False
            if self._active_placements:
                self.run_battle_sim_for_current()

    def _populate_squad_table(self, *, select_rc: tuple[int, int] | None = None) -> None:
        """Render `_active_placements` in exact deploy order with inline retreat policy selectors."""
        rows_cnt = self._current_stage.tiles.rows if self._current_stage else 0
        mem_by_lid = (
            {m.loadout.loadout_id: m for m in self._current_rec.members}
            if self._current_rec is not None
            else {}
        )
        # Group tokens right after their owning operator while preserving operator deploy order
        ops_in_order = [p for p in self._active_placements if not p.is_token]
        tok_by_owner: dict[tuple[int, int], list[TilePlacementHint]] = {}
        orphan_toks: list[TilePlacementHint] = []
        for p in self._active_placements:
            if p.is_token:
                if p.owner_rc is not None:
                    tok_by_owner.setdefault(p.owner_rc, []).append(p)
                else:
                    orphan_toks.append(p)

        # (cols_5, rc_data, is_tok, tooltip)
        table_rows: list[tuple[list[str], tuple[int, int], bool, str]] = []
        order_num = 0
        for p in ops_in_order:
            order_num += 1
            op = p.loadout.operator
            sk = f"S{p.loadout.skill_slot}" if p.loadout.skill_slot > 0 else "평타"
            m = mem_by_lid.get(p.loadout.loadout_id)
            spec_str = f"{sk} · DP{op.cost}" if m is None else f"{sk} · DP{op.cost}"
            u_row = max(0, (rows_cnt - 1) - p.row) if rows_cnt else p.row
            pos_txt = f"({p.col},{u_row}) {DIR_LABELS[p.direction % 4].split()[0]}"
            table_rows.append(
                (
                    [f"#{order_num}", f"{op.name}", spec_str, p.role_tag, pos_txt],
                    (p.row, p.col),
                    False,
                    f"{op.name} ({op.rarity}★) {sk} · 배치 이유: {p.reason}",
                )
            )
            for tp in tok_by_owner.get((p.row, p.col), []):
                u_row_t = max(0, (rows_cnt - 1) - tp.row) if rows_cnt else tp.row
                pos_t = f"({tp.col},{u_row_t}) {DIR_LABELS[tp.direction % 4].split()[0]}"
                num_t = f" #{tp.token_index}" if tp.token_total > 1 else ""
                slot_t = "배치-1" if tp.uses_deploy_limit else "배치0"
                table_rows.append(
                    (
                        ["↳", f"  {tp.token_name}{num_t}", slot_t, tp.role_tag, pos_t],
                        (tp.row, tp.col),
                        True,
                        tp.reason,
                    )
                )

        for tp in orphan_toks:
            u_row_t = max(0, (rows_cnt - 1) - tp.row) if rows_cnt else tp.row
            pos_t = f"({tp.col},{u_row_t}) {DIR_LABELS[tp.direction % 4].split()[0]}"
            slot_t = "배치-1" if tp.uses_deploy_limit else "배치0"
            table_rows.append(
                (["↳", f"  {tp.token_name}", slot_t, tp.role_tag, pos_t], (tp.row, tp.col), True, tp.reason)
            )

        self.squad_table.setRowCount(len(table_rows))
        sel_row_idx = -1
        for r_idx, (vals, rc_data, is_tok_row, tip) in enumerate(table_rows):
            if select_rc is not None and rc_data == select_rc:
                sel_row_idx = r_idx
            for c_idx, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setToolTip(tip)
                if c_idx in (0, 2, 3, 4):
                    it.setTextAlignment(Qt.AlignCenter)
                if c_idx == 0 and not is_tok_row:
                    it.setForeground(QColor("#38bdf8"))
                if is_tok_row:
                    it.setForeground(QColor("#2dd4bf") if vals[3] != "함정" else QColor("#fb923c"))
                it.setData(Qt.UserRole, rc_data)
                self.squad_table.setItem(r_idx, c_idx, it)

            if is_tok_row:
                tok_it = QTableWidgetItem("소환연동")
                tok_it.setTextAlignment(Qt.AlignCenter)
                tok_it.setForeground(QColor("#64748b"))
                tok_it.setData(Qt.UserRole, rc_data)
                self.squad_table.setItem(r_idx, 5, tok_it)
            else:
                cb = QComboBox()
                cb.setStyleSheet("QComboBox { font-size:11px; padding:1px 4px; }")
                cur_pol = self._retreat_policies.get(rc_data, "auto")
                cur_i = 0
                for idx_p, (p_key, p_lbl) in enumerate(RETREAT_POLICY_OPTIONS):
                    cb.addItem(p_lbl, p_key)
                    if p_key == cur_pol:
                        cur_i = idx_p
                cb.setCurrentIndex(cur_i)
                cb.currentIndexChanged.connect(
                    lambda _i, rc=rc_data, box=cb: self._on_retreat_policy_changed(rc, str(box.currentData() or "auto"))
                )
                self.squad_table.setCellWidget(r_idx, 5, cb)

        if sel_row_idx >= 0:
            self.squad_table.selectRow(sel_row_idx)

    def _on_retreat_policy_changed(self, rc: tuple[int, int], policy: str) -> None:
        self._retreat_policies[rc] = policy

    def _move_selected_deploy_order(self, delta: int) -> None:
        row = self.squad_table.currentRow()
        if row < 0 or not self._active_placements:
            return
        it = self.squad_table.item(row, 0)
        if it is None:
            return
        rc = it.data(Qt.UserRole)
        if not isinstance(rc, tuple):
            return

        ops = [p for p in self._active_placements if not p.is_token]
        toks = [p for p in self._active_placements if p.is_token]
        idx = next((i for i, p in enumerate(ops) if (p.row, p.col) == rc), -1)
        if idx < 0:
            return
        nxt = idx + delta
        if not (0 <= nxt < len(ops)):
            return
        ops[idx], ops[nxt] = ops[nxt], ops[idx]

        # Rebuild flat list keeping each owner's tokens immediately after their owner
        rebuilt: list[TilePlacementHint] = []
        used_toks: set[int] = set()
        for op_p in ops:
            rebuilt.append(op_p)
            for ti, tp in enumerate(toks):
                if ti not in used_toks and tp.owner_rc == (op_p.row, op_p.col):
                    rebuilt.append(tp)
                    used_toks.add(ti)
        for ti, tp in enumerate(toks):
            if ti not in used_toks:
                rebuilt.append(tp)

        self._active_placements = rebuilt
        self._populate_squad_table(select_rc=rc)
        self.status_message.emit(
            f"배치 순서 변경: {ops[nxt].loadout.operator.name} → #{nxt + 1}번 (시뮬레이션 재실행으로 결과 비교 가능)"
        )

    def _reset_auto_deploy_order(self) -> None:
        if self._current_stage is None or not self._active_placements:
            return
        self._active_placements = compute_default_deploy_order(
            self._current_stage,
            self._active_placements,
            stage_repo=self.repo,
            roster=self.roster,
        )
        self._populate_squad_table()
        self.status_message.emit("초반 웨이브·어그로 기준 자동 배치 순서로 복원했습니다.")

    def _on_min_spec_failed(self, seq: int, err: str) -> None:
        if seq != self._rec_seq:
            return
        self.btn_run_rec.setEnabled(True)
        self.simplex_browser.setHtml(f"<span style='color:#fb7185;'>추천 계산 오류: {html.escape(err)}</span>")

    def _on_toggle_placements(self, checked: bool) -> None:
        if checked and self._current_rec is not None:
            self.placements_ready.emit(placements_to_canvas_tuples(self._current_rec.placements))
        else:
            self.placements_ready.emit([])

    def _on_squad_row_clicked(self, row: int, _col: int) -> None:
        it = self.squad_table.item(row, 0)
        if it is None:
            return
        rc = it.data(Qt.UserRole)
        if isinstance(rc, tuple) and len(rc) == 2:
            self.tile_focus_requested.emit(int(rc[0]), int(rc[1]))

    # ------------------------------------------------------------------ Active Learning Queue
    def refresh_active_queries(self) -> None:
        if self.controller is None:
            return
        self.btn_refresh_al.setEnabled(False)
        self.btn_refresh_al.setText("계산 중...")
        records = self.clear_store.load_all()
        worker = _ActiveQueryWorker(self.controller, records, self.roster, self._current_stage)
        worker.finished_queries.connect(self._on_queries_ready)
        worker.failed.connect(self._on_queries_failed)
        self._query_worker = worker
        worker.start()

    def _on_queries_ready(self, queries: list[ActiveExperimentQuery]) -> None:
        self.btn_refresh_al.setEnabled(True)
        self.btn_refresh_al.setText("요청 계산")
        self._current_queries = queries

        while self.al_layout.count():
            item = self.al_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not queries:
            self.al_layout.addWidget(QLabel("<span style='color:#94a3b8;'>현재 생성된 실험 요청이 없습니다.</span>"))
            self.al_layout.addStretch(1)
            return

        for idx, q in enumerate(queries, start=1):
            card = QFrame()
            card.setStyleSheet(
                "QFrame { background:#151c27; border:1px solid #263244; border-radius:6px; }"
            )
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 7, 8, 7)
            cl.setSpacing(4)

            sq_txt = " · ".join(
                f"{m.loadout.operator.name}(S{m.loadout.skill_slot})" for m in q.members
            )
            header = QLabel(
                f"<b style='color:#38bdf8;'>#{idx} [{html.escape(q.stage_code)}] {html.escape(q.stage_name)}</b> "
                f"<span style='color:#fbbf24;font-size:11px;'>[{html.escape(q.probe_kind)}]</span> "
                f"<span style='color:#94a3b8;font-size:10px;'>정보이득 {q.info_gain:.2f}</span>"
            )
            header.setWordWrap(True)
            header.setStyleSheet("border:none;")
            cl.addWidget(header)

            body = QLabel(
                f"<div style='color:#e2e8f0;font-size:11px;'><b>요청 편성 ({len(q.members)}명):</b> {html.escape(sq_txt)}</div>"
                f"<div style='color:#94a3b8;font-size:10px;margin-top:2px;'>{html.escape(q.reason_kr)}</div>"
            )
            body.setWordWrap(True)
            body.setStyleSheet("border:none;")
            cl.addWidget(body)

            act = QHBoxLayout()
            act.setSpacing(4)
            btn_view = QPushButton("맵·배치 보기")
            btn_view.clicked.connect(
                lambda _b, qq=q: self.stage_jump_requested.emit(
                    qq.stage_id, placements_to_canvas_tuples(qq.placements)
                )
            )
            act.addWidget(btn_view)

            btn_ok = QPushButton("✓ 성공 보고")
            btn_ok.setStyleSheet("QPushButton { background:#14532d; color:#bbf7d0; border:1px solid #22c55e; padding:3px 8px; }")
            btn_ok.clicked.connect(lambda _b, qq=q: self._log_query_result(qq, cleared=True))
            act.addWidget(btn_ok)

            btn_no = QPushButton("✕ 실패 보고")
            btn_no.setStyleSheet("QPushButton { background:#7f1d1d; color:#fecaca; border:1px solid #ef4444; padding:3px 8px; }")
            btn_no.clicked.connect(lambda _b, qq=q: self._log_query_result(qq, cleared=False))
            act.addWidget(btn_no)
            cl.addLayout(act)

            self.al_layout.addWidget(card)
        self.al_layout.addStretch(1)
        self.status_message.emit(f"능동 학습 실험 요청 {len(queries)}건 갱신 완료")

    def _on_queries_failed(self, err: str) -> None:
        self.btn_refresh_al.setEnabled(True)
        self.btn_refresh_al.setText("요청 계산")
        self.status_message.emit(f"실험 요청 생성 실패: {err}")

    # ------------------------------------------------------------------ Logging & Training
    def _log_current_rec(self, *, cleared: bool) -> None:
        if self._current_rec is None or self.loadout_engine is None:
            return
        members = [m.to_clear_member() for m in self._current_rec.members]
        self._open_record_dialog_and_save(
            stage_id=self._current_rec.stage_id,
            stage_code=self._current_rec.stage_code,
            initial_members=members,
            initial_cleared=cleared,
            query_id="",
            source="min_spec_eval",
        )

    def _log_query_result(self, q: ActiveExperimentQuery, *, cleared: bool) -> None:
        if self.loadout_engine is None:
            return
        members = [m.to_clear_member() for m in q.members]
        self._open_record_dialog_and_save(
            stage_id=q.stage_id,
            stage_code=q.stage_code,
            initial_members=members,
            initial_cleared=cleared,
            query_id=q.query_id,
            source="active_query",
        )

    def open_free_record_dialog(self) -> None:
        if self.loadout_engine is None:
            return
        st = self._current_stage
        self._open_record_dialog_and_save(
            stage_id=st.stage_id if st else "",
            stage_code=st.code if st else "",
            initial_members=[],
            initial_cleared=True,
            query_id="",
            source="manual",
        )

    def _open_record_dialog_and_save(
        self,
        *,
        stage_id: str,
        stage_code: str,
        initial_members: list[ClearSquadMember],
        initial_cleared: bool,
        query_id: str,
        source: str,
    ) -> None:
        if self.loadout_engine is None:
            return
        dlg = RecordLogDialog(
            self.loadout_engine.bundle.loadouts,
            stage_id=stage_id,
            stage_code=stage_code,
            initial_members=initial_members,
            initial_cleared=initial_cleared,
            query_id=query_id,
            source=source,
            parent=self,
        )
        if dlg.exec_() != QDialog.Accepted:
            return

        entered = dlg.stage_edit.text().strip()
        resolved_id = stage_id or entered
        resolved_code = entered
        try:
            st = self.repo.load_stage(entered)
            resolved_id = st.stage_id
            resolved_code = st.code
        except Exception:
            pass

        rec = dlg.build_record(resolved_id, resolved_code)
        self.clear_store.add(rec)
        self._refresh_records_table()
        self.status_message.emit(
            f"[{rec.stage_code}] {'클리어 성공' if rec.cleared else '실패(경계 하한)'} 기록 저장 완료 — 모델 자동 재학습 시작..."
        )
        self.retrain_model()

    def open_roster_dialog(self) -> None:
        if self.loadout_engine is None:
            return
        # Extract unique OperatorStats from loadout bundle
        seen: dict[str, OperatorStats] = {}
        for lo in self.loadout_engine.bundle.loadouts:
            seen[lo.operator.char_id] = lo.operator
        dlg = RosterConfigDialog(list(seen.values()), self.roster, parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return
        self.roster = dlg.result_roster()
        self.roster_store.save(self.roster)
        if self.controller is not None:
            self.controller.clear_cache()
        self._refresh_model_badge()
        self.status_message.emit("보유 오퍼레이터 로스터 저장 완료")
        if self._current_stage is not None:
            self.run_min_spec_for_current()

    def retrain_model(self) -> None:
        if self.controller is None:
            return
        records = self.clear_store.load_all()
        if not records:
            self.controller.model_manager.reset_to_physics_prior()
            self._refresh_model_badge()
            self.status_message.emit("누적 기록이 없어 물리 초기값으로 유지됩니다.")
            return
        self.btn_retrain.setEnabled(False)
        self.btn_retrain.setText("학습 중...")
        worker = _TrainWorker(self.controller, records, self.roster)
        worker.finished_train.connect(self._on_train_finished)
        worker.failed.connect(self._on_train_failed)
        self._train_worker = worker
        worker.start()

    def _on_train_finished(self, summary: TrainingSummary) -> None:
        self.btn_retrain.setEnabled(True)
        self.btn_retrain.setText("모델 재학습")
        self._refresh_model_badge()
        self.status_message.emit(
            f"심플렉스 트랜스포머 학습 완료 ({summary.real_record_count}건 · "
            f"적합도 {summary.real_accuracy*100:.0f}% · loss {summary.final_loss:.3f})"
        )
        if self._current_stage is not None:
            self.run_min_spec_for_current()
        if self._current_queries:
            self.refresh_active_queries()

    def _on_train_failed(self, err: str) -> None:
        self.btn_retrain.setEnabled(True)
        self.btn_retrain.setText("모델 재학습")
        self.status_message.emit(f"모델 학습 실패: {err}")

    def _refresh_records_table(self) -> None:
        records = list(reversed(self.clear_store.load_all()))
        op_names = (
            {lo.operator.char_id: lo.operator.name for lo in self.loadout_engine.bundle.loadouts}
            if self.loadout_engine is not None
            else {}
        )
        self.rec_table.setRowCount(len(records))
        for r_idx, rec in enumerate(records):
            sq_txt = ", ".join(
                f"{op_names.get(m.char_id, m.char_id)} S{m.skill_slot}" for m in rec.squad
            )
            res_txt = f"성공 ({rec.stars}★)" if rec.cleared else "실패 (하한)"
            meta_txt = rec.fail_reason or rec.source
            vals = [rec.stage_code, res_txt, sq_txt, meta_txt, rec.record_id]
            for c_idx, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                if c_idx == 1:
                    it.setTextAlignment(Qt.AlignCenter)
                    it.setForeground(QColor("#34d399") if rec.cleared else QColor("#fb7185"))
                self.rec_table.setItem(r_idx, c_idx, it)
        self._refresh_model_badge()

    def _import_records_json(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "클리어/실패 기록 JSON 선택", "", "JSON Files (*.json *.jsonl);;All Files (*)"
        )
        if not path_str:
            return
        try:
            added = self.clear_store.import_json(Path(path_str))
            self._refresh_records_table()
            self.status_message.emit(f"기록 {added}건 임포트 완료 — 모델 재학습 시작")
            self.retrain_model()
        except Exception as exc:
            QMessageBox.warning(self, "임포트 실패", str(exc))

    def _delete_selected_record(self) -> None:
        row = self.rec_table.currentRow()
        if row < 0:
            return
        rid_item = self.rec_table.item(row, 4)
        if rid_item is None:
            return
        rid = rid_item.text().strip()
        if self.clear_store.delete(rid):
            self._refresh_records_table()
            self.retrain_model()

    def _reset_model(self) -> None:
        if self.controller is None:
            return
        self.controller.model_manager.reset_to_physics_prior()
        self._refresh_model_badge()
        if self._current_stage is not None:
            self.run_min_spec_for_current()
        self.status_message.emit("트랜스포머 가중치를 물리 초기값으로 초기화했습니다.")

    # ------------------------------------------------------------------ 3x3 Pattern Compression & Inference
    def _update_codebook_status_label(self) -> None:
        if self._pattern_codebook is None:
            self.pat_status_lbl.setText("코드북 미생성 — '코드북 재학습'을 누르세요")
        else:
            cb = self._pattern_codebook
            self.pat_status_lbl.setText(
                f"코드북: {len(cb.corpus_stage_ids)}개 맵 압축 · {cb.k}개 대표 3×3 패턴"
            )

    def _load_or_build_codebook(self, *, force: bool = False) -> None:
        self.btn_rebuild_cb.setEnabled(False)
        self.btn_rebuild_cb.setText("압축 중...")
        worker = _CodebookWorker(self.repo, force_rebuild=force)
        worker.finished_cb.connect(self._on_codebook_ready)
        worker.failed.connect(self._on_codebook_failed)
        self._cb_worker = worker
        worker.start()

    def _on_codebook_ready(self, cb: MapPatternCodebook) -> None:
        self.btn_rebuild_cb.setEnabled(True)
        self.btn_rebuild_cb.setText("코드북 재학습")
        self._pattern_codebook = cb
        self._update_codebook_status_label()
        self._refresh_pattern_analysis_for_current()
        self.status_message.emit(
            f"맵 타일 패턴 코드북 구축 완료 ({len(cb.corpus_stage_ids)}개 맵 → {cb.k}개 대표 3×3 패턴)"
        )

    def _on_codebook_failed(self, err: str) -> None:
        self.btn_rebuild_cb.setEnabled(True)
        self.btn_rebuild_cb.setText("코드북 재학습")
        self.status_message.emit(f"패턴 코드북 생성 실패: {err}")

    def _refresh_pattern_analysis_for_current(self) -> None:
        if self._current_stage is None:
            return
        if self._pattern_codebook is None:
            self._load_or_build_codebook(force=False)
            return
        cb = self._pattern_codebook
        recon = cb.reconstruct_map(self._current_stage, top_motifs=8, top_similar_stages=5)
        self._current_recon = recon

        fid_pct = recon.reconstruction_fidelity * 100.0
        fid_c = "#34d399" if fid_pct >= 70.0 else ("#fbbf24" if fid_pct >= 55.0 else "#fb7185")
        dom_names = " · ".join(html.escape(d.motif.name_kr) for d in recon.dominant_motifs[:3])
        self.pat_summary_browser.setHtml(
            f"<div style='font-size:12px;font-weight:700;color:#f8fafc;'>"
            f"[{html.escape(recon.stage_code)}] 3×3 패턴 압축 재해석 "
            f"<span style='color:{fid_c};'>(재현율 {fid_pct:.1f}%)</span></div>"
            f"<div style='color:#94a3b8;font-size:11px;margin-top:3px;'>"
            f"추출된 3×3 유효 패치 <b>{recon.total_patches}개</b>를 기존 <b>{cb.k}개 대표 패턴</b>의 조합으로 재구성했습니다.</div>"
            f"<div style='color:#e2e8f0;font-size:11px;margin-top:4px;'>"
            f"<b>핵심 패턴 조합:</b> {dom_names or '없음'}</div>"
        )

        # Populate motif breakdown table with miniature 3x3 icons
        self.motif_table.setRowCount(len(recon.dominant_motifs))
        for r_idx, d in enumerate(recon.dominant_motifs):
            m = d.motif
            it_icon = QTableWidgetItem()
            it_icon.setIcon(_make_motif_icon(m.preview_grid, cell_px=8))
            it_icon.setToolTip(m.description_kr)
            it_icon.setData(Qt.UserRole, d.matched_centers)
            self.motif_table.setItem(r_idx, 0, it_icon)

            it_name = QTableWidgetItem(m.name_kr)
            it_name.setToolTip(m.description_kr)
            self.motif_table.setItem(r_idx, 1, it_name)

            it_pct = QTableWidgetItem(f"{d.share_ratio*100:.0f}% ({d.patch_count})")
            it_pct.setTextAlignment(Qt.AlignCenter)
            self.motif_table.setItem(r_idx, 2, it_pct)

            it_role = QTableWidgetItem(m.tactical_role_hint)
            self.motif_table.setItem(r_idx, 3, it_role)

        # Populate structurally similar known stages table
        self.sim_stage_table.setRowCount(len(recon.similar_stages))
        for r_idx, sim in enumerate(recon.similar_stages):
            it_st = QTableWidgetItem(f"{sim.stage_code} {sim.stage_name}")
            it_st.setData(Qt.UserRole, sim.stage_id)
            self.sim_stage_table.setItem(r_idx, 0, it_st)

            it_s = QTableWidgetItem(f"{sim.pattern_similarity*100:.0f}%")
            it_s.setTextAlignment(Qt.AlignCenter)
            it_s.setForeground(QColor("#38bdf8"))
            self.sim_stage_table.setItem(r_idx, 1, it_s)

            it_ov = QTableWidgetItem(", ".join(sim.shared_motifs))
            self.sim_stage_table.setItem(r_idx, 2, it_ov)

    def _on_motif_row_clicked(self, row: int, _col: int) -> None:
        it = self.motif_table.item(row, 0)
        if it is None:
            return
        centers = it.data(Qt.UserRole) or []
        cells: list[tuple[int, int]] = []
        for cr, cc in centers:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    cells.append((cr + dr, cc + dc))
        self.pattern_highlights_ready.emit(cells)

    def _on_sim_stage_double_clicked(self, row: int, _col: int) -> None:
        it = self.sim_stage_table.item(row, 0)
        if it is None:
            return
        sid = str(it.data(Qt.UserRole) or "")
        if sid:
            self.stage_jump_requested.emit(sid, [])

    def _run_pattern_only_inference(self) -> None:
        if self._current_stage is None or self.loadout_engine is None:
            return
        if self._pattern_codebook is None:
            self._load_or_build_codebook(force=False)
            return
        records = self.clear_store.load_all()
        res: PatternInferredRecommendation = infer_squad_from_patterns(
            self._current_stage,
            self._pattern_codebook,
            self.loadout_engine,
            records=records,
            roster=self.roster,
            squad_size=5,
        )
        sq_html = " · ".join(
            f"<b>{html.escape(m.loadout.operator.name)}</b>(S{m.loadout.skill_slot}, {m.role_tag})"
            for m in res.members
        )
        axes_html = " · ".join(f"{html.escape(ax)}({v:.2f})" for ax, v in res.top_inferred_axes)
        tr_note = (
            f" · 유사 맵 클리어 전이 {res.transferred_count}개 반영"
            if res.transferred_count > 0
            else " · 순수 지형 패턴 기반(Zero-Data)"
        )
        self.pat_summary_browser.setHtml(
            f"<div style='font-size:12px;font-weight:700;color:#e879f9;'>"
            f"[{html.escape(res.reconstruction.stage_code)}] 패턴 기반 무데이터 편성 추론 완료"
            f"<span style='color:#94a3b8;font-size:10px;'>{tr_note}</span></div>"
            f"<div style='color:#f8fafc;font-size:11px;margin-top:4px;'>{sq_html}</div>"
            f"<div style='color:#7dd3fc;font-size:10px;margin-top:4px;'><b>패턴 추정 핵심 축:</b> {axes_html}</div>"
            f"<div style='color:#94a3b8;font-size:10px;margin-top:2px;'>추천 배치 위치가 3D 맵에 표시되었습니다.</div>"
        )
        self._stop_and_clear_sim()
        self._active_placements = compute_default_deploy_order(
            self._current_stage,
            res.placements,
            stage_repo=self.repo,
            roster=self.roster,
        )
        self._retreat_policies = {}
        self._populate_squad_table()
        self.btn_run_sim.setEnabled(bool(self._active_placements))
        self.placements_ready.emit(placements_to_canvas_tuples(self._active_placements))
        self.status_message.emit(
            f"[{res.reconstruction.stage_code}] 적 정보 없이 3×3 타일 패턴만으로 {len(res.members)}인 편성·배치 추론 완료"
        )

    # ------------------------------------------------------------------ Battle Simulator & 3D Playback
    def trigger_or_queue_battle_sim(self) -> None:
        """Start battle sim immediately if placements exist, else recommend first then auto-run."""
        if self._current_stage is None:
            return
        if hasattr(self, "sub_tabs"):
            self.sub_tabs.setCurrentIndex(0)
        if self._active_placements:
            self.run_battle_sim_for_current()
        else:
            self._auto_sim_after_rec = True
            if self._rec_worker is None or not self._rec_worker.isRunning():
                self.run_min_spec_for_current()
            else:
                self.status_message.emit("최저 스펙 추천 완료 즉시 전투 시뮬레이션을 시작합니다...")

    def run_battle_sim_for_current(self) -> None:
        if self._current_stage is None or not self._active_placements:
            return
        self._sim_timer.stop()
        self._sim_seq += 1
        seq = self._sim_seq
        self.btn_run_sim.setEnabled(False)
        self.sim_panel.setVisible(True)
        self.sim_verdict_lbl.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:700; border:none;")
        self.sim_verdict_lbl.setText(f"[{self._current_stage.code}] 0.2초 틱 전투 시뮬레이션 실행 중...")
        self.sim_events_lbl.setText("")

        worker = _BattleSimWorker(
            self._current_stage,
            list(self._active_placements),
            self.repo,
            self.roster,
            seq,
            respect_input_order=True,
            retreat_policies=self._retreat_policies,
        )
        worker.finished_sim.connect(self._on_sim_ready)
        worker.failed.connect(self._on_sim_failed)
        self._sim_worker = worker
        worker.start()

    def _on_sim_ready(self, seq: int, res: BattleSimResult) -> None:
        if seq != self._sim_seq:
            return
        self.btn_run_sim.setEnabled(True)
        self._sim_result = res
        self._sim_frame_idx = 0
        self.sim_panel.setVisible(True)

        if res.cleared and res.stars >= 3:
            v_col = "#34d399"
            border_c = "#22c55e"
        elif res.cleared:
            v_col = "#fbbf24"
            border_c = "#f59e0b"
        else:
            v_col = "#fb7185"
            border_c = "#ef4444"
        self.sim_panel.setStyleSheet(
            f"QFrame {{ background:#111c2b; border:1px solid {border_c}; border-radius:6px; }}"
        )
        self.sim_verdict_lbl.setStyleSheet(f"color:{v_col}; font-size:11px; font-weight:700; border:none;")
        self.sim_verdict_lbl.setText(res.bottleneck_summary_kr)

        # Format concise key tactical timeline events (boss, leak, retreat, redeploy, ally down, pit kill)
        prio = [
            e
            for e in res.events
            if e.kind in ("BOSS_SPAWN", "REVIVE", "BOSS_KILL", "LEAK", "RETREAT", "REDEPLOY", "ALLY_DOWN", "PIT_KILL")
        ]
        shown = prio[:6] if prio else res.events[:5]
        if shown:
            ev_txt = " · ".join(f"{e.time_sec:.0f}s {e.actor}({e.detail.split('(')[0].strip()})" for e in shown)
            self.sim_events_lbl.setText(f"주요 이벤트: {ev_txt}")
        else:
            self.sim_events_lbl.setText("주요 이상 이벤트 없음")

        n_frames = len(res.frames)
        self.sim_slider.blockSignals(True)
        self.sim_slider.setMinimum(0)
        self.sim_slider.setMaximum(max(0, n_frames - 1))
        self.sim_slider.setValue(0)
        self.sim_slider.blockSignals(False)

        if n_frames > 0:
            self._show_sim_frame(0)
            self._on_sim_speed_changed()
            self._sim_timer.start()
            self.btn_sim_play.setText("⏸ 일시정지")
        self.status_message.emit(f"[{res.stage_code}] 시뮬레이션 완료: {res.bottleneck_summary_kr}")

    def _on_sim_failed(self, seq: int, err: str) -> None:
        if seq != self._sim_seq:
            return
        self.btn_run_sim.setEnabled(bool(self._active_placements))
        self.sim_verdict_lbl.setStyleSheet("color:#fb7185; font-size:11px; font-weight:700; border:none;")
        self.sim_verdict_lbl.setText(f"시뮬레이션 오류: {err}")

    def _toggle_sim_play(self) -> None:
        if self._sim_result is None or not self._sim_result.frames:
            return
        if self._sim_timer.isActive():
            self._sim_timer.stop()
            self.btn_sim_play.setText("▶ 재생")
        else:
            if self._sim_frame_idx >= len(self._sim_result.frames) - 1:
                self._sim_frame_idx = 0
                self._show_sim_frame(0)
            self._on_sim_speed_changed()
            self._sim_timer.start()
            self.btn_sim_play.setText("⏸ 일시정지")

    def _on_sim_speed_changed(self) -> None:
        ms = int(self.sim_speed_combo.currentData() or 150)
        self._sim_timer.setInterval(ms)

    def _on_sim_slider_changed(self, idx: int) -> None:
        if self._sim_result is None or not self._sim_result.frames:
            return
        self._sim_frame_idx = max(0, min(len(self._sim_result.frames) - 1, idx))
        self._show_sim_frame(self._sim_frame_idx)

    def _on_sim_tick(self) -> None:
        if self._sim_result is None or not self._sim_result.frames:
            self._sim_timer.stop()
            return
        nxt = self._sim_frame_idx + 1
        if nxt >= len(self._sim_result.frames):
            self._sim_timer.stop()
            self.btn_sim_play.setText("↻ 다시재생")
            return
        self._sim_frame_idx = nxt
        self.sim_slider.blockSignals(True)
        self.sim_slider.setValue(nxt)
        self.sim_slider.blockSignals(False)
        self._show_sim_frame(nxt)

    def _show_sim_frame(self, idx: int) -> None:
        if self._sim_result is None or not (0 <= idx < len(self._sim_result.frames)):
            return
        fr = self._sim_result.frames[idx]
        self.sim_time_lbl.setText(f"{fr.time_sec:.1f}s / {self._sim_result.duration_sec:.0f}s")
        self.sim_frame_ready.emit(fr)

    def _stop_and_clear_sim(self) -> None:
        self._sim_timer.stop()
        self._sim_seq += 1
        self._sim_result = None
        self._sim_frame_idx = 0
        self.sim_panel.setVisible(False)
        self.btn_sim_play.setText("▶ 재생")
        self.sim_frame_ready.emit(None)
