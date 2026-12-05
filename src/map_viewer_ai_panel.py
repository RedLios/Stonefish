"""AI Minimum-Spec Squad Coach, Tactical Tile Placement, Active Learning & Roster UI for Map Viewer.

Integrates the Monotonic Multi-Simplex PyTorch Transformer (`src/squad_transformer.py`)
and Active Learning Engine (`src/active_learner.py`) directly into `src/map_viewer_app.py`.
"""

from __future__ import annotations

import html
from pathlib import Path

from PyQt5.QtCore import QMimeData, QPoint, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QDrag, QIcon, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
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
    can_place_loadout_on_cell,
    create_manual_placement_hint,
    infer_squad_from_patterns,
    recommend_tile_placements,
)
from src.gui_search import extract_chosung, is_chosung_query
from src.battle_sim import (
    RETREAT_POLICY_OPTIONS,
    SKILL_TIMING_OPTIONS,
    BattleSimResult,
    PlacementOptimizationResult,
    build_predefined_roster,
    compute_default_deploy_order,
    optimize_placements_with_simulator,
    simulate_stage_battle,
)
from src.clear_records import (
    FAIL_REASON_OPTIONS,
    ClearRecord,
    ClearRecordStore,
    ClearSquadMember,
    RecordAuditFinding,
    sanitize_contributor_id,
)
from src.gui_map_renderer import DIR_LABELS, LOADOUT_MIME_TYPE, AiPlacementOverlay
from src.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.map_patterns import (
    MapPatternCodebook,
    MapPatternReconstruction,
    build_pattern_codebook_from_cached_maps,
    get_or_build_pattern_codebook,
)
from src.models import OperatorStats
from src.roster import RosterEntry, UserRoster, UserRosterStore
from src.squad_transformer import (
    SquadSimplexEvaluation,
    TrainingSummary,
    is_record_physics_outlier,
)
from src.stage import StageProfile, StageRepository, StageTileCell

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
        skill_timings: dict[tuple[int, int], str] | None = None,
        redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None = None,
    ):
        super().__init__()
        self.stage = stage
        self.placements = placements
        self.stage_repo = stage_repo
        self.roster = roster
        self.seq = seq
        self.respect_input_order = respect_input_order
        self.retreat_policies = dict(retreat_policies or {})
        self.skill_timings = dict(skill_timings or {})
        self.redeploy_targets = dict(redeploy_targets or {})

    def run(self) -> None:
        try:
            res = simulate_stage_battle(
                self.stage,
                self.placements,
                stage_repo=self.stage_repo,
                roster=self.roster,
                respect_input_order=self.respect_input_order,
                retreat_policies=self.retreat_policies,
                skill_timings=self.skill_timings,
                redeploy_targets=self.redeploy_targets,
            )
            self.finished_sim.emit(self.seq, res)
        except Exception as exc:
            self.failed.emit(self.seq, str(exc))


class _OptimizePlacementWorker(QThread):
    finished_opt = pyqtSignal(int, object)  # seq, PlacementOptimizationResult
    failed = pyqtSignal(int, str)

    def __init__(
        self,
        stage: StageProfile,
        placements: list[TilePlacementHint],
        stage_repo: StageRepository,
        roster: UserRoster | None,
        seq: int,
        *,
        retreat_policies: dict[tuple[int, int], str] | None = None,
        skill_timings: dict[tuple[int, int], str] | None = None,
        redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None = None,
        max_evals: int = 36,
    ):
        super().__init__()
        self.stage = stage
        self.placements = placements
        self.stage_repo = stage_repo
        self.roster = roster
        self.seq = seq
        self.retreat_policies = dict(retreat_policies or {})
        self.skill_timings = dict(skill_timings or {})
        self.redeploy_targets = dict(redeploy_targets or {})
        self.max_evals = max_evals

    def run(self) -> None:
        try:
            opt = optimize_placements_with_simulator(
                self.stage,
                self.placements,
                stage_repo=self.stage_repo,
                roster=self.roster,
                retreat_policies=self.retreat_policies,
                skill_timings=self.skill_timings,
                redeploy_targets=self.redeploy_targets,
                max_evals=self.max_evals,
            )
            self.finished_opt.emit(self.seq, opt)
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
        *,
        contributor_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self.ctrl = ctrl
        self.records = records
        self.roster = roster
        self.contributor_weights = dict(contributor_weights or {})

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
                contributor_weights=self.contributor_weights,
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
        existing_record: ClearRecord | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._existing_record = existing_record
        if existing_record is not None:
            self.setWindowTitle(f"학습 기록 수정 / 조정 [{existing_record.record_id}]")
            stage_id = existing_record.stage_id
            stage_code = existing_record.stage_code
            initial_members = [m.model_copy() for m in existing_record.squad]
            initial_cleared = existing_record.cleared
            query_id = existing_record.query_id
            source = existing_record.source
        else:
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
        if existing_record is not None:
            self.stars_spin.setValue(int(existing_record.stars))
            self.chk_cm.setChecked(bool(existing_record.challenge_mode))
            idx_f = self.fail_combo.findData(existing_record.fail_reason)
            if idx_f >= 0:
                self.fail_combo.setCurrentIndex(idx_f)
            self.notes_edit.setText(existing_record.notes or "")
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
        ex = self._existing_record
        kwargs: dict[str, object] = {
            "stage_id": resolved_stage_id,
            "stage_code": resolved_stage_code,
            "squad": self._squad,
            "cleared": cleared,
            "stars": int(self.stars_spin.value()) if cleared else 0,
            "challenge_mode": self.chk_cm.isChecked(),
            "fail_reason": "" if cleared else str(self.fail_combo.currentData() or ""),
            "query_id": self._query_id,
            "source": self._source,
            "notes": self.notes_edit.text().strip(),
        }
        if ex is not None:
            kwargs["record_id"] = ex.record_id
            kwargs["contributor_id"] = ex.contributor_id
            kwargs["contributor_name"] = ex.contributor_name
            kwargs["import_batch_id"] = ex.import_batch_id
            kwargs["created_at"] = ex.created_at
        return ClearRecord(**kwargs)


# ------------------------------------------------------------------ Arknights-Style Drag & Drop Squad Dock
class OperatorDeployCard(QFrame):
    """Draggable operator deployment card styled like Arknights' bottom battle deck."""

    clicked = pyqtSignal(str)  # loadout_id

    def __init__(
        self,
        loadout: OperatorLoadout,
        placement: TilePlacementHint | None,
        rows_cnt: int,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.loadout = loadout
        self.loadout_id = loadout.loadout_id
        self._drag_start_pos: QPoint | None = None
        self.setFixedSize(112, 68)
        self.setCursor(Qt.OpenHandCursor)

        op = loadout.operator
        is_ranged = loadout.features.get("is_ranged", 0.0) >= 0.5
        pos_txt = "원거리" if is_ranged else "근거리"
        pos_col = "#60a5fa" if is_ranged else "#34d399"
        sk_txt = f"S{loadout.skill_slot}" if loadout.skill_slot > 0 else "평타"

        if placement is not None:
            u_row = max(0, (rows_cnt - 1) - placement.row) if rows_cnt else placement.row
            status_txt = f"({placement.col},{u_row}) {DIR_LABELS[placement.direction % 4].split()[0]}"
            border_col = "#f472b6"
            bg_col = "#1e1b2e"
            status_col = "#f9a8d4"
        else:
            status_txt = "드래그해 배치"
            border_col = "#38bdf8"
            bg_col = "#152030"
            status_col = "#7dd3fc"

        self.setStyleSheet(
            f"OperatorDeployCard {{ background:{bg_col}; border:1.5px solid {border_col}; border-radius:6px; }}"
            f"OperatorDeployCard:hover {{ background:#1e293b; border-color:#f8fafc; }}"
        )
        self.setToolTip(
            f"{op.name} ({op.rarity}★) {sk_txt} · DP {op.cost} · {pos_txt}\n"
            "3D 맵의 배치 가능 타일로 드래그해 배치하고 방향을 지정하세요."
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(1)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(3)
        lbl_name = QLabel(op.name)
        lbl_name.setStyleSheet("color:#f8fafc; font-size:11px; font-weight:700; border:none; background:transparent;")
        top.addWidget(lbl_name, stretch=1)

        lbl_dp = QLabel(f"{op.cost}")
        lbl_dp.setStyleSheet(
            "color:#fbbf24; font-size:10px; font-weight:700; border:none; background:transparent;"
        )
        top.addWidget(lbl_dp)
        lay.addLayout(top)

        mid = QLabel(
            f"<span style='color:#cbd5e1;'>{html.escape(sk_txt)}</span> · "
            f"<span style='color:{pos_col};'>{pos_txt}</span>"
        )
        mid.setStyleSheet("font-size:10px; border:none; background:transparent;")
        lay.addWidget(mid)

        bot = QLabel(status_txt)
        bot.setStyleSheet(
            f"color:{status_col}; font-size:10px; font-weight:600; border:none; background:transparent;"
        )
        lay.addWidget(bot)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._drag_start_pos = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_start_pos is None or not (event.buttons() & Qt.LeftButton):
            return
        if (event.pos() - self._drag_start_pos).manhattanLength() < QApplication.startDragDistance():
            return
        self._drag_start_pos = None
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(LOADOUT_MIME_TYPE, self.loadout_id.encode("utf-8"))
        drag.setMimeData(mime)
        pix = self.grab()
        drag.setPixmap(pix)
        drag.setHotSpot(QPoint(pix.width() // 2, pix.height() // 2))
        drag.exec_(Qt.CopyAction)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_start_pos is not None and event.button() == Qt.LeftButton:
            self._drag_start_pos = None
            self.clicked.emit(self.loadout_id)
        super().mouseReleaseEvent(event)


class SquadDeploymentDock(QFrame):
    """Horizontal Arknights-style squad deck below the 3D map canvas for drag-and-drop deployment."""

    card_clicked = pyqtSignal(str)  # loadout_id

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(92)
        self.setStyleSheet(
            "SquadDeploymentDock { background:#111824; border:1px solid #263244; border-radius:6px; }"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(2)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 2, 0)
        self._title_lbl = QLabel("배치 덱 (카드를 3D 맵으로 드래그 → 드롭 후 방향 드래그)")
        self._title_lbl.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:700; border:none;")
        hdr.addWidget(self._title_lbl, stretch=1)
        outer.addLayout(hdr)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setStyleSheet("QScrollArea { background:transparent; }")

        self._inner = QWidget()
        self._inner.setStyleSheet("background:transparent;")
        self._row = QHBoxLayout(self._inner)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(6)
        self._scroll.setWidget(self._inner)
        outer.addWidget(self._scroll, stretch=1)

        self.set_entries([], 0)

    def set_entries(
        self,
        entries: list[tuple[OperatorLoadout, TilePlacementHint | None]],
        rows_cnt: int = 0,
    ) -> None:
        while self._row.count():
            item = self._row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        placed_cnt = sum(1 for _, pl in entries if pl is not None)
        if not entries:
            self._title_lbl.setText("배치 덱 (0명) — 우측 [편성 · 배치]에서 오퍼레이터를 추가하세요")
            empty = QLabel(
                "편성에 오퍼레이터를 추가하면 여기에 카드가 표시됩니다. 카드를 위 3D 맵으로 드래그해 위치와 방향을 직접 지정하세요."
            )
            empty.setStyleSheet("color:#64748b; font-size:11px; padding:4px; border:none;")
            self._row.addWidget(empty)
            self._row.addStretch(1)
            return

        self._title_lbl.setText(
            f"배치 덱 ({len(entries)}명 편성 · {placed_cnt}명 배치됨) — 카드를 3D 맵으로 드래그해 위치·방향 지정"
        )
        for lo, pl in entries:
            card = OperatorDeployCard(lo, pl, rows_cnt)
            card.clicked.connect(self.card_clicked.emit)
            self._row.addWidget(card)
        self._row.addStretch(1)


# ------------------------------------------------------------------ Main AI Coach Panel
class MapAiCoachPanel(QWidget):
    """Right-side AI Coach tab inside `MapDetailPage`: Min-Spec, Tile Placements, Active Learning."""

    placements_ready = pyqtSignal(list)  # list[AiPlacementOverlay]
    squad_dock_changed = pyqtSignal(list, int)  # list[(OperatorLoadout, TilePlacementHint | None)], rows_cnt
    range_mode_changed = pyqtSignal(str)  # "smart" | "focused" | "off"
    pattern_highlights_ready = pyqtSignal(list)  # list[(r, c)]
    sim_frame_ready = pyqtSignal(object)  # SimFrameSnapshot | None
    tile_focus_requested = pyqtSignal(int, int)
    stage_jump_requested = pyqtSignal(str, list)  # stage_id, list[(r, c, dir, label, role)]
    active_query_jump_requested = pyqtSignal(object)  # ActiveExperimentQuery
    status_message = pyqtSignal(str)

    def __init__(
        self,
        stage_repo: StageRepository,
        parent: QWidget | None = None,
        clear_store: ClearRecordStore | None = None,
    ):
        super().__init__(parent)
        self.repo = stage_repo
        self.clear_store = clear_store if clear_store is not None else ClearRecordStore()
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
        self._custom_squad: list[OperatorLoadout] = []
        self._active_placements: list[TilePlacementHint] = []
        self._retreat_policies: dict[tuple[int, int], str] = {}
        self._skill_timings: dict[tuple[int, int], str] = {}
        self._redeploy_targets: dict[tuple[int, int], TilePlacementHint] = {}
        self._selected_cell: StageTileCell | None = None
        self._active_learning_mode: bool = False
        self._record_audit_map: dict[str, RecordAuditFinding] = {}
        self._record_by_id: dict[str, ClearRecord] = {}
        self._loadout_search_index: list[tuple[OperatorLoadout, str, str, str]] = []
        if self.loadout_engine is not None:
            for lo in self.loadout_engine.bundle.loadouts:
                op = lo.operator
                self._loadout_search_index.append(
                    (lo, op.name.lower(), extract_chosung(op.name), lo.loadout_id.lower())
                )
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
        self._opt_worker: _OptimizePlacementWorker | None = None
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

        self.btn_run_rec = QPushButton("AI 편성·배치 추천")
        self.btn_run_rec.setObjectName("PrimaryBtn")
        self.btn_run_rec.setToolTip("현재 스테이지에 맞는 최저 스펙 편성과 최적 배치를 자동으로 세팅합니다")
        self.btn_run_rec.clicked.connect(self.run_min_spec_for_current)
        ctrl_row.addWidget(self.btn_run_rec)

        self.chk_show_place = QCheckBox("맵 배치")
        self.chk_show_place.setChecked(True)
        self.chk_show_place.toggled.connect(self._on_toggle_placements)
        ctrl_row.addWidget(self.chk_show_place)
        trl.addLayout(ctrl_row)

        # Manual Squad Builder & Direct Tile Placement Card
        manual_card = QFrame()
        manual_card.setStyleSheet(
            "QFrame { background:#151c27; border:1px solid #263244; border-radius:6px; }"
        )
        mcl = QVBoxLayout(manual_card)
        mcl.setContentsMargins(7, 6, 7, 6)
        mcl.setSpacing(5)

        m_row1 = QHBoxLayout()
        m_row1.setSpacing(4)
        self.manual_op_search = QLineEdit()
        self.manual_op_search.setPlaceholderText("오퍼 검색 (초성/이름, 예: ㅅㅂㅇㅅ, 크루스)...")
        self.manual_op_search.setClearButtonEnabled(True)
        self.manual_op_search.textChanged.connect(self._filter_manual_op_combo)
        m_row1.addWidget(self.manual_op_search, stretch=2)

        self.manual_op_combo = QComboBox()
        self.manual_op_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.manual_op_combo.setMinimumContentsLength(10)
        self._filter_manual_op_combo("")
        m_row1.addWidget(self.manual_op_combo, stretch=3)

        self.manual_dir_combo = QComboBox()
        for d_idx, d_lbl in enumerate(DIR_LABELS):
            self.manual_dir_combo.addItem(d_lbl.split()[0], d_idx)
        self.manual_dir_combo.setFixedWidth(52)
        self.manual_dir_combo.setToolTip("직접 배치 시 오퍼레이터가 바라볼 방향")
        m_row1.addWidget(self.manual_dir_combo)
        mcl.addLayout(m_row1)

        m_row2 = QHBoxLayout()
        m_row2.setSpacing(4)
        self.btn_add_squad = QPushButton("+ 편성 추가")
        self.btn_add_squad.setToolTip("선택한 오퍼레이터(스킬)를 현재 편성에 추가합니다 (배치는 나중에 지정 또는 자동 추천)")
        self.btn_add_squad.clicked.connect(self._add_manual_operator_to_squad)
        m_row2.addWidget(self.btn_add_squad)

        self.btn_place_tile = QPushButton("선택 타일 배치")
        self.btn_place_tile.setEnabled(False)
        self.btn_place_tile.setToolTip("3D 맵에서 배치 가능 타일을 클릭한 뒤 누르면 해당 위치에 직접 배치합니다")
        self.btn_place_tile.clicked.connect(self._place_selected_operator_on_tile)
        m_row2.addWidget(self.btn_place_tile, stretch=1)

        self.btn_recommend_custom_place = QPushButton("내 편성 배치 추천")
        self.btn_recommend_custom_place.setEnabled(False)
        self.btn_recommend_custom_place.setToolTip("현재 구성한 편성 멤버들의 최적 타일 위치와 방향을 자동으로 추천·배치합니다")
        self.btn_recommend_custom_place.setStyleSheet(
            "QPushButton { background:#1e3a5f; color:#e0f2fe; border:1px solid #38bdf8; border-radius:4px; font-weight:700; padding:4px 8px; } "
            "QPushButton:hover { background:#0369a1; } "
            "QPushButton:disabled { background:#141b25; color:#475569; border-color:#1e293b; }"
        )
        self.btn_recommend_custom_place.clicked.connect(self.recommend_placements_for_custom_squad)
        m_row2.addWidget(self.btn_recommend_custom_place, stretch=1)
        mcl.addLayout(m_row2)
        trl.addWidget(manual_card)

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

        sim_btn_row = QHBoxLayout()
        sim_btn_row.setSpacing(5)
        self.btn_run_sim = QPushButton("▶ 전투 시뮬 (3D)")
        self.btn_run_sim.setEnabled(False)
        self.btn_run_sim.setMinimumHeight(30)
        self.btn_run_sim.setToolTip("현재 배치로 실제 웨이브·경로·스킬 기반 0.2초 틱 전투 시뮬레이션 실행")
        self.btn_run_sim.setStyleSheet(
            "QPushButton { background:#0c4a6e; color:#e0f2fe; border:1px solid #38bdf8; border-radius:5px; font-weight:700; padding:5px 8px; } "
            "QPushButton:hover { background:#0369a1; } "
            "QPushButton:disabled { background:#141b25; color:#475569; border-color:#1e293b; }"
        )
        self.btn_run_sim.clicked.connect(self.trigger_or_queue_battle_sim)
        sim_btn_row.addWidget(self.btn_run_sim, stretch=1)

        self.btn_opt_sim = QPushButton("🎯 시뮬 배치 최적화")
        self.btn_opt_sim.setEnabled(False)
        self.btn_opt_sim.setMinimumHeight(30)
        self.btn_opt_sim.setToolTip("시뮬레이션 누수·전투불능 진단을 반복 반영해 3★ 클리어 배치·방향·순서를 자동 탐색합니다")
        self.btn_opt_sim.setStyleSheet(
            "QPushButton { background:#312e81; color:#e0e7ff; border:1px solid #818cf8; border-radius:5px; font-weight:700; padding:5px 8px; } "
            "QPushButton:hover { background:#4338ca; } "
            "QPushButton:disabled { background:#141b25; color:#475569; border-color:#1e293b; }"
        )
        self.btn_opt_sim.clicked.connect(self.run_sim_placement_optimization)
        sim_btn_row.addWidget(self.btn_opt_sim, stretch=1)
        trl.addLayout(sim_btn_row)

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
        self.sim_speed_combo.addItem("1×", 600)
        self.sim_speed_combo.addItem("2×", 300)
        self.sim_speed_combo.addItem("4×", 150)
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
            "<span style='color:#94a3b8;'>원하는 오퍼레이터를 직접 편성·배치하거나, "
            "<b style='color:#38bdf8;'>[AI 편성·배치 추천]</b> 버튼으로 자동 세팅할 수 있습니다.<br/>"
            "편성을 먼저 구성한 뒤 <b style='color:#7dd3fc;'>[내 편성 배치 추천]</b>을 누르면 최적 타일과 방향을 자동 배치합니다.</span>"
        )
        trl.addWidget(self.simplex_browser)

        ord_row = QHBoxLayout()
        ord_row.setSpacing(3)
        ord_lbl = QLabel("배치 편집:")
        ord_lbl.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:700;")
        ord_row.addWidget(ord_lbl, stretch=1)

        self.btn_ord_up = QPushButton("▲")
        self.btn_ord_up.setFixedSize(26, 22)
        self.btn_ord_up.setToolTip("선택한 오퍼레이터의 배치 순서를 앞당깁니다")
        self.btn_ord_up.clicked.connect(lambda: self._move_selected_deploy_order(-1))
        ord_row.addWidget(self.btn_ord_up)

        self.btn_ord_down = QPushButton("▼")
        self.btn_ord_down.setFixedSize(26, 22)
        self.btn_ord_down.setToolTip("선택한 오퍼레이터의 배치 순서를 뒤로 미룹니다 (후배치 어그로 활용)")
        self.btn_ord_down.clicked.connect(lambda: self._move_selected_deploy_order(+1))
        ord_row.addWidget(self.btn_ord_down)

        self.btn_rot_sel = QPushButton("↻ 회전")
        self.btn_rot_sel.setFixedHeight(22)
        self.btn_rot_sel.setToolTip("선택한 배치 오퍼레이터의 방향을 시계방향으로 90° 회전합니다")
        self.btn_rot_sel.clicked.connect(self._rotate_selected_placement)
        ord_row.addWidget(self.btn_rot_sel)

        self.btn_ord_auto = QPushButton("자동순서")
        self.btn_ord_auto.setFixedHeight(22)
        self.btn_ord_auto.setToolTip("초반 웨이브 도착 시각과 원거리 어그로를 반영해 배치 순서를 자동 정렬합니다")
        self.btn_ord_auto.clicked.connect(self._reset_auto_deploy_order)
        ord_row.addWidget(self.btn_ord_auto)

        self.btn_del_sel = QPushButton("✕ 제거")
        self.btn_del_sel.setFixedHeight(22)
        self.btn_del_sel.setToolTip("선택한 오퍼레이터를 현재 편성 및 배치에서 제거합니다")
        self.btn_del_sel.clicked.connect(self._remove_selected_operator)
        ord_row.addWidget(self.btn_del_sel)

        self.btn_clear_squad = QPushButton("초기화")
        self.btn_clear_squad.setFixedHeight(22)
        self.btn_clear_squad.setToolTip("현재 편성과 배치를 모두 비웁니다")
        self.btn_clear_squad.clicked.connect(self._clear_squad_and_placements)
        ord_row.addWidget(self.btn_clear_squad)
        trl.addLayout(ord_row)

        self.squad_table = QTableWidget(0, 7)
        self.squad_table.setHorizontalHeaderLabels(["순서", "오퍼레이터", "스펙·DP", "역할", "배치", "퇴각", "스킬"])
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
        shdr.setSectionResizeMode(6, QHeaderView.ResizeToContents)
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

        self.sub_tabs.addTab(t_rec, "편성 · 배치")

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

        # --- Sub-tab 3: Cumulative Records & Contributor Trust / Rollback ---
        t_log = QWidget()
        tll = QVBoxLayout(t_log)
        tll.setContentsMargins(6, 6, 6, 6)
        tll.setSpacing(5)

        # Local contributor profile & bundle Share (Export / Import) bar
        prof_row = QHBoxLayout()
        prof_row.setSpacing(4)
        local_prof = self.clear_store.get_local_profile()
        prof_lbl = QLabel("내 제출명:")
        prof_lbl.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:700;")
        prof_row.addWidget(prof_lbl)

        self.local_name_edit = QLineEdit(local_prof.display_name)
        self.local_name_edit.setPlaceholderText("제출자 닉네임 (예: 닥터 홍길동)")
        self.local_name_edit.setToolTip(f"로컬 기기 ID: {local_prof.contributor_id} (Enter로 저장)")
        self.local_name_edit.editingFinished.connect(self._save_local_contributor_name)
        prof_row.addWidget(self.local_name_edit, stretch=1)

        self.btn_export_bundle = QPushButton("익스포트")
        self.btn_export_bundle.setToolTip("내 클리어 데이터를 SHA-256 무결성 검증 번들 JSON으로 내보냅니다")
        self.btn_export_bundle.clicked.connect(self._export_records_bundle)
        prof_row.addWidget(self.btn_export_bundle)

        self.btn_import_bundle = QPushButton("임포트")
        self.btn_import_bundle.setToolTip("다른 사용자의 번들(.json) 또는 샤드(.jsonl)를 제출자별로 분리 임포트합니다")
        self.btn_import_bundle.clicked.connect(self._import_records_json)
        prof_row.addWidget(self.btn_import_bundle)
        tll.addLayout(prof_row)

        # Contributor Trust, Anomaly Audit & 1-Click Rollback section
        ct_hdr = QHBoxLayout()
        ct_hdr.setSpacing(4)
        ct_lbl = QLabel("제출자 신뢰 · 롤백:")
        ct_lbl.setStyleSheet("color:#fbbf24; font-size:11px; font-weight:700;")
        ct_hdr.addWidget(ct_lbl, stretch=1)

        self.btn_audit_contrib = QPushButton("이상 진단")
        self.btn_audit_contrib.setFixedHeight(22)
        self.btn_audit_contrib.setToolTip("물리 기준선 대비 비현실적 클리어/실패 및 자기모순 기록을 제출자별로 점검합니다")
        self.btn_audit_contrib.clicked.connect(lambda: self._refresh_contributors_table(run_physics_audit=True))
        ct_hdr.addWidget(self.btn_audit_contrib)

        self.btn_quarantine_contrib = QPushButton("학습제외(롤백)")
        self.btn_quarantine_contrib.setFixedHeight(22)
        self.btn_quarantine_contrib.setToolTip("선택한 제출자의 데이터를 학습에서 즉시 제외하고 모델을 깨끗하게 재학습(롤백)합니다")
        self.btn_quarantine_contrib.clicked.connect(self._quarantine_selected_contributor)
        ct_hdr.addWidget(self.btn_quarantine_contrib)

        self.btn_restore_contrib = QPushButton("복원")
        self.btn_restore_contrib.setFixedHeight(22)
        self.btn_restore_contrib.setToolTip("격리된 제출자를 다시 신뢰 상태로 복원하고 재학습합니다")
        self.btn_restore_contrib.clicked.connect(self._restore_selected_contributor)
        ct_hdr.addWidget(self.btn_restore_contrib)

        self.btn_purge_contrib = QPushButton("차단·삭제")
        self.btn_purge_contrib.setFixedHeight(22)
        self.btn_purge_contrib.setToolTip("선택한 제출자를 영구 차단하고 해당 샤드 파일을 삭제합니다")
        self.btn_purge_contrib.clicked.connect(self._purge_selected_contributor)
        ct_hdr.addWidget(self.btn_purge_contrib)
        tll.addLayout(ct_hdr)

        self.contrib_table = QTableWidget(0, 4)
        self.contrib_table.setHorizontalHeaderLabels(["제출자", "상태", "기록", "진단"])
        self.contrib_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.contrib_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.contrib_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.contrib_table.setAlternatingRowColors(True)
        self.contrib_table.verticalHeader().setVisible(False)
        self.contrib_table.setMaximumHeight(112)
        chdr = self.contrib_table.horizontalHeader()
        chdr.setSectionResizeMode(0, QHeaderView.Stretch)
        chdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        chdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        chdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        tll.addWidget(self.contrib_table)

        # Individual Record Filter, Counterexample Audit & Edit/Delete toolbar
        rec_filter_row = QHBoxLayout()
        rec_filter_row.setSpacing(4)
        self.rec_filter_combo = QComboBox()
        self.rec_filter_combo.addItem("전체 기록", "all")
        self.rec_filter_combo.addItem("⚠ 반례·이상치만", "flagged")
        self.rec_filter_combo.addItem("✓ 성공만", "clear")
        self.rec_filter_combo.addItem("✕ 실패만", "fail")
        self.rec_filter_combo.currentIndexChanged.connect(lambda _i: self._refresh_records_table())
        rec_filter_row.addWidget(self.rec_filter_combo)

        self.rec_search_edit = QLineEdit()
        self.rec_search_edit.setPlaceholderText("스테이지·오퍼·ID 검색...")
        self.rec_search_edit.setClearButtonEnabled(True)
        self.rec_search_edit.textChanged.connect(lambda _t: self._refresh_records_table())
        rec_filter_row.addWidget(self.rec_search_edit, stretch=1)

        self.btn_audit_records = QPushButton("반례·이상치 점검")
        self.btn_audit_records.setToolTip(
            "개별 학습 데이터의 동일 모순, 단조성 반례(하위 편성 성공 vs 상위 편성 실패), 물리/모델 예측 괴리를 전체 점검합니다"
        )
        self.btn_audit_records.clicked.connect(lambda: self._refresh_records_table(run_physics_audit=True))
        rec_filter_row.addWidget(self.btn_audit_records)
        tll.addLayout(rec_filter_row)

        log_btns = QHBoxLayout()
        log_btns.setSpacing(4)
        self.btn_edit_rec = QPushButton("✎ 수정/조정")
        self.btn_edit_rec.setToolTip("선택한 기록의 결과·편성·레벨·메모를 직접 수정하고 모델을 재학습합니다 (더블클릭 동일)")
        self.btn_edit_rec.clicked.connect(self._edit_selected_record)
        log_btns.addWidget(self.btn_edit_rec)

        self.btn_flip_rec = QPushButton("⇄ 성공↔실패")
        self.btn_flip_rec.setToolTip("선택한 기록의 성공/실패 라벨을 즉시 반전하고 모델을 재학습합니다")
        self.btn_flip_rec.clicked.connect(self._flip_selected_record_outcome)
        log_btns.addWidget(self.btn_flip_rec)

        self.btn_del_rec = QPushButton("✕ 선택 삭제")
        self.btn_del_rec.clicked.connect(self._delete_selected_record)
        log_btns.addWidget(self.btn_del_rec)

        btn_reset_m = QPushButton("모델 초기화")
        btn_reset_m.clicked.connect(self._reset_model)
        log_btns.addWidget(btn_reset_m)
        tll.addLayout(log_btns)

        self.rec_table = QTableWidget(0, 6)
        self.rec_table.setHorizontalHeaderLabels(["스테이지", "결과", "진단", "편성", "제출자", "ID"])
        self.rec_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.rec_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.rec_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.rec_table.setAlternatingRowColors(True)
        self.rec_table.verticalHeader().setVisible(False)
        self.rec_table.cellClicked.connect(self._on_record_row_clicked)
        self.rec_table.cellDoubleClicked.connect(lambda _r, _c: self._edit_selected_record())
        rhdr = self.rec_table.horizontalHeader()
        rhdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        rhdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        rhdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        rhdr.setSectionResizeMode(3, QHeaderView.Stretch)
        rhdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        rhdr.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        tll.addWidget(self.rec_table, stretch=1)

        self.rec_detail_browser = QTextBrowser()
        self.rec_detail_browser.setMaximumHeight(92)
        self.rec_detail_browser.setStyleSheet(
            "QTextBrowser { background:#151c27; border:1px solid #263244; border-radius:6px; padding:5px; font-size:11px; }"
        )
        self.rec_detail_browser.setHtml(
            "<span style='color:#64748b;'>개별 기록을 클릭하면 상세 편성·반례 ID·모델 예측 괴리를 확인할 수 있고, 더블클릭으로 바로 수정할 수 있습니다.</span>"
        )
        tll.addWidget(self.rec_detail_browser)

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
        self.sub_tabs.currentChanged.connect(self._on_sub_tab_changed)
        root.addWidget(self.sub_tabs, stretch=1)
        self._update_codebook_status_label()

    # ------------------------------------------------------------------ Public Hooks
    def is_active_learning_mode(self) -> bool:
        return bool(self._active_learning_mode or (hasattr(self, "sub_tabs") and self.sub_tabs.currentIndex() == 1))

    def set_active_learning_mode(self, enabled: bool) -> None:
        self._active_learning_mode = bool(enabled)

    def _on_sub_tab_changed(self, idx: int) -> None:
        if idx == 1:
            self._active_learning_mode = True
            if (
                self._current_stage is not None
                and not self._active_placements
                and not self._custom_squad
                and (self._rec_worker is None or not self._rec_worker.isRunning())
            ):
                self.run_min_spec_for_current()
            if not self._current_queries and (self._query_worker is None or not self._query_worker.isRunning()):
                self.refresh_active_queries()

    def set_selected_tile(self, cell: StageTileCell | None) -> None:
        """Track the tile currently selected on the 3D map canvas for direct operator placement."""
        self._selected_cell = cell
        if not hasattr(self, "btn_place_tile"):
            return
        if cell is None or cell.buildable_type == "NONE":
            self.btn_place_tile.setEnabled(False)
            self.btn_place_tile.setText("선택 타일 배치")
            return
        rows_cnt = self._current_stage.tiles.rows if self._current_stage else 0
        u_row = max(0, (rows_cnt - 1) - cell.row) if rows_cnt else cell.row
        self.btn_place_tile.setEnabled(self._current_stage is not None and self.loadout_engine is not None)
        self.btn_place_tile.setText(f"타일 ({cell.col},{u_row}) 배치")

    def _default_idle_html(self) -> str:
        code = f"[{html.escape(self._current_stage.code)}] " if self._current_stage is not None else ""
        return (
            f"<span style='color:#94a3b8;'>{code}원하는 오퍼레이터를 직접 편성·배치하거나, "
            "<b style='color:#38bdf8;'>[AI 편성·배치 추천]</b> 버튼으로 자동 세팅할 수 있습니다.<br/>"
            "편성을 먼저 구성한 뒤 <b style='color:#7dd3fc;'>[내 편성 배치 추천]</b>을 누르면 최적 타일과 방향을 자동 배치합니다.</span>"
        )

    def _effective_sim_roster(self) -> UserRoster:
        """Return exact predefined `(phase, level)` roster on fixed story stages, else user roster."""
        if self._current_stage is not None and self._current_stage.is_predefined and self._current_stage.predefined_units:
            pre_r = build_predefined_roster(self._current_stage)
            if pre_r is not None:
                return pre_r
        return self.roster

    def _sync_action_buttons(self) -> None:
        has_stage = self._current_stage is not None
        has_squad = bool(self._custom_squad)
        has_placed = bool(self._active_placements)
        self.btn_recommend_custom_place.setEnabled(has_stage and has_squad)
        self.btn_mark_clear.setEnabled(has_stage and has_squad)
        self.btn_mark_fail.setEnabled(has_stage and has_squad)
        self.btn_run_sim.setEnabled(has_stage and (has_placed or has_squad))
        if hasattr(self, "btn_opt_sim"):
            self.btn_opt_sim.setEnabled(has_stage and (has_placed or has_squad))

    def _load_predefined_stage_defaults(self, stage: StageProfile) -> None:
        """Auto-populate official predefined story operators & pre-deployed units on fixed stages."""
        if self.loadout_engine is None or not stage.is_predefined or not stage.predefined_units:
            return
        pre_roster = build_predefined_roster(stage) or self.roster
        non_hidden = [pu for pu in stage.predefined_units if not pu.hidden]
        src_units = non_hidden if any(not pu.pre_deployed for pu in non_hidden) else list(stage.predefined_units)

        lo_by_cs = {(lo.operator.char_id, lo.skill_slot): lo for lo in self.loadout_engine.bundle.loadouts}
        lo_by_c: dict[str, OperatorLoadout] = {}
        for lo in self.loadout_engine.bundle.loadouts:
            lo_by_c.setdefault(lo.operator.char_id, lo)

        seen_chars: set[str] = set()
        squad_los: list[OperatorLoadout] = []
        pre_placed: list[TilePlacementHint] = []
        spec_labels: list[str] = []

        for pu in src_units:
            lo = lo_by_cs.get((pu.char_id, pu.skill_slot)) or lo_by_c.get(pu.char_id)
            if lo is None:
                continue
            if pu.char_id not in seen_chars:
                seen_chars.add(pu.char_id)
                squad_los.append(lo)
                spec_labels.append(f"{lo.operator.name}(E{pu.phase} Lv{pu.level})")
            if pu.pre_deployed and pu.row >= 0 and pu.col >= 0:
                h = create_manual_placement_hint(
                    stage,
                    lo,
                    pu.row,
                    pu.col,
                    pu.direction,
                    roster=pre_roster,
                    reason="스토리 사전 배치 (고정)",
                )
                pre_placed.append(
                    TilePlacementHint(
                        row=h.row,
                        col=h.col,
                        direction=h.direction,
                        loadout=h.loadout,
                        role_tag=h.role_tag,
                        reason=h.reason,
                        base_range_cells=h.base_range_cells,
                        skill_range_cells=h.skill_range_cells,
                        base_range_id=h.base_range_id,
                        skill_range_label=h.skill_range_label,
                        is_token=False,
                        uses_deploy_limit=True,
                        pre_deployed=True,
                    )
                )

        if not squad_los:
            return
        self._custom_squad = squad_los
        self._active_placements = pre_placed
        self._populate_squad_table()
        self._sync_action_buttons()
        self._emit_active_placements()
        self._emit_squad_dock()
        preview = ", ".join(spec_labels[:8]) + ("..." if len(spec_labels) > 8 else "")
        self.simplex_browser.setHtml(
            f"<div style='color:#fbbf24;font-weight:700;font-size:12px;'>"
            f"[{html.escape(stage.code)}] 공식 고정 편성 스테이지 ({len(squad_los)}명 자동 로드)</div>"
            f"<div style='color:#cbd5e1;font-size:11px;margin-top:3px;'>{html.escape(preview)}</div>"
            f"<div style='color:#7dd3fc;font-size:11px;margin-top:4px;'>"
            f"하단 편성 바에서 직접 드래그 배치하거나, <b>[🎯 시뮬 배치 최적화]</b> 또는 <b>[AI 편성·배치 추천]</b>을 눌러 "
            f"클리어 검증 배치를 자동 탐색할 수 있습니다.</div>"
        )
        self.status_message.emit(
            f"[{stage.code}] 공식 고정 편성 {len(squad_los)}명 로드 완료 (사전 배치 {len(pre_placed)}명)"
        )

    def set_stage(self, stage: StageProfile | None, *, auto_recommend: bool = False) -> None:
        self._stop_and_clear_sim()
        self._rec_seq += 1
        self._current_stage = stage
        self._current_rec = None
        self._custom_squad = []
        self._active_placements = []
        self._retreat_policies = {}
        self._skill_timings = {}
        self._redeploy_targets = {}
        self._selected_cell = None
        if hasattr(self, "btn_place_tile"):
            self.btn_place_tile.setEnabled(False)
            self.btn_place_tile.setText("선택 타일 배치")
        self.squad_table.setRowCount(0)
        self.btn_run_rec.setEnabled(True)
        self._sync_action_buttons()
        self.placements_ready.emit([])
        self._emit_squad_dock()
        self.simplex_browser.setHtml(self._default_idle_html())
        if stage is None or self.controller is None:
            return
        self.pattern_highlights_ready.emit([])
        self._refresh_pattern_analysis_for_current()
        if stage.is_predefined and stage.predefined_units:
            self._load_predefined_stage_defaults(stage)
        if auto_recommend:
            self.run_min_spec_for_current()

    def apply_active_query(self, query: ActiveExperimentQuery) -> None:
        """Apply an Active Learning experiment query's squad & placements directly onto the current stage."""
        if self._current_stage is None:
            return
        self._stop_and_clear_sim()
        self._rec_seq += 1
        avg_rar = round(
            sum(m.loadout.operator.rarity for m in query.members) / max(1, len(query.members)), 2
        )
        rec = MinSpecRecommendation(
            stage_id=query.stage_id,
            stage_code=query.stage_code,
            stage_name=query.stage_name,
            members=list(query.members),
            placements=list(query.placements),
            evaluation=query.evaluation,
            total_spec_cost=query.total_spec_cost,
            avg_rarity=avg_rar,
        )
        self._current_rec = rec
        self._custom_squad = [m.loadout for m in query.members]
        if query.placements:
            self._active_placements = compute_default_deploy_order(
                self._current_stage,
                query.placements,
                stage_repo=self.repo,
                roster=self.roster,
            )
        else:
            self._active_placements = []
        self._retreat_policies = dict(rec.retreat_policies)
        self._skill_timings = dict(rec.skill_timings)
        self._redeploy_targets = dict(rec.redeploy_targets)
        self._sync_action_buttons()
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
            f"[능동학습 · {query.stage_code}] {query.probe_kind} 편성({len(query.members)}명) 및 배치 자동 표시"
        )

    # ------------------------------------------------------------------ Manual Squad & Direct Placement
    def _filter_manual_op_combo(self, text: str) -> None:
        q = text.strip().lower()
        q_cho = is_chosung_query(q)
        self.manual_op_combo.blockSignals(True)
        self.manual_op_combo.clear()
        count = 0
        for lo, name_l, cho, lid_l in self._loadout_search_index:
            if q:
                if q_cho:
                    if q not in cho:
                        continue
                elif q not in name_l and q not in lid_l and q not in cho:
                    continue
            self.manual_op_combo.addItem(
                f"{lo.operator.name} [{lo.skill_short_label}] ({lo.operator.rarity}★)",
                lo.loadout_id,
            )
            count += 1
            if count >= 60:
                break
        self.manual_op_combo.blockSignals(False)

    def _current_picker_loadout(self) -> OperatorLoadout | None:
        if self.controller is None or not hasattr(self, "manual_op_combo"):
            return None
        lid = str(self.manual_op_combo.currentData() or "")
        return self.controller.loadout_by_id.get(lid)

    def _sync_picker_to_loadout(self, lo: OperatorLoadout) -> None:
        if not hasattr(self, "manual_op_combo"):
            return
        idx = self.manual_op_combo.findData(lo.loadout_id)
        if idx >= 0:
            self.manual_op_combo.setCurrentIndex(idx)
            return
        self.manual_op_search.blockSignals(True)
        self.manual_op_search.setText(lo.operator.name)
        self.manual_op_search.blockSignals(False)
        self._filter_manual_op_combo(lo.operator.name)
        idx = self.manual_op_combo.findData(lo.loadout_id)
        if idx >= 0:
            self.manual_op_combo.setCurrentIndex(idx)

    def _emit_active_placements(self) -> None:
        if self.chk_show_place.isChecked():
            self.placements_ready.emit(placements_to_canvas_tuples(self._active_placements))
        else:
            self.placements_ready.emit([])

    def _emit_squad_dock(self) -> None:
        rows_cnt = self._current_stage.tiles.rows if self._current_stage else 0
        placed_by_char = {
            p.loadout.operator.char_id: p for p in self._active_placements if not p.is_token
        }
        entries = [(lo, placed_by_char.get(lo.operator.char_id)) for lo in self._custom_squad]
        self.squad_dock_changed.emit(entries, rows_cnt)

    def validate_loadout_drag_tile(self, loadout_id: str, row: int, col: int) -> tuple[bool, str]:
        if self._current_stage is None or self.controller is None:
            return False, ""
        lo = self.controller.loadout_by_id.get(loadout_id)
        if lo is None:
            return False, ""
        grid = self._current_stage.tile_grid
        if not (0 <= row < len(grid) and 0 <= col < len(grid[0])):
            return False, lo.operator.name
        ok, _ = can_place_loadout_on_cell(lo, grid[row][col])
        sk = f"S{lo.skill_slot}" if lo.skill_slot > 0 else "평타"
        return ok, f"{lo.operator.name} {sk}"

    def preview_loadout_range(
        self, loadout_id: str, row: int, col: int, direction: int
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], str]:
        if self._current_stage is None or self.controller is None:
            return [], [], ""
        lo = self.controller.loadout_by_id.get(loadout_id)
        if lo is None:
            return [], [], ""
        hint = create_manual_placement_hint(
            self._current_stage, lo, row, col, direction, roster=self._effective_sim_roster()
        )
        sk = f"S{lo.skill_slot}" if lo.skill_slot > 0 else "평타"
        return list(hint.base_range_cells), list(hint.skill_range_cells), f"{lo.operator.name} {sk}"

    def get_placed_loadout_id_at(self, row: int, col: int) -> str | None:
        for p in self._active_placements:
            if not p.is_token and p.row == row and p.col == col:
                return p.loadout.loadout_id
        return None

    def focus_loadout_by_id(self, loadout_id: str) -> None:
        if self.controller is None:
            return
        lo = self.controller.loadout_by_id.get(loadout_id)
        if lo is None:
            return
        self._sync_picker_to_loadout(lo)
        cid = lo.operator.char_id
        for p in self._active_placements:
            if not p.is_token and p.loadout.operator.char_id == cid:
                self.tile_focus_requested.emit(p.row, p.col)
                break
        self._populate_squad_table(select_char_id=cid)

    def place_loadout_by_id(self, loadout_id: str, row: int, col: int, direction: int) -> None:
        """Commit an Arknights-style drag-and-drop + direction-drag placement."""
        if self._current_stage is None or self.controller is None:
            return
        lo = self.controller.loadout_by_id.get(loadout_id)
        if lo is None:
            return
        grid = self._current_stage.tile_grid
        if not (0 <= row < len(grid) and 0 <= col < len(grid[0])):
            return
        cell = grid[row][col]
        ok, err_msg = can_place_loadout_on_cell(lo, cell)
        if not ok:
            self.status_message.emit(err_msg)
            return

        cid = lo.operator.char_id
        existing_idx = next((i for i, cur in enumerate(self._custom_squad) if cur.operator.char_id == cid), -1)
        if existing_idx < 0:
            if len(self._custom_squad) >= 13:
                self.status_message.emit("편성은 최대 13명까지 추가할 수 있습니다.")
                return
            self._custom_squad.append(lo)
        else:
            self._custom_squad[existing_idx] = lo

        d_idx = int(direction) % 4
        new_hint = create_manual_placement_hint(
            self._current_stage, lo, row, col, d_idx, roster=self._effective_sim_roster()
        )

        old_rc: tuple[int, int] | None = None
        for p in self._active_placements:
            if not p.is_token and p.loadout.operator.char_id == cid:
                old_rc = (p.row, p.col)
                break

        evicted_owner_rcs: set[tuple[int, int]] = set()
        evicted_owner_cids: set[str] = set()
        for p in self._active_placements:
            if not p.is_token and (p.row, p.col) == (row, col) and p.loadout.operator.char_id != cid:
                evicted_owner_rcs.add((p.row, p.col))
                evicted_owner_cids.add(p.loadout.operator.char_id)

        filtered: list[TilePlacementHint] = []
        for p in self._active_placements:
            if not p.is_token and p.loadout.operator.char_id == cid:
                continue
            if p.is_token and (
                (old_rc is not None and p.owner_rc == old_rc)
                or p.loadout.operator.char_id == cid
                or (p.owner_rc in evicted_owner_rcs)
                or (p.loadout.operator.char_id in evicted_owner_cids)
            ):
                continue
            if (p.row, p.col) == (row, col):
                continue
            filtered.append(p)
        filtered.append(new_hint)
        self._active_placements = filtered

        if old_rc is not None and old_rc in self._retreat_policies:
            self._retreat_policies[(row, col)] = self._retreat_policies.pop(old_rc)
        if old_rc is not None and old_rc in self._skill_timings:
            self._skill_timings[(row, col)] = self._skill_timings.pop(old_rc)
        if old_rc is not None and old_rc in self._redeploy_targets:
            self._redeploy_targets[(row, col)] = self._redeploy_targets.pop(old_rc)

        self._stop_and_clear_sim()
        self._reevaluate_custom_squad()
        self._populate_squad_table(select_char_id=cid)
        self._emit_active_placements()
        self.tile_focus_requested.emit(row, col)
        rows_cnt = self._current_stage.tiles.rows
        u_row = max(0, (rows_cnt - 1) - row)
        self.status_message.emit(
            f"드래그 배치 완료: {lo.operator.name} [{lo.skill_short_label}] → ({col},{u_row}) {DIR_LABELS[d_idx]}"
        )

    def _reevaluate_custom_squad(self) -> None:
        """Re-score current `_custom_squad` with Multi-Simplex Transformer without altering manual placements."""
        if self._current_stage is None or self.controller is None:
            return
        if not self._custom_squad:
            self._current_rec = None
            self.simplex_browser.setHtml(self._default_idle_html())
            self._sync_action_buttons()
            return
        _, _, cost_mode = self.preset_combo.currentData() or (0.60, None, "pure_spec")
        ev, members, total_cost, avg_rar = self.controller.evaluate_loadouts(
            self._current_stage,
            self._custom_squad,
            roster=self.roster,
            cost_mode=str(cost_mode),
            mc_samples=3,
        )
        self._current_rec = MinSpecRecommendation(
            stage_id=self._current_stage.stage_id,
            stage_code=self._current_stage.code,
            stage_name=self._current_stage.name,
            members=members,
            placements=list(self._active_placements),
            evaluation=ev,
            total_spec_cost=total_cost,
            avg_rarity=avg_rar,
        )
        self.simplex_browser.setHtml(
            format_simplex_dashboard_html(
                ev,
                total_spec_cost=total_cost,
                member_count=len(members),
                avg_rarity=avg_rar,
            )
        )
        self._sync_action_buttons()

    def _add_manual_operator_to_squad(self) -> None:
        if self._current_stage is None or self.controller is None:
            return
        lo = self._current_picker_loadout()
        if lo is None:
            return
        cid = lo.operator.char_id
        existing_idx = next((i for i, cur in enumerate(self._custom_squad) if cur.operator.char_id == cid), -1)
        if existing_idx < 0:
            if len(self._custom_squad) >= 13:
                QMessageBox.warning(self, "편성 초과", "편성은 최대 13명까지 추가할 수 있습니다.")
                return
            self._custom_squad.append(lo)
        else:
            self._custom_squad[existing_idx] = lo
            # If already placed on map, refresh its placement hint with the updated skill loadout
            for i, p in enumerate(self._active_placements):
                if not p.is_token and p.loadout.operator.char_id == cid:
                    self._active_placements[i] = create_manual_placement_hint(
                        self._current_stage, lo, p.row, p.col, p.direction, roster=self.roster
                    )
                    break

        self._stop_and_clear_sim()
        self._reevaluate_custom_squad()
        self._populate_squad_table(select_char_id=cid)
        self._emit_active_placements()
        self.status_message.emit(
            f"편성 추가: {lo.operator.name} [{lo.skill_short_label}] (현재 {len(self._custom_squad)}명)"
        )

    def _place_selected_operator_on_tile(self) -> None:
        if self._current_stage is None or self.controller is None or self._selected_cell is None:
            return
        lo = self._current_picker_loadout()
        if lo is None:
            return
        cell = self._selected_cell
        ok, err_msg = can_place_loadout_on_cell(lo, cell)
        if not ok:
            QMessageBox.warning(self, "배치 불가 타일", err_msg)
            return

        cid = lo.operator.char_id
        # Ensure operator is in custom squad
        existing_idx = next((i for i, cur in enumerate(self._custom_squad) if cur.operator.char_id == cid), -1)
        if existing_idx < 0:
            if len(self._custom_squad) >= 13:
                QMessageBox.warning(self, "편성 초과", "편성은 최대 13명까지 추가할 수 있습니다.")
                return
            self._custom_squad.append(lo)
        else:
            self._custom_squad[existing_idx] = lo

        d_idx = int(self.manual_dir_combo.currentData() or 0)
        new_hint = create_manual_placement_hint(
            self._current_stage, lo, cell.row, cell.col, d_idx, roster=self._effective_sim_roster()
        )

        # Remove previous placement of this same operator (and any tokens owned by its old tile)
        old_rc: tuple[int, int] | None = None
        for p in self._active_placements:
            if not p.is_token and p.loadout.operator.char_id == cid:
                old_rc = (p.row, p.col)
                break

        evicted_owner_rcs: set[tuple[int, int]] = set()
        evicted_owner_cids: set[str] = set()
        for p in self._active_placements:
            if not p.is_token and (p.row, p.col) == (cell.row, cell.col) and p.loadout.operator.char_id != cid:
                evicted_owner_rcs.add((p.row, p.col))
                evicted_owner_cids.add(p.loadout.operator.char_id)

        filtered: list[TilePlacementHint] = []
        for p in self._active_placements:
            if not p.is_token and p.loadout.operator.char_id == cid:
                continue
            if p.is_token and (
                (old_rc is not None and p.owner_rc == old_rc)
                or p.loadout.operator.char_id == cid
                or (p.owner_rc in evicted_owner_rcs)
                or (p.loadout.operator.char_id in evicted_owner_cids)
            ):
                continue
            # Also evict any operator/token currently occupying the target tile
            if (p.row, p.col) == (cell.row, cell.col):
                continue
            filtered.append(p)

        filtered.append(new_hint)
        self._active_placements = filtered

        if old_rc is not None and old_rc in self._retreat_policies:
            self._retreat_policies[(cell.row, cell.col)] = self._retreat_policies.pop(old_rc)
        if old_rc is not None and old_rc in self._skill_timings:
            self._skill_timings[(cell.row, cell.col)] = self._skill_timings.pop(old_rc)
        if old_rc is not None and old_rc in self._redeploy_targets:
            self._redeploy_targets[(cell.row, cell.col)] = self._redeploy_targets.pop(old_rc)

        self._stop_and_clear_sim()
        self._reevaluate_custom_squad()
        self._populate_squad_table(select_char_id=cid)
        self._emit_active_placements()
        self.tile_focus_requested.emit(cell.row, cell.col)
        rows_cnt = self._current_stage.tiles.rows
        u_row = max(0, (rows_cnt - 1) - cell.row)
        self.status_message.emit(
            f"직접 배치: {lo.operator.name} [{lo.skill_short_label}] → ({cell.col},{u_row}) {DIR_LABELS[d_idx % 4]}"
        )

    def recommend_placements_for_custom_squad(self) -> None:
        """Compute & apply optimal tile placements for the user's currently prepared squad."""
        if self._current_stage is None or self.controller is None or not self._custom_squad:
            return
        self._stop_and_clear_sim()
        _, _, cost_mode = self.preset_combo.currentData() or (0.60, None, "pure_spec")
        rec = self.controller.recommend_placements_for_loadouts(
            self._current_stage,
            self._custom_squad,
            roster=self._effective_sim_roster(),
            cost_mode=str(cost_mode),
            mc_samples=6,
        )
        self._current_rec = rec
        if rec.placements:
            self._active_placements = compute_default_deploy_order(
                self._current_stage,
                rec.placements,
                stage_repo=self.repo,
                roster=self._effective_sim_roster(),
            )
        else:
            self._active_placements = []
        self._retreat_policies = dict(rec.retreat_policies)
        self._skill_timings = dict(rec.skill_timings)
        self._redeploy_targets = dict(rec.redeploy_targets)
        self._sync_action_buttons()
        self.simplex_browser.setHtml(
            format_simplex_dashboard_html(
                rec.evaluation,
                total_spec_cost=rec.total_spec_cost,
                member_count=len(rec.members),
                avg_rarity=rec.avg_rarity,
            )
        )
        self._populate_squad_table()
        self._emit_active_placements()
        placed_ops = sum(1 for p in self._active_placements if not p.is_token)
        self.status_message.emit(
            f"[{rec.stage_code}] 사용자 편성({len(self._custom_squad)}명) 최적 배치 추천 완료: "
            f"{placed_ops}명 배치 · 예측 {rec.evaluation.clear_prob*100:.0f}%"
        )

    def _rotate_selected_placement(self) -> None:
        if self._current_stage is None:
            return
        row = self.squad_table.currentRow()
        if row < 0:
            return
        it = self.squad_table.item(row, 0)
        if it is None:
            return
        meta = it.data(Qt.UserRole)
        if not isinstance(meta, tuple) or len(meta) != 3 or meta[0] != "op" or meta[2] is None:
            return
        cid = str(meta[1])
        rc = meta[2]
        for i, p in enumerate(self._active_placements):
            if not p.is_token and p.loadout.operator.char_id == cid and (p.row, p.col) == rc:
                new_dir = (p.direction + 1) % 4
                self._active_placements[i] = create_manual_placement_hint(
                    self._current_stage,
                    p.loadout,
                    p.row,
                    p.col,
                    new_dir,
                    roster=self.roster,
                    reason=p.reason,
                )
                self._stop_and_clear_sim()
                self._populate_squad_table(select_char_id=cid)
                self._emit_active_placements()
                self.tile_focus_requested.emit(p.row, p.col)
                self.status_message.emit(
                    f"방향 회전: {p.loadout.operator.name} → {DIR_LABELS[new_dir]}"
                )
                return

    def _remove_selected_operator(self) -> None:
        row = self.squad_table.currentRow()
        if row < 0:
            return
        it = self.squad_table.item(row, 0)
        if it is None:
            return
        meta = it.data(Qt.UserRole)
        if not isinstance(meta, tuple) or len(meta) != 3:
            return
        kind, cid, rc = meta
        if kind != "op":
            return
        self._custom_squad = [lo for lo in self._custom_squad if lo.operator.char_id != cid]
        self._active_placements = [
            p
            for p in self._active_placements
            if not (
                (not p.is_token and p.loadout.operator.char_id == cid)
                or (p.is_token and rc is not None and p.owner_rc == rc)
            )
        ]
        if rc is not None:
            self._retreat_policies.pop(rc, None)
            self._skill_timings.pop(rc, None)
            self._redeploy_targets.pop(rc, None)
        self._stop_and_clear_sim()
        self._reevaluate_custom_squad()
        self._populate_squad_table()
        self._emit_active_placements()
        self.status_message.emit(f"편성에서 제거 완료 (남은 인원 {len(self._custom_squad)}명)")

    def _clear_squad_and_placements(self) -> None:
        self._stop_and_clear_sim()
        self._current_rec = None
        self._custom_squad = []
        self._active_placements = []
        self._retreat_policies = {}
        self._skill_timings = {}
        self._redeploy_targets = {}
        self.squad_table.setRowCount(0)
        self.simplex_browser.setHtml(self._default_idle_html())
        self._sync_action_buttons()
        self.placements_ready.emit([])
        self._emit_squad_dock()
        self.status_message.emit("현재 편성과 배치를 초기화했습니다.")

    def _refresh_model_badge(self) -> None:
        all_records = self.clear_store.load_all(include_excluded=True)
        records, _ = self.clear_store.load_for_training()
        excluded_cnt = len(all_records) - len(records)
        clears = sum(1 for r in records if r.cleared)
        fails = len(records) - clears
        excl_txt = f" · 제외 {excluded_cnt}건" if excluded_cnt > 0 else ""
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
                f"심플렉스 트랜스포머 학습됨 · 신뢰 {len(records)}건 (성공 {clears}/실패 {fails}{excl_txt} · "
                f"적합도 {mm.last_accuracy*100:.0f}%) · 로스터: {roster_mode}"
            )
        else:
            self.model_badge.setText(
                f"심플렉스 트랜스포머 [물리 초기값] · 신뢰 {len(records)}건 (성공 {clears}/실패 {fails}{excl_txt}) · 로스터: {roster_mode}"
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
        self._custom_squad = [m.loadout for m in rec.members]
        if rec.is_predefined_stage or rec.sim_verified_stars >= 0:
            self._active_placements = list(rec.placements)
        elif self._current_stage is not None and rec.placements:
            self._active_placements = compute_default_deploy_order(
                self._current_stage,
                rec.placements,
                stage_repo=self.repo,
                roster=self._effective_sim_roster(),
            )
        else:
            self._active_placements = list(rec.placements)
        self._retreat_policies = dict(rec.retreat_policies)
        self._skill_timings = dict(rec.skill_timings)
        self._redeploy_targets = dict(rec.redeploy_targets)
        self._sync_action_buttons()

        dash_html = format_simplex_dashboard_html(
            rec.evaluation,
            total_spec_cost=rec.total_spec_cost,
            member_count=len(rec.members),
            avg_rarity=rec.avg_rarity,
        )
        if rec.is_predefined_stage:
            star_badge = (
                f" · <span style='color:#34d399;'>시뮬레이션 {rec.sim_verified_stars}★ 배치 검증 완료</span>"
                if rec.sim_verified_stars >= 3
                else (
                    f" · <span style='color:#fbbf24;'>시뮬레이션 {rec.sim_verified_stars}★ 배치 탐색됨</span>"
                    if rec.sim_verified_stars >= 1
                    else ""
                )
            )
            dash_html = (
                f"<div style='color:#fbbf24;font-weight:700;font-size:11px;margin-bottom:4px;'>"
                f"★ 공식 고정 편성 스테이지 ({len(rec.members)}명 고정 스펙 적용){star_badge}</div>"
                + dash_html
            )
        self.simplex_browser.setHtml(dash_html)
        self._populate_squad_table()

        self._emit_active_placements()
        self.status_message.emit(
            f"[{rec.stage_code}] AI 편성·배치 추천 완료: {len(rec.members)}명 · 예측 {rec.evaluation.clear_prob*100:.0f}%"
        )
        if self._auto_sim_after_rec:
            self._auto_sim_after_rec = False
            if self._active_placements:
                self.run_battle_sim_for_current()

    def _populate_squad_table(
        self,
        *,
        select_rc: tuple[int, int] | None = None,
        select_char_id: str | None = None,
    ) -> None:
        """Render placed operators (in deploy order) + tokens + any unplaced custom squad members."""
        rows_cnt = self._current_stage.tiles.rows if self._current_stage else 0
        mem_by_lid = (
            {m.loadout.loadout_id: m for m in self._current_rec.members}
            if self._current_rec is not None
            else {}
        )
        # Group tokens right after their owning operator while preserving operator deploy order
        ops_in_order = [p for p in self._active_placements if not p.is_token]
        placed_char_ids = {p.loadout.operator.char_id for p in ops_in_order}
        tok_by_owner: dict[tuple[int, int], list[TilePlacementHint]] = {}
        orphan_toks: list[TilePlacementHint] = []
        for p in self._active_placements:
            if p.is_token:
                if p.owner_rc is not None:
                    tok_by_owner.setdefault(p.owner_rc, []).append(p)
                else:
                    orphan_toks.append(p)

        # (cols_5, meta=(kind, char_id, rc_or_none), is_tok, is_unplaced, tooltip)
        table_rows: list[tuple[list[str], tuple[str, str, tuple[int, int] | None], bool, bool, str]] = []
        order_num = 0
        for p in ops_in_order:
            order_num += 1
            op = p.loadout.operator
            sk = f"S{p.loadout.skill_slot}" if p.loadout.skill_slot > 0 else "평타"
            spec_str = f"{sk} · DP{op.cost}"
            u_row = max(0, (rows_cnt - 1) - p.row) if rows_cnt else p.row
            pos_txt = f"({p.col},{u_row}) {DIR_LABELS[p.direction % 4].split()[0]}"
            rd_hint = self._redeploy_targets.get((p.row, p.col))
            rd_tip = ""
            if rd_hint is not None:
                u_row_rd = max(0, (rows_cnt - 1) - rd_hint.row) if rows_cnt else rd_hint.row
                pos_txt = f"({p.col},{u_row})→({rd_hint.col},{u_row_rd})"
                rd_tip = f" · 2차 이동 재배치: ({rd_hint.col},{u_row_rd}) {DIR_LABELS[rd_hint.direction % 4].split()[0]}"
            table_rows.append(
                (
                    [f"#{order_num}", f"{op.name}", spec_str, p.role_tag, pos_txt],
                    ("op", op.char_id, (p.row, p.col)),
                    False,
                    False,
                    f"{op.name} ({op.rarity}★) {sk} · 재배치 {op.respawn_time}s · 배치 이유: {p.reason}{rd_tip}",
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
                        ("tok", op.char_id, (tp.row, tp.col)),
                        True,
                        False,
                        tp.reason,
                    )
                )

        for tp in orphan_toks:
            u_row_t = max(0, (rows_cnt - 1) - tp.row) if rows_cnt else tp.row
            pos_t = f"({tp.col},{u_row_t}) {DIR_LABELS[tp.direction % 4].split()[0]}"
            slot_t = "배치-1" if tp.uses_deploy_limit else "배치0"
            table_rows.append(
                (
                    ["↳", f"  {tp.token_name}", slot_t, tp.role_tag, pos_t],
                    ("tok", tp.loadout.operator.char_id, (tp.row, tp.col)),
                    True,
                    False,
                    tp.reason,
                )
            )

        # Unplaced custom squad members
        for lo in self._custom_squad:
            if lo.operator.char_id in placed_char_ids:
                continue
            op = lo.operator
            sk = f"S{lo.skill_slot}" if lo.skill_slot > 0 else "평타"
            m = mem_by_lid.get(lo.loadout_id)
            role_txt = m.role_tag if m is not None else PROF_KR.get(op.profession, op.profession)
            table_rows.append(
                (
                    ["—", f"{op.name}", f"{sk} · DP{op.cost}", role_txt, "미배치"],
                    ("op", op.char_id, None),
                    False,
                    True,
                    f"{op.name} ({op.rarity}★) {sk} · 타일을 선택해 직접 배치하거나 [내 편성 배치 추천]을 누르세요.",
                )
            )

        self.squad_table.setRowCount(len(table_rows))
        sel_row_idx = -1
        for r_idx, (vals, meta, is_tok_row, is_unplaced, tip) in enumerate(table_rows):
            rc_data = meta[2]
            if select_char_id is not None and meta[0] == "op" and meta[1] == select_char_id:
                sel_row_idx = r_idx
            elif select_rc is not None and rc_data == select_rc:
                sel_row_idx = r_idx
            for c_idx, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setToolTip(tip)
                if c_idx in (0, 2, 3, 4):
                    it.setTextAlignment(Qt.AlignCenter)
                if c_idx == 0 and not is_tok_row and not is_unplaced:
                    it.setForeground(QColor("#38bdf8"))
                if is_unplaced and c_idx in (0, 4):
                    it.setForeground(QColor("#fbbf24"))
                if is_tok_row:
                    it.setForeground(QColor("#2dd4bf") if vals[3] != "함정" else QColor("#fb923c"))
                it.setData(Qt.UserRole, meta)
                self.squad_table.setItem(r_idx, c_idx, it)

            if is_tok_row:
                for col_i, lbl_t in ((5, "소환연동"), (6, "—")):
                    tok_it = QTableWidgetItem(lbl_t)
                    tok_it.setTextAlignment(Qt.AlignCenter)
                    tok_it.setForeground(QColor("#64748b"))
                    tok_it.setData(Qt.UserRole, meta)
                    self.squad_table.setItem(r_idx, col_i, tok_it)
            elif is_unplaced or rc_data is None:
                for col_i, lbl_u in ((5, "대기"), (6, "—")):
                    unp_it = QTableWidgetItem(lbl_u)
                    unp_it.setTextAlignment(Qt.AlignCenter)
                    unp_it.setForeground(QColor("#64748b"))
                    unp_it.setData(Qt.UserRole, meta)
                    self.squad_table.setItem(r_idx, col_i, unp_it)
            else:
                cb = QComboBox()
                cb.setStyleSheet("QComboBox { font-size:10px; padding:1px 3px; }")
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

                cb_sk = QComboBox()
                cb_sk.setStyleSheet("QComboBox { font-size:10px; padding:1px 3px; }")
                cur_tm = self._skill_timings.get(rc_data, "auto")
                cur_sk_i = 0
                for idx_t, (t_key, t_lbl) in enumerate(SKILL_TIMING_OPTIONS):
                    cb_sk.addItem(t_lbl, t_key)
                    if t_key == cur_tm:
                        cur_sk_i = idx_t
                cb_sk.setCurrentIndex(cur_sk_i)
                cb_sk.currentIndexChanged.connect(
                    lambda _i, rc=rc_data, box=cb_sk: self._on_skill_timing_changed(rc, str(box.currentData() or "auto"))
                )
                self.squad_table.setCellWidget(r_idx, 6, cb_sk)

        if sel_row_idx >= 0:
            self.squad_table.selectRow(sel_row_idx)
        self._emit_squad_dock()

    def _on_retreat_policy_changed(self, rc: tuple[int, int], policy: str) -> None:
        self._retreat_policies[rc] = policy

    def _on_skill_timing_changed(self, rc: tuple[int, int], timing: str) -> None:
        self._skill_timings[rc] = timing

    def _move_selected_deploy_order(self, delta: int) -> None:
        row = self.squad_table.currentRow()
        if row < 0 or not self._active_placements:
            return
        it = self.squad_table.item(row, 0)
        if it is None:
            return
        meta = it.data(Qt.UserRole)
        if not isinstance(meta, tuple) or len(meta) != 3 or meta[0] != "op" or meta[2] is None:
            return
        rc = meta[2]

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
        if checked and self._active_placements:
            self.placements_ready.emit(placements_to_canvas_tuples(self._active_placements))
        else:
            self.placements_ready.emit([])

    def _on_squad_row_clicked(self, row: int, _col: int) -> None:
        it = self.squad_table.item(row, 0)
        if it is None:
            return
        meta = it.data(Qt.UserRole)
        if not isinstance(meta, tuple) or len(meta) != 3:
            return
        kind, cid, rc = meta
        if kind == "op":
            lo = next((u for u in self._custom_squad if u.operator.char_id == cid), None)
            if lo is not None:
                self._sync_picker_to_loadout(lo)
        if isinstance(rc, tuple) and len(rc) == 2:
            self.tile_focus_requested.emit(int(rc[0]), int(rc[1]))

    # ------------------------------------------------------------------ Active Learning Queue
    def refresh_active_queries(self) -> None:
        if self.controller is None:
            return
        self.btn_refresh_al.setEnabled(False)
        self.btn_refresh_al.setText("계산 중...")
        records, _ = self.clear_store.load_for_training()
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
                lambda _b, qq=q: self.active_query_jump_requested.emit(qq)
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
        if self._current_stage is None or self.loadout_engine is None:
            return
        if self._current_rec is not None and self._current_rec.members:
            members = [m.to_clear_member() for m in self._current_rec.members]
            stage_id = self._current_rec.stage_id
            stage_code = self._current_rec.stage_code
        elif self._custom_squad:
            members = [
                ClearSquadMember(
                    char_id=lo.operator.char_id,
                    skill_slot=lo.skill_slot,
                    phase=lo.operator.max_phase,
                    level=lo.operator.max_level,
                    is_core=False,
                )
                for lo in self._custom_squad
            ]
            stage_id = self._current_stage.stage_id
            stage_code = self._current_stage.code
        else:
            return
        self._open_record_dialog_and_save(
            stage_id=stage_id,
            stage_code=stage_code,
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
            if self._custom_squad:
                self._reevaluate_custom_squad()
            elif self.is_active_learning_mode():
                self.run_min_spec_for_current()

    def retrain_model(self) -> None:
        if self.controller is None:
            return
        records, c_weights = self.clear_store.load_for_training()
        if not records:
            self.controller.model_manager.reset_to_physics_prior()
            self._refresh_model_badge()
            self.status_message.emit("학습 가능한 신뢰 기록이 없어 물리 초기값으로 초기화했습니다.")
            return
        self.btn_retrain.setEnabled(False)
        self.btn_retrain.setText("학습 중...")
        worker = _TrainWorker(self.controller, records, self.roster, contributor_weights=c_weights)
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
            if self._custom_squad:
                self._reevaluate_custom_squad()
            elif self.is_active_learning_mode():
                self.run_min_spec_for_current()
        if self._current_queries:
            self.refresh_active_queries()

    def _on_train_failed(self, err: str) -> None:
        self.btn_retrain.setEnabled(True)
        self.btn_retrain.setText("모델 재학습")
        self.status_message.emit(f"모델 학습 실패: {err}")

    def _save_local_contributor_name(self) -> None:
        if not hasattr(self, "local_name_edit"):
            return
        txt = self.local_name_edit.text().strip()
        if not txt:
            return
        prof = self.clear_store.set_local_profile(display_name=txt)
        self._refresh_contributors_table(run_physics_audit=False)
        self.status_message.emit(f"로컬 제출자 이름 저장: {prof.display_name} ({prof.contributor_id})")

    def _selected_contributor_id(self) -> str | None:
        if not hasattr(self, "contrib_table"):
            return None
        row = self.contrib_table.currentRow()
        if row < 0:
            return None
        it = self.contrib_table.item(row, 0)
        if it is None:
            return None
        cid = str(it.data(Qt.UserRole) or "").strip()
        return cid or None

    def _refresh_contributors_table(self, *, run_physics_audit: bool = False) -> None:
        if not hasattr(self, "contrib_table"):
            return
        outlier_fn = None
        if run_physics_audit and self.controller is not None:
            st_cache: dict[str, StageProfile | None] = {}
            lo_map = self.controller.loadout_by_id

            def _check_outlier(rec: ClearRecord) -> bool:
                st_obj = st_cache.get(rec.stage_id)
                if rec.stage_id not in st_cache:
                    try:
                        st_obj = self.repo.load_stage(rec.stage_id)
                    except Exception:
                        st_obj = None
                    st_cache[rec.stage_id] = st_obj
                if st_obj is None:
                    return False
                return is_record_physics_outlier(rec, st_obj, lo_map)

            outlier_fn = _check_outlier

        items = self.clear_store.list_contributors(outlier_checker=outlier_fn)
        st_labels = {"trusted": "신뢰", "quarantined": "격리(제외)", "blocked": "차단"}
        st_colors = {"trusted": "#34d399", "quarantined": "#fbbf24", "blocked": "#fb7185"}
        susp_colors = {"정상": "#94a3b8", "검토 권장": "#fbbf24", "의심 높음": "#fb7185"}

        self.contrib_table.setRowCount(len(items))
        for r_idx, c in enumerate(items):
            name_txt = f"{c.display_name} ({c.contributor_id[:10]})" if c.display_name != c.contributor_id else c.contributor_id
            status_txt = st_labels.get(c.status, c.status)
            if c.status == "trusted" and c.trust_weight < 0.99:
                status_txt = f"신뢰({c.trust_weight:.1f})"
            cnt_txt = f"{c.total_records}건 ({c.clear_count}/{c.fail_count})"
            diag_txt = c.suspect_label
            if c.self_contradictions > 0 or c.physics_outliers > 0:
                diag_txt = f"{c.suspect_label} (모순{c.self_contradictions}/이상{c.physics_outliers})"
            tip = (
                f"제출자 ID: {c.contributor_id}\n샤드: {c.shard_path}\n"
                f"상태: {status_txt} · 가중치 {c.trust_weight:.2f}\n"
                f"기록: {c.total_records}건 (성공 {c.clear_count}, 실패 {c.fail_count}, 스테이지 {c.unique_stages}종)\n"
                f"사유: {c.reason or '-'}"
            )
            for c_idx, txt in enumerate((name_txt, status_txt, cnt_txt, diag_txt)):
                it = QTableWidgetItem(txt)
                it.setToolTip(tip)
                it.setData(Qt.UserRole, c.contributor_id)
                if c_idx in (1, 2, 3):
                    it.setTextAlignment(Qt.AlignCenter)
                if c_idx == 1:
                    it.setForeground(QColor(st_colors.get(c.status, "#e2e8f0")))
                elif c_idx == 3:
                    it.setForeground(QColor(susp_colors.get(c.suspect_label, "#94a3b8")))
                self.contrib_table.setItem(r_idx, c_idx, it)
        if run_physics_audit:
            flagged = sum(1 for c in items if c.suspect_label != "정상")
            self.status_message.emit(
                f"제출자 이상 데이터 진단 완료: 전체 {len(items)}명 중 주의/의심 {flagged}명"
            )

    def _quarantine_selected_contributor(self) -> None:
        cid = self._selected_contributor_id()
        if not cid:
            return
        self.clear_store.quarantine_contributor(cid, reason="사용자 수동 학습 제외 (롤백)")
        self._refresh_records_table()
        self.status_message.emit(f"제출자 [{cid}] 학습 제외(격리) 완료 — 깨끗한 데이터로 모델 롤백 재학습 시작")
        self.retrain_model()

    def _restore_selected_contributor(self) -> None:
        cid = self._selected_contributor_id()
        if not cid:
            return
        self.clear_store.restore_contributor(cid, trust_weight=1.0, reason="사용자 신뢰 복원")
        self._refresh_records_table()
        self.status_message.emit(f"제출자 [{cid}] 신뢰 상태 복원 — 모델 재학습 시작")
        self.retrain_model()

    def _purge_selected_contributor(self) -> None:
        cid = self._selected_contributor_id()
        if not cid:
            return
        ans = QMessageBox.question(
            self,
            "제출자 차단 및 영구 삭제",
            f"제출자 '{cid}'를 영구 차단하고 해당 샤드 파일의 모든 기록을 삭제할까요?\n"
            "(차단된 제출자의 파일은 이후 임포트 시 자동으로 거부됩니다.)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        removed = self.clear_store.block_and_purge_contributor(cid, purge_shard=True, reason="UI 차단 및 샤드 삭제")
        self._refresh_records_table()
        self.status_message.emit(f"제출자 [{cid}] 차단 및 {removed}건 삭제 완료 — 모델 롤백 재학습 시작")
        self.retrain_model()

    def _export_records_bundle(self) -> None:
        prof = self.clear_store.get_local_profile()
        sel_cid = self._selected_contributor_id()
        target_cid = sel_cid or prof.contributor_id
        default_name = f"stonefish_clears_{target_cid}.json"
        path_str, _ = QFileDialog.getSaveFileName(
            self, "클리어 데이터 번들 익스포트", default_name, "JSON Bundle (*.json);;All Files (*)"
        )
        if not path_str:
            return
        try:
            bundle = self.clear_store.export_bundle(Path(path_str), contributor_id=target_cid)
            self.status_message.emit(
                f"번들 익스포트 완료: {Path(path_str).name} ({bundle.record_count}건 · SHA-256 {bundle.sha256[:12]})"
            )
        except Exception as exc:
            QMessageBox.warning(self, "익스포트 실패", str(exc))

    def _evaluate_record_prob(self, rec: ClearRecord) -> float | None:
        if self.controller is None:
            return None
        try:
            st = self.repo.load_stage(rec.stage_id)
            ev, _, _ = self.controller.evaluate_custom_squad(st, rec.squad, mc_samples=1)
            return float(ev.clear_prob)
        except Exception:
            return None

    def _selected_record_id(self) -> str:
        row = self.rec_table.currentRow()
        if row < 0:
            return ""
        rid_item = self.rec_table.item(row, 5)
        return rid_item.text().strip() if rid_item is not None else ""

    def _refresh_records_table(self, *, run_physics_audit: bool = False) -> None:
        all_records = list(reversed(self.clear_store.load_all(include_excluded=True)))
        self._record_by_id = {r.record_id: r for r in all_records}
        reg = self.clear_store.load_trust_registry()
        op_names = (
            {lo.operator.char_id: lo.operator.name for lo in self.loadout_engine.bundle.loadouts}
            if self.loadout_engine is not None
            else {}
        )
        valid_cids = set(op_names.keys()) if op_names else None

        # Always run fast contradiction/counterexample/schema audit; add model prob check when requested
        prob_fn = self._evaluate_record_prob if run_physics_audit else None
        prev_probs = {rid: f.predicted_prob for rid, f in self._record_audit_map.items() if f.predicted_prob is not None}
        audit_map = self.clear_store.audit_records(
            prob_evaluator=prob_fn,
            valid_char_ids=valid_cids,
            include_excluded=True,
        )
        if not run_physics_audit and prev_probs:
            for rid, f in list(audit_map.items()):
                if f.predicted_prob is None and rid in prev_probs:
                    p = prev_probs[rid]
                    rec_obj = self._record_by_id.get(rid)
                    reasons = list(f.reasons)
                    sev = f.severity
                    badge = f.badge
                    if rec_obj is not None and p is not None:
                        if rec_obj.cleared and p < 0.18:
                            reasons.append(f"부정확 의심: 물리/모델 예측 클리어 확률이 {p*100:.0f}%인데 성공으로 기록됨.")
                            if sev == "ok":
                                sev, badge = "warn", "물리 괴리"
                        elif (not rec_obj.cleared) and p > 0.85:
                            reasons.append(f"부정확 의심: 물리/모델 예측 클리어 확률이 {p*100:.0f}%인데 실패로 기록됨.")
                            if sev == "ok":
                                sev, badge = "warn", "물리 괴리"
                    audit_map[rid] = RecordAuditFinding(
                        record_id=rid,
                        severity=sev,
                        badge=badge,
                        reasons=tuple(reasons),
                        counterexample_ids=f.counterexample_ids,
                        predicted_prob=p,
                    )
        self._record_audit_map = audit_map

        filt_mode = str(self.rec_filter_combo.currentData() or "all") if hasattr(self, "rec_filter_combo") else "all"
        q_txt = self.rec_search_edit.text().strip().lower() if hasattr(self, "rec_search_edit") else ""

        filtered: list[ClearRecord] = []
        for rec in all_records:
            finding = audit_map.get(rec.record_id)
            if filt_mode == "flagged" and (finding is None or finding.severity == "ok"):
                continue
            if filt_mode == "clear" and not rec.cleared:
                continue
            if filt_mode == "fail" and rec.cleared:
                continue
            sq_txt = ", ".join(
                f"{op_names.get(m.char_id, m.char_id)} S{m.skill_slot}" for m in rec.squad
            )
            if q_txt:
                hay = f"{rec.stage_code} {rec.stage_id} {sq_txt} {rec.record_id} {rec.contributor_name} {rec.notes}".lower()
                if q_txt not in hay:
                    continue
            filtered.append(rec)

        self.rec_table.setRowCount(len(filtered))
        for r_idx, rec in enumerate(filtered):
            sq_txt = ", ".join(
                f"{op_names.get(m.char_id, m.char_id)} S{m.skill_slot}" for m in rec.squad
            )
            tr = self.clear_store.get_contributor_trust(rec.contributor_id, registry=reg)
            is_excluded = tr.status != "trusted" or tr.trust_weight <= 0.0
            res_txt = f"성공 ({rec.stars}★)" if rec.cleared else "실패 (하한)"
            if is_excluded:
                res_txt = f"[제외] {res_txt}"
            who_txt = rec.contributor_name or rec.contributor_id
            if rec.fail_reason:
                who_txt = f"{who_txt} · {rec.fail_reason}"

            finding = audit_map.get(rec.record_id)
            diag_txt = finding.badge if finding is not None else "정상"
            if finding is not None and finding.predicted_prob is not None:
                diag_txt = f"{diag_txt} ({finding.predicted_prob*100:.0f}%)"
            tip_txt = "\n".join(finding.reasons) if (finding and finding.reasons) else "이상 없음"

            vals = [rec.stage_code, res_txt, diag_txt, sq_txt, who_txt, rec.record_id]
            for c_idx, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setToolTip(tip_txt)
                if is_excluded:
                    it.setForeground(QColor("#64748b"))
                elif c_idx == 1:
                    it.setTextAlignment(Qt.AlignCenter)
                    it.setForeground(QColor("#34d399") if rec.cleared else QColor("#fb7185"))
                elif c_idx == 2:
                    it.setTextAlignment(Qt.AlignCenter)
                    if finding and finding.severity == "error":
                        it.setForeground(QColor("#fb7185"))
                    elif finding and finding.severity == "warn":
                        it.setForeground(QColor("#fbbf24"))
                    else:
                        it.setForeground(QColor("#34d399"))
                self.rec_table.setItem(r_idx, c_idx, it)

        if run_physics_audit:
            n_err = sum(1 for f in audit_map.values() if f.severity == "error")
            n_warn = sum(1 for f in audit_map.values() if f.severity == "warn")
            self.status_message.emit(
                f"개별 기록 반례·이상치 점검 완료: 총 {len(all_records)}건 중 반례/모순 {n_err}건 · 주의/괴리 {n_warn}건"
            )
        self._refresh_contributors_table(run_physics_audit=run_physics_audit)
        self._refresh_model_badge()

    def _on_record_row_clicked(self, row: int, _col: int) -> None:
        rid_item = self.rec_table.item(row, 5)
        if rid_item is None:
            return
        rid = rid_item.text().strip()
        rec = self._record_by_id.get(rid)
        if rec is None:
            return
        op_names = (
            {lo.operator.char_id: lo.operator.name for lo in self.loadout_engine.bundle.loadouts}
            if self.loadout_engine is not None
            else {}
        )
        sq_detail = ", ".join(
            f"{op_names.get(m.char_id, m.char_id)} S{m.skill_slot}(E{m.phase} Lv{m.level})"
            for m in rec.squad
        )
        finding = self._record_audit_map.get(rid)
        cm_txt = " · 강습(CM)" if rec.challenge_mode else ""
        res_col = "#34d399" if rec.cleared else "#fb7185"
        res_str = f"성공 {rec.stars}★" if rec.cleared else f"실패 ({rec.fail_reason or '사유 미기재'})"
        prob_str = (
            f" · 모델 예측 <b>{finding.predicted_prob*100:.0f}%</b>"
            if (finding and finding.predicted_prob is not None)
            else ""
        )
        parts = [
            f"<div><b style='color:#38bdf8;'>[{html.escape(rec.stage_code)}]</b> "
            f"<span style='color:{res_col};font-weight:700;'>{html.escape(res_str)}</span>"
            f"{cm_txt}{prob_str} <span style='color:#64748b;'>(ID: {html.escape(rid)})</span></div>",
            f"<div style='color:#e2e8f0;margin-top:2px;'><b>편성({len(rec.squad)}명):</b> {html.escape(sq_detail)}</div>",
        ]
        if rec.notes:
            parts.append(f"<div style='color:#94a3b8;margin-top:1px;'><b>메모:</b> {html.escape(rec.notes)}</div>")
        if finding and finding.reasons:
            sev_c = "#fb7185" if finding.severity == "error" else "#fbbf24"
            r_html = "<br/>".join(f"• {html.escape(x)}" for x in finding.reasons)
            parts.append(f"<div style='color:{sev_c};margin-top:3px;font-weight:600;'>{r_html}</div>")
        else:
            parts.append("<div style='color:#34d399;margin-top:2px;'>✓ 반례·모순 및 이상 항목 없음</div>")
        self.rec_detail_browser.setHtml("".join(parts))

    def _edit_selected_record(self) -> None:
        if self.loadout_engine is None:
            return
        rid = self._selected_record_id()
        if not rid:
            return
        existing = self.clear_store.get(rid)
        if existing is None:
            return
        dlg = RecordLogDialog(
            self.loadout_engine.bundle.loadouts,
            existing_record=existing,
            parent=self,
        )
        if dlg.exec_() != QDialog.Accepted:
            return
        entered = dlg.stage_edit.text().strip()
        resolved_id = existing.stage_id if entered.lower() == existing.stage_code.lower() else entered
        resolved_code = entered
        try:
            st = self.repo.load_stage(entered)
            resolved_id = st.stage_id
            resolved_code = st.code
        except Exception:
            pass
        updated = dlg.build_record(resolved_id, resolved_code)
        if self.clear_store.update(rid, updated) is not None:
            self._refresh_records_table()
            self.status_message.emit(f"기록 [{rid}] 수정 완료 — 모델 자동 재학습 시작")
            self.retrain_model()

    def _flip_selected_record_outcome(self) -> None:
        rid = self._selected_record_id()
        if not rid:
            return
        existing = self.clear_store.get(rid)
        if existing is None:
            return
        new_cleared = not existing.cleared
        updated = existing.model_copy(
            update={
                "cleared": new_cleared,
                "stars": 3 if new_cleared else 0,
                "fail_reason": "" if new_cleared else (existing.fail_reason or "배치/화력 총량 부족"),
            }
        )
        if self.clear_store.update(rid, updated) is not None:
            self._refresh_records_table()
            lbl = "성공(3★)" if new_cleared else "실패(하한)"
            self.status_message.emit(f"기록 [{rid}] 결과 반전 → {lbl} · 모델 재학습 시작")
            self.retrain_model()

    def _import_records_json(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "클리어/실패 번들(JSON) 또는 샤드(JSONL) 선택", "", "JSON Files (*.json *.jsonl);;All Files (*)"
        )
        if not path_str:
            return
        try:
            rep = self.clear_store.import_bundle(Path(path_str))
            self._refresh_records_table()
            self.status_message.emit(f"임포트 완료 [{rep.batch_id}]: {rep.summary_kr}")
            if rep.imported_count > 0:
                self.retrain_model()
        except Exception as exc:
            QMessageBox.warning(self, "임포트 실패", str(exc))

    def _delete_selected_record(self) -> None:
        rid = self._selected_record_id()
        if not rid:
            return
        if self.clear_store.delete(rid):
            self._refresh_records_table()
            self.rec_detail_browser.setHtml("<span style='color:#94a3b8;'>선택한 기록을 삭제했습니다.</span>")
            self.status_message.emit(f"기록 [{rid}] 삭제 완료 — 모델 재학습 시작")
            self.retrain_model()

    def _reset_model(self) -> None:
        if self.controller is None:
            return
        self.controller.model_manager.reset_to_physics_prior()
        self._refresh_model_badge()
        if self._current_stage is not None:
            if self._custom_squad:
                self._reevaluate_custom_squad()
            elif self.is_active_learning_mode():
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
        records, _ = self.clear_store.load_for_training()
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
        self._custom_squad = [m.loadout for m in res.members]
        self._active_placements = compute_default_deploy_order(
            self._current_stage,
            res.placements,
            stage_repo=self.repo,
            roster=self.roster,
        )
        self._retreat_policies = {}
        self._skill_timings = {}
        self._redeploy_targets = {}
        self._reevaluate_custom_squad()
        self._populate_squad_table()
        self._sync_action_buttons()
        self._emit_active_placements()
        self.status_message.emit(
            f"[{res.reconstruction.stage_code}] 적 정보 없이 3×3 타일 패턴만으로 {len(res.members)}인 편성·배치 추론 완료"
        )

    # ------------------------------------------------------------------ Battle Simulator & 3D Playback
    def trigger_or_queue_battle_sim(self) -> None:
        """Start battle sim with current placements (auto-placing custom squad if needed)."""
        if self._current_stage is None:
            return
        if hasattr(self, "sub_tabs"):
            self.sub_tabs.setCurrentIndex(0)
        if self._active_placements:
            self.run_battle_sim_for_current()
        elif self._custom_squad:
            self.recommend_placements_for_custom_squad()
            if self._active_placements:
                self.run_battle_sim_for_current()
        elif self.is_active_learning_mode():
            self._auto_sim_after_rec = True
            if self._rec_worker is None or not self._rec_worker.isRunning():
                self.run_min_spec_for_current()
            else:
                self.status_message.emit("AI 추천 완료 즉시 전투 시뮬레이션을 시작합니다...")
        else:
            self.status_message.emit(
                "배치된 오퍼레이터가 없습니다. 직접 배치하거나 [AI 편성·배치 추천] 버튼을 눌러주세요."
            )

    def run_battle_sim_for_current(self) -> None:
        if self._current_stage is None or not self._active_placements:
            return
        self._sim_timer.stop()
        self._sim_seq += 1
        seq = self._sim_seq
        self.btn_run_sim.setEnabled(False)
        if hasattr(self, "btn_opt_sim"):
            self.btn_opt_sim.setEnabled(False)
        self.sim_panel.setVisible(True)
        self.sim_verdict_lbl.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:700; border:none;")
        self.sim_verdict_lbl.setText(f"[{self._current_stage.code}] 0.2초 틱 전투 시뮬레이션 실행 중...")
        self.sim_events_lbl.setText("")

        worker = _BattleSimWorker(
            self._current_stage,
            list(self._active_placements),
            self.repo,
            self._effective_sim_roster(),
            seq,
            respect_input_order=True,
            retreat_policies=self._retreat_policies,
            skill_timings=self._skill_timings,
            redeploy_targets=self._redeploy_targets,
        )
        worker.finished_sim.connect(self._on_sim_ready)
        worker.failed.connect(self._on_sim_failed)
        self._sim_worker = worker
        worker.start()

    def run_sim_placement_optimization(self) -> None:
        """Run failure-guided simulation placement search on the active squad & apply best layout."""
        if self._current_stage is None:
            return
        # If squad exists without placements yet (e.g. freshly opened predefined stage), seed heuristic placement first
        if not self._active_placements and self._custom_squad:
            self.recommend_placements_for_custom_squad()
        elif self._custom_squad:
            # Ensure all squad members (e.g. unplaced cards alongside pre-deployed characterInsts) are placed before optimizing
            placed_cids = {p.loadout.operator.char_id for p in self._active_placements if not p.is_token}
            unplaced_los = [lo for lo in self._custom_squad if lo.operator.char_id not in placed_cids]
            if unplaced_los and self.controller is not None:
                eff_r = self._effective_sim_roster()
                _, add_members, _, _ = self.controller.evaluate_loadouts(
                    self._current_stage, unplaced_los, roster=eff_r, mc_samples=2
                )
                extra_pl = recommend_tile_placements(self._current_stage, add_members)
                occ = {(p.row, p.col) for p in self._active_placements}
                for ep in extra_pl:
                    if (ep.row, ep.col) not in occ:
                        self._active_placements.append(ep)
                        occ.add((ep.row, ep.col))
        if not self._active_placements:
            self.status_message.emit("먼저 편성을 구성하거나 [AI 편성·배치 추천]을 실행해 주세요.")
            return

        self._sim_timer.stop()
        self._sim_seq += 1
        seq = self._sim_seq
        self.btn_run_sim.setEnabled(False)
        if hasattr(self, "btn_opt_sim"):
            self.btn_opt_sim.setEnabled(False)
        self.sim_panel.setVisible(True)
        self.sim_verdict_lbl.setStyleSheet("color:#a5b4fc; font-size:11px; font-weight:700; border:none;")
        self.sim_verdict_lbl.setText(
            f"[{self._current_stage.code}] 시뮬레이션 피드백 기반 배치·퇴각·재배치·스킬 타이밍 탐색 중..."
        )
        self.sim_events_lbl.setText("")

        worker = _OptimizePlacementWorker(
            self._current_stage,
            list(self._active_placements),
            self.repo,
            self._effective_sim_roster(),
            seq,
            retreat_policies=self._retreat_policies,
            skill_timings=self._skill_timings,
            redeploy_targets=self._redeploy_targets,
            max_evals=48,
        )
        worker.finished_opt.connect(self._on_opt_ready)
        worker.failed.connect(self._on_sim_failed)
        self._opt_worker = worker
        worker.start()

    def _on_opt_ready(self, seq: int, opt: PlacementOptimizationResult) -> None:
        if seq != self._sim_seq:
            return
        self._active_placements = list(opt.placements)
        self._retreat_policies = dict(opt.retreat_policies)
        self._skill_timings = dict(opt.skill_timings)
        self._redeploy_targets = dict(opt.redeploy_targets)
        self._populate_squad_table()
        self._emit_active_placements()
        self._emit_squad_dock()
        self._sync_action_buttons()
        self._on_sim_ready(seq, opt.sim_result)
        self.sim_verdict_lbl.setText(opt.summary_kr)
        self.status_message.emit(f"[{opt.sim_result.stage_code}] {opt.summary_kr}")

    def _on_sim_ready(self, seq: int, res: BattleSimResult) -> None:
        if seq != self._sim_seq:
            return
        self._sync_action_buttons()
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
        self._sync_action_buttons()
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
