"""PyQt5 Stage Map Viewer tab for the main Stonefish window.

Uses Stonefish's procedural 2.5D interactive map canvas (`InteractiveMapCanvas`)
so every tile can be clicked, inspected, route-highlighted, and annotated with
directional deployment markers.
"""

from __future__ import annotations

from typing import Callable

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.legacy_qt.gui_map_renderer import (
    BUILDABLE_KR,
    DEFAULT_PITCH_DEG,
    DIR_LABELS,
    HEIGHT_KR,
    PASSABLE_KR,
    TOPDOWN_PITCH_DEG,
    InteractiveMapCanvas,
    describe_tile,
    format_enemy_detail_html,
)
from src.sim.stage import StageListEntry, StageProfile, StageRepository, StageTileCell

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


class StageIndexWorker(QThread):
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


class StageLoadWorker(QThread):
    loaded = pyqtSignal(int, object)  # seq, StageProfile
    failed = pyqtSignal(int, str)

    def __init__(self, repo: StageRepository, stage_query: str, seq: int):
        super().__init__()
        self.repo = repo
        self.stage_query = stage_query
        self.seq = seq

    def run(self) -> None:
        try:
            profile = self.repo.load_stage(self.stage_query)
            self.loaded.emit(self.seq, profile)
        except Exception as exc:
            self.failed.emit(self.seq, str(exc))


class StageMapViewerTab(QWidget):
    """Interactive procedural 2.5D Stage Map Viewer tab inside `StonefishWindow`."""

    def __init__(
        self,
        status_callback: Callable[[str], None],
        *,
        stage_repo: StageRepository | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._set_status = status_callback
        self.repo = stage_repo or StageRepository()
        self._all_entries: list[StageListEntry] = []
        self._filtered_entries: list[StageListEntry] = []
        self._index_loaded = False
        self._index_worker: StageIndexWorker | None = None
        self._load_worker: StageLoadWorker | None = None
        self._load_seq = 0
        self._current_stage: StageProfile | None = None
        self._pending_stage_query: str | None = None
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(150)
        self._search_timer.timeout.connect(self._apply_filter)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left_browser())
        splitter.addWidget(self._build_center_viewer())
        splitter.addWidget(self._build_right_inspector())
        splitter.setSizes([280, 740, 390])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 1)
        root.addWidget(splitter)

    def _build_left_browser(self) -> QWidget:
        panel = QFrame()
        panel.setMinimumWidth(250)
        panel.setMaximumWidth(340)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 2, 6, 2)
        layout.setSpacing(8)

        title = QLabel("스테이지 탐색기")
        title.setStyleSheet("font-size: 13px; font-weight: 700; color: #facc15;")
        layout.addWidget(title)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("코드·이름·ID 검색 (예: 7-18, 1-7, JT8-3)")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(lambda _t: self._search_timer.start())
        self.search_input.returnPressed.connect(self._on_search_enter)
        layout.addWidget(self.search_input)

        self.type_combo = QComboBox()
        for key, label in STAGE_TYPE_LABELS.items():
            self.type_combo.addItem(label, key)
        self.type_combo.currentIndexChanged.connect(self._apply_filter)
        layout.addWidget(self.type_combo)

        self.list_count_label = QLabel("스테이지 목록 대기 중...")
        self.list_count_label.setStyleSheet("color: #a8a29e; font-size: 11px;")
        layout.addWidget(self.list_count_label)

        self.stage_list = QListWidget()
        self.stage_list.setStyleSheet(
            "QListWidget { background-color: #111115; border: 1px solid #332b18; border-radius: 6px; padding: 2px; }"
            "QListWidget::item { padding: 5px 8px; border-bottom: 1px solid #1b2432; color: #e7e5e4; }"
            "QListWidget::item:selected { background-color: #33280a; color: #fafaf9; font-weight: 600; }"
            "QListWidget::item:hover:!selected { background-color: #1a2433; }"
        )
        self.stage_list.currentRowChanged.connect(self._on_stage_row_changed)
        layout.addWidget(self.stage_list, stretch=1)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(4)
        for code in ("1-7", "7-18", "JT8-3", "H7-4"):
            btn = QPushButton(code)
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda _checked=False, c=code: self.load_stage_query(c))
            quick_row.addWidget(btn)
        layout.addLayout(quick_row)

        return panel

    def _build_center_viewer(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)

        hdr = QFrame()
        hdr.setStyleSheet(
            "QFrame { background-color: #121216; border: 1px solid #332b18; border-radius: 6px; }"
        )
        hl = QVBoxLayout(hdr)
        hl.setContentsMargins(10, 8, 10, 8)
        hl.setSpacing(5)

        top = QHBoxLayout()
        self.stage_title_label = QLabel("스테이지를 선택하세요")
        self.stage_title_label.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #fafaf9; border: none;"
        )
        top.addWidget(self.stage_title_label, stretch=1)

        self.pitch_combo = QComboBox()
        self.pitch_combo.addItem("3D 시점 (60°)", DEFAULT_PITCH_DEG)
        self.pitch_combo.addItem("낮은 3D (48°)", 48.0)
        self.pitch_combo.addItem("탑다운 (90°)", TOPDOWN_PITCH_DEG)
        self.pitch_combo.currentIndexChanged.connect(
            lambda: self.map_canvas.set_pitch_deg(float(self.pitch_combo.currentData() or DEFAULT_PITCH_DEG))
        )
        top.addWidget(self.pitch_combo)

        self.chk_routes = QCheckBox("적 경로")
        self.chk_routes.setChecked(True)
        self.chk_routes.toggled.connect(lambda v: self.map_canvas.set_show_routes(v))
        top.addWidget(self.chk_routes)

        self.chk_coords = QCheckBox("좌표")
        self.chk_coords.setChecked(False)
        self.chk_coords.toggled.connect(lambda v: self.map_canvas.set_show_coords(v))
        top.addWidget(self.chk_coords)

        btn_fit = QPushButton("화면 맞춤")
        btn_fit.clicked.connect(lambda: self.map_canvas.reset_view())
        top.addWidget(btn_fit)

        self.btn_clear_markers = QPushButton("마커 초기화 (0)")
        self.btn_clear_markers.clicked.connect(lambda: self.map_canvas.clear_markers())
        top.addWidget(self.btn_clear_markers)
        hl.addLayout(top)

        legend = QLabel(
            "<span style='color:#a8a29e;'>■ 근거리</span>  "
            "<span style='color:#facc15;'>■ 원거리(고지)</span>  "
            "<span style='color:#f87171;'>» 출현</span>  "
            "<span style='color:#fde047;'>▣ 방어선</span>  "
            "<span style='color:#fb923c;'>▲ 위험</span>  "
            "<span style='color:#34d399;'>＋ 버프</span>  "
            "<span style='color:#fbbf24;'>× 구멍</span>"
            "  |  <span style='color:#fde047;'>좌클릭: 선택·경로강조 · 우클릭: 배치마커/회전 · 휠: 확대</span>"
        )
        legend.setStyleSheet("font-size: 11px; border: none;")
        hl.addWidget(legend)
        layout.addWidget(hdr)

        self.map_canvas = InteractiveMapCanvas()
        self.map_canvas.tile_hovered.connect(self._on_tile_hovered)
        self.map_canvas.tile_selected.connect(self._on_tile_selected)
        self.map_canvas.markers_changed.connect(
            lambda n: self.btn_clear_markers.setText(f"마커 초기화 ({n})")
        )
        layout.addWidget(self.map_canvas, stretch=1)

        self.hover_info_label = QLabel(
            "타일을 좌클릭해 상세 정보·통과 경로를 확인하거나, 배치 가능 타일을 우클릭해 방향 마커를 놓으세요."
        )
        self.hover_info_label.setStyleSheet(
            "background-color: #121216; border: 1px solid #332b18; border-radius: 5px; "
            "color: #d6d3d1; font-size: 11px; padding: 4px 8px;"
        )
        layout.addWidget(self.hover_info_label)

        return panel

    def _build_right_inspector(self) -> QWidget:
        panel = QFrame()
        panel.setMinimumWidth(320)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 2, 2, 2)
        layout.setSpacing(8)

        t_title = QLabel("선택한 타일 정보")
        t_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #facc15;")
        layout.addWidget(t_title)

        self.tile_info_label = QLabel("맵에서 타일을 클릭하면 상세 정보를 표시합니다.")
        self.tile_info_label.setWordWrap(True)
        self.tile_info_label.setTextFormat(Qt.RichText)
        self.tile_info_label.setStyleSheet(
            "background-color: #121216; border: 1px solid #332b18; border-radius: 6px; "
            "padding: 8px; color: #d6d3d1; font-size: 12px;"
        )
        layout.addWidget(self.tile_info_label)

        summary_title = QLabel("스테이지 타일 · 웨이브 요약")
        summary_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #facc15;")
        layout.addWidget(summary_title)

        self.summary_box = QLabel("스테이지를 선택하면 타일 비율과 적 방어력/마법저항 분포를 표시합니다.")
        self.summary_box.setWordWrap(True)
        self.summary_box.setTextFormat(Qt.RichText)
        self.summary_box.setStyleSheet(
            "background-color: #121216; border: 1px solid #332b18; border-radius: 6px; "
            "padding: 10px; color: #d6d3d1; font-size: 12px; line-height: 1.5;"
        )
        layout.addWidget(self.summary_box)

        enemy_title = QLabel("등장 적 목록 (클릭 시 특수 기믹 · 도감 표시)")
        enemy_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #facc15;")
        layout.addWidget(enemy_title)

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
            "QTextBrowser { background-color: #121216; border: 1px solid #332b18; "
            "border-radius: 6px; padding: 8px; color: #d6d3d1; font-size: 12px; }"
        )
        self.enemy_detail_browser.setHtml(
            "<span style='color:#78716c;'>적을 클릭하면 공식 도감 설명과 특수 기믹을 표시합니다.</span>"
        )
        enemy_split.addWidget(self.enemy_detail_browser)
        enemy_split.setSizes([210, 190])
        layout.addWidget(enemy_split, stretch=1)

        return panel

    def ensure_index_loaded(self) -> None:
        if self._index_loaded or (self._index_worker and self._index_worker.isRunning()):
            return
        self.list_count_label.setText("stage_table.json 로딩 중...")
        self._set_status("스테이지 목록 불러오는 중...")
        self._index_worker = StageIndexWorker(self.repo)
        self._index_worker.loaded.connect(self._on_index_loaded)
        self._index_worker.failed.connect(self._on_index_failed)
        self._index_worker.start()

    def _on_index_loaded(self, entries: list[StageListEntry]) -> None:
        self.map_canvas.set_tile_info(self.repo.get_tile_info())
        self._all_entries = entries
        self._index_loaded = True
        self._apply_filter()
        self._set_status(f"스테이지 목록 로드 완료 ({len(entries):,}개)")
        if self._pending_stage_query:
            q = self._pending_stage_query
            self._pending_stage_query = None
            self.load_stage_query(q)
        elif self._current_stage is None and self._filtered_entries:
            self.load_stage_query("7-18")

    def _on_index_failed(self, err: str) -> None:
        self.list_count_label.setText(f"로드 실패: {err}")
        self._set_status(f"스테이지 목록 로드 실패: {err}")

    def _apply_filter(self) -> None:
        q = self.search_input.text().strip().lower()
        selected_type = self.type_combo.currentData() or "ALL"

        filtered: list[StageListEntry] = []
        for ent in self._all_entries:
            if selected_type != "ALL" and ent.stage_type != selected_type:
                continue
            if q and (
                q not in ent.code.lower()
                and q not in ent.name.lower()
                and q not in ent.stage_id.lower()
            ):
                continue
            filtered.append(ent)

        self._filtered_entries = filtered
        self.stage_list.blockSignals(True)
        self.stage_list.clear()
        for ent in filtered[:600]:
            danger = f" · {ent.danger_level}" if ent.danger_level else ""
            item = QListWidgetItem(f"{ent.code}  {ent.name}  [{ent.stage_id}]{danger}")
            item.setData(Qt.UserRole, ent.stage_id)
            self.stage_list.addItem(item)
        self.stage_list.blockSignals(False)

        shown = min(len(filtered), 600)
        extra = f" (상위 {shown}개 표시, 검색어로 좁혀보세요)" if len(filtered) > 600 else ""
        self.list_count_label.setText(f"검색 결과: {len(filtered):,}개{extra}")

    def _on_search_enter(self) -> None:
        text = self.search_input.text().strip()
        if not text:
            return
        if self._filtered_entries:
            q_low = text.lower()
            exact = next((e for e in self._filtered_entries if e.code.lower() == q_low), None)
            self.load_stage_query(exact.stage_id if exact else self._filtered_entries[0].stage_id)
        else:
            self.load_stage_query(text)

    def _on_stage_row_changed(self, row: int) -> None:
        if 0 <= row < self.stage_list.count():
            item = self.stage_list.item(row)
            if item and item.data(Qt.UserRole):
                self.load_stage_query(str(item.data(Qt.UserRole)))

    def load_stage_query(self, query: str) -> None:
        if not self._index_loaded:
            self._pending_stage_query = query
            self.ensure_index_loaded()
            return
        self._load_seq += 1
        seq = self._load_seq
        self.stage_title_label.setText(f"불러오는 중: {query} ...")
        self._set_status(f"스테이지 '{query}' 로딩 중...")
        worker = StageLoadWorker(self.repo, query, seq)
        worker.loaded.connect(self._on_stage_loaded)
        worker.failed.connect(self._on_stage_failed)
        self._load_worker = worker
        worker.start()

    def _on_stage_loaded(self, seq: int, profile: StageProfile) -> None:
        if seq != self._load_seq:
            return
        self._current_stage = profile
        danger = f" · 권장 {profile.danger_level}" if profile.danger_level else ""
        self.stage_title_label.setText(
            f"{profile.code} {profile.name}  [{profile.stage_id}]{danger}"
        )
        self.map_canvas.set_stage(profile)
        self._update_summary_and_enemies(profile)
        self._set_status(
            f"맵 로드 완료: {profile.code} {profile.name} ({profile.tiles.cols}×{profile.tiles.rows})"
        )

    def _on_stage_failed(self, seq: int, err: str) -> None:
        if seq != self._load_seq:
            return
        self.stage_title_label.setText("스테이지 로드 오류")
        self.map_canvas.set_stage(None)
        self._set_status(f"스테이지 로드 실패: {err}")

    def _update_summary_and_enemies(self, st: StageProfile) -> None:
        t = st.tiles
        e = st.enemies
        self.summary_box.setText(
            f"<b>기본 설정:</b> 배치 상한 <b>{st.character_limit}명</b> · 방어선 HP <b>{st.max_life_point}</b> · "
            f"초기 DP <b>{st.initial_cost}</b> (최대 {st.max_cost}, {st.cost_increase_time:g}초/1DP)<br/>"
            f"<b>타일 ({t.cols}×{t.rows}):</b> 배치 가능 <b>{t.total_deployable}칸</b> "
            f"(근거리 {t.melee_tiles} [{t.melee_ratio*100:.0f}%] / 원거리 {t.ranged_tiles} [{t.ranged_ratio*100:.0f}%])<br/>"
            f"<b>지형 특수:</b> 구멍 {t.hole_tiles} · 위험 {t.hazard_tiles} · 버프 {t.buff_tiles} · "
            f"경로 {len(st.routes_preview)}개 (비행 {st.fly_route_count})<br/>"
            f"<b>적 웨이브:</b> 총 <b>{e.total_enemies}체</b> "
            f"(보스 {e.boss_count}, 정예 {e.elite_count}, 비행 {e.aerial_count}, 은신 {e.stealth_count})<br/>"
            f"<b>방어/마저:</b> DEF 평균 {e.avg_def:.0f} / P90 <b>{e.p90_def:.0f}</b> · "
            f"RES 평균 {e.avg_res:.0f} / P90 <b>{e.p90_res:.0f}</b>"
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
                    item.setForeground(QColor("#facc15"))
                if ent.gimmick_tags:
                    item.setToolTip("기믹: " + ", ".join(ent.gimmick_tags))
                self.enemy_table.setItem(r_idx, c_idx, item)
        if entries:
            self.enemy_table.selectRow(0)
            self.enemy_detail_browser.setHtml(format_enemy_detail_html(entries[0]))
        else:
            self.enemy_detail_browser.setHtml("<span style='color:#78716c;'>등장 적 없음</span>")

    def _on_enemy_row_changed(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        if self._current_stage is None:
            return
        entries = self._current_stage.enemies.entries
        if 0 <= row < len(entries):
            self.enemy_detail_browser.setHtml(format_enemy_detail_html(entries[row]))

    def _on_tile_hovered(self, text: str) -> None:
        self.hover_info_label.setText(text)

    def _on_tile_selected(
        self, cell: StageTileCell | None, route_hits: int, marker_dir: int
    ) -> None:
        if cell is None:
            self.tile_info_label.setText("맵에서 타일을 클릭하면 상세 정보를 표시합니다.")
            return
        rows = self._current_stage.tiles.rows if self._current_stage else 0
        unity_row = max(0, (rows - 1) - cell.row) if rows else cell.row
        title, desc = describe_tile(cell, self.repo.get_tile_info())
        b_kr = BUILDABLE_KR.get(cell.buildable_type, cell.buildable_type)
        h_kr = HEIGHT_KR.get(cell.height_type, cell.height_type)
        p_kr = PASSABLE_KR.get(cell.passable_mask, cell.passable_mask)
        m_txt = f"<br/><b>배치 마커:</b> {DIR_LABELS[marker_dir % 4]}" if marker_dir >= 0 else ""
        self.tile_info_label.setText(
            f"<b>{title}</b> ({cell.col}, {unity_row}) [{cell.tile_key}]<br/>"
            f"{b_kr} · {h_kr} · {p_kr} · 통과 경로 {route_hits}개<br/>"
            f"<span style='color:#a8a29e;'>{desc}</span>{m_txt}"
        )
