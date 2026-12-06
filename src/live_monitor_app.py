"""Stonefish Live Monitor — standalone PyQt5 desktop GUI for Arknights monitoring.

Lightweight, OpenGL-free companion window designed to run side-by-side with
Arknights (Google Play Games PC, MuMu, LDPlayer, BlueStacks, scrcpy, etc.):

  - Read-only live window capture with instant preview & black-screen fallback
  - Automatic local roster accumulation (`records/user_roster.json`, Git-ignored)
  - Inline unscanned / unregistered operator browser with 1-click quick registration
  - Automatic battle preparation (stage + squad) & victory/defeat detection
    producing 1-click `ClearRecord` drafts synced with `ClearRecordStore`
  - Always-on-top pin toggle & screenshot/video batch scanner shortcut

Usage:
    run_live_monitor.bat
    python -m src.live_monitor_app
    python -m src.main monitor
"""

from __future__ import annotations

import html
import os
import re
import sys
import time
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QImage, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.app_icon import load_app_icon, set_windows_app_id
from src.clear_records import ClearRecord, ClearRecordStore
from src.config import ARTIFACTS_DIR, CLEAR_RECORDS_FILE, USER_ROSTER_FILE
from src.gui_search import extract_chosung, is_chosung_query
from src.live_monitor import (
    SCREEN_KIND_KR,
    LiveMonitorEvent,
    LiveMonitorSession,
    LiveRecordDraft,
    ScreenKind,
    WindowInfo,
    capture_process_window,
    list_visible_windows,
)
from src.loadout import OperatorLoadout, build_all_loadouts
from src.map_viewer_ai_panel import (
    PROF_KR,
    RecordLogDialog,
    RosterConfigDialog,
    RosterScanReviewDialog,
    _LiveCaptureWorker,
    _PortraitSyncWorker,
)
from src.models import OperatorStats
from src.portrait_matcher import PortraitSyncSummary, get_default_portrait_matcher
from src.roster import RosterEntry, UserRoster, UserRosterStore
from src.roster_scanner import RosterScanResult, list_unscanned_operators
from src.stage import StageRepository
from src.vectorizer import load_artifacts

MONITOR_STYLESHEET = """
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
QFrame#CardBox {
    background-color: #151c27;
    border: 1px solid #263244;
    border-radius: 7px;
}
QLabel#AppTitle {
    color: #38bdf8;
    font-size: 16px;
    font-weight: 700;
    background: transparent;
}
QLineEdit, QComboBox, QSpinBox {
    background-color: #18212f;
    color: #f8fafc;
    border: 1px solid #2d3b4e;
    border-radius: 5px;
    padding: 4px 8px;
    selection-background-color: #0284c7;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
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
    padding: 5px 10px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #27364d;
    border-color: #475569;
}
QPushButton:disabled {
    background-color: #141b25;
    color: #475569;
    border-color: #1e293b;
}
QTabWidget::pane {
    border: 1px solid #263244;
    border-radius: 6px;
    background: #101620;
}
QTabBar::tab {
    background: #151c27;
    color: #94a3b8;
    padding: 7px 12px;
    border: 1px solid #263244;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-size: 12px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #1e293b;
    color: #38bdf8;
}
QTableWidget {
    background-color: #0f151f;
    alternate-background-color: #131b27;
    gridline-color: #1e293b;
    border: 1px solid #263244;
    border-radius: 5px;
    color: #e2e8f0;
}
QHeaderView::section {
    background-color: #151c27;
    color: #94a3b8;
    padding: 5px 6px;
    border: none;
    border-bottom: 1px solid #263244;
    font-weight: 700;
    font-size: 12px;
}
QStatusBar {
    background-color: #151c27;
    color: #94a3b8;
    border-top: 1px solid #263244;
    font-size: 11px;
}
"""


class LiveMonitorMainWindow(QMainWindow):
    """Standalone desktop window for real-time Arknights screen monitoring."""

    def __init__(
        self,
        *,
        operators: list[OperatorStats] | None = None,
        roster_store: UserRosterStore | None = None,
        clear_store: ClearRecordStore | None = None,
        stage_repo: StageRepository | None = None,
    ):
        super().__init__()
        self.setWindowTitle("Stonefish Live Monitor — 실시간 명일방주 로스터·전투 모니터")
        self.resize(1120, 720)
        icon = load_app_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)

        if operators is None:
            bundle, _ = load_artifacts(ARTIFACTS_DIR)
            self._operators = sorted(bundle.operators, key=lambda o: (-o.rarity, o.profession, o.name))
        else:
            self._operators = sorted(operators, key=lambda o: (-o.rarity, o.profession, o.name))

        self._op_by_id: dict[str, OperatorStats] = {o.char_id: o for o in self._operators}
        self._op_search_index: list[tuple[OperatorStats, str, str, str]] = [
            (o, o.name.lower(), extract_chosung(o.name), (o.appellation or "").lower())
            for o in self._operators
        ]
        self._loadouts: list[OperatorLoadout] = build_all_loadouts(self._operators)

        self.roster_store = roster_store or UserRosterStore(USER_ROSTER_FILE)
        self.clear_store = clear_store or ClearRecordStore(CLEAR_RECORDS_FILE)
        self.stage_repo = stage_repo or StageRepository()
        self._known_stage_map, self._known_stage_names, self._stage_name_by_code = self._load_stage_maps()

        self.roster: UserRoster = self.roster_store.load()
        self.session = LiveMonitorSession(
            self._operators,
            self.roster,
            known_stage_map=self._known_stage_map,
            known_stage_names=self._known_stage_names,
        )
        self._worker: _LiveCaptureWorker | None = None
        self._portrait_sync_worker: _PortraitSyncWorker | None = None
        self._windows: list[WindowInfo] = []
        self._log_lines: list[str] = []
        self._last_preview_qimg: QImage | None = None
        self._frame_count: int = 0
        self._saved_session_records: int = 0
        self._building_roster_table = False

        self._build_ui()
        self.refresh_window_list()
        self._refresh_roster_stats()
        self._refresh_roster_tab()
        self._refresh_drafts_table()

    def _load_stage_maps(
        self,
    ) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str, str]], dict[str, str]]:
        by_code: dict[str, tuple[str, str]] = {}
        by_name: dict[str, tuple[str, str, str]] = {}
        name_of_code: dict[str, str] = {}
        try:
            for meta in self.stage_repo.list_playable_stages():
                by_code[meta.code.lower()] = (meta.stage_id, meta.code)
                if meta.name:
                    name_of_code[meta.code.lower()] = meta.name
                    norm_n = re.sub(r"[\s.,!?'\"()\[\]<>·•\-_]", "", meta.name)
                    if len(norm_n) >= 2:
                        by_name.setdefault(norm_n, (meta.stage_id, meta.code, meta.name))
        except Exception:
            pass
        return (by_code, by_name, name_of_code)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_monitoring()
        super().closeEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._last_preview_qimg is not None:
            self._render_preview_pixmap(self._last_preview_qimg)

    # ------------------------------------------------------------------ UI Construction
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Header Bar ----
        header = QFrame()
        header.setObjectName("HeaderBar")
        hl = QVBoxLayout(header)
        hl.setContentsMargins(12, 8, 12, 8)
        hl.setSpacing(6)

        row_top = QHBoxLayout()
        row_top.setSpacing(8)
        title = QLabel("Stonefish Live Monitor")
        title.setObjectName("AppTitle")
        row_top.addWidget(title)

        self.live_pill = QLabel("● 대기 중")
        self.live_pill.setStyleSheet(
            "QLabel { background:#1e293b; color:#94a3b8; border:1px solid #334155; "
            "border-radius:10px; padding:2px 10px; font-size:11px; font-weight:700; }"
        )
        row_top.addWidget(self.live_pill)
        row_top.addStretch(1)

        self.btn_batch_scan = QPushButton("📷 스크린샷·영상 스캔")
        self.btn_batch_scan.setToolTip("저장된 스크린샷이나 스크롤 녹화 영상에서 로스터를 일괄 추출합니다")
        self.btn_batch_scan.setStyleSheet(
            "QPushButton { background:#0c4a6e; color:#e0f2fe; border:1px solid #38bdf8; } "
            "QPushButton:hover { background:#0369a1; }"
        )
        self.btn_batch_scan.clicked.connect(self._open_batch_scan_dialog)
        row_top.addWidget(self.btn_batch_scan)

        self.btn_sync_portraits = QPushButton("🖼 초상화 DB")
        self.btn_sync_portraits.setToolTip(
            "ArknightsGameResource/portrait(기본·2정·스킨) 초상화 인덱스를 로컬(data/)에 구축해 실시간 스캔 정확도를 높입니다"
        )
        self.btn_sync_portraits.clicked.connect(self._start_portrait_sync)
        row_top.addWidget(self.btn_sync_portraits)
        self._refresh_portrait_btn()

        self.btn_roster_cfg = QPushButton("로스터 전체 편집")
        self.btn_roster_cfg.clicked.connect(self._open_roster_config_dialog)
        row_top.addWidget(self.btn_roster_cfg)

        self.chk_always_top = QCheckBox("📌 항상 위")
        self.chk_always_top.setToolTip("게임 창 위에 모니터 창을 고정합니다")
        self.chk_always_top.toggled.connect(self._toggle_always_on_top)
        row_top.addWidget(self.chk_always_top)
        hl.addLayout(row_top)

        # Target Process Window & Controls Row
        row_ctrl = QHBoxLayout()
        row_ctrl.setSpacing(6)
        row_ctrl.addWidget(QLabel("대상 프로세스 창:"))
        self.win_combo = QComboBox()
        self.win_combo.setMinimumContentsLength(28)
        row_ctrl.addWidget(self.win_combo, stretch=1)

        self.btn_refresh_win = QPushButton("새로고침")
        self.btn_refresh_win.clicked.connect(self.refresh_window_list)
        row_ctrl.addWidget(self.btn_refresh_win)

        row_ctrl.addWidget(QLabel("주기:"))
        self.interval_combo = QComboBox()
        for sec, lbl in ((0.7, "0.7초"), (1.0, "1.0초"), (1.5, "1.5초"), (2.0, "2.0초")):
            self.interval_combo.addItem(lbl, sec)
        self.interval_combo.setCurrentIndex(1)
        row_ctrl.addWidget(self.interval_combo)

        self.btn_toggle = QPushButton("▶ 모니터링 시작")
        self.btn_toggle.setStyleSheet(
            "QPushButton { background:#14532d; color:#dcfce7; border:1px solid #22c55e; "
            "border-radius:5px; font-weight:700; padding:6px 14px; } "
            "QPushButton:hover { background:#166534; }"
        )
        self.btn_toggle.clicked.connect(self._toggle_monitoring)
        row_ctrl.addWidget(self.btn_toggle)

        self.btn_snap_now = QPushButton("📸 현재 화면 즉시 분석")
        self.btn_snap_now.clicked.connect(self._trigger_one_shot)
        row_ctrl.addWidget(self.btn_snap_now)
        hl.addLayout(row_ctrl)

        # Options Row
        row_opt = QHBoxLayout()
        row_opt.setSpacing(12)
        self.chk_watch_roster = QCheckBox("오퍼레이터 목록 자동 로스터 누적")
        self.chk_watch_roster.setChecked(True)
        self.chk_watch_roster.toggled.connect(lambda b: setattr(self.session, "enable_roster_watch", bool(b)))
        row_opt.addWidget(self.chk_watch_roster)

        self.chk_watch_battle = QCheckBox("전투 편성·승패 자동 감지")
        self.chk_watch_battle.setChecked(True)
        self.chk_watch_battle.toggled.connect(lambda b: setattr(self.session, "enable_battle_watch", bool(b)))
        row_opt.addWidget(self.chk_watch_battle)

        self.chk_auto_save = QCheckBox("로스터 감지 시 즉시 로컬 저장")
        self.chk_auto_save.setChecked(True)
        row_opt.addWidget(self.chk_auto_save)

        self.chk_screen_grab = QCheckBox("GPU 호환 캡처 (가려지지 않았을 때만)")
        self.chk_screen_grab.setToolTip(
            "하드웨어 가속 게임 창이 검게 나올 때 켜세요. 다른 창이 게임 위를 가리면 자동으로 캡처를 멈춰 타 창 혼입을 차단합니다."
        )
        row_opt.addWidget(self.chk_screen_grab)
        row_opt.addStretch(1)

        priv_lbl = QLabel("🔒 로컬 전용 저장 (records/user_roster.json · Git 미반영)")
        priv_lbl.setStyleSheet("color:#64748b; font-size:11px;")
        row_opt.addWidget(priv_lbl)
        hl.addLayout(row_opt)

        outer.addWidget(header)

        # ---- Main Body Splitter ----
        body_wrap = QWidget()
        bl = QVBoxLayout(body_wrap)
        bl.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Horizontal)

        # === Left Column: Preview + Active Context ===
        left_pane = QWidget()
        lpl = QVBoxLayout(left_pane)
        lpl.setContentsMargins(0, 0, 4, 0)
        lpl.setSpacing(8)

        # Live Preview Card
        prev_card = QFrame()
        prev_card.setObjectName("CardBox")
        pvl = QVBoxLayout(prev_card)
        pvl.setContentsMargins(10, 8, 10, 10)
        pvl.setSpacing(6)
        p_hdr = QHBoxLayout()
        p_t = QLabel("실시간 캡처 미리보기 (읽기 전용)")
        p_t.setStyleSheet("color:#7dd3fc; font-weight:700; font-size:12px; border:none;")
        p_hdr.addWidget(p_t)
        p_hdr.addStretch(1)
        self.screen_kind_lbl = QLabel("게임 상태: 대기 / 미분류")
        self.screen_kind_lbl.setStyleSheet(
            "QLabel { background:#1e293b; color:#94a3b8; border:1px solid #334155; "
            "border-radius:4px; padding:2px 8px; font-size:11px; font-weight:700; }"
        )
        p_hdr.addWidget(self.screen_kind_lbl)
        pvl.addLayout(p_hdr)

        self.state_reason_lbl = QLabel("상태 판별 대기 중 — 오퍼레이터 목록·편성·전투 결과 화면이 확인될 때만 동작합니다.")
        self.state_reason_lbl.setWordWrap(True)
        self.state_reason_lbl.setStyleSheet("color:#94a3b8; font-size:11px; border:none;")
        pvl.addWidget(self.state_reason_lbl)

        self.preview_lbl = QLabel(
            "감시할 명일방주 프로세스 창을 선택하고\n[▶ 모니터링 시작] 또는 [📸 현재 화면 즉시 분석]을 누르세요.\n\n"
            "※ 전체 화면 캡처는 오인식 방지를 위해 제거되었으며,\n"
            "선택한 단일 프로세스의 창만 격리 캡처합니다."
        )
        self.preview_lbl.setMinimumSize(360, 205)
        self.preview_lbl.setAlignment(Qt.AlignCenter)
        self.preview_lbl.setStyleSheet(
            "QLabel { background:#090d13; color:#64748b; border:1px solid #1e293b; "
            "border-radius:5px; font-size:12px; padding:12px; }"
        )
        pvl.addWidget(self.preview_lbl, stretch=1)
        lpl.addWidget(prev_card, stretch=3)

        # Active Battle Prep Context Card
        prep_card = QFrame()
        prep_card.setObjectName("CardBox")
        bpl = QVBoxLayout(prep_card)
        bpl.setContentsMargins(10, 8, 10, 8)
        bpl.setSpacing(5)
        bp_hdr = QHBoxLayout()
        bp_t = QLabel("현재 감지된 전투 편성 대기 상태")
        bp_t.setStyleSheet("color:#fbbf24; font-weight:700; font-size:12px; border:none;")
        bp_hdr.addWidget(bp_t)
        bp_hdr.addStretch(1)
        self.btn_log_from_prep = QPushButton("+ 수동 기록 열기")
        self.btn_log_from_prep.setToolTip("감지된 현재 편성을 바탕으로 학습 기록 입력 창을 엽니다")
        self.btn_log_from_prep.clicked.connect(self._open_manual_record_from_prep)
        bp_hdr.addWidget(self.btn_log_from_prep)
        bpl.addLayout(bp_hdr)

        self.prep_summary_lbl = QLabel(
            "전투 진입 전 편성 화면(작전 개시)이 포착되면 스테이지·편성·로컬 육성 레벨이 여기에 자동 표시됩니다."
        )
        self.prep_summary_lbl.setWordWrap(True)
        self.prep_summary_lbl.setStyleSheet("color:#cbd5e1; font-size:12px; border:none;")
        bpl.addWidget(self.prep_summary_lbl)
        lpl.addWidget(prep_card, stretch=1)

        # Local Roster Summary Card
        ros_card = QFrame()
        ros_card.setObjectName("CardBox")
        rsl = QVBoxLayout(ros_card)
        rsl.setContentsMargins(10, 8, 10, 8)
        rsl.setSpacing(5)
        rs_hdr = QHBoxLayout()
        rs_t = QLabel("로컬 로스터 현황")
        rs_t.setStyleSheet("color:#34d399; font-weight:700; font-size:12px; border:none;")
        rs_hdr.addWidget(rs_t)
        rs_hdr.addStretch(1)
        self.btn_undo_roster = QPushButton("↩ 되돌리기")
        self.btn_undo_roster.setEnabled(False)
        self.btn_undo_roster.setToolTip("직전 자동 로스터 반영을 취소합니다")
        self.btn_undo_roster.clicked.connect(self._undo_last_roster_update)
        rs_hdr.addWidget(self.btn_undo_roster)

        self.btn_clear_roster = QPushButton("로스터 비우기")
        self.btn_clear_roster.setToolTip("잘못 등록된 로컬 로스터 항목을 모두 비우고 처음부터 다시 스캔합니다")
        self.btn_clear_roster.clicked.connect(self._confirm_clear_local_roster)
        rs_hdr.addWidget(self.btn_clear_roster)

        self.btn_save_roster_now = QPushButton("저장")
        self.btn_save_roster_now.clicked.connect(self._save_local_roster)
        rs_hdr.addWidget(self.btn_save_roster_now)
        rsl.addLayout(rs_hdr)

        self.roster_stats_lbl = QLabel("")
        self.roster_stats_lbl.setWordWrap(True)
        self.roster_stats_lbl.setStyleSheet("color:#cbd5e1; font-size:12px; border:none;")
        rsl.addWidget(self.roster_stats_lbl)
        lpl.addWidget(ros_card, stretch=1)

        splitter.addWidget(left_pane)

        # === Right Column: 3 Workspace Tabs ===
        right_pane = QWidget()
        rpl = QVBoxLayout(right_pane)
        rpl.setContentsMargins(4, 0, 0, 0)
        rpl.setSpacing(0)

        self.tabs = QTabWidget()

        # --- Tab 1: Battle Record Drafts ---
        t_drafts = QWidget()
        tdl = QVBoxLayout(t_drafts)
        tdl.setContentsMargins(8, 8, 8, 8)
        tdl.setSpacing(6)

        d_info = QLabel(
            "전투 종료 화면(작전 성공 / 작전 실패)이 감지되면 직전 편성과 결합해 아래 초안이 생성됩니다. "
            "검토 후 바로 저장하면 학습 기록(ClearRecordStore)에 즉시 반영됩니다."
        )
        d_info.setWordWrap(True)
        d_info.setStyleSheet("color:#94a3b8; font-size:11px;")
        tdl.addWidget(d_info)

        self.draft_table = QTableWidget(0, 5)
        self.draft_table.setHorizontalHeaderLabels(["시각", "스테이지", "결과", "편성 요약", "상태"])
        self.draft_table.verticalHeader().setVisible(False)
        self.draft_table.setAlternatingRowColors(True)
        self.draft_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.draft_table.setSelectionMode(QAbstractItemView.SingleSelection)
        dh = self.draft_table.horizontalHeader()
        dh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        dh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        dh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        dh.setSectionResizeMode(3, QHeaderView.Stretch)
        dh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        tdl.addWidget(self.draft_table, stretch=1)

        d_btns = QHBoxLayout()
        d_btns.setSpacing(6)
        self.btn_save_draft = QPushButton("✓ 선택 초안 바로 학습 기록 저장")
        self.btn_save_draft.setStyleSheet(
            "QPushButton { background:#14532d; color:#bbf7d0; border:1px solid #22c55e; font-weight:700; } "
            "QPushButton:hover { background:#166534; }"
        )
        self.btn_save_draft.clicked.connect(self._save_selected_draft_direct)
        d_btns.addWidget(self.btn_save_draft)

        self.btn_edit_draft = QPushButton("✎ 편집 후 저장")
        self.btn_edit_draft.clicked.connect(self._edit_and_save_selected_draft)
        d_btns.addWidget(self.btn_edit_draft)

        self.btn_del_draft = QPushButton("✕ 삭제")
        self.btn_del_draft.clicked.connect(self._delete_selected_draft)
        d_btns.addWidget(self.btn_del_draft)
        d_btns.addStretch(1)

        self.saved_cnt_lbl = QLabel("세션 저장: 0건")
        self.saved_cnt_lbl.setStyleSheet("color:#34d399; font-size:11px; font-weight:700;")
        d_btns.addWidget(self.saved_cnt_lbl)
        tdl.addLayout(d_btns)
        self.tabs.addTab(t_drafts, "전투 기록 초안 (0건)")

        # --- Tab 2: Local Roster & Unscanned Operators ---
        t_roster = QWidget()
        trl = QVBoxLayout(t_roster)
        trl.setContentsMargins(8, 8, 8, 8)
        trl.setSpacing(6)

        r_flt = QHBoxLayout()
        r_flt.setSpacing(5)
        self.roster_mode_combo = QComboBox()
        self.roster_mode_combo.addItem("미스캔·미등록 오퍼레이터", "unscanned")
        self.roster_mode_combo.addItem("이번 세션 실시간 감지", "session")
        self.roster_mode_combo.addItem("로컬 보유 등록 전체", "owned")
        self.roster_mode_combo.currentIndexChanged.connect(self._refresh_roster_tab)
        r_flt.addWidget(self.roster_mode_combo)

        self.roster_search = QLineEdit()
        self.roster_search.setPlaceholderText("검색 (이름/초성/영문, 예: ㅅㄹㅌ, 수르트)...")
        self.roster_search.setClearButtonEnabled(True)
        self.roster_search.textChanged.connect(self._refresh_roster_tab)
        r_flt.addWidget(self.roster_search, stretch=2)

        self.roster_rar_combo = QComboBox()
        self.roster_rar_combo.addItem("전체 성급", 0)
        for r in (6, 5, 4, 3, 2, 1):
            self.roster_rar_combo.addItem(f"{r}★", r)
        self.roster_rar_combo.currentIndexChanged.connect(self._refresh_roster_tab)
        r_flt.addWidget(self.roster_rar_combo)
        trl.addLayout(r_flt)

        self.roster_table = QTableWidget(0, 6)
        self.roster_table.setHorizontalHeaderLabels(["성급", "직군", "오퍼레이터", "정예화", "레벨", "동작"])
        self.roster_table.verticalHeader().setVisible(False)
        self.roster_table.setAlternatingRowColors(True)
        self.roster_table.setSelectionMode(QAbstractItemView.NoSelection)
        rh = self.roster_table.horizontalHeader()
        rh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        rh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        rh.setSectionResizeMode(2, QHeaderView.Stretch)
        rh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        rh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        rh.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        trl.addWidget(self.roster_table, stretch=1)
        self.tabs.addTab(t_roster, "로스터 / 미스캔 (0)")

        # --- Tab 3: Live Event Log ---
        t_log = QWidget()
        tll = QVBoxLayout(t_log)
        tll.setContentsMargins(8, 8, 8, 8)
        tll.setSpacing(6)
        log_top = QHBoxLayout()
        log_top.addWidget(QLabel("실시간 화면 인식 및 자동 저장 이벤트 로그"))
        log_top.addStretch(1)
        btn_clr_log = QPushButton("로그 지우기")
        btn_clr_log.clicked.connect(self._clear_log)
        log_top.addWidget(btn_clr_log)
        tll.addLayout(log_top)

        self.log_browser = QTextBrowser()
        self.log_browser.setStyleSheet(
            "QTextBrowser { background:#0b1017; color:#cbd5e1; border:1px solid #1e293b; font-size:12px; }"
        )
        tll.addWidget(self.log_browser, stretch=1)
        self.tabs.addTab(t_log, "실시간 로그")

        rpl.addWidget(self.tabs)
        splitter.addWidget(right_pane)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        bl.addWidget(splitter)
        outer.addWidget(body_wrap, stretch=1)

        sb = QStatusBar()
        self.setStatusBar(sb)
        sb.showMessage("준비 완료 — 감시할 게임 창을 선택하고 [▶ 모니터링 시작]을 눌러 주세요.")

    # ------------------------------------------------------------------ Window & Capture Actions
    def _toggle_always_on_top(self, checked: bool) -> None:
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, bool(checked))
        if was_visible:
            self.show()

    def _selected_window_info(self) -> WindowInfo | None:
        data = self.win_combo.currentData()
        return data if isinstance(data, WindowInfo) else None

    def refresh_window_list(self) -> None:
        prev = self._selected_window_info()
        prev_hwnd = prev.hwnd if prev is not None else 0
        self.win_combo.clear()
        self._windows = list_visible_windows(
            exclude_hwnds=[int(self.winId())],
            exclude_pids=[os.getpid()],
        )
        if not self._windows:
            self.win_combo.addItem("(실행 중인 게임 프로세스 창 없음 — 게임 실행 후 새로고침)", None)
        else:
            for w in self._windows:
                self.win_combo.addItem(w.display_label, w)
        if prev_hwnd:
            for i in range(self.win_combo.count()):
                w_item = self.win_combo.itemData(i)
                if isinstance(w_item, WindowInfo) and w_item.hwnd == prev_hwnd:
                    self.win_combo.setCurrentIndex(i)
                    break

    def _toggle_monitoring(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.stop_monitoring()
        else:
            self.start_monitoring()

    def start_monitoring(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        target = self._selected_window_info()
        if target is None:
            QMessageBox.information(
                self,
                "대상 프로세스 선택 필요",
                "명일방주(또는 에뮬레이터) 창을 먼저 실행하고 [새로고침]을 눌러 해당 프로세스를 선택해 주세요.\n"
                "(전체 화면 캡처는 타 창 혼선을 막기 위해 비활성화되어 있습니다.)",
            )
            return
        self.session.enable_roster_watch = self.chk_watch_roster.isChecked()
        self.session.enable_battle_watch = self.chk_watch_battle.isChecked()
        self.session.reset_capture_diff()

        interval = float(self.interval_combo.currentData() or 1.0)
        worker = _LiveCaptureWorker(
            self.session,
            hwnd=target.hwnd,
            pid=target.pid,
            process_name=target.process_name,
            interval_sec=interval,
            prefer_screen_grab=self.chk_screen_grab.isChecked(),
        )
        worker.preview_ready.connect(self._on_preview_ready)
        worker.events_ready.connect(self._on_events_ready)
        worker.roster_updated.connect(self._on_roster_updated)
        worker.status_changed.connect(self._on_worker_status)
        self._worker = worker
        worker.start()

        self.btn_toggle.setText("■ 모니터링 중지")
        self.btn_toggle.setStyleSheet(
            "QPushButton { background:#7f1d1d; color:#fee2e2; border:1px solid #ef4444; "
            "border-radius:5px; font-weight:700; padding:6px 14px; } "
            "QPushButton:hover { background:#991b1b; }"
        )
        proc_tag = target.process_name or target.title
        self.live_pill.setText(f"● 프로세스 고정: {proc_tag}")
        self.live_pill.setStyleSheet(
            "QLabel { background:#14532d; color:#86efac; border:1px solid #22c55e; "
            "border-radius:10px; padding:2px 10px; font-size:11px; font-weight:700; }"
        )
        self.win_combo.setEnabled(False)
        self.interval_combo.setEnabled(False)
        msg = f"단일 프로세스 감시 시작: {target.display_label} (주기 {interval:.1f}초)"
        self._append_log(msg)
        self.statusBar().showMessage(msg)

    def stop_monitoring(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            self._worker.wait(2000)
            self._worker = None
        self.btn_toggle.setText("▶ 모니터링 시작")
        self.btn_toggle.setStyleSheet(
            "QPushButton { background:#14532d; color:#dcfce7; border:1px solid #22c55e; "
            "border-radius:5px; font-weight:700; padding:6px 14px; } "
            "QPushButton:hover { background:#166534; }"
        )
        self.live_pill.setText("● 중지됨")
        self.live_pill.setStyleSheet(
            "QLabel { background:#1e293b; color:#94a3b8; border:1px solid #334155; "
            "border-radius:10px; padding:2px 10px; font-size:11px; font-weight:700; }"
        )
        self.win_combo.setEnabled(True)
        self.interval_combo.setEnabled(True)
        self.statusBar().showMessage("모니터링 중지됨")

    def _trigger_one_shot(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.trigger_immediate_scan()
            self._append_log("현재 프로세스 화면 즉시 분석 요청")
            return
        target = self._selected_window_info()
        if target is None:
            self._on_worker_status("감시할 게임 프로세스 창을 먼저 선택해 주세요.")
            return
        self.session.enable_roster_watch = self.chk_watch_roster.isChecked()
        self.session.enable_battle_watch = self.chk_watch_battle.isChecked()
        cap = capture_process_window(
            hwnd=target.hwnd,
            pid=target.pid,
            process_name=target.process_name,
            prefer_gpu_compat=self.chk_screen_grab.isChecked(),
        )
        if cap.status != "ok" or cap.frame is None:
            self._on_worker_status(cap.message or "대상 프로세스 창을 캡처하지 못했습니다.")
            return
        bgr = cap.frame
        thumb = cv2.resize(bgr, (360, 202), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[2] * rgb.shape[1], QImage.Format_RGB888).copy()
        self._on_preview_ready(qimg)
        events = self.session.process_frame(bgr, force_analyze=True)
        if events:
            self._on_events_ready(events)
            if any(ev.kind == "roster_update" for ev in events):
                self._on_roster_updated(self.session.roster.model_copy(deep=True))
        else:
            self._append_log("즉시 분석 완료: 로스터/편성/전투 결과 화면이 감지되지 않았습니다.")

    def _render_preview_pixmap(self, qimg: QImage) -> None:
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview_lbl.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.preview_lbl.setPixmap(pix)

    def _on_preview_ready(self, qimg: QImage) -> None:
        self._frame_count += 1
        self._last_preview_qimg = qimg
        self._render_preview_pixmap(qimg)

    def _on_worker_status(self, msg: str) -> None:
        self._append_log(msg)
        self.statusBar().showMessage(msg)

    def _on_roster_updated(self, new_roster: UserRoster) -> None:
        self.roster = new_roster.model_copy(deep=True)
        if self.chk_auto_save.isChecked():
            self.roster_store.save(self.roster)
            self.statusBar().showMessage(
                f"로컬 로스터 자동 저장 완료 ({sum(1 for e in self.roster.entries.values() if e.owned)}명 · Git 미반영)"
            )
        self._refresh_roster_stats()
        self._refresh_roster_tab()

    def _on_events_ready(self, events: list[LiveMonitorEvent]) -> None:
        state_styles: dict[ScreenKind, tuple[str, str, str]] = {
            ScreenKind.ROSTER_LIST: ("#14532d", "#86efac", "#22c55e"),
            ScreenKind.SQUAD_PREP: ("#422006", "#fde047", "#eab308"),
            ScreenKind.IN_BATTLE: ("#172554", "#93c5fd", "#3b82f6"),
            ScreenKind.BATTLE_RESULT: ("#3b0764", "#e9d5ff", "#a855f7"),
            ScreenKind.STAGE_SELECT: ("#0c4a6e", "#7dd3fc", "#38bdf8"),
            ScreenKind.OTHER_MENU: ("#1e293b", "#94a3b8", "#334155"),
            ScreenKind.UNKNOWN: ("#1e293b", "#94a3b8", "#334155"),
        }
        for ev in events:
            self._append_log(ev.message)
            bg, fg, bd = state_styles.get(ev.screen_kind, ("#1e293b", "#94a3b8", "#334155"))
            self.screen_kind_lbl.setText(f"게임 상태: {SCREEN_KIND_KR.get(ev.screen_kind, '대기')}")
            self.screen_kind_lbl.setStyleSheet(
                f"QLabel {{ background:{bg}; color:{fg}; border:1px solid {bd}; "
                f"border-radius:4px; padding:2px 8px; font-size:11px; font-weight:700; }}"
            )
            if ev.classification is not None:
                self.state_reason_lbl.setText(ev.classification.reason)
            if ev.kind == "stage_hint":
                st_code = self.session.last_stage_hint[1]
                st_name = self._stage_name_by_code.get(st_code.lower(), "")
                title_tail = f" · {html.escape(st_name)}" if st_name else ""
                self.prep_summary_lbl.setText(
                    f"선택된 스테이지: <b style='color:#38bdf8;'>[{html.escape(st_code)}]</b>{title_tail}<br/>"
                    f"<span style='color:#94a3b8;'>작전개시를 눌러 편성 화면으로 들어가면 편성 멤버가 자동 연동됩니다.</span>"
                )
            elif ev.kind == "squad_prep" and ev.squad_prep is not None:
                p = ev.squad_prep
                cm = " [강습]" if p.challenge_mode else ""
                mem_str = ", ".join(
                    f"{nm}(S{m.skill_slot} E{m.phase} Lv{m.level})"
                    for nm, m in zip(p.operator_names, p.members)
                )
                self.prep_summary_lbl.setText(
                    f"<b>[{html.escape(p.stage_code or '?')}]{cm}</b> · {len(p.members)}명<br/>"
                    f"<span style='color:#94a3b8;'>{html.escape(mem_str or '대원 미인식')}</span>"
                )
            elif ev.kind == "record_draft" and ev.record_draft is not None:
                self._refresh_drafts_table()
                self.tabs.setCurrentIndex(0)
                self.statusBar().showMessage(ev.message)
        self.btn_undo_roster.setEnabled(self.session.can_undo_roster)

    # ------------------------------------------------------------------ Roster & Unscanned Views
    def _refresh_roster_stats(self) -> None:
        owned_cnt = sum(1 for e in self.roster.entries.values() if e.owned)
        sess_cnt = len(self.session.scanned_roster_items)
        unreg_cnt = len(
            list_unscanned_operators(
                self._operators,
                self.session.scanned_roster_items.keys(),
                roster=self.roster,
                exclude_already_in_roster=True,
            )
        )
        self.roster_stats_lbl.setText(
            f"로컬 보유 등록: <b>{owned_cnt}명</b> / {len(self._operators)}명 "
            f"(이번 세션 감지 <b>+{sess_cnt}명</b> · 미등록 <b>{unreg_cnt}명</b>)"
        )
        self.tabs.setTabText(1, f"로스터 / 미스캔 (미등록 {unreg_cnt})")

    def _refresh_roster_tab(self) -> None:
        mode = str(self.roster_mode_combo.currentData() or "unscanned")
        q = self.roster_search.text().strip().lower()
        q_cho = is_chosung_query(q)
        rar = int(self.roster_rar_combo.currentData() or 0)

        if mode == "session":
            allowed_ids = set(self.session.scanned_roster_items.keys())
        elif mode == "owned":
            allowed_ids = {cid for cid, e in self.roster.entries.items() if e.owned}
        else:
            unscanned = list_unscanned_operators(
                self._operators,
                self.session.scanned_roster_items.keys(),
                roster=self.roster,
                exclude_already_in_roster=True,
            )
            allowed_ids = {o.char_id for o in unscanned}

        rows: list[OperatorStats] = []
        for op, name_l, cho, en_l in self._op_search_index:
            if op.char_id not in allowed_ids:
                continue
            if rar != 0 and op.rarity != rar:
                continue
            if q:
                if q_cho:
                    if q not in cho:
                        continue
                elif q not in name_l and q not in en_l and q not in cho:
                    continue
            rows.append(op)
            if len(rows) >= 220:
                break

        self._building_roster_table = True
        self.roster_table.setRowCount(len(rows))
        for r_idx, op in enumerate(rows):
            it_r = QTableWidgetItem(f"{op.rarity}★")
            it_r.setTextAlignment(Qt.AlignCenter)
            it_r.setFlags(Qt.ItemIsEnabled)
            self.roster_table.setItem(r_idx, 0, it_r)

            it_p = QTableWidgetItem(PROF_KR.get(op.profession, op.profession))
            it_p.setTextAlignment(Qt.AlignCenter)
            it_p.setFlags(Qt.ItemIsEnabled)
            self.roster_table.setItem(r_idx, 1, it_p)

            it_n = QTableWidgetItem(op.name)
            it_n.setFlags(Qt.ItemIsEnabled)
            self.roster_table.setItem(r_idx, 2, it_n)

            eff_p, eff_lv = self.roster.effective_phase_level(op)
            p_combo = QComboBox()
            for pi in range(op.max_phase + 1):
                p_combo.addItem(f"E{pi}", pi)
            p_combo.setCurrentIndex(min(eff_p, op.max_phase))
            self.roster_table.setCellWidget(r_idx, 3, p_combo)

            lv_spin = QSpinBox()
            try:
                max_lv = op.get_phase_spec(eff_p).max_level
            except ValueError:
                max_lv = op.max_level
            lv_spin.setRange(1, max(1, max_lv))
            lv_spin.setValue(max(1, min(max_lv, eff_lv)))
            self.roster_table.setCellWidget(r_idx, 4, lv_spin)

            def _on_phase_chg(_i: int, o=op, pc=p_combo, ls=lv_spin) -> None:
                if self._building_roster_table:
                    return
                np_v = int(pc.currentData() or 0)
                try:
                    n_max = o.get_phase_spec(np_v).max_level
                except ValueError:
                    n_max = o.max_level
                ls.setRange(1, max(1, n_max))
                ls.setValue(n_max)

            p_combo.currentIndexChanged.connect(_on_phase_chg)

            btn_txt = "+ 보유 등록" if mode == "unscanned" else "적용"
            btn_act = QPushButton(btn_txt)
            btn_act.setStyleSheet(
                "QPushButton { background:#14532d; color:#bbf7d0; border:1px solid #22c55e; padding:2px 8px; } "
                "QPushButton:hover { background:#166534; }"
            )
            btn_act.clicked.connect(
                lambda _b, o=op, pc=p_combo, ls=lv_spin: self._register_operator_inline(
                    o, int(pc.currentData() or 0), int(ls.value())
                )
            )
            self.roster_table.setCellWidget(r_idx, 5, btn_act)
        self._building_roster_table = False

    def _register_operator_inline(self, op: OperatorStats, phase: int, level: int) -> None:
        self.roster.restrict_to_owned = True
        prev = self.roster.entries.get(op.char_id)
        self.roster.entries[op.char_id] = RosterEntry(
            char_id=op.char_id,
            owned=True,
            phase=phase,
            level=level,
            favor_percent=prev.favor_percent if prev is not None else 100,
            skill_level=prev.skill_level if prev is not None else None,
        )
        self.session.roster = self.roster.model_copy(deep=True)
        self.roster_store.save(self.roster)
        msg = f"로컬 로스터 수동 등록: {op.name} E{phase} Lv{level}"
        self._append_log(msg)
        self.statusBar().showMessage(msg)
        self._refresh_roster_stats()
        self._refresh_roster_tab()

    def _save_local_roster(self) -> None:
        self.roster = self.session.roster.model_copy(deep=True)
        self.roster_store.save(self.roster)
        owned_cnt = sum(1 for e in self.roster.entries.values() if e.owned)
        msg = f"로컬 로스터 저장 완료 ({owned_cnt}명 · Git 미반영)"
        self._append_log(msg)
        self.statusBar().showMessage(msg)
        self._refresh_roster_stats()

    def _undo_last_roster_update(self) -> None:
        reverted = self.session.undo_last_roster_update()
        if reverted is None:
            return
        self.roster = reverted
        self.roster_store.save(self.roster)
        self.btn_undo_roster.setEnabled(self.session.can_undo_roster)
        msg = f"직전 로스터 자동 반영을 되돌렸습니다 (현재 보유 {sum(1 for e in self.roster.entries.values() if e.owned)}명)"
        self._append_log(msg)
        self.statusBar().showMessage(msg)
        self._refresh_roster_stats()
        self._refresh_roster_tab()

    def _confirm_clear_local_roster(self) -> None:
        ans = QMessageBox.question(
            self,
            "로컬 로스터 비우기",
            "로컬 기기(records/user_roster.json)에 저장된 보유 오퍼레이터 목록을 모두 비울까요?\n"
            "(오인식된 항목을 정리하고 처음부터 다시 스캔할 때 유용합니다)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        self.roster = UserRoster(restrict_to_owned=False, default_max_level=True, entries={})
        self.session.roster = self.roster.model_copy(deep=True)
        self.session.scanned_roster_items.clear()
        self.roster_store.save(self.roster)
        self.btn_undo_roster.setEnabled(False)
        msg = "로컬 로스터를 초기화했습니다 (0명)"
        self._append_log(msg)
        self.statusBar().showMessage(msg)
        self._refresh_roster_stats()
        self._refresh_roster_tab()

    def _open_batch_scan_dialog(self) -> None:
        dlg = RosterScanReviewDialog(self._operators, self.roster, parent=self)
        if self.session.scanned_roster_items:
            dlg.merge_scan_result(
                RosterScanResult(
                    items=list(self.session.scanned_roster_items.values()),
                    engine_used="실시간 모니터",
                    image_count=1,
                    cards_detected=len(self.session.scanned_roster_items),
                )
            )
        if dlg.exec_() != QDialog.Accepted:
            return
        self.roster = dlg.build_updated_roster()
        self.session.roster = self.roster.model_copy(deep=True)
        self.roster_store.save(self.roster)
        self._append_log(f"스크린샷·영상 스캔 로스터 저장 완료 ({len(dlg.selected_items())}명 반영)")
        self._refresh_roster_stats()
        self._refresh_roster_tab()

    def _open_roster_config_dialog(self) -> None:
        dlg = RosterConfigDialog(self._operators, self.roster, parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return
        self.roster = dlg.result_roster()
        self.session.roster = self.roster.model_copy(deep=True)
        self.roster_store.save(self.roster)
        self._append_log("로스터 설정 저장 완료 (로컬 전용)")
        self._refresh_roster_stats()
        self._refresh_roster_tab()

    def _refresh_portrait_btn(self) -> None:
        pm = get_default_portrait_matcher()
        if pm is not None and pm.count > 0:
            self.btn_sync_portraits.setText(f"🖼 초상화 DB ({pm.count}종)")
            self.btn_sync_portraits.setStyleSheet(
                "QPushButton { background:#14532d; color:#bbf7d0; border:1px solid #22c55e; }"
            )
        else:
            self.btn_sync_portraits.setText("🖼 초상화 DB 동기화")
            self.btn_sync_portraits.setStyleSheet("")

    def _start_portrait_sync(self) -> None:
        if self._portrait_sync_worker is not None and self._portrait_sync_worker.isRunning():
            return
        self.btn_sync_portraits.setEnabled(False)
        self.btn_sync_portraits.setText("🖼 동기화 중...")
        self._append_log("ArknightsGameResource/portrait 초상화 DB 동기화 시작...")
        worker = _PortraitSyncWorker(self._operators)
        worker.progress.connect(lambda c, t, m: self.statusBar().showMessage(f"초상화 DB [{c}/{t}] {m}"))
        worker.finished_sync.connect(self._on_portrait_sync_finished)
        worker.failed.connect(self._on_portrait_sync_failed)
        self._portrait_sync_worker = worker
        worker.start()

    def _on_portrait_sync_finished(self, summary: PortraitSyncSummary) -> None:
        self.btn_sync_portraits.setEnabled(True)
        self._refresh_portrait_btn()
        msg = f"초상화 DB 동기화 완료: 총 {summary.indexed_count}종 (신규 {summary.newly_downloaded}종 · 로컬 캐시)"
        self._append_log(msg)
        self.statusBar().showMessage(msg)

    def _on_portrait_sync_failed(self, err: str) -> None:
        self.btn_sync_portraits.setEnabled(True)
        self._refresh_portrait_btn()
        msg = f"초상화 DB 동기화 실패: {err}"
        self._append_log(msg)
        self.statusBar().showMessage(msg)

    # ------------------------------------------------------------------ Battle Drafts & Saving
    def _refresh_drafts_table(self) -> None:
        drafts = self.session.drafts
        self.tabs.setTabText(0, f"전투 기록 초안 ({len(drafts)}건)")
        self.draft_table.setRowCount(len(drafts))
        for r_idx, d in enumerate(drafts):
            it_t = QTableWidgetItem(d.captured_at)
            it_t.setTextAlignment(Qt.AlignCenter)
            it_t.setData(Qt.UserRole, d.draft_id)
            self.draft_table.setItem(r_idx, 0, it_t)

            st_lbl = f"{d.stage_code} (CM)" if d.challenge_mode else d.stage_code
            it_s = QTableWidgetItem(st_lbl)
            it_s.setTextAlignment(Qt.AlignCenter)
            self.draft_table.setItem(r_idx, 1, it_s)

            res_lbl = f"성공 {d.stars}★" if d.cleared else "실패"
            it_r = QTableWidgetItem(res_lbl)
            it_r.setTextAlignment(Qt.AlignCenter)
            it_r.setForeground(QColor("#34d399" if d.cleared else "#fb7185"))
            self.draft_table.setItem(r_idx, 2, it_r)

            if d.operator_names:
                sq_txt = f"({len(d.squad)}명) " + ", ".join(d.operator_names[:6])
                if len(d.operator_names) > 6:
                    sq_txt += "..."
            else:
                sq_txt = "편성 미감지 — [편집 후 저장]으로 편성 입력"
            self.draft_table.setItem(r_idx, 3, QTableWidgetItem(sq_txt))

            it_st = QTableWidgetItem("저장 완료" if d.saved else "대기 중")
            it_st.setTextAlignment(Qt.AlignCenter)
            it_st.setForeground(QColor("#34d399" if d.saved else "#fbbf24"))
            self.draft_table.setItem(r_idx, 4, it_st)

    def _selected_draft(self) -> LiveRecordDraft | None:
        row = self.draft_table.currentRow()
        if row < 0 and self.session.drafts:
            row = 0
        if not (0 <= row < len(self.session.drafts)):
            return None
        return self.session.drafts[row]

    def _commit_clear_record(self, rec: ClearRecord) -> None:
        self.clear_store.add(rec)
        self._saved_session_records += 1
        self.saved_cnt_lbl.setText(f"세션 저장: {self._saved_session_records}건")
        msg = f"학습 기록 저장 완료: [{rec.stage_code}] {'성공' if rec.cleared else '실패'} ({len(rec.squad)}명)"
        self._append_log(msg)
        self.statusBar().showMessage(msg)

    def _save_selected_draft_direct(self) -> None:
        d = self._selected_draft()
        if d is None:
            return
        if not d.squad or not d.stage_code or d.stage_code.startswith("("):
            self._edit_and_save_selected_draft()
            return
        rec = d.to_clear_record()
        d.saved = True
        self._refresh_drafts_table()
        self._commit_clear_record(rec)

    def _edit_and_save_selected_draft(self) -> None:
        d = self._selected_draft()
        if d is None:
            return
        st_code = "" if d.stage_code.startswith("(") else d.stage_code
        dlg = RecordLogDialog(
            self._loadouts,
            stage_id=d.stage_id,
            stage_code=st_code,
            initial_members=[m.model_copy() for m in d.squad],
            initial_cleared=d.cleared,
            source="live_monitor",
            roster=self.roster,
            parent=self,
        )
        dlg.stars_spin.setValue(d.stars if d.cleared else 0)
        dlg.chk_cm.setChecked(d.challenge_mode)
        dlg.notes_edit.setText(d.notes)
        if dlg.exec_() != QDialog.Accepted:
            return
        entered = dlg.stage_edit.text().strip()
        hit = self._known_stage_map.get(entered.lower())
        res_id, res_code = hit if hit is not None else (d.stage_id or entered, entered)
        rec = dlg.build_record(res_id, res_code)
        d.saved = True
        d.stage_id = res_id
        d.stage_code = res_code
        d.squad = list(rec.squad)
        self._refresh_drafts_table()
        self._commit_clear_record(rec)

    def _open_manual_record_from_prep(self) -> None:
        p = self.session.active_squad_prep
        st_id = p.stage_id if (p is not None and p.stage_code) else self.session.last_stage_hint[0]
        st_code = p.stage_code if (p is not None and p.stage_code) else self.session.last_stage_hint[1]
        dlg = RecordLogDialog(
            self._loadouts,
            stage_id=st_id,
            stage_code=st_code,
            initial_members=[m.model_copy() for m in p.members] if p is not None else [],
            initial_cleared=True,
            source="live_monitor",
            roster=self.roster,
            parent=self,
        )
        if dlg.exec_() != QDialog.Accepted:
            return
        entered = dlg.stage_edit.text().strip()
        hit = self._known_stage_map.get(entered.lower())
        res_id, res_code = hit if hit is not None else (entered, entered)
        self._commit_clear_record(dlg.build_record(res_id, res_code))

    def _delete_selected_draft(self) -> None:
        d = self._selected_draft()
        if d is None:
            return
        self.session.drafts = [x for x in self.session.drafts if x.draft_id != d.draft_id]
        self._refresh_drafts_table()

    # ------------------------------------------------------------------ Log Helpers
    def _append_log(self, msg: str) -> None:
        ts_str = time.strftime("%H:%M:%S")
        self._log_lines.append(f"<span style='color:#64748b;'>[{ts_str}]</span> {html.escape(msg)}")
        self._log_lines = self._log_lines[-200:]
        self.log_browser.setHtml("<br/>".join(reversed(self._log_lines)))

    def _clear_log(self) -> None:
        self._log_lines.clear()
        self.log_browser.clear()


def launch_live_monitor_app() -> int:
    """Launch the standalone Stonefish Live Monitor PyQt5 desktop application."""
    set_windows_app_id()
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
        app = QApplication(sys.argv)
    app.setStyleSheet(MONITOR_STYLESHEET)
    icon = load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    win = LiveMonitorMainWindow()
    win.show()
    if owns_app:
        return app.exec_()
    return 0


if __name__ == "__main__":
    sys.exit(launch_live_monitor_app())
