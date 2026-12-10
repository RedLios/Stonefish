"""Unified Crystal Obsidian & Amber-Gold (크리스탈 검정/노랑) Qt stylesheet system for Stonefish.

Visual language:
  - Deep obsidian glass surfaces with subtle diagonal facet gradients
  - Crisp hairline gold-tinted crystal bevels (`border-radius: 3px..5px`)
  - Luminous crystal amber-gold primary accents (`#facc15` / `#fde047` / `#eab308`)
  - High-contrast warm ivory text (`#f5f5f4`) and stone-gray secondary labels (`#a8a29e`)

Pure Python string definitions (headless-safe; no PyQt5 import required at module load).
"""

from __future__ import annotations

CRYSTAL_PALETTE: dict[str, str] = {
    "bg_void": "#08080a",
    "bg_base": "#0b0b0e",
    "bg_surface": "#121216",
    "bg_elevated": "#19181d",
    "bg_hover": "#252116",
    "border_subtle": "#2a2417",
    "border_default": "#3d331b",
    "border_bright": "#facc15",
    "gold_gleam": "#fef9c3",
    "gold_light": "#fde047",
    "gold_primary": "#facc15",
    "gold_mid": "#eab308",
    "gold_deep": "#ca8a04",
    "gold_glass": "#2b230b",
    "text_primary": "#f5f5f4",
    "text_body": "#e7e5e4",
    "text_secondary": "#a8a29e",
    "text_muted": "#78716c",
    "success": "#4ade80",
    "danger": "#fb7185",
}

CRYSTAL_CORE_STYLESHEET = """
QMainWindow, QWidget, QDialog {
    background-color: #09090c;
    color: #e7e5e4;
    font-family: "Malgun Gothic", "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel {
    background-color: transparent;
}
QFrame#HeaderBar {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #151419, stop:0.55 #0e0e12, stop:1 #1b170b
    );
    border-bottom: 1px solid #4a3d1a;
}
QFrame#CardBox {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #151418, stop:0.65 #101014, stop:1 #18150d
    );
    border: 1px solid #332b18;
    border-top: 1px solid #4d4020;
    border-radius: 4px;
}
QLabel#AppTitle {
    color: #fde047;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 0.6px;
    background: transparent;
}
QLabel#MetaBadge {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #1c1912, stop:1 #141316
    );
    border: 1px solid #4a3d1a;
    border-radius: 3px;
    padding: 3px 9px;
    color: #fde68a;
    font-size: 11px;
    font-weight: 600;
}
QGroupBox {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #141418, stop:0.6 #0e0e12, stop:1 #17140c
    );
    border: 1px solid #302816;
    border-top: 1px solid #4a3d1c;
    border-radius: 4px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #e7e5e4;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #facc15;
    font-weight: 700;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #131317;
    color: #fafaf9;
    border: 1px solid #382f19;
    border-radius: 3px;
    padding: 5px 8px;
    min-height: 20px;
    selection-background-color: #ca8a04;
    selection-color: #09090c;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #6b5723;
    background-color: #17161b;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #facc15;
    background-color: #181610;
}
QComboBox::drop-down {
    border-left: 1px solid #332b18;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #121216;
    color: #fafaf9;
    selection-background-color: #3a2e0c;
    selection-color: #fef08a;
    border: 1px solid #59481c;
    outline: none;
}
QPushButton {
    background: qlineargradient(
        x1:0, y1:0, x2:0, y2:1,
        stop:0 #201f25, stop:0.5 #16151a, stop:1 #111014
    );
    color: #f5f5f4;
    border: 1px solid #3c321b;
    border-top: 1px solid #544624;
    border-radius: 3px;
    padding: 5px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #2d2614, stop:1 #1d190f
    );
    border-color: #facc15;
    color: #fef08a;
}
QPushButton:pressed {
    background-color: #3a2f0f;
    border-color: #fde047;
    color: #fef9c3;
}
QPushButton:disabled {
    color: #57534e;
    background: #101013;
    border-color: #201d16;
}
QPushButton#PrimaryBtn, QPushButton#PrimaryConfirmBtn {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #fef08a, stop:0.35 #facc15, stop:1 #ca8a04
    );
    border: 1px solid #fef9c3;
    border-bottom: 1px solid #a16207;
    color: #09090c;
    font-weight: 800;
}
QPushButton#PrimaryBtn:hover, QPushButton#PrimaryConfirmBtn:hover {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #fef9c3, stop:0.4 #fde047, stop:1 #eab308
    );
    border-color: #ffffff;
    color: #09090c;
}
QPushButton#PrimaryBtn:pressed, QPushButton#PrimaryConfirmBtn:pressed {
    background: #ca8a04;
    color: #09090c;
}
QPushButton#QuickPickBtn {
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 600;
    background: #161519;
    border: 1px solid #362e18;
}
QPushButton#QuickPickBtn:hover {
    border-color: #facc15;
    background: #272111;
    color: #fef08a;
}
QTableWidget, QListWidget, QTreeWidget {
    background-color: #0d0d10;
    alternate-background-color: #131318;
    gridline-color: #252014;
    border: 1px solid #302816;
    border-radius: 4px;
    selection-background-color: #382d0c;
    selection-color: #fef9c3;
    color: #e7e5e4;
    outline: none;
}
QTableWidget::item:hover, QListWidget::item:hover {
    background-color: #1e1a0f;
}
QTableWidget::item:selected, QListWidget::item:selected {
    background-color: #3a2e0c;
    color: #fef08a;
}
QHeaderView::section {
    background: qlineargradient(
        x1:0, y1:0, x2:0, y2:1,
        stop:0 #1c1a15, stop:1 #121115
    );
    color: #fde68a;
    padding: 6px 6px;
    border: none;
    border-right: 1px solid #2b2415;
    border-bottom: 1px solid #4a3d1a;
    font-weight: 700;
    font-size: 12px;
}
QTextBrowser, QPlainTextEdit, QTextEdit {
    background-color: #0d0d11;
    color: #e7e5e4;
    border: 1px solid #302816;
    border-radius: 4px;
    selection-background-color: #ca8a04;
    selection-color: #09090c;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #1a191f;
    border: 1px solid #2e2716;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #a16207, stop:0.6 #facc15, stop:1 #fef08a
    );
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #fef9c3, stop:1 #eab308
    );
    border: 1px solid #ffffff;
    width: 12px;
    margin: -4px 0;
    border-radius: 2px;
}
QProgressBar {
    background-color: #131317;
    border: 1px solid #3a3019;
    border-radius: 3px;
    text-align: center;
    color: #fafaf9;
    font-size: 11px;
    font-weight: 700;
    height: 18px;
}
QProgressBar::chunk {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #a16207, stop:0.55 #facc15, stop:1 #fef08a
    );
    border-radius: 2px;
}
QCheckBox, QRadioButton {
    color: #e7e5e4;
    spacing: 6px;
    background: transparent;
}
QCheckBox::indicator, QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #574820;
    background: #121216;
    border-radius: 2px;
}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #fef08a, stop:1 #ca8a04
    );
    border: 1px solid #fef9c3;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background: #0b0b0e;
    width: 9px;
    border: none;
}
QScrollBar::handle:vertical {
    background: #3b321a;
    border-radius: 3px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #ca8a04;
}
QScrollBar:horizontal {
    background: #0b0b0e;
    height: 9px;
    border: none;
}
QScrollBar::handle:horizontal {
    background: #3b321a;
    border-radius: 3px;
    min-width: 24px;
}
QScrollBar::handle:horizontal:hover {
    background: #ca8a04;
}
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0px;
    height: 0px;
}
QStatusBar {
    background-color: #111014;
    color: #a8a29e;
    border-top: 1px solid #382f19;
}
QSplitter::handle {
    background-color: #2c2516;
    width: 2px;
    height: 2px;
}
QSplitter::handle:hover {
    background-color: #facc15;
}
QTabWidget::pane {
    border: 1px solid #302816;
    border-radius: 4px;
    background-color: #0b0b0e;
}
QTabBar::tab {
    background: qlineargradient(
        x1:0, y1:0, x2:0, y2:1,
        stop:0 #18171c, stop:1 #101014
    );
    color: #a8a29e;
    padding: 7px 15px;
    border: 1px solid #2d2616;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 3px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: qlineargradient(
        x1:0, y1:0, x2:0, y2:1,
        stop:0 #2b230d, stop:1 #141316
    );
    color: #fde047;
    border: 1px solid #6b561f;
    border-top: 2px solid #facc15;
    border-bottom: none;
}
QTabBar::tab:hover:!selected {
    background: #1d1a12;
    color: #fef08a;
}
QToolTip {
    background-color: #141317;
    color: #fef9c3;
    border: 1px solid #eab308;
    border-radius: 3px;
    padding: 4px 7px;
}
"""

CRYSTAL_GALLERY_EXTRA = """
QFrame#MapCard {
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #17161b, stop:0.55 #101014, stop:1 #1a160c
    );
    border: 1px solid #332b17;
    border-top: 1px solid #4f4120;
    border-radius: 4px;
}
QFrame#MapCard:hover {
    border: 1px solid #facc15;
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:1,
        stop:0 #241f12, stop:0.55 #16140e, stop:1 #261f0d
    );
}
"""

CRYSTAL_MAIN_STYLESHEET = CRYSTAL_CORE_STYLESHEET
CRYSTAL_GALLERY_STYLESHEET = CRYSTAL_CORE_STYLESHEET + "\n" + CRYSTAL_GALLERY_EXTRA
CRYSTAL_MONITOR_STYLESHEET = CRYSTAL_CORE_STYLESHEET
CRYSTAL_DIALOG_STYLESHEET = CRYSTAL_CORE_STYLESHEET
