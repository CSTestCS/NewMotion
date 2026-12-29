"""Colours and the application style sheet."""
from pathlib import Path

from PySide6.QtGui import QColor

BG, PANEL, RAISED, LINE = "#14161b", "#1b1e25", "#262a33", "#343a46"
TEXT, MUTED = "#e8eaf0", "#98a0b0"
ACCENT, GOOD, BAD, WARN = "#5b8cff", "#3ecf8e", "#ff6b6b", "#ffb84d"
FRONT, BACK = "#38c6f4", "#ff8a3c"  # bone sides facing / turned away
FRONT_Q, BACK_Q = QColor(FRONT), QColor(BACK)

_TICK = Path(__file__).with_name("tick.png").as_posix()

QSS = f"""
* {{ font-family: "Segoe UI", "Inter", "Noto Sans", sans-serif; font-size: 13px; color: {TEXT}; }}
QMainWindow, QDialog, QWidget#page {{ background: {BG}; }}
QWidget#side, QFrame#panel {{ background: {PANEL}; }}
QFrame#panel {{ border: 1px solid {LINE}; border-radius: 8px; }}
QFrame#card {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 8px; }}
QFrame#card[selected="true"] {{ border: 1px solid {ACCENT}; }}
QLabel {{ background: transparent; }}
QLabel#h1 {{ font-size: 21px; font-weight: 600; }}
QLabel#h2 {{ font-size: 15px; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#brand {{ font-size: 18px; font-weight: 700; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 7px 14px; }}
QPushButton:hover {{ background: #303643; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #656c7a; background: #1e2128; border-color: #282c36; }}
QPushButton:checked {{ background: #2b3a63; border-color: {ACCENT}; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: #0b1020; font-weight: 600; }}
QPushButton#primary:hover {{ background: #7aa2ff; }}
QPushButton#primary:disabled {{ background: #2c3550; border-color: #2c3550; color: #7f8aa5; }}
QPushButton#step {{ text-align: left; padding: 10px 14px; border: none; background: transparent; border-radius: 6px; }}
QPushButton#step:hover {{ background: {RAISED}; }}
QPushButton#step:checked {{ background: #2b3a63; font-weight: 600; }}
QPushButton#step:disabled {{ color: #656c7a; background: transparent; }}
QPushButton#good:checked {{ background: #1d4d39; border-color: {GOOD}; }}
QPushButton#bad:checked {{ background: #5a2a2e; border-color: {BAD}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 5px 8px; }}
QToolButton:hover {{ background: {RAISED}; }}
QToolButton:checked {{ background: #2b3a63; border-color: {ACCENT}; }}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{ background: {BG}; border: 1px solid {LINE}; border-radius: 5px; padding: 5px 7px; selection-background-color: {ACCENT}; }}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {LINE}; selection-background-color: #2b3a63; }}
QCheckBox {{ spacing: 7px; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QProgressBar {{ background: {BG}; border: 1px solid {LINE}; border-radius: 5px; height: 10px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QMenu {{ background: {RAISED}; border: 1px solid {LINE}; padding: 5px; }}
QMenu::item {{ padding: 6px 22px; border-radius: 4px; }}
QMenu::item:selected {{ background: #2b3a63; }}
QMenuBar {{ background: {PANEL}; }}
QMenuBar::item {{ padding: 5px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {RAISED}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px; }}
QTableWidget {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 6px; gridline-color: {LINE}; }}
QHeaderView::section {{ background: {RAISED}; border: none; padding: 5px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid #596274; border-radius: 4px; background: {BG}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{_TICK}"); }}
QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid #596274; border-radius: 8px; background: {BG}; }}
QRadioButton::indicator:checked {{ border-color: {ACCENT}; background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 {ACCENT}, stop:0.5 {ACCENT}, stop:0.6 {BG}, stop:1 {BG}); }}
QRadioButton:disabled {{ color: #656c7a; }}
QHeaderView {{ background: {PANEL}; border: none; }}
"""
