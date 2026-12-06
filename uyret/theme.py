"""Минималистичная тема в стиле macOS; светлая или тёмная - как в системе."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QGuiApplication

LIGHT = dict(bg="#ffffff", side="#f5f5f7", text="#1d1d1f", muted="#86868b", line="#e5e5ea",
             card="#f5f5f7", hover="#ebebf0", accent="#007aff", accent_hover="#0066d6",
             sel="#dcdce1", err="#ff3b30", warn="#ff9500")
DARK = dict(bg="#1e1e1e", side="#2a2a2c", text="#f5f5f7", muted="#98989d", line="#3a3a3c",
            card="#2c2c2e", hover="#3a3a3c", accent="#0a84ff", accent_hover="#409cff",
            sel="#48484a", err="#ff453a", warn="#ff9f0a")

QSS = """
* {{ color: {text}; font-size: 13px; }}
QMainWindow, QWidget#page {{ background: {bg}; }}
QListWidget#sidebar {{ background: {side}; border: none; border-right: 1px solid {line};
    padding: 12px 8px; outline: 0; }}
QListWidget#sidebar::item {{ padding: 7px 10px; border-radius: 6px; margin: 1px 0; }}
QListWidget#sidebar::item:hover {{ background: {hover}; }}
QListWidget#sidebar::item:selected {{ background: {sel}; color: {text}; }}
QLabel#title {{ font-size: 22px; font-weight: 600; }}
QLabel#muted {{ color: {muted}; }}
QLabel#hint {{ background: {card}; border-radius: 8px; padding: 10px 12px; }}
QFrame#card {{ background: {card}; border-radius: 10px; }}
QLabel#cardValue {{ font-size: 20px; font-weight: 600; }}
QLabel#cardLabel {{ color: {muted}; font-size: 12px; }}
QPushButton {{ background: {card}; border: 1px solid {line}; border-radius: 6px; padding: 6px 14px; }}
QPushButton:hover {{ background: {hover}; }}
QPushButton:disabled {{ color: {muted}; }}
QPushButton#primary {{ background: {accent}; color: white; border: none; }}
QPushButton#primary:hover {{ background: {accent_hover}; }}
QPushButton#primary:disabled {{ background: {sel}; color: {muted}; }}
QListWidget, QTableWidget {{ background: {bg}; border: 1px solid {line}; border-radius: 8px;
    alternate-background-color: {card}; selection-background-color: {sel}; selection-color: {text}; }}
QTableWidget {{ gridline-color: transparent; }}
QHeaderView::section {{ background: {bg}; color: {muted}; border: none;
    border-bottom: 1px solid {line}; padding: 6px; font-weight: 600; }}
QProgressBar {{ background: {line}; border: none; border-radius: 2px; max-height: 4px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 2px; }}
QPushButton[seg] {{ border-radius: 0; padding: 4px 12px; margin-left: -1px; }}
QPushButton[seg="left"] {{ border-top-left-radius: 6px; border-bottom-left-radius: 6px; }}
QPushButton[seg="right"] {{ border-top-right-radius: 6px; border-bottom-right-radius: 6px; }}
QPushButton[seg]:checked {{ background: {bg}; font-weight: 600; }}
QTableWidget::item {{ padding: 0 6px; }}
QListWidget::item {{ padding: 4px 6px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {sel}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
"""


def colors() -> dict:
    dark = QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    return DARK if dark else LIGHT


def apply(app) -> None:
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI"))
    app.setStyleSheet(QSS.format(**colors()))
