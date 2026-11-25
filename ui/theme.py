"""LineForge visual identity: a warm brass accent on deep ink panels."""

from __future__ import annotations

BG = "#0B0E13"
BG_SOFT = "#0E1218"
PANEL = "#12161D"
PANEL_HI = "#171C25"
PANEL_EDGE = "#232B36"
TEXT = "#E9EDF3"
TEXT_SOFT = "#B7C0CD"
MUTED = "#8A94A4"
ACCENT = "#F2B25C"
ACCENT_DEEP = "#C88B3C"
GREEN = "#6BD3A2"
RED = "#F07E7E"
BLUE = "#82B4FF"

FONT_STACK = '"Segoe UI Variable Text", "Segoe UI", "Inter", sans-serif'
DISPLAY_FONT = '"Segoe UI Variable Display", "Segoe UI Semibold", "Segoe UI", sans-serif'

STYLESHEET = f"""
* {{
    font-family: {FONT_STACK};
    font-size: 12px;
    outline: none;
}}
QMainWindow, QWidget#root, QDialog {{
    background: {BG};
    color: {TEXT};
}}
QWidget {{
    color: {TEXT};
}}
QFrame#topbar {{
    background: {BG_SOFT};
    border-bottom: 1px solid {PANEL_EDGE};
}}
QFrame#statusbar {{
    background: {BG_SOFT};
    border-top: 1px solid {PANEL_EDGE};
}}
QFrame#panel {{
    background: {PANEL};
    border: 1px solid {PANEL_EDGE};
    border-radius: 12px;
}}
QFrame#toolbar {{
    background: {PANEL};
    border: 1px solid {PANEL_EDGE};
    border-radius: 11px;
}}
QFrame#card {{
    background: {PANEL_HI};
    border: 1px solid #26303D;
    border-radius: 9px;
}}
QLabel {{
    background: transparent;
}}
QLabel#brand {{
    font-family: {DISPLAY_FONT};
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 3px;
    color: {TEXT};
}}
QLabel#brandSub {{
    font-size: 9px;
    color: {MUTED};
    letter-spacing: 1.6px;
}}
QLabel#panelTitle {{
    font-size: 9px;
    font-weight: 700;
    color: {MUTED};
    letter-spacing: 1.6px;
}}
QLabel#hint {{
    color: {MUTED};
    font-size: 11px;
}}
QLabel#value {{
    color: {TEXT_SOFT};
    font-size: 11px;
}}
QLabel#bigValue {{
    font-family: {DISPLAY_FONT};
    font-size: 22px;
    font-weight: 600;
    color: {TEXT};
}}
QLabel#strong {{
    color: {TEXT};
    font-weight: 600;
}}
QLabel#error {{ color: {RED}; }}
QLabel#filename {{
    color: {TEXT_SOFT};
    font-size: 11px;
}}
QLabel#sectionLabel {{
    color: {TEXT_SOFT};
    font-size: 11px;
}}
QLabel#badge {{
    border-radius: 7px;
    padding: 3px 8px;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.8px;
    background: #1A2029;
    color: {MUTED};
    border: 1px solid #26303D;
}}
QLabel#badge[state="ok"] {{
    color: {GREEN};
    background: rgba(107, 211, 162, 0.08);
    border: 1px solid rgba(107, 211, 162, 0.28);
}}
QLabel#badge[state="warn"] {{
    color: {ACCENT};
    background: rgba(242, 178, 92, 0.08);
    border: 1px solid rgba(242, 178, 92, 0.30);
}}
QLabel#badge[state="error"] {{
    color: {RED};
    background: rgba(240, 126, 126, 0.08);
    border: 1px solid rgba(240, 126, 126, 0.30);
}}
QLabel#stateOk {{ color: {GREEN}; }}
QLabel#stateWarn {{ color: {ACCENT}; }}
QLabel#stateError {{ color: {RED}; }}

QPushButton {{
    background: #171D26;
    border: 1px solid #2A3340;
    border-radius: 8px;
    padding: 7px 12px;
    color: #DDE3ED;
}}
QPushButton:hover {{
    background: #1D2531;
    border-color: #3A4556;
}}
QPushButton:pressed {{
    background: #141A22;
}}
QPushButton:disabled {{
    color: #5A6473;
    background: #12161C;
    border-color: #1D242E;
}}
QPushButton#accent {{
    background: {ACCENT};
    color: #1A1206;
    border: 1px solid #FFC97F;
    font-weight: 700;
}}
QPushButton#accent:hover {{ background: #FFC26E; }}
QPushButton#accent:pressed {{ background: {ACCENT_DEEP}; }}
QPushButton#accent:disabled {{
    background: #3B3229;
    border-color: #453B2F;
    color: #8A7B64;
}}
QPushButton#top {{
    background: transparent;
    border: 1px solid transparent;
    padding: 7px 11px;
    color: {TEXT_SOFT};
}}
QPushButton#top:hover {{
    background: #171D26;
    border-color: #26303D;
    color: {TEXT};
}}
QPushButton#top:disabled {{ color: #4F5764; background: transparent; }}
QPushButton#ghost {{
    background: transparent;
    border: 1px solid transparent;
    color: {MUTED};
    padding: 4px 6px;
}}
QPushButton#ghost:hover {{ color: {ACCENT}; background: transparent; }}
QPushButton#chip {{
    background: #151B24;
    border: 1px solid #28313E;
    border-radius: 8px;
    padding: 8px 4px;
    font-size: 11px;
    color: {TEXT_SOFT};
}}
QPushButton#chip:hover {{
    border-color: rgba(242, 178, 92, 0.55);
    color: {TEXT};
    background: #1A2029;
}}
QPushButton#segment {{
    background: transparent;
    border: none;
    border-radius: 7px;
    padding: 6px 13px;
    color: {MUTED};
}}
QPushButton#segment:hover {{ color: {TEXT_SOFT}; }}
QPushButton#segment:checked {{
    background: #242D3A;
    color: {TEXT};
}}
QPushButton#icon {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 4px 7px;
    color: {MUTED};
    font-size: 14px;
}}
QPushButton#icon:hover {{ color: {TEXT}; background: #1A212B; }}

QLineEdit {{
    background: #0F141B;
    border: 1px solid #28313E;
    border-radius: 8px;
    padding: 7px 9px;
    color: {TEXT};
    selection-background-color: {ACCENT_DEEP};
}}
QLineEdit:focus {{ border-color: rgba(242, 178, 92, 0.65); }}
QComboBox {{
    background: #0F141B;
    border: 1px solid #28313E;
    border-radius: 8px;
    padding: 6px 10px;
    color: {TEXT};
}}
QComboBox:hover {{ border-color: #394657; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: #151B24;
    border: 1px solid #2A3340;
    selection-background-color: #2A3442;
    color: {TEXT};
    padding: 4px;
    outline: none;
}}
QCheckBox {{
    color: {TEXT_SOFT};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #3B4657;
    background: #121820;
}}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border: 1px solid #FFC97F;
    image: url(assets/check.svg);
}}

QSlider {{
    min-height: 18px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: #232B36;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
    background: #F7F9FC;
    border: 2px solid #10151C;
}}
QSlider::handle:horizontal:hover {{ background: #FFFFFF; }}
QSlider:disabled::sub-page:horizontal {{ background: #3C4552; }}
QSlider:disabled::handle:horizontal {{ background: #5D6673; border-color: #171D25; }}

QProgressBar {{
    background: #1A212B;
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 3px;
}}

QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #3A4554;
    min-height: 26px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{ background: #3A4554; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ height: 8px; background: transparent; }}
QScrollBar::handle:horizontal {{ background: #2A3341; border-radius: 4px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QToolTip {{
    background: #1B222C;
    color: {TEXT};
    border: 1px solid #323D4C;
    padding: 5px 7px;
    border-radius: 4px;
}}
QDialog QLabel#dialogTitle {{
    font-family: {DISPLAY_FONT};
    font-size: 20px;
    font-weight: 600;
}}
QMenu {{
    background: #151B24;
    border: 1px solid #2A3340;
    padding: 5px;
    color: {TEXT};
}}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background: #242D39; }}
QMenu::separator {{ height: 1px; background: #28313E; margin: 4px 8px; }}
"""
