"""PySide6 presentation layer for the SOLVAR surveillance application."""

import logging
import os
import sqlite3
import threading
from datetime import datetime
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import QDate, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QKeySequence, QPainter, QPainterPath, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDateEdit, QDialog,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
    QSlider, QStackedWidget, QTabWidget, QToolTip, QVBoxLayout, QWidget,
)

import solvar as core

logger = logging.getLogger(__name__)

BG = "#070b14"
SIDEBAR = "#0c1220"
CARD = "#111a2c"
CARD_ALT = "#152238"
BORDER = "#243047"
TEXT = "#f1f5f9"
TEXT_SOFT = "#cbd5e1"
MUTED = "#64748b"
SECONDARY = "#94a3b8"
ACCENT = "#2dd4bf"
ACCENT_DARK = "#07111f"

APP_STYLE = f"""
QWidget {{ background: {BG}; color: {TEXT_SOFT}; font-family: Inter, 'Segoe UI', Arial; font-size: 12px; }}
QFrame#Sidebar {{ background: {SIDEBAR}; border-right: 1px solid {BORDER}; }}
QFrame[card="true"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame[selected="true"] {{ background: {CARD_ALT}; border: 1px solid {ACCENT}; border-radius: 12px; }}
QFrame[ticker="true"] {{ background: {CARD}; border: none; border-radius: 12px; }}
QFrame[ticker="true"][selected="true"] {{ background: {CARD_ALT}; border: 1px solid {ACCENT}; border-radius: 12px; }}
QLabel {{ background: transparent; border: none; }}
QPushButton {{ background: {CARD}; color: {TEXT_SOFT}; border: 1px solid #334155; border-radius: 8px; padding: 8px 13px; font-weight: 600; }}
QPushButton:hover {{ background: #1e293b; }}
QPushButton:disabled {{ color: {MUTED}; background: #0c1220; }}
QPushButton[accent="true"] {{ background: {ACCENT}; color: {ACCENT_DARK}; border: none; }}
QPushButton[accent="true"]:hover {{ background: #14b8a6; }}
QPushButton[flat="true"] {{ background: transparent; border: none; color: {MUTED}; padding: 5px; }}
QPushButton[segment="true"] {{ background: {SIDEBAR}; border: none; border-radius: 6px; padding: 7px 10px; color: {SECONDARY}; }}
QPushButton[segment="true"]:checked {{ background: {ACCENT}; color: {ACCENT_DARK}; }}
QLineEdit, QComboBox, QDateEdit, QPlainTextEdit {{ background: {SIDEBAR}; color: {TEXT}; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px; selection-background-color: #0f766e; }}
QLineEdit:focus, QDateEdit:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{ background: {CARD}; color: {TEXT}; border: 1px solid #334155; selection-background-color: #16424b; }}
QCheckBox {{ color: {SECONDARY}; spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #475569; border-radius: 4px; background: {SIDEBAR}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 6px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #334155; border-radius: 3px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QTabWidget::pane {{ border: none; background: {CARD}; }}
QTabBar::tab {{ background: {SIDEBAR}; color: {SECONDARY}; padding: 9px 18px; margin: 4px 2px; border-radius: 7px; }}
QTabBar::tab:selected {{ background: #12313a; color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: #334155; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 16px; margin: -6px 0; border-radius: 8px; background: {ACCENT}; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QToolTip {{ background: #1e293b; color: {TEXT}; border: 1px solid #475569; padding: 7px; }}
QCalendarWidget QWidget {{ alternate-background-color: {CARD}; }}
"""


def label(text, size=12, color=TEXT_SOFT, bold=False):
    widget = QLabel(text)
    widget.setStyleSheet(f"color: {color}; font-size: {size}px; font-weight: {700 if bold else 400};")
    return widget


def card_layout(parent, margins=14, spacing=8, vertical=True):
    layout = QVBoxLayout(parent) if vertical else QHBoxLayout(parent)
    layout.setContentsMargins(margins, margins, margins, margins)
    layout.setSpacing(spacing)
    return layout


def make_card():
    frame = QFrame()
    frame.setProperty("card", True)
    return frame


def polish(widget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


class SparklineWidget(QWidget):
    def __init__(self, color):
        super().__init__()
        self.color = QColor(color)
        self.data = []
        self.setFixedHeight(26)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def set_data(self, values):
        self.data = [] if values is None else list(values)
        self.update()

    def paintEvent(self, event):
        if len(self.data) < 2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        values = np.asarray(self.data, dtype=float)
        low, high = float(values.min()), float(values.max())
        span = max(high - low, 1.0)
        path = QPainterPath()
        for index, value in enumerate(values):
            x = 2 + index * (self.width() - 4) / max(len(values) - 1, 1)
            y = self.height() - 3 - ((value - low) / span) * (self.height() - 7)
            if index == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        painter.setPen(QPen(self.color, 1.8))
        painter.drawPath(path)


class OrganismCard(QFrame):
    selected = Signal(str)

    def __init__(self, mdro_key, definition):
        super().__init__()
        self.mdro_key = mdro_key
        self.definition = definition
        self.setProperty("card", True)
        self.setProperty("ticker", True)
        self.setProperty("selected", False)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.setFixedHeight(76)
        layout = card_layout(self, margins=10, spacing=1)
        top = QHBoxLayout()
        name = QLabel(f"<span style='color:{definition.color}; font-size:8px;'>●</span>  {definition.display_name}")
        name.setStyleSheet(f"color: {TEXT}; font-size: 12px; font-weight: 700;")
        top.addWidget(name)
        top.addStretch()
        self.count = label("—", 18, TEXT, True)
        top.addWidget(self.count)
        layout.addLayout(top)
        sub = QHBoxLayout()
        self.active = label("", 8, ACCENT, True)
        sub.addWidget(self.active)
        sub.addStretch()
        sub.addWidget(label("CURRENT PERIOD", 7, MUTED, True))
        layout.addLayout(sub)
        self.sparkline = SparklineWidget(definition.color)
        layout.addWidget(self.sparkline)
        self.change = label("Awaiting analysis", 9, MUTED)
        layout.addWidget(self.change)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.selected.emit(self.mdro_key)
        super().mousePressEvent(event)

    def set_selected(self, selected):
        self.setProperty("selected", selected)
        self.active.setText("")
        polish(self)

    def setChecked(self, selected):
        self.set_selected(selected)

    def update_stats(self, current, change, change_pct):
        self.count.setText(str(current))
        if change > 0:
            text, color = f"↑ {abs(change)}", "#fb7185"
        elif change < 0:
            text, color = f"↓ {abs(change)}", "#34d399"
        else:
            text, color = "→ 0", SECONDARY
        self.change.setText(text)
        self.change.setStyleSheet(f"color: {color}; font-size: 9px;")


class CollapsiblePanel(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setProperty("card", True)
        self.layout = card_layout(self, margins=0, spacing=0)
        self.header = QPushButton(f"⌄  {title}")
        self.header.setFlat(True)
        self.header.setProperty("flat", True)
        self.header.setStyleSheet("text-align: left; padding: 11px 13px; font-size: 10px; font-weight: 700;")
        self.header.setCheckable(True)
        self.header.toggled.connect(self.toggle)
        self.layout.addWidget(self.header)
        self.content = QWidget()
        self.content_layout = card_layout(self.content, margins=10, spacing=5)
        self.content.setVisible(False)
        self.layout.addWidget(self.content)
        self.title = title

    def toggle(self, expanded):
        self.content.setVisible(expanded)
        self.header.setText(f"{'⌃' if expanded else '⌄'}  {self.title}")


class AlertCard(QFrame):
    selected = Signal(int)

    def __init__(self, alert, index):
        super().__init__()
        self.index = index
        self.setProperty("card", True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(142)
        layout = card_layout(self, margins=16, spacing=7)
        top = QHBoxLayout()
        color = {"critical": "#fb7185", "high": "#fbbf24", "medium": "#60a5fa"}.get(alert.severity, SECONDARY)
        top.addWidget(label(f"{alert.severity.upper()}  ·  {alert.mdro_type}", 10, color, True))
        top.addStretch()
        top.addWidget(label(f"RISK {alert.value:.0%}", 12, color, True))
        layout.addLayout(top)
        title = label(alert.title, 14, TEXT, True)
        title.setWordWrap(True)
        layout.addWidget(title)
        message = label(alert.message, 11, SECONDARY)
        message.setWordWrap(True)
        layout.addWidget(message)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.selected.emit(self.index)
        super().mousePressEvent(event)

    def set_selected(self, selected):
        self.setProperty("selected", selected)
        polish(self)


class QtChartTooltip:
    def __init__(self, figure, canvas):
        self.regions = []
        self.active = None
        figure.canvas.mpl_connect("motion_notify_event", self.on_motion)
        figure.canvas.mpl_connect("figure_leave_event", self.on_leave)

    def register(self, ax, text):
        ax.text(0.985, 0.93, "i", transform=ax.transAxes, fontsize=9,
                color=MUTED, ha="right", va="top", fontweight="bold",
                bbox=dict(facecolor=CARD, edgecolor=BORDER, boxstyle="round,pad=0.2"))
        self.regions.append((ax, text))

    def on_motion(self, event):
        if event.inaxes is None:
            self.on_leave()
            return
        for ax, text in self.regions:
            if ax is event.inaxes:
                x, y = ax.transAxes.inverted().transform((event.x, event.y))
                if x > 0.91 and y > 0.82:
                    QToolTip.showText(QCursor.pos(), text)
                    self.active = ax
                    return
        self.on_leave()

    def on_leave(self, event=None):
        if self.active is not None:
            QToolTip.hideText()
            self.active = None


class SOLVARLogin(QWidget):
    def __init__(self, on_success):
        super().__init__()
        self.on_success = on_success
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        hero = QFrame()
        hero.setStyleSheet(f"background: {SIDEBAR};")
        hero_layout = card_layout(hero, margins=54, spacing=18)
        brand = QHBoxLayout()
        mark = label("S", 25, ACCENT_DARK, True)
        mark.setAlignment(Qt.AlignCenter)
        mark.setFixedSize(46, 46)
        mark.setStyleSheet(f"background: {ACCENT}; color: {ACCENT_DARK}; border-radius: 13px; font-size: 25px; font-weight: 700;")
        brand.addWidget(mark)
        brand_text = QVBoxLayout()
        brand_text.addWidget(label("SOLVAR", 23, TEXT, True))
        brand_text.addWidget(label("Build 1083", 8, MUTED, True))
        brand.addLayout(brand_text)
        brand.addStretch()
        hero_layout.addLayout(brand)
        hero_layout.addSpacing(100)
        hero_layout.addWidget(label("FROM SIGNAL TO ACTION", 10, ACCENT, True))
        hero_layout.addWidget(label("See the signal.\nProtect the ward.", 42, TEXT, True))
        subtitle = label("Prospective surveillance for multidrug-resistant organisms,\n"
                         "built to help infection-control teams act earlier.", 14, SECONDARY)
        hero_layout.addWidget(subtitle)
        hero_layout.addSpacing(30)
        for title, detail in [
            ("Prospective outbreak risk", "Calibrated signals across multiple forecast horizons"),
            ("Ward-level intelligence", "Locate burden and emerging transmission hotspots"),
            ("Transparent validation", "Walk-forward performance and explainable forecasts"),
        ]:
            row = QHBoxLayout()
            check = label("✓", 12, ACCENT, True)
            check.setAlignment(Qt.AlignCenter)
            check.setFixedSize(28, 28)
            check.setStyleSheet(f"background: #12313a; color: {ACCENT}; border-radius: 8px;")
            row.addWidget(check)
            text = QVBoxLayout()
            text.setSpacing(2)
            text.addWidget(label(title, 12, TEXT, True))
            text.addWidget(label(detail, 10, MUTED))
            row.addLayout(text)
            row.addStretch()
            hero_layout.addLayout(row)
        hero_layout.addStretch()
        hero_layout.addWidget(label("CLINICAL SURVEILLANCE  /  DECISION SUPPORT", 9, MUTED, True))
        root.addWidget(hero, 3)

        form_side = QFrame()
        form_layout = QVBoxLayout(form_side)
        form_layout.setContentsMargins(60, 40, 60, 40)
        form_layout.addStretch()
        form_layout.addWidget(label("WELCOME BACK", 9, ACCENT, True))
        form_layout.addWidget(label("Sign in to SOLVAR", 28, TEXT, True))
        form_layout.addWidget(label("Access your infection-control workspace.", 12, MUTED))
        form_layout.addSpacing(28)
        form_layout.addWidget(label("Username", 11, TEXT_SOFT, True))
        self.username = QLineEdit("guest")
        self.username.setMinimumHeight(44)
        form_layout.addWidget(self.username)
        form_layout.addSpacing(12)
        form_layout.addWidget(label("Password", 11, TEXT_SOFT, True))
        password_row = QHBoxLayout()
        self.password = QLineEdit("1234")
        self.password.setEchoMode(QLineEdit.Password)
        self.password.setMinimumHeight(44)
        password_row.addWidget(self.password)
        self.show_button = QPushButton("Show")
        self.show_button.setFixedSize(64, 44)
        self.show_button.clicked.connect(self.toggle_password)
        password_row.addWidget(self.show_button)
        form_layout.addLayout(password_row)
        self.error = label("", 10, "#fb7185")
        form_layout.addWidget(self.error)
        login_button = QPushButton("Sign In")
        login_button.setProperty("accent", True)
        login_button.setMinimumHeight(44)
        login_button.clicked.connect(self.submit)
        form_layout.addWidget(login_button)
        form_layout.addSpacing(12)
        demo = make_card()
        demo_layout = card_layout(demo, margins=12, spacing=3)
        demo_layout.addWidget(label("DEMONSTRATION ACCESS", 8, MUTED, True))
        demo_layout.addWidget(label("Username: guest   ·   Password: 1234", 11, SECONDARY))
        form_layout.addWidget(demo)
        form_layout.addStretch()
        root.addWidget(form_side, 2)
        self.username.returnPressed.connect(self.submit)
        self.password.returnPressed.connect(self.submit)

    def toggle_password(self):
        visible = self.password.echoMode() == QLineEdit.Normal
        self.password.setEchoMode(QLineEdit.Password if visible else QLineEdit.Normal)
        self.show_button.setText("Show" if visible else "Hide")

    def submit(self):
        if self.username.text().strip() == "guest" and self.password.text() == "1234":
            self.error.clear()
            self.on_success()
        else:
            self.error.setText("Incorrect username or password. Try the demo credentials.")


class MDRODashboardPanel(QFrame):
    pipeline_completed = Signal(object)
    pipeline_failed = Signal(str)

    def __init__(self, data_manager=None, display_name="Guest", on_logout=None):
        super().__init__()
        self.data_manager = data_manager
        self.display_name = display_name
        self.on_logout = on_logout
        self.config = core.DashboardConfig()
        self.forecaster = core.MDROForecaster(self.config)
        self.renderer = core.MDROChartRenderer(self.config)
        self._selected_mdro = "CRE"
        self._last_organism = "CRE"
        self._selected_aggregation = "weekly"
        self._selected_lookback = 3650
        self._selected_ward = "All"
        self._pipeline_results = None
        self._figures: List[plt.Figure] = []
        self._tooltips = []
        self._organism_cards: Dict[str, OrganismCard] = {}
        self._last_df: Optional[pd.DataFrame] = None
        self._baseline_df: Optional[pd.DataFrame] = None
        self._scenario_active = None
        self._current_date_override: Optional[pd.Timestamp] = None
        self._data_is_synthetic = False
        self._pipeline_lock = threading.Lock()
        self._is_loading = False
        self._dev_console = None
        self.pipeline_completed.connect(self._on_pipeline_complete)
        self.pipeline_failed.connect(self._on_pipeline_error)
        self._setup_ui()
        QShortcut(QKeySequence("Ctrl+Shift+D"), self, activated=self._toggle_dev_console)

    def _setup_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(260)
        side = card_layout(sidebar, margins=14, spacing=9)
        root.addWidget(sidebar)

        brand = QHBoxLayout()
        brand.addStretch()
        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        wordmark = label("SOLVAR", 21, TEXT, True)
        wordmark.setAlignment(Qt.AlignCenter)
        tagline = label("Build 1083", 7, MUTED, True)
        tagline.setAlignment(Qt.AlignCenter)
        brand_text.addWidget(wordmark)
        brand_text.addWidget(tagline)
        brand.addLayout(brand_text)
        brand.addStretch()
        side.addLayout(brand)
        side.addSpacing(8)

        controls = make_card()
        form = card_layout(controls, margins=11, spacing=7)
        form.addWidget(label("ANALYSIS SCOPE", 8, MUTED, True))
        filters = QGridLayout()
        filters.setHorizontalSpacing(7)
        filters.setVerticalSpacing(4)
        filters.addWidget(label("Ward", 9, SECONDARY), 0, 0)
        filters.addWidget(label("Lookback", 9, SECONDARY), 0, 1)
        self.ward_combo = QComboBox()
        self.ward_combo.addItem("All")
        self.lookback_combo = QComboBox()
        self.lookback_combo.addItems(["7 Days", "30 Days", "60 Days", "90 Days", "6 Months", "1 Year", "2 Years", "All"])
        self.lookback_combo.setCurrentText("All")
        filters.addWidget(self.ward_combo, 1, 0)
        filters.addWidget(self.lookback_combo, 1, 1)
        filters.addWidget(label("Aggregation", 9, SECONDARY), 2, 0, 1, 2)
        form.addLayout(filters)
        segments = QHBoxLayout()
        segments.setSpacing(3)
        self.agg_group = QButtonGroup(self)
        self.agg_group.setExclusive(True)
        self.agg_buttons = {}
        for value in ("daily", "weekly", "monthly"):
            button = QPushButton(value.title())
            button.setProperty("segment", True)
            button.setCheckable(True)
            button.setChecked(value == "weekly")
            self.agg_group.addButton(button)
            self.agg_buttons[value] = button
            segments.addWidget(button)
        form.addLayout(segments)
        self.multihorizon = QCheckBox("Multi-horizon early warning")
        self.multihorizon.setChecked(self.config.INCLUDE_MULTIHORIZON)
        form.addWidget(self.multihorizon)
        side.addWidget(controls)

        side.addWidget(label("APPLICATION", 8, MUTED, True))
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_surveillance = QPushButton("▦  Surveillance")
        self.nav_overview = QPushButton("▤  Facility Overview")
        self.nav_inbox = QPushButton("◫  Alert Inbox  ·  0")
        for button in (self.nav_surveillance, self.nav_overview, self.nav_inbox):
            button.setProperty("segment", True)
            button.setCheckable(True)
            button.setMinimumHeight(42)
            button.setStyleSheet("text-align: left; padding-left: 14px;")
            self.nav_group.addButton(button)
            side.addWidget(button)
        self.nav_surveillance.setChecked(True)
        self.nav_surveillance.clicked.connect(self._show_surveillance)
        self.nav_overview.clicked.connect(self._show_facility_overview)
        self.nav_inbox.clicked.connect(self._show_inbox)
        self.spatial_ai_button = QPushButton("⬡  Spatial AI  ·  Locked")
        self.spatial_ai_button.setProperty("segment", True)
        self.spatial_ai_button.setCheckable(True)
        self.spatial_ai_button.setMinimumHeight(42)
        self.spatial_ai_button.setStyleSheet("text-align: left; padding-left: 14px;")
        self.spatial_ai_button.setToolTip("Unlock Spatial AI with the demonstration password.")
        self.spatial_ai_button.clicked.connect(self._show_spatial_ai)
        self.nav_group.addButton(self.spatial_ai_button)
        side.addWidget(self.spatial_ai_button)
        side.addStretch(1)

        self.performance_panel = CollapsiblePanel("MODEL PERFORMANCE")
        self.performance_text = label("Run analysis to view validation metrics", 10, SECONDARY)
        self.performance_text.setWordWrap(True)
        self.performance_panel.content_layout.addWidget(self.performance_text)
        side.addWidget(self.performance_panel)

        account = make_card()
        account_layout = QHBoxLayout(account)
        account_layout.setContentsMargins(10, 9, 8, 9)
        avatar = label("G", 11, ACCENT, True)
        avatar.setAlignment(Qt.AlignCenter)
        avatar.setFixedSize(34, 34)
        avatar.setStyleSheet(f"background: #12313a; color: {ACCENT}; border-radius: 9px;")
        account_layout.addWidget(avatar)
        account_text = QVBoxLayout()
        account_text.setSpacing(0)
        account_text.addWidget(label(self.display_name, 10, TEXT, True))
        account_text.addWidget(label("Infection Control Team", 8, MUTED))
        account_layout.addLayout(account_text, 1)
        logout = QPushButton("Sign out")
        logout.setProperty("flat", True)
        logout.clicked.connect(self._logout)
        account_layout.addWidget(logout)
        side.addWidget(account)

        self.page_stack = QStackedWidget()
        root.addWidget(self.page_stack, 1)
        content = QFrame()
        content_layout = card_layout(content, margins=20, spacing=12)
        self.page_stack.addWidget(content)
        self.inbox_page = self._build_inbox_page()
        self.page_stack.addWidget(self.inbox_page)
        self.spatial_page = None
        try:
            from spatial_ai import SpatialAIView
            self.spatial_page = SpatialAIView(self)
            self.spatial_page.unlocked.connect(self._on_spatial_unlocked)
            self.page_stack.addWidget(self.spatial_page)
        except ImportError as exc:
            logger.warning("Spatial AI is unavailable: %s", exc)
            self.spatial_ai_button.setText("⬡  Spatial AI  ·  Unavailable")
            self.spatial_ai_button.setToolTip("Spatial AI component missing.")

        workspace_card = make_card()
        workspace_layout = QHBoxLayout(workspace_card)
        workspace_layout.setContentsMargins(8, 7, 8, 7)
        workspace_layout.setSpacing(5)
        self.workspace_buttons = {}
        for key, definition in core.MDRO_REGISTRY.items():
            ticker = OrganismCard(key, definition)
            ticker.selected.connect(self._select_organism)
            ticker.setToolTip(f"{definition.full_name}\nCurrent period, change, and recent incidence trend")
            self.workspace_buttons[key] = ticker
            workspace_layout.addWidget(ticker, 1)
        self.workspace_buttons["CRE"].setChecked(True)
        content_layout.addWidget(workspace_card)

        header = QHBoxLayout()
        heading = QVBoxLayout()
        heading.setSpacing(2)
        heading.addWidget(label("SURVEILLANCE WORKSPACE", 8, ACCENT, True))
        self.context_title = label("CRE surveillance", 25, TEXT, True)
        heading.addWidget(self.context_title)
        self.context_subtitle = label("Facility-wide · Weekly incidence · All available history", 10, MUTED)
        heading.addWidget(self.context_subtitle)
        header.addLayout(heading, 1)
        self.status_label = label("● SOLVAR engine ready" if core.HAS_SKLEARN else "● ML engine unavailable", 11,
                                  "#34d399" if core.HAS_SKLEARN else "#fbbf24")
        self.status_label.setStyleSheet(self.status_label.styleSheet() + "background: transparent; border: none; padding: 0px 12px;")
        self.status_label.setFixedHeight(38)
        self.status_label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        header.addWidget(self.status_label, 0, Qt.AlignTop)
        developer = QPushButton("›_  Developer Console")
        developer.setFixedHeight(38)
        developer.clicked.connect(self._toggle_dev_console)
        header.addWidget(developer, 0, Qt.AlignTop)
        self.refresh_button = QPushButton("↯  Run Analysis")
        self.refresh_button.setFixedHeight(38)
        self.refresh_button.setProperty("accent", True)
        self.refresh_button.clicked.connect(lambda: self.refresh_dashboard())
        header.addWidget(self.refresh_button, 0, Qt.AlignTop)
        content_layout.addLayout(header)

        kpis = QHBoxLayout()
        kpis.setSpacing(10)
        self.kpi_values = {}
        self.kpi_subtitles = {}
        for key, title, value, subtitle, color in [
            ("cases", "TOTAL INCIDENT CASES", "—", "Across monitored organisms", TEXT),
            ("alerts", "ACTIVE ALERTS", "—", "Current risk signals", "#fbbf24"),
            ("forecast", "NEXT-PERIOD FORECAST", "—", "SOLVAR expected cases", ACCENT),
            ("auroc", "VALIDATION AUROC", "—", "Walk-forward discrimination", "#a78bfa"),
        ]:
            card = make_card()
            layout = card_layout(card, margins=13, spacing=2)
            layout.addWidget(label(title, 8, MUTED, True))
            self.kpi_values[key] = label(value, 25, color, True)
            layout.addWidget(self.kpi_values[key])
            self.kpi_subtitles[key] = label(subtitle, 9, MUTED)
            layout.addWidget(self.kpi_subtitles[key])
            kpis.addWidget(card, 1)
        content_layout.addLayout(kpis)

        self.chart_card = make_card()
        self.chart_layout = card_layout(self.chart_card, margins=8, spacing=0)
        self.chart_layout.addWidget(label("Run analysis to open the surveillance workspace", 14, MUTED), 1, Qt.AlignCenter)
        content_layout.addWidget(self.chart_card, 1)

    def _build_inbox_page(self):
        page = QFrame()
        layout = card_layout(page, margins=24, spacing=16)
        header = QHBoxLayout()
        heading = QVBoxLayout()
        heading.setSpacing(3)
        heading.addWidget(label("CLINICAL REVIEW", 9, ACCENT, True))
        heading.addWidget(label("Alert Inbox", 28, TEXT, True))
        heading.addWidget(label("Active risk signals with their supporting model analysis", 12, MUTED))
        header.addLayout(heading, 1)
        self.inbox_count_label = label("0 active alerts", 11, SECONDARY, True)
        header.addWidget(self.inbox_count_label, 0, Qt.AlignTop)
        layout.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)
        list_card = make_card()
        list_card.setMinimumWidth(540)
        list_layout = card_layout(list_card, margins=12, spacing=10)
        list_layout.addWidget(label("ACTIVE SIGNALS", 9, MUTED, True))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        self.inbox_list_layout = card_layout(container, margins=2, spacing=10)
        scroll.setWidget(container)
        list_layout.addWidget(scroll, 1)
        body.addWidget(list_card, 3)

        detail_card = make_card()
        detail_layout = card_layout(detail_card, margins=22, spacing=13)
        self.inbox_detail_severity = label("INBOX", 10, ACCENT, True)
        detail_layout.addWidget(self.inbox_detail_severity)
        self.inbox_detail_title = label("Select an alert", 22, TEXT, True)
        self.inbox_detail_title.setWordWrap(True)
        detail_layout.addWidget(self.inbox_detail_title)
        self.inbox_detail_message = label(
            "Choose an active signal to review its probability, expected cases, decision threshold, and validation results.",
            12, SECONDARY)
        self.inbox_detail_message.setWordWrap(True)
        detail_layout.addWidget(self.inbox_detail_message)
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setStyleSheet(f"color: {BORDER};")
        detail_layout.addWidget(separator)
        self.inbox_detail_metrics = label("No alert selected", 12, TEXT_SOFT)
        self.inbox_detail_metrics.setWordWrap(True)
        detail_layout.addWidget(self.inbox_detail_metrics)
        detail_layout.addStretch(1)
        self.open_analysis_button = QPushButton("Open organism analysis  →")
        self.open_analysis_button.setProperty("accent", True)
        self.open_analysis_button.setMinimumHeight(42)
        self.open_analysis_button.setEnabled(False)
        self.open_analysis_button.clicked.connect(self._open_alert_analysis)
        detail_layout.addWidget(self.open_analysis_button)
        body.addWidget(detail_card, 4)
        layout.addLayout(body, 1)
        self._alerts = []
        self._alert_cards = []
        self._selected_alert_index = None
        return page

    def _show_surveillance(self):
        if self._selected_mdro == "OVERVIEW":
            self._select_organism(self._last_organism)
        self.page_stack.setCurrentIndex(0)
        self.nav_overview.setChecked(False)
        self.nav_surveillance.setChecked(True)

    def _show_facility_overview(self):
        self._select_organism("OVERVIEW")
        self.page_stack.setCurrentIndex(0)
        self.nav_overview.setChecked(True)

    def _show_inbox(self):
        self.page_stack.setCurrentIndex(1)
        self.nav_inbox.setChecked(True)

    def _show_spatial_ai(self):
        if self.spatial_page is None:
            if self.page_stack.currentWidget() is self.inbox_page:
                self.nav_inbox.setChecked(True)
            elif self._selected_mdro == "OVERVIEW":
                self.nav_overview.setChecked(True)
            else:
                self.nav_surveillance.setChecked(True)
            QMessageBox.warning(
                self,
                "Spatial AI unavailable",
                "The Spatial AI component is missing.\n\n"
                "Add spatial_ai.py and spatial_layouts.py to the program folder, then restart SOLVAR.",
            )
            return
        self.page_stack.setCurrentWidget(self.spatial_page)
        self.spatial_ai_button.setChecked(True)
        if self.spatial_page.is_unlocked:
            self.spatial_page.refresh_data()

    def _on_spatial_unlocked(self):
        self.spatial_ai_button.setText("⬡  Spatial AI")
        self.spatial_ai_button.setToolTip("Interactive 3D ward and nearby-bed risk workspace.")

    def _select_alert(self, index):
        self._selected_alert_index = index
        for card_index, card in enumerate(self._alert_cards):
            card.set_selected(card_index == index)
        alert = self._alerts[index]
        color = {"critical": "#fb7185", "high": "#fbbf24", "medium": "#60a5fa"}.get(alert.severity, SECONDARY)
        self.inbox_detail_severity.setText(f"{alert.severity.upper()}  ·  {alert.mdro_type}")
        self.inbox_detail_severity.setStyleSheet(f"color: {color}; font-size: 10px; font-weight: 700;")
        self.inbox_detail_title.setText(alert.title)
        self.inbox_detail_message.setText(alert.message)
        indicators = (self._pipeline_results or {}).get("indicators", {}).get(alert.mdro_type, {})
        forecast = indicators.get("solvar_prob_forecast")
        evaluation = indicators.get("ee_evaluation")
        lines = [f"Current risk score: {alert.value:.1%}"]
        if forecast:
            probabilities = forecast.get("p_solvar", [])
            expected = forecast.get("expected_cases", [])
            lines.append(f"Decision threshold: {forecast.get('decision_threshold', 0):.2f}")
            lines.append(f"Outbreak definition: ≥ {forecast.get('outbreak_threshold', 0):.0f} cases")
            if expected:
                lines.append(f"Expected cases next period: {expected[0]:.1f}")
            if probabilities:
                lines.append("")
                lines.append("PROSPECTIVE RISK")
                for horizon, probability in enumerate(probabilities, 1):
                    lines.append(f"t+{horizon}: {probability:.1%}")
        else:
            lines.append("Prospective model output is unavailable for this signal.")
        if evaluation and evaluation.is_valid:
            lines.append("")
            lines.append("WALK-FORWARD VALIDATION")
            for name, value in [("AUROC", evaluation.auroc_ee), ("F1", evaluation.f1_ee),
                                ("Sensitivity", evaluation.sensitivity_ee), ("RMSE", evaluation.rmse)]:
                if value is not None:
                    lines.append(f"{name}: {value:.3f}")
        self.inbox_detail_metrics.setText("\n".join(lines))
        self.open_analysis_button.setEnabled(True)

    def _refresh_inbox(self):
        while self.inbox_list_layout.count():
            item = self.inbox_list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._alert_cards = []
        self.nav_inbox.setText(f"◫  Alert Inbox  ·  {len(self._alerts)}")
        self.inbox_count_label.setText(f"{len(self._alerts)} active alert{'s' if len(self._alerts) != 1 else ''}")
        if not self._alerts:
            empty = label("No active alerts\n\nNew risk signals will appear here with their supporting analysis.", 14, MUTED)
            empty.setAlignment(Qt.AlignCenter)
            self.inbox_list_layout.addWidget(empty, 1)
            self._selected_alert_index = None
            self.inbox_detail_severity.setText("ALL CLEAR")
            self.inbox_detail_title.setText("No active alerts")
            self.inbox_detail_message.setText("There are no active risk signals requiring clinical review.")
            self.inbox_detail_metrics.setText("Run analysis to refresh surveillance signals and model results.")
            self.open_analysis_button.setEnabled(False)
        else:
            for index, alert in enumerate(self._alerts):
                card = AlertCard(alert, index)
                card.selected.connect(self._select_alert)
                self.inbox_list_layout.addWidget(card)
                self._alert_cards.append(card)
            self.inbox_list_layout.addStretch(1)
            self._select_alert(0)

    def _open_alert_analysis(self):
        if self._selected_alert_index is None:
            return
        mdro = self._alerts[self._selected_alert_index].mdro_type
        self._select_organism(mdro if mdro in core.MDRO_REGISTRY else "OVERVIEW")
        self._show_surveillance()
        if hasattr(self, "chart_tabs") and self.chart_tabs is not None and mdro != "OVERVIEW":
            self.chart_tabs.setCurrentIndex(2)

    def _clear_chart(self):
        while self.chart_layout.count():
            item = self.chart_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        for figure in self._figures:
            plt.close(figure)
        self._figures.clear()
        self._tooltips.clear()
        self.chart_tabs = None

    def _show_loading(self):
        self._is_loading = True
        self._clear_chart()
        loading = label("ANALYSIS IN PROGRESS\n\nBuilding your surveillance view\n\n"
                        "Statistical indicators · ML training · Walk-forward validation", 14, ACCENT, True)
        loading.setAlignment(Qt.AlignCenter)
        self.chart_layout.addWidget(loading, 1, Qt.AlignCenter)
        self.refresh_button.setEnabled(False)
        self.refresh_button.setText("Analyzing…")

    def _run_pipeline(self, work_df):
        try:
            ward = self._selected_ward if self._selected_ward not in ("", "All") else None
            with self._pipeline_lock:
                results = self.forecaster.run_pipeline(
                    df=work_df, aggregation=self._selected_aggregation,
                    lookback_days=self._selected_lookback, ward_filter=ward)
            self.pipeline_completed.emit(results)
        except Exception as exc:
            logger.error("Pipeline thread error: %s", exc, exc_info=True)
            self.pipeline_failed.emit(str(exc))

    def refresh_dashboard(self, df=None):
        if self._is_loading:
            return
        if df is not None:
            self._last_df = df.copy()
            self._data_is_synthetic = False
            if self._baseline_df is None:
                self._baseline_df = df.copy()
        if self._last_df is None and self.data_manager is not None:
            loaded = self.data_manager.get_all_data()
            if loaded is not None and not loaded.empty:
                self._last_df = loaded
                if self._baseline_df is None:
                    self._baseline_df = loaded.copy()
        work_df = df if df is not None else self._last_df
        if work_df is None or work_df.empty:
            QMessageBox.information(self, "No data", "Open Developer Console to generate a demo dataset.")
            return
        if "Ward" in work_df.columns:
            current = self.ward_combo.currentText()
            self.ward_combo.clear()
            self.ward_combo.addItems(["All"] + sorted(work_df["Ward"].dropna().unique().tolist()))
            self.ward_combo.setCurrentText(current if self.ward_combo.findText(current) >= 0 else "All")
        self._selected_aggregation = next(key for key, button in self.agg_buttons.items() if button.isChecked())
        self._selected_ward = self.ward_combo.currentText()
        self.config.INCLUDE_MULTIHORIZON = self.multihorizon.isChecked()
        lookbacks = {"7 Days": 7, "30 Days": 30, "60 Days": 60, "90 Days": 90,
                     "6 Months": 180, "1 Year": 365, "2 Years": 730, "All": 3650}
        self._selected_lookback = lookbacks.get(self.lookback_combo.currentText(), 3650)
        self._update_context()
        self._show_loading()
        threading.Thread(target=self._run_pipeline, args=(work_df.copy(),), daemon=True).start()

    def _on_pipeline_complete(self, results):
        self._is_loading = False
        self.refresh_button.setEnabled(True)
        self.refresh_button.setText("↯  Run Analysis")
        self._pipeline_results = results
        ml_results = results.get("ml_results")
        if ml_results and ml_results.get("ml_forecasts"):
            trained = len(ml_results["ml_forecasts"])
            validated = sum(1 for metric in ml_results.get("ee_evaluation", {}).values() if metric and metric.is_valid)
            status = f"● {trained} models trained · {validated} validated"
        else:
            status = "● Statistical analysis complete"
        max_date = results.get("max_data_date")
        if max_date is not None:
            status += f"  ·  Data through {max_date.strftime('%d %b %Y')}"
        if self._current_date_override is not None:
            status += f"  ·  Simulation {self._current_date_override.strftime('%d %b %Y')}"
        self.status_label.setText(status)
        self._update_sidebar(results.get("summary", {}))
        self._update_alerts(results.get("alerts", []))
        self._update_context()
        self._update_kpis()
        self._update_performance()
        if self.spatial_page is not None:
            self.spatial_page.refresh_data()
        self._render_charts()

    def _on_pipeline_error(self, message):
        self._is_loading = False
        self.refresh_button.setEnabled(True)
        self.refresh_button.setText("↯  Run Analysis")
        self._clear_chart()
        self.chart_layout.addWidget(label(f"Pipeline error:\n{message[:200]}", 13, "#fb7185"), 1, Qt.AlignCenter)

    def _update_sidebar(self, summary):
        for key in core.MDRO_REGISTRY:
            info = summary.get(key, {})
            ticker = self.workspace_buttons[key]
            ticker.update_stats(info.get("current_period", 0), info.get("change", 0),
                                info.get("change_pct", 0))
            ts = self._pipeline_results.get("time_series", {}).get(key)
            if ts is not None and not ts.empty:
                ticker.sparkline.set_data(ts["count"].values[-self.config.SPARKLINE_MAX_POINTS:])

    def _update_kpis(self):
        summary = self._pipeline_results.get("summary", {})
        indicators = self._pipeline_results.get("indicators", {})
        self.kpi_values["cases"].setText(f"{sum(int(i.get('total_cases', 0)) for i in summary.values()):,}")
        count = len(self._pipeline_results.get("alerts", []))
        self.kpi_values["alerts"].setText(str(count))
        self.kpi_subtitles["alerts"].setText("Requires clinical review" if count else "No active risk signals")
        keys = list(core.MDRO_REGISTRY) if self._selected_mdro == "OVERVIEW" else [self._selected_mdro]
        forecasts, aurocs = [], []
        for key in keys:
            info = summary.get(key, {})
            forecast = info.get("forecast_ee") if info.get("forecast_ee") is not None else info.get("forecast_ml")
            if forecast is not None:
                forecasts.append(float(forecast))
            evaluation = indicators.get(key, {}).get("ee_evaluation")
            if evaluation and evaluation.is_valid and evaluation.auroc_ee is not None:
                aurocs.append(float(evaluation.auroc_ee))
        self.kpi_values["forecast"].setText(f"{sum(forecasts):.1f}" if forecasts else "—")
        self.kpi_values["auroc"].setText(f"{np.mean(aurocs):.2f}" if aurocs else "—")

    def _update_context(self):
        title = "Facility overview" if self._selected_mdro == "OVERVIEW" else f"{core.MDRO_REGISTRY[self._selected_mdro].display_name} surveillance"
        self.context_title.setText(title)
        ward = "Facility-wide" if self._selected_ward in ("", "All") else self._selected_ward
        history = "All available history" if self.lookback_combo.currentText() == "All" else f"{self.lookback_combo.currentText()} lookback"
        self.context_subtitle.setText(f"{ward} · {self._selected_aggregation.title()} incidence · {history}")

    def _update_alerts(self, alerts):
        self._alerts = list(alerts)
        self._refresh_inbox()

    def _update_performance(self):
        indicators = self._pipeline_results.get("indicators", {}).get(self._selected_mdro, {})
        evaluation = indicators.get("ee_evaluation")
        forecast = indicators.get("solvar_prob_forecast")
        lines = []
        if evaluation and evaluation.is_valid:
            for name, value in [("AUROC", evaluation.auroc_ee), ("AUPRC", evaluation.auprc_ee),
                                ("F1", evaluation.f1_ee), ("Sensitivity", evaluation.sensitivity_ee),
                                ("Specificity", evaluation.specificity_ee), ("RMSE", evaluation.rmse)]:
                if value is not None:
                    lines.append(f"{name}: {value:.3f}")
            lines.append(f"Validation periods: {evaluation.n_validation}")
        else:
            lines.append("Validation unavailable for this selection")
        if forecast:
            lines.append("")
            for index, probability in enumerate(forecast.get("p_solvar", [])):
                lines.append(f"P(outbreak t+{index + 1}) = {probability:.2f}")
        self.performance_text.setText("\n".join(lines))

    def _select_organism(self, mdro_key):
        self._selected_mdro = mdro_key
        for key, ticker in self.workspace_buttons.items():
            ticker.setChecked(key == mdro_key)
        if mdro_key == "OVERVIEW":
            self.nav_overview.setChecked(True)
        else:
            self._last_organism = mdro_key
            self.nav_surveillance.setChecked(True)
        self._update_context()
        if self._pipeline_results:
            self._update_kpis()
            self._update_performance()
            self._render_charts()

    def _attach_figure(self, figure, axes_map, parent_layout):
        self._figures.append(figure)
        canvas = FigureCanvasQTAgg(figure)
        parent_layout.addWidget(canvas, 1)
        canvas.draw()
        tooltip = QtChartTooltip(figure, canvas)
        for key, ax in axes_map.items():
            info_key = "stock_chart" if key.startswith("overview_") else key
            if info_key in core.CHART_INFO_TEXTS:
                tooltip.register(ax, core.CHART_INFO_TEXTS[info_key])
        self._tooltips.append(tooltip)

    def _render_charts(self):
        self._clear_chart()
        if not self._pipeline_results:
            return
        ts_dict = self._pipeline_results.get("time_series", {})
        indicators = self._pipeline_results.get("indicators", {})
        incomplete = self._pipeline_results.get("incomplete_period_info", {})
        cases = self.forecaster.mdro_cases
        if cases is not None and self._selected_ward not in ("", "All"):
            cases = cases[cases["ward"] == self._selected_ward]
        try:
            if self._selected_mdro == "OVERVIEW":
                figure, axes = self.renderer.render_overview_dashboard(ts_dict, indicators, incomplete)
                self._attach_figure(figure, axes, self.chart_layout)
                return
            key = self._selected_mdro
            ts = ts_dict.get(key)
            organism_indicators = indicators.get(key, {})
            tabs = QTabWidget()
            self.chart_tabs = tabs
            self.chart_layout.addWidget(tabs, 1)
            clinical, ward, risk = QWidget(), QWidget(), QWidget()
            for widget in (clinical, ward, risk):
                card_layout(widget, margins=0, spacing=0)
            tabs.addTab(clinical, "Clinical Overview")
            tabs.addTab(ward, "Ward Intelligence")
            tabs.addTab(risk, "Risk Modelling")
            figure, axes = self.renderer.render_full_dashboard(
                key, ts["date"].values, organism_indicators, cases,
                self._selected_aggregation, incomplete.get(key))
            self._attach_figure(figure, axes, clinical.layout())
            figure, axes = self.renderer.render_ward_intelligence(
                key, cases, self._selected_aggregation, self._pipeline_results.get("max_data_date"))
            self._attach_figure(figure, axes, ward.layout())
            figure, axes = self.renderer.render_risk_dashboard(key, ts, organism_indicators)
            self._attach_figure(figure, axes, risk.layout())
        except Exception as exc:
            logger.error("Dashboard render error: %s", exc, exc_info=True)
            self.chart_layout.addWidget(label(f"Render error: {str(exc)[:100]}", 12, "#fb7185"))

    def _toggle_dev_console(self):
        dialog = DeveloperConsole(self)
        self._dev_console = dialog
        dialog.exec()
        self._dev_console = None

    def _logout(self):
        if self._is_loading:
            self.status_label.setText("● Finish the current analysis before signing out")
            return
        if self.on_logout:
            self.on_logout()

    def closeEvent(self, event):
        for figure in self._figures:
            plt.close(figure)
        super().closeEvent(event)


class DeveloperConsole(QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("SOLVAR — Developer Console")
        self.resize(800, 760)
        root = card_layout(self, margins=22, spacing=12)
        root.addWidget(label("PRESENTATION CONTROLS", 9, ACCENT, True))
        root.addWidget(label("Developer Console", 24, TEXT, True))
        root.addWidget(label("Control simulation time and run real pipeline scenarios with synthetic isolates.", 11, MUTED))

        date_card = make_card()
        date_layout = card_layout(date_card, margins=14, spacing=8)
        date_layout.addWidget(label("SIMULATION DATE", 10, TEXT_SOFT, True))
        row = QHBoxLayout()
        self.date_edit = QDateEdit(calendarPopup=True)
        active = panel._current_date_override or pd.Timestamp.now()
        self.date_edit.setDate(QDate(active.year, active.month, active.day))
        self.date_edit.setDisplayFormat("yyyy-MM-dd")
        row.addWidget(self.date_edit, 1)
        apply_button = QPushButton("Apply Date")
        apply_button.setProperty("accent", True)
        apply_button.clicked.connect(self.apply_date)
        row.addWidget(apply_button)
        system_button = QPushButton("Use System Date")
        system_button.clicked.connect(self.use_system_date)
        row.addWidget(system_button)
        date_layout.addLayout(row)
        self.date_status = label("Synthetic data is regenerated at this date; real datasets are never modified.", 9, MUTED)
        self.date_status.setWordWrap(True)
        date_layout.addWidget(self.date_status)
        root.addWidget(date_card)

        params = make_card()
        params_layout = card_layout(params, margins=14, spacing=9)
        params_layout.addWidget(label("OUTBREAK SCENARIO", 10, TEXT_SOFT, True))
        selectors = QHBoxLayout()
        selectors.addWidget(label("Organism", 10, SECONDARY))
        self.mdro_combo = QComboBox()
        self.mdro_combo.addItems(list(core.MDRO_REGISTRY))
        selectors.addWidget(self.mdro_combo)
        selectors.addWidget(label("Ward", 10, SECONDARY))
        self.ward_combo = QComboBox()
        self.refresh_wards()
        self.ward_combo.setToolTip("Wards are loaded from the baseline database. Mixed distributes cases across those wards.")
        selectors.addWidget(self.ward_combo)
        params_layout.addLayout(selectors)
        self.cases_slider, self.cases_label = self._slider(params_layout, "Cases / week", 4, 30, 14)
        self.weeks_slider, self.weeks_label = self._slider(params_layout, "Duration (weeks)", 2, 8, 3)
        root.addWidget(params)

        buttons = QGridLayout()
        actions = [
            ("Inject Acute Outbreak", self.inject_outbreak), ("Inject Slow Surge", self.inject_surge),
            ("Multi-MDRO Spike", self.inject_multi), ("Fire Visual Test Alerts", self.fire_test_alerts),
            ("Reset to Baseline", self.reset_data), ("Generate Fresh Demo Data", self.generate_demo_data),
        ]
        for index, (text, command) in enumerate(actions):
            button = QPushButton(text)
            button.clicked.connect(command)
            buttons.addWidget(button, index // 2, index % 2)
        root.addLayout(buttons)
        self.scenario_status = label("BASELINE · No scenario active", 10, MUTED, True)
        root.addWidget(self.scenario_status)
        root.addWidget(label("ACTIVITY LOG", 8, MUTED, True))
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        root.addWidget(self.log_box, 1)
        self.log("Developer console ready. Shortcut: Ctrl+Shift+D")

    def _slider(self, parent, title, minimum, maximum, value):
        row = QHBoxLayout()
        value_label = label(f"{title}: {value}", 10, SECONDARY)
        value_label.setFixedWidth(145)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        slider.valueChanged.connect(lambda number: value_label.setText(f"{title}: {number}"))
        row.addWidget(value_label)
        row.addWidget(slider, 1)
        parent.addLayout(row)
        return slider, value_label

    def log(self, message, level="INFO"):
        self.log_box.appendPlainText(f"[{datetime.now():%H:%M:%S}] [{level}] {message}")

    def refresh_wards(self):
        wards = list(core.DemoDataGenerator.WARDS)
        baseline = self.panel._baseline_df
        if baseline is not None and "Ward" in baseline.columns:
            database_wards = [str(value).strip() for value in baseline["Ward"].dropna().unique()
                              if str(value).strip() and str(value).strip().lower() != "nan"]
            if database_wards:
                wards = sorted(database_wards)
        current = self.ward_combo.currentText()
        self.ward_combo.clear()
        self.ward_combo.addItems(wards + ["Mixed"])
        self.ward_combo.setCurrentText(current if current in wards + ["Mixed"] else wards[0])

    def apply_date(self):
        date = self.date_edit.date()
        self.set_simulation_date(pd.Timestamp(date.year(), date.month(), date.day()))

    def use_system_date(self):
        self.date_edit.setDate(QDate.currentDate())
        self.set_simulation_date(None)

    def set_simulation_date(self, current_date):
        if self.panel._is_loading:
            self.date_status.setText("Wait for the current analysis to finish.")
            return
        self.panel._current_date_override = current_date
        active = current_date or pd.Timestamp.now().normalize()
        self.date_status.setText(f"Active date: {active.strftime('%d %B %Y')} · Real datasets remain unchanged.")
        self.log(f"Simulation date set to {active.strftime('%Y-%m-%d')}.")
        if self.panel._data_is_synthetic:
            df = core.DemoDataGenerator.generate(days=1095, current_date=active)
            self.panel._baseline_df = df
            self.panel._last_df = df
            self.panel._scenario_active = None
            self.panel.refresh_dashboard()

    def require_ready(self):
        if self.panel._is_loading:
            self.log("Wait for the current analysis to finish before starting another action.", "WARN")
            return False
        return True

    def require_baseline(self):
        if not self.require_ready():
            return False
        if self.panel._baseline_df is None:
            self.log("No baseline dataset — generate one first.", "WARN")
            return False
        return True

    def apply_scenario(self, df, description):
        self.panel._last_df = df
        self.panel._scenario_active = description
        self.scenario_status.setText(f"ACTIVE · {description}")
        self.log(description)
        self.panel.refresh_dashboard()

    def inject_outbreak(self):
        if self.require_baseline():
            df, desc = core.DemoDataGenerator.inject_acute_outbreak(
                self.panel._baseline_df, self.mdro_combo.currentText(), self.cases_slider.value(),
                self.weeks_slider.value(), self.ward_combo.currentText(),
                current_date=self.panel._current_date_override)
            self.apply_scenario(df, desc)

    def inject_surge(self):
        if self.require_baseline():
            df, desc = core.DemoDataGenerator.inject_slow_surge(
                self.panel._baseline_df, self.mdro_combo.currentText(), self.cases_slider.value(),
                self.weeks_slider.value(), self.ward_combo.currentText(),
                current_date=self.panel._current_date_override)
            self.apply_scenario(df, desc)

    def inject_multi(self):
        if self.require_baseline():
            df, desc = core.DemoDataGenerator.inject_multi_mdro_spike(
                self.panel._baseline_df, self.cases_slider.value(), self.weeks_slider.value(),
                current_date=self.panel._current_date_override)
            self.apply_scenario(df, desc)

    def reset_data(self):
        if self.require_baseline():
            self.panel._last_df = self.panel._baseline_df
            self.panel._scenario_active = None
            self.scenario_status.setText("BASELINE · No scenario active")
            self.panel.refresh_dashboard()

    def generate_demo_data(self):
        if not self.require_ready():
            return
        active = self.panel._current_date_override or pd.Timestamp.now().normalize()
        df = core.DemoDataGenerator.generate(days=1095, current_date=active)
        self.panel._baseline_df = df
        self.panel._last_df = df
        self.panel._data_is_synthetic = True
        self.panel._scenario_active = None
        self.scenario_status.setText("BASELINE · No scenario active")
        self.refresh_wards()
        self.log(f"Generated {len(df):,} lab records.")
        self.panel.refresh_dashboard()

    def fire_test_alerts(self):
        if not self.require_ready():
            return
        alerts = [
            core.MDROAlert("critical", "CRE", "CRE — SOLVAR Outbreak Risk", "P(outbreak) = 0.87; expected cases ≈ 9.4.", 0.87),
            core.MDROAlert("high", "MRSA", "MRSA — SOLVAR Outbreak Risk", "P(outbreak) = 0.64; expected cases ≈ 6.1.", 0.64),
            core.MDROAlert("medium", "ALL", "Multivariate Anomaly — Watch", "Latest period flagged as unusual across organisms.", 1.0),
        ]
        self.panel._update_alerts(alerts)
        self.log("Visual test alerts pushed to the dashboard.")


class SOLVARMainWindow(QMainWindow):
    def __init__(self, df, synthetic):
        super().__init__()
        self.df = df
        self.synthetic = synthetic
        self.setWindowTitle("SOLVAR — Stochastic Outbreak Learning and Variance-Aware Regression")
        self.resize(1500, 960)
        self.setMinimumSize(1280, 820)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.dashboard = None
        self.show_login()

    def show_login(self):
        if self.dashboard is not None:
            self.stack.removeWidget(self.dashboard)
            self.dashboard.deleteLater()
            self.dashboard = None
        login = SOLVARLogin(self.show_dashboard)
        self.stack.addWidget(login)
        self.stack.setCurrentWidget(login)
        self.login_view = login

    def show_dashboard(self):
        panel = MDRODashboardPanel(display_name="Guest", on_logout=self.show_login)
        panel._last_df = self.df
        panel._baseline_df = self.df
        panel._data_is_synthetic = self.synthetic
        self.dashboard = panel
        self.stack.addWidget(panel)
        self.stack.setCurrentWidget(panel)
        QTimer.singleShot(250, panel.refresh_dashboard)


def launch_standalone(db_path=None):
    df = pd.DataFrame()
    db = db_path or os.path.join(os.path.expanduser("~/Documents"), "hospital_data.db")
    if os.path.exists(db):
        try:
            with sqlite3.connect(db) as connection:
                df = pd.read_sql("SELECT * FROM patient_records", connection)
        except Exception as exc:
            logger.error("Could not read database: %s", exc)
    synthetic = df.empty
    if synthetic:
        df = core.DemoDataGenerator.generate(days=1095)
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    window = SOLVARMainWindow(df, synthetic)
    window.show()
    app.exec()
