"""
ui/book_enhance_dialog.py
--------------------------
Comprehensive UI for Book-Wide Document Enhancement:
1. BookEnhanceConfirmDialog: Strict privacy disclosure, exact text preview,
   page-by-page inspection, user cost estimate, redaction toggle, and strong
   confirmation (must type page count) for whole-book uploads.
2. BookEnhanceDialog: Full page-by-page table, search filter, scope selection,
   offline vs online modes, cooperative pause/resume/cancel, side-by-side
   HTML diff viewer, per-page accept/reject/edit/undo, bulk actions, and export triggers.
"""

import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QProgressBar,
    QSplitter,
    QTextEdit,
    QFrame,
    QMessageBox,
    QScrollArea,
    QWidget,
    QRadioButton,
    QButtonGroup,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor

from config.settings import FONT_FAMILY_STACK, EXPORTS_DIR
from services.enhance_safety_checker import parse_page_ranges
from services.offline_enhancer import OfflineEnhancer
from services.book_enhance_worker import BookEnhanceWorkerThread
from services.ai_provider import get_ai_provider
from services.keychain_manager import get_api_key, get_provider_config


class BookEnhanceConfirmDialog(QDialog):
    """
    Mandatory privacy confirmation dialog before transmitting any book pages online.
    Requires typing the exact page count when scope is 'all'.
    """

    def __init__(
        self,
        pages_to_send: List[Dict[str, Any]],
        provider_name: str,
        model_name: str,
        is_all_pages: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.pages_to_send = pages_to_send
        self.provider_name = provider_name
        self.model_name = model_name
        self.is_all_pages = is_all_pages

        self.confirmed = False
        self.redaction_enabled = True

        self._init_ui()

    def _init_ui(self):
        self.setWindowTitle("Confirm Online Book Enhancement — Privacy Disclosure")
        self.setMinimumSize(660, 580)
        self.resize(700, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # 1. Header & Plain Warning
        title = QLabel("⚠️ <b>Online AI Enhancement Consent & Disclosure</b>")
        title.setStyleSheet(f"font-size: 14px; color: #b91c1c; font-family: {FONT_FAMILY_STACK};")
        layout.addWidget(title)

        warn_box = QFrame()
        warn_box.setStyleSheet("background-color: #fef2f2; border: 1.5px solid #f87171; border-radius: 6px; padding: 8px;")
        w_layout = QVBoxLayout(warn_box)
        w_layout.setContentsMargins(6, 6, 6, 6)
        lbl_warn = QLabel(
            "<b>PLAIN PRIVACY WARNING:</b> Your document text will leave this computer and be transmitted "
            "over the internet to the external cloud AI provider selected below.<br>"
            "This app is 100% offline by default. No data is sent without your explicit confirmation."
        )
        lbl_warn.setWordWrap(True)
        lbl_warn.setStyleSheet(f"font-size: 11px; color: #991b1b; font-family: {FONT_FAMILY_STACK}; line-height: 1.4;")
        w_layout.addWidget(lbl_warn)
        layout.addWidget(warn_box)

        # 2. Transmission Metrics & Provider Info
        info_frame = QFrame()
        info_frame.setStyleSheet("background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px;")
        i_layout = QVBoxLayout(info_frame)
        i_layout.setContentsMargins(8, 8, 8, 8)
        i_layout.setSpacing(5)

        total_pages = len(self.pages_to_send)
        total_chars = sum(len(p.get("translated_text", "") or p.get("text", "")) for p in self.pages_to_send)
        approx_tokens = max(1, total_chars // 4)

        # Provider details
        cfg = get_provider_config(self.provider_name)
        price_val = cfg.get("price_per_million") or cfg.get("cost_per_m_tokens")
        price_per_mil = str(price_val).strip() if price_val not in (None, "") else ""
        cost_str = "Pricing not configured in Settings"
        if price_per_mil:
            try:
                rate = float(price_per_mil)
                est_cost = (approx_tokens / 1_000_000.0) * rate
                cost_str = f"${est_cost:.4f} USD (User-configured estimate based on your ${rate:.2f}/M token figure)"
            except ValueError:
                pass

        lbl_prov = QLabel(f"<b>Provider:</b> {self.provider_name.capitalize()} &nbsp;&nbsp;•&nbsp;&nbsp; <b>Model:</b> {self.model_name}")
        lbl_prov.setStyleSheet(f"font-size: 11.5px; color: #1e293b; font-family: {FONT_FAMILY_STACK};")
        i_layout.addWidget(lbl_prov)

        lbl_metrics = QLabel(
            f"<b>Scope:</b> {total_pages} page(s) &nbsp;&nbsp;•&nbsp;&nbsp; "
            f"<b>Total Characters:</b> {total_chars:,} &nbsp;&nbsp;•&nbsp;&nbsp; "
            f"<b>Approx. Tokens:</b> ~{approx_tokens:,}<br>"
            f"<b>Separate Batch Requests:</b> {total_pages} requests (sent one page at a time)<br>"
            f"<b>Estimated Cost:</b> {cost_str}"
        )
        lbl_metrics.setWordWrap(True)
        lbl_metrics.setStyleSheet(f"font-size: 11px; color: #334155; font-family: {FONT_FAMILY_STACK};")
        i_layout.addWidget(lbl_metrics)
        layout.addWidget(info_frame)

        # 3. Redaction Toggle
        self.chk_redact = QCheckBox("Mask sensitive personal entities (names, numbers, emails, phone numbers) before sending")
        self.chk_redact.setChecked(True)
        self.chk_redact.setStyleSheet(f"font-weight: 600; font-size: 11px; color: #1e293b; font-family: {FONT_FAMILY_STACK};")
        layout.addWidget(self.chk_redact)

        # 4. Scrollable Request Text Preview & Page Selector
        preview_header_layout = QHBoxLayout()
        lbl_prev_title = QLabel("<b>Preview of Data Being Sent:</b>")
        lbl_prev_title.setStyleSheet(f"font-size: 11.5px; color: #1e293b; font-family: {FONT_FAMILY_STACK};")
        preview_header_layout.addWidget(lbl_prev_title)

        preview_header_layout.addStretch()
        preview_header_layout.addWidget(QLabel("Inspect Page:"))
        self.combo_preview_page = QComboBox()
        self.combo_preview_page.setStyleSheet(f"font-size: 11px; font-family: {FONT_FAMILY_STACK}; min-width: 120px;")
        for idx, p in enumerate(self.pages_to_send):
            p_num = p.get("page_number", idx + 1)
            self.combo_preview_page.addItem(f"Page {p_num}", idx)
        self.combo_preview_page.currentIndexChanged.connect(self._on_preview_page_changed)
        preview_header_layout.addWidget(self.combo_preview_page)
        layout.addLayout(preview_header_layout)

        self.txt_preview = QTextEdit()
        self.txt_preview.setReadOnly(True)
        self.txt_preview.setStyleSheet(f"font-family: monospace; font-size: 11px; background-color: #f8fafc; border: 1px solid #cbd5e1;")
        layout.addWidget(self.txt_preview, stretch=1)
        self._on_preview_page_changed(0)

        # 5. Strong Confirmation for All Pages
        self.txt_confirm_pages = None
        if self.is_all_pages and total_pages > 1:
            strong_frame = QFrame()
            strong_frame.setStyleSheet("background-color: #fffbeb; border: 1.5px solid #f59e0b; border-radius: 6px; padding: 8px;")
            s_layout = QVBoxLayout(strong_frame)
            s_layout.setContentsMargins(6, 6, 6, 6)
            s_layout.setSpacing(4)
            lbl_strong = QLabel(
                f"<b>Whole-Book Confirmation Required:</b> To prevent accidental uploading of an entire book, "
                f"please type the total number of pages (<b>{total_pages}</b>) below to enable the Send button:"
            )
            lbl_strong.setWordWrap(True)
            lbl_strong.setStyleSheet(f"font-size: 11px; color: #92400e; font-family: {FONT_FAMILY_STACK};")
            s_layout.addWidget(lbl_strong)

            self.txt_confirm_pages = QLineEdit()
            self.txt_confirm_pages.setPlaceholderText(f"Type {total_pages} here...")
            self.txt_confirm_pages.setStyleSheet(f"font-size: 12px; font-weight: bold; padding: 4px; border: 1px solid #d97706; border-radius: 4px;")
            self.txt_confirm_pages.textChanged.connect(self._check_strong_confirmation)
            s_layout.addWidget(self.txt_confirm_pages)
            layout.addWidget(strong_frame)

        # 6. Action Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.btn_cancel = QPushButton("Cancel (Keep Offline)")
        self.btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(self.btn_cancel)

        self.btn_confirm = QPushButton("Confirm & Begin Online Enhancement")
        self.btn_confirm.setStyleSheet(f"""
            QPushButton {{
                background-color: #7c3aed;
                color: #ffffff;
                font-weight: bold;
                border: none;
                border-radius: 5px;
                padding: 6px 16px;
                font-family: {FONT_FAMILY_STACK};
            }}
            QPushButton:hover {{
                background-color: #6d28d9;
            }}
            QPushButton:disabled {{
                background-color: #cbd5e1;
                color: #94a3b8;
            }}
        """)
        self.btn_confirm.clicked.connect(self._on_confirm_clicked)
        if self.is_all_pages and total_pages > 1:
            self.btn_confirm.setEnabled(False)  # Disabled until user types page count
        btn_layout.addWidget(self.btn_confirm)

        layout.addLayout(btn_layout)

    def _on_preview_page_changed(self, idx: int):
        if 0 <= idx < len(self.pages_to_send):
            p = self.pages_to_send[idx]
            txt = p.get("translated_text", "") or p.get("text", "")
            p_num = p.get("page_number", idx + 1)
            self.txt_preview.setText(f"--- [Page {p_num} Payload] ---\n\n{txt}")

    def _check_strong_confirmation(self, text: str):
        target = str(len(self.pages_to_send))
        self.btn_confirm.setEnabled(text.strip() == target)

    def _on_confirm_clicked(self):
        self.confirmed = True
        self.redaction_enabled = self.chk_redact.isChecked()
        self.accept()


class BookEnhanceDialog(QDialog):
    """
    Central book-wide enhancement panel and page status list.
    Supports offline & online runs, full page list, side-by-side diff review,
    per-page acceptance/undo, bulk operations, and export continuation.
    """

    export_pdf_triggered = Signal()
    export_txt_triggered = Signal()

    _LAST_SCOPE_NAME = "all"  # Session persistence of last chosen scope name

    def __init__(
        self,
        pages_data: List[Dict[str, Any]],
        doc_stem: str = "document",
        source_lang: str = "eng",
        target_lang: str = "hin",
        allow_online_ai: bool = False,
        provider_name: str = "openai",
        model_name: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self.pages_data = [dict(p) for p in pages_data]  # Deep clone
        self.doc_stem = doc_stem or "document"
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.allow_online_ai = allow_online_ai
        self.provider_name = provider_name
        self.model_name = model_name

        self.worker: Optional[BookEnhanceWorkerThread] = None
        self._page_state_map: Dict[int, Dict[str, Any]] = {}
        self._undo_stack: Dict[int, str] = {}  # page_num -> previous_translation
        self._active_selected_page = 1

        self._init_page_states()
        self._init_ui()
        self._check_and_prompt_recovery()

    def _init_page_states(self):
        """Initializes internal tracking map for every page in the book."""
        for idx, p in enumerate(self.pages_data):
            p_num = p.get("page_number", idx + 1)
            t_txt = p.get("translated_text", "")
            s_txt = p.get("cleaned_text") or p.get("text") or ""
            is_blank = p.get("is_blank", False) or not t_txt.strip()

            self._page_state_map[p_num] = {
                "page_number": p_num,
                "status": "Done" if is_blank else "Pending",
                "mode_used": "None (Blank)" if is_blank else "—",
                "quality_hint": "OK" if is_blank else "—",
                "change_percent": 0.0,
                "word_diff_html": "",
                "source_text": s_txt,
                "current_translation": t_txt,
                "enhanced_translation": t_txt if is_blank else "",
                "accepted_translation": "",
                "is_blank": is_blank,
                "flags": [],
            }

    def _init_ui(self):
        self.setWindowTitle(f"✨ Book Enhancement — {self.doc_stem}")
        self.setMinimumSize(920, 640)
        self.resize(1000, 700)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(10)

        # -------------------------------------------------------------
        # 1. Summary Cards Header
        # -------------------------------------------------------------
        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(10)

        self.card_total = self._create_card("Total Pages", str(len(self.pages_data)), "#3b82f6")
        self.card_trans = self._create_card("Translated", "0", "#059669")
        self.card_enhanced = self._create_card("Already Enhanced", "0", "#7c3aed")
        self.card_flagged = self._create_card("Flagged for Review", "0", "#d97706")

        cards_layout.addWidget(self.card_total)
        cards_layout.addWidget(self.card_trans)
        cards_layout.addWidget(self.card_enhanced)
        cards_layout.addWidget(self.card_flagged)
        main_layout.addLayout(cards_layout)

        # -------------------------------------------------------------
        # 2. Controls Panel: Scope and Mode
        # -------------------------------------------------------------
        ctrl_frame = QFrame()
        ctrl_frame.setStyleSheet("background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px;")
        ctrl_layout = QVBoxLayout(ctrl_frame)
        ctrl_layout.setContentsMargins(6, 6, 6, 6)
        ctrl_layout.setSpacing(8)

        # Row 1: Scope & Mode selection
        row1 = QHBoxLayout()
        row1.setSpacing(12)

        row1.addWidget(QLabel("<b>Scope:</b>"))
        self.combo_scope = QComboBox()
        self.combo_scope.addItem("All pages", "all")
        self.combo_scope.addItem("Flagged pages only", "flagged")
        self.combo_scope.addItem("Selected pages", "selected")
        self.combo_scope.addItem("Current page only", "current")
        # Restore last chosen scope name
        idx_scope = self.combo_scope.findData(BookEnhanceDialog._LAST_SCOPE_NAME)
        if idx_scope >= 0:
            self.combo_scope.setCurrentIndex(idx_scope)
        self.combo_scope.currentIndexChanged.connect(self._on_scope_changed)
        row1.addWidget(self.combo_scope)

        self.txt_range = QLineEdit()
        self.txt_range.setPlaceholderText("Ranges: e.g. 1-20, 45, 60-80")
        self.txt_range.setVisible(self.combo_scope.currentData() == "selected")
        self.txt_range.setFixedWidth(200)
        row1.addWidget(self.txt_range)

        row1.addSpacing(16)
        row1.addWidget(QLabel("<b>Mode:</b>"))
        self.radio_offline = QRadioButton("Offline (Local only)")
        self.radio_online = QRadioButton(f"Online AI ({self.provider_name.capitalize()})")
        self.radio_offline.setChecked(True)

        mode_group = QButtonGroup(self)
        mode_group.addButton(self.radio_offline)
        mode_group.addButton(self.radio_online)
        self.radio_offline.toggled.connect(self._on_mode_toggled)

        row1.addWidget(self.radio_offline)
        row1.addWidget(self.radio_online)

        if not self.allow_online_ai:
            self.radio_online.setEnabled(False)
            self.radio_online.setToolTip("Online mode disabled. Enable 'Allow online AI enhancement' in Settings.")

        row1.addStretch()

        # Action Buttons
        self.btn_start = QPushButton("▶ Start Enhancement")
        self.btn_start.setStyleSheet(f"""
            QPushButton {{
                background-color: #2563eb;
                color: #ffffff;
                font-weight: bold;
                border-radius: 5px;
                padding: 6px 16px;
                font-family: {FONT_FAMILY_STACK};
            }}
            QPushButton:hover {{
                background-color: #1d4ed8;
            }}
            QPushButton:disabled {{
                background-color: #cbd5e1;
                color: #94a3b8;
            }}
        """)
        self.btn_start.clicked.connect(self._on_start_clicked)
        row1.addWidget(self.btn_start)

        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._on_pause_clicked)
        row1.addWidget(self.btn_pause)

        self.btn_cancel = QPushButton("⏹ Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        row1.addWidget(self.btn_cancel)

        ctrl_layout.addLayout(row1)

        # Row 2: Strategy / Explanation Line
        self.strategy_frame = QFrame()
        strat_layout = QHBoxLayout(self.strategy_frame)
        strat_layout.setContentsMargins(0, 0, 0, 0)
        strat_layout.setSpacing(8)

        self.lbl_strat_title = QLabel("Strategy:")
        self.combo_strategy = QComboBox()
        for k, v in OfflineEnhancer.OPTIONS.items():
            self.combo_strategy.addItem(v["title"], k)
        self.combo_strategy.setCurrentIndex(2)  # Default to rule-based
        self.combo_strategy.currentIndexChanged.connect(self._on_strategy_changed)
        strat_layout.addWidget(self.lbl_strat_title)
        strat_layout.addWidget(self.combo_strategy)

        self.lbl_explanation = QLabel(OfflineEnhancer.OPTIONS["rule_based"]["description"])
        self.lbl_explanation.setStyleSheet(f"font-size: 11px; color: #475569; font-style: italic; font-family: {FONT_FAMILY_STACK};")
        strat_layout.addWidget(self.lbl_explanation, stretch=1)

        self.btn_open_settings = QPushButton("⚙️ Settings")
        self.btn_open_settings.clicked.connect(self._open_settings_dialog)
        self.btn_open_settings.setVisible(False)
        strat_layout.addWidget(self.btn_open_settings)

        ctrl_layout.addWidget(self.strategy_frame)
        main_layout.addWidget(ctrl_frame)

        # -------------------------------------------------------------
        # 3. Progress Container
        # -------------------------------------------------------------
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(14)
        main_layout.addWidget(self.progress_bar)

        self.lbl_progress_status = QLabel("Ready • Select scope and mode to enhance pages.")
        self.lbl_progress_status.setStyleSheet(f"font-size: 11px; color: #334155; font-family: {FONT_FAMILY_STACK};")
        main_layout.addWidget(self.lbl_progress_status)

        # -------------------------------------------------------------
        # 4. Central Splitter: Page Table (Top) & Diff Viewer (Bottom)
        # -------------------------------------------------------------
        splitter = QSplitter(Qt.Vertical)

        # Top Section: Search, Filters, and Page-by-Page Table
        top_widget = QWidget()
        top_layout = QVBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(6)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("<b>Filter Pages:</b>"))
        self.txt_search_page = QLineEdit()
        self.txt_search_page.setPlaceholderText("🔍 Find page # (e.g. 5)...")
        self.txt_search_page.setFixedWidth(160)
        self.txt_search_page.textChanged.connect(self._apply_table_filters)
        filter_row.addWidget(self.txt_search_page)

        self.combo_filter_status = QComboBox()
        self.combo_filter_status.addItem("All Statuses", "all")
        self.combo_filter_status.addItem("Pending", "Pending")
        self.combo_filter_status.addItem("Running", "Running")
        self.combo_filter_status.addItem("Done", "Done")
        self.combo_filter_status.addItem("Review suggested", "Review suggested")
        self.combo_filter_status.addItem("Failed", "Failed")
        self.combo_filter_status.addItem("Accepted", "Accepted")
        self.combo_filter_status.addItem("Rejected", "Rejected")
        self.combo_filter_status.currentIndexChanged.connect(self._apply_table_filters)
        filter_row.addWidget(self.combo_filter_status)

        filter_row.addStretch()

        # Bulk Actions
        lbl_bulk = QLabel("<b>Bulk:</b>")
        filter_row.addWidget(lbl_bulk)

        self.btn_accept_all = QPushButton("✓ Accept All Clean")
        self.btn_accept_all.setToolTip("Accept all enhanced pages that passed safety checks (skips flagged pages).")
        self.btn_accept_all.clicked.connect(self._bulk_accept_clean)
        filter_row.addWidget(self.btn_accept_all)

        self.btn_accept_small = QPushButton("✓ Accept Small (≤15%)")
        self.btn_accept_small.setToolTip("Accept clean pages with minor adjustments (<=15% word change).")
        self.btn_accept_small.clicked.connect(self._bulk_accept_small)
        filter_row.addWidget(self.btn_accept_small)

        self.btn_reject_all = QPushButton("✗ Reject All")
        self.btn_reject_all.clicked.connect(self._bulk_reject_all)
        filter_row.addWidget(self.btn_reject_all)

        self.btn_rerun_failed = QPushButton("🔄 Re-run Failed")
        self.btn_rerun_failed.clicked.connect(self._bulk_rerun_failed)
        filter_row.addWidget(self.btn_rerun_failed)

        top_layout.addLayout(filter_row)

        # Full Page Table
        self.table = QTableWidget()
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels([
            "Select", "Page", "Status", "Mode", "Quality", "Change", "Issues / Flags", "Action"
        ])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_table_row_selected)
        top_layout.addWidget(self.table)
        splitter.addWidget(top_widget)

        # Bottom Section: Side-by-Side Review & Action Pane
        bot_widget = QWidget()
        bot_layout = QVBoxLayout(bot_widget)
        bot_layout.setContentsMargins(0, 0, 0, 0)
        bot_layout.setSpacing(6)

        # Review Header & Page Action Buttons
        bot_header_layout = QHBoxLayout()
        self.lbl_review_title = QLabel("<b>Side-by-Side Inspection (Page 1)</b>")
        self.lbl_review_title.setStyleSheet(f"font-size: 12px; color: #1e293b; font-family: {FONT_FAMILY_STACK};")
        bot_header_layout.addWidget(self.lbl_review_title)
        bot_header_layout.addStretch()

        self.btn_page_accept = QPushButton("✓ Accept")
        self.btn_page_accept.setStyleSheet("background-color: #059669; color: white; font-weight: bold; border-radius: 4px; padding: 3px 10px;")
        self.btn_page_accept.clicked.connect(self._on_page_accept_clicked)
        bot_header_layout.addWidget(self.btn_page_accept)

        self.btn_page_reject = QPushButton("✗ Reject")
        self.btn_page_reject.setStyleSheet("background-color: #ef4444; color: white; font-weight: bold; border-radius: 4px; padding: 3px 10px;")
        self.btn_page_reject.clicked.connect(self._on_page_reject_clicked)
        bot_header_layout.addWidget(self.btn_page_reject)

        self.btn_page_edit = QPushButton("✏️ Edit by Hand")
        self.btn_page_edit.clicked.connect(self._on_page_edit_clicked)
        bot_header_layout.addWidget(self.btn_page_edit)

        self.btn_page_undo = QPushButton("↩ Undo Accept")
        self.btn_page_undo.setEnabled(False)
        self.btn_page_undo.clicked.connect(self._on_page_undo_clicked)
        bot_header_layout.addWidget(self.btn_page_undo)

        self.btn_page_rerun = QPushButton("🔄 Re-run This Page")
        self.btn_page_rerun.clicked.connect(self._on_page_rerun_clicked)
        bot_header_layout.addWidget(self.btn_page_rerun)

        bot_layout.addLayout(bot_header_layout)

        # 3 Panels Side-by-Side: Original | Current | Enhanced Diff
        panes_layout = QHBoxLayout()
        panes_layout.setSpacing(8)

        # 1. Original
        p1_box = QVBoxLayout()
        p1_box.addWidget(QLabel("<b>1. Original Text (Source):</b>"))
        self.txt_source_view = QTextEdit()
        self.txt_source_view.setReadOnly(True)
        self.txt_source_view.setStyleSheet("background-color: #f1f5f9; border: 1px solid #cbd5e1;")
        p1_box.addWidget(self.txt_source_view)
        panes_layout.addLayout(p1_box, stretch=1)

        # 2. Current Translation
        p2_box = QVBoxLayout()
        p2_box.addWidget(QLabel("<b>2. Current Translation:</b>"))
        self.txt_current_view = QTextEdit()
        self.txt_current_view.setReadOnly(True)
        self.txt_current_view.setStyleSheet("background-color: #f8fafc; border: 1px solid #cbd5e1;")
        p2_box.addWidget(self.txt_current_view)
        panes_layout.addLayout(p2_box, stretch=1)

        # 3. Enhanced (Diff / Editable)
        p3_box = QVBoxLayout()
        p3_box.addWidget(QLabel("<b>3. Enhanced Translation (Changes Highlighted):</b>"))
        self.txt_enhanced_view = QTextEdit()
        self.txt_enhanced_view.setStyleSheet("background-color: #ffffff; border: 1px solid #3b82f6;")
        p3_box.addWidget(self.txt_enhanced_view)
        panes_layout.addLayout(p3_box, stretch=1)

        bot_layout.addLayout(panes_layout)
        splitter.addWidget(bot_widget)
        splitter.setSizes([320, 240])
        main_layout.addWidget(splitter, stretch=1)

        # -------------------------------------------------------------
        # 5. Bottom Navigation Bar: Total Stats & Export Actions
        # -------------------------------------------------------------
        bot_bar = QHBoxLayout()
        self.lbl_stats_summary = QLabel("Enhanced: 0 • Accepted: 0 • Rejected: 0 • Failed: 0 • Skipped: 0")
        self.lbl_stats_summary.setStyleSheet(f"font-size: 11px; font-weight: 600; color: #1e293b; font-family: {FONT_FAMILY_STACK};")
        bot_bar.addWidget(self.lbl_stats_summary)

        bot_bar.addStretch()

        self.btn_export_pdf = QPushButton("📕 Proceed to Export PDF")
        self.btn_export_pdf.setStyleSheet("background-color: #dc2626; color: white; font-weight: bold; border-radius: 5px; padding: 6px 14px;")
        self.btn_export_pdf.clicked.connect(self._on_proceed_export_pdf)
        bot_bar.addWidget(self.btn_export_pdf)

        self.btn_export_txt = QPushButton("📄 Proceed to Export TXT")
        self.btn_export_txt.setStyleSheet("background-color: #059669; color: white; font-weight: bold; border-radius: 5px; padding: 6px 14px;")
        self.btn_export_txt.clicked.connect(self._on_proceed_export_txt)
        bot_bar.addWidget(self.btn_export_txt)

        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        bot_bar.addWidget(self.btn_close)

        main_layout.addLayout(bot_bar)

        # Populate table and initial stats
        self._populate_table()
        self._update_all_stats()

    def _create_card(self, title: str, val: str, color: str) -> QFrame:
        card = QFrame()
        card.setStyleSheet(f"""
            QFrame {{
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-top: 3px solid {color};
                border-radius: 6px;
                padding: 6px 10px;
            }}
        """)
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(4, 4, 4, 4)
        c_layout.setSpacing(2)

        lbl_t = QLabel(title)
        lbl_t.setStyleSheet(f"font-size: 10px; color: #64748b; font-weight: 600; font-family: {FONT_FAMILY_STACK};")
        lbl_v = QLabel(val)
        lbl_v.setStyleSheet(f"font-size: 16px; font-weight: bold; color: #0f172a; font-family: {FONT_FAMILY_STACK};")
        lbl_v.setObjectName("val")

        c_layout.addWidget(lbl_t)
        c_layout.addWidget(lbl_v)
        return card

    def _populate_table(self):
        """Populates rows for every page in the book."""
        self.table.setRowCount(len(self._page_state_map))
        for row, (p_num, data) in enumerate(sorted(self._page_state_map.items())):
            # 0. Checkbox
            chk_item = QTableWidgetItem()
            chk_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk_item.setCheckState(Qt.Unchecked)
            self.table.setItem(row, 0, chk_item)

            # 1. Page
            p_item = QTableWidgetItem(f"Page {p_num}")
            p_item.setTextAlignment(Qt.AlignCenter)
            p_item.setData(Qt.UserRole, p_num)
            self.table.setItem(row, 1, p_item)

            # 2. Status
            s_item = QTableWidgetItem(data["status"])
            s_item.setTextAlignment(Qt.AlignCenter)
            self._style_status_item(s_item, data["status"])
            self.table.setItem(row, 2, s_item)

            # 3. Mode
            m_item = QTableWidgetItem(data["mode_used"])
            self.table.setItem(row, 3, m_item)

            # 4. Quality Hint
            q_item = QTableWidgetItem(data["quality_hint"])
            q_item.setTextAlignment(Qt.AlignCenter)
            self._style_quality_item(q_item, data["quality_hint"])
            self.table.setItem(row, 4, q_item)

            # 5. Change %
            pct = data["change_percent"]
            pct_str = f"{pct:.1f}%" if pct > 0 else "0%"
            c_item = QTableWidgetItem(pct_str)
            c_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 5, c_item)

            # 6. Issues / Flags
            flags_str = "; ".join(data["flags"]) if data["flags"] else "None"
            f_item = QTableWidgetItem(flags_str)
            if data["flags"]:
                f_item.setForeground(QColor("#b45309"))
            self.table.setItem(row, 6, f_item)

            # 7. Action
            act_str = "Accepted" if data.get("accepted") else ("Review" if data["status"] == "Done" else "—")
            a_item = QTableWidgetItem(act_str)
            a_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 7, a_item)

        if self.table.rowCount() > 0:
            self.table.selectRow(0)

    def _style_status_item(self, item: QTableWidgetItem, status: str):
        colors = {
            "Pending": ("#f1f5f9", "#475569"),
            "Running": ("#dbeafe", "#1e40af"),
            "Done": ("#dcfce7", "#166534"),
            "Accepted": ("#bbf7d0", "#14532d"),
            "Rejected": ("#fee2e2", "#991b1b"),
            "Failed": ("#fecaca", "#b91c1c"),
            "Skipped": ("#f3f4f6", "#6b7280"),
        }
        bg, fg = colors.get(status, ("#ffffff", "#000000"))
        item.setBackground(QColor(bg))
        item.setForeground(QColor(fg))

    def _style_quality_item(self, item: QTableWidgetItem, hint: str):
        if hint == "OK":
            item.setForeground(QColor("#166534"))
        elif hint == "Review suggested":
            item.setForeground(QColor("#b45309"))
        elif hint == "Failed check":
            item.setForeground(QColor("#dc2626"))

    def _apply_table_filters(self):
        """Filters table by page search term and status combo."""
        search_txt = self.txt_search_page.text().strip().lower()
        stat_filter = self.combo_filter_status.currentData()

        for row in range(self.table.rowCount()):
            p_item = self.table.item(row, 1)
            s_item = self.table.item(row, 2)
            q_item = self.table.item(row, 4)

            p_val = p_item.text().lower() if p_item else ""
            s_val = s_item.text() if s_item else ""
            q_val = q_item.text() if q_item else ""

            match_search = not search_txt or (search_txt in p_val or search_txt in p_val.replace("page", "").strip())
            match_status = True
            if stat_filter != "all":
                if stat_filter in ("Review suggested", "Failed check"):
                    match_status = (q_val == stat_filter)
                else:
                    match_status = (s_val == stat_filter)

            self.table.setRowHidden(row, not (match_search and match_status))

    def _on_table_row_selected(self):
        """Updates the side-by-side inspection viewer for the highlighted page."""
        selected_rows = self.table.selectedItems()
        if not selected_rows:
            return

        row = self.table.currentRow()
        p_item = self.table.item(row, 1)
        if not p_item:
            return

        p_num = p_item.data(Qt.UserRole)
        self._active_selected_page = p_num
        data = self._page_state_map.get(p_num, {})

        self.lbl_review_title.setText(f"<b>Side-by-Side Inspection (Page {p_num})</b>")
        self.txt_source_view.setPlainText(data.get("source_text", ""))
        self.txt_current_view.setPlainText(data.get("current_translation", ""))

        # If diff HTML is available, display it; otherwise show enhanced or current text
        if data.get("word_diff_html"):
            self.txt_enhanced_view.setHtml(data["word_diff_html"])
        elif data.get("enhanced_translation"):
            self.txt_enhanced_view.setPlainText(data["enhanced_translation"])
        else:
            self.txt_enhanced_view.setPlainText(data.get("current_translation", ""))

        self.btn_page_undo.setEnabled(p_num in self._undo_stack)
        is_enhanced = bool(data.get("enhanced_translation")) and data["status"] in ("Done", "Accepted", "Rejected")
        self.btn_page_accept.setEnabled(is_enhanced)
        self.btn_page_reject.setEnabled(is_enhanced)
        self.btn_page_edit.setEnabled(is_enhanced)

    def _update_all_stats(self):
        """Refreshes summary statistics cards and bottom stats line."""
        total = len(self._page_state_map)
        trans = sum(1 for d in self._page_state_map.values() if d.get("current_translation", "").strip() or d.get("is_blank"))
        enhanced = sum(1 for d in self._page_state_map.values() if d.get("status") in ("Done", "Accepted", "Rejected") and not d.get("is_blank"))
        flagged = sum(1 for d in self._page_state_map.values() if d.get("quality_hint") in ("Review suggested", "Failed check"))
        accepted = sum(1 for d in self._page_state_map.values() if d.get("status") == "Accepted")
        rejected = sum(1 for d in self._page_state_map.values() if d.get("status") == "Rejected")
        failed = sum(1 for d in self._page_state_map.values() if d.get("status") == "Failed")
        skipped = sum(1 for d in self._page_state_map.values() if d.get("is_blank"))

        self.card_total.findChild(QLabel, "val").setText(str(total))
        self.card_trans.findChild(QLabel, "val").setText(str(trans))
        self.card_enhanced.findChild(QLabel, "val").setText(str(enhanced))
        self.card_flagged.findChild(QLabel, "val").setText(str(flagged))

        self.lbl_stats_summary.setText(
            f"Enhanced: {enhanced} • Accepted: {accepted} • Rejected: {rejected} • Failed: {failed} • Blank/Skipped: {skipped}"
        )

    def _on_scope_changed(self):
        scope_data = self.combo_scope.currentData()
        BookEnhanceDialog._LAST_SCOPE_NAME = scope_data
        self.txt_range.setVisible(scope_data == "selected")

    def _on_mode_toggled(self):
        is_offline = self.radio_offline.isChecked()
        self.lbl_strat_title.setVisible(is_offline)
        self.combo_strategy.setVisible(is_offline)
        self.btn_open_settings.setVisible(not is_offline)

        if is_offline:
            strat = self.combo_strategy.currentData()
            self.lbl_explanation.setText(OfflineEnhancer.OPTIONS.get(strat, {}).get("description", ""))
        else:
            self.lbl_explanation.setText(f"Uses {self.provider_name.capitalize()} ({self.model_name}) with strict consent & token limits.")

    def _on_strategy_changed(self):
        strat = self.combo_strategy.currentData()
        self.lbl_explanation.setText(OfflineEnhancer.OPTIONS.get(strat, {}).get("description", ""))

    def _open_settings_dialog(self):
        from ui.settings_dialog import SettingsDialog
        dlg = SettingsDialog(parent=self)
        if dlg.exec():
            # Refresh provider config
            cfg = get_provider_config(self.provider_name)
            self.model_name = cfg.get("model_name", self.model_name)
            self._on_mode_toggled()

    # --------------------------------------------------------------------------
    # Job Execution
    # --------------------------------------------------------------------------
    def _on_start_clicked(self):
        mode = "offline" if self.radio_offline.isChecked() else "online"
        scope = self.combo_scope.currentData()
        strategy = self.combo_strategy.currentData() if mode == "offline" else "online"

        # Resolve target pages
        target_pages: List[int] = []
        if scope == "selected":
            range_txt = self.txt_range.text().strip()
            if range_txt:
                target_pages = parse_page_ranges(range_txt, len(self.pages_data))
            else:
                # Collect ticked rows in table
                for row in range(self.table.rowCount()):
                    chk_item = self.table.item(row, 0)
                    if chk_item and chk_item.checkState() == Qt.Checked:
                        p_item = self.table.item(row, 1)
                        target_pages.append(p_item.data(Qt.UserRole))
            if not target_pages:
                QMessageBox.warning(self, "No Pages Selected", "Please enter a page range (e.g. 1-20, 45) or check rows in the table.")
                return
        elif scope == "current":
            target_pages = [self._active_selected_page]

        # Online Mode Mandatory Consent Dialog
        redaction_enabled = False
        if mode == "online":
            # Prepare pages for preview dialog
            target_slice = []
            for p_num, d in self._page_state_map.items():
                if scope == "all" or (scope == "selected" and p_num in target_pages) or (scope == "current" and p_num == self._active_selected_page):
                    target_slice.append({
                        "page_number": p_num,
                        "text": d.get("source_text", ""),
                        "translated_text": d.get("current_translation", ""),
                    })

            confirm_dlg = BookEnhanceConfirmDialog(
                pages_to_send=target_slice,
                provider_name=self.provider_name,
                model_name=self.model_name,
                is_all_pages=(scope == "all"),
                parent=self,
            )
            if not confirm_dlg.exec() or not confirm_dlg.confirmed:
                return
            redaction_enabled = confirm_dlg.redaction_enabled

        # Update UI Controls
        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("⏸ Pause")
        self.btn_cancel.setEnabled(True)
        self.progress_bar.setValue(0)

        # Prepare worker pages_data
        worker_pages = []
        for p_num, d in self._page_state_map.items():
            worker_pages.append({
                "page_number": p_num,
                "text": d.get("source_text", ""),
                "cleaned_text": d.get("source_text", ""),
                "translated_text": d.get("current_translation", ""),
                "status": d.get("status", ""),
                "quality_hint": d.get("quality_hint", ""),
                "is_blank": d.get("is_blank", False),
            })

        self.worker = BookEnhanceWorkerThread(
            pages_data=worker_pages,
            mode=mode,
            scope=scope,
            strategy=strategy,
            target_pages=target_pages,
            provider_name=self.provider_name,
            model_name=self.model_name,
            doc_stem=self.doc_stem,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            redaction_enabled=redaction_enabled,
            allow_online_ai=self.allow_online_ai,
            parent=self,
        )

        self.worker.page_started.connect(self._on_worker_page_started)
        self.worker.page_completed.connect(self._on_worker_page_completed)
        self.worker.progress_updated.connect(self._on_worker_progress_updated)
        self.worker.status_message.connect(self._on_worker_status_message)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.cancelled.connect(self._on_worker_cancelled)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _on_pause_clicked(self):
        if not self.worker:
            return
        if self.worker.is_paused():
            self.worker.resume()
            self.btn_pause.setText("⏸ Pause")
        else:
            self.worker.pause()
            self.btn_pause.setText("▶ Resume")

    def _on_cancel_clicked(self):
        if self.worker:
            self.worker.cancel()
            self.btn_pause.setEnabled(False)
            self.btn_cancel.setEnabled(False)

    def _on_worker_page_started(self, page_num: int, total_pages: int):
        self._update_table_row_status(page_num, "Running")

    def _on_worker_page_completed(self, page_res: dict):
        p_num = page_res["page_number"]
        if p_num in self._page_state_map:
            self._page_state_map[p_num].update(page_res)
        self._update_table_row_full(p_num)
        self._update_all_stats()
        if self._active_selected_page == p_num:
            self._on_table_row_selected()

    def _on_worker_progress_updated(self, completed: int, total: int, elapsed_sec: float, eta_sec: float):
        pct = int((completed / max(1, total)) * 100)
        self.progress_bar.setValue(pct)
        eta_str = f"{int(eta_sec)}s" if eta_sec < 60 else f"{int(eta_sec // 60)}m {int(eta_sec % 60)}s"
        elap_str = f"{int(elapsed_sec)}s" if elapsed_sec < 60 else f"{int(elapsed_sec // 60)}m {int(elapsed_sec % 60)}s"
        self.lbl_progress_status.setText(
            f"Pages completed: {completed} of {total} • Elapsed: {elap_str} • ETA: {eta_str}"
        )

    def _on_worker_status_message(self, msg: str):
        self.lbl_progress_status.setText(msg)

    def _on_worker_finished(self, summary: dict):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        self.progress_bar.setValue(100)
        comp = summary.get("completed_count", 0)
        self.lbl_progress_status.setText(f"✓ Enhancement run complete! Processed {comp} page(s).")
        self._update_all_stats()

    def _on_worker_cancelled(self, summary: dict):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        comp = summary.get("completed_count", 0)
        self.lbl_progress_status.setText(f"⚠️ Enhancement cancelled by user. Preserved {comp} completed page(s).")
        self._update_all_stats()

    def _on_worker_error(self, err_msg: str):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        self.lbl_progress_status.setText(f"❌ Error: {err_msg}")
        QMessageBox.critical(self, "Enhancement Error", err_msg)

    # --------------------------------------------------------------------------
    # Table Sync Helpers
    # --------------------------------------------------------------------------
    def _find_row_by_page(self, page_num: int) -> int:
        for r in range(self.table.rowCount()):
            p_item = self.table.item(r, 1)
            if p_item and p_item.data(Qt.UserRole) == page_num:
                return r
        return -1

    def _update_table_row_status(self, page_num: int, status: str):
        row = self._find_row_by_page(page_num)
        if row >= 0:
            s_item = self.table.item(row, 2)
            if s_item:
                s_item.setText(status)
                self._style_status_item(s_item, status)

    def _update_table_row_full(self, page_num: int):
        row = self._find_row_by_page(page_num)
        if row < 0:
            return
        d = self._page_state_map.get(page_num, {})

        # Status
        s_item = self.table.item(row, 2)
        if s_item:
            s_item.setText(d.get("status", "—"))
            self._style_status_item(s_item, d.get("status", "—"))

        # Mode
        m_item = self.table.item(row, 3)
        if m_item:
            m_item.setText(d.get("mode_used", "—"))

        # Quality
        q_item = self.table.item(row, 4)
        if q_item:
            q_item.setText(d.get("quality_hint", "—"))
            self._style_quality_item(q_item, d.get("quality_hint", "—"))

        # Change %
        c_item = self.table.item(row, 5)
        if c_item:
            pct = d.get("change_percent", 0.0)
            c_item.setText(f"{pct:.1f}%" if pct > 0 else "0%")

        # Flags
        f_item = self.table.item(row, 6)
        if f_item:
            flags_str = "; ".join(d.get("flags", [])) if d.get("flags") else "None"
            f_item.setText(flags_str)
            f_item.setForeground(QColor("#b45309" if d.get("flags") else "#000000"))

        # Action
        a_item = self.table.item(row, 7)
        if a_item:
            a_item.setText("Accepted" if d.get("accepted") else ("Review" if d.get("status") == "Done" else "—"))

    # --------------------------------------------------------------------------
    # Per-Page Accept, Reject, Edit, Undo Actions
    # --------------------------------------------------------------------------
    def _on_page_accept_clicked(self):
        p_num = self._active_selected_page
        d = self._page_state_map.get(p_num)
        if not d:
            return

        # Save previous translation for Undo
        self._undo_stack[p_num] = d.get("current_translation", "")

        # Text in editor (in case user edited) becomes accepted
        accepted_text = self.txt_enhanced_view.toPlainText().strip()
        d["enhanced_translation"] = accepted_text
        d["accepted_translation"] = accepted_text
        d["current_translation"] = accepted_text
        d["status"] = "Accepted"
        d["accepted"] = True

        self._update_table_row_full(p_num)
        self._update_all_stats()
        self._on_table_row_selected()

    def _on_page_reject_clicked(self):
        p_num = self._active_selected_page
        d = self._page_state_map.get(p_num)
        if not d:
            return

        d["status"] = "Rejected"
        d["accepted"] = False
        d["accepted_translation"] = ""
        self._update_table_row_full(p_num)
        self._update_all_stats()
        self._on_table_row_selected()

    def _on_page_edit_clicked(self):
        self.txt_enhanced_view.setFocus()
        self.lbl_progress_status.setText(f"Editing Page {self._active_selected_page} by hand. Click 'Accept' when done.")

    def _on_page_undo_clicked(self):
        p_num = self._active_selected_page
        if p_num not in self._undo_stack:
            return

        prev_text = self._undo_stack.pop(p_num)
        d = self._page_state_map.get(p_num)
        if d:
            d["current_translation"] = prev_text
            d["status"] = "Done"
            d["accepted"] = False
            d["accepted_translation"] = ""

        self._update_table_row_full(p_num)
        self._update_all_stats()
        self._on_table_row_selected()

    def _on_page_rerun_clicked(self):
        self.combo_scope.setCurrentIndex(self.combo_scope.findData("current"))
        self._on_start_clicked()

    # --------------------------------------------------------------------------
    # Bulk Actions
    # --------------------------------------------------------------------------
    def _bulk_accept_clean(self):
        """Accepts all enhanced pages that passed safety checks (skipping flagged pages)."""
        count = 0
        for p_num, d in self._page_state_map.items():
            if d.get("status") == "Done" and d.get("quality_hint") == "OK" and not d.get("is_blank"):
                self._undo_stack[p_num] = d.get("current_translation", "")
                enh_text = d.get("enhanced_translation", "")
                d["current_translation"] = enh_text
                d["accepted_translation"] = enh_text
                d["status"] = "Accepted"
                d["accepted"] = True
                self._update_table_row_full(p_num)
                count += 1
        self._update_all_stats()
        self.lbl_progress_status.setText(f"✓ Accepted {count} clean enhanced page(s). Flagged pages were left for manual review.")

    def _bulk_accept_small(self):
        """Accepts clean enhanced pages where word change <= 15%."""
        count = 0
        for p_num, d in self._page_state_map.items():
            if d.get("status") == "Done" and d.get("quality_hint") == "OK" and d.get("change_percent", 0.0) <= 15.0 and not d.get("is_blank"):
                self._undo_stack[p_num] = d.get("current_translation", "")
                enh_text = d.get("enhanced_translation", "")
                d["current_translation"] = enh_text
                d["accepted_translation"] = enh_text
                d["status"] = "Accepted"
                d["accepted"] = True
                self._update_table_row_full(p_num)
                count += 1
        self._update_all_stats()
        self.lbl_progress_status.setText(f"✓ Accepted {count} page(s) with small changes (≤15%).")

    def _bulk_reject_all(self):
        count = 0
        for p_num, d in self._page_state_map.items():
            if d.get("status") in ("Done", "Accepted") and not d.get("is_blank"):
                d["status"] = "Rejected"
                d["accepted"] = False
                d["accepted_translation"] = ""
                self._update_table_row_full(p_num)
                count += 1
        self._update_all_stats()
        self.lbl_progress_status.setText(f"Rejected {count} enhanced page(s).")

    def _bulk_rerun_failed(self):
        failed_pages = [p for p, d in self._page_state_map.items() if d.get("status") == "Failed"]
        if not failed_pages:
            QMessageBox.information(self, "No Failed Pages", "There are no Failed pages to re-run.")
            return

        self.combo_scope.setCurrentIndex(self.combo_scope.findData("selected"))
        self.txt_range.setText(", ".join(str(p) for p in failed_pages))
        self._on_start_clicked()

    # --------------------------------------------------------------------------
    # Crash / Restart Recovery
    # --------------------------------------------------------------------------
    def _check_and_prompt_recovery(self):
        """Checks if a valid recovery file exists from a previous unfinished session."""
        from services.storage_manager import sanitize_stem, resolve_within
        try:
            safe_stem = sanitize_stem(self.doc_stem)
            rec_file = resolve_within(EXPORTS_DIR, f"{safe_stem}_enhance_recovery.json")
        except Exception:
            return
        if not rec_file.is_file():
            return

        try:
            import json
            with open(rec_file, "r", encoding="utf-8") as f:
                rec_data = json.load(f)

            saved_pages = rec_data.get("pages", {})
            if not saved_pages:
                return

            last_time = time.strftime("%Y-%m-%d %H:%M", time.localtime(rec_data.get("last_updated", time.time())))
            reply = QMessageBox.question(
                self,
                "Resume Enhancement Session",
                f"Found an unfinished enhancement session for '{self.doc_stem}' from {last_time} "
                f"({len(saved_pages)} pages recorded).\n\nWould you like to resume this session?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply == QMessageBox.Yes:
                for p_str, p_info in saved_pages.items():
                    p_num = int(p_str)
                    if p_num in self._page_state_map:
                        self._page_state_map[p_num].update(p_info)
                        self._update_table_row_full(p_num)
                self._update_all_stats()
                self.lbl_progress_status.setText("✓ Restored previous enhancement session.")
        except Exception:
            pass

    # --------------------------------------------------------------------------
    # Export Navigation & Verification
    # --------------------------------------------------------------------------
    def get_accepted_enhanced_pages(self) -> Dict[int, str]:
        """Returns map of {page_number: accepted_text} for export integration."""
        res = {}
        for p_num, d in self._page_state_map.items():
            if d.get("accepted") and d.get("accepted_translation"):
                res[p_num] = d["accepted_translation"]
        return res

    def get_incomplete_pages(self) -> List[int]:
        """Returns list of non-blank page numbers still Pending, Running, or Failed."""
        incomplete = []
        for p_num, d in self._page_state_map.items():
            if not d.get("is_blank") and d.get("status") in ("Pending", "Running", "Failed"):
                incomplete.append(p_num)
        return sorted(incomplete)

    def _check_export_readiness(self) -> bool:
        """Warns user if pages remain Pending, Running, or Failed before exporting."""
        incomplete = self.get_incomplete_pages()
        if incomplete:
            inc_str = ", ".join(str(p) for p in incomplete[:15])
            if len(incomplete) > 15:
                inc_str += f" ... (+{len(incomplete)-15} more)"
            reply = QMessageBox.warning(
                self,
                "Incomplete Enhancement",
                f"Enhancement is incomplete. The following page(s) have not been enhanced or failed:\n\n"
                f"Pages: {inc_str}\n\n"
                f"Do you want to proceed with export anyway (keeping current translations on unenhanced pages)?",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Yes,
            )
            return reply == QMessageBox.Yes
        return True

    def _on_proceed_export_pdf(self):
        if self._check_export_readiness():
            self.export_pdf_triggered.emit()
            self.accept()

    def _on_proceed_export_txt(self):
        if self._check_export_readiness():
            self.export_txt_triggered.emit()
            self.accept()
