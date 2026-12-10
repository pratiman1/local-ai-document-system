"""
nyayaflow/__init__.py
---------------------
NyayaFlow AI — Modular Indian Judiciary Legal Case Handling, Local Statutory Library,
Hybrid Case-History RAG (SQLite WAL + PostgreSQL pgvector), Judgment Predictor,
Court-Ready Document Production Platform, and Solo Advocate Daily-Driver Modules.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

__all__ = [
    "models",
    "rbac",
    "legal_library",
    "statutes",
    "db",
    "state_machine",
    "case_rag",
    "bridge",
    "evidence_master",
    "predictor",
    "intelligence",
    "drafter",
    "exporter",
    "seed_demo",
    # Module 8 — Solo Advocate Daily-Driver & Guided Modular Suite
    "advocate_db",
    "courtroom_center",
    "efiling_preflight",
    "mobile_clerk",
    "vernacular_annexure",
    "statutory_watchdogs",
    "legal_billing",
    "notices_portal_playbook",
    "advocate_ui",
    "module_guard",
    "stage_blueprint",
    "ingestion_contract",
    "case_library",
    "guided_ui",
]
