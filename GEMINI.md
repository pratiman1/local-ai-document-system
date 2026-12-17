---
description: Strict Bug-Fix, Wiring-Alignment & Zero-New-Feature Protocol for Klingua AI (Local_AI_Document_System)
---

# Strict Bug-Fix, Wiring-Alignment & Zero-New-Feature Protocol

Whenever the user reports a bug, broken button, wrong redirect, stale state, or cross-tab inconsistency, enforce these rules strictly:

## 1. Non-Negotiable Rules (Feature Freeze)
1. **ZERO NEW FEATURES:** Do NOT propose new modules, new tabs, new dashboards, new UI components, parallel pipelines, or Phase 2/3 roadmaps during a bug fix.
2. **FIX EXISTING WIRING FIRST:** Repair the existing button, route, handler, API endpoint, and data path. Never create a duplicate endpoint, workaround button, or replacement screen to bypass broken code.
3. **SMALLEST SURGICAL DIFF:** Prefer fixing 5–30 lines inside the exact broken file(s) over rewriting working files.
4. **NO DEPLOY-AND-HOPE:** Do not mark a fix ready until automated tests AND an end-to-end trace of every click/redirect/persistence path pass against actual running code.
5. **ONE ROOT CAUSE AT A TIME:** List unrelated tech debt under an optional **"Out of Scope — Do Not Touch"** note (max 3 bullets) and exclude it from the fix plan.

## 2. Mandatory Phase 1 Analysis (Do NOT Edit Code Yet)
Before modifying any file, inspect the repository and present evidence directly from the files (exact `file:line`, function names — zero guessing):
1. **Complete Existing Wiring Trace:**
   - UI Trigger (`file:line`, component, label/key)
   - Frontend Handler & Guards (disabled conditions, loading state, flag silent `except`/`catch`)
   - Client Router / Navigation Target (URL/tab/step + param match check)
   - Backend Call / Request & Response Keys (flag key-name mismatches)
   - Backend Handler, DB Query/Write & Disk/Spaces Path
   - UI State Refresh & Post-F5 Return State
2. **Cross-Screen Alignment & Blast-Radius Table:**
   - Every other screen/tab/button sharing the same route, state key, or DB table, with Risk (`None`/`Low`/`High`) and how existing behavior stays identical.
3. **Root-Cause Proof & Surgical Fix Plan:**
   - Exact single broken link + any conflicting duplicate code left behind from earlier fixes.
4. **Self-Audit Gate (Must Pass Before Showing Plan):**
   - Added any new feature, screen, tab, or button? `NO`
   - Added any parallel API route or duplicate pipeline? `NO`
   - Every affected button/redirect matches an existing route and real backend key? `YES`
5. **Pre-Deploy & Post-Deploy Verification Checklist:**
   - Reproducing unit/integration test (fails before fix, passes after fix).
   - Full click-through + F5 reload trace across affected and adjacent screens.
   - Exact Git rollback checkpoint command before updating DigitalOcean.

STOP after presenting the Phase 1 plan and wait for explicit user approval before modifying any code.

## 3. Repository Hard Invariants
- Never modify `main.py` or `ui/*` during web/backend tasks; keep `web_app.py`, `web/`, `services/`, `exporters/`, `translation/`, and `ocr/` 100% free of `PySide6` and `ui/` imports.
- Always run `tests/test_no_undefined_names_ast.py` (0 undefined names, 0 hard `code_self_audit` violations) alongside targeted tests before declaring any fix complete.
