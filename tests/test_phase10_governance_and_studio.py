"""
Phase 10 Tests:
1. Headless imports with PySide6 blocked and zero `ui/` imports.
2. Strict SQLite RBAC (`admin` vs `member`):
   - First registered user becomes `admin`; second registered user strictly defaults to `member`.
   - `member` blocked (`AuthError`) from `update_system_settings`, `list_all_users`,
     `set_user_role`, `set_user_active`, `unlock_user`, and `list_all_audit_events`.
   - `admin` can manage settings/users/audit logs, session revocation on deactivation,
     and cannot demote or deactivate the last remaining active admin.
3. Per-thread Stop authorization & cooperative cancel (`stop_thread`):
   - `member` can stop own thread, blocked (`AuthError`) from another tenant's thread,
     and `admin` can stop any tenant's running thread cleanly.
4. Upgraded Page Editing Studio helpers:
   - Find & Replace (single page + all pages), Quick Clean, Reset to Original,
     Page Approval progress tracking, and layout propagation to `export_pages_dict`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest

from services.auth_db import AuthDatabase, AuthError, MAX_FAILED_LOGINS
from services.local_ai_formatter import fix_indic_punctuation_and_spacing, join_broken_lines
from services.thread_manager import ThreadMonitorRegistry, stop_thread
import web_app


def test_phase10_headless_imports_zero_pyside6_and_ui() -> None:
    """Verify auth_db, thread_manager, job_coordinator, and web_app import cleanly with PySide6 blocked."""
    project_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "class _BlockPySide6:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'PySide6' or fullname.startswith('PySide6.'):\n"
        "            raise ImportError('PySide6 blocked in headless test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPySide6())\n"
        "import services.auth_db\n"
        "import services.thread_manager\n"
        "import services.job_coordinator\n"
        "import web_app\n"
        "bad = [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.') or m == 'ui' or m.startswith('ui.')]\n"
        "assert not bad, f'Forbidden UI modules loaded: {bad}'\n"
        "print('HEADLESS_PHASE10_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "HEADLESS_PHASE10_OK" in proc.stdout


def test_rbac_first_admin_bootstrap_governance_and_last_admin_guard(tmp_path: Path) -> None:
    """First user becomes admin; subsequent public signups become member; RBAC enforced in backend."""
    auth_db = AuthDatabase(tmp_path / "auth.db")

    # 1. First user automatically bootstrapped as 'admin'
    admin = auth_db.register_user(
        username="root_admin",
        email="admin@example.com",
        password="AdminPassword123!",
        full_name="Root Admin",
    )
    assert admin.role == "admin"

    # 2. Second user strictly defaults to 'member' even if untrusted role='admin' is passed
    member = auth_db.register_user(
        username="regular_user",
        email="member@example.com",
        password="MemberPassword123!",
        full_name="Regular Member",
        role="admin",
    )
    assert member.role == "member"

    # 3. Member is blocked from ALL admin governance operations
    with pytest.raises(AuthError):
        auth_db.update_system_settings(member, {"max_upload_mb": 200})
    with pytest.raises(AuthError):
        auth_db.list_all_users(member)
    with pytest.raises(AuthError):
        auth_db.set_user_role(member, member.user_id, "admin")
    with pytest.raises(AuthError):
        auth_db.set_user_active(member, admin.user_id, False)
    with pytest.raises(AuthError):
        auth_db.unlock_user(member, admin.user_id)
    with pytest.raises(AuthError):
        auth_db.list_all_audit_events(member)

    # 4. Last active admin cannot be demoted or deactivated
    with pytest.raises(AuthError, match="last remaining active administrator"):
        auth_db.set_user_role(admin, admin.user_id, "member")
    with pytest.raises(AuthError, match="last remaining active administrator"):
        auth_db.set_user_active(admin, admin.user_id, False)

    # 5. Admin can update system_settings and read them back
    updated_cfg = auth_db.update_system_settings(
        admin,
        {
            "max_upload_mb": 120,
            "ocr_dpi": 200,
            "max_concurrent_jobs": 2,
            "chunk_workers": 3,
            "allow_registration": False,
            "allow_online_ai": False,
            "retention_days": 45,
        },
    )
    assert updated_cfg["max_upload_mb"] == 120
    assert updated_cfg["ocr_dpi"] == 200
    assert updated_cfg["allow_online_ai"] is False
    assert updated_cfg["retention_days"] == 45

    # 6. Admin lists users (never exposes password_hash)
    users = auth_db.list_all_users(admin)
    assert len(users) == 2
    assert all("password_hash" not in u for u in users)

    # 7. Deactivating member revokes their active session immediately
    member_tok = auth_db.create_session(member)
    assert auth_db.verify_session(member_tok) is not None
    auth_db.set_user_active(admin, member.user_id, False)
    assert auth_db.verify_session(member_tok) is None
    auth_db.set_user_active(admin, member.user_id, True)

    # 8. Lock member via failed logins, then admin unlocks cleanly
    for _ in range(MAX_FAILED_LOGINS):
        with pytest.raises(AuthError):
            auth_db.authenticate(identifier="regular_user", password="WrongPassword999!")
    with pytest.raises(AuthError, match="locked"):
        auth_db.authenticate(identifier="regular_user", password="MemberPassword123!")
    auth_db.unlock_user(admin, member.user_id)
    unlocked_user = auth_db.authenticate(identifier="regular_user", password="MemberPassword123!")
    assert unlocked_user.user_id == member.user_id

    # 9. Admin can read metadata-only audit log containing governance events
    audit_events = auth_db.list_all_audit_events(admin, limit=50)
    event_types = {ev["event_type"] for ev in audit_events}
    assert "governance.settings_updated" in event_types
    assert "governance.user_status_changed" in event_types
    assert "governance.user_unlocked" in event_types


def test_per_thread_stop_authorization_and_cooperative_cancel(tmp_path: Path) -> None:
    """Member stops own thread, blocked on another tenant's thread; Admin can stop any thread."""
    auth_db = AuthDatabase(tmp_path / "auth.db")
    admin = auth_db.register_user(
        username="sys_admin",
        email="sysadmin@example.com",
        password="AdminPassword123!",
        full_name="Sys Admin",
    )
    member_a = auth_db.register_user(
        username="member_a",
        email="a@example.com",
        password="MemberPassword123!",
        full_name="Member A",
    )
    member_b = auth_db.register_user(
        username="member_b",
        email="b@example.com",
        password="MemberPassword456!",
        full_name="Member B",
    )

    reg = ThreadMonitorRegistry()
    rec_a = reg.register_thread(
        job_id="job_a_run",
        tenant_id=member_a.tenant_id,
        user_id=member_a.user_id,
        task_type="multilang_pipeline",
        status="running",
    )
    rec_b = reg.register_thread(
        job_id="job_b_run",
        tenant_id=member_b.tenant_id,
        user_id=member_b.user_id,
        task_type="chunked_pipeline",
        status="running",
    )

    # Member B CANNOT stop Member A's thread
    with pytest.raises(AuthError):
        stop_thread(rec_a, actor=member_b, registry=reg, auth_db=auth_db)
    assert reg.is_cancelled(rec_a) is False

    # Member A CAN stop their own thread
    snap_a = stop_thread(rec_a, actor=member_a, registry=reg, auth_db=auth_db)
    assert snap_a["status"] == "cancelling"
    assert reg.is_cancelled(rec_a) is True

    # Admin CAN stop Member B's thread across tenants
    snap_b = stop_thread(rec_b, actor=admin, registry=reg, auth_db=auth_db)
    assert snap_b["status"] == "cancelling"
    assert reg.is_cancelled(rec_b) is True

    # Audit log recorded thread.stopped events
    all_ev = auth_db.list_all_audit_events(admin, limit=20)
    assert sum(1 for e in all_ev if e["event_type"] == "thread.stopped") >= 2


def test_page_editing_studio_find_replace_clean_reset_and_approval() -> None:
    """Verifies Find & Replace, Quick Clean, Reset to Original, Approval progress & layout propagation."""
    bundle: Dict[str, Any] = {
        "job_id": "job_studio_1",
        "original_filename": "draft.pdf",
        "source_lang": "eng",
        "target_lang": "hin",
        "pages": [
            {
                "page_number": 1,
                "original_text": "Original page 1",
                "initial_translated_text": "यह  पुराना\nवाक्य  है .",
                "translated_text": "यह  पुराना\nवाक्य  है .",
                "alignment": "left",
                "font_size": 11.5,
                "line_spacing": 1.5,
            },
            {
                "page_number": 2,
                "original_text": "Original page 2",
                "initial_translated_text": "यह पुराना दूसरा पृष्ठ है।",
                "translated_text": "यह पुराना दूसरा पृष्ठ है।",
                "alignment": "left",
                "font_size": 11.5,
                "line_spacing": 1.5,
            },
        ],
        "export_pages_dict": {
            "1": {"page_number": 1, "translated_text": "यह  पुराना\nवाक्य  है ."},
            "2": {"page_number": 2, "translated_text": "यह पुराना दूसरा पृष्ठ है।"},
        },
    }

    # 1. Quick clean on Page 1
    cleaned = fix_indic_punctuation_and_spacing(join_broken_lines(bundle["pages"][0]["translated_text"]), target_lang="hin")
    web_app.apply_page_editor_changes(
        bundle,
        1,
        translated_text=cleaned,
        alignment="justify",
        font_family="Noto Sans",
        font_size=13.0,
        line_spacing=1.8,
        apply_layout_to_all=True,
    )
    assert "\n" not in bundle["pages"][0]["translated_text"]
    assert bundle["export_pages_dict"]["1"]["alignment"] == "justify"
    assert bundle["export_pages_dict"]["2"]["alignment"] == "justify"
    assert bundle["export_pages_dict"]["2"]["font_size"] == 13.0

    # 2. Find & Replace across entire document
    fr_all = web_app.find_and_replace_in_bundle(bundle, "पुराना", "नया", page_number=None)
    assert fr_all["replacements"] == 2
    assert fr_all["pages_modified"] == 2
    assert "नया" in bundle["export_pages_dict"]["1"]["translated_text"]
    assert "नया" in bundle["export_pages_dict"]["2"]["translated_text"]

    # 3. Page Approval tracking
    prog1 = web_app.set_page_approval(bundle, 1, approved=True)
    assert prog1 == {"approved_count": 1, "total_pages": 2, "completion_pct": 50.0}
    prog2 = web_app.set_page_approval(bundle, 2, approved=True)
    assert prog2 == {"approved_count": 2, "total_pages": 2, "completion_pct": 100.0}

    # 4. Reset Page 1 back to original baseline
    web_app.reset_page_to_original(bundle, 1)
    assert bundle["pages"][0]["translated_text"] == "यह  पुराना\nवाक्य  है ."
    assert bundle["pages"][0]["approved"] is False
    assert bundle["export_pages_dict"]["1"]["translated_text"] == "यह  पुराना\nवाक्य  है ."
