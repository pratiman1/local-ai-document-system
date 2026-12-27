"""
Adds a saved translation (Book Library file or finished job) to a NyayaFlow case.

The "send" button reads the file and keeps it in the session; the NyayaFlow tab then asks which case
it belongs to. Nothing is stored in a case until the user confirms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, MutableMapping

import streamlit as st

from nyayaflow.ingestion_contract import build_contract_from_bundle, ingest_translator_contract
from nyayaflow.rbac import has_permission, normalize_legal_role
from nyayaflow.ui import get_tenant_nyayaflow_services
from services.file_naming import ISO_LANG_MAP, parse_standard_filename
from services.local_document_loader import load_local_file_into_editor_bundle
from services.tenant_context import tenant_job_scope

PENDING_KEY = "nyayaflow_pending_import"
_NEW_CASE = "__new__"


def _docx_pages(path: Path) -> List[Dict[str, Any]]:
    from docx import Document

    doc = Document(str(path))
    lines = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        lines.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
    text = "\n".join(line for line in lines if line.strip())
    return [{"page_number": 1, "original_text": "", "translated_text": text}]


def bundle_from_saved_file(path: str, *, ctx: Any, storage_manager: Any) -> Dict[str, Any]:
    """Reads a tenant-owned saved translation into the bundle shape NyayaFlow ingests."""
    with tenant_job_scope(ctx):
        verified = storage_manager.verify_path_ownership(str(path), context=ctx, require_job=False)
        name = parse_standard_filename(verified.name)
        codes = {code: lang for lang, code in ISO_LANG_MAP.items()}
        source_lang = codes.get(name["source_code"], "eng")
        target_lang = codes.get(name["target_code"], "")
        if verified.suffix.lower() == ".docx":
            pages = _docx_pages(verified)
        else:
            loaded = load_local_file_into_editor_bundle(verified, ctx=ctx, storage_manager=storage_manager)
            target_lang = target_lang or loaded["target_lang"]
            pages = [
                {
                    "page_number": p["page_number"],
                    # A plain file holds only the translation; do not present it as the original too.
                    "original_text": "" if p["original_text"] == p["translated_text"] else p["original_text"],
                    "translated_text": p["translated_text"],
                }
                for p in loaded["pages"]
            ]
    if not any(p["translated_text"].strip() for p in pages):
        raise ValueError(f"No readable text in {verified.name}.")
    return {
        "original_filename": verified.name,
        "source_lang": source_lang,
        "target_lang": target_lang or "eng",
        "input_pdf_path": "",
        "exact_copy_artifact": {"path": str(verified), "filename": verified.name},
        "pages": pages,
    }


def queue_saved_file(
    session_state: MutableMapping[str, Any], path: str, *, ctx: Any, storage_manager: Any
) -> None:
    session_state[PENDING_KEY] = {
        "tenant_id": ctx.tenant_id,
        "user_id": ctx.user_id,
        "bundle": bundle_from_saved_file(path, ctx=ctx, storage_manager=storage_manager),
    }


def add_to_case(
    bundle: Dict[str, Any],
    *,
    matter_id: str,
    new_title: str,
    tenant_id: str,
    user_id: str,
    storage_root: Path,
    auth_db: Any,
) -> Dict[str, Any]:
    """Puts the document into the case (creating it for `__new__`), locally or on the dedicated server."""
    from services.nyayaflow_fleet_controller import (
        is_remote_nyayaflow_bridge_active,
        push_bundle_to_remote_nyayaflow,
    )

    if is_remote_nyayaflow_bridge_active():
        res = push_bundle_to_remote_nyayaflow(
            multi_bundle=bundle,
            tenant_id=tenant_id,
            user_id=user_id,
            target_lang=bundle["target_lang"],
            storage_root=storage_root,
            matter_id="" if matter_id == _NEW_CASE else matter_id,
            new_matter_title=new_title,
        )
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "Dedicated NyayaFlow Server is unreachable.")
        return res

    db, rag = get_tenant_nyayaflow_services(storage_root, tenant_id)
    if matter_id == _NEW_CASE:
        matter_id = db.create_matter(
            tenant_id=tenant_id,
            title=new_title,
            case_category="Civil / Commercial Recovery Suit",
            client_name="Client (Update in Stage 0)",
            opposite_party="Opposite Party (Update in Stage 0)",
            owner_user_id=user_id,
        )["matter_id"]
    res = ingest_translator_contract(
        db,
        rag,
        auth_db=auth_db,
        contract=build_contract_from_bundle(bundle, tenant_id=tenant_id, target_lang=bundle["target_lang"]),
        matter_id=matter_id,
        actor_user_id=user_id,
    )
    return {**res, "matter_id": matter_id}


def render_pending_import(*, current_user: Any, storage_root: Path, auth_db: Any = None) -> None:
    done = st.session_state.pop("_nyayaflow_import_done", None)
    if done:
        st.success(done)
    pending = st.session_state.get(PENDING_KEY)
    if not pending:
        return
    tenant_id, user_id = str(current_user.tenant_id), str(current_user.user_id)
    if (pending["tenant_id"], pending["user_id"]) != (tenant_id, user_id):
        st.session_state.pop(PENDING_KEY)
        return

    from services.nyayaflow_fleet_controller import (
        is_remote_nyayaflow_bridge_active,
        list_remote_nyayaflow_matters,
    )

    bundle = pending["bundle"]
    name = bundle["original_filename"]
    with st.container(border=True):
        st.markdown(f"##### 📥 Add `{name}` to a case")
        db, _ = get_tenant_nyayaflow_services(storage_root, tenant_id)
        role = normalize_legal_role(
            db.get_user_legal_role(tenant_id, user_id),
            fallback_app_role=str(getattr(current_user, "role", "member")),
        )
        allowed = has_permission(role, "edit_intake_and_evidence")
        if not allowed:
            st.warning("Your NyayaFlow persona cannot add documents to a case.")
        if is_remote_nyayaflow_bridge_active():
            listed = list_remote_nyayaflow_matters(tenant_id=tenant_id, storage_root=storage_root)
            if listed.get("offline"):
                st.warning(listed.get("error") or "Dedicated NyayaFlow Server is offline.")
                allowed = False
            matters = list(listed.get("matters") or [])
        else:
            matters = db.list_matters(tenant_id)

        labels = {_NEW_CASE: "➕ New case from this document"}
        labels.update({m["matter_id"]: m["title"] for m in matters})
        chosen = st.selectbox("Case", options=list(labels), format_func=labels.get, key="nf_import_case")
        new_title = ""
        if chosen == _NEW_CASE:
            new_title = st.text_input("New case title", value=f"Matter — {Path(name).stem}", key="nf_import_title")

        add_col, cancel_col = st.columns(2)
        if add_col.button("Add to case", type="primary", width="stretch", key="nf_import_add", disabled=not allowed):
            try:
                res = add_to_case(
                    bundle,
                    matter_id=chosen,
                    new_title=new_title.strip() or f"Matter — {Path(name).stem}",
                    tenant_id=tenant_id,
                    user_id=user_id,
                    storage_root=storage_root,
                    auth_db=auth_db,
                )
            except Exception as exc:
                st.error(f"Could not add the document: {exc}")
            else:
                st.session_state.pop(PENDING_KEY)
                st.session_state["nf_active_matter_id"] = res.get("matter_id", "")
                st.session_state["_nyayaflow_import_done"] = f"✅ `{name}` was added to the case."
                st.rerun()
        if cancel_col.button("Cancel", width="stretch", key="nf_import_cancel"):
            st.session_state.pop(PENDING_KEY)
            st.rerun()
