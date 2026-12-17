"""
Book Library "Delete All Books" called `soft_delete_book_file(ctx, storage_manager, path)` positionally,
but the real signature is `soft_delete_book_file(file_path, *, ctx, storage_manager)` -> every file raised
TypeError, was silently "skipped", and nothing was deleted. Guard every call site + prove it deletes.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from services.job_recovery import soft_delete_book_file

ROOT = Path(__file__).resolve().parents[1]


def test_all_web_app_soft_delete_calls_match_real_signature():
    sig = inspect.signature(soft_delete_book_file)
    tree = ast.parse((ROOT / "web_app.py").read_text(encoding="utf-8"))
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "soft_delete_book_file"
    ]
    assert calls, "expected at least one direct soft_delete_book_file call"
    for c in calls:
        kw = {k.arg for k in c.keywords}
        assert len(c.args) == 1, f"line {c.lineno}: only file_path may be positional"
        assert {"ctx", "storage_manager"} <= kw, f"line {c.lineno}: ctx/storage_manager must be keywords"
        sig.bind(*([None] * len(c.args)), **{k: None for k in kw})


def test_soft_delete_actually_moves_book_to_trash(tmp_path):
    from services.job_recovery import TenantJobContext
    from services.storage_manager import StorageManager

    sm = StorageManager(base_dir=tmp_path / "tenants")
    ctx = TenantJobContext(tenant_id="ten_del_all", user_id="usr_del_all", job_id="job_del_all")
    book = sm.get_tenant_root(ctx) / "books" / "My_Book" / "hin" / "My_Book_hin.pdf"
    book.parent.mkdir(parents=True, exist_ok=True)
    book.write_bytes(b"%PDF-1.4 test")

    soft_delete_book_file(book, ctx=ctx, storage_manager=sm)
    assert not book.exists()
    assert list((sm.get_tenant_root(ctx) / "trash").rglob("My_Book_hin.pdf"))
