"""
services/code_self_audit.py
---------------------------
Permanent AST & Cross-Module Contract Self-Audit Engine for KLINGUA AI.

Sits inside the codebase and proactively detects recurring failure classes
before they ever reach production:
  1. Duplicate literal Streamlit widget keys (`StreamlitDuplicateElementKey`)
  2. Cross-module service method drift (`model_mgr.unload_active()` vs `unload_active_model()`)
  3. Shadowed top-level function/class definitions & bare `except:` clauses
  4. Unguarded desktop `PySide6` / `ui/` imports in headless server modules
  5. Silent `except Exception: pass` debt budget tracking

Run as CLI anytime:
    ./venv/bin/python -m services.code_self_audit

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Known service class definitions -> (relative file path, class name, variable names used across repo)
SERVICE_CONTRACT_SPECS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("services/translation_models.py", "ModelMemoryManager", ("model_mgr", "model_mgr_heal", "model_mgr_admin")),
    ("services/durable_job_store.py", "DurableJobStore", ("durable_store", "_durable_store")),
    ("services/background_job_runner.py", "BackgroundJobRunner", ("bg_runner",)),
    ("services/book_lineage_store.py", "BookLineageStore", ("lineage_store", "_lineage_store")),
    ("services/runtime_secrets.py", "RuntimeSecretsService", ("rts",)),
    ("services/runtime_incident_store.py", "RuntimeIncidentStore", ("incident_store", "_inc_store")),
    ("services/pipeline_controller.py", "JobExecutionController", ("controller", "ctrl")),
)

# Current baseline ceiling for silent `except Exception: pass` blocks across 136 files (only allowed to shrink)
SILENT_EXCEPT_BUDGET_MAX = 200


def _iter_server_python_files(repo_root: Path) -> List[Path]:
    files: List[Path] = []
    web_app = repo_root / "web_app.py"
    if web_app.is_file():
        files.append(web_app)
    for sub in ("services", "exporters", "web", "nyayaflow", "invoiceflow"):
        d = repo_root / sub
        if d.is_dir():
            files.extend(sorted(p for p in d.rglob("*.py") if "__pycache__" not in p.parts))
    return files


def extract_class_members(file_path: Path, class_name: str) -> Set[str]:
    """Extracts all methods, properties, class attributes, and `self.<attr>` assignments on `class_name`."""
    members: Set[str] = set()
    if not file_path.is_file():
        return members
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    members.add(item.name)
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Assign):
                            for tgt in sub.targets:
                                if (
                                    isinstance(tgt, ast.Attribute)
                                    and isinstance(tgt.value, ast.Name)
                                    and tgt.value.id == "self"
                                ):
                                    members.add(tgt.attr)
                        elif isinstance(sub, ast.AnnAssign):
                            tgt = sub.target
                            if (
                                isinstance(tgt, ast.Attribute)
                                and isinstance(tgt.value, ast.Name)
                                and tgt.value.id == "self"
                            ):
                                members.add(tgt.attr)
                elif isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name):
                            members.add(tgt.id)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    members.add(item.target.id)
    return members


def find_duplicate_literal_widget_keys(source_text: str, *, filename: str = "web_app.py") -> List[Dict[str, Any]]:
    """Detects duplicate literal `key="..."` arguments passed to Streamlit widgets in a file."""
    tree = ast.parse(source_text)
    key_lines: Dict[str, List[int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "key" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    kval = kw.value.value.strip()
                    if kval:
                        key_lines.setdefault(kval, []).append(int(node.lineno))
    return [
        {"file": filename, "key": k, "lines": sorted(lines)}
        for k, lines in sorted(key_lines.items())
        if len(lines) > 1
    ]


def extract_class_method_signatures(file_path: Path, class_name: str) -> Dict[str, Optional[Set[str]]]:
    """
    Returns `{method_name: allowed_kwarg_names_set_or_None_if_varkw}` for every
    method (and alias) on `class_name`.
    """
    sigs: Dict[str, Optional[Set[str]]] = {}
    if not file_path.is_file():
        return sigs
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.args.kwarg is not None:
                        sigs[item.name] = None  # Accepts arbitrary **kwargs
                    else:
                        allowed: Set[str] = set()
                        for a in list(item.args.posonlyargs) + list(item.args.args) + list(item.args.kwonlyargs):
                            if a.arg != "self":
                                allowed.add(a.arg)
                        sigs[item.name] = allowed
                elif isinstance(item, ast.Assign) and isinstance(item.value, ast.Name):
                    # Method alias like `unload_active = unload_active_model`
                    if item.value.id in sigs:
                        for tgt in item.targets:
                            if isinstance(tgt, ast.Name):
                                sigs[tgt.id] = sigs[item.value.id]
    return sigs


def find_broken_service_method_calls(
    source_text: str,
    *,
    filename: str,
    var_to_members: Dict[str, Tuple[str, Set[str]]],
    var_to_sigs: Optional[Dict[str, Tuple[str, Dict[str, Optional[Set[str]]]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Detects:
      1. `<known_service_var>.<method>(...)` calls where `<method>` does NOT exist on the class.
      2. `<known_service_var>.<method>(bad_kw=...)` calls passing an unexpected keyword argument!
    """
    tree = ast.parse(source_text)
    violations: List[Dict[str, Any]] = []
    sigs_map = var_to_sigs or {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                vname = node.func.value.id
                attr = node.func.attr
                if vname in var_to_members and not attr.startswith("__"):
                    cls_name, members = var_to_members[vname]
                    if members and attr not in members:
                        violations.append({
                            "file": filename,
                            "line": int(node.lineno),
                            "variable": vname,
                            "class": cls_name,
                            "missing_method": attr,
                            "unexpected_kwarg": "",
                        })
                    elif vname in sigs_map:
                        _cn, m_sigs = sigs_map[vname]
                        if attr in m_sigs and m_sigs[attr] is not None:
                            allowed_kw = m_sigs[attr]
                            for kw in node.keywords:
                                if kw.arg is not None and kw.arg not in allowed_kw:
                                    violations.append({
                                        "file": filename,
                                        "line": int(node.lineno),
                                        "variable": vname,
                                        "class": cls_name,
                                        "missing_method": f"{attr}({kw.arg}=...)",
                                        "unexpected_kwarg": kw.arg,
                                    })
    return violations


def count_silent_except_pass(tree: ast.AST) -> int:
    """Counts `except Exception: pass` handlers whose body is solely `pass`."""
    cnt = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                cnt += 1
    return cnt


def run_code_self_audit(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Runs all 5 self-audit checks across the repository and returns a structured report."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    files = _iter_server_python_files(root)

    # Build live class-member & method-signature maps from actual repo source
    var_to_members: Dict[str, Tuple[str, Set[str]]] = {}
    var_to_sigs: Dict[str, Tuple[str, Dict[str, Optional[Set[str]]]]] = {}
    for rel_path, cls_name, var_names in SERVICE_CONTRACT_SPECS:
        members = extract_class_members(root / rel_path, cls_name)
        sigs = extract_class_method_signatures(root / rel_path, cls_name)
        for vn in var_names:
            var_to_members[vn] = (cls_name, members)
            var_to_sigs[vn] = (cls_name, sigs)

    syntax_errors: List[Dict[str, Any]] = []
    duplicate_widget_keys: List[Dict[str, Any]] = []
    broken_service_calls: List[Dict[str, Any]] = []
    shadowed_defs: List[Dict[str, Any]] = []
    bare_excepts: List[Dict[str, Any]] = []
    unguarded_desktop_imports: List[Dict[str, Any]] = []
    silent_except_total = 0
    silent_except_by_file: List[Tuple[str, int]] = []

    for fpath in files:
        rel = str(fpath.relative_to(root))
        try:
            src = fpath.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
        except SyntaxError as se:
            syntax_errors.append({"file": rel, "line": se.lineno, "msg": se.msg})
            continue

        # 1. Duplicate literal widget keys in UI entry files
        if rel == "web_app.py" or rel.startswith("web/"):
            duplicate_widget_keys.extend(find_duplicate_literal_widget_keys(src, filename=rel))

        # 2. Cross-module service method & keyword-argument contract checks
        broken_service_calls.extend(
            find_broken_service_method_calls(src, filename=rel, var_to_members=var_to_members, var_to_sigs=var_to_sigs)
        )

        # 3. Shadowed top-level defs
        seen_defs: Dict[str, int] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in seen_defs:
                    shadowed_defs.append({
                        "file": rel,
                        "name": node.name,
                        "first_line": seen_defs[node.name],
                        "shadow_line": int(node.lineno),
                    })
                seen_defs[node.name] = int(node.lineno)

        # 4. Bare excepts & unguarded top-level PySide6/ui imports
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                bare_excepts.append({"file": rel, "line": int(node.lineno)})

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("PySide6") or alias.name == "ui" or alias.name.startswith("ui."):
                        unguarded_desktop_imports.append({"file": rel, "line": int(node.lineno), "import": alias.name})
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("PySide6") or node.module == "ui" or node.module.startswith("ui."):
                    unguarded_desktop_imports.append({"file": rel, "line": int(node.lineno), "import": node.module})

        # 5. Silent except Exception: pass debt counter
        s_cnt = count_silent_except_pass(tree)
        silent_except_total += s_cnt
        if s_cnt > 0:
            silent_except_by_file.append((rel, s_cnt))

    silent_except_by_file.sort(key=lambda x: x[1], reverse=True)
    hard_violations = (
        len(syntax_errors)
        + len(duplicate_widget_keys)
        + len(broken_service_calls)
        + len(shadowed_defs)
        + len(bare_excepts)
        + len(unguarded_desktop_imports)
    )

    return {
        "ok": hard_violations == 0 and silent_except_total <= SILENT_EXCEPT_BUDGET_MAX,
        "files_scanned": len(files),
        "hard_violations_count": hard_violations,
        "syntax_errors": syntax_errors,
        "duplicate_widget_keys": duplicate_widget_keys,
        "broken_service_calls": broken_service_calls,
        "shadowed_defs": shadowed_defs,
        "bare_excepts": bare_excepts,
        "unguarded_desktop_imports": unguarded_desktop_imports,
        "silent_except_total": silent_except_total,
        "silent_except_budget_max": SILENT_EXCEPT_BUDGET_MAX,
        "top_silent_except_files": silent_except_by_file[:10],
    }


def main() -> int:
    rep = run_code_self_audit()
    print(f"=== KLINGUA AI Code Self-Audit ({rep['files_scanned']} files scanned) ===")
    print(f"  Syntax errors            : {len(rep['syntax_errors'])}")
    print(f"  Duplicate widget keys    : {len(rep['duplicate_widget_keys'])}")
    print(f"  Broken service calls     : {len(rep['broken_service_calls'])}")
    print(f"  Shadowed top-level defs  : {len(rep['shadowed_defs'])}")
    print(f"  Bare except clauses      : {len(rep['bare_excepts'])}")
    print(f"  Unguarded desktop imports: {len(rep['unguarded_desktop_imports'])}")
    print(f"  Silent except:pass debt  : {rep['silent_except_total']} / {rep['silent_except_budget_max']} budget")
    if rep["broken_service_calls"]:
        print("\nBroken service calls:")
        for b in rep["broken_service_calls"]:
            print(f"  - {b['file']}:{b['line']} -> {b['variable']}.{b['missing_method']}() not on {b['class']}")
    if rep["duplicate_widget_keys"]:
        print("\nDuplicate widget keys:")
        for d in rep["duplicate_widget_keys"]:
            print(f"  - {d['file']} key={d['key']!r} at lines {d['lines']}")
    print("\nSTATUS:", "PASS" if rep["ok"] else "FAIL")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
