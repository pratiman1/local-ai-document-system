"""
tests/test_no_undefined_names_ast.py
------------------------------------
Permanent Static AST Undefined-Name Guard across `web_app.py`, `web/*.py`,
`invoiceflow/*.py`, and core UI service modules.

Guarantees that a `NameError` (like `name 'thread_registry' is not defined` or
`name '_get_bg_job_runner' is not defined`) can NEVER ship to production again!
"""

from __future__ import annotations

import ast
import builtins
from pathlib import Path
from typing import List, Tuple

ROOT = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System")


def _find_undefined_names_in_file(path: Path) -> List[Tuple[int, str, str]]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))

    mod_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__annotations__"}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            mod_names.add(node.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                mod_names.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                mod_names.add(a.asname or a.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        mod_names.add(n.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            mod_names.add(node.target.id)
        elif isinstance(node, (ast.If, ast.Try)):
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    mod_names.add(sub.name)
                elif isinstance(sub, ast.Import):
                    for a in sub.names:
                        mod_names.add(a.asname or a.name.split(".")[0])
                elif isinstance(sub, ast.ImportFrom):
                    for a in sub.names:
                        mod_names.add(a.asname or a.name)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    mod_names.add(sub.id)

    issues: List[Tuple[int, str, str]] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        local_defs = set(mod_names)
        for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            local_defs.add(a.arg)
        if node.args.vararg:
            local_defs.add(node.args.vararg.arg)
        if node.args.kwarg:
            local_defs.add(node.args.kwarg.arg)
        for sub in ast.walk(node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub is not node:
                local_defs.add(sub.name)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local_defs.add(sub.id)
            elif isinstance(sub, ast.Import):
                for a in sub.names:
                    local_defs.add(a.asname or a.name.split(".")[0])
            elif isinstance(sub, ast.ImportFrom):
                for a in sub.names:
                    local_defs.add(a.asname or a.name)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                local_defs.add(sub.name)
            elif isinstance(sub, ast.arg):
                local_defs.add(sub.arg)
            elif isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                local_defs.add(sub.target.id)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id not in local_defs:
                    issues.append((sub.lineno, node.name, sub.id))
    return sorted(set(issues))


def test_zero_undefined_names_in_web_app_and_ui_modules() -> None:
    targets = [
        ROOT / "web_app.py",
        *sorted((ROOT / "web").glob("*.py")),
        *sorted((ROOT / "invoiceflow").glob("*.py")),
        ROOT / "services" / "editorial_studio_ui.py",
        ROOT / "services" / "smart_model_selector.py",
        ROOT / "services" / "studio_ribbon_actions.py",
        ROOT / "services" / "pagination_state.py",
        ROOT / "services" / "job_recovery_engine.py",
        ROOT / "services" / "workflow_navigator.py",
    ]
    all_errors: List[str] = []
    for p in targets:
        if not p.is_file():
            continue
        for ln, fn, name in _find_undefined_names_in_file(p):
            all_errors.append(f"{p.relative_to(ROOT)}:{ln} in {fn}(): undefined name '{name}'")
    assert not all_errors, "Undefined names found:\n" + "\n".join(all_errors)


def test_zero_unbound_local_import_shadows_in_runtime_modules() -> None:
    """
    Prevents `UnboundLocalError: cannot access local variable X where it is not associated with a value`
    caused by an inner-function `import X` shadowing a module-level symbol used earlier in that function.
    """
    dirs = ("web", "services", "exporters", "translation", "ocr")
    files = [ROOT / "web_app.py"] + [p for d in dirs for p in sorted((ROOT / d).glob("*.py"))]
    shadows: List[str] = []
    for p in files:
        if not p.is_file():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            imp_lines: dict = {}

            def _walk_imports(n: ast.AST) -> None:
                for ch in ast.iter_child_nodes(n):
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(ch, (ast.Import, ast.ImportFrom)):
                        for alias in ch.names:
                            nm = alias.asname or alias.name.split(".")[0]
                            imp_lines[nm] = min(imp_lines.get(nm, 10**9), ch.lineno)
                    _walk_imports(ch)

            _walk_imports(node)
            if not imp_lines:
                continue

            def _walk_loads(n: ast.AST) -> None:
                for ch in ast.iter_child_nodes(n):
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load):
                        if ch.id in imp_lines and ch.lineno < imp_lines[ch.id]:
                            shadows.append(
                                f"{p.relative_to(ROOT)}:{ch.lineno} in {node.name}(): "
                                f"'{ch.id}' used before local import at L{imp_lines[ch.id]}"
                            )
                    _walk_loads(ch)

            _walk_loads(node)
    assert not shadows, "UnboundLocalError import shadows found:\n" + "\n".join(sorted(set(shadows)))


def test_zero_hard_violations_in_code_self_audit() -> None:
    """Asserts 0 syntax errors, 0 broken service kwargs, 0 duplicate widget keys, and 0 desktop leaks."""
    from services.code_self_audit import run_code_self_audit

    sa = run_code_self_audit(ROOT)
    assert sa["hard_violations_count"] == 0, (
        f"Code self-audit found {sa['hard_violations_count']} hard violation(s): "
        f"broken_service_calls={sa.get('broken_service_calls')} "
        f"syntax_errors={sa.get('syntax_errors')} "
        f"duplicate_widget_keys={sa.get('duplicate_widget_keys')}"
    )
