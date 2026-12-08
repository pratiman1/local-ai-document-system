"""
tests/conftest.py
-----------------
Isolates `APP_EXECUTION_MODE` across test modules so importing `web_app` (which defaults
`APP_EXECUTION_MODE=server`) in web-app tests never leaks server mode into desktop-mode
test modules when running the full `pytest` suite in one process.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pytest

_INITIAL_APP_EXECUTION_MODE: Optional[str] = os.environ.get("APP_EXECUTION_MODE")


def _module_imports_web_app(module: object) -> bool:
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        return False
    try:
        src = Path(mod_file).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return ("import web_app" in src) or ("from web_app import" in src)


@pytest.fixture(scope="module", autouse=True)
def _isolate_app_execution_mode(request: pytest.FixtureRequest):
    prev = os.environ.get("APP_EXECUTION_MODE")
    if _module_imports_web_app(request.module):
        os.environ["APP_EXECUTION_MODE"] = "server"
    else:
        if _INITIAL_APP_EXECUTION_MODE is None:
            os.environ.pop("APP_EXECUTION_MODE", None)
        else:
            os.environ["APP_EXECUTION_MODE"] = _INITIAL_APP_EXECUTION_MODE
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("APP_EXECUTION_MODE", None)
        else:
            os.environ["APP_EXECUTION_MODE"] = prev
