"""
tests/test_safe_http.py
-----------------------
Outbound HTTP must not follow redirects blindly: a loopback-only call must not be bounced to another
address (SSRF bypass) and an `Authorization` header must never be re-sent to a redirect target.
Uses real sockets on 127.0.0.1 only.
"""

from __future__ import annotations

import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

import pytest

from services.safe_http import urlopen_no_redirect, urlopen_same_origin

ROOT = Path(__file__).resolve().parent.parent


class _Target:
    """Records every request it receives (this is the 'internal service' a redirect would reach)."""

    def __init__(self) -> None:
        self.hits: List[Dict[str, str]] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.hits.append({"path": self.path, "auth": self.headers.get("Authorization", "")})
                body = b'{"models": []}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_POST = do_GET  # noqa: N815

            def log_message(self, *a):  # silence
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class _Redirector:
    """Answers every request with a redirect to `location`."""

    def __init__(self, location: str, code: int = 302) -> None:
        outer_loc, outer_code = location, code

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(outer_code)
                self.send_header("Location", outer_loc)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_POST = do_GET  # noqa: N815

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def target():
    t = _Target()
    yield t
    t.close()


@pytest.fixture()
def redirector(target):
    r = _Redirector(f"http://127.0.0.1:{target.port}/internal-secret")
    yield r
    r.close()


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_no_redirect_raises_http_error_and_never_reaches_the_target(target, code):
    r = _Redirector(f"http://127.0.0.1:{target.port}/internal-secret", code)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{r.port}/api/tags", headers={"Authorization": "Bearer sk-secret"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urlopen_no_redirect(req, timeout=3)
        assert ei.value.code == code
    finally:
        r.close()
    assert target.hits == []


def test_stock_urlopen_does_follow_and_leaks_the_token_which_is_what_this_fixes(target, redirector):
    req = urllib.request.Request(f"http://127.0.0.1:{redirector.port}/x", headers={"Authorization": "Bearer sk-secret"})
    with urllib.request.urlopen(req, timeout=3):
        pass
    assert target.hits and target.hits[0]["auth"] == "Bearer sk-secret"


def test_no_redirect_still_works_for_normal_responses(target):
    with urlopen_no_redirect(f"http://127.0.0.1:{target.port}/ok", timeout=3) as resp:
        assert resp.status == 200 and b"models" in resp.read()
    with urlopen_no_redirect(urllib.request.Request(f"http://127.0.0.1:{target.port}/p", data=b"{}", method="POST"), timeout=3) as resp:
        assert resp.status == 200


def test_same_origin_follows_same_host_but_blocks_other_origins(target):
    same = _Redirector(f"http://127.0.0.1:{target.port}/final")  # different port == different origin
    try:
        with pytest.raises(urllib.error.HTTPError):
            urlopen_same_origin(f"http://127.0.0.1:{same.port}/x", timeout=3)
    finally:
        same.close()
    assert target.hits == []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/start":
                self.send_response(307)
                self.send_header("Location", "/landed")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urlopen_same_origin(f"http://127.0.0.1:{srv.server_address[1]}/start", timeout=3) as resp:
            assert resp.read() == b"ok"
    finally:
        srv.shutdown()
        srv.server_close()


# ---- real call sites ---------------------------------------------------------------------------
def test_loopback_probes_do_not_follow_redirects(target, redirector):
    from services.self_healer import _probe_ollama
    from services.translation_models import _probe_ollama_models

    ok, _ = _probe_ollama(url=f"http://127.0.0.1:{redirector.port}/api/tags")
    assert ok is False
    assert _probe_ollama_models(base_url=f"http://127.0.0.1:{redirector.port}") == (False, [])
    assert target.hits == []


def test_digitalocean_default_transport_never_forwards_the_token(target, redirector):
    from services.do_api_client import _default_do_http

    res = _default_do_http("GET", f"http://127.0.0.1:{redirector.port}/v2/droplets", {"Authorization": "Bearer dop_v1_secret"}, None, 3.0)
    assert res["ok"] is False and res["status"] == 302
    assert target.hits == []


def test_no_service_uses_stock_urlopen_except_the_pinned_ai_provider_path():
    """Regression guard: new outbound calls must go through services.safe_http."""
    allowed = {"services/ai_provider.py", "services/safe_http.py"}
    offenders = []
    for base in ("services", "web", "scripts"):
        for p in (ROOT / base).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if rel in allowed:
                continue
            for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if "urllib.request.urlopen(" in line and not line.lstrip().startswith("#"):
                    offenders.append(f"{rel}:{n}")
    assert not offenders, "Use services.safe_http.urlopen_no_redirect / urlopen_same_origin instead:\n  " + "\n  ".join(offenders)
