"""
services/safe_http.py
---------------------
`urllib.request.urlopen` follows redirects by default, and `HTTPRedirectHandler` copies the original
request headers (including `Authorization`) to whatever host the redirect points at. For this app that
means:

  * a "loopback-only" call (Ollama, IndicTrans bridge, microservices) validates the *first* URL, but any
    process answering on that port can 302 the request to an internal address or a cloud metadata
    endpoint (SSRF bypass);
  * a provider call carrying `Authorization: Bearer ...` (DigitalOcean, OpenAI-compatible bases that an
    admin can point anywhere) would re-send the token to wherever a redirect leads.

Use these helpers for every outbound call. A blocked redirect surfaces as the ordinary
`urllib.error.HTTPError` (code 301/302/303/307/308), so existing error handling keeps working.

100% stdlib - zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import ssl
import urllib.parse
import urllib.request
from typing import Any, Optional, Union

_RequestLike = Union[str, urllib.request.Request]


class _BlockRedirects(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: returning None makes urllib raise HTTPError for the 3xx response."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - urllib hook
        return None


def _origin(url: str) -> tuple:
    p = urllib.parse.urlsplit(url)
    scheme = (p.scheme or "").lower()
    port = p.port or {"http": 80, "https": 443}.get(scheme)
    return scheme, (p.hostname or "").lower(), port


class _SameOriginRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only when scheme, host and port are unchanged (no https->http, no new host)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - urllib hook
        absolute = urllib.parse.urljoin(req.full_url, newurl)
        if _origin(absolute) != _origin(req.full_url):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(
    req: _RequestLike,
    handler: urllib.request.BaseHandler,
    timeout: Optional[float],
    context: Optional[ssl.SSLContext],
) -> Any:
    handlers = [handler]
    if context is not None:
        handlers.append(urllib.request.HTTPSHandler(context=context))
    opener = urllib.request.build_opener(*handlers)
    if timeout is None:
        return opener.open(req)
    return opener.open(req, timeout=timeout)


def urlopen_no_redirect(
    req: _RequestLike,
    *,
    timeout: Optional[float] = None,
    context: Optional[ssl.SSLContext] = None,
) -> Any:
    """`urlopen` that raises `HTTPError` instead of following any redirect."""
    return _open(req, _BlockRedirects(), timeout, context)


def urlopen_same_origin(
    req: _RequestLike,
    *,
    timeout: Optional[float] = None,
    context: Optional[ssl.SSLContext] = None,
) -> Any:
    """`urlopen` that follows redirects only within the same scheme + host + port."""
    return _open(req, _SameOriginRedirects(), timeout, context)
