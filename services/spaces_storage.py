"""
services/spaces_storage.py
--------------------------
Zero-Dependency DigitalOcean Spaces (S3-Compatible) Client using AWS Signature Version 4.

Avoids ~80 MB `boto3`/`botocore` bloat on CPU-only VPS servers while supporting:
  - Region-to-endpoint derivation (`https://{region}.digitaloceanspaces.com`).
  - `test_spaces_connection(...)` via signed `HEAD /{bucket}` with latency measurement.
  - `upload_bytes(...)` via signed `PUT /{bucket}/{object_key}`.
  - `download_bytes(...)` via signed `GET /{bucket}/{object_key}`.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import hmac
import time
import urllib.error
import urllib.parse
import urllib.request
from services.safe_http import urlopen_same_origin
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Tuple

from services.admin_vault import DO_SPACES_REGIONS
from services.ai_provider import get_secure_ssl_context


def derive_spaces_endpoint(region: str) -> str:
    """Derives the official DigitalOcean Spaces HTTPS endpoint from region code."""
    clean = (region or "blr1").strip().lower()
    if clean not in DO_SPACES_REGIONS:
        raise ValueError(f"Unsupported DigitalOcean Spaces region '{clean}'. Allowed: {', '.join(DO_SPACES_REGIONS)}")
    return f"https://{clean}.digitaloceanspaces.com"


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def build_sigv4_headers(
    *,
    method: str,
    host: str,
    canonical_uri: str,
    region: str,
    access_key: str,
    secret_key: str,
    payload: bytes = b"",
    content_type: str = "",
    now_utc: Optional[datetime] = None,
) -> Dict[str, str]:
    """Computes AWS Signature Version 4 headers for DigitalOcean Spaces S3 API."""
    dt = now_utc or datetime.now(timezone.utc)
    amz_date = dt.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = dt.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(payload).hexdigest()

    headers: Dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    if content_type:
        headers["content-type"] = content_type

    sorted_keys = sorted(headers.keys())
    canonical_headers = "".join(f"{k}:{headers[k].strip()}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)
    canonical_request = "\n".join([
        method.upper(),
        canonical_uri,
        "",
        canonical_headers,
        signed_headers,
        payload_hash,
    ])
    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256",
        amz_date,
        credential_scope,
        hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    ])
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, "s3")
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    out = {
        "Host": host,
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
    }
    if content_type:
        out["Content-Type"] = content_type
    return out


class DigitalOceanSpacesClient:
    """Zero-dependency HTTPS S3-compatible client for DigitalOcean Spaces."""

    def __init__(
        self,
        *,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str = "blr1",
        transport_fn: Optional[Callable[[str, str, Dict[str, str], bytes], Tuple[int, bytes]]] = None,
    ) -> None:
        self.access_key = (access_key or "").strip()
        self.secret_key = (secret_key or "").strip()
        self.bucket = (bucket or "").strip()
        self.region = (region or "blr1").strip().lower()
        self.endpoint = derive_spaces_endpoint(self.region)
        self.host = urllib.parse.urlparse(self.endpoint).hostname or f"{self.region}.digitaloceanspaces.com"
        self._transport_fn = transport_fn

    def _request(
        self,
        method: str,
        object_key: str = "",
        payload: bytes = b"",
        content_type: str = "",
        timeout: float = 15.0,
    ) -> Tuple[int, bytes]:
        if not self.access_key or not self.secret_key or not self.bucket:
            raise ValueError("Spaces access_key, secret_key, and bucket are required.")
        clean_obj = object_key.lstrip("/")
        quoted_bucket = urllib.parse.quote(self.bucket, safe="")
        canonical_uri = f"/{quoted_bucket}" + (f"/{urllib.parse.quote(clean_obj, safe='/')}" if clean_obj else "")
        url = f"{self.endpoint}{canonical_uri}"
        headers = build_sigv4_headers(
            method=method,
            host=self.host,
            canonical_uri=canonical_uri,
            region=self.region,
            access_key=self.access_key,
            secret_key=self.secret_key,
            payload=payload,
            content_type=content_type,
        )
        if self._transport_fn is not None:
            return self._transport_fn(method, url, headers, payload)
        req = urllib.request.Request(
            url,
            data=payload if method in ("PUT", "POST") else None,
            headers=headers,
            method=method,
        )
        try:
            with urlopen_same_origin(req, timeout=timeout, context=get_secure_ssl_context()) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except urllib.error.HTTPError as he:
            return int(he.code), he.read() if he.fp else b""

    def test_connection(self) -> Dict[str, Any]:
        """Pings the configured bucket via signed `HEAD /{bucket}`."""
        t0 = time.monotonic()
        try:
            status, _ = self._request("HEAD", "", timeout=10.0)
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            if 200 <= status < 300:
                return {
                    "ok": True,
                    "status": "connected",
                    "latency_ms": latency_ms,
                    "endpoint": self.endpoint,
                    "message": f"Connected to Spaces bucket `{self.bucket}` ({self.region}) in {latency_ms} ms.",
                }
            return {
                "ok": False,
                "status": "invalid" if status in (401, 403) else "offline",
                "latency_ms": latency_ms,
                "endpoint": self.endpoint,
                "message": f"Spaces returned HTTP {status} for bucket `{self.bucket}`.",
            }
        except Exception as exc:
            return {
                "ok": False,
                "status": "offline",
                "latency_ms": int(round((time.monotonic() - t0) * 1000)),
                "endpoint": self.endpoint,
                "message": f"Spaces connection error: {type(exc).__name__}",
            }

    def upload_bytes(self, object_key: str, data: bytes, *, content_type: str = "application/octet-stream") -> bool:
        status, _ = self._request("PUT", object_key, payload=data, content_type=content_type, timeout=30.0)
        return 200 <= status < 300

    def download_bytes(self, object_key: str) -> Optional[bytes]:
        status, body = self._request("GET", object_key, timeout=30.0)
        return body if 200 <= status < 300 else None
