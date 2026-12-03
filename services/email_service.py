"""
services/email_service.py
-------------------------
Phase 11: Pluggable Email Delivery Service for 6-Digit Verification Codes (OTP).

- `EmailSender` protocol/base class (`send_verification_code`)
- `SmtpEmailSender` using stdlib `smtplib` + `ssl` (STARTTLS / SSL) configured via:
    LOCALAI_SMTP_HOST, LOCALAI_SMTP_PORT (default 587), LOCALAI_SMTP_USER,
    LOCALAI_SMTP_PASSWORD, LOCALAI_SMTP_FROM
- `InMemoryEmailSender` for 100% offline unit testing
- `build_email_sender()` factory that returns `SmtpEmailSender` when configured or
  raises `EmailConfigError` with clear instructions when SMTP is not configured.

Never logs OTP codes or SMTP passwords. 100% pure-Python — zero PySide6 or `ui/` imports.
"""

from __future__ import annotations

import os
import smtplib
import ssl
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Dict, List, Optional, Protocol, runtime_checkable


class EmailConfigError(RuntimeError):
    """Raised when SMTP email delivery is required but not configured."""


class EmailDeliveryError(RuntimeError):
    """Raised when sending an email fails at the transport layer."""


@runtime_checkable
class EmailSender(Protocol):
    def send_verification_code(
        self,
        to_email: str,
        full_name: str,
        code: str,
        expires_minutes: int = 15,
    ) -> None: ...


class SmtpEmailSender:
    """Stdlib smtplib + STARTTLS/SSL email sender configured strictly via env vars."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 587,
        username: str = "",
        password: str = "",
        from_addr: str = "",
        timeout: float = 15.0,
    ) -> None:
        self.host = (host or "").strip()
        self.port = int(port or 587)
        self.username = (username or "").strip()
        self.password = password or ""
        self.from_addr = (from_addr or self.username or "noreply@localhost").strip()
        self.timeout = max(3.0, float(timeout))
        if not self.host:
            raise EmailConfigError("LOCALAI_SMTP_HOST is required for SMTP email delivery.")

    def send_verification_code(
        self,
        to_email: str,
        full_name: str,
        code: str,
        expires_minutes: int = 15,
    ) -> None:
        msg = EmailMessage()
        msg["Subject"] = "Your Local AI Document System Verification Code"
        msg["From"] = self.from_addr
        msg["To"] = to_email
        greeting = (full_name or "there").strip()
        msg.set_content(
            f"Hello {greeting},\n\n"
            f"Your 6-digit email verification code is: {code}\n\n"
            f"This code expires in {int(expires_minutes)} minutes and can only be used once.\n"
            "If you did not request this account, you can safely ignore this email.\n"
        )
        ctx = ssl.create_default_context()
        try:
            if self.port == 465:
                with smtplib.SMTP_SSL(self.host, self.port, timeout=self.timeout, context=ctx) as server:
                    if self.username and self.password:
                        server.login(self.username, self.password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(self.host, self.port, timeout=self.timeout) as server:
                    server.ehlo()
                    server.starttls(context=ctx)
                    server.ehlo()
                    if self.username and self.password:
                        server.login(self.username, self.password)
                    server.send_message(msg)
        except Exception as exc:
            raise EmailDeliveryError(f"Failed to send verification email via SMTP: {type(exc).__name__}") from exc


@dataclass
class InMemoryEmailSender:
    """Offline test double storing sent verification codes in memory."""

    sent: List[Dict[str, object]] = field(default_factory=list)

    def send_verification_code(
        self,
        to_email: str,
        full_name: str,
        code: str,
        expires_minutes: int = 15,
    ) -> None:
        self.sent.append({
            "to_email": to_email,
            "full_name": full_name,
            "code": code,
            "expires_minutes": int(expires_minutes),
        })


def is_smtp_configured() -> bool:
    return bool(os.environ.get("LOCALAI_SMTP_HOST", "").strip())


def build_email_sender() -> SmtpEmailSender:
    """
    Constructs `SmtpEmailSender` from environment variables:
      LOCALAI_SMTP_HOST, LOCALAI_SMTP_PORT (default 587),
      LOCALAI_SMTP_USER, LOCALAI_SMTP_PASSWORD, LOCALAI_SMTP_FROM
    Raises `EmailConfigError` if `LOCALAI_SMTP_HOST` is not set.
    """
    host = os.environ.get("LOCALAI_SMTP_HOST", "").strip()
    if not host:
        raise EmailConfigError(
            "Email verification is not configured on this server. "
            "Set LOCALAI_SMTP_HOST (and LOCALAI_SMTP_PORT, LOCALAI_SMTP_USER, LOCALAI_SMTP_PASSWORD, LOCALAI_SMTP_FROM) "
            "or ask an administrator to enable Google Sign-In."
        )
    raw_port = os.environ.get("LOCALAI_SMTP_PORT", "587").strip()
    try:
        port = int(raw_port)
    except ValueError:
        port = 587
    return SmtpEmailSender(
        host=host,
        port=port,
        username=os.environ.get("LOCALAI_SMTP_USER", "").strip(),
        password=os.environ.get("LOCALAI_SMTP_PASSWORD", ""),
        from_addr=os.environ.get("LOCALAI_SMTP_FROM", "").strip(),
    )
