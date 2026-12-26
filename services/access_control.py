"""
services/access_control.py
--------------------------
Which app modules a role may use, and the input rules for accounts and roles.

`admin` always has every module. `member` and `clerk` are built in and have every
module until an administrator narrows them. Other roles are created by an
administrator with an explicit module list. A role that is not known has no modules.

Pure Python: no Streamlit and no `ui/` imports.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Tuple

ADMIN_ROLE = "admin"
BUILTIN_ROLES: Tuple[str, ...] = (ADMIN_ROLE, "member", "clerk")

# (module key, label). The keys are the app's tab keys.
MODULES: Tuple[Tuple[str, str], ...] = (
    ("translate", "📖 Translate & Convert"),
    ("word", "📝 Page Editing Studio"),
    ("ai_corr", "🤖 AI Correction & Editorial Studio"),
    ("nyayaflow", "⚖️ NyayaFlow AI"),
    ("invoiceflow", "🧾 InvoiceFlow AI"),
    ("books", "📚 Book Library"),
    ("history", "🕘 My History"),
)
MODULE_KEYS: Tuple[str, ...] = tuple(key for key, _ in MODULES)
MODULE_LABELS = dict(MODULES)

# Background job `module` value -> the app module a user needs to start or resume it.
JOB_MODULES = {"translator": "translate", "studio_proofread": "word"}

# Names NyayaFlow reads as legal personas, or other code uses as placeholders.
_RESERVED_ROLE_NAMES = frozenset(
    {
        "user", "system", "root", "anonymous", "client", "munshi", "court_clerk",
        "managing_partner", "senior_advocate", "junior_associate", "system_admin",
    }
)
_ROLE_RE = re.compile(r"^[a-z][a-z0-9_-]{1,29}$")

_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,39}$")
_EMAIL_LOCAL_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+/=?^_{|}~.-]{1,64}$")
_EMAIL_LABEL_RE = re.compile(r"^(?!-)[^\W_](?:(?:[^\W_]|-){0,61}[^\W_])?$")

PASSWORD_MIN = 8
PASSWORD_MAX = 256
_COMMON_PASSWORD_WORDS = frozenset(
    {"password", "passw0rd", "p@ssword", "p@ssw0rd", "welcome", "qwerty", "letmein", "changeme", "iloveyou", "admin"}
)

# Text direction overrides can make one name display as another.
_BIDI_CONTROLS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_MARKUP_CHARS = frozenset("<>[]`\\|")
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~$:])")


class ValidationError(ValueError):
    """A value typed by a user breaks an input rule."""


def validate_username(raw: str) -> str:
    value = (raw or "").strip()
    if not _USERNAME_RE.fullmatch(value):
        raise ValidationError(
            "Username must be 3–40 characters (letters, digits, '_', '-', '.') and start with a letter or digit."
        )
    return value


def validate_email(raw: str) -> str:
    value = (raw or "").strip().lower()
    local, at, domain = value.partition("@")
    labels = domain.split(".")
    ok = (
        bool(at)
        and len(value) <= 254
        and _EMAIL_LOCAL_RE.fullmatch(local) is not None
        and not local.startswith(".")
        and not local.endswith(".")
        and ".." not in local
        and len(labels) >= 2
        and all(_EMAIL_LABEL_RE.fullmatch(label) for label in labels)
    )
    if not ok:
        raise ValidationError("Please enter a valid email address.")
    return value


def validate_full_name(raw: str, *, fallback: str = "") -> str:
    value = " ".join((raw or "").split()) or fallback
    if len(value) > 120:
        raise ValidationError("Full name is too long (maximum 120 characters).")
    if any(ch in _MARKUP_CHARS or ch in _BIDI_CONTROLS or unicodedata.category(ch) == "Cc" for ch in value):
        raise ValidationError("Full name contains characters that are not allowed (such as < > [ ] ` \\ |).")
    return value


def validate_password_strength(password: str, *, username: str = "", email: str = "") -> None:
    if not isinstance(password, str) or len(password) < PASSWORD_MIN:
        raise ValidationError(f"Password must be at least {PASSWORD_MIN} characters long.")
    if len(password) > PASSWORD_MAX:
        raise ValidationError(f"Password is too long (maximum {PASSWORD_MAX} characters).")
    if not (any(c.islower() for c in password) and any(c.isupper() for c in password) and any(c.isdigit() for c in password)):
        raise ValidationError("Password needs an upper-case letter, a lower-case letter and a digit.")
    # "Jane2026!" for user jane, or "Password123", is guessed first.
    end = len(password)
    while end and not password[end - 1].isalpha():
        end -= 1
    core = password[:end].lower()
    local = (email or "").partition("@")[0]
    if core in _COMMON_PASSWORD_WORDS:
        raise ValidationError("That password is too common. Choose another one.")
    if core and core in {(username or "").strip().lower(), local.strip().lower()}:
        raise ValidationError("Password must not be just your username or email with digits added.")


def validate_role_name(raw: str) -> str:
    value = (raw or "").strip().lower()
    if not _ROLE_RE.fullmatch(value):
        raise ValidationError(
            "Role name must be 2–30 characters: lower-case letters, digits, '_' or '-', starting with a letter."
        )
    if value in BUILTIN_ROLES or value in _RESERVED_ROLE_NAMES:
        raise ValidationError(f"'{value}' is a reserved role name.")
    return value


def clean_modules(modules: Iterable[str]) -> List[str]:
    wanted = {str(m).strip().lower() for m in (modules or [])}
    unknown = wanted - set(MODULE_KEYS)
    if unknown:
        raise ValidationError(f"Unknown module(s): {', '.join(sorted(unknown))}.")
    if not wanted:
        raise ValidationError("Choose at least one module for the role.")
    return [key for key in MODULE_KEYS if key in wanted]


def md_escape(value: object) -> str:
    """Shows a stored value as plain text inside Streamlit markdown."""
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", str(value or ""))
