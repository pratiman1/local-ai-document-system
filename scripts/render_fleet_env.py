#!/usr/bin/env python3
"""
Renders the fleet configuration (account identifiers that must not live in the public repo) from the
environment into KEY=VALUE lines, validating every value. Used by .github/workflows/cd.yml: the values come
from GitHub repository *variables* (Settings -> Secrets and variables -> Actions -> Variables), are validated
here, and are merged into /etc/localai/fleet.env on the server by scripts/sync_fleet_env.sh.

    python3 scripts/render_fleet_env.py            # prints lines to stdout, notes to stderr
    exit 0  = ok (possibly nothing to write)       exit 2 = a provided value is invalid (deploy must stop)

Only stdlib. Never prints secrets (none are handled here; these are identifiers).
"""

from __future__ import annotations

import ipaddress
import os
import re
import sys
from typing import Callable, Dict, List, Tuple

_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_KEY_ID = re.compile(r"^(?:\d{1,12}|[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){15,31})$")
_HOST = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")
_NAME = re.compile(r"^[A-Za-z0-9._-]{1,255}$")


def _digits(v: str) -> bool:
    return bool(re.fullmatch(r"\d{1,12}", v))


def _ipv4(v: str) -> bool:
    try:
        return isinstance(ipaddress.ip_address(v), ipaddress.IPv4Address)
    except ValueError:
        return False


def _key_ids(v: str) -> bool:
    items = [i for i in v.replace(",", " ").split() if i]
    return bool(items) and all(_KEY_ID.fullmatch(i) for i in items)


# name -> (validator, required for the GPU fleet / NyayaFlow features)
SPEC: Dict[str, Tuple[Callable[[str], bool], bool]] = {
    "LOCALAI_NODE1_DROPLET_ID": (_digits, True),
    "LOCALAI_NODE1_PUBLIC_IP": (_ipv4, True),
    "LOCALAI_FLEET_SSH_KEY_IDS": (_key_ids, True),
    "LOCALAI_NYAYAFLOW_VPC_UUID": (lambda v: bool(_UUID.fullmatch(v)), True),
    "LOCALAI_H100_SNAPSHOT_NAME": (lambda v: bool(_NAME.fullmatch(v)), True),
    "LOCALAI_NYAYAFLOW_DROPLET_ID": (_digits, False),
    "LOCALAI_NYAYAFLOW_HOST": (lambda v: bool(_HOST.fullmatch(v)) or _ipv4(v), False),
}


def render(env: Dict[str, str]) -> Tuple[List[str], List[str], List[str]]:
    """Returns (lines, invalid_names, missing_required_names)."""
    lines: List[str] = []
    invalid: List[str] = []
    missing: List[str] = []
    for name, (check, required) in SPEC.items():
        raw = (env.get(name) or "").strip()
        if not raw:
            if required:
                missing.append(name)
            continue
        if not check(raw):
            invalid.append(name)
            continue
        lines.append(f"{name}={raw}")
    return lines, invalid, missing


def main() -> int:
    lines, invalid, missing = render(dict(os.environ))
    if invalid:
        print("ERROR: invalid value for: " + ", ".join(invalid) + " (values are not echoed). Fix the GitHub variable.", file=sys.stderr)
        return 2
    if missing:
        print(
            "NOTE: not set as GitHub variables (existing server values are left untouched; GPU fleet / NyayaFlow features "
            "that need them stay refused until set): " + ", ".join(missing),
            file=sys.stderr,
        )
    for ln in lines:
        print(ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
