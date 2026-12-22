"""
tests/test_no_hardcoded_server_ips.py
-------------------------------------
This repository is public. Real server addresses must live in the service environment
(see scripts/fleet.env.example), never in code, unit files, docs or fixtures.

Fixtures must use documentation ranges (RFC 5737: 192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24),
private ranges, or another non-global address. Anything globally routable fails this test.
"""

from __future__ import annotations

import ipaddress
import re
import subprocess
from pathlib import Path
from typing import List, Tuple

_ROOT = Path(__file__).resolve().parent.parent
_TEXT_SUFFIXES = {".py", ".md", ".txt", ".yml", ".yaml", ".service", ".timer", ".sh", ".toml", ".cfg", ".ini",
                  ".json", ".conf", ".tmpl", ".example", ".env", ".html", ".js"}
_IPV4 = re.compile(r"(?<![\d.])((?:\d{1,3}\.){3}\d{1,3})(?![\d.])")

# Known-safe public literals: example.com (SSRF test fixtures).
_ALLOWED = {"93.184.216.34"}
# Section/version numbers in the proofreading tools (dotted quads such as 1.3.20.x) are not addresses.
_SKIP_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv", "tools", "storage", "models"}


def _candidate_files() -> List[Path]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=_ROOT, capture_output=True, text=True, timeout=30, check=True).stdout
        files = [_ROOT / line for line in out.splitlines() if line]
    except Exception:
        files = [p for p in _ROOT.rglob("*") if p.is_file()]
    keep = []
    for p in files:
        rel = p.relative_to(_ROOT)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() in _TEXT_SUFFIXES or p.name.endswith(".env.example"):
            keep.append(p)
    return keep


def _global_ips_in(text: str) -> List[Tuple[int, str]]:
    found = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for m in _IPV4.finditer(line):
            try:
                ip = ipaddress.ip_address(m.group(1))
            except ValueError:
                continue
            if ip.is_global and m.group(1) not in _ALLOWED:
                found.append((lineno, m.group(1)))
    return found


def test_no_globally_routable_ip_literals_are_committed():
    offenders = []
    for path in _candidate_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, ip in _global_ips_in(text):
            offenders.append(f"{path.relative_to(_ROOT)}:{lineno}: {ip}")
    assert not offenders, (
        "Real-looking public IPs found in a public repository. Move them to the service environment "
        "(scripts/fleet.env.example) or use RFC 5737 documentation addresses in fixtures:\n  "
        + "\n  ".join(offenders)
    )


def test_detector_catches_public_ips_and_ignores_safe_ranges():
    public = ".".join(["8", "8", "4", "4"])  # built at runtime so this file never contains a public literal itself
    assert _global_ips_in(f"host = '{public}'") == [(1, public)]
    for safe in ("203.0.113.9", "198.51.100.7", "192.0.2.1", "10.1.2.3", "192.168.0.1", "127.0.0.1",
                 "0.0.0.0", "169.254.169.254", "100.64.0.1", "93.184.216.34"):
        assert _global_ips_in(f"x {safe} y") == [], safe
    assert _global_ips_in("version " + ".".join(["1", "3", "20", "4", "5"])) == []  # five parts: not a dotted quad
