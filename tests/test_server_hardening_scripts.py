"""
tests/test_server_hardening_scripts.py
--------------------------------------
Offline checks for the production-exposure tooling: systemd units, scripts/harden_exposure.sh
and scripts/deploy_remote.sh. Nothing here touches the network, nginx, ufw or systemd.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_HARDEN = _ROOT / "scripts" / "harden_exposure.sh"
_DEPLOY = _ROOT / "scripts" / "deploy_remote.sh"
_UNITS = [
    _ROOT / "scripts" / "localai-streamlit-gpu.service",
    _ROOT / "scripts" / "localai-streamlit.service",
]

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


def _bash(cmd: str, **env: str) -> subprocess.CompletedProcess:
    import os

    e = dict(os.environ)
    e.update(env)
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=e, timeout=60)


@pytest.mark.parametrize("unit", _UNITS, ids=lambda p: p.name)
def test_units_bind_address_is_configurable_and_defaults_to_current_behaviour(unit: Path):
    text = unit.read_text(encoding="utf-8")
    # Default must stay 0.0.0.0 so syncing the unit never silently locks users out before HTTPS exists.
    assert 'Environment="LOCALAI_BIND_ADDRESS=0.0.0.0"' in text
    exec_line = next(l for l in text.splitlines() if l.startswith("ExecStart="))
    assert "--server.address ${LOCALAI_BIND_ADDRESS}" in exec_line
    assert "--server.address 0.0.0.0" not in exec_line


@pytest.mark.parametrize("script", [_HARDEN, _DEPLOY], ids=lambda p: p.name)
def test_scripts_parse(script: Path):
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0


@pytest.mark.parametrize("script", [_HARDEN, _DEPLOY], ids=lambda p: p.name)
def test_no_pipe_into_grep_q_under_pipefail(script: Path):
    """`cmd | grep -q` exits early -> SIGPIPE -> spurious failure under `set -o pipefail`."""
    offenders = [
        l.strip() for l in script.read_text(encoding="utf-8").splitlines()
        if re.search(r"\|\s*grep\s+-[A-Za-z]*q", l) and not l.lstrip().startswith("#")
    ]
    assert offenders == []


def _render(stage: str, **env: str) -> str:
    r = _bash(f'source "{_HARDEN}"; DOMAIN=app.example.com; MAX_UPLOAD_MB=200; APP_PORT=8501; '
              f'WEBROOT=/var/www/html; render_nginx_conf {stage}', **env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_rendered_https_config_has_required_protections():
    conf = _render("https", LOCALAI_NO_IPV6="1")
    for needle in (
        "proxy_pass http://127.0.0.1:8501;",
        "proxy_set_header Upgrade $http_upgrade;",
        "proxy_set_header Connection $localai_connection_upgrade;",
        "return 301 https://$host$request_uri;",
        'add_header Referrer-Policy "no-referrer" always;',
        "client_max_body_size 200m;",
        "ssl_protocols TLSv1.2 TLSv1.3;",
        "/etc/letsencrypt/live/app.example.com/fullchain.pem",
    ):
        assert needle in conf, needle
    assert "[::]" not in conf  # hosts without IPv6 must not get IPv6 listeners


@pytest.mark.parametrize("stage", ["http", "https"])
def test_access_log_never_records_query_strings(stage: str):
    """The resume token travels in ?sid=...; the default nginx log format would write it to disk."""
    conf = _render(stage, LOCALAI_NO_IPV6="1")
    assert "log_format localai_noargs" in conf
    fmt = conf.split("log_format localai_noargs", 1)[1].split(";", 2)[0] + conf.split("log_format localai_noargs", 1)[1].split(";", 2)[1]
    assert "$uri" in fmt and "$request_uri" not in fmt and "$request " not in fmt and "$args" not in fmt
    assert conf.count("access_log /var/log/nginx/localai.access.log localai_noargs;") == conf.count("server_name ")


def test_rendered_http_stage_keeps_site_reachable_and_serves_acme():
    conf = _render("http", LOCALAI_NO_IPV6="1")
    assert "location /.well-known/acme-challenge/" in conf
    assert "proxy_pass http://127.0.0.1:8501;" in conf
    assert "ssl_certificate" not in conf


def test_dry_run_prints_every_stage_and_changes_nothing():
    r = _bash(f'bash "{_HARDEN}" --domain app.example.com --close-8501 --restrict-8501-to 10.0.0.0/16 --dry-run')
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "certbot certonly" in out
    assert "stage: http" in out and "stage: https" in out
    assert "LOCALAI_BIND_ADDRESS=127.0.0.1" in out and "auto-rollback" in out


@pytest.mark.parametrize(
    "args",
    [
        "--dry-run",                                   # missing domain
        "--domain 'a;rm -rf /' --dry-run",             # injection-looking domain
        "--domain app.example.com --max-upload-mb x --dry-run",
        "--domain app.example.com --restrict-8501-to '192.0.2.4;ls' --dry-run",
        "--domain app.example.com --service 'bad name' --dry-run",
        "--domain app.example.com --bogus --dry-run",
    ],
)
def test_bad_arguments_are_rejected(args: str):
    r = _bash(f'bash "{_HARDEN}" {args}')
    assert r.returncode != 0
