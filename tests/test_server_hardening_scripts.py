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


# ---- HTTPS step: HSTS flag, server_tokens, real nginx validation, post-run check, orchestrator ----

_ORCH = _ROOT / "scripts" / "do_cloud_orchestrator.sh"


def test_server_tokens_off_and_default_hsts_is_short():
    conf = _render("https", LOCALAI_NO_IPV6="1")
    assert "server_tokens off;" in conf
    assert 'Strict-Transport-Security "max-age=86400" always;' in conf


def test_hsts_max_age_flag_is_rendered_and_validated():
    r = _bash(f'source "{_HARDEN}"; DOMAIN=app.example.com; MAX_UPLOAD_MB=200; APP_PORT=8501; WEBROOT=/w; '
              f'HSTS_MAX_AGE=31536000; render_nginx_conf https', LOCALAI_NO_IPV6="1")
    assert 'max-age=31536000' in r.stdout
    ok = _bash(f'bash "{_HARDEN}" --domain app.example.com --hsts-max-age 007 --dry-run')
    assert ok.returncode == 0, ok.stderr
    for bad in ("abc", "-5", "63072001", "1;ls"):
        r = _bash(f'bash "{_HARDEN}" --domain app.example.com --hsts-max-age \'{bad}\' --dry-run')
        assert r.returncode != 0, bad


@pytest.mark.skipif(shutil.which("nginx") is None or shutil.which("openssl") is None, reason="nginx/openssl not installed")
@pytest.mark.parametrize("stage", ["http", "https"])
def test_rendered_config_passes_real_nginx_syntax_check(stage: str, tmp_path: Path):
    """Not a string match: the rendered file is loaded by the real nginx binary (`nginx -t`)."""
    conf = _render(stage, LOCALAI_NO_IPV6="1")
    key, crt = tmp_path / "k.pem", tmp_path / "c.pem"
    gen = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(crt),
                          "-days", "1", "-subj", "/CN=app.example.com"], capture_output=True, text=True)
    assert gen.returncode == 0, gen.stderr
    conf = (conf.replace("/etc/letsencrypt/live/app.example.com/fullchain.pem", str(crt))
                .replace("/etc/letsencrypt/live/app.example.com/privkey.pem", str(key))
                .replace("/var/log/nginx/localai.access.log", str(tmp_path / "access.log"))
                .replace("root /var/www/html;", f"root {tmp_path};")
                # `nginx -t` really binds its listeners; an unprivileged user (CI, laptops) cannot bind 80/443.
                # Only the port numbers change, so every directive is still parsed exactly as in production.
                .replace("listen 80;", "listen 18080;")
                .replace("listen 443 ssl http2;", "listen 18443 ssl http2;"))
    assert "listen 18080;" in conf and ("listen 18443 ssl http2;" in conf) == (stage == "https")
    site = tmp_path / "site.conf"
    site.write_text(conf)
    main = tmp_path / "nginx.conf"
    temps = " ".join(f"{d}_temp_path {tmp_path}/{d};" for d in ("client_body", "proxy", "fastcgi", "uwsgi", "scgi"))
    main.write_text(f"pid {tmp_path}/n.pid;\nerror_log {tmp_path}/error.log;\nevents {{}}\nhttp {{\n  {temps}\n  include {site};\n}}\n")
    r = subprocess.run(["nginx", "-t", "-c", str(main), "-p", str(tmp_path)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr


def _fake_curl(tmp_path: Path, http_head: str, https_head: str) -> str:
    (tmp_path / "http.txt").write_text(http_head)
    (tmp_path / "https.txt").write_text(https_head)
    curl = tmp_path / "curl"
    curl.write_text(f'#!/usr/bin/env bash\ncase "$*" in *"http://"*) cat "{tmp_path}/http.txt";; *) cat "{tmp_path}/https.txt";; esac\n')
    curl.chmod(0o755)
    return f'PATH="{tmp_path}:$PATH"'


def test_post_run_check_passes_on_a_good_site_and_warns_on_a_bad_one(tmp_path: Path):
    run = f'source "{_HARDEN}"; DOMAIN=app.example.com; DRY_RUN=false; HSTS_MAX_AGE=86400; verify_public_surface'
    good = _bash(f'{_fake_curl(tmp_path, "HTTP/1.1 301 Moved Permanently\r\nLocation: https://app.example.com/\r\n", "HTTP/2 200\r\nstrict-transport-security: max-age=86400\r\n")}; {run}')
    assert good.returncode == 0 and "redirects to HTTPS" in good.stdout and "HSTS header present" in good.stdout
    assert "WARNING" not in good.stderr
    bad = _bash(f'{_fake_curl(tmp_path, "HTTP/1.1 200 OK\r\n", "HTTP/2 200\r\n")}; {run}')
    assert bad.returncode == 0, "self-check must warn, never fail the run"
    assert "did not answer with a redirect" in bad.stderr and "no Strict-Transport-Security" in bad.stderr


def test_new_droplets_do_not_open_plain_http_8501_by_default():
    text = _ORCH.read_text(encoding="utf-8")
    assert "ports:8501" in text and 'LOCALAI_OPEN_8501:-0}" == "1"' in text
    # the only 8501 firewall opens left are behind the explicit opt-in
    assert "ufw allow 8501/tcp" in text and text.count("LOCALAI_OPEN_8501") >= 3
    r = _bash(f'bash "{_ORCH}" provision-firewall --dry-run')
    assert r.returncode == 0, r.stderr
    assert "ports:443" in r.stdout and "8501" not in r.stdout.split("--outbound-rules")[0]
    r = _bash(f'LOCALAI_OPEN_8501=1 bash "{_ORCH}" provision-firewall --dry-run')
    assert "ports:8501" in r.stdout.split("--outbound-rules")[0]


def test_orchestrator_configure_ssl_delegates_to_the_hardened_script():
    text = _ORCH.read_text(encoding="utf-8")
    assert "harden_exposure.sh" in text
    assert "certbot --nginx" not in text and 'Connection "upgrade"' not in text, "legacy weaker nginx config must be gone"
    r = _bash(f'bash "{_ORCH}" configure-ssl --domain app.example.com --dry-run')
    assert r.returncode == 0, r.stderr
    assert "stage: https" in r.stdout and "certbot certonly" in r.stdout
    assert _bash(f'bash "{_ORCH}" configure-ssl --dry-run').returncode == 16


def test_active_ufw_does_not_silently_abort_the_script(tmp_path: Path):
    """Regression: `sshd -T | awk '...; exit'` died of SIGPIPE (status 141) under `set -o pipefail`, so on any
    host with an active ufw the script stopped silently after the HTTPS check -- before the firewall and
    --close-8501 stages -- and the operator believed they had run."""
    (tmp_path / "ufw").write_text('#!/usr/bin/env bash\necho "Status: active"\n')
    # Real `sshd -T` prints ~100 lines; make it big enough to still be writing when awk exits.
    (tmp_path / "sshd").write_text('#!/usr/bin/env bash\necho "port 22"\nyes "filler 1" | head -c 400000\n')
    for name in ("ufw", "sshd"):
        (tmp_path / name).chmod(0o755)
    r = _bash(
        f'PATH="{tmp_path}:$PATH"; bash "{_HARDEN}" --domain app.example.com --close-8501 --dry-run; echo "exit=$?"'
    )
    assert "exit=0" in r.stdout, f"script aborted early:\n{r.stdout[-600:]}\n{r.stderr[-300:]}"
    assert "ufw allow 80/tcp" in r.stdout
    assert "10-loopback.conf" in r.stdout
    assert "Done." in r.stdout
