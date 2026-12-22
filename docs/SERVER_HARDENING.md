# Server exposure hardening (HTTPS, loopback bind, non-root)

Status of the production service before this change: Streamlit listened on `0.0.0.0:8501` over plain HTTP,
as `root`. Logins, uploaded documents and the `?sid=` resume token all crossed the internet unencrypted.

## What is automated: `scripts/harden_exposure.sh`

Run **on the server, as root**. Needs a DNS `A` record for the domain pointing at the server first.

```bash
# 1. Preview. Changes nothing.
bash scripts/harden_exposure.sh --domain app.example.com --dry-run

# 2. Add HTTPS. The site stays reachable on :8501 and on the domain.
bash scripts/harden_exposure.sh --domain app.example.com --email you@example.com

# 3. Open https://app.example.com in a browser, log in, upload a small file.

# 4. Only then, stop listening on the public interface.
bash scripts/harden_exposure.sh --domain app.example.com --close-8501
#    keep VPC access (e.g. a NyayaFlow node) instead of closing it for everyone:
#    ... --restrict-8501-to 10.116.0.0/20
```

Order is deliberate and each stage is a gate: nothing is closed until `https://<domain>/_stcore/health` answers
through nginx. If the loopback bind fails its health check, the drop-in is removed and the service restarted.
Re-running is safe.

**Before step 4**, install the updated unit so it understands `LOCALAI_BIND_ADDRESS`
(`SYNC_UNIT=1` makes `scripts/deploy_remote.sh` copy it), then `systemctl daemon-reload`.
The unit defaults to `0.0.0.0`, so installing it alone changes nothing.

**Undo step 4:** `rm /etc/systemd/system/localai-streamlit.service.d/10-loopback.conf && systemctl daemon-reload && systemctl restart localai-streamlit`.

### Things to check after enabling HTTPS
- `GOOGLE_OAUTH_REDIRECT_URI` (if Google sign-in is used) must be updated to `https://<domain>` in the app environment
  **and** in the Google Cloud console.
- Anything that talks to `http://<ip>:8501` directly stops working after `--close-8501`. In this repo that is only
  the NyayaFlow studio link (`services/nyayaflow_fleet_controller.py`, `web_app.py`); use `--restrict-8501-to` for the VPC range
  if another node needs direct access.
- DigitalOcean Cloud Firewall: allow only 22/80/443 from the internet. `ufw` is host-level; the Cloud Firewall is the
  stronger layer. `scripts/do_cloud_orchestrator.sh` and `services/do_api_client.py` still open 8501 for new droplets.
- Raise HSTS from the initial one day to a year once HTTPS is confirmed permanent.

## What is deliberately NOT automated: running as non-root

The app runs as `root` and uses `/root/local-ai-document-system`. Moving it is a data migration on a live
multi-tenant server (SQLite WAL files, the vault, model caches, GPU access, Ollama control), so it should be a planned
change with a backup, not a script that runs on a deploy. Suggested steps:

1. Back up `storage/`, `data/`, `*.db*` and the environment file. Stop the service.
2. `useradd --system --create-home --shell /usr/sbin/nologin localai`; add it to the `video`/`render` groups if the GPU needs it.
3. Move (or bind-mount) the project to `/opt/local-ai-document-system`; `chown -R localai:localai`; `chmod 700` the storage and vault paths.
4. Update `WorkingDirectory` / `ExecStart` paths, add `User=localai`, then add the sandbox options:
   `NoNewPrivileges=true`, `ProtectSystem=full`, `ProtectHome=true`, `ReadWritePaths=<storage and data dirs>`.
   Add them one at a time and watch `journalctl`; `PrivateTmp=true` can break code that shares `/tmp/klingua_*` between processes.
5. Install `scripts/sudoers_localai_ollama.tmpl` (limited `systemctl start|stop|restart ollama`) so the app can still manage Ollama.
   Note `NoNewPrivileges=true` blocks `sudo`; choose one or run Ollama control through a small root-owned helper.
6. `deploy_remote.sh` uses `git`/`pip`/`systemctl` in `DEPLOY_PATH`; change `DEPLOY_PATH`/`DEPLOY_USER` and give that user the same limited sudoers rule for restarting `localai-streamlit`.
7. Rollback: restore the old unit and start it; the old path is untouched until you delete it.
