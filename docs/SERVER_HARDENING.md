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

## Admin vault encryption (what changed and what to know before deploying)

- **Server mode now requires `cryptography` (AES-256-GCM).** `requirements-server.txt` includes it and
  `deploy_remote.sh` installs it before restarting. If it is missing the app fails its health check and the deploy rolls back
  with a clear message. Temporary, deliberate downgrade only: `LOCALAI_ALLOW_STDLIB_VAULT=1`.
- **Automatic upgrade of existing data.** On first start, any legacy `v1:hmac_ctr:` credential is re-encrypted to AES-256-GCM
  (audit-logged as `VAULT_REENCRYPTED_AESGCM`). Nothing to do; it is idempotent and safe with several processes.
- **Lost-key guard.** If `admin_vault.db` holds credentials but the master key file cannot be found, the vault raises
  instead of silently creating a new key (which would make every stored credential unreadable). Typical cause: the
  service now runs as a different user, so `~/.localai_secrets` is a different directory. Fix by restoring the key or by setting
  `LOCALAI_VAULT_KEY_PATH`. `LOCALAI_VAULT_ALLOW_NEW_KEY=1` exists only for deliberately abandoning old credentials.
  **Back up `~/.localai_secrets/vault.master.key` somewhere separate from the droplet.** Without it the vault cannot be recovered.
- **Key file safety.** Created atomically with mode 0600 from the first byte (two processes starting together can no longer end
  up with different keys); an empty or truncated key file is now an error instead of a publicly guessable key.
- **`VAULT_MASTER_KEY` as a passphrase** is now stretched with PBKDF2 (600k iterations) instead of one SHA-256. Existing data
  encrypted the old way still opens and is re-encrypted. Best practice is still a random 32-byte key:
  `python -c "import secrets,base64;print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())"`.
- **Undecryptable credentials are logged** (`Vault credential '<name>' cannot be decrypted ...`, key name only) instead of silently
  reading as empty.
- **Session signing key** (`storage/.session_hmac.key`) is now created 0600 without a brief world-readable window, and without the
  same multi-process race. Existing key files keep working, so nobody is logged out.

## Resume token in the URL (`?sid=`)

The F5 resume token is HMAC-signed with a 24 h expiry but is still a bearer credential in the address bar. nginx's access log is now
written without query strings (`log_format localai_noargs`), so tokens do not land on disk there. nginx's *error* log can still
contain the full request line on upstream errors; keep `/var/log/nginx` root-only (default) and rotate it. The real fix is to move
the token into a cookie, which is an app change tracked separately.

## Server addresses and identifiers in a public repo

Real IPs no longer appear in code, unit files, docs or test fixtures (`tests/test_no_hardcoded_server_ips.py` fails CI if a
globally routable IPv4 is committed; fixtures use RFC 5737 documentation ranges).

- `LOCALAI_NODE1_PUBLIC_IP` (the protected controller the ephemeral-GPU manager must never delete) is now read from the
  environment. Template: `scripts/fleet.env.example` -> `/etc/localai/fleet.env` (root-only). **Set it to the current production
  controller (the H100 droplet).** The old default was the retired CPU VPS. If it is unset the delete gate logs a warning and relies on
  the droplet-id, tag and name checks.
- `scripts/localai-gpu-watchdog.service` now loads `EnvironmentFile=-/etc/localai/fleet.env`. The unit installed on the droplet is
  not changed until you copy it; until then the old literal values keep working. Create the env file **before** reinstalling the unit.
- Removing an address from the current files does **not** remove it from git history or from anyone who already cloned the repo. Treat
  the old addresses as known to attackers: keep SSH key-only (`PasswordAuthentication no`), restrict 22/8501 in the DigitalOcean Cloud
  Firewall, and consider a DigitalOcean Reserved IP so the public address can be swapped without rebuilding. Rewriting history needs a
  force-push to the public repo and is deliberately not done here.
- Still in code and not addressed here (identifiers, not credentials, but they help target an account): the H100 snapshot name in
  `services/do_api_client.py`.

## Protected controller droplet id is configuration, not code

The Node 1 droplet id used to be the default of `LOCALAI_NODE1_DROPLET_ID` in `web_app.py`, `scripts/run_gpu_orphan_watchdog.py` and
`services/nyayaflow_fleet_controller.py`. It is now read only from the environment (`/etc/localai/fleet.env`, template
`scripts/fleet.env.example`). **Set it before deploying this change**, in the file loaded by both `localai-streamlit.service` and
`localai-gpu-watchdog.service`. When it is missing:
- NyayaFlow **OFF** (`power_off`/`shutdown`) is refused with a clear error (fail closed; it is recorded as an incident, nothing is powered off);
  NyayaFlow **ON** (`power_on`) keeps working.
- The orphan watchdog prints `LOCALAI_NODE1_DROPLET_ID_not_set_or_not_numeric` and exits 2 (systemd shows the unit failed) instead of sweeping.
- Ephemeral-GPU destroy was already fail-closed.
Use the id of the CURRENT production controller. The old value is still in git history; treat it as public.

## SSH key ids and NyayaFlow VPC are configuration, not code

`LOCALAI_FLEET_SSH_KEY_IDS` (comma separated DigitalOcean key ids or fingerprints; `doctl compute ssh-key list`) and
`LOCALAI_NYAYAFLOW_VPC_UUID` (`doctl vpcs list`) replace the literals that were in `services/`. Put them in `/etc/localai/fleet.env`
(template: `scripts/fleet.env.example`) **before deploying**. When missing, creating an ephemeral H100 worker or NyayaFlow Node 3 is refused
with an error naming the variable (a droplet without SSH keys gets a root password by email; Node 3 without the VPC would land away from the
controller). Existing droplets, power on/off and the watchdog are unaffected. Old ids remain in git history; treat them as public.

## Outbound HTTP: redirects are no longer followed blindly

`urllib.request.urlopen` follows redirects and re-sends the original headers (including `Authorization`) to the redirect target. For the
"loopback-only" calls (Ollama, IndicTrans bridge, microservices) that let any process on that port bounce the request to an internal
address; for provider calls it could forward a bearer token to another host. All outbound calls now go through `services/safe_http.py`:
`urlopen_no_redirect` (default; a redirect surfaces as an ordinary `HTTPError` 30x) and `urlopen_same_origin` (DigitalOcean Spaces only).
`tests/test_safe_http.py` fails CI if a new bare `urllib.request.urlopen(` appears. `services/ai_provider.py` already blocks redirects and pins
the resolved IP in server mode; its desktop-mode path still uses stock `urlopen` and is unchanged.
If an admin-configured provider base URL used to work only because of a redirect (for example `http://` -> `https://`), it now fails
with HTTP 301/308: use the final `https://` URL.

## Session token no longer in the URL (server mode)

The F5/restart resume token used to be copied into `?sid=` as well as the `localai_sid` cookie. A URL is copied, bookmarked, sent in Referer
headers and kept in browser and proxy history, so in server mode the token is no longer written to the URL, a `?sid=` already present is
ignored and removed, and sessions restore from the cookie only. Desktop mode (single user, loopback) is unchanged.
Override with `LOCALAI_URL_RESUME_TOKEN=1` (allow) or `0` (block).
Effects: old bookmarks with `?sid=` no longer log you in (sign in once; the cookie then handles refreshes). Tokens already written to nginx/proxy
logs before PR #4's `localai_noargs` log format are valid for up to 24 h: sign everyone out once after deploying (restart is not enough; revoke
sessions) if old logs may have been shared.
Remaining limit: the cookie is set from JavaScript (Streamlit cannot set HttpOnly cookies), so an XSS bug could read it; it is SameSite=Strict and Secure over HTTPS.
