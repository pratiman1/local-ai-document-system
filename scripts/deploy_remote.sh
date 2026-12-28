#!/usr/bin/env bash
# ==============================================================================
# Safe remote deploy for the Streamlit web app. Runs ON the server (streamed over
# SSH by .github/workflows/cd.yml, or run by hand:  bash scripts/deploy_remote.sh ...).
#
# Usage: deploy_remote.sh <app_dir> <branch> <service> [target_sha]
#
# <app_dir> is either a git checkout, or a release-folder layout (current -> releases/<sha>, shared/), which needs
# REPO_URL in the environment.
#
# Guarantees:
#   * refuses to deploy over uncommitted tracked changes
#   * refuses to restart the app while a translation is running (DEPLOY_OVER_RUNNING_JOBS=1 overrides)
#   * deploys an exact commit (fast-forward only), never "whatever is newest"
#   * refuses to replace the live version with an older one (DEPLOY_OLDER_VERSION=1 overrides)
#   * installs dependencies under a constraints file freezing the ML stack
#   * (release folders) refuses a release that does worse than the live one on the saved book pages
#   * FAILS (non-zero) if the systemd unit is missing -- never "success" without a restart
#   * waits for the Streamlit health endpoint, and AUTO-ROLLS BACK to the previous
#     commit if the new version does not become healthy
# ==============================================================================
set -euo pipefail

APP_DIR="${1:?app_dir required}"
BRANCH="${2:?branch required}"
SERVICE="${3:?service required}"
TARGET_SHA="${4:-}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8501/_stcore/health}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-120}"

SUDO=""
# -n: never wait for a password (a missing sudoers rule must fail fast and trigger the rollback path, not hang the deploy).
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo -n"; fi

log() { printf '[deploy] %s\n' "$*"; }

wait_healthy() {
  local waited=0
  while [ "$waited" -lt "$HEALTH_TIMEOUT" ]; do
    if $SUDO systemctl is-active --quiet "$SERVICE" && curl -fsS --max-time 5 "$HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    sleep 3
    waited=$((waited + 3))
  done
  return 1
}

# A restart kills running translations and can leave a paid GPU server idle. Prints what is running and fails if anything is.
# Rows not updated for a long time are leftovers of an earlier crash and do not block. An unreadable database does not
# block either: a deploy may be the fix for it.
no_running_jobs() { # <storage dir>
  [ "${DEPLOY_OVER_RUNNING_JOBS:-0}" = "1" ] && { log "WARNING: not checking for running jobs"; return 0; }
  command -v python3 >/dev/null || { log "WARNING: python3 not found; cannot check for running jobs"; return 0; }
  python3 - "$1" <<'PY'
import sqlite3, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

CHECKS = (
    ("durable_jobs.db", "translation job", 90,
     "SELECT id, status, updated_at FROM background_jobs "
     "WHERE status IN ('QUEUED', 'RUNNING', 'RESUMING', 'PAUSING', 'STOPPING')"),
    ("gpu_fleet_runs.db", "GPU server run", 30,
     "SELECT run_id, status, last_heartbeat_utc FROM gpu_fleet_runs "
     "WHERE status IN ('provisioning', 'booting_ssh', 'running', 'handoff')"),
)
busy = False
for name, label, fresh_minutes, query in CHECKS:
    db = Path(sys.argv[1]).resolve() / name
    if not db.is_file():
        continue
    try:
        conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=10)
        try:
            rows = conn.execute(query).fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        print(f"[deploy] WARNING: cannot read {name} ({exc}); not checking it for running jobs")
        continue
    oldest = datetime.now(timezone.utc) - timedelta(minutes=fresh_minutes)
    for row_id, status, seen in rows:
        try:
            when = datetime.fromisoformat(str(seen).replace("Z", "+00:00"))
        except ValueError:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if when >= oldest:
            busy = True
            print(f"[deploy] {label} {str(row_id)[:12]} is active (status {status}, last update {seen})")
sys.exit(1 if busy else 0)
PY
}

# Exports saved book pages with the live release and with the new one (tools/release_book_check.py) and fails if the new
# one does worse. Cases hold book text, so they live on the server only. To release anyway once, create
# <cases>/SKIP_ONCE (removed when used) or set DEPLOY_SKIP_BOOK_CHECK=1.
book_check() { # <app dir> <live release> <new release>; run from the new release
  local cases="$1/shared/release_check"
  [ -f tools/release_book_check.py ] || return 0
  if [ "${DEPLOY_SKIP_BOOK_CHECK:-0}" = "1" ] || [ -f "${cases}/SKIP_ONCE" ]; then
    rm -f "${cases}/SKIP_ONCE" 2>/dev/null || true
    log "WARNING: book check skipped"
    return 0
  fi
  log "comparing saved book pages: live release against the new one"
  nice ./venv/bin/python -B tools/release_book_check.py compare --cases "$cases" --live "$2" --new "$3"
}

install_deps() { # uses ./venv and ./requirements-server.txt of the current directory
  [ -x "./venv/bin/pip" ] && [ -f requirements-server.txt ] || return 0
  local constraints rc=0
  constraints="$(mktemp)"
  ./venv/bin/pip freeze 2>/dev/null \
    | grep -iE '^(torch|torchvision|torchaudio|transformers|ctranslate2|sentencepiece|IndicTransToolkit|tokenizers|numpy)==' \
    > "$constraints" || true
  log "installing dependencies (ML stack frozen via constraints)"
  ./venv/bin/pip install --disable-pip-version-check -q -c "$constraints" -r requirements-server.txt || rc=1
  rm -f "$constraints"
  return "$rc"
}

FLEET_CHANGED=0
SYNC_COPY="$(mktemp)"
# After the non-root migration (scripts/migrate_to_nonroot.sh) the fleet.env merge needs root; it goes through a root-owned
# copy of sync_fleet_env.sh that sudoers allows by exact path. As root (or before the migration) the repo copy is used.
FLEET_HELPER="${FLEET_HELPER:-/usr/local/sbin/localai-sync-fleet-env}"
run_fleet_sync() {
  if [ "$(id -u)" -ne 0 ] && [ -x "$FLEET_HELPER" ]; then sudo -n "$FLEET_HELPER" "$@"; else SUDO="$SUDO" bash "$SYNC_COPY" "$@"; fi
}

# ---- release-folder layout -------------------------------------------------------------------------
# <app_dir>/current -> releases/<sha>, data and venv in <app_dir>/shared (not a git checkout). Each deploy builds a NEW
# release folder from a bare mirror in shared/deploy-repo.git, then switches the `current` link; old releases are kept.
DATA_NAMES="storage logs models artifacts exports uploads venv venv_yanfu"

switch_current() { # atomic: build the new link aside, then rename it over `current`
  rm -f .current.tmp
  ln -s "$1" .current.tmp
  mv -T .current.tmp current
}

restart_release() {
  $SUDO systemctl restart "$SERVICE" || return 1
  # The health sidecar also runs from current/, where it is installed.
  $SUDO systemctl try-restart localai-health 2>/dev/null || true
}

# Non-fatal cascade: if an active Dedicated NyayaFlow Node 3 is registered, push the exact release over VPC SSH.
sync_nyayaflow_node3() { # <app_dir> <storage_dir>
  local n_app="$1" n_stor="$2"
  [ "${DEPLOY_SKIP_NODE3:-0}" = "1" ] && return 0
  [ -f "${n_stor}/nyayaflow_fleet_state.db" ] || return 0
  [ -x "${n_app}/venv/bin/python" ] || return 0
  log "checking Dedicated NyayaFlow Node 3 for release cascade..."
  PYTHONPATH="$n_app" "${n_app}/venv/bin/python" - "$n_app" "$n_stor" <<'PY' || log "WARNING: Node 3 release sync did not succeed (Node 1 remains live)"
import json, sys
from pathlib import Path
from services.nyayaflow_fleet_controller import sync_code_to_nyayaflow_node3
res = sync_code_to_nyayaflow_node3(repo_root=Path(sys.argv[1]), storage_root=Path(sys.argv[2]))
print("[deploy] node3-sync:", json.dumps(res, default=str))
sys.exit(0 if res.get("ok") else 1)
PY
}

release_deploy() {
  local app cur old_target old_dir old_sha cache new tmp name link f found workdir index edited sync_out
  app="$(pwd -P)"
  cur="${app}/current"
  cache="${app}/shared/deploy-repo.git"
  old_target="$(readlink current)"
  old_dir="$(cd current && pwd -P)"

  command -v git >/dev/null || { log "ERROR: git is not installed on the server"; return 1; }
  case "${REPO_URL:-}" in
    https://*|git@*|ssh://*|file://*) ;;
    *) log "ERROR: REPO_URL is required for a release-folder deploy"; return 1 ;;
  esac
  workdir="$(systemctl show "$SERVICE" -p WorkingDirectory --value 2>/dev/null || true)"
  if [ "$workdir" != "$cur" ] && [ "$workdir" != "${APP_DIR%/}/current" ]; then
    log "ERROR: ${SERVICE} runs from '${workdir}', not ${cur}; switching releases would not change the running app."
    return 1
  fi

  [ -d "$cache" ] || git init -q --bare "$cache" || return 1
  git --git-dir="$cache" fetch -q "$REPO_URL" "+refs/heads/${BRANCH}:refs/heads/${BRANCH}" \
    || { log "ERROR: cannot fetch ${BRANCH} from the repository"; return 1; }
  [ -n "$TARGET_SHA" ] || TARGET_SHA="$(git --git-dir="$cache" rev-parse "refs/heads/${BRANCH}")"
  TARGET_SHA="$(git --git-dir="$cache" rev-parse --verify -q "${TARGET_SHA}^{commit}")" \
    || { log "ERROR: requested commit not found on ${BRANCH}"; return 1; }

  # Hand edits in the live release would silently disappear from the app: refuse, like the git-checkout path does.
  old_sha="$(head -n1 "${old_dir}/RELEASE_SHA" 2>/dev/null || basename "$old_dir")"
  if git --git-dir="$cache" cat-file -e "${old_sha}^{commit}" 2>/dev/null; then
    # Re-running an old workflow run deploys the commit of that run.
    if [ "${DEPLOY_OLDER_VERSION:-0}" != "1" ] \
      && [ "$(git --git-dir="$cache" rev-parse "${old_sha}^{commit}")" != "$TARGET_SHA" ] \
      && git --git-dir="$cache" merge-base --is-ancestor "$TARGET_SHA" "$old_sha"; then
      log "ERROR: ${TARGET_SHA:0:7} is older than the live version ${old_sha}; live release left in place."
      log "Start a new release from ${BRANCH} instead of running an old one again."
      return 1
    fi
    index="$(mktemp -u)"
    GIT_INDEX_FILE="$index" git --git-dir="$cache" read-tree "$old_sha" || return 1
    edited="$(GIT_INDEX_FILE="$index" git --git-dir="$cache" --work-tree="$old_dir" \
      diff --numstat --ignore-space-at-eol --diff-filter=M "$old_sha" -- | awk -F'\t' '$1 != "0" || $2 != "0" { print $3 }')" || return 1
    rm -f "$index"
    if [ -n "$edited" ]; then
      log "ERROR: files in the live release differ from commit ${old_sha}; commit them to ${BRANCH} or revert them first:"
      head -n 20 <<<"$edited"
      return 1
    fi
  else
    log "WARNING: commit '${old_sha}' of the live release is unknown; cannot check it for hand edits (it is kept on disk)"
  fi

  new="${app}/releases/${TARGET_SHA:0:7}"
  # Never overwrite an existing release: it may be the live one or the one to go back to.
  if [ -e "$new" ]; then new="${new}-$(date +%Y%m%d%H%M%S)"; fi
  tmp="${new}.tmp"
  rm -rf "$tmp"
  mkdir -p "$tmp" || return 1
  git --git-dir="$cache" archive "$TARGET_SHA" | tar -x -C "$tmp" || { rm -rf "$tmp"; return 1; }
  printf '%s\n' "${TARGET_SHA:0:7}" > "${tmp}/RELEASE_SHA"

  # 1. Data written INSIDE the live release (not in shared/) would be left behind: refuse.
  for name in $DATA_NAMES; do
    [ -d "${old_dir}/${name}" ] && [ ! -L "${old_dir}/${name}" ] || continue
    found=""
    while IFS= read -r f; do
      [ -e "${tmp}/${name}/${f}" ] || { found="$f"; break; }
    done < <(cd "${old_dir}/${name}" && find . \( -type f -o -type l \) ! -path '*/__pycache__/*')
    if [ -n "$found" ]; then
      log "ERROR: ${old_dir}/${name} is a real folder holding data (e.g. ${found#./}). Move it to ${app}/shared/${name} and link it first."
      rm -rf "$tmp"
      return 1
    fi
  done
  # Same for databases and key files anywhere else in the release (find does not follow the links into shared/).
  while IFS= read -r f; do
    [ -e "${tmp}/${f#./}" ] && continue
    log "ERROR: the live release holds ${f#./}, which a new release would not have. Move it out (or to shared/) and link it first."
    rm -rf "$tmp"
    return 1
  done < <(cd "$old_dir" && find . -type f \( -name '*.db' -o -name '*.sqlite' -o -name '*.sqlite3' -o -name '*.key' \))
  # 2. Recreate every link of the live release, then link any shared data folder it did not have.
  while IFS= read -r link; do
    name="${link##*/}"
    rm -rf "${tmp:?}/${name}"
    ln -s "$(readlink "$link")" "${tmp}/${name}"
  done < <(find "$old_dir" -mindepth 1 -maxdepth 1 -type l)
  for name in $DATA_NAMES; do
    if [ ! -L "${tmp}/${name}" ] && [ -e "${app}/shared/${name}" ]; then
      rm -rf "${tmp:?}/${name}"
      ln -s "../../shared/${name}" "${tmp}/${name}"
    fi
  done
  # 3. Server-only settings files are not in git: carry them over.
  for f in "$old_dir"/.env* "$old_dir"/.streamlit/secrets.toml; do
    [ -f "$f" ] || continue
    name="${f#"$old_dir"/}"
    [ -e "${tmp}/${name}" ] || { mkdir -p "$(dirname "${tmp}/${name}")" && cp -a "$f" "${tmp}/${name}"; } || return 1
  done
  mv "$tmp" "$new" || return 1

  cd "$new" || return 1
  if [ ! -x ./venv/bin/streamlit ]; then
    log "ERROR: venv/bin/streamlit is missing in the new release; live release left in place"
    cd "$app" && rm -rf "$new"; return 1
  fi
  if ! install_deps; then
    log "ERROR: dependency install failed; live release left in place"
    cd "$app" && rm -rf "$new"; return 1
  fi
  if ! book_check "$app" "$old_dir" "$new"; then
    log "ERROR: the new release does worse on saved book pages (above); live release left in place"
    cd "$app" && rm -rf "$new"; return 1
  fi
  if [ -f scripts/sync_fleet_env.sh ]; then
    cp scripts/sync_fleet_env.sh "$SYNC_COPY"
    if ! sync_out="$(FLEET_ENV_B64="${FLEET_ENV_B64:-}" run_fleet_sync "$SERVICE" 2>&1)"; then
      printf '%s\n' "$sync_out"
      log "ERROR: fleet configuration sync failed; live release left in place"
      cd "$app" && rm -rf "$new"; return 1
    fi
    printf '%s\n' "$sync_out"
    if grep -q 'fleet-env\] updated' <<<"$sync_out"; then FLEET_CHANGED=1; fi
  fi
  cd "$app" || return 1

  # Again, because a job may have started while the packages were installed.
  if ! no_running_jobs "${cur}/storage"; then
    log "ERROR: a job started during the deploy; live release left in place. Deploy again when it has finished."
    if [ "$FLEET_CHANGED" = "1" ]; then run_fleet_sync --restore || true; fi
    rm -rf "$new"; return 1
  fi

  switch_current "releases/${new##*/}" || return 1
  log "switched current: ${old_target} -> releases/${new##*/}"
  if restart_release && wait_healthy; then
    log "deployment healthy: service=${SERVICE} commit=${TARGET_SHA}"
    sync_nyayaflow_node3 "$cur" "${cur}/storage"
    return 0
  fi
  log "ERROR: ${SERVICE} did not become healthy within ${HEALTH_TIMEOUT}s; ROLLBACK to ${old_target}"
  $SUDO journalctl -u "$SERVICE" -n 40 --no-pager || true
  switch_current "$old_target"
  if [ "$FLEET_CHANGED" = "1" ]; then run_fleet_sync --restore || true; fi
  if restart_release && wait_healthy; then
    log "rollback healthy on ${old_target}"
  else
    log "CRITICAL: rollback to ${old_target} is NOT healthy -- manual intervention required"
  fi
  return 1
}

cd "$APP_DIR"

# Capture first: `cmd | grep -q` can fail spuriously under pipefail (SIGPIPE when grep exits early).
UNIT_LIST="$($SUDO systemctl list-unit-files --type=service --no-legend --no-pager 2>/dev/null || true)"
if ! grep -q "^${SERVICE}\.service" <<<"$UNIT_LIST"; then
  log "ERROR: systemd unit ${SERVICE}.service is not installed. Refusing to deploy code that would not be restarted."
  exit 1
fi

STORAGE_DIR="storage"
if [ -L current ]; then STORAGE_DIR="current/storage"; fi
if ! no_running_jobs "$STORAGE_DIR"; then
  log "ERROR: a restart would interrupt the work above. Deploy again when it has finished, or stop the job in the app first."
  exit 1
fi

if [ -L current ] && [ -d releases ] && [ ! -e .git ]; then
  # stdin is this script itself (ssh ... bash -s): keep child commands away from it.
  release_deploy </dev/null; exit $?
fi

if ! git diff --quiet || ! git diff --cached --quiet; then
  log "ERROR: tracked local changes exist in ${APP_DIR}; refusing to overwrite them."
  git status --short | head -20
  exit 1
fi

PREV_SHA="$(git rev-parse HEAD)"
log "previous commit: ${PREV_SHA}"

git fetch --prune origin "$BRANCH"
if [ -z "$TARGET_SHA" ]; then
  TARGET_SHA="$(git rev-parse "origin/${BRANCH}")"
fi
git cat-file -e "${TARGET_SHA}^{commit}" || { log "ERROR: commit ${TARGET_SHA} not found on origin/${BRANCH}"; exit 1; }

git checkout -q "$BRANCH"
git merge --ff-only "$TARGET_SHA"
NEW_SHA="$(git rev-parse HEAD)"
log "deploying commit: ${NEW_SHA}"

rollback() {
  log "ROLLBACK to ${PREV_SHA}"
  git reset --hard "$PREV_SHA"
  if [ "$FLEET_CHANGED" = "1" ]; then run_fleet_sync --restore || true; fi
  $SUDO systemctl restart "$SERVICE" || true
  if wait_healthy; then
    log "rollback healthy on ${PREV_SHA}"
  else
    log "CRITICAL: rollback to ${PREV_SHA} is NOT healthy -- manual intervention required"
  fi
}

if ! install_deps; then
  log "ERROR: dependency install failed; reverting code, service left untouched"
  git reset --hard "$PREV_SHA"
  exit 1
fi

# Fleet configuration (account ids) from GitHub variables -> /etc/localai/fleet.env, plus the systemd drop-in that
# makes the service read it. FLEET_ENV_B64 is optional; without it only the drop-in is ensured.
if [ -f scripts/sync_fleet_env.sh ]; then
  cp scripts/sync_fleet_env.sh "$SYNC_COPY"
  if ! SYNC_OUT="$(FLEET_ENV_B64="${FLEET_ENV_B64:-}" run_fleet_sync "$SERVICE" 2>&1)"; then
    printf '%s\n' "$SYNC_OUT"
    log "ERROR: fleet configuration sync failed; reverting code, service left untouched"
    git reset --hard "$PREV_SHA"
    exit 1
  fi
  printf '%s\n' "$SYNC_OUT"
  if grep -q 'fleet-env\] updated' <<<"$SYNC_OUT"; then FLEET_CHANGED=1; fi
fi

if [ "${SYNC_UNIT:-0}" = "1" ] && [ "$(id -u)" -ne 0 ]; then
  # The repo unit still points at /root; copying it over a migrated (non-root) unit would undo the migration.
  log "WARNING: SYNC_UNIT=1 ignored for a non-root deploy user; update the unit file as root (see docs/SERVER_HARDENING.md)"
elif [ -f scripts/localai-streamlit-gpu.service ] && [ "${SYNC_UNIT:-0}" = "1" ]; then
  $SUDO cp scripts/localai-streamlit-gpu.service "/etc/systemd/system/${SERVICE}.service"
  $SUDO systemctl daemon-reload
fi

$SUDO systemctl restart "$SERVICE"
if wait_healthy; then
  log "deployment healthy: service=${SERVICE} commit=${NEW_SHA}"
  sync_nyayaflow_node3 "$APP_DIR" "${APP_DIR}/storage"
else
  log "ERROR: ${SERVICE} did not become healthy within ${HEALTH_TIMEOUT}s on ${NEW_SHA}"
  $SUDO journalctl -u "$SERVICE" -n 40 --no-pager || true
  rollback
  exit 1
fi
