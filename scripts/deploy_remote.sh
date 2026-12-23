#!/usr/bin/env bash
# ==============================================================================
# Safe remote deploy for the Streamlit web app. Runs ON the server (streamed over
# SSH by .github/workflows/cd.yml, or run by hand:  bash scripts/deploy_remote.sh ...).
#
# Usage: deploy_remote.sh <app_dir> <branch> <service> [target_sha]
#
# Guarantees:
#   * refuses to deploy over uncommitted tracked changes
#   * deploys an exact commit (fast-forward only), never "whatever is newest"
#   * installs dependencies under a constraints file freezing the ML stack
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

cd "$APP_DIR"

# Capture first: `cmd | grep -q` can fail spuriously under pipefail (SIGPIPE when grep exits early).
UNIT_LIST="$($SUDO systemctl list-unit-files --type=service --no-legend --no-pager 2>/dev/null || true)"
if ! grep -q "^${SERVICE}\.service" <<<"$UNIT_LIST"; then
  log "ERROR: systemd unit ${SERVICE}.service is not installed. Refusing to deploy code that would not be restarted."
  exit 1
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

FLEET_CHANGED=0
SYNC_COPY="$(mktemp)"
# After the non-root migration (scripts/migrate_to_nonroot.sh) the fleet.env merge needs root; it goes through a root-owned
# copy of sync_fleet_env.sh that sudoers allows by exact path. As root (or before the migration) the repo copy is used.
FLEET_HELPER="${FLEET_HELPER:-/usr/local/sbin/localai-sync-fleet-env}"
run_fleet_sync() {
  if [ "$(id -u)" -ne 0 ] && [ -x "$FLEET_HELPER" ]; then sudo -n "$FLEET_HELPER" "$@"; else SUDO="$SUDO" bash "$SYNC_COPY" "$@"; fi
}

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

if [ -x "./venv/bin/pip" ] && [ -f requirements-server.txt ]; then
  CONSTRAINTS="$(mktemp)"
  ./venv/bin/pip freeze 2>/dev/null \
    | grep -iE '^(torch|torchvision|torchaudio|transformers|ctranslate2|sentencepiece|IndicTransToolkit|tokenizers|numpy)==' \
    > "$CONSTRAINTS" || true
  log "installing dependencies (ML stack frozen via constraints)"
  if ! ./venv/bin/pip install --disable-pip-version-check -q -c "$CONSTRAINTS" -r requirements-server.txt; then
    log "ERROR: dependency install failed; reverting code, service left untouched"
    git reset --hard "$PREV_SHA"
    rm -f "$CONSTRAINTS"
    exit 1
  fi
  rm -f "$CONSTRAINTS"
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
else
  log "ERROR: ${SERVICE} did not become healthy within ${HEALTH_TIMEOUT}s on ${NEW_SHA}"
  $SUDO journalctl -u "$SERVICE" -n 40 --no-pager || true
  rollback
  exit 1
fi
