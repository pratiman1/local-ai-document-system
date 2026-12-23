#!/usr/bin/env bash
# ==============================================================================
# Merge deploy-time fleet configuration into /etc/localai/fleet.env and make sure the Streamlit service
# loads it. Run ON the server by scripts/deploy_remote.sh.
#
#   FLEET_ENV_B64=<base64 of KEY=VALUE lines> bash scripts/sync_fleet_env.sh <service>
#   bash scripts/sync_fleet_env.sh --restore            # put back the previous file (used on rollback)
#
# * only KEY=VALUE lines whose KEY is on the allowlist are accepted; values must match a strict charset
# * keys NOT provided are left exactly as they are (a partial update never deletes server-side values)
# * the file is root:root 0600, replaced atomically, the previous version kept as fleet.env.prev
# * a systemd drop-in adds EnvironmentFile=-/etc/localai/fleet.env to the service (idempotent), so no unit
#   file has to be re-synced by hand
# Test hooks: LOCALAI_ETC_DIR, SYSTEMD_DIR, SUDO, SKIP_SYSTEMCTL=1
# ==============================================================================
set -euo pipefail

ETC_DIR="${LOCALAI_ETC_DIR:-/etc/localai}"
SYSTEMD_DIR="${SYSTEMD_DIR:-/etc/systemd/system}"
ENV_FILE="${ETC_DIR}/fleet.env"
PREV_FILE="${ETC_DIR}/fleet.env.prev"
if [ -z "${SUDO+x}" ]; then
  SUDO=""
  if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
fi

ALLOWED="LOCALAI_NODE1_DROPLET_ID LOCALAI_NODE1_PUBLIC_IP LOCALAI_FLEET_SSH_KEY_IDS LOCALAI_NYAYAFLOW_VPC_UUID LOCALAI_H100_SNAPSHOT_NAME LOCALAI_NYAYAFLOW_DROPLET_ID LOCALAI_NYAYAFLOW_HOST"

log() { printf '[fleet-env] %s\n' "$*"; }

if [ "${1:-}" = "--restore" ]; then
  if [ -f "$PREV_FILE" ]; then
    $SUDO cp -p "$PREV_FILE" "$ENV_FILE"
    log "restored previous ${ENV_FILE}"
  fi
  exit 0
fi

SERVICE="${1:?service name required}"

install_dropin() {
  local dir="${SYSTEMD_DIR}/${SERVICE}.service.d" conf want
  conf="${dir}/10-fleet-env.conf"
  want=$'[Service]\nEnvironmentFile=-'"${ENV_FILE}"$'\n'
  if [ -f "$conf" ] && [ "$(cat "$conf")" = "${want%$'\n'}" ]; then
    return 0
  fi
  $SUDO mkdir -p "$dir"
  printf '%s' "$want" | $SUDO tee "$conf" >/dev/null
  $SUDO chmod 644 "$conf"
  if [ "${SKIP_SYSTEMCTL:-0}" != "1" ]; then $SUDO systemctl daemon-reload; fi
  log "installed systemd drop-in ${conf}"
}

merge_values() {
  local decoded; decoded="$(printf '%s' "${FLEET_ENV_B64}" | base64 -d)" || { log "ERROR: FLEET_ENV_B64 is not valid base64"; exit 2; }
  local provided="" line key val
  while IFS= read -r line || [ -n "$line" ]; do
    [ -z "$line" ] && continue
    key="${line%%=*}"; val="${line#*=}"
    case " ${ALLOWED} " in *" ${key} "*) ;; *) log "ERROR: key not allowed: ${key}"; exit 2;; esac
    if ! grep -qE '^[A-Za-z0-9._:,/ -]{1,512}$' <<<"$val"; then
      log "ERROR: value for ${key} has characters that are not allowed"; exit 2
    fi
    provided+="${key}=${val}"$'\n'
  done <<<"$decoded"
  [ -z "$provided" ] && { log "nothing to merge"; return 0; }

  $SUDO mkdir -p "$ETC_DIR"; $SUDO chmod 700 "$ETC_DIR"
  local tmp; tmp="$(mktemp)"
  chmod 600 "$tmp"
  if [ -f "$ENV_FILE" ]; then
    local keys_re
    keys_re="$(printf '%s' "$provided" | cut -d= -f1 | paste -sd'|' -)"
    { grep -vE "^(${keys_re})=" "$ENV_FILE" || true; } >"$tmp"
  fi
  printf '%s' "$provided" >>"$tmp"
  if [ -f "$ENV_FILE" ] && cmp -s "$tmp" "$ENV_FILE"; then
    rm -f "$tmp"; log "fleet.env already up to date"; return 0
  fi
  # Keep the previous version only when something really changes (a no-op run must not clobber the backup).
  if [ -f "$ENV_FILE" ]; then $SUDO cp -p "$ENV_FILE" "$PREV_FILE"; fi
  $SUDO install -m 600 -o root -g root "$tmp" "$ENV_FILE" 2>/dev/null || $SUDO install -m 600 "$tmp" "$ENV_FILE"
  rm -f "$tmp"
  log "updated $(printf '%s' "$provided" | cut -d= -f1 | paste -sd, -) in ${ENV_FILE}"
}

install_dropin
if [ -n "${FLEET_ENV_B64:-}" ]; then merge_values; fi
exit 0
