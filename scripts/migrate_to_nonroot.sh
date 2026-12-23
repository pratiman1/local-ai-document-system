#!/usr/bin/env bash
# ==============================================================================
# Move the Streamlit app from root to a dedicated unprivileged user. Run ON the server, as root.
#
#   bash scripts/migrate_to_nonroot.sh plan                 # read-only: checks + exactly what would change (default)
#   bash scripts/migrate_to_nonroot.sh apply --yes          # migrate (bulk copy runs while the app is up; it is stopped only for the final sync: quiet window)
#   bash scripts/migrate_to_nonroot.sh rollback             # back to the untouched root install (use within the first hours)
#   bash scripts/migrate_to_nonroot.sh harden | unharden    # optional systemd sandbox drop-in (separate step, auto-undone if unhealthy)
#
# Design: COPY, never move. /root/local-ai-document-system, /root/.localai_secrets and the original unit files are left
# exactly as they were, so rollback is "put the old units back and start". apply refuses to run unless the vault key is found
# (without it every stored credential would become unreadable), takes a backup of the unit files, and rolls back by itself
# when the health check fails.
#
# After a successful apply:  DEPLOY_USER=localai and DEPLOY_PATH=<new dir> (re-run scripts/setup_github_deploy.sh), then add the
# deploy public key to <app home>/.ssh/authorized_keys. Delete the old /root copy only after you are happy (it holds a full copy
# of the databases).  Tunables (environment): see the block below.
# ==============================================================================
set -euo pipefail

OLD_DIR="${OLD_DIR:-/root/local-ai-document-system}"
NEW_DIR="${NEW_DIR:-/opt/local-ai-document-system}"
OLD_HOME="${OLD_HOME:-/root}"
APP_USER="${APP_USER:-localai}"
APP_HOME="${APP_HOME:-/var/lib/localai}"
SERVICE="${SERVICE:-localai-streamlit}"
UNIT_DIR="${UNIT_DIR:-/etc/systemd/system}"
SUDOERS_DIR="${SUDOERS_DIR:-/etc/sudoers.d}"
HELPER="${HELPER:-/usr/local/sbin/localai-sync-fleet-env}"
BACKUP_ROOT="${BACKUP_ROOT:-/var/backups/localai-migration}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8501/_stcore/health}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-180}"
UNITS="${UNITS:-localai-streamlit localai-backup localai-health localai-gpu-watchdog}"
STATE_FILE="${STATE_FILE:-${BACKUP_ROOT}/latest}"

log()  { printf '[migrate] %s\n' "$*"; }
die()  { printf '[migrate] ERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CMD="${1:-plan}"; shift || true
YES=0
for a in "$@"; do case "$a" in --yes) YES=1 ;; *) die "unknown option: $a" ;; esac; done

require_root() { [ "${MIGRATE_SKIP_ROOT_CHECK:-0}" = "1" ] || [ "$(id -u)" -eq 0 ] || die "run as root"; }
unit_file()   { printf '%s/%s.service' "$UNIT_DIR" "$1"; }
installed_units() { local u; for u in $UNITS; do [ -f "$(unit_file "$u")" ] && printf '%s\n' "$u"; done; return 0; }
units_to_move() { local u; for u in $(installed_units); do grep -q "$OLD_DIR" "$(unit_file "$u")" && printf '%s\n' "$u"; done; return 0; }

wait_healthy() {
  local waited=0
  while [ "$waited" -lt "$HEALTH_TIMEOUT" ]; do
    if systemctl is-active --quiet "$SERVICE" && curl -fsS --max-time 5 "$HEALTH_URL" >/dev/null 2>&1; then return 0; fi
    sleep 3; waited=$((waited + 3))
  done
  return 1
}

vault_key_path() { printf '%s' "${LOCALAI_VAULT_KEY_PATH:-${OLD_HOME}/.localai_secrets/vault.master.key}"; }

# Rewrite one installed unit: new paths, run as APP_USER, HOME for the vault key / caches. Idempotent.
transform_unit() { # src dst
  local src="$1" dst="$2" tmp; tmp="$(mktemp)"
  sed -e "s#${OLD_DIR}#${NEW_DIR}#g" "$src" >"$tmp"
  if ! grep -q '^User=' "$tmp"; then
    awk -v u="$APP_USER" -v h="$APP_HOME" '
      { print } /^\[Service\]/ && !done { print "User=" u; print "Group=" u; print "Environment=\"HOME=" h "\""; done=1 }' "$tmp" >"${tmp}.2"
    mv "${tmp}.2" "$tmp"
  fi
  install -m 644 "$tmp" "$dst"; rm -f "$tmp"
}

venv_dirs() { # root -> real (non-symlink) virtualenv directories under it: <root>/venv*, <root>/shared/venv*
  local root="$1" d
  for d in "$root"/venv "$root"/venv_* "$root"/shared/venv "$root"/shared/venv_*; do
    if [ -d "$d" ] && [ ! -L "$d" ] && [ -f "$d/pyvenv.cfg" ]; then printf '%s\n' "$d"; fi
  done
  return 0
}

relocate_venv() { # rewrite absolute paths inside every copied virtualenv (text files only)
  local v f n=0
  while IFS= read -r v; do
    n=$((n + 1))
    while IFS= read -r -d '' f; do
      if grep -Iq -- "$OLD_DIR" "$f" 2>/dev/null; then sed -i "s#${OLD_DIR}#${NEW_DIR}#g" "$f"; fi
    done < <(find "$v" -type f \( -path '*/bin/*' -o -name 'pyvenv.cfg' -o -name '*.pth' -o -name '*.egg-link' -o -name 'activate*' \) -print0)
  done < <(venv_dirs "$NEW_DIR")
  if [ "$n" -eq 0 ]; then log "no virtualenv found under ${NEW_DIR} (skipping relocation)"; else log "paths rewritten in ${n} virtualenv(s) (${OLD_DIR} -> ${NEW_DIR})"; fi
}

relocate_links() { # an absolute symlink into the old tree would keep pointing at /root, which APP_USER cannot read
  local l t n=0
  while IFS= read -r -d '' l; do
    t="$(readlink "$l")"; ln -sfn "${NEW_DIR}${t#"$OLD_DIR"}" "$l"; n=$((n + 1))
  done < <(find "$NEW_DIR" -type l -lname "${OLD_DIR}/*" -print0)
  log "retargeted ${n} absolute symlink(s) into ${NEW_DIR}"
  while IFS= read -r -d '' l; do
    log "WARNING: ${l} points to $(readlink "$l"), outside the app folder and not readable by ${APP_USER}"
  done < <(find "$NEW_DIR" -type l -lname "${OLD_HOME}/*" -print0)
}

dropin_dir() { printf '%s/%s.service.d' "$UNIT_DIR" "$1"; }

transform_dropins() { # unit: follow the move inside the unit's drop-in files (in place; originals are in the backup)
  local f
  for f in "$(dropin_dir "$1")"/*.conf; do
    [ -f "$f" ] || continue
    if grep -q "$OLD_DIR" "$f"; then sed -i "s#${OLD_DIR}#${NEW_DIR}#g" "$f"; log "rewrote paths in drop-in $(basename "$(dirname "$f")")/$(basename "$f")"; fi
  done
}

preflight() {
  require_root
  [ -d "$OLD_DIR" ] || die "old app dir not found: $OLD_DIR"
  [ ! -e "$NEW_DIR" ] || [ -z "$(ls -A "$NEW_DIR" 2>/dev/null)" ] || die "$NEW_DIR already exists and is not empty (already migrated? use rollback, or move it away)"
  [ -f "$(unit_file "$SERVICE")" ] || die "systemd unit not installed: $(unit_file "$SERVICE")"
  grep -q "$OLD_DIR" "$(unit_file "$SERVICE")" || die "$SERVICE does not run from $OLD_DIR; nothing to migrate (or already migrated)"
  local key; key="$(vault_key_path)"
  [ -s "$key" ] || die "vault master key not found at $key. Without it stored credentials become unreadable. Set LOCALAI_VAULT_KEY_PATH if it lives elsewhere."
  local v h
  while IFS= read -r v; do
    h="$(sed -n 's/^home *= *//p' "$v/pyvenv.cfg")"
    case "$h" in
      "$OLD_DIR"/*) ;; # inside the app folder: rewritten by the copy
      "$OLD_HOME"/*) die "virtualenv ${v} uses a Python under ${OLD_HOME} (${h}); ${APP_USER} cannot run it. Recreate the venv with a system Python first." ;;
    esac
  done < <(venv_dirs "$OLD_DIR")
  local need_kb avail_kb
  need_kb="$(du -sk "$OLD_DIR" | cut -f1)"; mkdir -p "$(dirname "$NEW_DIR")"
  avail_kb="$(df -Pk "$(dirname "$NEW_DIR")" | awk 'NR==2{print $4}')"
  [ "${avail_kb:-0}" -gt $((need_kb + need_kb / 10 + 1024)) ] || die "not enough free space for a copy (${need_kb} KB needed, ${avail_kb} KB free)"
  log "preflight ok: copy ~$((need_kb / 1024)) MB to ${NEW_DIR}"
}

have_rsync() { [ "${MIGRATE_NO_RSYNC:-0}" != "1" ] && command -v rsync >/dev/null 2>&1; } # MIGRATE_NO_RSYNC=1: test hook

copy_tree() { # src dst
  if have_rsync; then rsync -aHAX --numeric-ids "$1/" "$2/"; else cp -a "$1/." "$2/"; fi
}

# Two-pass copy keeps the downtime short: the bulk is copied while the app still runs (low priority), then, with the
# app stopped, only what changed meanwhile is synced. Without rsync we fall back to one copy with the app stopped.
warm_copy() {
  local pre=()
  command -v ionice >/dev/null 2>&1 && pre+=(ionice -c3)
  command -v nice >/dev/null 2>&1 && pre+=(nice -n 19)
  "${pre[@]+"${pre[@]}"}" rsync -aHAX --numeric-ids "${OLD_DIR}/" "${NEW_DIR}/"
}

final_sync() { # app stopped: the difference since the first copy, then a content check of every database file
  rsync -aHAX --numeric-ids --delete "${OLD_DIR}/" "${NEW_DIR}/"
  # rsync's size+mtime shortcut can miss a database rewritten within the same second, so compare these by content
  rsync -aHAX --numeric-ids --checksum --include='*/' --include='*.db' --include='*.db-wal' --include='*.db-shm' \
    --include='*.sqlite' --include='*.sqlite3' --exclude='*' "${OLD_DIR}/" "${NEW_DIR}/"
}

on_failure_while_stopped() { # a step failed after the services were stopped: never leave the app down
  trap - ERR
  log "FAILED while the app was stopped: rolling back automatically"
  do_rollback || true
  exit 1
}

do_plan() {
  log "PLAN (nothing is changed)"
  preflight
  log "would: create system user '${APP_USER}' (home ${APP_HOME}, key-only login, password locked)"
  log "would: stop: $(units_to_move | paste -sd' ' -)"
  if have_rsync; then
    log "would: copy ${OLD_DIR} -> ${NEW_DIR} while the app keeps running (low priority), then stop it and sync only the changes: downtime is the final sync, not the whole copy"
  else
    log "WARNING: rsync not found, so the whole copy would run with the app stopped (long downtime): apt-get install -y rsync first"
  fi
  log "would: fix paths in every venv and absolute symlink, chown ${APP_USER}, chmod o-rwx (the old copy stays)"
  log "would: copy $(vault_key_path) -> ${APP_HOME}/.localai_secrets/ (0600)"
  log "would: install sudoers ${SUDOERS_DIR}/localai-deploy (validated with visudo -cf) and helper ${HELPER}"
  log "would: rewrite units and their drop-ins to ${NEW_DIR} + User=${APP_USER} (originals saved under ${BACKUP_ROOT}/<timestamp>/), start, wait for health, auto-rollback if unhealthy"
}

do_apply() {
  [ "$YES" = "1" ] || die "apply stops the service briefly (for the final sync); re-run with --yes in a quiet window (see plan first)"
  preflight
  local ts bdir; ts="$(date +%Y%m%d-%H%M%S)"; bdir="${BACKUP_ROOT}/${ts}"
  mkdir -p "$bdir"; chmod 700 "$BACKUP_ROOT" "$bdir"
  local moving; moving="$(units_to_move)"
  local u f
  for u in $moving; do
    cp -p "$(unit_file "$u")" "$bdir/${u}.service"
    for f in "$(dropin_dir "$u")"/*.conf; do
      [ -f "$f" ] || continue
      mkdir -p "$bdir/${u}.service.d"; cp -p "$f" "$bdir/${u}.service.d/"
    done
  done
  printf '%s\n' "$bdir" >"$STATE_FILE"
  printf '%s\n' "$moving" >"$bdir/units.list"
  log "unit backup: $bdir"

  if ! getent passwd "$APP_USER" >/dev/null 2>&1; then
    useradd --system --create-home --home-dir "$APP_HOME" --shell /bin/bash --user-group "$APP_USER"
    passwd -l "$APP_USER" >/dev/null 2>&1 || true
    local g; for g in video render; do getent group "$g" >/dev/null 2>&1 && usermod -aG "$g" "$APP_USER" || true; done
    log "created user ${APP_USER}"
  fi

  local warm=0
  if have_rsync; then
    warm=1
    mkdir -p "$NEW_DIR"
    log "copying ${OLD_DIR} -> ${NEW_DIR} while the app keeps running (low priority; this is the long part)"
    warm_copy || die "the first copy failed; the app was NOT touched. Remove the partial copy ('rm -rf ${NEW_DIR}') and run apply again"
  else
    log "WARNING: rsync not found: copying with the app stopped (long downtime)"
  fi

  set -E; trap on_failure_while_stopped ERR
  for u in $moving; do systemctl stop "${u}.service" || true; done
  mkdir -p "$NEW_DIR"
  if [ "$warm" = "1" ]; then final_sync; log "final sync done (app stopped only for this)"; else copy_tree "$OLD_DIR" "$NEW_DIR"; fi
  relocate_venv
  relocate_links

  local keydir="${APP_HOME}/.localai_secrets"
  mkdir -p "$keydir"; chmod 700 "$keydir"
  install -m 600 "$(vault_key_path)" "${keydir}/vault.master.key"
  if [ -d "${OLD_HOME}/.cache/huggingface" ] && [ ! -e "${APP_HOME}/.cache/huggingface" ]; then
    mkdir -p "${APP_HOME}/.cache"; copy_tree "${OLD_HOME}/.cache/huggingface" "${APP_HOME}/.cache/huggingface"
    log "copied the HuggingFace cache"
  fi
  mkdir -p "${NEW_DIR}/logs"
  chown -R "${APP_USER}:${APP_USER}" "$NEW_DIR" "$APP_HOME"
  chmod -R o-rwx "$NEW_DIR"; chmod 700 "$APP_HOME"
  log "files copied and owned by ${APP_USER}"

  install_sudoers_and_helper

  for u in $moving; do transform_unit "$bdir/${u}.service" "$(unit_file "$u")"; transform_dropins "$u"; done
  systemctl daemon-reload
  systemctl start "${SERVICE}.service"
  trap - ERR
  if wait_healthy; then
    for u in $moving; do [ "$u" = "$SERVICE" ] || systemctl restart "${u}.service" 2>/dev/null || true; done
    log "HEALTHY as ${APP_USER}: $(systemctl show -p MainPID --value "$SERVICE" 2>/dev/null || true)"
    log "next: DEPLOY_USER=${APP_USER}, DEPLOY_PATH=${NEW_DIR} (re-run scripts/setup_github_deploy.sh), add the deploy public key to ${APP_HOME}/.ssh/authorized_keys"
    log "the old copy in ${OLD_DIR} and ${OLD_HOME}/.localai_secrets is untouched; delete it only after you have verified everything (it holds a full copy of the databases)"
  else
    log "NOT healthy: rolling back automatically"
    systemctl status "${SERVICE}.service" --no-pager -n 30 2>&1 | tail -30 || true
    do_rollback
    exit 1
  fi
}

install_sudoers_and_helper() {
  local sc jc tmp; sc="$(command -v systemctl || echo /usr/bin/systemctl)"; jc="$(command -v journalctl || echo /usr/bin/journalctl)"
  install -d -m 755 "$(dirname "$HELPER")"
  # From this script's own directory (works for a plain checkout and for current/scripts in a release-folder install).
  install -m 755 -o root -g root "${SCRIPT_DIR}/sync_fleet_env.sh" "$HELPER" 2>/dev/null || install -m 755 "${SCRIPT_DIR}/sync_fleet_env.sh" "$HELPER"
  tmp="$(mktemp)"
  sed -e "s#__APP_USER__#${APP_USER}#g" -e "s#__SERVICE__#${SERVICE}#g" -e "s#__SYSTEMCTL__#${sc}#g" \
      -e "s#__JOURNALCTL__#${jc}#g" -e "s#__HELPER__#${HELPER}#g" "${SCRIPT_DIR}/sudoers_localai_deploy.tmpl" >"$tmp"
  if command -v visudo >/dev/null 2>&1; then visudo -cf "$tmp" >/dev/null || { rm -f "$tmp"; die "generated sudoers failed validation; nothing installed"; }; fi
  mkdir -p "$SUDOERS_DIR"; install -m 440 "$tmp" "${SUDOERS_DIR}/localai-deploy"; rm -f "$tmp"
  log "installed ${SUDOERS_DIR}/localai-deploy and ${HELPER}"
}

do_rollback() {
  local bdir; bdir="$(cat "$STATE_FILE" 2>/dev/null || true)"
  [ -n "$bdir" ] && [ -d "$bdir" ] || die "no migration backup recorded at ${STATE_FILE}"
  local u units; mapfile -t units <"$bdir/units.list"
  for u in "${units[@]}"; do [ -n "$u" ] && { systemctl stop "${u}.service" 2>/dev/null || true; }; done
  local f
  for u in "${units[@]}"; do
    [ -n "$u" ] || continue
    install -m 644 "$bdir/${u}.service" "$(unit_file "$u")"
    for f in "$bdir/${u}.service.d"/*.conf; do
      [ -f "$f" ] || continue
      install -m 644 "$f" "$(dropin_dir "$u")/$(basename "$f")"
    done
  done
  systemctl daemon-reload
  systemctl start "${SERVICE}.service" || true
  if wait_healthy; then log "rollback healthy: running as before from ${OLD_DIR}"; else log "CRITICAL: rollback is not healthy; inspect: journalctl -u ${SERVICE} -n 80"; return 1; fi
  log "the copy in ${NEW_DIR} is left in place; data written there after migration is NOT in ${OLD_DIR}"
}

do_harden() {
  local dir="${UNIT_DIR}/${SERVICE}.service.d" conf
  conf="${dir}/20-hardening.conf"; mkdir -p "$dir"
  cat >"$conf" <<CONF
[Service]
ProtectSystem=full
ReadWritePaths=${NEW_DIR} ${APP_HOME}
ProtectControlGroups=true
ProtectKernelModules=true
# NoNewPrivileges is deliberately NOT set: the app uses sudo for Ollama lifecycle control.
CONF
  systemctl daemon-reload; systemctl restart "${SERVICE}.service"
  if wait_healthy; then log "hardening applied and healthy"; else log "unhealthy with hardening: removing it"; do_unharden; exit 1; fi
}
do_unharden() { rm -f "${UNIT_DIR}/${SERVICE}.service.d/20-hardening.conf"; systemctl daemon-reload; systemctl restart "${SERVICE}.service" || true; log "hardening removed"; }

case "$CMD" in
  plan) do_plan ;;
  apply) do_apply ;;
  rollback) require_root; do_rollback ;;
  harden) require_root; do_harden ;;
  unharden) require_root; do_unharden ;;
  -h|--help|help) sed -n '2,20p' "$0" ;;
  *) die "unknown command: $CMD (plan | apply --yes | rollback | harden | unharden)" ;;
esac
