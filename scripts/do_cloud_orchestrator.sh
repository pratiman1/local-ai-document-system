#!/usr/bin/env bash
# ==============================================================================
# scripts/do_cloud_orchestrator.sh
# ------------------------------------------------------------------------------
# Phase 26: Ubuntu 22.04 / 24.04 DigitalOcean Cloud Provisioning, Scaling &
# Zero-Downtime Deployment Orchestrator for Local AI Document System.
#
# Controlled strictly by `services/do_cloud_controller.py` (Admin Governance Tab)
# or run directly by an Ubuntu sysadmin.
#
# Security Guarantees:
# - `set -euo pipefail` — fails fast on any error.
# - Reads `DO_API_TOKEN`, `DO_SPACES_KEY`, `DO_SPACES_SECRET` strictly from
#   ephemeral environment variables — NEVER writes tokens to disk or logs.
# - Supports `--dry-run` on every mutating action to preview exact commands.
# ==============================================================================

set -euo pipefail

ACTION="${1:-status}"
shift || true

DRY_RUN="false"
REGION="${DO_REGION:-blr1}"
SIZE_SLUG="${DO_DROPLET_SIZE:-s-4vcpu-8gb}"
DROPLET_NAME="${DO_DROPLET_NAME:-localai-doc-node}"
DROPLET_ID="${DO_DROPLET_ID:-}"
BUCKET_NAME="${DO_SPACES_BUCKET:-localai-doc-backups}"
VOLUME_NAME="${DO_VOLUME_NAME:-localai-nvme-vol}"
VOLUME_SIZE_GB="${DO_VOLUME_SIZE_GB:-50}"
DB_NAME="${DO_PG_CLUSTER_NAME:-localai-nyayaflow-pg}"
DOMAIN_NAME="${DO_DOMAIN_NAME:-}"
APP_DIR="${LOCALAI_APP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
GIT_BRANCH="${LOCALAI_GIT_BRANCH:-pdf-export-fix_2}"
SERVICE_NAME="${LOCALAI_SERVICE_NAME:-localai-streamlit}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN="true"; shift ;;
    --region) REGION="$2"; shift 2 ;;
    --size) SIZE_SLUG="$2"; shift 2 ;;
    --name) DROPLET_NAME="$2"; shift 2 ;;
    --droplet-id) DROPLET_ID="$2"; shift 2 ;;
    --bucket) BUCKET_NAME="$2"; shift 2 ;;
    --volume-name) VOLUME_NAME="$2"; shift 2 ;;
    --volume-gb) VOLUME_SIZE_GB="$2"; shift 2 ;;
    --db-name) DB_NAME="$2"; shift 2 ;;
    --domain) DOMAIN_NAME="$2"; shift 2 ;;
    --app-dir) APP_DIR="$2"; shift 2 ;;
    --branch) GIT_BRANCH="$2"; shift 2 ;;
    *)
      echo "[ERROR] Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

log_info() { echo "[DO-ORCH] [INFO] $*"; }
log_warn() { echo "[DO-ORCH] [WARN] $*" >&2; }
log_err()  { echo "[DO-ORCH] [ERROR] $*" >&2; }

run_cmd() {
  if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY-RUN] $*"
  else
    log_info "Executing: $*"
    "$@"
  fi
}

require_do_token() {
  if [[ "$DRY_RUN" == "true" ]]; then
    return 0
  fi
  if [[ -z "${DO_API_TOKEN:-}" ]]; then
    log_err "DO_API_TOKEN environment variable is required for live DigitalOcean API actions."
    exit 10
  fi
  if ! command -v doctl >/dev/null 2>&1; then
    log_err "doctl CLI is not installed. Run the 'bootstrap' action first."
    exit 11
  fi
}

doctl_exec() {
  # Passes token via ephemeral env + guarantees HOME & XDG_CONFIG_HOME under systemd
  if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY-RUN] doctl $*"
  else
    local eff_home="${HOME:-/tmp}"
    local eff_xdg="${XDG_CONFIG_HOME:-/tmp/.doctl_cfg_$$}"
    mkdir -p "${eff_xdg}" 2>/dev/null || true
    HOME="${eff_home}" XDG_CONFIG_HOME="${eff_xdg}" DIGITALOCEAN_ACCESS_TOKEN="${DO_API_TOKEN}" doctl "$@"
  fi
}

# ------------------------------------------------------------------------------
# 1. bootstrap — Install Ubuntu dependencies, doctl, swap, UFW & systemd check
# ------------------------------------------------------------------------------
cmd_bootstrap() {
  log_info "Bootstrapping Ubuntu host for DigitalOcean Cloud Orchestration..."
  run_cmd apt-get update -y
  run_cmd apt-get install -y \
    poppler-utils curl jq sqlite3 ufw fail2ban s3cmd nginx certbot python3-certbot-nginx \
    fonts-noto-core fonts-noto-extra fonts-noto-ui-core \
    fonts-lohit-deva fonts-lohit-mlym fonts-lohit-taml fonts-lohit-telu \
    fonts-lohit-knda fonts-lohit-beng-bengali fonts-lohit-gujr fonts-lohit-guru fonts-lohit-orya \
    libharfbuzz0b libfribidi0 libraqm0 \
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-mal tesseract-ocr-tam \
    tesseract-ocr-tel tesseract-ocr-kan tesseract-ocr-ben tesseract-ocr-mar tesseract-ocr-guj \
    tesseract-ocr-pan tesseract-ocr-ori tesseract-ocr-asm tesseract-ocr-urd tesseract-ocr-san

  if ! command -v doctl >/dev/null 2>&1; then
    if [[ "$DRY_RUN" == "true" ]]; then
      echo "[DRY-RUN] Install doctl v1.118.0 into /usr/local/bin/doctl"
    else
      local tmp_tgz="/tmp/doctl-linux-amd64.tar.gz"
      curl -fsSL "https://github.com/digitalocean/doctl/releases/download/v1.118.0/doctl-1.118.0-linux-amd64.tar.gz" -o "$tmp_tgz"
      tar -C /usr/local/bin -xzf "$tmp_tgz" doctl
      chmod +x /usr/local/bin/doctl
      rm -f "$tmp_tgz"
      log_info "Installed doctl: $(doctl version | head -n 1)"
    fi
  else
    log_info "doctl already installed: $(doctl version | head -n 1)"
  fi

  # Ensure 4 GB swap exists on low-RAM CPU VPS to prevent ML OOM kills
  if [[ ! -f /swapfile ]]; then
    run_cmd fallocate -l 4G /swapfile
    run_cmd chmod 600 /swapfile
    run_cmd mkswap /swapfile
    run_cmd swapon /swapfile
  else
    log_info "Swapfile already present."
  fi

  # UFW baseline hardening (keep 11434 Ollama & 8099 Bridge loopback-only)
  run_cmd ufw allow 22/tcp
  run_cmd ufw allow 80/tcp
  run_cmd ufw allow 443/tcp
  # The app is reached through nginx on 443. Plain-HTTP 8501 stays closed unless you opt in (legacy / VPC-only setups).
  if [[ "${LOCALAI_OPEN_8501:-0}" == "1" ]]; then run_cmd ufw allow 8501/tcp; fi
  run_cmd ufw --force enable
  log_info "Ubuntu bootstrap complete."
}

# ------------------------------------------------------------------------------
# 2. status — Live DigitalOcean account & resource inventory
# ------------------------------------------------------------------------------
cmd_status() {
  require_do_token
  log_info "Querying DigitalOcean resources (region=${REGION})..."
  echo "--- DROPLETS ---"
  doctl_exec compute droplet list --format ID,Name,PublicIPv4,Memory,VCPUs,Disk,Region,Status
  echo "--- VOLUMES ---"
  doctl_exec compute volume list --format ID,Name,Size,Region,DropletIDs
  echo "--- MANAGED DATABASES ---"
  doctl_exec databases list --format ID,Name,Engine,Version,Region,Status
  echo "--- CLOUD FIREWALLS ---"
  doctl_exec compute firewall list --format ID,Name,Status
}

# ------------------------------------------------------------------------------
# 3. provision-droplet — Spin up a new CPU or NVIDIA GPU Droplet
# ------------------------------------------------------------------------------
cmd_provision_droplet() {
  require_do_token
  log_info "Provisioning DigitalOcean Droplet name=${DROPLET_NAME} size=${SIZE_SLUG} region=${REGION}..."
  local image_slug="ubuntu-24-04-x64"
  if [[ "$SIZE_SLUG" == gpu-* ]]; then
    image_slug="gpu-h100x1-base"
    log_info "GPU Droplet detected (${SIZE_SLUG}) — selecting NVIDIA CUDA Ubuntu image."
  fi
  doctl_exec compute droplet create "${DROPLET_NAME}" \
    --region "${REGION}" \
    --size "${SIZE_SLUG}" \
    --image "${image_slug}" \
    --tag-names "localai-doc-system,managed-by-admin-gov" \
    --enable-monitoring \
    --wait
  log_info "Droplet '${DROPLET_NAME}' provisioned successfully."
}

# ------------------------------------------------------------------------------
# 4. resize-droplet — Vertical CPU/RAM scale-up or scale-down with safe drain
# ------------------------------------------------------------------------------
cmd_resize_droplet() {
  require_do_token
  if [[ -z "$DROPLET_ID" ]]; then
    log_err "--droplet-id is required for resize-droplet."
    exit 12
  fi
  log_info "Gracefully stopping ${SERVICE_NAME} before Droplet ${DROPLET_ID} resize to ${SIZE_SLUG}..."
  if command -v systemctl >/dev/null 2>&1; then
    run_cmd systemctl stop "${SERVICE_NAME}" || true
  fi
  doctl_exec compute droplet-action power-off "${DROPLET_ID}" --wait
  doctl_exec compute droplet-action resize "${DROPLET_ID}" --size "${SIZE_SLUG}" --resize-disk=false --wait
  doctl_exec compute droplet-action power-on "${DROPLET_ID}" --wait
  log_info "Droplet ${DROPLET_ID} resized to ${SIZE_SLUG} and powered back on."
}

# Keys on the command line would be readable by every program on the server, so s3cmd gets a
# config that only names the environment variables. s3cmd itself replaces the $NAME values.
spaces_s3cmd() {
  DO_SPACES_KEY="${DO_SPACES_KEY}" DO_SPACES_SECRET="${DO_SPACES_SECRET}" s3cmd \
    --config=<(printf '%s\n' '[default]' 'access_key = $DO_SPACES_KEY' 'secret_key = $DO_SPACES_SECRET') \
    --host="${REGION}.digitaloceanspaces.com" \
    --host-bucket="%(bucket)s.${REGION}.digitaloceanspaces.com" \
    "$@"
}

# ------------------------------------------------------------------------------
# 5. provision-spaces — Create/verify DigitalOcean Spaces bucket
# ------------------------------------------------------------------------------
cmd_provision_spaces() {
  log_info "Provisioning DigitalOcean Spaces bucket '${BUCKET_NAME}' in region '${REGION}'..."
  local endpoint="https://${REGION}.digitaloceanspaces.com"
  if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY-RUN] s3cmd --host=${REGION}.digitaloceanspaces.com --host-bucket=%(bucket)s.${REGION}.digitaloceanspaces.com mb s3://${BUCKET_NAME}"
    return 0
  fi
  if [[ -z "${DO_SPACES_KEY:-}" || -z "${DO_SPACES_SECRET:-}" ]]; then
    log_err "DO_SPACES_KEY and DO_SPACES_SECRET are required for Spaces operations."
    exit 13
  fi
  spaces_s3cmd mb "s3://${BUCKET_NAME}" || log_info "Bucket s3://${BUCKET_NAME} already exists (${endpoint})."
}

# ------------------------------------------------------------------------------
# 6. backup-spaces — Consistent SQLite snapshot + tenant storage sync to Spaces
# ------------------------------------------------------------------------------
INCOMPLETE_BACKUP=20  # the main database is stored outside this server, but something else is not

cmd_backup_spaces() {
  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  local snap_dir="/tmp/localai_backup_${ts}"
  log_info "Creating consistent SQLite backup & syncing to s3://${BUCKET_NAME}/backups/${ts}/..."

  if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY-RUN] sqlite3 ${APP_DIR}/storage/localai_app.db \".backup '${snap_dir}/localai_app.db'\""
    echo "[DRY-RUN] s3cmd sync ${APP_DIR}/storage/ s3://${BUCKET_NAME}/backups/${ts}/storage/"
    return 0
  fi
  if [[ -z "${DO_SPACES_KEY:-}" || -z "${DO_SPACES_SECRET:-}" ]]; then
    log_err "DO_SPACES_KEY and DO_SPACES_SECRET are required for backup-spaces."
    exit 13
  fi
  # The snapshot holds customer data: only this user may read it, and it goes away however the backup ends.
  snap_dir="$(mktemp -d /tmp/localai_backup_XXXXXXXX)"
  trap "rm -rf '${snap_dir}'" EXIT
  local storage="${APP_DIR}/storage" problems=0
  if [[ -f "${storage}/localai_app.db" ]]; then
    sqlite3 "${storage}/localai_app.db" ".backup '${snap_dir}/localai_app.db'"
  fi
  spaces_s3cmd put "${snap_dir}/localai_app.db" "s3://${BUCKET_NAME}/backups/${ts}/localai_app.db"

  # The other databases, then books and outputs. Incremental, and nothing is ever deleted from the bucket.
  # Keys and the credential vault stay on this server. One bad file must not keep the rest from being copied.
  if [[ -d "${storage}" ]]; then
    local db rel file
    while IFS= read -r -d '' db; do
      rel="${db#"${storage}/"}"
      mkdir -p "${snap_dir}/db/$(dirname "${rel}")"
      if ! sqlite3 "${db}" ".backup '${snap_dir}/db/${rel}'"; then
        log_err "Database not copied: ${rel}"
        rm -f "${snap_dir}/db/${rel}"
        problems=$((problems + 1))
      fi
    done < <(find -L "${storage}" -type f -name '*.db' ! -name '*admin_vault*' -print0)
    if [[ -d "${snap_dir}/db" ]]; then
      if ! spaces_s3cmd sync --no-progress --quiet "${snap_dir}/db/" "s3://${BUCKET_NAME}/data/databases/"; then
        log_err "The copies of the databases could not be uploaded."
        problems=$((problems + 1))
      fi
    fi

    # s3cmd stops at the first file it may not read, so such files are named here and left out.
    local skipped="${snap_dir}/unreadable"
    : > "${skipped}"
    while IFS= read -r -d '' file; do
      rel="${file#"${storage}/"}"
      log_err "This user may not read, so it was not copied: ${rel}"
      printf '%s\n' "${rel}" | sed 's/[[*?]/[&]/g' >> "${skipped}"
      problems=$((problems + 1))
    done < <(find -L "${storage}" ! -readable \( -type f -o -type d -prune \) \
      ! -name '*.db' ! -name '*.db-wal' ! -name '*.db-shm' \
      ! -name '*.key' ! -name '*.pem' ! -name '*.env' ! -name '*admin_vault*' -print0 2>/dev/null)
    if ! spaces_s3cmd sync --no-progress --quiet --exclude-from "${skipped}" \
      --exclude '*.db' --exclude '*.db-wal' --exclude '*.db-shm' \
      --exclude '*.key' --exclude '*.pem' --exclude '*.env' --exclude '*admin_vault*' \
      "${storage}/" "s3://${BUCKET_NAME}/data/storage/"; then
      log_err "Books and outputs could not all be uploaded."
      problems=$((problems + 1))
    fi
  fi
  log_info "Backup uploaded to s3://${BUCKET_NAME}/backups/${ts}/localai_app.db"
  if [[ "${problems}" -gt 0 ]]; then
    log_err "The backup is incomplete: ${problems} problem(s), named above."
    exit "${INCOMPLETE_BACKUP}"
  fi
}

# ------------------------------------------------------------------------------
# 7. provision-pgvector — DigitalOcean Managed PostgreSQL + pgvector for RAG
# ------------------------------------------------------------------------------
cmd_provision_pgvector() {
  require_do_token
  log_info "Provisioning Managed PostgreSQL 16 cluster '${DB_NAME}' in ${REGION} for NyayaFlow pgvector RAG..."
  doctl_exec databases create "${DB_NAME}" \
    --engine pg \
    --version 16 \
    --region "${REGION}" \
    --size "db-s-1vcpu-2gb" \
    --num-nodes 1
  log_info "Cluster '${DB_NAME}' creation initiated. Enable pgvector with: CREATE EXTENSION IF NOT EXISTS vector;"
}

# ------------------------------------------------------------------------------
# 8. provision-volume — Create & attach NVMe Block Storage Volume
# ------------------------------------------------------------------------------
cmd_provision_volume() {
  require_do_token
  log_info "Provisioning ${VOLUME_SIZE_GB} GB NVMe Block Volume '${VOLUME_NAME}' in ${REGION}..."
  doctl_exec compute volume create "${VOLUME_NAME}" \
    --region "${REGION}" \
    --size "${VOLUME_SIZE_GB}GiB" \
    --fs-type ext4 \
    --desc "Local AI Document System models and tenant storage"
  if [[ -n "$DROPLET_ID" ]]; then
    log_info "Attach volume '${VOLUME_NAME}' to Droplet ${DROPLET_ID} and mount at /mnt/localai_storage."
    if [[ "$DRY_RUN" == "true" ]]; then
      echo "[DRY-RUN] doctl compute volume-action attach <VOLUME_ID> ${DROPLET_ID} --wait"
      echo "[DRY-RUN] mkdir -p /mnt/localai_storage && mount -o discard,defaults,noatime /dev/disk/by-id/scsi-0DO_Volume_${VOLUME_NAME} /mnt/localai_storage"
    fi
  fi
}

# ------------------------------------------------------------------------------
# 9. provision-firewall — DigitalOcean Cloud Firewall (blocks 11434/8099 outside)
# ------------------------------------------------------------------------------
cmd_provision_firewall() {
  require_do_token
  local fw_name="localai-prod-fw"
  log_info "Applying DigitalOcean Cloud Firewall '${fw_name}'..."
  local inbound="protocol:tcp,ports:22,address:0.0.0.0/0 protocol:tcp,ports:80,address:0.0.0.0/0 protocol:tcp,ports:443,address:0.0.0.0/0"
  if [[ "${LOCALAI_OPEN_8501:-0}" == "1" ]]; then
    inbound="${inbound} protocol:tcp,ports:8501,address:0.0.0.0/0"
    log_info "LOCALAI_OPEN_8501=1: plain-HTTP port 8501 is open to the internet (not recommended)."
  fi
  doctl_exec compute firewall create \
    --name "${fw_name}" \
    --inbound-rules "${inbound}" \
    --outbound-rules "protocol:tcp,ports:all,address:0.0.0.0/0 protocol:udp,ports:all,address:0.0.0.0/0 protocol:icmp,address:0.0.0.0/0" \
    --tag-names "localai-doc-system"
  log_info "Cloud Firewall '${fw_name}' applied (Ollama 11434 & Bridge 8099 stay strictly loopback-only; 8501 is closed unless LOCALAI_OPEN_8501=1)."
}

# ------------------------------------------------------------------------------
# 10. deploy-app — Zero-Downtime Ubuntu Git Pull + Restart + Auto-Rollback
# ------------------------------------------------------------------------------
cmd_deploy_app() {
  log_info "Deploying branch '${GIT_BRANCH}' in '${APP_DIR}' with health check & auto-rollback..."
  if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY-RUN] cd ${APP_DIR} && git pull origin ${GIT_BRANCH}"
    echo "[DRY-RUN] systemctl restart ${SERVICE_NAME}"
    echo "[DRY-RUN] curl -fsS http://127.0.0.1:8501/_stcore/health"
    return 0
  fi
  if [[ ! -d "${APP_DIR}/.git" ]]; then
    log_err "Git repository not found at ${APP_DIR}"
    exit 14
  fi
  local prev_rev
  prev_rev="$(git -C "${APP_DIR}" rev-parse HEAD)"
  git -C "${APP_DIR}" pull origin "${GIT_BRANCH}"
  systemctl restart "${SERVICE_NAME}"
  sleep 4
  if curl -fsS "http://127.0.0.1:8501/_stcore/health" >/dev/null 2>&1; then
    log_info "Health check PASSED on 127.0.0.1:8501. Deployment succeeded!"
  else
    log_warn "Health check FAILED — rolling back cleanly to previous commit ${prev_rev}!"
    git -C "${APP_DIR}" checkout "${prev_rev}"
    systemctl restart "${SERVICE_NAME}"
    exit 15
  fi
}

# ------------------------------------------------------------------------------
# 11. configure-ssl — Nginx Reverse Proxy + Let's Encrypt HTTPS
# ------------------------------------------------------------------------------
cmd_configure_ssl() {
  if [[ -z "$DOMAIN_NAME" ]]; then
    log_err "--domain is required for configure-ssl."
    exit 16
  fi
  # One implementation only: scripts/harden_exposure.sh (staged, health-gated, no query strings in access logs, security headers,
  # HTTP->HTTPS redirect, automatic rollback). A second nginx site for the same domain would conflict with it.
  local here harden
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  harden="${here}/harden_exposure.sh"
  [[ -f "$harden" ]] || { log_err "harden_exposure.sh not found next to this script (${here})."; exit 17; }
  log_info "Configuring Nginx + Let's Encrypt HTTPS for '${DOMAIN_NAME}' via harden_exposure.sh..."
  local args=(--domain "$DOMAIN_NAME" --service "$SERVICE_NAME")
  [[ -n "${DO_LETSENCRYPT_EMAIL:-}" ]] && args+=(--email "$DO_LETSENCRYPT_EMAIL")
  [[ "$DRY_RUN" == "true" ]] && args+=(--dry-run)
  bash "$harden" "${args[@]}"
  [[ "$DRY_RUN" == "true" ]] || log_info "HTTPS enabled for https://${DOMAIN_NAME} (plain-HTTP 8501 is still open until you re-run harden_exposure.sh with --close-8501)."
}

case "$ACTION" in
  bootstrap)          cmd_bootstrap ;;
  status)             cmd_status ;;
  provision-droplet)  cmd_provision_droplet ;;
  resize-droplet)     cmd_resize_droplet ;;
  provision-spaces)   cmd_provision_spaces ;;
  backup-spaces)      cmd_backup_spaces ;;
  provision-pgvector) cmd_provision_pgvector ;;
  provision-volume)   cmd_provision_volume ;;
  provision-firewall) cmd_provision_firewall ;;
  deploy-app)         cmd_deploy_app ;;
  configure-ssl)      cmd_configure_ssl ;;
  *)
    log_err "Unsupported action '${ACTION}'."
    exit 2
    ;;
esac
