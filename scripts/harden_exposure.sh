#!/usr/bin/env bash
# ==============================================================================
# harden_exposure.sh -- put the Streamlit web app behind HTTPS (nginx + Let's Encrypt)
# and, only after HTTPS is verified, take plain-HTTP port 8501 off the public network.
#
# Run ON the server as root.  Safe to re-run (idempotent).  Use --dry-run first.
#
#   bash scripts/harden_exposure.sh --domain app.example.com --dry-run
#   bash scripts/harden_exposure.sh --domain app.example.com --email you@example.com
#   bash scripts/harden_exposure.sh --domain app.example.com --close-8501 \
#        --restrict-8501-to 10.116.0.0/20        # keep VPC (e.g. NyayaFlow node) access
#   bash scripts/harden_exposure.sh --domain app.example.com --hsts-max-age 31536000   # once HTTPS is permanent
#
# Stages (each one verified before the next; nothing is closed until HTTPS works):
#   1. install nginx + certbot
#   2. HTTP-only proxy (site keeps working) -> obtain certificate (webroot)
#   3. full HTTPS proxy (HTTP->HTTPS redirect, WebSocket, security headers)
#   4. verify https://<domain>/_stcore/health through nginx          <-- gate
#   5. ufw: allow 80/443; optional --restrict-8501-to CIDRs
#   6. --close-8501: bind Streamlit to 127.0.0.1 via a systemd drop-in; verify; auto-rollback
#   7. read-only self-check of what the public now sees (redirect, HSTS header) -- warns, never changes anything
#
# Requirements: a DNS A record for --domain pointing at this server BEFORE running.
# Does NOT change which Linux user runs the app (see docs/SERVER_HARDENING.md).
# ==============================================================================
set -euo pipefail

DOMAIN=""
EMAIL=""
SERVICE="localai-streamlit"
MAX_UPLOAD_MB="200"
APP_PORT="8501"
RESTRICT_CIDRS=""
CLOSE_8501="false"
DRY_RUN="false"
HSTS_MAX_AGE="86400"   # start at one day; raise with --hsts-max-age once HTTPS is confirmed permanent

NGINX_SITE_NAME="localai"
NGINX_SITES_AVAILABLE="/etc/nginx/sites-available"
NGINX_SITES_ENABLED="/etc/nginx/sites-enabled"
WEBROOT="/var/www/html"

log()  { printf '[harden] %s\n' "$*"; }
warn() { printf '[harden] WARNING: %s\n' "$*" >&2; }
die()  { printf '[harden] ERROR: %s\n' "$*" >&2; exit 1; }

run() {
  if [[ "$DRY_RUN" == "true" ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

usage() {
  sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

# IPv6 listeners fail ("Address family not supported") on hosts with IPv6 disabled; only add them if usable.
ipv6_listen() { # port [extra listen flags...]
  local port="$1"; shift
  if [[ -e /proc/net/if_inet6 && "${LOCALAI_NO_IPV6:-0}" != "1" ]]; then
    printf '    listen [::]:%s%s;\n' "$port" "${*:+ $*}"
  fi
}

# ---- nginx config rendering (pure function: testable without root/nginx running) ----
render_nginx_conf() {
  local stage="$1" # http | https
  cat <<EOF
# Managed by scripts/harden_exposure.sh -- stage: ${stage}
server_tokens off;

map \$http_upgrade \$localai_connection_upgrade {
    default upgrade;
    ''      close;
}

# The app can carry its resume token in the query string (?sid=...). \$uri has no query string,
# so the access log never records tokens (the default format logs the full request line).
log_format localai_noargs '\$remote_addr - [\$time_local] "\$request_method \$uri \$server_protocol" '
                          '\$status \$body_bytes_sent "\$http_user_agent"';

EOF
  if [[ "$stage" == "http" ]]; then
    cat <<EOF
server {
    listen 80;
$(ipv6_listen 80)
    server_name ${DOMAIN};
    access_log /var/log/nginx/localai.access.log localai_noargs;

    location /.well-known/acme-challenge/ { root ${WEBROOT}; }

    location / {
        proxy_pass http://127.0.0.1:${APP_PORT};
        proxy_http_version 1.1;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection \$localai_connection_upgrade;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 3600s;
        proxy_buffering off;
        client_max_body_size ${MAX_UPLOAD_MB}m;
    }
}
EOF
    return 0
  fi
  cat <<EOF
server {
    listen 80;
$(ipv6_listen 80)
    server_name ${DOMAIN};
    access_log /var/log/nginx/localai.access.log localai_noargs;

    location /.well-known/acme-challenge/ { root ${WEBROOT}; }
    location / { return 301 https://\$host\$request_uri; }
}

server {
    listen 443 ssl http2;
$(ipv6_listen 443 ssl http2)
    server_name ${DOMAIN};
    access_log /var/log/nginx/localai.access.log localai_noargs;

    ssl_certificate     /etc/letsencrypt/live/${DOMAIN}/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/${DOMAIN}/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_session_cache shared:LOCALAI_SSL:10m;
    ssl_session_timeout 1d;

    # Referrer-Policy matters: the app can carry a resume token in the URL (?sid=...).
    add_header Referrer-Policy "no-referrer" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header X-Frame-Options "SAMEORIGIN" always;
    # Short HSTS first (default one day); raise with --hsts-max-age once you are sure HTTPS is permanent.
    add_header Strict-Transport-Security "max-age=${HSTS_MAX_AGE}" always;

    client_max_body_size ${MAX_UPLOAD_MB}m;

    include /etc/nginx/localai-extra/*.conf;

    location / {
        proxy_pass http://127.0.0.1:${APP_PORT};
        proxy_http_version 1.1;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection \$localai_connection_upgrade;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
        proxy_buffering off;
    }
}
EOF
}

install_nginx_conf() {
  local stage="$1"
  local target="${NGINX_SITES_AVAILABLE}/${NGINX_SITE_NAME}.conf"
  local backup=""
  if [[ "$DRY_RUN" == "true" ]]; then
    log "[dry-run] would write ${target} (stage: ${stage}), nginx -t, reload"
    return 0
  fi
  if [[ -f "$target" ]]; then
    backup="$(mktemp)"
    cp "$target" "$backup"
  fi
  mkdir -p /etc/nginx/localai-extra
  render_nginx_conf "$stage" > "$target"
  ln -sf "$target" "${NGINX_SITES_ENABLED}/${NGINX_SITE_NAME}.conf"
  if ! nginx -t; then
    warn "nginx config test failed for stage '${stage}'; restoring previous config"
    if [[ -n "$backup" ]]; then cp "$backup" "$target"; else rm -f "$target" "${NGINX_SITES_ENABLED}/${NGINX_SITE_NAME}.conf"; fi
    rm -f "$backup"
    die "nginx config invalid (nothing was reloaded)"
  fi
  rm -f "$backup"
  systemctl reload nginx
}

wait_health() { # url [extra curl args...]
  local url="$1"; shift
  local waited=0
  while (( waited < 90 )); do
    if curl -fsS --max-time 8 "$@" "$url" >/dev/null 2>&1; then return 0; fi
    sleep 3; waited=$((waited + 3))
  done
  return 1
}

check_ssh_port_allowed() {
  command -v ufw >/dev/null 2>&1 || return 0
  local sshport
  # awk must read all of sshd's output: exiting early SIGPIPEs sshd (status 141), and under
  # `set -o pipefail` that aborted the whole script silently on hosts with an active ufw.
  sshport="$(sshd -T 2>/dev/null | awk '/^port / && !seen {print $2; seen=1}' || true)"
  sshport="${sshport:-22}"
  run ufw allow "${sshport}/tcp" >/dev/null
}

# Read-only look at what the public sees. Warns only: by this point the gate in stage 4 has already passed.
verify_public_surface() {
  [[ "$DRY_RUN" == "true" ]] && { log "[dry-run] would check: HTTP->HTTPS redirect and the Strict-Transport-Security header"; return 0; }
  local head
  head="$(curl -sS -I --max-time 8 --resolve "${DOMAIN}:80:127.0.0.1" "http://${DOMAIN}/" 2>/dev/null || true)"
  if grep -qiE '^HTTP/[0-9.]+ 30[18]' <<<"$head" && grep -qi "^location: https://" <<<"$head"; then
    log "check ok: http://${DOMAIN} redirects to HTTPS"
  else
    warn "http://${DOMAIN} did not answer with a redirect to HTTPS"
  fi
  head="$(curl -sS -I --max-time 8 --resolve "${DOMAIN}:443:127.0.0.1" "https://${DOMAIN}/" 2>/dev/null || true)"
  if grep -qi "^strict-transport-security:" <<<"$head"; then
    log "check ok: HSTS header present (max-age=${HSTS_MAX_AGE})"
  else
    warn "HTTPS response has no Strict-Transport-Security header"
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --domain)            DOMAIN="${2:?}"; shift 2 ;;
      --email)             EMAIL="${2:?}"; shift 2 ;;
      --service)           SERVICE="${2:?}"; shift 2 ;;
      --max-upload-mb)     MAX_UPLOAD_MB="${2:?}"; shift 2 ;;
      --hsts-max-age)      HSTS_MAX_AGE="${2:?}"; shift 2 ;;
      --restrict-8501-to)  RESTRICT_CIDRS="${2:?}"; shift 2 ;;
      --close-8501)        CLOSE_8501="true"; shift ;;
      --dry-run)           DRY_RUN="true"; shift ;;
      -h|--help)           usage 0 ;;
      *)                   die "unknown option: $1 (see --help)" ;;
    esac
  done
  [[ -n "$DOMAIN" ]] || die "--domain is required (needs a DNS A record pointing at this server)"
  [[ "$DOMAIN" =~ ^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$ ]] || die "invalid domain: $DOMAIN"
  [[ "$MAX_UPLOAD_MB" =~ ^[0-9]+$ ]] || die "--max-upload-mb must be a number"
  # 2 years is the browser-preload ceiling; a huge value is hard to undo, so refuse anything above it.
  if [[ ! "$HSTS_MAX_AGE" =~ ^[0-9]{1,9}$ ]] || (( 10#$HSTS_MAX_AGE > 63072000 )); then
    die "--hsts-max-age must be 0..63072000 seconds"
  fi
  HSTS_MAX_AGE=$((10#$HSTS_MAX_AGE))   # normalise (no leading zeros)
  [[ "$SERVICE" =~ ^[A-Za-z0-9_.@-]+$ ]] || die "invalid service name: $SERVICE"
  if [[ -n "$RESTRICT_CIDRS" ]]; then
    local c
    IFS=',' read -ra _cidrs <<< "$RESTRICT_CIDRS"
    for c in "${_cidrs[@]}"; do
      [[ "$c" =~ ^[0-9a-fA-F:.]+(/[0-9]{1,3})?$ ]] || die "invalid CIDR: $c"
    done
  fi
}

main() {
  parse_args "$@"
  [[ "$DRY_RUN" == "true" || "$(id -u)" -eq 0 ]] || die "run as root (or use --dry-run)"

  log "domain=${DOMAIN} service=${SERVICE} dry_run=${DRY_RUN} close_8501=${CLOSE_8501}"

  local resolved
  resolved="$(getent ahostsv4 "$DOMAIN" 2>/dev/null | awk 'NR==1{print $1}' || true)"
  if [[ -z "$resolved" ]]; then
    warn "${DOMAIN} does not resolve yet; certificate issuance will fail until the DNS A record exists"
  else
    log "${DOMAIN} resolves to ${resolved} (must be this server's public IP)"
  fi

  # --- 1. packages
  run apt-get update -qq
  run apt-get install -y -qq nginx certbot
  run mkdir -p "$WEBROOT"

  # --- 2. HTTP-only proxy (site stays up) + certificate
  install_nginx_conf http
  local certbot_args=(certonly --webroot -w "$WEBROOT" -d "$DOMAIN" --non-interactive --agree-tos --keep-until-expiring)
  if [[ -n "$EMAIL" ]]; then certbot_args+=(--email "$EMAIL"); else certbot_args+=(--register-unsafely-without-email); fi
  run certbot "${certbot_args[@]}"

  # --- 3. full HTTPS proxy
  install_nginx_conf https

  # --- 4. verification gate
  if [[ "$DRY_RUN" == "true" ]]; then
    log "[dry-run] would verify: curl --resolve ${DOMAIN}:443:127.0.0.1 https://${DOMAIN}/_stcore/health"
  else
    wait_health "https://${DOMAIN}/_stcore/health" --resolve "${DOMAIN}:443:127.0.0.1" \
      || die "HTTPS through nginx is NOT healthy; nothing was closed. Check: nginx -t, journalctl -u nginx, systemctl status ${SERVICE}"
    log "HTTPS through nginx is healthy."
  fi

  # --- 5. firewall (never changes default policies; only adds/removes the rules below)
  local ufw_status=""
  if command -v ufw >/dev/null 2>&1; then ufw_status="$(ufw status 2>/dev/null || true)"; fi
  if grep -q "Status: active" <<<"$ufw_status"; then
    check_ssh_port_allowed
    run ufw allow 80/tcp
    run ufw allow 443/tcp
    if [[ -n "$RESTRICT_CIDRS" ]]; then
      local c
      IFS=',' read -ra cidrs <<< "$RESTRICT_CIDRS"
      for c in "${cidrs[@]}"; do run ufw allow from "$c" to any port "$APP_PORT" proto tcp; done
      if grep -qE "^${APP_PORT}/tcp +ALLOW +Anywhere" <<<"$ufw_status"; then
        run ufw delete allow "${APP_PORT}/tcp"
      fi
      run ufw deny "${APP_PORT}/tcp"
    fi
  else
    warn "ufw is not active: restrict port ${APP_PORT} with the DigitalOcean Cloud Firewall instead (allow only 22/80/443 from the internet)."
  fi

  # --- 6. optional: stop listening on the public interface
  if [[ "$CLOSE_8501" == "true" ]]; then
    local unit_text=""
    if [[ "$DRY_RUN" != "true" ]]; then unit_text="$(systemctl cat "$SERVICE" 2>/dev/null || true)"; fi
    if [[ "$DRY_RUN" != "true" ]] && ! grep -q 'LOCALAI_BIND_ADDRESS' <<<"$unit_text"; then
      die "${SERVICE} unit does not support LOCALAI_BIND_ADDRESS yet. Install the updated unit first (scripts/deploy_remote.sh copies it when run with SYNC_UNIT=1), run systemctl daemon-reload, then re-run this script."
    fi
    local dropin_dir="/etc/systemd/system/${SERVICE}.service.d"
    local dropin="${dropin_dir}/10-loopback.conf"
    run mkdir -p "$dropin_dir"
    if [[ "$DRY_RUN" == "true" ]]; then
      log "[dry-run] would write ${dropin} with LOCALAI_BIND_ADDRESS=127.0.0.1, daemon-reload, restart ${SERVICE}, verify, auto-rollback"
    else
      printf '[Service]\nEnvironment="LOCALAI_BIND_ADDRESS=127.0.0.1"\n' > "$dropin"
      systemctl daemon-reload
      systemctl restart "$SERVICE"
      if wait_health "http://127.0.0.1:${APP_PORT}/_stcore/health" \
         && wait_health "https://${DOMAIN}/_stcore/health" --resolve "${DOMAIN}:443:127.0.0.1"; then
        log "Streamlit now listens on 127.0.0.1 only; HTTPS through nginx is healthy."
        ss -ltn "sport = :${APP_PORT}" || true
      else
        warn "Service not healthy after binding to loopback -- ROLLING BACK"
        rm -f "$dropin"
        systemctl daemon-reload
        systemctl restart "$SERVICE"
        wait_health "http://127.0.0.1:${APP_PORT}/_stcore/health" || warn "service still unhealthy after rollback: check journalctl -u ${SERVICE}"
        die "loopback bind rolled back"
      fi
    fi
  else
    log "Port ${APP_PORT} is still reachable directly. After confirming https://${DOMAIN} in a browser, re-run with --close-8501."
  fi

  verify_public_surface

  log "Done. Remember: update GOOGLE_OAUTH_REDIRECT_URI (if used) and any bookmarks to https://${DOMAIN}; then cert renewal is automatic (certbot.timer)."
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
