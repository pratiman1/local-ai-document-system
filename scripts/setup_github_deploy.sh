#!/usr/bin/env bash
# ==============================================================================
# One-time GitHub setup for one-click deploys. Run on YOUR computer (needs the GitHub CLI `gh`, logged in as a
# repo admin: `gh auth login`). Nothing secret is ever printed or passed on a command line: the SSH key and other
# secrets are read from files / prompts and piped to `gh secret set` on stdin.
#
#   bash scripts/setup_github_deploy.sh [--repo owner/name] [--branch pdf-export-fix_2] [--auto-deploy] [--dry-run]
#
# It sets: repository secrets (DEPLOY_*), repository variables (fleet identifiers), the `production` environment
# with you as required reviewer (that approval IS the "one click"), and branch protection requiring CI.
# Re-run any time: every step is idempotent. Values can come from the environment (non-interactive) or prompts.
# ==============================================================================
set -euo pipefail

REPO=""
BRANCH="pdf-export-fix_2"
AUTO=0
DRY=0
CHECK_NAME="Headless Syntax, Security & Offline Suite (Python 3.12)"

while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="${2:?}"; shift 2 ;;
    --branch) BRANCH="${2:?}"; shift 2 ;;
    --auto-deploy) AUTO=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '==> %s\n' "$*"; }
run() { if [ "$DRY" = "1" ]; then printf '[dry-run] %s\n' "$*"; else "$@"; fi; }

command -v gh >/dev/null || { echo "Install the GitHub CLI first: https://cli.github.com" >&2; exit 1; }
if [ "$DRY" != "1" ]; then gh auth status >/dev/null 2>&1 || { echo "Run: gh auth login" >&2; exit 1; }; fi
if [ -z "$REPO" ]; then REPO="$(gh repo view --json nameWithOwner --jq .nameWithOwner 2>/dev/null || true)"; fi
[ -n "$REPO" ] || { echo "Could not detect the repository; pass --repo owner/name" >&2; exit 1; }
say "repository: $REPO   branch: $BRANCH"

# ask NAME "question" [default]  -> value from env NAME, else prompt (visible; for identifiers only)
ask() {
  local q="$2" def="${3:-}" cur="${!1:-}"
  if [ -n "$cur" ]; then printf '%s' "$cur"; return; fi
  if [ ! -t 0 ]; then printf '%s' "$def"; return; fi
  local ans; read -r -p "$q${def:+ [$def]}: " ans </dev/tty
  printf '%s' "${ans:-$def}"
}

setvar() { # name value
  [ -n "$2" ] || { say "skip variable $1 (empty)"; return 0; }
  if [ "$DRY" = "1" ]; then printf '[dry-run] gh variable set %s --repo %s (value %s)\n' "$1" "$REPO" "$2"; else
    printf '%s' "$2" | gh variable set "$1" --repo "$REPO" >/dev/null
    say "variable $1 set"; fi
}
setsecret_stdin() { # name  (value on stdin)
  if [ "$DRY" = "1" ]; then cat >/dev/null; printf '[dry-run] gh secret set %s --repo %s (value hidden)\n' "$1" "$REPO"; else
    gh secret set "$1" --repo "$REPO" >/dev/null; say "secret $1 set"; fi
}

# ---- 1. deploy SSH key + secrets ----------------------------------------------------------------
KEY="${DEPLOY_KEY_FILE:-$HOME/.ssh/klingua_deploy_ed25519}"
if [ ! -f "$KEY" ]; then
  say "creating a dedicated deploy key: $KEY (no passphrase, used only by GitHub Actions)"
  run ssh-keygen -q -t ed25519 -N "" -C "github-actions-deploy" -f "$KEY"
fi
HOST="$(ask DEPLOY_HOST 'Server hostname or IP (the droplet)')"
USER_="$(ask DEPLOY_USER 'SSH user on the server' root)"
APPDIR="$(ask DEPLOY_PATH 'App directory on the server' /root/local-ai-document-system)"
SERVICE="$(ask DEPLOY_SERVICE 'systemd service name' localai-streamlit)"
PORT="$(ask DEPLOY_PORT 'SSH port' 22)"

if [ -n "$HOST" ] && [ "$DRY" != "1" ] && [ -f "$KEY.pub" ]; then
  say "Install this PUBLIC key on the server once (as $USER_), then re-run if you have not yet:"
  echo "    echo '$(cat "$KEY.pub")' >> ~/.ssh/authorized_keys"
fi
if [ -f "$KEY" ]; then setsecret_stdin DEPLOY_SSH_KEY <"$KEY"; fi
[ -n "$HOST" ] && printf '%s' "$HOST" | setsecret_stdin DEPLOY_HOST
[ -n "$USER_" ] && printf '%s' "$USER_" | setsecret_stdin DEPLOY_USER
[ -n "$APPDIR" ] && printf '%s' "$APPDIR" | setsecret_stdin DEPLOY_PATH
[ -n "$SERVICE" ] && printf '%s' "$SERVICE" | setsecret_stdin DEPLOY_SERVICE
[ "$PORT" != "22" ] && [ -n "$PORT" ] && printf '%s' "$PORT" | setsecret_stdin DEPLOY_PORT
if [ -n "$HOST" ] && [ "$DRY" != "1" ] && command -v ssh-keyscan >/dev/null; then
  say "pinning the server host key (verify this fingerprint matches your server: ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub)"
  SCAN="$(ssh-keyscan -p "$PORT" -t ed25519 "$HOST" 2>/dev/null || true)"
  if [ -n "$SCAN" ]; then printf '%s' "$SCAN" | ssh-keygen -lf - 2>/dev/null || true; printf '%s\n' "$SCAN" | setsecret_stdin DEPLOY_KNOWN_HOSTS; fi
fi

# ---- 2. fleet identifiers as repository VARIABLES (not secrets: they are ids, validated by the deploy) --------
say "fleet identifiers (find them with doctl: droplet list / compute ssh-key list / vpcs list / compute snapshot list)"
setvar LOCALAI_NODE1_DROPLET_ID "$(ask LOCALAI_NODE1_DROPLET_ID 'Node 1 (controller/H100) droplet id')"
setvar LOCALAI_NODE1_PUBLIC_IP "$(ask LOCALAI_NODE1_PUBLIC_IP 'Node 1 public IPv4')"
setvar LOCALAI_FLEET_SSH_KEY_IDS "$(ask LOCALAI_FLEET_SSH_KEY_IDS 'DigitalOcean SSH key ids, comma separated')"
setvar LOCALAI_NYAYAFLOW_VPC_UUID "$(ask LOCALAI_NYAYAFLOW_VPC_UUID 'NyayaFlow VPC UUID')"
setvar LOCALAI_H100_SNAPSHOT_NAME "$(ask LOCALAI_H100_SNAPSHOT_NAME 'Golden H100 snapshot exact name')"
setvar LOCALAI_NYAYAFLOW_DROPLET_ID "$(ask LOCALAI_NYAYAFLOW_DROPLET_ID 'NyayaFlow droplet id (optional)')"
setvar LOCALAI_NYAYAFLOW_HOST "$(ask LOCALAI_NYAYAFLOW_HOST 'NyayaFlow host/IP (optional)')"

# ---- 3. production environment with you as required reviewer (the "one click") ------------------
say "environment 'production' with required reviewer"
if [ "$DRY" = "1" ]; then
  echo "[dry-run] gh api -X PUT repos/$REPO/environments/production (reviewer = you)"
else
  UID_="$(gh api user --jq .id)"
  gh api -X PUT "repos/$REPO/environments/production" --input - >/dev/null <<JSON
{"reviewers":[{"type":"User","id":${UID_}}],"deployment_branch_policy":null}
JSON
fi

# ---- 4. branch protection: CI must pass before merge --------------------------------------------
say "branch protection on $BRANCH (required check: $CHECK_NAME; force-push and deletion blocked)"
if [ "$DRY" = "1" ]; then
  echo "[dry-run] gh api -X PUT repos/$REPO/branches/$BRANCH/protection"
else
  gh api -X PUT "repos/$REPO/branches/$BRANCH/protection" --input - >/dev/null <<JSON
{"required_status_checks":{"strict":false,"contexts":["${CHECK_NAME}"]},"enforce_admins":false,
 "required_pull_request_reviews":null,"restrictions":null,"allow_force_pushes":false,"allow_deletions":false}
JSON
fi

# ---- 5. optional: deploy automatically after every green push to the branch ---------------------
if [ "$AUTO" = "1" ]; then setvar AUTO_DEPLOY_BRANCH "$BRANCH"; say "auto deploy ON for $BRANCH (each green push waits for your approval in 'production')"; fi

say "done. Deploy = GitHub -> Actions -> CI -> Run workflow (branch $BRANCH, tick 'deploy'), or merge a PR when auto deploy is on, then click Approve."
