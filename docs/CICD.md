# CI/CD runbook

## How it works
`ci.yml` (one workflow, runs on push and PR to `main` and `pdf-export-fix_2`):

1. **lint-and-headless-tests**: syntax check, offline suite (desktop mode) and the tenant/security subset in `APP_EXECUTION_MODE=server`.
2. **deploy** (never on pull requests; needs step 1 green *in the same run*): calls the reusable `cd.yml`, which SSHes to the server and runs
   `scripts/deploy_remote.sh` for the exact commit CI just tested (fast-forward only, health check on `/_stcore/health`, automatic rollback).

`deploy` is opt-in. It runs only when:
- you start it by hand: **Actions -> CI -> Run workflow -> branch `pdf-export-fix_2` -> tick "deploy"**, or
- the repository variable `AUTO_DEPLOY_BRANCH` equals the pushed branch (unset by default = no automatic deploys).

Why deploy lives inside `ci.yml`: GitHub only honours `workflow_run` / `workflow_dispatch` for workflow files on the default branch (`main`), and
`main` is far behind `pdf-export-fix_2`. A `needs:` job works on any branch.

## One-time setup (repo Settings, by the repo admin)
Secrets (Settings -> Secrets and variables -> Actions): `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY` (a dedicated deploy key, not your personal one),
`DEPLOY_SERVICE` (`localai-streamlit`), `DEPLOY_PATH` (`/root/local-ai-document-system`). Optional: `DEPLOY_PORT`, `DEPLOY_KNOWN_HOSTS`
(`ssh-keyscan -H <host>` output, recommended: pins the host key). If any required secret is missing the deploy step skips with a warning.

Environment: Settings -> Environments -> `production` -> add **Required reviewers** (yourself) so every deploy waits for one click.

Branch protection for `pdf-export-fix_2` (and `main`): require a pull request and the status check
**Headless Syntax, Security & Offline Suite (Python 3.12)** to pass before merging; block force pushes.

## Rollback
The deploy script rolls back automatically if the health check fails. To go back manually, revert the change on
the branch and deploy that commit. The script refuses a commit that is older than the live version, so running an old workflow
run again no longer replaces a newer release (runs from before this check still do, because they bring their own script).
For an emergency, run `scripts/deploy_remote.sh` by hand with `DEPLOY_OLDER_VERSION=1` and the good commit.
