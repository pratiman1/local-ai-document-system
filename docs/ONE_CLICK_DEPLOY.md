# One-click deploy (GitHub -> production)

**Flow:** merge a PR (or start the workflow by hand) -> CI runs the tests -> GitHub waits for ONE approval click in the
`production` environment -> the server fast-forwards to that exact commit, merges the fleet configuration, restarts the service,
checks `/_stcore/health` and **rolls back automatically** if it is not healthy.

## One-time setup (about 10 minutes, on your own computer)
1. Install the GitHub CLI (`gh`) and run `gh auth login` as the repo admin. Optional: `doctl auth init` to look up ids.
2. Collect the identifiers (not secrets):
   ```bash
   doctl compute droplet list --format ID,Name,PublicIPv4   # Node 1 (the H100 controller): id and IP
   doctl compute ssh-key list --format ID,Name              # ssh key ids for fleet droplets
   doctl vpcs list --format ID,Name                         # NyayaFlow VPC uuid
   doctl compute snapshot list --resource droplet           # exact name of the golden H100 snapshot
   ```
3. Run the helper from a clone of this repo:
   ```bash
   bash scripts/setup_github_deploy.sh --auto-deploy      # add --dry-run first to see what it will do
   ```
   It creates a dedicated deploy SSH key, sets the `DEPLOY_*` secrets and the fleet variables (values are piped through stdin, never
   printed), pins the server host key, creates the `production` environment with **you as required reviewer**, and requires the CI
   check on `pdf-export-fix_2`. It prints one `echo '<public key>' >> ~/.ssh/authorized_keys` line: run it on the server once.
4. Done. Without `--auto-deploy`, start a deploy with **Actions -> CI -> Run workflow -> branch `pdf-export-fix_2` -> tick "deploy"**,
   or from a terminal: `gh workflow run ci.yml --ref pdf-export-fix_2 -f deploy=true`.

## What a deploy does for you
- Renders the fleet variables (`LOCALAI_NODE1_DROPLET_ID`, `LOCALAI_NODE1_PUBLIC_IP`, `LOCALAI_FLEET_SSH_KEY_IDS`,
  `LOCALAI_NYAYAFLOW_VPC_UUID`, `LOCALAI_H100_SNAPSHOT_NAME`, optional `LOCALAI_NYAYAFLOW_DROPLET_ID` / `LOCALAI_NYAYAFLOW_HOST`)
  through `scripts/render_fleet_env.py`, which rejects malformed values (the deploy stops before touching the server).
- `scripts/sync_fleet_env.sh` merges them into `/etc/localai/fleet.env` (root, 0600, atomic, previous copy kept, keys you did not set
  are left alone) and installs a systemd drop-in so the service reads that file. A failed health check restores the previous file.
- A variable you never set is not an error: the app deploys, and only the feature that needs it stays refused with a clear message.

- Refuses to start while a translation or GPU run is active, because the restart would kill it. Deploy again when it has finished,
  or stop the job in the app. By hand on the server, `DEPLOY_OVER_RUNNING_JOBS=1` skips this check.

## Book check before a release (release folders)
The deploy exports saved book pages with the live release and with the new one, without calling any AI, and refuses the
new one if a page is newly flagged (broken table, missing or cut-off text, very small type, unsorted index), if more
table bars are printed or more pages reach into the bottom margin, if 1% of the saved translation no longer appears, or if it cannot export.
It adds the time of two exports per case to the deploy, so keep a case to a few dozen difficult pages.

Cases hold book text: keep them on the server, never in git. Add one as the user the deploy runs as:
```bash
cd /opt/local-ai-document-system/current
venv/bin/python tools/release_book_check.py add --cases /opt/local-ai-document-system/shared/release_check \
  --name hindi-tables --pdf <source.pdf> --editable <book_editable.json> --pages 13-23,281 --target hin
```
With no cases the deploy only warns. When a change is meant to differ, release it once with
`touch /opt/local-ai-document-system/shared/release_check/SKIP_ONCE`, then add the case again if it is outdated.

## Server folder layouts
The deploy handles both, chosen automatically:
- **Git checkout** in the app directory: fast-forwarded to the exact commit, as described above.
- **Release folders** (`current -> releases/<sha>`, data and venv in `shared/`): a new release is built from a mirror in
  `shared/deploy-repo.git`, `current` is switched, and switched back if the health check fails. It refuses to deploy if the
  live release has hand-edited files, data folders that are not in `shared/`, or database/key files of its own. Old releases are kept, so delete old ones
  yourself now and then. The server downloads from the public GitHub URL; a private repository would need a server credential.
  Python packages live in the shared venv, so a rollback restores the code but not package versions.

## Day to day
- Normal change: open a PR -> CI -> merge -> approve the deploy in Actions (auto-deploy on), or run the workflow by hand.
- Roll back: run the workflow on the older commit's branch/ref, or on the server `git -C <app dir> reset --hard <sha> && systemctl restart localai-streamlit` (release folders: `ln -sfn releases/<sha> current && systemctl restart localai-streamlit`).
- Change an id (for example a new snapshot): edit the repository variable, deploy again.

## Not covered (needs you)
- Running the app as non-root, the HTTPS/nginx step (`scripts/harden_exposure.sh`, see `docs/SERVER_HARDENING.md`) and backing up
  `~/.localai_secrets/vault.master.key` off the server are still manual, deliberately: they can lock you out if rushed.
- `main` is far behind `pdf-export-fix_2`. Deploys do not need it, but consider making `pdf-export-fix_2` the default branch.
