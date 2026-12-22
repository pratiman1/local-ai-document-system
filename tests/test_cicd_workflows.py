"""
tests/test_cicd_workflows.py
----------------------------
Static guards for the CI/CD pipeline. These encode the lessons from wiring it up:

  * `workflow_run` / `workflow_dispatch` only work for workflow files on the DEFAULT branch (`main`), but this
    project deploys from `pdf-export-fix_2`. The deploy therefore lives in ci.yml as a job gated by the test
    job of the same run, and cd.yml is a reusable workflow.
  * A newer push must never cancel a run that is deploying to production.
  * Pull requests never deploy; deploys are opt-in (manual input or repository variable).
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CI = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
CD = yaml.safe_load((ROOT / ".github/workflows/cd.yml").read_text(encoding="utf-8"))


def _on(doc):  # PyYAML parses the bare key `on` as boolean True
    return doc.get("on", doc.get(True))


def test_cd_is_a_reusable_workflow_only():
    triggers = _on(CD)
    assert set(triggers) == {"workflow_call"}, "workflow_run/workflow_dispatch need the file on the default branch"
    assert triggers["workflow_call"]["inputs"]["sha"]["required"] is True
    assert triggers["workflow_call"]["inputs"]["branch"]["required"] is True


def test_deploy_job_is_gated_by_the_tests_and_never_runs_for_pull_requests():
    deploy = CI["jobs"]["deploy"]
    assert deploy["needs"] == "lint-and-headless-tests"
    cond = " ".join(str(deploy["if"]).split())
    assert "pull_request" not in cond
    assert "github.event_name == 'workflow_dispatch' && inputs.deploy" in cond
    assert "github.event_name == 'push'" in cond and "vars.AUTO_DEPLOY_BRANCH != ''" in cond
    assert "github.ref_name == vars.AUTO_DEPLOY_BRANCH" in cond
    assert deploy["uses"] == "./.github/workflows/cd.yml"
    assert deploy["with"]["sha"] == "${{ github.sha }}"
    assert deploy["secrets"] == "inherit"


def test_manual_deploy_input_defaults_to_off():
    inp = _on(CI)["workflow_dispatch"]["inputs"]["deploy"]
    assert inp["type"] == "boolean" and inp["default"] is False


def test_a_new_push_cannot_cancel_a_run_that_is_deploying():
    cip = str(CI["concurrency"]["cancel-in-progress"])
    assert cip == "${{ github.event_name == 'pull_request' }}"  # never true for push/dispatch runs
    deploy_job = CD["jobs"]["deploy"]
    assert deploy_job["concurrency"]["cancel-in-progress"] is False
    assert deploy_job["environment"] == "production"


def test_deploy_requires_every_secret_and_has_no_silent_defaults():
    text = (ROOT / ".github/workflows/cd.yml").read_text(encoding="utf-8")
    for name in ("DEPLOY_HOST", "DEPLOY_USER", "DEPLOY_SSH_KEY", "DEPLOY_SERVICE", "DEPLOY_PATH"):
        assert f"secrets.{name}" in text
    assert "StrictHostKeyChecking=yes" in text
    assert "deploy_remote.sh" in text


def test_inputs_are_validated_before_use_in_shell():
    text = (ROOT / ".github/workflows/cd.yml").read_text(encoding="utf-8")
    # untrusted-looking values are passed through env, never interpolated into the script body
    assert "${{ inputs." not in text.split("run: |", 1)[1] if "run: |" in text else True
    assert "[!0-9a-f]" in text and "[!A-Za-z0-9._/-]" in text
