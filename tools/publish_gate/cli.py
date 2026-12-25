"""CLI: python -m tools.publish_gate --source EN.pdf --output HI.pdf --lang hin --bible bible.json --report out/gate_report.json"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .gates import run_all


def _markdown(rep: dict) -> str:
    lines = [f"# Publish gate scorecard", "", f"- source: `{rep['source']}`", f"- output: `{rep['output']}`", "",
             "| Gate | Name | Status | Value | Threshold |", "|---|---|---|---|---|"]
    for gid, g in rep["gates"].items():
        lines.append(f"| {gid} | {g['name']} | {g['status']} | {g['value']} | {g['threshold']} |")
    for aid, a in rep.get("advisory", {}).items():
        lines.append(f"| {aid} | {a['name']} | {a['status']} | {a['value']} | report only |")
    s = rep["summary"]
    lines += ["", f"pass={s['pass']} fail={s['fail']} pending={s['pending']}",
              f"ALL GATES PASSED: {'YES' if s['all_gates_passed'] else 'NO'}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tools.publish_gate")
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--docx")
    ap.add_argument("--epub")
    ap.add_argument("--bible")
    ap.add_argument("--lang", default="hin", help="target language code, for example urd or tam")
    ap.add_argument("--report", required=True)
    ap.add_argument("--skip-g11", action="store_true", help="Skip nested pytest G11 check during fast inner test runs")
    a = ap.parse_args(argv)

    bible = None
    extra = set()
    if a.bible:
        bible = json.loads(Path(a.bible).read_text(encoding="utf-8"))
        extra = set(bible.get("keep_latin", []))
    rep = run_all(a.source, a.output, extra, bible=bible, run_g11=not a.skip_g11, target_lang=a.lang)
    if a.docx or a.epub:
        rep["notes"] = "DOCX/EPUB inputs accepted but not scored yet (pending WP4)"
    out = Path(a.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(_markdown(rep), encoding="utf-8")
    print(_markdown(rep))
    return 0 if rep["summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
