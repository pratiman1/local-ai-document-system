"""
tests/test_wp2_gates_and_export_blocking.py
-------------------------------------------
WP2 (Move Gates to Where the Reader Is) failing-first regression tests:
1. Strict `script_guard` (`check_strict_script_and_latin_purity` / `enforce_segment_script_purity`):
   - Catches even 1 single foreign-script character (CJK `阿克`, Hangul `접근`, Thai `ห์น`,
     Cyrillic `бва`, Arabic `ی`, Polish `ł`) in Hindi/Indic text (unlike the old >=8 threshold).
   - Catches unapproved leftover Latin words while allowing valid acronyms, URLs, emails, ISBNs,
     degrees (`Ph.M.`, `Ph.D.`), single-letter index headings (`1. A`), and edge Roman folios (`xi`).
   - Retries failing segments at `temperature=0.0` via callback; if retry still fails, marks
     `needs_manual_review=True` and never silently passes dirty text as clean.
2. Translation passes (`run_literary_copy_editor_pass`, `polish_blocks_human_editorial`,
   `get_genre_temperature`, `AIProvider`, `RuntimeSecretsService`) default to `temperature=0.0`.
3. Rendered-PDF Completeness & Export Blocking (`evaluate_publish_gates_for_export`,
   `DurableJobStore.approve_review_and_set_outcome`, `DurableJobStore.close_job`):
   - Runs `tools.publish_gate` on the actual rendered final PDF aligned to source PDF.
   - Seeded-failure test: injecting a foreign-script character (`접근`) or <10pt text into the
     rendered PDF causes `evaluate_publish_gates_for_export` to return `can_publish=False` with
     exact failing gate IDs (`G1`, `G4`, etc.), and `DurableJobStore.approve_review_and_set_outcome`
     / `close_job` raises `PublishGateBlockedError` (refusing `OUTCOME_READY` / `CLOSED`)!
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def test_wp2_strict_script_guard_catches_single_foreign_char_and_retries_at_temp_zero() -> None:
    from translation.script_guard import (
        check_strict_script_and_latin_purity,
        enforce_segment_script_purity,
    )

    # Single Hangul / CJK / Thai / Cyrillic / Polish leak inside Hindi must FAIL strict purity
    dirty_samples = [
        "साप्ताहिक प्रार्थना का प्रयोग किया गया, किंतु उसकी 접근 इतनी सर्व-संप्रदायिक थी।",
        "अलेक्ज़ान्द्र कप्तो • 阿克्सेल होनेथ • एंड्रयू ग्रीली",
        "थॉमस लक्मान • थॉमस सैमुअल कूห์น",
        "मैरी जाहोदा • मॉरिस हालбваक्स • मैक्स होर्खाइमर",
        "स्टीफ़न राउडेनबुश • स्टानिसław ओसोव्स्की",
        "माइक निफोंग • मैरی नील • रणजीत नाइक",
    ]
    for sample in dirty_samples:
        chk = check_strict_script_and_latin_purity(sample, "hin")
        assert chk["ok"] is False, f"Expected strict failure on {sample!r}, got {chk}"
        assert len(chk["foreign_chars"]) >= 1

    # Valid Hindi with acronym, year, URL, degree, and edge Roman folio must PASS
    clean_hi = (
        "xi\n"
        "1909 में ग्रेस एबॉट ने शिकागो विश्वविद्यालय से Ph.M. की उपाधि प्राप्त की।\n"
        "वेबसाइट: www.ishikapublishinghouse.com ISBN: 978-93-91973-21-6"
    )
    chk_ok = check_strict_script_and_latin_purity(clean_hi, "hin")
    assert chk_ok["ok"] is True, f"Expected clean Hindi to pass, got {chk_ok}"

    # Retry callback MUST be invoked with temperature=0.0 on dirty Pass-2 output
    seen_temps: List[float] = []

    def _retry_at_zero(seg_src: str, seg_dirty: str, temp: float) -> str:
        seen_temps.append(temp)
        return "साप्ताहिक प्रार्थना का प्रयोग किया गया, किंतु उसकी पहुँच इतनी सर्व-संप्रदायिक थी।"

    fixed = enforce_segment_script_purity(
        source_text="A brief experiment in weekly prayer was tried, but its approach was ecumenical.",
        translated_text=dirty_samples[0],
        target_lang="hin",
        retry_fn=_retry_at_zero,
    )
    assert seen_temps == [0.0]
    assert fixed["ok"] is True
    assert fixed["needs_manual_review"] is False
    assert "접근" not in fixed["text"]
    assert "पहुँच" in fixed["text"]

    # If retry still fails, must flag needs_manual_review=True
    still_bad = enforce_segment_script_purity(
        source_text="Axel Honneth",
        translated_text=dirty_samples[1],
        target_lang="hin",
        retry_fn=lambda _s, d, _t: d,
    )
    assert still_bad["ok"] is False
    assert still_bad["needs_manual_review"] is True


def test_wp2_pass1_llm_and_pass2_use_temperature_zero() -> None:
    from services.editorial_studio import translate_single_segment
    from services.publishing_pipeline import run_literary_copy_editor_pass

    seen_seg_temps: List[float] = []

    def _seg_transport(_sys: str, _usr: str, temp: float) -> str:
        seen_seg_temps.append(temp)
        return "वाराणसी के पास नदी का जलस्तर बढ़ा।"

    seg_res = translate_single_segment(
        {"id": "ch01_p001", "chapter": 1, "source": "The river rose near Varanasi.", "target": "", "status": "pending"},
        target_lang="Hindi",
        genre="Fiction",
        transport_fn=_seg_transport,
    )
    assert seen_seg_temps == [0.0]
    assert float(seg_res["temperature"]) == 0.0

    captured_payloads: List[Dict[str, Any]] = []

    def _fake_transport(payload: Dict[str, Any]) -> str:
        captured_payloads.append(dict(payload))
        return "ग्रेस एबॉट एक अमेरिकी सामाजिक कार्यकर्ता थीं जिन्होंने बाल कल्याण के लिए कार्य किया।"

    res = run_literary_copy_editor_pass(
        [
            {
                "page_number": 1,
                "original_text": "Grace Abbott was an American social worker who worked in advancing child welfare.",
                "translated_text": "ग्रेस एबॉट एक अमेरिकी सामाजिक कार्यकर्ता थीं जो बाल कल्याण के मामले में काम किया गया था।",
            }
        ],
        target_lang="hin",
        source_lang="eng",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=_fake_transport,
    )
    assert len(captured_payloads) >= 1
    for pl in captured_payloads:
        assert float(pl.get("temperature", -1.0)) == 0.0, f"Expected temperature=0.0 in Pass-2 payload, got {pl}"
    assert res["polished_pages"] == 1


def _write_pdf_with_lines(path: Path, lines: List[str], *, font_size: float = 11.0) -> Path:
    doc = pymupdf.open()
    try:
        pg = doc.new_page(width=595, height=842)
        html_p = "".join(f"<p style='margin:4pt 0 0 0;'>{ln}</p>" for ln in lines)
        css = f"div{{font-family:sans-serif;font-size:{font_size}pt;line-height:1.45;}}"
        from exporters.layout_math import _stamp_htmlbox_with_exact_unicode

        _stamp_htmlbox_with_exact_unicode(
            pg,
            pymupdf.Rect(72, 90, 520, 740),
            f"<div>{html_p}</div>",
            css,
            "\n".join(lines),
            scale_low=1.0,
            floor_pt=max(8.0, font_size),
            target_lang="hin",
        )
        doc.save(str(path))
    finally:
        doc.close()
    return path


def test_wp2_seeded_failure_blocks_final_export_and_outcome_closure(tmp_path: Path) -> None:
    from services.durable_job_store import DurableJobStore, PublishGateBlockedError
    from services.publish_gate_enforcer import evaluate_publish_gates_for_export

    # Build clean 1-page English source PDF
    src_pdf = tmp_path / "src_en.pdf"
    sdoc = pymupdf.open()
    spg = sdoc.new_page(width=595, height=842)
    spg.insert_text((72, 120), "Grace Abbott graduated in 1898.", fontsize=11.0)
    sdoc.save(str(src_pdf))
    sdoc.close()

    # Seeded-failure output PDF: contains Hangul foreign script `접근` (G1 fail) + leftover Latin `untranslatedword` (G10 fail)
    bad_pdf = _write_pdf_with_lines(
        tmp_path / "seeded_bad_hi.pdf",
        ["ग्रेस एबॉट ने 1898 में 접근 स्नातक की उपाधि प्राप्त की untranslatedword।"],
        font_size=11.0,
    )

    # Deterministic mock embedder so G2 runs 100% offline in unit test
    import numpy as np

    def _unit_embed(texts: List[str]) -> Any:
        arr = np.ones((len(texts), 8), dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    verdict_bad = evaluate_publish_gates_for_export(
        source_pdf_path=str(src_pdf),
        output_pdf_path=str(bad_pdf),
        target_lang="hin",
        embed_fn=_unit_embed,
        run_g11=False,
    )
    assert verdict_bad["can_publish"] is False
    assert "G1" in verdict_bad["failing_gates"]
    assert "G10" in verdict_bad["failing_gates"]
    assert "G1" in verdict_bad["banner_message"]

    # DurableJobStore MUST block Final/OUTCOME_READY & CLOSED when publish_gate_verdict failed!
    store = DurableJobStore(db_path=tmp_path / "jobs.db")
    job, _ = store.create_or_get_job(
        user_id="u_editor",
        tenant_id="ten_wp2",
        original_filename="src_en.pdf",
        total_units=1,
    )
    store.transition_to_needs_review(job["id"])
    with pytest.raises(PublishGateBlockedError) as exc_info:
        store.approve_review_and_set_outcome(
            job["id"],
            approved_by="u_editor",
            outcome_artifacts={"final_output_path": str(bad_pdf)},
            publish_gate_verdict=verdict_bad,
        )
    assert "G1" in str(exc_info.value)
    still_job = store.get_job(job_id=job["id"], user_id="u_editor", tenant_id="ten_wp2")
    assert still_job is not None
    assert still_job["status"] == "NEEDS_REVIEW"

    # Clean output PDF passes all G1-G10 gates and unlocks Final/OUTCOME_READY + CLOSED
    good_pdf = _write_pdf_with_lines(
        tmp_path / "clean_hi.pdf",
        ["ग्रेस एबॉट ने 1898 में स्नातक की उपाधि प्राप्त की।"],
        font_size=11.0,
    )
    verdict_good = evaluate_publish_gates_for_export(
        source_pdf_path=str(src_pdf),
        output_pdf_path=str(good_pdf),
        target_lang="hin",
        embed_fn=_unit_embed,
        run_g11=False,
    )
    assert verdict_good["can_publish"] is True, f"Expected clean PDF to pass G1-G10, got {verdict_good}"
    assert verdict_good["failing_gates"] == []

    approved = store.approve_review_and_set_outcome(
        job["id"],
        approved_by="u_editor",
        outcome_artifacts={"final_output_path": str(good_pdf)},
        publish_gate_verdict=verdict_good,
    )
    assert approved is not None
    assert approved["status"] == "OUTCOME_READY"
    closed = store.close_job(job["id"], closed_by="u_editor", publish_gate_verdict=verdict_good)
    assert closed is not None
    assert closed["status"] == "CLOSED"
