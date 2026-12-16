"""
Regression tests for Step 3 Download Reliability, Blind Human Audit UX/Scoring,
and End-to-End Target-Script Purity / Mixed-Language PDF Prevention.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pymupdf

from exporters.universal_exact_exporter import _translate_unique_texts
from services.human_authenticity_gate import (
    audit_page_human_authenticity,
    run_blind_human_authenticity_certification,
)
from translation.batch_optimizer import TranslationMemoryCache, compute_tm_key, normalize_segment_text
from translation.script_guard import (
    audit_pdf_target_script,
    detect_dominant_script,
    is_target_script_clean,
)
from web_app import _resolve_exact_artifact_bytes


def test_is_target_script_clean_rejects_wrong_and_mixed_scripts() -> None:
    pure_tamil = "இந்தியா தனது மூலோபாய நலன்களை பாதுகாக்க தொடர்ந்து செயல்படுகிறது."
    pure_hindi = "भारत अपने रणनीतिक हितों की रक्षा के लिए निरंतर प्रयास कर रहा है।"
    mixed_hindi_tamil = pure_hindi + " " + "இந்தியா பாதுகாக்க"

    assert is_target_script_clean(pure_tamil, "tam") is True
    assert is_target_script_clean(pure_hindi, "hin") is True
    # 100% wrong script (Hindi stored under Tamil)
    assert is_target_script_clean(pure_hindi, "tam") is False
    # Mixed Hindi + Tamil must ALSO be rejected (no tgt_hits == 0 loophole!)
    assert is_target_script_clean(mixed_hindi_tamil, "tam") is False
    assert is_target_script_clean(mixed_hindi_tamil, "hin") is False
    assert "Mixed" in detect_dominant_script(mixed_hindi_tamil)


def test_tm_cache_evicts_poisoned_hindi_and_mixed_entries_for_tamil(tmp_path: Path) -> None:
    db_path = tmp_path / "tm.db"
    cache = TranslationMemoryCache(db_path=db_path)

    src1 = "India maintains strategic partnerships across Central Asia."
    src2 = "Regional security requires economic cooperation."
    k1 = compute_tm_key(
        tenant_id="t1", source_lang="eng", target_lang="tam", domain="general", text=normalize_segment_text(src1)
    )
    k2 = compute_tm_key(
        tenant_id="t1", source_lang="eng", target_lang="tam", domain="general", text=normalize_segment_text(src2)
    )

    poisoned_hindi = "भारत मध्य एशिया में रणनीतिक साझेदारी बनाए रखता है।"
    poisoned_mixed = "क्षेत्रीय सुरक्षा के लिए आर्थिक सहयोग आवश्यक है। பிராந்திய பாதுகாப்பு"
    cache.put_many("t1", [(k1, poisoned_hindi), (k2, poisoned_mixed)])
    assert cache.get(k1) == poisoned_hindi
    assert cache.get(k2) == poisoned_mixed

    called_inputs = []

    def _fake_tamil_translator(batch: list[str]) -> list[str]:
        called_inputs.extend(batch)
        return ["இந்தியா மத்திய ஆசியாவில் மூலோபாய கூட்டாண்மையை பராமரிக்கிறது." for _ in batch]

    outs = _translate_unique_texts(
        [src1, src2],
        _fake_tamil_translator,
        source_lang="eng",
        target_lang="tam",
        domain="general",
        tenant_id="t1",
        tm_cache=cache,
    )
    assert len(called_inputs) == 2
    assert all(is_target_script_clean(o, "tam") for o in outs)
    # Verify poisoned entries were replaced with clean Tamil in SQLite
    reloaded = TranslationMemoryCache(db_path=db_path)
    assert is_target_script_clean(reloaded.get(k1) or "", "tam") is True
    assert is_target_script_clean(reloaded.get(k2) or "", "tam") is True


def test_audit_pdf_target_script_detects_mixed_hindi_and_tamil_pages() -> None:
    doc = pymupdf.open()
    # Page 1: Tamil, Page 2: Hindi (simulating mixed PDF across pages)
    for txt in [
        "இந்தியா தனது மூலோபாய நலன்களை பாதுகாக்க செயல்படுகிறது.",
        "भारत अपने रणनीतिक हितों की रक्षा के लिए निरंतर प्रयास कर रहा है।",
    ]:
        pg = doc.new_page()
        pg.insert_htmlbox(
            pymupdf.Rect(36, 36, 540, 200),
            f"<p style='font-size:14pt'>{txt}</p>",
        )
    pdf_bytes = doc.tobytes()
    doc.close()

    aud = audit_pdf_target_script(pdf_bytes, "tam", sample_pages=5)
    assert aud["ok"] is False
    assert 2 in aud["mismatched_pages"]


def test_blind_human_audit_normalizes_indic_digits_and_acronyms() -> None:
    src = "In 1991, NATO, ASEAN, SAARC, and USSR relations shifted by 25% in Delhi."
    tgt = "१९९१ में NATO, ASEAN, SAARC और USSR के संबंधों में २५% परिवर्तन आया।"
    rep = audit_page_human_authenticity(src, tgt, target_lang="hin", page_number=1)
    assert rep["missing_numbers"] == []
    assert rep["english_leaks"] == []
    assert rep["score"] >= 90

    cert = run_blind_human_authenticity_certification(
        [
            {"page_number": 1, "original_text": src, "translated_text": tgt},
            {
                "page_number": 2,
                "original_text": "He made up his mind at the end of the day.",
                "translated_text": "उन्होंने दिन के अंत में अपना मन बना लिया। untranslatedword",
            },
        ],
        target_lang="hin",
        auto_polish=False,
    )
    assert cert["certified_pages_count"] == 1
    assert isinstance(cert["signal_counts"], dict)
    assert len(cert["worst_pages"]) == 1
    assert cert["worst_pages"][0]["page_number"] == 2


def test_resolve_exact_artifact_bytes_disk_fallback_and_validation(tmp_path: Path) -> None:
    pdf_file = tmp_path / "book_hin.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%test-pdf-bytes")

    # 1. Valid in-memory bytes
    b_ok, err = _resolve_exact_artifact_bytes({"bytes": b"%PDF-1.4\nabc", "format_ext": ".pdf"})
    assert b_ok.startswith(b"%PDF") and err == ""

    # 2. Empty memory bytes -> falls back to disk path
    art_disk = {"bytes": b"", "path": str(pdf_file), "format_ext": ".pdf"}
    b_disk, err2 = _resolve_exact_artifact_bytes(art_disk)
    assert b_disk.startswith(b"%PDF") and err2 == ""
    assert art_disk["bytes"] == b_disk

    # 3. Missing everywhere -> clean error
    b_miss, err3 = _resolve_exact_artifact_bytes({"bytes": b"", "path": str(tmp_path / "nope.pdf"), "format_ext": ".pdf"})
    assert b_miss == b"" and err3 != ""


def test_step3_and_away_download_buttons_use_on_click_ignore() -> None:
    src = Path("web_app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    checked_keys = {
        "durable_dl_",
        "instant_exact_dl_",
        "dl_blind_cert_btn_",
        "step3_dl_signoff_report_",
        "_dl_validated_",
    }
    found = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "download_button":
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            key_src = ast.unparse(kw["key"]) if "key" in kw else ""
            if any(tok in key_src for tok in checked_keys):
                found += 1
                assert "on_click" in kw, f"Missing on_click='ignore' on download_button key={key_src}"
                assert ast.unparse(kw["on_click"]) in ("'ignore'", '"ignore"')
    assert found >= 5
