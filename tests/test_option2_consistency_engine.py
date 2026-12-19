"""
tests/test_option2_consistency_engine.py
----------------------------------------
Fail-first regression suite for the Option 2 Consistency Engine:
  1. Atomic CIP/Email/Bare-URL/ISBN/LCC/DDC masking & sentinel survival (0 NT000 / __TERM_ leaks)
  2. Fused footnote detachment (both `diversity.1` and superscript `security2`, preserving `3.14`, `v2.1`, `BRCA1`)
  3. Whole-book Two-Track Canonical Name Lock (`Jajneswar Sethi` -> 1 spelling across 6 pages, all scripts,
     with proper-noun caution cap so common inflecting nouns are never frozen, and `is_human_locked` preserved)
  4. Book-scoped TM (`book_id` + `style_profile` + near-exact running headers) & Page 5->6 batch context dedupe
  5. Grammar-only Layer-2 prompt (no hardcoded genetics prompt on general/legal Hindi books), `[नोट]:` &
     Perso-Arabic leak removal in Hindi while Urdu (`urd`) stays 100% untouched
  6. Step 3 Zero-Bloat DP Sentence-Parity Audit (catches dropped sentence & cross-page duplicate, allows 1:2 split)
     + IndicTrans2 direction-level `1B -> base dist-320M/200M` fallback.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest


def test_01_page4_cip_email_url_isbn_lcc_ddc_atomic_masking() -> None:
    from translation.token_masker import (
        mask_non_translatable_tokens,
        repair_spaced_urls,
        unmask_non_translatable_tokens,
        verify_mask_survival,
    )

    cip_page4 = (
        "2021 ISBN: 978-93-90678-12-9 Price: Rs. 995.00 Printed at Thomson Press (India) Ltd | "
        "Writers Choice B-42 | Email: info@writerschoice.in | Web: writerschoice.in | "
        "LCC DS450.A783153 2021 | DDC 327.54058 23 | ISSN 0971-8052"
    )
    masked, tmap = mask_non_translatable_tokens(cip_page4)
    masked_values = set(tmap.values())

    # Atomic catalog & contact literals must each be masked as a single indivisible span
    assert "info@writerschoice.in" in masked_values
    assert "writerschoice.in" in masked_values
    assert any("DS450.A783153" in v for v in masked_values), f"LCC split across period! tmap={tmap}"
    assert any("327.54058" in v for v in masked_values), f"DDC code not masked atomically! tmap={tmap}"
    assert any("0971-8052" in v for v in masked_values), f"ISSN not masked atomically! tmap={tmap}"
    # Placeholders must have zero Latin 'NT'/'TERM', and IndicTrans2's IndicProcessor bridge
    # must strip '#' into «100N» so IndicProcessor never mutates #000 into <ID1>!
    from translation.indictrans2_translator import (
        _bridge_sentinels_for_indicprocessor,
        _unbridge_sentinels_after_indicprocessor,
    )

    for ph_key in tmap.keys():
        assert "NT" not in ph_key and "TERM" not in ph_key
    bridged_txt, bridge_map = _bridge_sentinels_for_indicprocessor(masked)
    assert "#" not in bridged_txt and "⟦" not in bridged_txt
    simulated_ip_out = bridged_txt.replace("«", '"').replace("»", '"')
    unbridged_txt = _unbridge_sentinels_after_indicprocessor(simulated_ip_out, bridge_map)

    restored = unmask_non_translatable_tokens(unbridged_txt, tmap)
    surv = verify_mask_survival(restored, tmap)
    assert surv["all_survived"] is True
    assert "DS450.A783153" in restored
    assert "info@writerschoice.in" in restored

    # Spaced bare-domain URL healing
    assert "writerschoice.in" in repair_spaced_urls("वेब: writerschoice . in और mea . gov . in")


def test_02_detach_fused_footnote_refs_punct_and_superscript() -> None:
    from translation.token_masker import detach_fused_footnote_refs

    s = "Religious and ethnic diversity.1 Regional security2 and bilateral treaties,14 shaped policy."
    out = detach_fused_footnote_refs(s)
    assert "diversity. 1" in out
    assert "security 2" in out
    assert "treaties, 14" in out

    # Must NEVER break decimals, versions, genes, chemicals, or URLs
    keep = "Pi is 3.14 in v2.1 with BRCA1, Cas9, p53, H2O, 2-AP, and https://example.org/v1."
    assert detach_fused_footnote_refs(keep) == keep


def test_03_whole_book_canonical_name_lock_across_pages_and_scripts(tmp_path: Path) -> None:
    from translation.consistency_memory import ConsistencyMemory, build_two_track_book_glossary_lock

    en_pages = [
        {"page_number": 1, "text": "Edited by Jajneswar Sethi. Countries and policies in Central Asia."},
        {"page_number": 2, "text": "Jajneswar Sethi analyzes regional countries and security policies."},
        {"page_number": 3, "text": "Preface by Dr. Jajneswar Sethi and Prof. Shyam Sundar Acharya."},
        {"page_number": 4, "text": "Copyright Jajneswar Sethi. Published in New Delhi."},
        {"page_number": 5, "text": "Prof. Shyam Sundar Acharya and Jajneswar Sethi conclude the chapter."},
        {"page_number": 6, "text": "Contributors include डॉ. Jajneswar Sethi and Prof. Shyam Sundar Acharya."},
    ]

    lock = build_two_track_book_glossary_lock(
        en_pages,
        source_lang="eng",
        target_lang="hin",
        translate_terms_fn=lambda terms: [
            "जज्ञेश्वर सेठी" if "Jajneswar Sethi" in t else "श्याम सुंदर आचार्य"
            for t in terms
        ],
        persist_path=tmp_path / "glossary_lock_hin.json",
        max_entities=50,
    )
    assert (tmp_path / "glossary_lock_hin.json").is_file()
    entity_locks = lock["track2_entities"]
    assert entity_locks.get("Jajneswar Sethi") == "जज्ञेश्वर सेठी"
    # Caution cap: common lowercase inflecting nouns must NEVER be frozen in Track 2!
    lowered_keys = {k.lower() for k in entity_locks}
    assert "countries" not in lowered_keys
    assert "policies" not in lowered_keys

    cm = ConsistencyMemory(
        source_lang="eng",
        target_lang="hin",
        domain_profile="general",
        entity_locks=entity_locks,
    )
    drifted_pages = [
        {"page_number": 1, "original_text": en_pages[0]["text"], "translated_text": "संपादक जगनेश्वर सेठी। मध्य एशिया के देशों में नीतियों का महत्व।"},
        {"page_number": 2, "original_text": en_pages[1]["text"], "translated_text": "जज्ञेश्वर सेठी क्षेत्रीय देशों और सुरक्षा नीतियों का विश्लेषण करते हैं।"},
        {"page_number": 3, "original_text": en_pages[2]["text"], "translated_text": "डॉ. ज्ञानेश्वर सेठी और प्रो. श्याम सुंदर आचार्य द्वारा प्रस्तावना।"},
        {"page_number": 4, "original_text": en_pages[3]["text"], "translated_text": "कॉपीराइट जजनेश्वर सेठी। नई दिल्ली में प्रकाशित।", "is_human_locked": True},
        {"page_number": 6, "original_text": en_pages[5]["text"], "translated_text": "योगदानकर्ताओं में डॉ. Jajneswar Sethi और प्रो. श्याम सुंदर Acharya शामिल हैं।"},
    ]
    for pg in drifted_pages:
        if not pg.get("is_human_locked"):
            pg["translated_text"] = cm.enforce_consistency(
                pg["original_text"], pg["translated_text"], page_number=pg["page_number"]
            )

    assert "जज्ञेश्वर सेठी" in drifted_pages[0]["translated_text"]
    assert "देशों में नीतियों" in drifted_pages[0]["translated_text"]  # Inflections intact!
    assert "जज्ञेश्वर सेठी" in drifted_pages[2]["translated_text"]
    assert "जजनेश्वर सेठी" in drifted_pages[3]["translated_text"]  # Human-locked untouched!
    assert "Jajneswar Sethi" not in drifted_pages[4]["translated_text"]
    assert "जज्ञेश्वर सेठी" in drifted_pages[4]["translated_text"]

    # Also works for non-Hindi Indic scripts (e.g. Telugu `tel` in general domain)
    cm_tel = ConsistencyMemory(
        source_lang="eng",
        target_lang="tel",
        domain_profile="general",
        entity_locks={"Jajneswar Sethi": "జజ్ఞేశ్వర్ సేథీ"},
    )
    fixed_tel = cm_tel.enforce_consistency(
        "Edited by Jajneswar Sethi.",
        "సంపాదకులు Jajneswar Sethi.",
        page_number=1,
    )
    assert "జజ్ఞేశ్వర్ సేథీ" in fixed_tel
    assert "Jajneswar Sethi" not in fixed_tel


def test_04_book_scoped_tm_and_page5_to_6_zero_duplicate_bleed() -> None:
    from services.humanizer_engine import polish_editorial_blocks_batch
    from translation.batch_optimizer import make_tm_key, normalize_header_near_key

    k_book_a = make_tm_key("ten1", "eng", "hin", "general", "Chapter 1", book_id="bookA", style_profile="natural_book")
    k_book_b = make_tm_key("ten1", "eng", "hin", "general", "Chapter 1", book_id="bookB", style_profile="natural_book")
    k_legal = make_tm_key("ten1", "eng", "hin", "general", "Chapter 1", book_id="bookA", style_profile="formal_legal")
    assert k_book_a != k_book_b
    assert k_book_a != k_legal

    h1 = normalize_header_near_key("VI INDIA'S STRATEGIC INTERESTS IN THE POST-SOVIET CENTRAL ASIA")
    h2 = normalize_header_near_key("14 INDIA'S STRATEGIC INTERESTS IN THE POST-SOVIET CENTRAL ASIA")
    assert h1 == h2 and "india's strategic interests" in h1

    page5_tail = (
        "रूस स्वयं एक मज़बूत भागीदार है; अतः यदि मास्को मध्य एशिया के विकास हेतु साझा प्रयास में "
        "क्षेत्रीय शक्तियों को एकजुट करने का नेतृत्व करे, तो सभी मध्य एशियाई राज्यों को लाभ होगा।"
    )
    page6_real = "अगले दशक में ऊर्जा गलियारे और व्यापार समझौते भारत की कूटनीति को नई दिशा देंगे।"

    def _echoing_llm(_sys: str, _usr: str, _temp: float) -> Dict[str, Any]:
        # Simulates LLM repeating Page 5's closing context sentence at the top of Page 6's block!
        return {
            "ok": True,
            "provider": "mock_llm",
            "content": json.dumps([
                {
                    "block_id": "p6_b1",
                    "polished_text": f"{page5_tail} {page6_real}",
                    "edit_action": "polished",
                    "issues_fixed": ["flow"],
                    "needs_human_review": False,
                    "human_review_reason": "",
                }
            ], ensure_ascii=False),
        }

    res = polish_editorial_blocks_batch(
        [
            {
                "block_id": "p6_b1",
                "block_type": "paragraph",
                "source_text": "In the next decade, energy corridors and trade agreements will shape India's diplomacy.",
                "raw_translated_text": page6_real,
            }
        ],
        source_lang="eng",
        target_lang="hin",
        tone_profile="natural_book",
        previous_context_summary=page5_tail,
        ai_call_fn=_echoing_llm,
    )
    out_txt = res["blocks"][0]["polished_text"]
    assert "रूस स्वयं एक मज़बूत भागीदार" not in out_txt, f"Page 5 context bled into Page 6: {out_txt!r}"
    assert "ऊर्जा गलियारे" in out_txt


def test_05_grammar_only_humanizer_prompt_and_post_polish_purity() -> None:
    from services.humanizer_engine import humanize_translation_paragraph, polish_editorial_blocks_batch

    captured_prompts: List[str] = []

    def _mock_http_post(_url: str, payload: Dict[str, Any], _hdrs: Dict[str, str], _timeout: float) -> Dict[str, Any]:
        sys_msg = payload["messages"][0]["content"]
        captured_prompts.append(sys_msg)
        return {
            "choices": [
                {
                    "message": {
                        "content": '[नोट (Note)]: "इस क्षेत्र میں बढ़ता इस्लामी कट्टरता एक गंभीर चुनौती تھا।"'
                    }
                }
            ]
        }

    res_hi = humanize_translation_paragraph(
        source_text="Growing Islamic radicalism in this region was a serious challenge.",
        draft_translation="इस क्षेत्र में बढ़ता इस्लामी कट्टरता एक गंभीर चुनौती था।",
        source_lang="eng",
        target_lang="hin",
        tone_profile="formal_legal",
        http_post_fn=_mock_http_post,
    )
    assert captured_prompts, "System prompt was not sent"
    assert "university genetics textbook" not in captured_prompts[0].lower(), (
        f"Hardcoded genetics prompt leaked into Formal Legal Hindi job: {captured_prompts[0]!r}"
    )
    assert "[नोट" not in res_hi["text"]
    assert "میں" not in res_hi["text"] and "تھا" not in res_hi["text"]
    assert "बढ़ती इस्लामी कट्टरता" in res_hi["text"]

    # Urdu (`urd`) MUST keep Perso-Arabic script completely untouched!
    res_urd = polish_editorial_blocks_batch(
        [
            {
                "block_id": "u1",
                "source_text": "This agreement was signed in this region.",
                "raw_translated_text": "یہ معاہدہ اس خطے میں طے پایا تھا۔",
            }
        ],
        source_lang="eng",
        target_lang="urd",
        ai_call_fn=lambda _s, _u, _t: {
            "ok": True,
            "provider": "mock",
            "content": json.dumps([
                {
                    "block_id": "u1",
                    "polished_text": "یہ معاہدہ اس خطے میں طے پایا تھا۔",
                    "edit_action": "unchanged",
                }
            ], ensure_ascii=False),
        },
    )
    assert "میں" in res_urd["blocks"][0]["polished_text"]
    assert "تھا" in res_urd["blocks"][0]["polished_text"]


def test_06_step3_sentence_parity_audit_and_direction_fallback(tmp_path: Path) -> None:
    from services.human_authenticity_gate import run_blind_human_authenticity_certification
    from translation.indictrans2_translator import IndicTrans2Translator

    # 6a. Page 1 drops 2 middle sentences; Page 2 duplicates Page 1's closing sentence; Page 3 has valid 1:2 literary split
    p1_src = (
        "Central Asia holds vast mineral reserves. "
        "Kazakhstan leads uranium production globally. "
        "Turkmenistan supplies natural gas pipelines to neighboring markets. "
        "Uzbekistan anchors regional transport corridors. "
        "India expanded diplomatic missions across all five capitals."
    )
    p1_hi_dropped = (
        "मध्य एशिया में विशाल खनिज भंडार मौजूद हैं। "
        "भारत ने सभी पाँच राजधानियों में अपने राजनयिक मिशनों का विस्तार किया।"
    )
    p2_src = "New air freight routes reduced transit times significantly. Bilateral trade grew steadily."
    p2_hi_dup = (
        "भारत ने सभी पाँच राजधानियों में अपने राजनयिक मिशनों का विस्तार किया। "
        "नए एयर फ्रेट मार्गों ने पारगमन समय को काफी कम कर दिया। द्विपक्षीय व्यापार में लगातार वृद्धि हुई।"
    )
    p3_src = "Regional connectivity strengthens mutual prosperity across Eurasia while fostering cultural exchange."
    p3_hi_split = (
        "क्षेत्रीय संपर्क यूरेशिया में पारस्परिक समृद्धि को मज़बूत करता है। "
        "साथ ही यह सांस्कृतिक आदान-प्रदान को भी बढ़ावा देता है।"
    )

    cert = run_blind_human_authenticity_certification(
        [
            {"page_number": 1, "original_text": p1_src, "translated_text": p1_hi_dropped},
            {"page_number": 2, "original_text": p2_src, "translated_text": p2_hi_dup},
            {"page_number": 3, "original_text": p3_src, "translated_text": p3_hi_split},
        ],
        target_lang="hin",
        auto_polish=False,
    )
    p1_sigs = {i["signal"] for i in cert["page_reports"][0]["issues"]}
    p2_sigs = {i["signal"] for i in cert["page_reports"][1]["issues"]}
    p3_sigs = {i["signal"] for i in cert["page_reports"][2]["issues"]}
    assert "sentence_parity" in p1_sigs, f"Failed to flag dropped middle sentences on Page 1: {cert['page_reports'][0]}"
    assert "cross_page_duplicate" in p2_sigs, f"Failed to flag Page 1->2 duplicate sentence: {cert['page_reports'][1]}"
    assert "sentence_parity" not in p3_sigs, f"False positive on valid 1:2 literary split: {cert['page_reports'][2]}"
    worst_pnums = [w["page_number"] for w in cert["worst_pages"]]
    assert 1 in worst_pnums and 2 in worst_pnums

    # 6b. IndicTrans2 direction-level fallback: 1B has `en-indic` only, base `indictrans2` has `indic-indic`
    base_dir = tmp_path / "models" / "indictrans2" / "indic-indic"
    oneb_en = tmp_path / "models" / "indictrans2-1b" / "en-indic"
    base_dir.mkdir(parents=True)
    oneb_en.mkdir(parents=True)
    for d in (base_dir, oneb_en):
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"weights")
        (d / "tokenizer.json").write_text("{}", encoding="utf-8")

    tr_1b = IndicTrans2Translator(models_root=tmp_path / "models" / "indictrans2-1b", fallback_models_root=tmp_path / "models" / "indictrans2")
    assert tr_1b.is_direction_installed("en-indic") is True
    assert tr_1b.is_direction_installed("indic-indic") is True
    assert tr_1b.get_direction_dir("indic-indic") == base_dir
