"""
tests/test_hi_pipeline_completeness_and_acronyms.py
---------------------------------------------------
Step 6 verification suite covering all 6 English->Hindi book quality fixes:
  1. Long-paragraph sentence splitting without mid-sentence truncation
  2. Protected terms & acronyms (DNA, mRNA, ATP, NaOH, 2-AP, 3-MI, 6-MI, 6-MAP, pyrrolo-dC, E. coli, 70-95%, 0.68, 100 times)
  3. Acronym inner-danda repair (`ए। टी। पी।` -> `ATP`, `डी। एन। ए।` -> `DNA`, `मैसेंजर आर। एन। ए।` -> `mRNA`)
  4. Glued-join repair (`clay.These` -> `clay. These`) without breaking decimals/URLs/binomials
  5. Hard completeness gate (< 60% words or trailing `...` retries sentence-by-sentence; flags red triage if still short)
  6. TranslationMemoryCache.get_validated() evicts truncated/empty/ellipsis entries
  7. Bullet-block integrity (detached `•` merged with its text block)
  8. Target-script purity allows protected scientific terms while blocking real English
  9. tools/hi_quality_audit.py end-to-end PDF audit
 10. Ollama refine prompt uses exact Step-5 scientific Hindi system prompt
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pymupdf

from ocr.hybrid_page_router import HybridPageRouter
from services.humanizer_engine import humanize_translation_paragraph
from tools.hi_quality_audit import audit_pdfs
from translation.batch_optimizer import TranslationMemoryCache, compute_tm_key
from translation.hindi_rules import apply_pre_editor_hindi_rules
from translation.indictrans2_translator import IndicTrans2Translator
from translation.script_guard import verify_target_script
from translation.token_masker import (
    find_unprotected_latin_words,
    mask_non_translatable_tokens,
    repair_glued_joins,
    unmask_non_translatable_tokens,
    verify_mask_survival,
)
from translation.translation_pipeline import translate_units_batch
from translation.base_translator import TranslationOutput


def test_long_paragraph_split_at_sentences_never_cuts_mid_sentence():
    para = (
        "Fluorescent base analogues such as 2-AP, 3-MI, 6-MI, 6-MAP, and pyrrolo-dC are widely used to study DNA and RNA structure. "
        "In E. coli cells, ATP and GTP provide energy for nucleic acid synthesis at 70-95% efficiency. "
        "Figure 2.1 (Fig. 2.1) illustrates how NaOH at 0.68 mM alters duplex stability by 100 times. "
        "Senescence and apoptosis are tightly regulated pathways controlled by p53 and BRCA1 in mammalian organisms. "
        "Furthermore, mRNA and miRNA interactions in the 3' UTR determine translational output across tissues."
    )
    chunks = IndicTrans2Translator.split_long_paragraph_at_sentences(para, max_chars=240)
    assert len(chunks) >= 3
    # Every chunk ends cleanly at sentence punctuation and never splits inside Fig. or E. coli
    for ch in chunks:
        assert len(ch) <= 260
        assert not ch.endswith("Fig.")
        assert not ch.endswith("E.")
    assert " ".join(chunks) == para


def test_protected_terms_and_acronyms_roundtrip():
    src = (
        "In E. coli, DNA, RNA, mRNA, miRNA, tRNA, rRNA, ATP, ADP, GTP, PCR, UTR, and HGNC "
        "interact with NaOH, 2-AP, 3-MI, 6-MI, 6-MAP, and pyrrolo-dC in 70-95% water at 0.68 mM (100 times)."
    )
    masked, tmap = mask_non_translatable_tokens(src)
    assert len(tmap) >= 15
    # None of the protected terms should be exposed as raw Latin letters to NMT
    for tok in ("DNA", "mRNA", "ATP", "NaOH", "2-AP", "3-MI", "6-MI", "6-MAP", "pyrrolo-dC", "E. coli", "70-95%", "0.68 mM"):
        assert tok in tmap.values(), f"Expected {tok!r} to be protected"
        assert tok not in masked
    # "100 times" must NOT be masked so IndicTrans2 translates it to "100 गुना" (no leftover Latin "times")
    assert "100 times" not in tmap.values()
    restored = unmask_non_translatable_tokens(masked, tmap)
    assert restored == src
    assert verify_mask_survival(restored, tmap)["all_survived"] is True


def test_acronym_inner_danda_repair_and_glued_joins():
    broken = "कोशिका में डी। एन। ए।, मैसेंजर आर। एन। ए। और ए। टी। पी। 2AP के साथ कार्य करते हैं।यह महत्वपूर्ण है।"
    fixed = apply_pre_editor_hindi_rules("DNA mRNA ATP 2-AP", broken, target_lang="hin", domain_profile="general")
    assert "DNA" in fixed and "mRNA" in fixed and "ATP" in fixed and "2-AP" in fixed
    assert "डी। एन। ए।" not in fixed and "ए। टी। पी।" not in fixed
    assert "हैं। यह" in fixed

    assert repair_glued_joins("Particles bind to clay.These ions dissolve at 0.68 mM in E. coli.") == (
        "Particles bind to clay. These ions dissolve at 0.68 mM in E. coli."
    )


def test_tm_cache_evicts_truncated_and_ellipsis_entries(tmp_path: Path):
    tm = TranslationMemoryCache(db_path=tmp_path / "tm.sqlite3")
    src = "Fluorescent base analogues are widely used in biophysical studies of DNA."
    k = compute_tm_key(tenant_id="t1", source_lang="eng", target_lang="hin", domain="general", text=src)
    tm.put_many("t1", [(k, "छोटा...")])
    assert tm.get_validated(k, src) is None
    assert tm.get(k) is None  # evicted from both RAM and SQLite


def test_completeness_gate_retries_sentence_by_sentence_and_flags_persistent_failure():
    class _TruncatingThenGoodTranslator:
        def __init__(self) -> None:
            self.calls = 0

        def get_name(self) -> str:
            return "FakeIndicTrans2"

        def translate_batch(self, texts: List[str], source: str, target: str, max_length: int = 512) -> List[TranslationOutput]:
            self.calls += 1
            outs = []
            for t in texts:
                if self.calls == 1:
                    # Simulate truncated paragraph ending with ellipsis
                    outs.append(TranslationOutput("यह बहुत छोटा...", source, target))
                else:
                    outs.append(TranslationOutput("यह कोशिका जीवविज्ञान में एक पूर्ण वैज्ञानिक वाक्य का सटीक हिन्दी अनुवाद है।", source, target))
            return outs

        def translate(self, text: str, source: str, target: str) -> TranslationOutput:
            return self.translate_batch([text], source, target)[0]

    tr = _TruncatingThenGoodTranslator()
    units = [
        {
            "unit_id": "p40_u1",
            "block_type": "paragraph",
            "english_text": (
                "Fluorescent base analogues are powerful probes for nucleic acid structure. "
                "They allow direct measurement of local conformational dynamics in solution."
            ),
        }
    ]
    out = translate_units_batch(units, page_number=40, translator=tr, source_lang="eng", target_lang="hin", domain_profile="general")
    assert tr.calls >= 2
    assert not out[0]["translated_text"].endswith("...")
    assert not out[0].get("completeness_failed")

    # Persistent truncation must flag unit for red triage card
    class _AlwaysShortTranslator(_TruncatingThenGoodTranslator):
        def translate_batch(self, texts: List[str], source: str, target: str, max_length: int = 512) -> List[TranslationOutput]:
            return [TranslationOutput("अधूरा...", source, target) for _ in texts]

    units2 = [{"unit_id": "p118_u1", "block_type": "paragraph", "english_text": units[0]["english_text"]}]
    out2 = translate_units_batch(units2, page_number=118, translator=_AlwaysShortTranslator(), source_lang="eng", target_lang="hin")
    assert out2[0].get("needs_human_review") is True
    assert out2[0].get("completeness_failed") is True


def test_script_guard_allows_protected_terms_but_blocks_english():
    sci_hi = "E. coli में DNA, mRNA और ATP 70-95% पानी तथा 2-AP के साथ कार्य करते हैं।"
    assert verify_target_script("In E. coli DNA mRNA ATP 70-95% 2-AP work.", sci_hi, "eng", "hin")["ok"] is True
    assert find_unprotected_latin_words(sci_hi) == []

    bad_mix = "कोशिका में organism और protein आवश्यक हैं।"
    assert set(find_unprotected_latin_words(bad_mix)) == {"organism", "protein"}


def test_bullet_block_integrity_merges_detached_bullet():
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_htmlbox(pymupdf.Rect(46, 108, 62, 128), "<div>•</div>")
    pg.insert_textbox(pymupdf.Rect(68, 108, 520, 150), "DNA replication is semiconservative in all living cells.", fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()

    routed = HybridPageRouter().route_pdf(pdf_bytes)
    regs = routed["pages"][0]["text_regions"]
    assert all(r["text"].strip() != "•" for r in regs), f"Detached bullet found: {regs}"
    assert any(r["text"].strip().startswith("•") and "DNA replication" in r["text"] for r in regs)


def test_ollama_refine_uses_exact_scientific_hindi_prompt():
    captured: Dict[str, Any] = {}

    def _fake_post(url, payload, headers, timeout):
        captured["payload"] = payload
        return {"choices": [{"message": {"content": "DNA और ATP कोशिकाओं में 70-95% जल के साथ कार्य करते हैं।"}}]}

    res = humanize_translation_paragraph(
        source_text="DNA and ATP work with 70-95% water in cells.",
        draft_translation="DNA और ATP कोशिकाओं में 70-95% पानी के साथ काम करते हैं।",
        source_lang="eng",
        target_lang="hin",
        http_post_fn=_fake_post,
    )
    sys_prompt = captured["payload"]["messages"][0]["content"]
    assert "university genetics textbook" in sys_prompt
    assert "Never summarise, never shorten, never skip a sentence, and never end with an ellipsis." in sys_prompt
    assert "NCERT" in sys_prompt
    assert res.get("text") or res.get("humanized_text")


def test_hi_quality_audit_pdf_end_to_end(tmp_path: Path):
    en_p = tmp_path / "en.pdf"
    hi_p = tmp_path / "hi.pdf"

    d1 = pymupdf.open()
    p1 = d1.new_page()
    p1.insert_textbox(pymupdf.Rect(50, 50, 540, 200), "In E. coli, DNA and ATP use 70-95% water and 2-AP at 0.68 mM.")
    d1.save(str(en_p))
    d1.close()

    d2 = pymupdf.open()
    p2 = d2.new_page()
    p2.insert_htmlbox(
        pymupdf.Rect(50, 50, 540, 200),
        "<div>E. coli में DNA और ATP 70-95% पानी और 0.68 mM पर 2-AP का उपयोग करते हैं।</div>",
    )
    d2.save(str(hi_p))
    d2.close()

    rep = audit_pdfs(en_p, hi_p)
    assert rep["summary"]["all_targets_passed"] is True
    assert rep["summary"]["total_trailing_ellipses"] == 0
    assert rep["summary"]["total_leftover_latin"] == 0
    assert rep["summary"]["total_acronym_dandas"] == 0
    assert rep["summary"]["pages_missing_digits"] == []


def test_fix1_general_acronyms_sequences_and_negative_cases():
    src = (
        "Introduction: The study compares GM, FRET, XNA, SECIS, TAL, GC, AU, "
        "ATCGA, AUCAGC, tCO, tC, 2-AP, dC, and pyrrolo-dC in cells. However, results vary."
    )
    masked, tmap = mask_non_translatable_tokens(src)
    for tok in ("GM", "FRET", "XNA", "SECIS", "TAL", "GC", "AU", "ATCGA", "AUCAGC", "tCO", "tC", "2-AP", "dC", "pyrrolo-dC"):
        assert tok in tmap.values(), f"Expected {tok!r} to be masked"
    # Negative assertions: normal capitalized English prose & Hindi words must NOT be masked
    for normal in ("Introduction", "The", "However"):
        assert normal not in tmap.values() and normal in masked
    hi_masked, hi_map = mask_non_translatable_tokens("यह सामान्य हिन्दी वाक्य है।")
    assert hi_map == {} and "हिन्दी" in hi_masked
    # Generic inner-danda safety net
    repaired = apply_pre_editor_hindi_rules(
        src,
        "एफ। आर। ई। टी।, जी। एम।, ए। टी। सी। जी। ए। और टी। ए। एल। का उपयोग।",
        target_lang="hin",
        domain_profile="general",
    )
    assert "FRET" in repaired and "GM" in repaired and "ATCGA" in repaired and "TAL" in repaired


def test_fix2_intrablock_bullet_newline_joined():
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_htmlbox(
        pymupdf.Rect(40, 80, 520, 220),
        "<div>•<br/>Thiol reactive: thiol containing nucleotides react with fluorophores.</div>",
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    routed = HybridPageRouter().route_pdf(pdf_bytes)
    joined_all = "\n".join(r["text"] for r in routed["pages"][0]["text_regions"])
    assert "•\n" not in joined_all
    assert "• Thiol" in joined_all or "Thiol" in joined_all


def test_fix3_fix4_and_extras_1_2_3():
    from tools.hi_quality_audit import audit_page_texts, is_protected_latin_token
    from translation.token_masker import apply_scientific_glossary_placeholders

    # Fix 3: hyphenated protected terms
    assert is_protected_latin_token("RNA-") is True
    assert is_protected_latin_token("RNA-निर्भर") is True
    assert is_protected_latin_token("organism") is False

    # Fix 4: 1% and 70-95% survival + "1 प्रतिशत" -> "1%"
    m_pct, pct_map = mask_non_translatable_tokens("About 1% of genes and 70-95% water are affected.")
    assert "1%" in pct_map.values() and "70-95%" in pct_map.values()
    assert "1%" in apply_pre_editor_hindi_rules("About 1% of genes.", "लगभग 1 प्रतिशत जीन।", target_lang="hin", domain_profile="general")

    # Extra 1: senescence & quiescence placeholder lock (first-use gloss + single subsequent form)
    seen = set()
    m1, g1 = apply_scientific_glossary_placeholders("Senescence and quiescence differ. Senescence is permanent; quiescence is reversible.", seen_terms=seen)
    r1 = unmask_non_translatable_tokens(m1, g1)
    assert "सेनेसेंस (जीर्णता)" in r1 and "क्वाइएसेंस (निष्क्रियता)" in r1
    assert r1.count("सेनेसेंस") == 2 and r1.count("क्वाइएसेंस") == 2

    # Extra 2 & Extra 3: glued Latin<->Devanagari + Devanagari acronyms -> Latin
    cleaned = apply_pre_editor_hindi_rules(
        "DNA damage and mtDNA and ATP in signaling.Unregulated",
        "DNAनुकसान और एमटीडीएनए तथा डीएनए और एटीपी signaling.Unregulated विश्लेषण32",
        target_lang="hin",
        domain_profile="general",
    )
    assert "DNA नुकसान" in cleaned
    assert "mtDNA" in cleaned and "ATP" in cleaned
    assert "डीएनए" not in cleaned and "एटीपी" not in cleaned and "एमटीडीएनए" not in cleaned
    assert "signaling. Unregulated" in cleaned
    assert "विश्लेषण 32" in cleaned

    rep = audit_page_texts("In E. coli, DNA and ATP with 1% and senescence.", "E. coli में DNA और ATP 1% तथा सेनेसेंस के साथ हैं।", 201)
    assert rep["dev_acronym_count"] == 0
    assert rep["glued_latin_dev_count"] == 0
    assert rep["all_digits_preserved"] is True


def test_items_1_to_7_heading_spaces_mrna_bullets_glossary_and_affymetrix():
    from tools.hi_quality_audit import audit_page_texts, is_protected_latin_token
    from translation.token_masker import apply_scientific_glossary_placeholders

    # Item 1: exact-match dC, tC, tCO, Affymetrix
    for tok in ("dC", "tC", "tCO", "Affymetrix"):
        assert is_protected_latin_token(tok) is True

    # Item 3: exact heading "सेनेसेंस (जीर्णता) और एपोप्टोसिस" never glues spaces around restored placeholder
    seen: set = set()
    m_h, g_h = apply_scientific_glossary_placeholders("Senescence and Apoptosis", seen_terms=seen)
    # Simulate NMT dropping spaces around placeholder: "⟦#500#⟧और⟦#501#⟧"
    glued_nmt = m_h.replace(" and ", "और")
    restored_h = unmask_non_translatable_tokens(glued_nmt, g_h)
    assert restored_h == "सेनेसेंस (जीर्णता) और एपोप्टोसिस", repr(restored_h)

    # Item 2, 4, 6, 7: mRNAs plural masked, base analogues + Affymetrix repaired, damage/mutation/induction locked
    m_pl, pl_map = mask_non_translatable_tokens("Eukaryotic mRNAs and Affymetrix chips use 3-MI, 6-MI, 6-MAP, pyrrolo-dC.")
    for tok in ("mRNAs", "Affymetrix", "3-MI", "6-MI", "6-MAP", "pyrrolo-dC"):
        assert tok in pl_map.values(), f"Missing {tok!r}"
    fixed = apply_pre_editor_hindi_rules(
        "DNA damage and mutation; induction of senescence; Affymetrix; mRNA; 3-MI, 6-MI, 6-MAP, pyrrolo-dC",
        "DNA नुकसान और परिवर्तन; सेनेसेंस को शामिल करना; एफिमेट्रिक्स; एम.आर.एनए; 3-एम। आई., 6-मी., 6-एमएपी, पायरोलो-डीसी",
        target_lang="hin",
        domain_profile="general",
    )
    assert "क्षति" in fixed and "नुकसान" not in fixed
    assert "उत्परिवर्तन" in fixed
    assert "प्रेरण" in fixed and "शामिल करना" not in fixed
    assert "Affymetrix" in fixed and "एफिमेट्रिक्स" not in fixed
    assert "mRNA" in fixed and "3-MI" in fixed and "6-MI" in fixed and "6-MAP" in fixed and "pyrrolo-dC" in fixed

    # Item 4 audit blind spot: mixed period/danda and base-analogue Devanagari caught!
    bad_p40 = audit_page_texts("3-MI, 6-MI, 6-MAP, pyrrolo-dC", "3-एम। आई., 6-मी., 6-एमएपी, पायररोलो-डीसी", 40)
    assert bad_p40["acronym_danda_count"] >= 1
    assert bad_p40["dev_acronym_count"] >= 3


def test_placeholder_corruption_detector_and_term_count_parity():
    from tools.hi_quality_audit import audit_page_texts
    from translation.token_masker import detect_placeholder_corruption

    assert detect_placeholder_corruption("DNA ID1> #और उत्परिवर्तन, जैसे IT1., IG4.") != []
    assert detect_placeholder_corruption("E. coli में DNA और ATP 70-95% जल के साथ कार्य करते हैं।") == []

    bad = audit_page_texts(
        "DNA and mtDNA with 3-MI, 6-MI, 6-MAP, 2-AP, ATP, tC, tCO, FRET.",
        "DNA ID1> #और 2-AP के साथ IT1. कार्य।",
        40,
    )
    assert bad["placeholder_corrupt_count"] >= 2
    bad_terms = {m["term"] for m in bad["term_count_mismatches"]}
    assert {"mtDNA", "3-MI", "6-MI", "6-MAP", "ATP", "tC", "tCO", "FRET"} <= bad_terms


def test_v5_occurrence_survival_glossary_grammar_scope_tcnitro_and_parens():
    from tools.hi_quality_audit import audit_page_texts

    # 1. verify_mask_survival must catch partial drops (DNA 3 -> 2)
    tmap = {"⟦#000#⟧": "DNA", "⟦#001#⟧": "DNA", "⟦#002#⟧": "DNA"}
    assert verify_mask_survival("DNA और DNA दो बार।", tmap)["all_survived"] is False
    assert verify_mask_survival("DNA, DNA और DNA तीन बार।", tmap)["all_survived"] is True

    # 2. Glossary grammar: "induction of senescence and apoptosis" -> "के प्रेरण को" (never "को प्रेरण")
    g_out = apply_pre_editor_hindi_rules(
        "Therefore, the induction of senescence and apoptosis is considered part of a strategy.",
        "इसलिए सेनेसेंस और एपोप्टोसिस को प्रेरण कैंसर से सुरक्षा की रणनीति का हिस्सा माना जाता है।",
        target_lang="hin",
        domain_profile="general",
    )
    assert "के प्रेरण को" in g_out and "को प्रेरण" not in g_out

    # 3. Glossary scope: "a mutation is a change in the base sequence" keeps परिवर्तन for "change"!
    m_out = apply_pre_editor_hindi_rules(
        "In contrast to DNA damage, a mutation is a change in the base sequence of the DNA.",
        "DNA क्षति के विपरीत, एक उत्परिवर्तन DNA के आधार अनुक्रम में एक परिवर्तन है।",
        target_lang="hin",
        domain_profile="general",
    )
    assert "एक उत्परिवर्तन DNA के आधार अनुक्रम में एक परिवर्तन है" in m_out

    # 4. Spelling variants normalized ("सेनसेन्स" -> "सेनेसेंस", "क्वाइसेंस" -> "क्वाइएसेंस")
    sp_out = apply_pre_editor_hindi_rules(
        "Senescence and quiescence differ.",
        "सेनसेन्स और क्वाइसेंस भिन्न हैं।",
        target_lang="hin",
        domain_profile="general",
    )
    assert "सेनेसेंस" in sp_out and "सेनसेन्स" not in sp_out
    assert "क्वाइएसेंस" in sp_out and "क्वाइसेंस" not in sp_out

    # 5. Page 40: "6-MI आइ.,6-MAP", "TC निट्रो" -> "tCnitro", "tC ओ।" -> "tCO", "वी. आई." -> "VI", "आर. बी. एस." -> "RBS"
    p40_out = apply_pre_editor_hindi_rules(
        "3-MI, 6-MI, 6-MAP, tCnitro, tCO, VI, RBS",
        "3-MI, 6-MI आइ.,6-MAP, TC निट्रो, tC ओ।, वी. आई., आर. बी. एस.",
        target_lang="hin",
        domain_profile="general",
    )
    assert "6-MI आइ." not in p40_out and "tCnitro" in p40_out and "tCO" in p40_out and "VI" in p40_out and "RBS" in p40_out

    # 6. Audit parenthesis balance check
    unbal = audit_page_texts("Yield (0.68) reduced (appr. 100 times).", "उपज (0.68) कम 100 गुना)।", 40)
    assert unbal["parens_balanced"] is False
    bal = audit_page_texts("Yield (0.68) reduced (appr. 100 times).", "उपज (0.68) कम (लगभग 100 गुना)।", 40)
    assert bal["parens_balanced"] is True


def test_v6_6mi_fragment_comma_space_doubled_phrase_and_paren_balance():
    out = apply_pre_editor_hindi_rules(
        "Yield (0.68) reduced (appr. 100 times) for 3-MI, 6-MI, 6-MAP, tC, tCnitro.",
        "उपज (0.68) कम 100 गुना) जैसे 3-MI, 6-MI आइ.,6-MAP, टी. सी.,tCnitro आसपास के आसपास के लिए।",
        target_lang="hin",
        domain_profile="general",
    )
    assert "6-MI आइ." not in out and "6-MI, 6-MAP" in out
    assert ", tCnitro" in out
    assert "tC" in out and "टी. सी." not in out
    assert "आसपास के आसपास के" not in out
    assert out.count("(") == out.count(")")


def test_v7_chemical_commas_not_split_and_wrapped_parens_joined():
    # 1. Chemical names & decimals with commas between digits must NEVER be split
    chem_src = "1,3-diaza, 2,4-D, 1,3-butadiene, 1,2,3-triol, and 1,5 mg"
    chem_hi = "1,3-डायज़ा, 2,4-D, 1,3-ब्यूटाडाइन, 1,2,3-ट्रायोल, और 1,5 mg"
    out = apply_pre_editor_hindi_rules(chem_src, chem_hi, target_lang="hin", domain_profile="general")
    for intact in ("1,3-डायज़ा", "2,4-D", "1,3-ब्यूटाडाइन", "1,2,3-ट्रायोल", "1,5 mg"):
        assert intact in out, f"Split chemical comma in {out!r}"

    # 2. Wrapped parenthesis across two lines joined BEFORE translation in HybridPageRouter
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_htmlbox(
        pymupdf.Rect(40, 80, 520, 200),
        "<div>Negative Genetic Engineering (Cure and<br/>Therapy); GM food controversy</div>",
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    routed = HybridPageRouter().route_pdf(pdf_bytes)
    joined = "\n".join(r["text"] for r in routed["pages"][0]["text_regions"])
    assert "(Cure and Therapy)" in joined, repr(joined)
