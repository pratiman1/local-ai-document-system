"""
tests/test_language_wise_glossaries.py
--------------------------------------
Comprehensive pure-Python tests for:
  1. All 12 Indic languages in `LANGUAGE_PROFILES`: >=20 academic & >=20 STEM terms each
     (`hin` >=40 STEM terms), zero empty strings, zero duplicate lowercase keys, and
     100% pure target script (zero cross-script character bleed!).
  2. Opt-in `stem` domain profile isolation in `GlossaryManager` & `UnifiedGlossary`
     (4-layer precedence preserved; `general` and `hospitality` untouched).
  3. `TerminologyStore.seed_default_terms(pack="stem"|"all")`,
     `import_tenant_language_terms()`, and `learn_approved_suggestion()`.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.language_profiles import LANGUAGE_PROFILES, count_target_script_chars
from services.terminology_store import TerminologyStore
from translation.domain_profiles import (
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    STEM_DOMAIN_PROFILE,
    VALID_DOMAIN_PROFILES,
    is_stem_profile,
    normalize_domain_profile,
)
from translation.indic_text_processor import GlossaryManager
from translation.unified_glossary import resolve_unified_glossary

INDIC_12 = ("hin", "mar", "guj", "pan", "ben", "asm", "ori", "tel", "tam", "kan", "mal", "urd")


def test_all_12_indic_profiles_have_clean_pure_script_glossaries() -> None:
    assert {DEFAULT_DOMAIN_PROFILE, HOSPITALITY_DOMAIN_PROFILE, STEM_DOMAIN_PROFILE} == VALID_DOMAIN_PROFILES
    assert is_stem_profile("stem") is True
    assert is_stem_profile("general") is False
    assert normalize_domain_profile("STEM") == "stem"

    for lang in INDIC_12:
        prof = LANGUAGE_PROFILES[lang]
        assert len(prof.default_academic_terms) >= 20, f"{lang} academic < 20"
        assert len(prof.default_stem_terms) >= 20, f"{lang} stem < 20"

        for label, mapping in (("academic", prof.default_academic_terms), ("stem", prof.default_stem_terms)):
            seen_lower: set[str] = set()
            for src_t, tgt_t in mapping.items():
                assert src_t.strip() and tgt_t.strip(), f"Empty term in {lang}.{label}: {src_t!r}"
                low = src_t.strip().lower()
                assert low not in seen_lower, f"Duplicate key in {lang}.{label}: {src_t!r}"
                seen_lower.add(low)
                in_sc, foreign = count_target_script_chars(tgt_t, lang)
                assert in_sc > 0 and foreign == 0, f"Script bleed in {lang}.{label} ({src_t} -> {tgt_t!r}): in={in_sc}, foreign={foreign}"

    hin_stem = LANGUAGE_PROFILES["hin"].default_stem_terms
    assert len(hin_stem) >= 40
    for req in ("Organic Synthesis", "Trigonal Planar", "Octahedral", "Lewis Structure", "Covalent Bond", "Dipole Moment"):
        assert req in hin_stem, req


def test_glossary_manager_stem_profile_is_opt_in_and_isolated() -> None:
    gm_gen = GlossaryManager(domain_profile="general")
    gm_hosp = GlossaryManager(domain_profile="hospitality")
    gm_stem = GlossaryManager(domain_profile="stem")

    for lang in INDIC_12:
        g_stem = gm_stem.get_glossary("eng", lang)
        assert "Organic Synthesis" in g_stem, f"Missing Organic Synthesis in {lang}"
        assert g_stem["Organic Synthesis"] == LANGUAGE_PROFILES[lang].default_stem_terms["Organic Synthesis"]
        assert "organic synthesis" in g_stem

    # Isolation: hospitality stays untouched; general does not leak STEM terms
    assert "Organic Synthesis" not in gm_gen.get_glossary("eng", "hin")
    assert "Organic Synthesis" not in gm_hosp.get_glossary("eng", "hin")
    assert gm_hosp.get_glossary("eng", "tam") == {}
    assert gm_hosp.get_glossary("eng", "mal") == {}


def test_unified_glossary_4_layer_precedence_with_stem(tmp_path: Path) -> None:
    db_p = tmp_path / "book_terminology.db"
    ts = TerminologyStore(db_p)
    ts.upsert_term(
        tenant_id="ten_stem",
        book_context="bk_chem",
        source_lang="eng",
        target_lang="hin",
        source_term="Catalyst",
        approved_translation="कस्टमाइज्ड उत्प्रेरक",
        is_approved=True,
    )
    ug = resolve_unified_glossary(
        source_lang="eng",
        target_lang="hin",
        domain_profile="stem",
        tenant_id="ten_stem",
        book_context="bk_chem",
        terminology_db_path=db_p,
        extra_glossary={"Solvent": "विशेष विलायक"},
    )
    assert ug.terms["Organic Synthesis"] == "कार्बनिक संश्लेषण"     # Layer 1 (STEM)
    assert ug.terms["Catalyst"] == "कस्टमाइज्ड उत्प्रेरक"           # Layer 3 beats Layer 1
    assert ug.terms["Solvent"] == "विशेष विलायक"                     # Layer 4 beats Layer 1


def test_terminology_store_seed_import_and_learn(tmp_path: Path) -> None:
    ts = TerminologyStore(tmp_path / "terms.db")

    # Seed STEM pack without overwriting human lock
    ts.upsert_term(
        tenant_id="ten_1",
        book_context="chem_v1",
        source_lang="eng",
        target_lang="hin",
        source_term="Catalyst",
        approved_translation="मेरा उत्प्रेरक",
        is_approved=True,
    )
    n_stem = ts.seed_default_terms(tenant_id="ten_1", book_context="chem_v1", source_lang="eng", target_lang="hin", pack="stem")
    assert n_stem >= 40
    gloss_v1 = ts.export_approved_glossary(tenant_id="ten_1", book_context="chem_v1", source_lang="eng", target_lang="hin")
    assert gloss_v1["Catalyst"] == "मेरा उत्प्रेरक"

    # Seed 'all' adds academic terms cleanly
    n_all = ts.seed_default_terms(tenant_id="ten_1", book_context="chem_v2", source_lang="eng", target_lang="tam", pack="all")
    assert n_all >= 40

    # Import from another book of SAME tenant + language pair only
    ts.upsert_term(tenant_id="ten_2", book_context="other_tenant", source_lang="eng", target_lang="hin", source_term="SecretTerm", approved_translation="गुप्त")
    ts.upsert_term(tenant_id="ten_1", book_context="chem_v1", source_lang="eng", target_lang="hin", source_term="Alkane", approved_translation="मेरा ऐल्केन")
    n_imp = ts.import_tenant_language_terms(tenant_id="ten_1", book_context="chem_v3", source_lang="eng", target_lang="hin")
    assert n_imp >= 40
    gloss_v3 = ts.export_approved_glossary(tenant_id="ten_1", book_context="chem_v3", source_lang="eng", target_lang="hin")
    assert "SecretTerm" not in gloss_v3
    assert gloss_v3["Catalyst"] == "मेरा उत्प्रेरक"

    # Tamil book must NOT import Hindi terms
    assert ts.import_tenant_language_terms(tenant_id="ten_1", book_context="tam_new", source_lang="eng", target_lang="tam") >= 40
    tam_g = ts.export_approved_glossary(tenant_id="ten_1", book_context="tam_new", source_lang="eng", target_lang="tam")
    assert "Catalyst" not in tam_g or tam_g["Catalyst"] != "मेरा उत्प्रेरक"

    # learn_approved_suggestion accepts short EN->HI, skips HI->HI and overly long phrases
    assert ts.learn_approved_suggestion(
        tenant_id="ten_1",
        book_context="chem_v3",
        source_lang="eng",
        target_lang="hin",
        original_phrase="Boiling Point",
        suggested_phrase="क्वथनांक",
    ) is True
    # Does not overwrite existing term
    assert ts.learn_approved_suggestion(
        tenant_id="ten_1",
        book_context="chem_v3",
        source_lang="eng",
        target_lang="hin",
        original_phrase="Catalyst",
        suggested_phrase="गलत",
    ) is False
    # Rejects Hindi->Hindi tweak when source_lang is eng
    assert ts.learn_approved_suggestion(
        tenant_id="ten_1",
        book_context="chem_v3",
        source_lang="eng",
        target_lang="hin",
        original_phrase="बहुत अच्छा",
        suggested_phrase="उत्कृष्ट",
    ) is False
    # Rejects overly long phrase (>6 words)
    assert ts.learn_approved_suggestion(
        tenant_id="ten_1",
        book_context="chem_v3",
        source_lang="eng",
        target_lang="hin",
        original_phrase="one two three four five six seven",
        suggested_phrase="एक दो तीन चार पाँच छह सात",
    ) is False
