"""
tests/test_phase3_translation_reliability.py
--------------------------------------------
Synthetic multilingual translation reliability, language-gating, domain-profile isolation,
glossary integrity, IndicTrans2 routing, post-editor security, and long-document recovery
test suite for Phase 3.

100% offline: zero paid API calls, zero model downloads, zero customer PDFs.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _SyntheticMultilingualTranslator:
    """
    Deterministic offline mock translator supporting multiple target scripts so we can
    verify pipeline gating, domain isolation, glossary masking, and recovery accurately.
    """

    def __init__(self, responses: Optional[Dict[Tuple[str, str], str]] = None):
        self.responses = responses or {}
        self.calls: List[Tuple[str, str, str]] = []

    def get_name(self) -> str:
        return "SyntheticMultilingualTranslator"

    def is_available(self) -> bool:
        return True

    def is_pair_supported(self, source: str, target: str) -> bool:
        from translation.indictrans2_mapping import get_model_direction
        return get_model_direction(source, target) is not None

    def get_installation_instructions(self, pair=None) -> str:
        return ""

    def _produce(self, text: str, source: str, target: str) -> str:
        from translation.indictrans2_mapping import normalize_language_code
        src = normalize_language_code(source)
        tgt = normalize_language_code(target)
        self.calls.append((src, tgt, text))

        if (src, tgt) in self.responses:
            tmpl = self.responses[(src, tgt)]
            return tmpl.format(text=text) if "{text}" in tmpl else tmpl

        if tgt == "hin":
            return f"यह अनुवादित हिंदी वाक्य है: {text}"
        if tgt == "eng":
            return "This is a clear English sentence translated from Indian language text."
        if tgt == "tam":
            return "இது தமிழில் மொழிபெயர்க்கப்பட்ட தெளிவான வாக்கியம் ஆகும்."
        if tgt == "tel":
            return "ఇది తెలుగులోకి అనువదించబడిన స్పష్టమైన వాక్యం."
        if tgt == "mal":
            return "ഇത് മലയാളത്തിലേക്ക് വിവർത്തനം ചെയ്ത വ്യക്തമായ വാക്യമാണ്."
        if tgt == "mar":
            return "हे मराठीमध्ये अनुवादित केलेले स्पष्ट वाक्य आहे."
        return f"[{tgt}] {text}"

    def translate(self, text: str, source: str, target: str):
        from translation.base_translator import TranslationOutput
        return TranslationOutput(
            translated_text=self._produce(text, source, target),
            source_language=source,
            target_language=target,
            was_pivoted=False,
        )

    def translate_batch(self, texts: List[str], source: str, target: str, **kwargs):
        return [self.translate(t, source=source, target=target) for t in texts]


def _make_multipage_pdf(path: Path, page_texts: List[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for txt in page_texts:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 220), txt, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def _run_qthread(worker, app, timeout_ms: int = 15000):
    worker.start()
    assert worker.wait(timeout_ms)
    app.processEvents()


# =========================================================================
# 1. Language-Specific Rule Gating (English, Hindi, Tamil, Telugu, Malayalam)
# =========================================================================

def test_01_language_code_normalization_and_hindi_rule_gating():
    from translation.hindi_rules import apply_pre_editor_hindi_rules
    from translation.indic_text_processor import normalize_visarga_colon
    from translation.indictrans2_mapping import normalize_language_code
    from translation.quality_checker import check_hindi_quality, check_translation_quality

    # Consistent normalization across ISO-639-1, ISO-639-2/3, and Flores-200
    assert normalize_language_code("en") == "eng"
    assert normalize_language_code("eng_Latn") == "eng"
    assert normalize_language_code("hi") == "hin"
    assert normalize_language_code("HIN") == "hin"
    assert normalize_language_code("hin_Deva") == "hin"
    assert normalize_language_code("ml") == "mal"
    assert normalize_language_code("ta") == "tam"
    assert normalize_language_code("te") == "tel"
    assert normalize_language_code("ory") == "ori"
    assert normalize_language_code("ory_Orya") == "ori"

    # Hindi rules MUST NOT touch non-Hindi target outputs
    english_out = "The front office manager greets the guest: मेहमान"
    assert apply_pre_editor_hindi_rules("Front office", english_out, target_lang="eng", domain_profile="hospitality") == english_out
    assert apply_pre_editor_hindi_rules("Front office", english_out, target_lang="tam", domain_profile="hospitality") == english_out
    assert apply_pre_editor_hindi_rules("Front office", english_out, target_lang="tel", domain_profile="hospitality") == english_out
    assert normalize_visarga_colon("Title:", "தலைப்புः", target_lang="tam") == "தலைப்புः"

    # check_hindi_quality MUST NOT run Devanagari/Hindi checks for English, Tamil, or Telugu
    for non_hi in ("eng", "en", "tam", "tel", "mal"):
        rep = check_hindi_quality(
            "Front office occupancy yield",
            "This is pure English Latin text without any Devanagari.",
            target_lang=non_hi,
            auto_log_flags=False,
        )
        assert rep.is_valid is True
        assert rep.issues == []

    # check_translation_quality accepts valid English Latin output for hin -> eng
    eng_rep = check_translation_quality(
        "यह एक सरल हिंदी वाक्य है।",
        "This is a simple English sentence translated from Hindi.",
        source_lang="hin",
        target_lang="eng",
        auto_log_flags=False,
    )
    assert eng_rep.is_valid is True
    assert eng_rep.issues == []


def test_02_hindi_to_english_not_rejected_by_latin_script_checks():
    from translation.quality_checker import evaluate_translation_sanity
    from translation.translation_pipeline import translate_page, translate_units_batch

    translator = _SyntheticMultilingualTranslator({
        ("hin", "eng"): "This __TERM_0__ shows the shortest walking route clearly.",
    })

    # Units path: Hindi -> English must NOT trigger is_mostly_latin retry or Hindi rules
    units = [{
        "unit_id": "p1_u1",
        "page": 1,
        "block_type": "paragraph",
        "english_text": "रास्ता बताने वाला ऐप सबसे छोटा मार्ग दिखाता है।",
        "is_translatable": True,
    }]
    out_units = translate_units_batch(
        units,
        page_number=1,
        translator=translator,
        source_lang="hi",
        target_lang="en",
        domain_profile="general",
    )
    assert len(translator.calls) == 1  # No spurious Latin retry!
    assert "navigation app" in out_units[0]["translated_text"].lower()
    assert out_units[0]["translated_text"] == out_units[0]["hindi_text"]

    # Page path with side_box: must NOT inject Hindi sidebox label ("नोट") for English target
    page_res = translate_page(
        {
            "page_number": 1,
            "text": "रास्ता बताने वाला ऐप बहुत उपयोगी है।",
            "blocks": [
                {"block_type": "side_box", "label": "Note", "text": "रास्ता बताने वाला ऐप बहुत उपयोगी है।", "is_translatable": True}
            ],
        },
        source_lang="hin",
        target_lang="eng",
        translator=translator,
        domain_profile="general",
    )
    assert page_res["quality_report"].is_valid is True
    assert page_res["sanity_report"].status == "Passed"
    assert "नोट" not in page_res["translated_text"]
    assert "[Note]:" in page_res["translated_text"]

    # Sanity check flags untranslated Devanagari remaining in hin -> eng output
    bad_sanity = evaluate_translation_sanity(
        "यह एक सरल हिंदी वाक्य है।",
        "यह एक सरल हिंदी वाक्य है।",
        source_lang="hin",
        target_lang="eng",
    )
    assert bad_sanity.status == "Warning"
    assert bad_sanity.untranslated_script_ratio > 0.8


def test_03_multilingual_indian_targets_tamil_telugu_malayalam_to_hindi():
    from translation.translation_pipeline import translate_page

    # 1. English -> Tamil (tam)
    tam_tr = _SyntheticMultilingualTranslator()
    tam_res = translate_page(
        {
            "page_number": 1,
            "text": "Solar energy powers rural schools cleanly.",
            "blocks": [
                {"block_type": "side_box", "label": "Important", "text": "Solar energy powers rural schools cleanly.", "is_translatable": True}
            ],
        },
        source_lang="eng",
        target_lang="tam",
        translator=tam_tr,
        domain_profile="general",
    )
    assert tam_res["quality_report"].is_valid is True
    assert tam_res["sanity_report"].status == "Passed"
    assert "महत्वपूर्ण" not in tam_res["translated_text"]
    assert "தமிழில்" in tam_res["translated_text"]

    # 2. English -> Telugu (tel)
    tel_tr = _SyntheticMultilingualTranslator()
    tel_res = translate_page(
        {
            "page_number": 1,
            "text": "Clean drinking water improves community health.",
            "blocks": [
                {"block_type": "paragraph", "text": "Clean drinking water improves community health.", "is_translatable": True}
            ],
        },
        source_lang="en",
        target_lang="te",
        translator=tel_tr,
        domain_profile="general",
    )
    assert tel_res["source_language"] == "eng"
    assert tel_res["target_language"] == "tel"
    assert tel_res["quality_report"].is_valid is True
    assert tel_res["sanity_report"].status == "Passed"
    assert "తెలుగులోకి" in tel_res["translated_text"]

    # 3. Malayalam -> Hindi (mal -> hin) with glossaries/mal.json glossary preservation
    mal_tr = _SyntheticMultilingualTranslator({
        ("mal", "hin"): "[T1] विभाग होटल में बहुत महत्वपूर्ण है।",
    })
    mal_res = translate_page(
        {
            "page_number": 1,
            "text": "ഫ്രണ്ട് ഓഫീസ് വകുപ്പ് വളരെ പ്രധാനമാണ്.",
        },
        source_lang="mal",
        target_lang="hin",
        translator=mal_tr,
        domain_profile="general",
    )
    assert "फ्रंट ऑफिस" in mal_res["translated_text"]
    assert mal_res["quality_report"].is_valid is True


# =========================================================================
# 2. Domain Profile Isolation (General vs Hospitality)
# =========================================================================

def test_04_domain_profile_isolation_general_vs_hospitality():
    from translation.domain_profiles import normalize_domain_profile
    from translation.hindi_rules import apply_pre_editor_hindi_rules
    from translation.quality_checker import check_hindi_quality
    from translation.translation_pipeline import translate_units_batch

    with pytest.raises(ValueError, match="Invalid domain_profile"):
        normalize_domain_profile("unknown_domain")

    # General biology/agriculture Hindi text with words that hospitality flags ('कबूतर', 'उपज', 'मेहमान')
    gen_src = "The pigeon nests near the farm yield and guests visit the village."
    gen_hi = "कबूतर खेत की उपज के पास घोंसला बनाता है और मेहमान गाँव आते हैं।"

    # General profile MUST NOT rewrite 'मेहमान' or flag 'कबूतर'/'उपज' as hospitality errors
    gen_after_rules = apply_pre_editor_hindi_rules(gen_src, gen_hi, target_lang="hin", domain_profile="general")
    assert "मेहमान" in gen_after_rules
    gen_report = check_hindi_quality(gen_src, gen_hi, target_lang="hin", domain_profile="general", auto_log_flags=False)
    assert gen_report.is_valid is True
    assert gen_report.forbidden_terms_found == []

    # General profile MUST NOT inject hotel-specific acronym expansions like OTA/FIT
    tr_gen = _SyntheticMultilingualTranslator({("eng", "hin"): "{text} सामान्य अध्ययन का भाग है।"})
    gen_units = translate_units_batch(
        [{"unit_id": "u1", "page": 1, "block_type": "paragraph", "english_text": "The FIT study measures OTA outcomes.", "is_translatable": True}],
        page_number=1,
        translator=tr_gen,
        source_lang="eng",
        target_lang="hin",
        domain_profile="general",
    )
    assert "ऑनलाइन ट्रैवल एजेंट" not in gen_units[0]["translated_text"]
    assert "फ्री इंडिपेंडेंट ट्रैवलर" not in gen_units[0]["translated_text"]

    # Hospitality profile MUST apply hotel glossary, acronym expansions, and forbidden-term detection
    tr_hosp = _SyntheticMultilingualTranslator({("eng", "hin"): "{text} होटल की प्रमुख प्रबंधन प्रणाली है।"})
    hosp_units = translate_units_batch(
        [{"unit_id": "u1", "page": 1, "block_type": "paragraph", "english_text": "Front Office uses OTA daily.", "is_translatable": True}],
        page_number=1,
        translator=tr_hosp,
        source_lang="eng",
        target_lang="hin",
        domain_profile="hospitality",
    )
    assert "फ्रंट ऑफिस" in hosp_units[0]["translated_text"]
    assert "OTA (ऑनलाइन ट्रैवल एजेंट)" in hosp_units[0]["translated_text"]

    hosp_report = check_hindi_quality(
        "Front Office yield and pigeon hole",
        "सामने का कार्यालय उपज और कबूतर का उपयोग करता है।",
        target_lang="hin",
        domain_profile="hospitality",
        auto_log_flags=False,
    )
    assert hosp_report.is_valid is False
    assert len(hosp_report.forbidden_terms_found) >= 3


# =========================================================================
# 3. Glossary Reliability & Target-Language Isolation
# =========================================================================

def test_05_glossary_reliability_schema_and_no_cross_language_leakage():
    from translation.consistency_memory import ConsistencyMemory
    from translation.indic_text_processor import GlossaryManager

    gm_general = GlossaryManager(domain_profile="general")
    gm_hosp = GlossaryManager(domain_profile="hospitality")

    # Audit all repository glossaries (zero conflicts, zero invalid entries)
    audit = gm_hosp.audit_glossaries()
    assert audit["total_conflicts"] == 0
    assert "glossaries/mal.json" in audit["files"]
    assert "glossaries/hin.json" in audit["files"]
    assert "translation/glossaries/hospitality_en_hi.json" in audit["files"]
    assert audit["files"]["glossaries/mal.json"]["entry_count"] == 37
    assert audit["files"]["glossaries/mal.json"]["invalid_entries"] == 0
    assert audit["files"]["glossaries/hin.json"]["entry_count"] == 9
    assert audit["files"]["glossaries/hin.json"]["invalid_entries"] == 0
    assert audit["files"]["translation/glossaries/hospitality_en_hi.json"]["entry_count"] == 192
    assert audit["files"]["translation/glossaries/hospitality_en_hi.json"]["invalid_entries"] == 0

    # Malayalam -> Hindi glossary loads cleanly
    mal_hi = gm_general.get_glossary("mal", "hin")
    assert mal_hi["ഫ്രണ്ട് ഓഫീസ്"] == "फ्रंट ऑफिस"
    assert mal_hi["നൈറ്റ് ഓഡിറ്റ്"] == "नाइट ऑडिट"
    assert mal_hi["യാത്രയയപ്പ്"] == "विदाई"

    # NO target-language leakage!
    assert gm_general.get_glossary("mal", "tam") == {}
    assert gm_general.get_glossary("mal", "eng") == {}
    assert gm_general.get_glossary("hin", "tam") == {}
    assert gm_hosp.get_glossary("eng", "tam") == {}
    assert gm_hosp.get_glossary("eng", "mal") == {}

    # NO hospitality leakage into general eng -> hin profile (even on same GlossaryManager instance!)
    assert "Front Office" in gm_hosp.get_glossary("eng", "hin", domain_profile="hospitality")
    assert "Front Office" not in gm_hosp.get_glossary("eng", "hin", domain_profile="general")
    assert "Front Office" not in gm_general.get_glossary("eng", "hin")

    # ConsistencyMemory respects language & domain profile and bounds memory
    cm_gen = ConsistencyMemory(glossary_manager=gm_general, source_lang="eng", target_lang="hin", domain_profile="general")
    assert cm_gen.enforce_consistency("Front office", "सामने का कार्यालय") == "सामने का कार्यालय"

    cm_hosp = ConsistencyMemory(glossary_manager=gm_hosp, source_lang="eng", target_lang="hin", domain_profile="hospitality")
    assert cm_hosp.enforce_consistency("Front office", "सामने का कार्यालय") == "फ्रंट ऑफिस"

    cm_bounded = ConsistencyMemory(glossary_manager=None, source_lang="eng", target_lang="hin", max_terms=100)
    for i in range(150):
        cm_bounded.register_term(f"term_{i}", f"शब्द_{i}")
    assert len(cm_bounded.get_all_terms()) == 100


# =========================================================================
# 4. IndicTrans2 Language Routing & Local Availability Verification
# =========================================================================

def test_06_indictrans2_routing_all_supported_directions_and_errors(tmp_path):
    from config.languages import SUPPORTED_LANGUAGES
    from translation.base_translator import LanguagePairNotSupportedError
    from translation.indictrans2_mapping import (
        INDIC_APP_LANGS,
        app_code_to_indictrans,
        get_model_direction,
    )
    from translation.indictrans2_translator import IndicTrans2Translator
    from translation.router import resolve_translation_route

    # Every language in config/languages.py maps cleanly to Flores-200
    assert set(SUPPORTED_LANGUAGES.keys()) == ({"eng"} | INDIC_APP_LANGS)
    for code in SUPPORTED_LANGUAGES:
        assert app_code_to_indictrans(code) is not None

    # Verify all 156 directed pairs map to exact model direction
    en_indic_count = 0
    indic_en_count = 0
    indic_indic_count = 0
    for src in SUPPORTED_LANGUAGES:
        for tgt in SUPPORTED_LANGUAGES:
            d = get_model_direction(src, tgt)
            if src == tgt:
                assert d == "same_language"
            elif src == "eng":
                assert d == "en-indic"
                en_indic_count += 1
            elif tgt == "eng":
                assert d == "indic-en"
                indic_en_count += 1
            else:
                assert d == "indic-indic"
                indic_indic_count += 1

    assert en_indic_count == 12
    assert indic_en_count == 12
    assert indic_indic_count == 132

    # Verify local model availability on this host (read-only, zero downloads)
    local_indic = IndicTrans2Translator()
    installed = local_indic.get_installed_directions()
    assert set(installed) == {"en-indic", "indic-en", "indic-indic"}

    # Normalized aliases route directly
    route_en_hi = resolve_translation_route("en", "hi", indictrans2_instance=local_indic)
    assert route_en_hi["status"] == "ready_indictrans2"
    assert route_en_hi["can_translate"] is True
    assert route_en_hi["source_code"] == "eng" and route_en_hi["target_code"] == "hin"

    route_same = resolve_translation_route("hi", "hin_Deva", indictrans2_instance=local_indic)
    assert route_same["status"] == "same_language"
    assert route_same["can_translate"] is True

    # Missing model directory behavior
    empty_indic = IndicTrans2Translator(models_root=tmp_path / "empty_models")
    missing_route = resolve_translation_route("eng", "hin", indictrans2_instance=empty_indic)
    assert missing_route["status"] == "model_missing"
    assert missing_route["can_translate"] is False
    with pytest.raises(LanguagePairNotSupportedError):
        empty_indic.translate("Hello", "eng", "hin")

    # Unsupported language pair behavior
    unsup_route = resolve_translation_route("eng", "fra", indictrans2_instance=local_indic)
    assert unsup_route["status"] == "language_not_supported"
    assert unsup_route["can_translate"] is False
    with pytest.raises(LanguagePairNotSupportedError):
        local_indic.translate("Hello", "eng", "fra")


# =========================================================================
# 5. Server and Desktop Post-Editing Safety
# =========================================================================

def test_07_post_editor_desktop_vs_server_mode_and_domain_prompts(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from services.ai_provider import (
        AIProviderError,
        GenericOpenAICompatibleProvider,
        LocalServerProvider,
        MockAIProvider,
    )
    from services.post_editor import (
        EXACT_SYSTEM_INSTRUCTION,
        GENERAL_SYSTEM_INSTRUCTION,
        HindiPostEditor,
    )
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantIsolationError, TenantJobContext
    from translation.translation_pipeline import TranslationWorkerThread

    app = QApplication.instance() or QApplication([])

    # Desktop mode: preserves local Ollama default and domain prompt separation
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    desk_hosp = HindiPostEditor(domain_profile="hospitality")
    assert isinstance(desk_hosp.provider, LocalServerProvider)
    assert desk_hosp._get_system_instructions()[0] == EXACT_SYSTEM_INSTRUCTION

    desk_gen = HindiPostEditor(domain_profile="general")
    assert desk_gen._get_system_instructions()[0] == GENERAL_SYSTEM_INSTRUCTION
    assert "hotel management" not in GENERAL_SYSTEM_INSTRUCTION.lower()
    # General editorial rules must NOT rewrite 'मेहमान' -> 'अतिथि'
    assert "मेहमान" in desk_gen.apply_editorial_rules("A guest came.", "एक मेहमान आया।")

    # Server mode: NEVER auto-creates localhost Ollama
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    srv_disabled = HindiPostEditor(enabled=False, domain_profile="general")
    assert srv_disabled.provider is None

    with pytest.raises(AIProviderError, match="automatic local Ollama is disabled"):
        HindiPostEditor(enabled=True, domain_profile="general")

    # Server mode rejects explicit LocalServerProvider (Ollama), fake local provider, and customer-supplied URLs
    with pytest.raises(AIProviderError, match="server mode"):
        HindiPostEditor(
            provider=LocalServerProvider("http://localhost:11434/v1", "qwen2.5:3b-instruct"),
            enabled=True,
        )

    class _FakeLocalProvider:
        is_local = True
        base_url = "http://localhost:11434/v1"
        model_name = "qwen2.5:3b-instruct"

    with pytest.raises(AIProviderError, match="blocked in server mode"):
        HindiPostEditor(provider=_FakeLocalProvider(), enabled=True)

    with pytest.raises(AIProviderError, match="not permitted in server mode"):
        HindiPostEditor(
            provider=GenericOpenAICompatibleProvider(
                api_key="sk-test",
                model_name="m",
                base_url="https://api.openai.com/v1",
            ),
            enabled=True,
        )

    # Server mode allows MockAIProvider / admin-approved providers and records metadata-only audit
    srv_mock = HindiPostEditor(provider=MockAIProvider(), enabled=True, domain_profile="general", max_audit_entries=10)
    out_txt, _, _ = srv_mock.post_edit_block(
        "The solar panel generates electricity.",
        "सौर पैनल बिजली उत्पन्न करता है।",
        page_number=1,
    )
    assert "सौर पैनल" in out_txt
    assert len(srv_mock.audit_log) == 1
    assert "source" not in srv_mock.audit_log[0]  # Zero raw text retained in server audit_log
    assert "source_chars" in srv_mock.audit_log[0]

    # Security exceptions MUST NOT be silently swallowed inside post_edit_block
    from services.ai_provider import OpenAIProvider

    sec_provider = OpenAIProvider(api_key="sk-test", model_name="gpt-4o-mini")

    def _raise_tenant_breach(endpoint, payload, headers):
        raise TenantIsolationError("Simulated tenant isolation breach")

    monkeypatch.setattr(sec_provider, "_execute_http_request", _raise_tenant_breach)

    srv_sec = HindiPostEditor(
        provider=sec_provider,
        enabled=True,
        domain_profile="general",
    )
    with pytest.raises(TenantIsolationError, match="Simulated tenant isolation breach"):
        srv_sec.post_edit_block("Test source.", "परीक्षण स्रोत।")

    # TranslationWorkerThread in server mode does NOT attempt localhost Ollama
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_pe", job_id="job_pe")
    called_local_provider = []
    monkeypatch.setattr(
        "services.ai_provider.LocalServerProvider.__init__",
        lambda *a, **kw: called_local_provider.append((a, kw)),
    )
    done = []
    errs = []
    w = TranslationWorkerThread(
        pages=[{"page_number": 1, "text": "Water boils at 100 degrees."}],
        source_lang="eng",
        target_lang="hin",
        translator=_SyntheticMultilingualTranslator(),
        tenant_context=ctx,
        storage_manager=sm,
    )
    w.translation_finished.connect(lambda r: done.append(r))
    w.translation_error.connect(lambda m, _: errs.append(m))
    _run_qthread(w, app)
    assert errs == []
    assert len(done) == 1
    assert called_local_provider == []


# =========================================================================
# 6. Long-Document Reliability & Interrupted-Job Recovery
# =========================================================================

def test_08_interrupted_job_recovery_target_lang_isolation_and_batched_units(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    import services.cache_manager as cache_mgr
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext
    from translation.translation_pipeline import (
        TranslationWorkerThread,
        get_translation_recovery_path,
        run_translation_pipeline_sync,
        save_translation_recovery,
    )

    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_long", job_id="job_long_1")

    # 8a. Target-language-specific recovery paths do NOT collide
    rec_hin = get_translation_recovery_path("book_300p", target_lang="hin", context=ctx, storage_manager=sm)
    rec_tam = get_translation_recovery_path("book_300p", target_lang="tam", context=ctx, storage_manager=sm)
    assert rec_hin != rec_tam
    assert "_hin_" in rec_hin.name
    assert "_tam_" in rec_tam.name

    # 8b. Simulate interrupted 6-page job where pages 1-3 completed before crash
    save_translation_recovery(rec_hin, {
        "doc_id": "book_300p",
        "source_lang": "eng",
        "target_lang": "hin",
        "tenant_id": ctx.tenant_id,
        "job_id": ctx.job_id,
        "total_pages": 6,
        "completed": 3,
        "pages": [
            {"page_number": 1, "translated_text": "पृष्ठ 1 पूर्व-अनुवादित।"},
            {"page_number": 2, "translated_text": "पृष्ठ 2 पूर्व-अनुवादित।"},
            {"page_number": 3, "translated_text": "पृष्ठ 3 पूर्व-अनुवादित।"},
            # Intentional duplicate page 2 in recovery file must NOT duplicate output!
            {"page_number": 2, "translated_text": "पृष्ठ 2 पूर्व-अनुवादित।"},
        ],
    })

    page_labels = ["one", "two", "three", "four", "five", "six"]
    pages_6 = [
        {"page_number": i, "text": f"Synthetic sentence on page {page_labels[i - 1]}."}
        for i in range(1, 7)
    ]
    # Also add an accidental duplicate page 3 in input to verify deduplication
    pages_with_dup = pages_6 + [{"page_number": 3, "text": "Duplicate page three."}]

    tr_resume = _SyntheticMultilingualTranslator()
    res = run_translation_pipeline_sync(
        pages_with_dup,
        source_lang="eng",
        target_lang="hin",
        translator=tr_resume,
        doc_id="book_300p",
        tenant_context=ctx,
        storage_manager=sm,
    )
    assert res["success"] is True
    assert res["resumed_pages"] == 3
    assert res["page_count"] == 6
    assert [p["page_number"] for p in res["translated_pages"]] == [1, 2, 3, 4, 5, 6]
    # Translator was ONLY invoked for pages 4, 5, 6 (NOT re-translating pages 1-3!)
    assert len(tr_resume.calls) == 3
    assert res["translated_pages"][0]["translated_text"] == "पृष्ठ 1 पूर्व-अनुवादित।"
    # Recovery file cleaned up after completion
    assert not rec_hin.exists()

    # 8c. Batched units.json saves: 7-page PDF does NOT rewrite units.json 7 times per page!
    ctx_batch = TenantJobContext.from_verified_auth("tenant_long", job_id="job_batch_units")
    pdf_7p = _make_multipage_pdf(
        sm.allocate_upload_path("seven_pages.pdf", context=ctx_batch),
        [f"Clean body sentence number {i} for batch checkpoint test." for i in range(1, 8)],
    )
    save_calls = []
    orig_save_units = cache_mgr.save_document_units

    def counting_save_units(*args, **kwargs):
        save_calls.append(1)
        return orig_save_units(*args, **kwargs)

    monkeypatch.setattr(cache_mgr, "save_document_units", counting_save_units)

    done = []
    errs = []
    worker = TranslationWorkerThread(
        pages=[{"page_number": i, "text": f"Clean body sentence number {i}."} for i in range(1, 8)],
        source_lang="eng",
        target_lang="hin",
        translator=_SyntheticMultilingualTranslator(),
        doc_id="seven_pages",
        pdf_path=str(pdf_7p),
        tenant_context=ctx_batch,
        storage_manager=sm,
    )
    worker.translation_finished.connect(lambda r: done.append(r))
    worker.translation_error.connect(lambda m, _: errs.append(m))
    _run_qthread(worker, app)

    assert errs == []
    assert len(done) == 1
    assert done[0]["page_count"] == 7
    assert [p["page_number"] for p in done[0]["translated_pages"]] == [1, 2, 3, 4, 5, 6, 7]
    # Batched saves: initial build (1) + final flush (1) = 2 writes (NOT 8 per-page rewrites!)
    assert len(save_calls) == 2


# =========================================================================
# 7. Phase 3.2 Fix 2 — Strict Recovery Tenant and Job Ownership Validation
# =========================================================================

def test_09_recovery_checkpoint_strict_tenant_and_job_validation(monkeypatch, tmp_path):
    from services.storage_manager import StorageManager
    from services.tenant_context import (
        CrossTenantAccessError,
        MissingTenantContextError,
        TenantJobContext,
    )
    from translation.translation_pipeline import (
        get_translation_recovery_path,
        load_translation_recovery,
        save_translation_recovery,
    )

    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_alpha", job_id="job_001")
    ctx_no_job = TenantJobContext.from_verified_auth("tenant_alpha", job_id=None)

    base_pages = [{"page_number": 1, "translated_text": "यह परीक्षण अनुवाद है।"}]

    # ---- Server Mode: strict ownership enforcement ----
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    rec_path = get_translation_recovery_path("doc_strict", target_lang="hin", context=ctx, storage_manager=sm)

    # 1. Correct tenant_id and job_id -> accepted
    save_translation_recovery(rec_path, {
        "doc_id": "doc_strict",
        "source_lang": "eng",
        "target_lang": "hin",
        "tenant_id": "tenant_alpha",
        "job_id": "job_001",
        "pages": base_pages,
    })
    loaded = load_translation_recovery(
        rec_path,
        expected_source_lang="eng",
        expected_target_lang="hin",
        context=ctx,
    )
    assert list(loaded.keys()) == [1]
    assert loaded[1]["translated_text"] == "यह परीक्षण अनुवाद है।"

    # Source/target language validation still works
    assert load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="tam", context=ctx) == {}
    assert load_translation_recovery(rec_path, expected_source_lang="mal", expected_target_lang="hin", context=ctx) == {}

    # Missing context in server mode fails closed
    with pytest.raises(MissingTenantContextError):
        load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="hin", context=None)

    # 2. Missing tenant_id -> rejected
    save_translation_recovery(rec_path, {
        "doc_id": "doc_strict",
        "source_lang": "eng",
        "target_lang": "hin",
        "job_id": "job_001",
        "pages": base_pages,
    })
    with pytest.raises(CrossTenantAccessError):
        load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx)

    # 3. Empty tenant_id -> rejected
    save_translation_recovery(rec_path, {
        "doc_id": "doc_strict",
        "source_lang": "eng",
        "target_lang": "hin",
        "tenant_id": "",
        "job_id": "job_001",
        "pages": base_pages,
    })
    with pytest.raises(CrossTenantAccessError):
        load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx)

    # 4. Malformed tenant_id -> rejected
    for bad_tenant in (123, ["tenant_alpha"], {"id": "tenant_alpha"}, "   "):
        save_translation_recovery(rec_path, {
            "doc_id": "doc_strict",
            "source_lang": "eng",
            "target_lang": "hin",
            "tenant_id": bad_tenant,
            "job_id": "job_001",
            "pages": base_pages,
        })
        with pytest.raises(CrossTenantAccessError):
            load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx)

    # 5. Mismatched tenant_id -> rejected
    save_translation_recovery(rec_path, {
        "doc_id": "doc_strict",
        "source_lang": "eng",
        "target_lang": "hin",
        "tenant_id": "tenant_beta",
        "job_id": "job_001",
        "pages": base_pages,
    })
    with pytest.raises(CrossTenantAccessError):
        load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx)

    # 6. Missing job_id when context.job_id is bound -> rejected
    save_translation_recovery(rec_path, {
        "doc_id": "doc_strict",
        "source_lang": "eng",
        "target_lang": "hin",
        "tenant_id": "tenant_alpha",
        "pages": base_pages,
    })
    with pytest.raises(CrossTenantAccessError):
        load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx)

    # 6b. Empty / malformed job_id when context.job_id is bound -> rejected
    for bad_job in ("", 999, ["job_001"]):
        save_translation_recovery(rec_path, {
            "doc_id": "doc_strict",
            "source_lang": "eng",
            "target_lang": "hin",
            "tenant_id": "tenant_alpha",
            "job_id": bad_job,
            "pages": base_pages,
        })
        with pytest.raises(CrossTenantAccessError):
            load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx)

    # 7. Mismatched job_id -> rejected
    save_translation_recovery(rec_path, {
        "doc_id": "doc_strict",
        "source_lang": "eng",
        "target_lang": "hin",
        "tenant_id": "tenant_alpha",
        "job_id": "job_999",
        "pages": base_pages,
    })
    with pytest.raises(CrossTenantAccessError):
        load_translation_recovery(rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx)

    # Tenant-scoped context without job_id accepts matching tenant_id without job_id,
    # but still rejects malformed job_id
    save_translation_recovery(rec_path, {
        "doc_id": "doc_strict",
        "source_lang": "eng",
        "target_lang": "hin",
        "tenant_id": "tenant_alpha",
        "pages": base_pages,
    })
    loaded_no_job = load_translation_recovery(
        rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx_no_job
    )
    assert list(loaded_no_job.keys()) == [1]

    save_translation_recovery(rec_path, {
        "doc_id": "doc_strict",
        "source_lang": "eng",
        "target_lang": "hin",
        "tenant_id": "tenant_alpha",
        "job_id": 42,
        "pages": base_pages,
    })
    with pytest.raises(CrossTenantAccessError):
        load_translation_recovery(
            rec_path, expected_source_lang="eng", expected_target_lang="hin", context=ctx_no_job
        )

    # ---- Desktop Mode: valid legacy recovery without tenant_id/job_id remains compatible ----
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    legacy_path = tmp_path / ".recovery_trans_legacy_hin.json"
    save_translation_recovery(legacy_path, {
        "doc_id": "legacy_doc",
        "source_lang": "eng",
        "target_lang": "hin",
        "pages": base_pages,
    })
    loaded_desktop = load_translation_recovery(
        legacy_path,
        expected_source_lang="eng",
        expected_target_lang="hin",
        context=None,
    )
    assert list(loaded_desktop.keys()) == [1]
    assert loaded_desktop[1]["translated_text"] == "यह परीक्षण अनुवाद है।"
