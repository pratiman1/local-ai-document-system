"""
tests/test_post_editor.py
-------------------------
Unit tests for Step 4 Local LLM Post-Editor:
1. Exact prompt instruction format
2. Glossary term preservation & rejection when terms are dropped
3. Length guard: rejection outside 70% to 140%
4. English prose guard: rejection when excessive Latin characters are detected
5. Offline-by-default safety: local Ollama endpoint, zero cloud calls
"""

import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from services.post_editor import HindiPostEditor, EXACT_SYSTEM_INSTRUCTION
from services.ai_provider import MockAIProvider, LocalServerProvider
from translation.indic_text_processor import GlossaryManager


def test_system_prompt_exact_match():
    expected = (
        "You are a professional Hindi editor for a hotel management textbook. "
        "You get the English source and a machine-translated Hindi draft. "
        "Fix grammar, sentence flow, postpositions, agreement, and nukta usage. "
        "Do not change any term from the supplied glossary. "
        "Use आगंतुक for visitor and अतिथि for guest. "
        "Keep sentences short and natural, as in a Hindi textbook, and avoid heavy Sanskritized words where a common word exists. "
        "Do not add or remove information. Do not summarize. "
        "Return only the corrected Hindi paragraph."
    )
    assert EXACT_SYSTEM_INSTRUCTION == expected


def test_post_editor_offline_default():
    editor = HindiPostEditor()
    assert isinstance(editor.provider, LocalServerProvider)
    assert editor.provider.is_local is True
    assert "localhost" in editor.provider.base_url
    assert editor.provider.model_name == "qwen2.5:3b-instruct"


def test_rejection_when_glossary_term_dropped():
    editor = HindiPostEditor(enabled=True)
    en_source = "The front office department manages the front desk and guest rooms."
    hi_draft = "फ्रंट ऑफिस विभाग फ्रंट डेस्क और अतिथि कक्षों का प्रबंधन करता है।"

    # Simulated LLM output that dropped 'फ्रंट डेस्क' and substituted literal 'सामने की मेज'
    dropped_output = "फ्रंट ऑफिस विभाग सामने की मेज और कमरों का प्रबंधन करता है।"

    class FakeProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": dropped_output}}]}

    editor.provider = FakeProvider()
    final_text, was_edited, reason = editor.post_edit_block(en_source, hi_draft)
    assert was_edited is False
    assert "rejected_dropped_glossary_term" in reason
    assert final_text == hi_draft


def test_rejection_length_guard():
    editor = HindiPostEditor(enabled=True)
    en_source = "Front office is essential for hotel operations and guest satisfaction."
    hi_draft = "फ्रंट ऑफिस होटल के संचालन और अतिथि संतुष्टि के लिए आवश्यक है।"

    # Case A: Too short (< 70%)
    class TooShortProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": "फ्रंट ऑफिस आवश्यक है।"}}]}

    editor.provider = TooShortProvider()
    final_text, was_edited, reason = editor.post_edit_block(en_source, hi_draft)
    assert was_edited is False
    assert "rejected_length_ratio" in reason
    assert final_text == hi_draft

    # Case B: Too long (> 140%)
    class TooLongProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": hi_draft + " यह एक अतिरिक्त विस्तृत स्पष्टीकरण है जो ड्राफ्ट की लंबाई को 140 प्रतिशत से अधिक बढ़ा देता है।"}}]}

    editor.provider = TooLongProvider()
    final_text, was_edited, reason = editor.post_edit_block(en_source, hi_draft)
    assert was_edited is False
    assert "rejected_length_ratio" in reason
    assert final_text == hi_draft


def test_rejection_english_prose_detected():
    editor = HindiPostEditor(enabled=True)
    en_source = "The telephone operator directs calls to rooms."
    hi_draft = "टेलीफ़ोन ऑपरेटर कॉलों को कमरों में भेजता है।"

    class EnglishProseProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": "The telephone operator efficiently connects all guest calls."}}]}

    editor.provider = EnglishProseProvider()
    final_text, was_edited, reason = editor.post_edit_block(en_source, hi_draft)
    assert was_edited is False
    assert "rejected_english_prose" in reason
    assert final_text == hi_draft


def test_acceptance_valid_edit():
    editor = HindiPostEditor(enabled=True)
    en_source = "Front office is the nerve center of the hotel."
    hi_draft = "फ्रंट ऑफिस होटल का तंत्रिका केंद्र है।"
    # 41 chars vs 36 chars = 1.13 ratio (cleanly within 0.70 to 1.40)
    improved_edit = "फ्रंट ऑफिस होटल का प्रमुख तंत्रिका केंद्र है।"

    class GoodProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": improved_edit}}]}

    editor.provider = GoodProvider()
    final_text, was_edited, reason = editor.post_edit_block(en_source, hi_draft)
    assert was_edited is True
    assert reason == "accepted"
    assert final_text == improved_edit


def test_visitor_guest_distinction():
    editor = HindiPostEditor(enabled=False)
    # visitor -> आगंतुक
    t_vis = editor.apply_editorial_rules("A visitor arrives at the desk.", "एक मेहमान डेस्क पर आता है।")
    assert "आगंतुक" in t_vis
    assert "अतिथि" not in t_vis

    # guest -> अतिथि
    t_gst = editor.apply_editorial_rules("The guest is staying in room 201.", "मेहमान कमरा 201 में ठहरा हुआ है।")
    assert "अतिथि" in t_gst
    assert "आगंतुक" not in t_gst


def test_retry_mechanism():
    editor = HindiPostEditor(enabled=True)
    en_source = "Front office is essential for hotel operations."
    hi_draft = "फ्रंट ऑफिस होटल के संचालन के लिए आवश्यक है।"

    call_count = 0
    def fake_execute(endpoint, payload, headers):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First attempt fails length guard
            return {"choices": [{"message": {"content": "अति संक्षिप्त"}}]}
        # Second attempt succeeds
        return {"choices": [{"message": {"content": "फ्रंट ऑफिस होटल के संचालन के लिए अत्यंत आवश्यक है।"}}]}

    class RetryProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        _execute_http_request = staticmethod(fake_execute)

    editor.provider = RetryProvider()
    final_text, was_edited, reason = editor.post_edit_block(en_source, hi_draft)
    assert call_count == 2
    assert was_edited is True
    assert reason == "accepted_after_retry"


def test_chunking_long_block():
    editor = HindiPostEditor(enabled=True)
    # Construct a block > 400 chars with multiple sentences
    en_sents = [
        "First sentence of the front office operation.",
        "Second sentence explains the reservation process.",
        "Third sentence details the bell desk coordination.",
        "Fourth sentence reviews the night audit settlement.",
        "Fifth sentence summarizes the overall front desk duties."
    ]
    hi_sents = [
        "फ्रंट ऑफिस संचालन का पहला वाक्य।",
        "दूसरा वाक्य आरक्षण प्रक्रिया की व्याख्या करता है।",
        "तीसरा वाक्य बेल डेस्क समन्वय का विवरण देता है।",
        "चौथा वाक्य नाइट ऑडिट निपटान की समीक्षा करता है।",
        "पांचवां वाक्य समग्र फ्रंट डेस्क कर्तव्यों का सारांश प्रस्तुत करता है।"
    ]
    en_source = " ".join(en_sents)
    hi_draft = " ".join(hi_sents)
    assert len(hi_draft) > 200  # Verify substantial test text

    class PassThroughProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            # Echo back candidate
            content = payload["messages"][1]["content"]
            draft_part = content.split("Machine-translated Hindi Draft:\n")[-1].split("\n\n")[0].strip()
            return {"choices": [{"message": {"content": draft_part}}]}

    editor.provider = PassThroughProvider()
    final_text, was_edited, reason = editor.post_edit_block(en_source, hi_draft)
    assert was_edited is True
    assert "accepted" in reason


def test_guard_pronoun_dropped_rejected():
    """Reject edit if it drops a pronoun/subject like 'इसे'."""
    editor = HindiPostEditor(enabled=True)
    en = "The operator will link it to the guest's room."
    draft = "ऑपरेटर इसे अतिथि के कमरे से जोड़ देगा।"
    # Edit drops 'इसे'
    bad_edit = "ऑपरेटर अतिथि के कमरे से जोड़ देगा।"

    class DroppedPronounProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": bad_edit}}]}

    editor.provider = DroppedPronounProvider()
    final_text, was_edited, reason = editor.post_edit_block(en, draft)
    assert was_edited is False
    assert "rejected_dropped_pronoun_इसे" in reason
    # Must keep draft
    assert "इसे" in final_text


def test_guard_singular_plural_shift_rejected():
    """Reject edit that shifts singular to plural or reverse ('उसे' <-> 'उन्हें')."""
    editor = HindiPostEditor(enabled=True)
    en = "He is urged to contact the front desk."
    draft = "उसे फ्रंट डेस्क से संपर्क करने का आग्रह किया जाता है।"
    # Edit changes singular 'उसे' to plural 'उन्हें'
    plural_edit = "उन्हें फ्रंट डेस्क से संपर्क करने का आग्रह किया जाता है।"

    class PluralShiftProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": plural_edit}}]}

    editor.provider = PluralShiftProvider()
    final_text, was_edited, reason = editor.post_edit_block(en, draft)
    assert was_edited is False
    assert "rejected_singular_to_plural_shift_उसे_उन्हें" in reason
    assert final_text == draft


def test_guard_hallucinated_words_rejected():
    """Reject edit that introduces ungrounded words like 'वह व्यवसाय'."""
    editor = HindiPostEditor(enabled=True)
    en = "The success of a hotel business depends on its organisation."
    draft = "एक होटल व्यवसाय की सफलता इस बात पर निर्भर करती है कि इसे कैसे संगठित किया जाता है।"
    # Edit adds hallucinated 'वह व्यवसाय'
    hallucinated_edit = "एक होटल व्यवसाय की सफलता इस बात पर निर्भर है कि वह व्यवसाय कैसे संगठित किया जाता है।"

    class HallucinatingProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": hallucinated_edit}}]}

    editor.provider = HallucinatingProvider()
    final_text, was_edited, reason = editor.post_edit_block(en, draft)
    assert was_edited is False
    assert "rejected_bad_form_वह व्यवसाय" in reason
    assert "वह व्यवसाय कैसे" not in final_text


def test_guard_sentence_count_mismatch_rejected():
    """Reject edit whose sentence count changed."""
    editor = HindiPostEditor(enabled=True)
    en = "The phone rings. The operator answers."
    draft = "फ़ोन बजता है। ऑपरेटर उत्तर देता है।"  # 2 sentences
    # Edit merges into 1 sentence
    one_sent_edit = "जब फ़ोन बजता है तो ऑपरेटर उत्तर देता है।"

    class MergedSentProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": one_sent_edit}}]}

    editor.provider = MergedSentProvider()
    final_text, was_edited, reason = editor.post_edit_block(en, draft)
    assert was_edited is False
    assert "rejected_sentence_count_mismatch" in reason
    assert final_text == draft


def test_guard_known_bad_forms_rejected():
    """Reject known bad forms like 'छिपी जाती है'."""
    editor = HindiPostEditor(enabled=True)
    en = "The key card is kept under the door."
    draft = "की कार्ड को दरवाज़े के नीचे रखा जाता है।"
    bad_edit = "की कार्ड को दरवाज़े के नीचे छिपी जाती है।"

    class BadFormProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": bad_edit}}]}

    editor.provider = BadFormProvider()
    final_text, was_edited, reason = editor.post_edit_block(en, draft)
    assert was_edited is False
    assert "rejected_bad_form_छिपी जाती है" in reason
    assert "छिपी जाती है" not in final_text


def test_guard_postpositional_phrase_corrupted_rejected():
    """Reject edit that drops 'रूप' turning 'दृश्य रूप से' into 'दृश्य से'."""
    editor = HindiPostEditor(enabled=True)
    en = "This is visually depicted in an organizational chart."
    draft = "यह एक संगठनात्मक चार्ट में दृश्य रूप से दिखाया गया है।"
    bad_edit = "यह एक संगठनात्मक चार्ट में दृश्य से दिखाया गया है।"

    class CorruptPhraseProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": bad_edit}}]}

    editor.provider = CorruptPhraseProvider()
    final_text, was_edited, reason = editor.post_edit_block(en, draft)
    assert was_edited is False
    assert "rejected_postpositional_phrase_corrupted_दृश्य_से" in reason
    assert final_text == draft


def test_guard_excessive_word_change_rejected():
    """Reject edit with > 15% words changed vs clean draft."""
    editor = HindiPostEditor(enabled=True)
    en = "The hotel organization structure establishes operational duties and communication channels for employees."
    draft = "होटल संगठन संरचना कर्मचारियों के लिए परिचालन कर्तव्यों और संचार माध्यमों को स्थापित करती है।"
    # Draft has 11 words. Changing 3 words is 27% (> 15%)
    rewritten_edit = "होटल संरचना कर्मचारियों हेतु कार्य कर्तव्यों और बातचीत प्रणालियों को निर्धारित करती है।"

    class RewriteProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": rewritten_edit}}]}

    editor.provider = RewriteProvider()
    final_text, was_edited, reason = editor.post_edit_block(en, draft)
    assert was_edited is False
    assert "rejected_excessive_word_change" in reason
    assert final_text == draft


def test_guard_new_local_repeated_word_rejected():
    """Reject edit that creates a new repeated word within 5 words."""
    editor = HindiPostEditor(enabled=True)
    en = "The success of a hotel business depends on its organization."
    draft = "होटल व्यवसाय की सफलता इसके संगठन पर निर्भर करती है।"
    # Edit introduces duplicate 'व्यवसाय' within 5 words: 'व्यवसाय वह व्यवसाय'
    dup_edit = "होटल व्यवसाय इस व्यवसाय की सफलता इसके संगठन पर निर्भर करती है।"

    class DupWordProvider:
        is_local = True
        model_name = "fake"
        base_url = "http://localhost:11434/v1"
        api_key = ""
        def _execute_http_request(self, endpoint, payload, headers):
            return {"choices": [{"message": {"content": dup_edit}}]}

    editor.provider = DupWordProvider()
    final_text, was_edited, reason = editor.post_edit_block(en, draft)
    assert was_edited is False
    assert "rejected_new_local_repeated_word_व्यवसाय" in reason
    assert final_text == draft


# =========================================================================
# Phase 3.2 Fix 1 — Server-Mode Provider Allowlisting & DeepSeek SSRF
# =========================================================================

def test_server_mode_allows_approved_providers_including_deepseek_without_init_dns(monkeypatch):
    import socket
    from services.ai_provider import (
        AnthropicProvider,
        DeepSeekProvider,
        GeminiProvider,
        MockAIProvider,
        OpenAIProvider,
    )

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")

    # Ensure no DNS resolution occurs during initialization (resolve_dns=False)
    dns_calls = []

    def _fail_if_dns_called(*args, **kwargs):
        dns_calls.append((args, kwargs))
        raise AssertionError("socket.getaddrinfo must NOT be called during provider/editor initialization")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_if_dns_called)

    for prov in (
        DeepSeekProvider(api_key="sk-ds-test"),
        OpenAIProvider(api_key="sk-oa-test"),
        GeminiProvider(api_key="gm-test"),
        AnthropicProvider(api_key="sk-ant-test"),
        MockAIProvider(),
    ):
        editor = HindiPostEditor(provider=prov, enabled=True, domain_profile="general")
        assert editor.provider is prov

    assert dns_calls == []


def test_server_mode_rejects_generic_local_and_unapproved_subclasses(monkeypatch):
    from services.ai_provider import (
        AIProviderError,
        BaseAIProvider,
        DeepSeekProvider,
        GenericOpenAICompatibleProvider,
        LocalServerProvider,
        MockAIProvider,
        OpenAIProvider,
    )

    # Construct LocalServerProvider in desktop mode first so we also test rejection inside HindiPostEditor
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    local_prov = LocalServerProvider("http://localhost:11434/v1", "qwen2.5:3b-instruct")

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")

    # 1. GenericOpenAICompatibleProvider is rejected even with allowlisted host
    generic_prov = GenericOpenAICompatibleProvider(
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        model_name="gpt-4o-mini",
    )
    with pytest.raises(AIProviderError, match="not permitted in server mode"):
        HindiPostEditor(provider=generic_prov, enabled=True)

    # 2. LocalServerProvider is rejected both at construction and in HindiPostEditor
    with pytest.raises(AIProviderError, match="server mode"):
        LocalServerProvider("http://localhost:11434/v1", "qwen2.5:3b-instruct")
    with pytest.raises(AIProviderError, match="blocked in server mode"):
        HindiPostEditor(provider=local_prov, enabled=True)

    # 3. Unapproved custom subclasses (of BaseAIProvider, Generic, DeepSeek, OpenAI, Mock) are rejected
    class _CustomBaseProvider(BaseAIProvider):
        def name(self):
            return "CustomBase"
        def enhance(self, text, **kwargs):
            return text

    class _CustomGenericSubclass(GenericOpenAICompatibleProvider):
        pass

    class _CustomDeepSeekSubclass(DeepSeekProvider):
        pass

    class _CustomOpenAISubclass(OpenAIProvider):
        pass

    class _CustomMockSubclass(MockAIProvider):
        pass

    for bad_prov in (
        _CustomBaseProvider(api_key="sk-test"),
        _CustomGenericSubclass(api_key="sk-test", base_url="https://api.deepseek.com", model_name="m"),
        _CustomDeepSeekSubclass(api_key="sk-test"),
        _CustomOpenAISubclass(api_key="sk-test"),
        _CustomMockSubclass(),
    ):
        with pytest.raises(AIProviderError, match="not permitted in server mode"):
            HindiPostEditor(provider=bad_prov, enabled=True)


def test_deepseek_outbound_ssrf_url_validation_remains_active_at_request_time(monkeypatch):
    import socket
    from services.ai_provider import AIProviderError, DeepSeekProvider

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")

    # 1. Non-allowlisted or insecure base_url is rejected during initialization/validation
    with pytest.raises(AIProviderError):
        DeepSeekProvider(api_key="sk-ds-test", base_url="https://evil.example.com")
    with pytest.raises(AIProviderError):
        DeepSeekProvider(api_key="sk-ds-test", base_url="http://api.deepseek.com")

    # 2. Outbound request blocks private / metadata DNS resolution (DNS rebinding protection)
    ds = DeepSeekProvider(api_key="sk-ds-test")
    editor = HindiPostEditor(provider=ds, enabled=True, domain_profile="general")

    def _private_dns(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _private_dns)

    with pytest.raises(AIProviderError, match="Blocked DNS resolution"):
        editor.post_edit_block(
            "Solar panels produce clean energy.",
            "सौर पैनल स्वच्छ ऊर्जा उत्पन्न करते हैं।",
        )

    # 3. Outbound request with public DNS uses live DNS validation + pinned HTTPS + no-redirect path
    def _public_dns(host, port, *args, **kwargs):
        assert host == "api.deepseek.com"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _public_dns)

    captured_open = {}

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self, n=-1):
            import json
            return json.dumps({
                "choices": [{"message": {"content": "सौर पैनल स्वच्छ ऊर्जा उत्पन्न करते हैं।"}}]
            }).encode("utf-8")

    def _capture_open_request(req, validated, ssl_ctx, server_mode):
        captured_open["url"] = req.full_url
        captured_open["validated"] = validated
        captured_open["ssl_ctx"] = ssl_ctx
        captured_open["server_mode"] = server_mode
        return _FakeResp()

    monkeypatch.setattr(ds, "_open_request", _capture_open_request)

    final_text, was_edited, reason = editor.post_edit_block(
        "Solar panels produce clean energy.",
        "सौर पैनल स्वच्छ ऊर्जा उत्पन्न करते हैं।",
    )
    assert was_edited is True
    assert reason == "accepted"
    assert captured_open["url"] == "https://api.deepseek.com/chat/completions"
    assert captured_open["server_mode"] is True
    assert captured_open["validated"].scheme == "https"
    assert captured_open["validated"].hostname == "api.deepseek.com"
    assert captured_open["validated"].resolved_ips == ("93.184.216.34",)
    assert captured_open["ssl_ctx"] is not None


# =========================================================================
# Phase 3.2 Fix 3 — Cloud Provider PII Redaction & Restoration
# =========================================================================

@pytest.mark.parametrize("provider_kind", ["openai", "gemini", "anthropic", "deepseek"])
def test_cloud_providers_receive_redacted_pii_and_restore_email(monkeypatch, provider_kind):
    import json
    from services.ai_provider import (
        AnthropicProvider,
        DeepSeekProvider,
        GeminiProvider,
        OpenAIProvider,
    )

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")

    if provider_kind == "openai":
        provider = OpenAIProvider(api_key="sk-oa-test")
    elif provider_kind == "gemini":
        provider = GeminiProvider(api_key="gm-test")
    elif provider_kind == "anthropic":
        provider = AnthropicProvider(api_key="sk-ant-test")
    else:
        provider = DeepSeekProvider(api_key="sk-ds-test")

    captured_payloads = []

    def _fake_http(endpoint, payload, headers, method="POST"):
        serialized = json.dumps(payload, ensure_ascii=False)
        captured_payloads.append(serialized)
        # Extract the redacted Hindi draft sent to the cloud provider and return it
        if provider_kind == "gemini":
            sent_text = payload["contents"][0]["parts"][0]["text"]
        elif provider_kind == "anthropic":
            sent_text = payload["messages"][0]["content"]
        else:
            sent_text = payload["messages"][1]["content"]

        draft_part = sent_text.split("Machine-translated Hindi Draft:\n")[-1].split("\n\n")[0].strip()

        if provider_kind == "gemini":
            return {"candidates": [{"content": {"parts": [{"text": draft_part}]}}]}
        if provider_kind == "anthropic":
            return {"content": [{"type": "text", "text": draft_part}]}
        return {"choices": [{"message": {"content": draft_part}}]}

    monkeypatch.setattr(provider, "_execute_http_request", _fake_http)

    editor = HindiPostEditor(provider=provider, enabled=True, domain_profile="general")
    en_source = "Please contact alice@example.com for support updates today."
    hi_draft = "कृपया सहायता अपडेट के लिए alice@example.com पर संपर्क करें।"

    final_text, was_edited, reason = editor.post_edit_block(en_source, hi_draft)

    # 1. Outbound payload MUST NOT contain raw PII email and MUST contain redacted placeholder
    assert len(captured_payloads) == 1
    assert "alice@example.com" not in captured_payloads[0]
    assert "[EMAIL_1]" in captured_payloads[0]

    # 2. Restored user-facing result MUST contain the original email
    assert was_edited is True
    assert reason == "accepted"
    assert "alice@example.com" in final_text
    assert "[EMAIL_1]" not in final_text

    # 3. Server-mode audit_log MUST NOT retain raw customer text or email
    assert len(editor.audit_log) == 1
    audit_serialized = json.dumps(editor.audit_log[0], ensure_ascii=False)
    assert "alice@example.com" not in audit_serialized
    assert "source" not in editor.audit_log[0]


@pytest.mark.parametrize("provider_kind", ["openai", "gemini", "anthropic"])
def test_cloud_provider_enhance_branch_cannot_bypass_redaction_and_handles_plain_text(monkeypatch, provider_kind):
    from services.ai_provider import AnthropicProvider, GeminiProvider, OpenAIProvider

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    if provider_kind == "openai":
        provider = OpenAIProvider(api_key="sk-oa-test")
    elif provider_kind == "gemini":
        provider = GeminiProvider(api_key="gm-test")
    else:
        provider = AnthropicProvider(api_key="sk-ant-test")

    captured_texts = []

    def _capture_enhance(text, task="grammar", source_lang="eng", target_lang="eng", user_instructions=""):
        captured_texts.append(text)
        return text.split("Machine-translated Hindi Draft:\n")[-1].split("\n\n")[0].strip()

    monkeypatch.setattr(provider, "enhance", _capture_enhance)

    editor = HindiPostEditor(provider=provider, enabled=True, domain_profile="general")

    # Case 1: Input with sensitive email -> enhance() receives ONLY redacted placeholder
    res_pii, edited_pii, _ = editor.post_edit_block(
        "Send reports to alice@example.com promptly.",
        "कृपया रिपोर्ट तुरंत alice@example.com पर भेजें।",
    )
    assert len(captured_texts) == 1
    assert "alice@example.com" not in captured_texts[0]
    assert "[EMAIL_1]" in captured_texts[0]
    assert edited_pii is True
    assert "alice@example.com" in res_pii

    # Case 2: Input without sensitive data -> works normally
    res_plain, edited_plain, _ = editor.post_edit_block(
        "Solar energy powers rural schools cleanly.",
        "सौर ऊर्जा ग्रामीण विद्यालयों को स्वच्छ रूप से बिजली देती है।",
    )
    assert len(captured_texts) == 2
    assert "सौर ऊर्जा ग्रामीण विद्यालयों" in captured_texts[1]
    assert edited_plain is True
    assert "सौर ऊर्जा ग्रामीण विद्यालयों" in res_plain


def test_desktop_local_provider_behavior_preserved(monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    editor = HindiPostEditor(enabled=True, domain_profile="general")
    assert isinstance(editor.provider, LocalServerProvider)
    assert editor.provider.is_local is True

    captured = []

    def _fake_local_http(endpoint, payload, headers):
        captured.append(payload["messages"][1]["content"])
        draft = payload["messages"][1]["content"].split("Machine-translated Hindi Draft:\n")[-1].split("\n\n")[0].strip()
        return {"choices": [{"message": {"content": draft}}]}

    monkeypatch.setattr(editor.provider, "_execute_http_request", _fake_local_http)

    final_text, was_edited, _ = editor.post_edit_block(
        "Contact alice@example.com locally.",
        "स्थानीय रूप से alice@example.com पर संपर्क करें।",
    )
    assert was_edited is True
    assert len(captured) == 1
    # Local offline provider on desktop keeps existing unredacted local behavior
    assert "alice@example.com" in captured[0]
    assert "alice@example.com" in final_text
