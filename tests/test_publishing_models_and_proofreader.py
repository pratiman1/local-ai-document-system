"""The final rewrite must be complete, come from a strong model, and be proofread. All replies are mocked."""

import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import services.runtime_secrets as runtime_secrets
from services.ai_model_catalog import (
    BUDGET_TRANSLATION_MODEL,
    DEFAULT_FRONTIER_LITERARY_MODEL,
    FRONTIER_LITERARY_MODELS,
    chat_request_options,
    native_model_name,
)
from services.ai_usage_ledger import MODEL_PRICING_PER_1M_USD
from services.book_proofreader import PROVIDER_FAILURE_LIMIT, proofread_pages, proofread_text
from services.book_quality_state import describe_open_pages, page_state, summarize_book_quality
from services.publishing_pipeline import run_literary_copy_editor_pass
from services.runtime_secrets import RuntimeSecretsService, TruncatedReplyError

SOURCE = "In 1995 the girls went to the old school. They read many books there."
DRAFT = "1995 में लड़कियाँ पुराने स्कूल गया। उन्होंने वहाँ कई किताबें पढ़ीं।"
FIXED = "1995 में लड़कियाँ पुराने स्कूल गईं। उन्होंने वहाँ कई किताबें पढ़ीं।"


def _reply(corrections=(), missing=()):
    return json.dumps(
        {"corrections": [{"find": f, "replace": r} for f, r in corrections], "missing": list(missing)}, ensure_ascii=False
    )


def _proofread(reply, reason="", **kwargs):
    return proofread_text(SOURCE, DRAFT, target_lang="hin", ask=lambda _s, _u: (reply, reason), **kwargs)


# ---- requests ----


@pytest.mark.parametrize("model", FRONTIER_LITERARY_MODELS)
def test_every_offered_model_has_a_reply_limit_and_a_price(model):
    assert chat_request_options(model, 0.2)["max_completion_tokens"] >= 8192
    assert model in MODEL_PRICING_PER_1M_USD


def test_thinking_models_get_no_temperature():
    assert chat_request_options("openai-gpt-6.2-sol", 0.2)["reasoning_effort"] == "low"
    assert chat_request_options("openai-gpt-6.1-terra", 0.2)["reasoning_effort"] == "none"
    for model in ("openai-gpt-6.2-sol", "openai-gpt-6-1-sol", "anthropic-claude-opus-5.5", "anthropic-claude-5.5-haiku"):
        assert "temperature" not in chat_request_options(model, 0.2)
    for model in ("openai-gpt-4.1", "openai-gpt-oss-120b", "anthropic-claude-4.6-sonnet", "qwen3.8-max"):
        assert chat_request_options(model, 0.2)["temperature"] == 0.2


def test_direct_providers_are_not_asked_for_a_model_they_do_not_have():
    assert native_model_name("openai-gpt-6.2-sol", "openai", "d") == "gpt-6.2-sol"
    assert native_model_name("qwen3.8-max", "openai", "d") == "d"
    assert native_model_name("openai-gpt-oss-120b", "openai", "d") == "d"
    assert native_model_name("openai-gpt-6.2-sol", "gemini", "d") == "d"
    assert native_model_name("gemini-3.8-flash", "gemini", "d") == "gemini-3.8-flash"


class _Response(io.BytesIO):
    status = 200


def _answer_with(monkeypatch, finish_reason):
    body = {
        "choices": [{"finish_reason": finish_reason, "message": {"content": "आधा पृष्ठ"}}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 2048},
    }
    monkeypatch.setattr(runtime_secrets, "urlopen_no_redirect", lambda *_a, **_k: _Response(json.dumps(body).encode()))


def test_a_reply_that_was_cut_off_is_an_error(monkeypatch):
    _answer_with(monkeypatch, "length")
    with pytest.raises(TruncatedReplyError) as err:
        RuntimeSecretsService._post_openai_chat_with_usage("http://localhost/x", {}, {})
    assert err.value.output_tokens == 2048
    _answer_with(monkeypatch, "stop")
    assert RuntimeSecretsService._post_openai_chat_with_usage("http://localhost/x", {}, {})[0] == "आधा पृष्ठ"


def _http_error(code):
    return urllib.error.HTTPError("http://x", code, "", {}, io.BytesIO(b""))


def test_a_rejected_setting_is_dropped_once_but_other_errors_are_not_retried():
    sent = []

    def transport(_url, _headers, payload):
        sent.append(payload)
        if "reasoning_effort" in payload:
            raise _http_error(400)
        return "ठीक"

    payload = {"model": "m", "messages": [], **chat_request_options("openai-gpt-6.2-sol", 0.2)}
    assert RuntimeSecretsService._post_cloud_chat("u", {}, payload, timeout=5, transport_fn=transport)[0] == "ठीक"
    assert len(sent) == 2 and sent[1]["max_completion_tokens"] == 8192

    def no_balance(_url, _headers, payload):
        sent.append(payload)
        raise _http_error(402)

    sent.clear()
    with pytest.raises(urllib.error.HTTPError):
        RuntimeSecretsService._post_cloud_chat("u", {}, payload, timeout=5, transport_fn=no_balance)
    assert len(sent) == 1


def _service(monkeypatch, priority):
    rts = RuntimeSecretsService.__new__(RuntimeSecretsService)
    rts._vault = type("Vault", (), {"redact_secrets": staticmethod(lambda s: s)})()
    monkeypatch.setattr(rts, "get_provider_priority", lambda: list(priority), raising=False)
    config = {"configured": True, "api_key": "k", "base_url": "https://x/v1", "polish_model": "m", "legal_model": "m"}
    monkeypatch.setattr(rts, "get_do_inference_config", lambda: config, raising=False)
    monkeypatch.setattr(rts, "resolve", lambda *_a, **_k: ("", "none"), raising=False)
    return rts


def test_publishing_work_never_falls_back_to_the_small_local_model(monkeypatch):
    rts = _service(monkeypatch, ["do_inference", "ollama"])

    def transport(url, _headers, _payload):
        if url.startswith("https://x/"):
            raise _http_error(402)
        return "छोटे मॉडल का उत्तर"

    ask = dict(system_prompt="s", user_prompt="u", preferred_model="openai-gpt-6.2-sol", transport_fn=transport)
    assert rts.call_active_ai_polisher(**ask)["provider"] == "ollama"
    refused = rts.call_active_ai_polisher(**ask, allow_local=False)
    assert refused["text"] == "" and "HTTP 402" in refused["fallback_reason"]


# ---- proofreader ----


def test_a_grammar_error_is_corrected():
    result = _proofread(_reply([("स्कूल गया", "स्कूल गईं")]))
    assert (result.text, result.done, len(result.corrections)) == (FIXED, True, 1)


@pytest.mark.parametrize(
    "find, replace",
    [
        ("1995 में", "1959 में"),  # changes a number
        ("ं", "ँ"),  # occurs more than once
        ("यह वाक्य नहीं है", "कुछ"),  # not on the page
        ("उन्होंने वहाँ कई किताबें पढ़ीं।", "पढ़ीं।"),  # drops most of a sentence
        ("पुराने स्कूल", "पुराने स्कूल" + " और बहुत कुछ" * 10),  # adds text
        ("वहाँ", ""),
    ],
)
def test_an_unsafe_correction_is_ignored(find, replace):
    result = _proofread(_reply([(find, replace), ("स्कूल गया", "स्कूल गईं")]))
    assert result.text == FIXED


def test_an_approved_term_is_not_changed():
    result = _proofread(_reply([("पुराने स्कूल", "पुराने विद्यालय")]), glossary={"school": "स्कूल"})
    assert result.text == DRAFT


@pytest.mark.parametrize("reply", [None, "", "The page looks fine.", "{broken", '{"corrections": "none"}', "[]"])
def test_no_usable_reply_leaves_the_text_and_is_not_counted_as_proofread(reply):
    result = _proofread(reply, reason="HTTP 402")
    assert (result.text, result.done) == (DRAFT, False)


def test_a_dead_proofreader_is_not_called_for_every_page():
    calls = []

    def ask(_s, _u):
        calls.append(1)
        return None, "HTTP 402"

    results = proofread_pages({i: (SOURCE, DRAFT) for i in range(40)}, target_lang="hin", ask=ask, max_workers=1)
    assert len(calls) == PROVIDER_FAILURE_LIMIT
    assert len(results) == 40 and not any(r.done for r in results.values())


# ---- whole pipeline ----


def _run(proofreader_reply):
    models = []

    def transport(payload):
        models.append(payload["model"])
        if payload["model"] != BUDGET_TRANSLATION_MODEL:
            return DRAFT
        if isinstance(proofreader_reply, Exception):
            raise proofreader_reply
        return proofreader_reply

    result = run_literary_copy_editor_pass(
        [{"page_number": 1, "original_text": SOURCE, "translated_text": DRAFT}],
        target_lang="hin",
        mode="publisher_transcreation",
        model_name=DEFAULT_FRONTIER_LITERARY_MODEL,
        proofreader_model=BUDGET_TRANSLATION_MODEL,
        transport_fn=transport,
    )
    return result, models


def test_a_page_is_rewritten_then_proofread():
    result, models = _run(_reply([("स्कूल गया", "स्कूल गईं")]))
    page = result["pages"][0]
    assert models == [DEFAULT_FRONTIER_LITERARY_MODEL, BUDGET_TRANSLATION_MODEL]
    assert page["translated_text"] == FIXED and page_state(page) == "ok"
    assert (result["proofread_pages"], result["proofread_corrections"]) == (1, 1)


def test_left_out_source_text_sends_the_page_to_a_person():
    result, _ = _run(_reply(missing=["They read many books there."]))
    page = result["pages"][0]
    assert page_state(page) == "needs_review"
    assert result["manual_review_needed_pages"] == [1]
    assert "leaves out" in describe_open_pages(result["book_quality"])


def test_a_book_that_was_not_proofread_is_not_ready():
    result, _ = _run(TimeoutError())
    assert result["polished_pages"] == 1
    assert not result["book_quality"]["is_ready"] and result["average_readability_score"] <= 84
    assert "not proofread" in describe_open_pages(result["book_quality"])
    assert result["pages"][0]["proofread_problem"]
    result["pages"][0]["review_approved"] = True
    assert summarize_book_quality(result["pages"])["is_ready"]
