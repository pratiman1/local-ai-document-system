"""A whole book must be translated within Rs 50 per 400 pages. All replies are mocked."""

import json
import sys
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import services.gpu_ephemeral_orchestrator as gpu_ephemeral_orchestrator
import services.publishing_pipeline as publishing_pipeline
import services.runtime_secrets as runtime_secrets
import web_app
from services.ai_model_catalog import BUDGET_TRANSLATION_MODEL, DEFAULT_FRONTIER_LITERARY_MODEL
from services.ai_usage_ledger import MODEL_PRICING_PER_1M_USD, USD_TO_INR_APPROX
from services.book_cost_budget import BUDGET_REACHED, BookBudget, book_budget_scope, limit_inr_for_pages
from services.book_quality_state import page_state
from services.budget_book_translator import (
    CloudTranslationUnavailable,
    local_draft_limit,
    restore_cloud_page_states,
    translate_book_within_budget,
)
from services.runtime_secrets import RuntimeSecretsService
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer
from translation.quality_checker import looks_truncated, without_added_ellipsis

SOURCE = "In 1995 the girls went to the old school. They read many books there."
GOOD = "1995 में लड़कियाँ पुराने स्कूल गईं। उन्होंने वहाँ कई किताबें पढ़ीं।"
NO_ERRORS = json.dumps({"corrections": [], "missing": []})


def _pages(count, text=SOURCE):
    return [{"page_number": n, "original_text": text, "translated_text": ""} for n in range(1, count + 1)]


def _is_proofreading(payload):
    return "proofreader" in payload["messages"][0]["content"]


def _translate(pages, transport, budget=None, **kwargs):
    kwargs.setdefault("stronger_model", DEFAULT_FRONTIER_LITERARY_MODEL)
    return translate_book_within_budget(
        pages, source_lang="eng", target_lang="hin", budget=budget or BookBudget(1.0), transport_fn=transport, **kwargs
    )


# ---- the limit ----


def test_the_limit_is_50_rupees_for_400_pages():
    assert limit_inr_for_pages(400) == 50
    assert limit_inr_for_pages(200) == 25
    assert BookBudget.for_pages(400).limit_inr == 50
    assert BookBudget.for_pages(400, already_spent_usd=1).limit_usd == 0


def test_simultaneous_requests_cannot_pass_the_limit_together():
    budget = BookBudget(0.05)
    peak, lock = [0.0], threading.Lock()

    def request(_):
        room = budget.reserve(DEFAULT_FRONTIER_LITERARY_MODEL, "s", SOURCE, 32000)
        if room is None:
            return 0
        cap, held = room
        with lock:
            peak[0] = max(peak[0], budget.spent_usd + budget._held_usd)
        budget.settle(held, held)  # the worst case: every reply uses its full length
        return 1

    with ThreadPoolExecutor(8) as pool:
        answered = sum(pool.map(request, range(40)))
    assert 0 < answered < 40 and budget.refused
    assert peak[0] <= 0.05 + 1e-9 and budget.spent_usd <= 0.05 + 1e-9


def _service(monkeypatch, usage, error=None):
    rts = RuntimeSecretsService.__new__(RuntimeSecretsService)
    rts._vault = type("Vault", (), {"redact_secrets": staticmethod(lambda s: s)})()
    monkeypatch.setattr(rts, "get_provider_priority", lambda: ["do_inference", "openai"], raising=False)
    config = {"configured": True, "api_key": "k", "base_url": "https://x/v1", "polish_model": "m", "legal_model": "m"}
    monkeypatch.setattr(rts, "get_do_inference_config", lambda: config, raising=False)
    monkeypatch.setattr(rts, "resolve", lambda *_a, **_k: ("key", "vault"), raising=False)
    monkeypatch.setattr(rts, "fetch_live_do_models", lambda **_k: pytest.fail("must not switch models"), raising=False)
    monkeypatch.setenv("LOCALAI_ALLOW_UNATTRIBUTED_AI", "1")
    sent = []

    def post(url, _headers, payload, **_kwargs):
        sent.append((url, payload))
        if error is not None:
            raise error
        return ("ठीक", *usage)

    monkeypatch.setattr(RuntimeSecretsService, "_post_openai_chat_with_usage", staticmethod(post))
    return rts, sent


def _ask(rts):
    return rts.call_active_ai_polisher(system_prompt="s", user_prompt=SOURCE, preferred_model=BUDGET_TRANSLATION_MODEL)


def test_a_request_is_charged_what_the_service_reports(monkeypatch):
    rts, sent = _service(monkeypatch, (1000, 2000))
    with book_budget_scope(BookBudget(0.5)) as budget:
        assert _ask(rts)["text"] == "ठीक"
    price_in, price_out = MODEL_PRICING_PER_1M_USD[BUDGET_TRANSLATION_MODEL]
    assert budget.spent_usd == pytest.approx((1000 * price_in + 2000 * price_out) / 1e6)
    assert budget._held_usd == 0
    assert sent[0][1]["max_completion_tokens"] < 12000


def test_no_request_is_sent_when_the_money_is_used_up(monkeypatch):
    rts, sent = _service(monkeypatch, (1, 1))
    with book_budget_scope(BookBudget(0.0)):
        answer = _ask(rts)
    assert not sent and answer["text"] == "" and BUDGET_REACHED in answer["fallback_reason"]


@pytest.mark.parametrize("error, billed", [(urllib.error.HTTPError("u", 404, "", {}, None), False), (TimeoutError(), True)])
def test_a_failed_request_never_switches_to_another_model_or_provider(monkeypatch, error, billed):
    rts, sent = _service(monkeypatch, (1, 1), error)
    with book_budget_scope(BookBudget(0.5)) as budget:
        assert _ask(rts)["text"] == ""
    assert {url for url, _ in sent} == {"https://x/v1/chat/completions"}
    assert (budget.spent_usd > 0) is billed and budget._held_usd == 0


# ---- the whole book ----


def test_every_page_is_translated_from_the_source_by_the_low_cost_model():
    calls, progress = [], []

    def transport(payload):
        calls.append(payload)
        return NO_ERRORS if _is_proofreading(payload) else GOOD

    result = _translate(_pages(35), transport, stronger_model="", on_pages_done=lambda new, done: progress.append((len(new), done)))
    # One request for the style guide, then two for every page.
    assert {c["model"] for c in calls} == {BUDGET_TRANSLATION_MODEL} and len(calls) == 71
    assert not any("draft_translation" in m["content"] for c in calls for m in c["messages"])
    assert result["book_quality"]["is_ready"] and result["proofread_pages"] == 35
    assert progress == [(30, 30), (5, 35)]


def test_the_stronger_model_starts_with_the_weak_page_and_stops_when_the_money_is_used_up():
    pages = _pages(20)
    pages[11]["original_text"] = SOURCE.replace("1995", "1871")
    strong, budget = [], BookBudget(1.0)

    def transport(payload):
        if _is_proofreading(payload):
            return NO_ERRORS
        weak = "1871" in payload["messages"][1]["content"].split("<source_text>")[1]
        if payload["model"] == DEFAULT_FRONTIER_LITERARY_MODEL:
            strong.append(weak)
            budget.refused = len(strong) >= 6
            return GOOD.replace("1995", "1871") if weak else GOOD.replace("कई", "बहुत-सी")
        return GOOD.replace("1995", "1817") if weak else GOOD  # a wrong year, which the safety check rejects

    result = _translate(pages, transport, budget, max_workers=1)
    assert strong == [True] + [False] * 5 and result["stronger_model_pages"] == 6
    assert "1871" in result["pages"][11]["translated_text"] and result["book_quality"]["is_ready"]
    assert sum("बहुत-सी" in p["translated_text"] for p in result["pages"]) == 5


def test_a_dead_service_stops_the_book_with_the_reason():
    calls = []

    def transport(_payload):
        calls.append(1)
        raise TimeoutError

    with pytest.raises(CloudTranslationUnavailable, match="Timeout"):
        _translate(_pages(200), transport)
    assert len(calls) < 40


def test_when_the_service_stops_midway_finished_pages_are_kept():
    def transport(payload):
        number = int(payload["messages"][1]["content"].split("<source_text>")[1].split("page-")[1].split(".")[0])
        if number > 30:
            raise TimeoutError
        return NO_ERRORS if _is_proofreading(payload) else GOOD + f" page-{number}."

    pages = [{**p, "original_text": f"{SOURCE} page-{p['page_number']}."} for p in _pages(100)]
    result = _translate(pages, transport, max_workers=1)
    states = [page_state(p) for p in result["pages"]]
    assert "ok" not in states[30:] and all(p["translated_text"] for p in result["pages"][:30])
    assert not result["book_quality"]["is_ready"]


def test_pages_finished_before_an_interruption_are_only_proofread():
    pages = _pages(2)
    pages[0]["translated_text"] = GOOD
    written = []

    def transport(payload):
        if _is_proofreading(payload):
            return NO_ERRORS
        written.append(1)
        return GOOD

    result = _translate(pages, transport, finished_pages={1}, stronger_model="")
    assert len(written) == 1 and result["proofread_pages"] == 2


def test_a_page_whose_cloud_text_was_replaced_needs_review():
    cloud = [{"page_number": 1, "translated_text": GOOD, "literary_polished": True, "proofread_status": "proofread"}]
    same, replaced = [{"page_number": 1, "translated_text": GOOD}], [{"page_number": 1, "translated_text": "अन्य"}]
    restore_cloud_page_states(same, cloud)
    restore_cloud_page_states(replaced, cloud)
    assert page_state(same[0]) == "ok" and page_state(replaced[0]) == "needs_review"


# ---- the app ----


@pytest.mark.parametrize(
    "filename, changes, expected",
    [
        ("book.pdf", {}, True),
        ("book.docx", {}, False),
        ("book.pdf", {"literary_polish_mode": "off"}, False),
        ("book.pdf", {"force_ephemeral_gpu": True}, False),
        ("book.pdf", {"mode": "online"}, False),
    ],
)
def test_publisher_books_do_not_start_the_h100(monkeypatch, filename, changes, expected):
    monkeypatch.setattr(web_app, "cloud_translation_ready", lambda: True)
    options = {"literary_polish_mode": "publisher_transcreation", **changes}
    assert web_app.uses_cloud_translation(filename, **options) is expected
    monkeypatch.setattr(web_app, "cloud_translation_ready", lambda: False)
    assert not web_app.uses_cloud_translation(filename, **options)


APP_SOURCES = [
    "In 1995 the girls went to the old school.",
    "They read many books there and wrote long letters home.",
    "The river was high that year, so 12 boats waited.",
    "Nobody knew when the rain would stop.",
]
APP_TARGETS = [
    "1995 में लड़कियाँ पुराने स्कूल गईं।",
    "उन्होंने वहाँ कई किताबें पढ़ीं और घर को लंबे पत्र लिखे।",
    "उस साल नदी उफान पर थी, इसलिए 12 नावें रुकी रहीं।",
    "किसी को पता नहीं था कि बारिश कब थमेगी।",
]


def _app_answer(payload):
    if _is_proofreading(payload):
        return NO_ERRORS, ""
    source = " ".join(payload["messages"][1]["content"].split("<source_text>")[1].split())
    return next(t for s, t in zip(APP_SOURCES, APP_TARGETS) if s in source), ""


class _LocalTranslator:
    """Stands in for IndicTrans2. A cloud book must not need it."""

    def __init__(self):
        self.calls = 0

    def translate_batch(self, texts, **_kwargs):
        self.calls += 1
        raise AssertionError("the local model must not be used")

    translate = translate_batch


def _run_app(monkeypatch, tmp_path, answer):
    translator = _LocalTranslator()
    document = pymupdf.open()
    for text in APP_SOURCES:
        document.new_page().insert_textbox(pymupdf.Rect(60, 60, 540, 400), text, fontsize=12)

    def ask(*, system_prompt, user_prompt, model_name, **_kwargs):
        return answer({"model": model_name, "messages": [{"content": system_prompt}, {"content": user_prompt}]})

    monkeypatch.setattr(publishing_pipeline, "_call_local_chat_completion_with_reason", ask)
    monkeypatch.setattr(web_app, "cloud_translation_ready", lambda: True)
    monkeypatch.setattr(runtime_secrets, "get_runtime_secrets_service", _ReadyService)
    monkeypatch.setattr(gpu_ephemeral_orchestrator, "run_ephemeral_gpu_translation_job", lambda **_k: pytest.fail("H100"))
    result = web_app.run_multilang_processing_stages(
        file_bytes=document.tobytes(),
        original_filename="book.pdf",
        source_lang="eng",
        target_langs=["hin"],
        ctx=create_verified_context_issuer("test_book_cost_limit").issue(tenant_id="t", user_id="u", job_id="j"),
        storage_manager=StorageManager(base_dir=tmp_path / "storage"),
        translator=translator,
        literary_polish_mode="publisher_transcreation",
    )
    return result, translator


class _ReadyService:
    def get_active_ai_subsystem_summary(self):
        return {"active_provider": "do_inference", "do_inference_configured": True}


def test_the_app_prints_the_cloud_text_without_the_h100_or_the_local_model(monkeypatch, tmp_path):
    result, translator = _run_app(monkeypatch, tmp_path, _app_answer)
    book = result["languages"]["hin"]
    assert result["execution_route"] == "cloud_translation" and translator.calls == 0
    assert [p["translated_text"] for p in book["pages"]] == APP_TARGETS
    assert all(page_state(p) == "ok" and p["literary_polished"] for p in book["pages"])
    assert book["publishing_quality"]["ai_cost_limit_inr"] == limit_inr_for_pages(4)
    with pymupdf.open(stream=book["exact_copy_artifact"]["bytes"], filetype="pdf") as printed:
        assert len(printed) == 4 and "went to the old school" not in "".join(p.get_text() for p in printed)


def test_the_app_says_why_when_the_cloud_does_not_answer(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="HTTP 402.*No H100 was started"):
        _run_app(monkeypatch, tmp_path, lambda _payload: (None, "cloud AI: DO Inference HTTP 402"))


def test_a_doubtful_cloud_page_is_kept_for_review_and_not_redone_by_the_local_model(monkeypatch, tmp_path):
    monkeypatch.setattr(web_app, "looks_truncated", lambda text, _source=None: text == APP_TARGETS[1])
    result, translator = _run_app(monkeypatch, tmp_path, _app_answer)
    pages = result["languages"]["hin"]["pages"]
    assert translator.calls == 0
    assert [p["translated_text"] for p in pages] == APP_TARGETS
    assert [page_state(p) for p in pages] == ["ok", "needs_review", "ok", "ok"]


def test_the_book_is_finished_when_the_local_model_runs_out_of_time(monkeypatch, tmp_path):
    def slow_job(*, pages, cancel_check, **_kwargs):
        assert [p["page_number"] for p in pages] == [2], "only the page without a cloud text"
        return {"translated_pages": [], "was_cancelled": cancel_check()}

    def no_answer_for_page_two(payload):
        answer = _app_answer(payload)
        return (None, "empty_response") if answer[0] == APP_TARGETS[1] else answer

    monkeypatch.setattr(web_app, "local_draft_limit", lambda user_cancelled: local_draft_limit(user_cancelled, minutes=-1))
    monkeypatch.setattr(web_app, "run_translation_job", slow_job)
    result, _translator = _run_app(monkeypatch, tmp_path, no_answer_for_page_two)
    assert [page_state(p) for p in result["languages"]["hin"]["pages"]] == ["ok", "needs_review", "ok", "ok"]


def test_the_local_time_limit_also_obeys_the_stop_button():
    assert not local_draft_limit(None)()
    assert not local_draft_limit(lambda: False)()
    assert local_draft_limit(lambda: True)()
    assert local_draft_limit(None, minutes=-1)()


def test_a_page_that_stops_mid_sentence_does_not_keep_the_dots_the_model_added():
    unfinished = "They read many books there and then the teacher, who"
    good = "उन्होंने वहाँ कई किताबें पढ़ीं और फिर शिक्षिका, जो"
    for dots in (" …", "…", "..."):
        assert without_added_ellipsis(good + dots, unfinished) == good
        assert not looks_truncated(without_added_ellipsis(good + dots, unfinished), unfinished)
    # A finished page, a much shorter text and a mark that is in the book itself stay as they are.
    assert without_added_ellipsis(good + " …", unfinished + " left.") == good + " …"
    assert without_added_ellipsis("उन्होंने …", unfinished) == "उन्होंने …"
    assert without_added_ellipsis(good + " …", unfinished + " …") == good + " …"


def test_added_dots_before_a_closing_quotation_mark_or_at_the_start_go_too():
    unfinished = "They read many books there and then the teacher said: “Come"
    good = "उन्होंने वहाँ कई किताबें पढ़ीं और फिर शिक्षिका ने कहा: “आओ"
    assert without_added_ellipsis(good + " …”", unfinished) == good
    single = "The teacher's lamp burned while she said: ‘Come in and read, and"
    good = "शिक्षिका का दीपक जल रहा था जब उसने कहा: ‘अंदर आओ और पढ़ो, और"
    assert without_added_ellipsis(good + " …’", single) == good
    assert without_added_ellipsis(good + " …’", single.replace("read,", "read,’")) == good + "’"
    # A phrase in quotation marks that only the translation has at the end stays closed.
    closed = "The word “lamp” was read by every teacher and"
    assert without_added_ellipsis("हर शिक्षक ने और यह शब्द पढ़ा जो था “दीपक …”", closed) == "हर शिक्षक ने और यह शब्द पढ़ा जो था “दीपक”"
    source = "Reading\n\nand then they went home, because it was late."
    rest = "और फिर वे घर गए, क्योंकि देर हो चुकी थी।"
    assert without_added_ellipsis(f"… {rest}", source) == rest
    assert without_added_ellipsis(f"वाचन\n\n…{rest}", source) == f"वाचन\n\n{rest}"
    assert without_added_ellipsis(f"12\nवाचन\n\n… {rest}", f"12\n{source}") == f"12\nवाचन\n\n{rest}"
    assert without_added_ellipsis(f"… {rest}", f"… {source}") == f"… {rest}"


def test_two_dots_in_the_book_are_its_own_mark():
    source = "They read many books there and then the teacher .."
    text = "उन्होंने वहाँ कई किताबें पढ़ीं और फिर शिक्षिका …"
    assert without_added_ellipsis(text, source) == text and not looks_truncated(text, source)


def test_added_dots_neither_reach_the_book_nor_send_the_page_to_review(monkeypatch, tmp_path):
    monkeypatch.setattr(sys.modules[__name__], "APP_SOURCES", [s.rstrip(".") for s in APP_SOURCES])
    plain = [t.rstrip("।") for t in APP_TARGETS]

    def dotted(payload):
        text, reason = _app_answer(payload)
        return (text.rstrip("।") + " …", reason) if text in APP_TARGETS else (text, reason)

    result, translator = _run_app(monkeypatch, tmp_path, dotted)
    pages = result["languages"]["hin"]["pages"]
    assert translator.calls == 0
    assert [p["translated_text"] for p in pages] == plain
    assert all(page_state(p) == "ok" for p in pages)
