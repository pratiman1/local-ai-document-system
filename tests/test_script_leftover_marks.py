"""A page marked for leftover English says why, and an original term beside its translation is no reason."""

import pymupdf

from exporters.universal_exact_exporter import export_exact_pdf_copy
from services.batch_book_pipeline import Book, BookBatch, report_row
from services.book_quality_state import mark_script_leftovers, summarize_book_quality
from services.budget_book_translator import restore_cloud_page_states
from services.page_defect_map import build_defect_map
from translation.script_guard import bracketed_source_terms, check_strict_script_and_latin_purity

SOURCE = "The doctrine of necessity was described by Smith in 1998."


def _leftovers(source, translated, lang="urd"):
    allow = bracketed_source_terms(source, translated)
    return check_strict_script_and_latin_purity(translated, lang, extra_latin_allow=allow)["latin_leftovers"]


def test_original_terms_in_brackets_are_not_left_over():
    assert _leftovers(SOURCE, "ضرورت کا نظریہ (Doctrine of Necessity) اسمتھ [Smith 1998] نے بیان کیا۔") == []


def test_english_outside_brackets_or_not_from_the_source_is_left_over():
    assert _leftovers(SOURCE, "ضرورت کا doctrine بیان ہوا۔") == ["doctrine"]
    assert _leftovers(SOURCE, "ضرورت (doctrine) کا doctrine بیان ہوا۔") == ["doctrine", "doctrine"]
    assert _leftovers(SOURCE, "ضرورت کا نظریہ (Translation) بیان ہوا۔") == ["Translation"]


def test_a_whole_sentence_in_brackets_is_left_over():
    sentence = "the doctrine of necessity was described by Smith in the doctrine of necessity"
    assert _leftovers(SOURCE, f"ضرورت ({sentence})۔")


def test_mark_names_the_words_and_is_settled_when_they_are_gone():
    page = {"page_number": 1, "original_text": SOURCE, "translated_text": "x", "needs_manual_review": True}
    mark_script_leftovers(page, [], ["doctrine", "doctrine"])

    assert summarize_book_quality([page])["review_reasons"] == {"leftover_english": 1}
    [row] = build_defect_map([page])
    assert row["detail"] == "leftover_english: doctrine"

    mark_script_leftovers(page, [], [])
    assert summarize_book_quality([page])["is_ready"]
    assert build_defect_map([page]) == []


def test_mark_of_another_check_stays():
    page = {"needs_manual_review": True, "manual_review_reason": "number_mismatch"}
    mark_script_leftovers(page, [], ["word"])
    assert page["manual_review_reason"] == "number_mismatch"
    mark_script_leftovers(page, [], [])
    assert page == {"needs_manual_review": True, "manual_review_reason": "number_mismatch"}


def test_export_marks_only_the_page_with_leftover_english():
    doc = pymupdf.open()
    for _ in range(2):
        doc.new_page(width=420, height=595).insert_textbox(pymupdf.Rect(50, 100, 370, 300), SOURCE, fontsize=11)
    pages = [
        {"page_number": 1, "original_text": SOURCE, "translated_text": "आवश्यकता का सिद्धांत (doctrine of necessity) स्मिथ ने बताया।"},
        {"page_number": 2, "original_text": SOURCE, "translated_text": "आवश्यकता का doctrine स्मिथ ने बताया।"},
    ]
    export_exact_pdf_copy(doc.tobytes(), translated_pages=pages, source_lang="eng", target_lang="hin")

    assert "needs_manual_review" not in pages[0]
    assert (pages[1]["manual_review_reason"], pages[1]["leftover_words"]) == ("leftover_english", ["doctrine"])


def test_batch_report_tells_small_type_from_missing_text(tmp_path):
    book = Book("b" * 16, "book.pdf")
    batch = BookBatch(tmp_path, "eng", ["hin"], [book])
    pages = [{"page_number": n, "original_text": "Source.", "translated_text": "अनुवाद।"} for n in (1, 2, 3)]
    batch.translation = lambda *_: {"pages": pages, "cost_inr": 0.0}
    pdf = {"very_small_type_pages": [1, 2], "truncated_pages": [2]}

    report_row(batch, book, "hin", printed=True, problem="", pdf_pages=[1, 2], pdf=pdf)

    assert [p.get("pdf_problem") for p in pages] == ["pdf_very_small_type", "pdf_missing_text", None]


def test_page_that_cloud_ai_left_empty_is_reported_as_a_local_draft(tmp_path):
    empty = {"page_number": 1, "original_text": "Source.", "translated_text": "", "manual_review_reason": "number_mismatch"}
    printed = [{"page_number": 1, "original_text": "Source.", "translated_text": "अनुवाद।"}]
    restore_cloud_page_states(printed, [{**empty, "needs_manual_review": True}])
    assert printed[0]["manual_review_reason"] == "local_draft"

    book = Book("b" * 16, "book.pdf")
    batch = BookBatch(tmp_path, "eng", ["hin"], [book])
    batch.translation = lambda *_: {"pages": [empty], "cost_inr": 0.0}
    defects = []
    row = report_row(batch, book, "hin", printed=True, problem="", defects=defects, printed_pages=printed)

    assert (row["status"], row["open_pages"]) == ("needs review", "1")
    assert [(d["tag"], d["detail"]) for d in defects] == [("Needs Review", "local_draft")]
