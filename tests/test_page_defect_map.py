"""The defect map names every page that needs a look, and badly read scans keep a book from being ready."""

from PIL import Image, ImageDraw

from ocr.ocr_pipeline import is_blank_page
from services.batch_book_pipeline import Book, BookBatch, report_row, write_report
from services.book_quality_state import mark_ocr_problems, summarize_book_quality
from services.page_defect_map import blocking_pages, build_defect_map
from services.publishing_pipeline import clean_ocr_and_deduplicate_pages


def _read(number, text="A clear line of text.", confidence=92.0, **extra):
    return {"page_number": number, "text": text, "source": "ocr", "ocr_confidence": confidence, **extra}


def _page(number, **extra):
    return {"page_number": number, "original_text": "Source.", "translated_text": "Translation.", **extra}


def test_low_confidence_page_is_open_until_a_person_approves_it():
    pages = [_page(1), _page(2)]
    mark_ocr_problems(pages, [_read(1), _read(2, confidence=41.0)])

    assert "ocr_problem" not in pages[0]
    assert summarize_book_quality(pages)["open_pages"] == [2]
    [row] = build_defect_map(pages)
    assert (row["page_number"], row["tag"], row["blocking"]) == (2, "Low OCR Confidence", True)
    assert "41 of 100" in row["detail"]

    pages[1]["review_approved"] = True
    assert summarize_book_quality(pages)["is_ready"]
    assert build_defect_map(pages) == []


def test_blank_digital_and_failed_pages():
    sources = [
        _read(1, text="", confidence=0.0, blank_page=True),
        _read(2, text="", confidence=0.0, blank_page=False),
        {"page_number": 3, "text": "[Error reading page 3]", "source": "error"},
        {"page_number": 4, "text": "Digital text.", "source": "direct", "ocr_confidence": 100.0},
    ]
    pages = [_page(n) for n in range(1, 5)]
    mark_ocr_problems(pages, sources)

    assert [p.get("ocr_problem") for p in pages] == [None, "ocr_no_text", "ocr_failed", None]


def test_cleaning_the_read_text_keeps_the_confidence():
    cleaned = clean_ocr_and_deduplicate_pages([_read(1, confidence=30.0)])["pages"]
    pages = [_page(1)]
    mark_ocr_problems(pages, cleaned)

    assert pages[0]["ocr_problem"] == "ocr_low_confidence"


def test_pdf_defects_are_named_and_approval_does_not_hide_them():
    pages = [_page(1, review_approved=True), _page(2), _page(3, translated_text="")]
    pdf = {"missing_text_pages": [1], "truncated_pages": [1, 2], "very_small_type_pages": [2]}

    rows = build_defect_map(pages, pdf)

    assert [(r["page_number"], r["tag"]) for r in rows] == [
        (1, "Missing Text"), (2, "Layout Overflow"), (2, "Very Small Type"), (3, "Not Translated"),
    ]
    assert blocking_pages(rows) == [1, 2, 3]


def test_batch_report_keeps_an_unreadable_page_open_and_writes_the_map(tmp_path):
    book = Book("b" * 16, "book.pdf")
    batch = BookBatch(tmp_path, "eng", ["hin"], [book])
    folder = tmp_path / "books" / book.book_id
    folder.mkdir(parents=True)
    batch.save_ocr(folder / "source.pdf", {"pages": [_read(1), _read(2, text="", confidence=0.0)]})
    done = {"literary_polished": True, "proofread_status": "proofread"}
    batch.save_translation(
        book, "hin", [_page(1, **done), _page(2, original_text="", translated_text="", **done)], 0.0
    )

    defects = []
    row = report_row(batch, book, "hin", printed=True, problem="", defects=defects)
    write_report(batch, [row], defects)

    assert (row["status"], row["open_pages"]) == ("needs review", "2")
    saved = (tmp_path / "output" / "defect_map.csv").read_text(encoding="utf-8-sig")
    assert "book.pdf,hin,2,OCR No Text,True" in saved


def test_blank_page_detection():
    page = Image.new("L", (400, 600), 255)
    assert is_blank_page(page)
    ImageDraw.Draw(page).rectangle((50, 50, 350, 120), fill=0)
    assert not is_blank_page(page)
