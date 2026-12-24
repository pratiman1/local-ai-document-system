"""Edition details: ISBN, the copyright page, page labels, EPUB package data and the form."""

import io
import zipfile

import pymupdf
import pytest

from exporters.edition_details import add_edition_to_epub, add_edition_to_pdf, find_copyright_page, isbn_barcode_pdf
from exporters.epub3_exporter import build_epub3_bytes, validate_epub_bytes
from services.edition_store import Edition, EditionStore, isbn_digits

EDITION = Edition(
    title="एक कहानी",
    author="A. Writer",
    translator="B. Person",
    publisher="Example House",
    year="2026",
    isbn_print="978-0-306-40615-7",
    isbn_ebook="978-3-16-148410-0",
)


@pytest.mark.parametrize(
    "written, digits",
    [
        ("978-0-306-40615-7", "9780306406157"),
        ("ISBN: 0-306-40615-2", "9780306406157"),
        ("ISBN-13: 978 0 306 40615 7", "9780306406157"),
        ("0-8044-2957-X", "9780804429573"),
        ("978-0-306-40615-8", ""),
        ("0-306-40615-3", ""),
        ("९७८०३०६४०६१५७", ""),
        ("", ""),
    ],
)
def test_isbn(written, digits):
    assert isbn_digits(written) == digits


def test_faults():
    assert EDITION.faults() == []
    assert len(Edition(isbn_print="123", year="26").faults()) == 3
    assert Edition(title="A", isbn_print="9780306406157", isbn_ebook="0-306-40615-2").faults()


def test_store_keeps_each_language_and_customer_apart(tmp_path):
    store = EditionStore(tmp_path / "e.db")
    store.save(EDITION, tenant_id="t1", book_context="b", language="hin")
    assert store.load(tenant_id="t1", book_context="b", language="hin") == EDITION
    tamil = store.load(tenant_id="t1", book_context="b", language="tam")
    assert tamil.publisher == "Example House" and not tamil.isbn_print and not tamil.title and not tamil.translator
    assert store.load(tenant_id="t2", book_context="b", language="hin") == Edition()


def _book() -> bytes:
    doc = pymupdf.open()
    for text in ("Title", "Copyright 1999 Old House\nISBN 0-306-40615-2", "Chapter", "End"):
        doc.new_page(width=420, height=595).insert_text((60, 100), text)
    doc.set_toc([[1, "Chapter", 3]])
    return doc.tobytes()


def test_the_old_copyright_page_is_replaced():
    assert find_copyright_page(_book()) == 2
    made = add_edition_to_pdf(_book(), EDITION, language="hin", replace_page=2)
    with pymupdf.open(stream=made) as doc:
        text = doc[1].get_text()
        assert len(doc) == 4
        assert "Old House" not in text and "0-306-40615-2" not in text.replace("978-0-306-40615-7", "")
        assert "ISBN 978-0-306-40615-7 (print)" in text and "Translated into Hindi by B. Person" in text
        assert doc.metadata["title"] == "एक कहानी" and doc.metadata["author"] == "A. Writer"


def test_a_new_leaf_keeps_page_numbers_and_right_hand_pages():
    made = add_edition_to_pdf(_book(), EDITION, language="hin")
    with pymupdf.open(stream=made) as doc:
        assert len(doc) == 6 and "ISBN" in doc[1].get_text() and not doc[2].get_text().strip()
        assert [page.get_label() for page in doc] == ["1", "", "", "2", "3", "4"]
        assert doc.get_toc() == [[1, "Chapter", 5]]


def _opf(epub: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(epub)) as book:
        assert book.infolist()[0].filename == "mimetype" and book.infolist()[0].compress_type == zipfile.ZIP_STORED
        return book.read("OEBPS/content.opf").decode()


def test_epub_carries_the_edition():
    segments = [{"id": "1", "chapter": 1, "chapter_title": "एक", "source": "One", "target": "एक"}]
    plain = build_epub3_bytes(segments, title="Working title", language="hi", embed_noto_fonts=False)
    assert "dc:creator" not in _opf(plain)
    made = add_edition_to_epub(plain, EDITION, language="hin")
    opf = _opf(made)
    assert validate_epub_bytes(made)["valid"]
    assert "urn:isbn:9783161484100" in opf and "urn:uuid" not in opf and "Working title" not in opf
    assert opf.count("<dc:title") == 1 and ">hi</dc:language>" in opf
    assert ">trl</" in opf and "Example House" in opf
    # Entering the details again does not pile them up.
    assert _opf(add_edition_to_epub(made, EDITION, language="hin")).count("marc:relators") == 2


def test_epub_without_isbn_keeps_its_identifier():
    plain = build_epub3_bytes([], title="T", embed_noto_fonts=False)
    assert "urn:uuid" in _opf(add_edition_to_epub(plain, Edition(title="New"), language="hin"))


def test_barcode():
    with pymupdf.open(stream=isbn_barcode_pdf("978-0-306-40615-7")) as doc:
        assert "780306\n406157" in doc[0].get_text()
        assert all(font[1] != "n/a" for font in doc[0].get_fonts())
    with pytest.raises(ValueError):
        isbn_barcode_pdf("978-0-306-40615-8")


def _panel_app(folder: str, pdf_path: str) -> None:
    from pathlib import Path

    import streamlit as st

    from services.edition_ui import render_edition_panel

    render_edition_panel(
        st, file_bytes=Path(pdf_path).read_bytes(), filename="book.pdf", tenant_id="t", book_context="b",
        language="hin", storage_dir=Path(folder), key="k",
    )


def test_form_and_print_file(tmp_path):
    from streamlit.testing.v1 import AppTest

    pdf = tmp_path / "b.pdf"
    pdf.write_bytes(_book())
    app = AppTest.from_function(_panel_app, args=(str(tmp_path), str(pdf)), default_timeout=30).run()
    app.toggle(key="k_edition_open").set_value(True).run()
    app.text_input(key="k_edition_title").set_value("एक कहानी")
    app.text_input(key="k_edition_isbn_print").set_value("978-0-306-40615-8")
    app.button[0].click().run()
    assert "not valid" in app.error[0].value
    app.text_input(key="k_edition_isbn_print").set_value("978-0-306-40615-7")
    app.button[0].click().run()
    assert not app.error and "Replace page 2" in app.radio(key="k_copyright_choice").value
    app.button(key="k_make_print").click().run()
    assert not app.exception and not app.error
    made = app.session_state["k_print_file"][1]
    with pymupdf.open(stream=made.pdf_bytes) as doc:
        assert "ISBN 978-0-306-40615-7" in doc[1].get_text()


def test_title_in_an_indian_script_can_be_searched():
    from services.edition_store import Edition

    edition = Edition(title="पुस्तकों का वर्गीकरण", publisher="हिन्दी प्रकाशन", year="2026", copyright_holder="हिन्दी न्यास",
                      rights="All rights reserved.")  # fmt: skip
    with pymupdf.open(stream=add_edition_to_pdf(_book(), edition, language="hin", replace_page=2)) as doc:
        text = " ".join(doc[1].get_text().split())
        for part in ("पुस्तकों का वर्गीकरण", "Published by हिन्दी प्रकाशन", "© हिन्दी न्यास", "All rights reserved."):
            assert part in text, text
