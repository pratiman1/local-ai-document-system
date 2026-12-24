"""
services/edition_ui.py
----------------------
The last step before a book leaves the house: edition details with ISBN, the copyright page, the e-book package
data, the barcode and the file for the printer. Shown under the preview of a finished PDF or EPUB.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Optional

from exporters.edition_details import add_edition_to_epub, add_edition_to_pdf, find_copyright_page, isbn_barcode_pdf
from exporters.print_ready import PDF_X1A, PDF_X4, build_print_file
from services.edition_store import Edition, EditionStore, isbn_digits

_FIELDS = {
    "title": ("Title in this language", ""),
    "subtitle": ("Subtitle", ""),
    "author": ("Author", ""),
    "translator": ("Translator", ""),
    "publisher": ("Publisher", ""),
    "place": ("Place", "New Delhi"),
    "edition": ("Edition", "First edition"),
    "year": ("Year", "2026"),
    "isbn_print": ("ISBN, print", "978-..."),
    "isbn_ebook": ("ISBN, e-book", "978-..."),
    "copyright_holder": ("Copyright of the original", "Year and name"),
    "translation_copyright_holder": ("Copyright of the translation", "Name"),
    "original_title": ("Original title", ""),
    "original_publisher": ("Original publisher", ""),
    "printer": ("Printer", ""),
    "rights": ("Rights statement", ""),
}
_PAPERS = {"uncoated": "Uncoated white (most text pages)", "coated": "Coated (art paper)"}
_STANDARDS = {PDF_X4: "PDF/X-4 (current presses)", PDF_X1A: "PDF/X-1a (older presses)"}
_KEEP_PAGES = "Leave the pages as they are"
_ADD_LEAF = "Add a new leaf after page 1"


def _edition_form(st: Any, store: EditionStore, place: dict, key: str) -> Edition:
    saved = store.load(**place)
    with st.form(f"{key}_edition_form"):
        columns = st.columns(2)
        values = {
            name: columns[i % 2].text_input(
                label, value=getattr(saved, name), placeholder=hint or None, key=f"{key}_edition_{name}"
            )
            for i, (name, (label, hint)) in enumerate(_FIELDS.items())
        }
        if st.form_submit_button("Save edition details", type="primary"):
            entered = Edition(**{name: str(value or "").strip() for name, value in values.items()})
            faults = entered.faults()
            if faults:
                for fault in faults:
                    st.error(fault)
            else:
                store.save(entered, **place)
                saved = entered
                st.success("Saved. Every export of this edition can use these details.")
    return saved


def _copyright_page_choice(st: Any, file_bytes: bytes, fingerprint: str, key: str) -> tuple[Optional[int], bool]:
    """(page to replace, whether a page is written at all)"""
    found_key = f"{key}_copyright_page_{fingerprint}"
    if found_key not in st.session_state:
        st.session_state[found_key] = find_copyright_page(file_bytes)
    found = st.session_state[found_key]
    replace = f"Replace page {found}, the copyright page of the original" if found else None
    choice = st.radio(
        "Copyright page",
        [option for option in (replace, _ADD_LEAF, _KEEP_PAGES) if option],
        key=f"{key}_copyright_choice",
        help="The original's copyright page states the ISBN and publisher of the original. It must not stay in a new edition.",
    )
    return (found if choice == replace else None), choice != _KEEP_PAGES


def _offer_file(st: Any, *, action: str, name: str, mime: str, make: Callable[[], bytes], settings: tuple, key: str) -> None:
    """A button that makes a file, then one that downloads it, until the settings change."""
    if st.button(action, key=f"{key}_make"):
        try:
            st.session_state[key] = (settings, make())
        except Exception as error:
            st.session_state.pop(key, None)
            st.error(f"The file could not be made: {error}")
    made_for, data = st.session_state.get(key, (None, None))
    if data is not None and made_for == settings:
        st.download_button(f"Download {name}", data=data, file_name=name, mime=mime, on_click="ignore", key=f"{key}_download")


def render_edition_panel(
    st: Any,
    *,
    file_bytes: bytes,
    filename: str,
    tenant_id: str,
    book_context: str,
    language: str,
    storage_dir: Path,
    key: str,
) -> None:
    kind = Path(filename).suffix.lower()
    if kind not in (".pdf", ".epub") or not (tenant_id and book_context):
        return
    stem = Path(filename).stem
    fingerprint = hashlib.sha256(file_bytes).hexdigest()[:16]
    if not st.toggle("Edition details, ISBN and print file", key=f"{key}_edition_open"):
        return
    with st.container(border=True):
        store = EditionStore(Path(storage_dir) / "book_editions.db")
        place = {"tenant_id": tenant_id, "book_context": book_context, "language": language}
        edition = _edition_form(st, store, place, key)
        ready = not edition.faults()
        if not ready:
            st.caption("Save at least the title to add these details to the book.")

        if kind == ".epub":
            if ready:
                if not edition.isbn_ebook:
                    st.caption("No e-book ISBN is entered. The file keeps its present identifier.")
                st.caption("The original's copyright page stays in the text of the e-book. Please check it in the Studio.")
                _offer_file(
                    st,
                    action="Make the e-book with these details",
                    name=f"{stem}_edition.epub",
                    mime="application/epub+zip",
                    make=lambda: add_edition_to_epub(file_bytes, edition, language=language),
                    settings=(fingerprint, edition),
                    key=f"{key}_edition_epub",
                )
            return

        replace_page, write_page = None, False
        if ready:
            replace_page, write_page = _copyright_page_choice(st, file_bytes, fingerprint, key)
        if ready and edition.isbn_print and isbn_digits(edition.isbn_print):
            st.download_button(
                "Download ISBN barcode for the back cover",
                data=isbn_barcode_pdf(edition.isbn_print),
                file_name=f"{isbn_digits(edition.isbn_print)}_barcode.pdf",
                mime="application/pdf",
                on_click="ignore",
                key=f"{key}_barcode",
            )

        def with_details() -> bytes:
            if not ready:
                return file_bytes
            return add_edition_to_pdf(
                file_bytes, edition, language=language, replace_page=replace_page, add_page=write_page
            )

        if ready:
            _offer_file(
                st,
                action="Make the PDF with these details",
                name=f"{stem}_edition.pdf",
                mime="application/pdf",
                make=with_details,
                settings=(fingerprint, edition, replace_page, write_page),
                key=f"{key}_edition_pdf",
            )

        st.markdown("**File for the printer**")
        st.caption("Ask the printer which standard and paper they want. Colors change a little when they become ink.")
        columns = st.columns(2)
        paper = columns[0].selectbox("Paper", list(_PAPERS), format_func=_PAPERS.get, key=f"{key}_paper")
        standard = columns[1].selectbox("Standard", list(_STANDARDS), format_func=_STANDARDS.get, key=f"{key}_standard")
        bleed = columns[0].number_input("Bleed in mm", 0.0, 10.0, 3.0, 0.5, key=f"{key}_bleed")
        marks = columns[1].checkbox("Crop marks", value=True, key=f"{key}_marks")
        without_cover = columns[1].checkbox(
            "Leave out page 1 (the cover is printed separately)", value=False, key=f"{key}_without_cover"
        )
        settings = (fingerprint, edition, replace_page, write_page, paper, standard, bleed, marks, without_cover)
        result_key = f"{key}_print_file"
        if st.button("Make the print file", key=f"{key}_make_print"):
            with st.spinner("Preparing the pages for print. A scanned book takes a few minutes."):
                try:
                    made = build_print_file(
                        with_details(),
                        title=edition.title or stem,
                        paper=paper,
                        standard=standard,
                        bleed_mm=bleed,
                        marks=marks,
                        leave_out=(1,) if without_cover else (),
                    )
                    st.session_state[result_key] = (settings, made)
                except Exception as error:
                    st.session_state.pop(result_key, None)
                    st.error(f"The print file could not be made: {error}")
        made_for, made = st.session_state.get(result_key, (None, None))
        if made_for != settings or made is None:
            return
        width, height = made.trim_mm
        st.write(f"{made.page_count} pages, {width:g} x {height:g} mm after cutting, {made.standard}.")
        for problem in made.problems:
            st.error(problem)
        for note in made.notes:
            st.warning(note)
        st.caption("Have the printer check the file, or run Preflight in Adobe Acrobat, before the first print run.")
        st.download_button(
            "Download print file",
            data=made.pdf_bytes,
            file_name=f"{stem}_print.pdf",
            mime="application/pdf",
            type="primary",
            on_click="ignore",
            key=f"{key}_print_download",
        )
