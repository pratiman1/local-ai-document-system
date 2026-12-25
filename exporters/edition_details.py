"""
exporters/edition_details.py
----------------------------
Puts the details of an edition into the finished book: the copyright page and properties of the PDF, the
package data of the EPUB, and the ISBN barcode for the back cover.
"""

from __future__ import annotations

import io
import re
import zipfile
from html import escape, unescape
from typing import Dict, List, Optional, Tuple

import pymupdf
from lxml import etree

from exporters.book_navigation import language_tag
from exporters.layout_math import _stamp_htmlbox_with_exact_unicode
from exporters.print_ready import embed_standard_fonts
from services.edition_store import Edition, isbn_digits

_ISBN = re.compile(r"\bISBN\b|\b97[89][-\s]?\d", re.IGNORECASE)
_RIGHTS = re.compile(
    r"©|\(c\)\s*\d{4}|copyright|all rights reserved|कॉपीराइट|सर्वाधिकार|कॉपीराईट|কপিরাইট|সর্বস্বত্ব|કૉપિરાઇટ|ਕਾਪੀਰਾਈਟ"
    r"|பதிப்புரிமை|కాపీరైట్|ಹಕ್ಕುಸ್ವಾಮ್ಯ|പകർപ്പവകാശ|କପିରାଇଟ|جملہ حقوق",
    re.IGNORECASE,
)
_LANGUAGE_NAMES = {
    "hi": "Hindi", "mr": "Marathi", "ne": "Nepali", "sa": "Sanskrit", "bn": "Bengali", "as": "Assamese", "pa": "Punjabi",
    "gu": "Gujarati", "or": "Odia", "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam", "ur": "Urdu",
    "ar": "Arabic", "fr": "French", "de": "German", "es": "Spanish", "en": "English",
}
_OPF, _DC, _NCX = "http://www.idpf.org/2007/opf", "http://purl.org/dc/elements/1.1/", "http://www.daisy.org/z3986/2005/ncx/"
_XML = etree.XMLParser(resolve_entities=False, no_network=True)


def find_copyright_page(pdf_bytes: bytes) -> Optional[int]:
    """The number of the page near the front that states the rights or ISBN of the old edition."""
    best: Tuple[int, Optional[int]] = (0, None)
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for number in range(min(12, len(doc))):
            text = doc[number].get_text()
            score = 2 * bool(_ISBN.search(text)) + bool(_RIGHTS.search(text))
            if len(text) < 4000 and score > best[0]:
                best = (score, number + 1)
    return best[1]


def _copyright_page_html(edition: Edition, language: str) -> str:
    into = _LANGUAGE_NAMES.get(language_tag(language), "")
    groups: List[List[str]] = [
        [f"<b>{escape(edition.title)}</b>", escape(edition.subtitle)],
        [
            f"By {escape(edition.author)}" if edition.author else "",
            f"Translated {f'into {into} ' if into else ''}by {escape(edition.translator)}" if edition.translator else "",
        ],
        [
            escape(", ".join(v for v in (edition.edition, edition.year) if v)),
            f"Published by {escape(', '.join(v for v in (edition.publisher, edition.place) if v))}" if edition.publisher else "",
        ],
        [
            f"Originally published as <i>{escape(edition.original_title)}</i>"
            f"{f' by {escape(edition.original_publisher)}' if edition.original_publisher else ''}"
            if edition.original_title
            else ""
        ],
        [
            f"Copyright © {escape(edition.copyright_holder)}" if edition.copyright_holder else "",
            f"Translation copyright © {escape(' '.join(v for v in (edition.year, edition.translation_copyright_holder) if v))}"
            if edition.translation_copyright_holder
            else "",
        ],
        [escape(edition.rights)],
        [
            f"ISBN {escape(_plain_isbn(edition.isbn_print))} (print)" if edition.isbn_print else "",
            f"ISBN {escape(_plain_isbn(edition.isbn_ebook))} (e-book)" if edition.isbn_ebook else "",
        ],
        [f"Printed by {escape(edition.printer)}" if edition.printer else ""],
    ]
    filled = ["<br/>".join(line for line in group if line) for group in groups]
    return "".join(f"<p>{group}</p>" for group in filled if group)


def _plain_isbn(isbn: str) -> str:
    """As the publisher divided it with hyphens, or else the bare digits."""
    text = re.sub(r"^\s*ISBN(?:-1[03])?:?\s*", "", isbn, flags=re.IGNORECASE).strip()
    return text if len(isbn_digits(text)) == 13 and re.match(r"97[89]", text) else isbn_digits(text)


def _draw_copyright_page(page: pymupdf.Page, edition: Edition, language: str) -> None:
    size = max(7.0, min(10.0, page.rect.width / 48))
    css = f"* {{font-family: serif; font-size: {size:.1f}pt; line-height: 1.35;}} p {{margin: 0 0 {size:.1f}pt 0;}}"
    html = _copyright_page_html(edition, language)
    side, end = page.rect.width * 0.14, page.rect.height * 0.12
    box = pymupdf.Rect(side, end, page.rect.width - side, page.rect.height - end)
    groups = re.findall(r"<p>.*?</p>", html, re.DOTALL)
    heights = []
    with pymupdf.open() as trial:
        for group in groups:
            sheet = trial.new_page(width=page.rect.width, height=page.rect.height)
            spare, _ = sheet.insert_htmlbox(box, group, css=css)
            heights.append(box.height - max(0.0, spare) + 1.0)
    # It stands at the foot of the page, as in most books.
    top = max(box.y0, box.y1 - sum(heights))
    fit = min(1.0, box.height / max(1.0, sum(heights)))
    for group, height in zip(groups, heights):
        place = pymupdf.Rect(box.x0, top, box.x1, top + height * fit)
        top = place.y1
        plain = unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br/>", "\n", group)))
        # Indian and Arabic letters are drawn as on the other pages, so that the title can be searched and copied.
        if not any(ord(c) > 0x24F and c.isalpha() for c in plain) or not _stamp_htmlbox_with_exact_unicode(
            page, place, group, css, plain, scale_low=0.3, target_lang=language
        ):
            page.insert_htmlbox(place, group, css=css)


def _labels_with_leaf(doc: pymupdf.Document, position: int) -> List[Dict]:
    """Page labels after two pages without a number were added at a position. All other pages keep theirs."""
    rules = sorted(doc.get_page_labels(), key=lambda r: r["startpage"]) or [{"startpage": 0, "style": "D", "firstpagenum": 1}]
    before = [dict(r) for r in rules if r["startpage"] < position]
    after = [{**r, "startpage": r["startpage"] + 2} for r in rules if r["startpage"] >= position]
    if before and not any(r["startpage"] == position + 2 for r in after):
        last = before[-1]
        first = int(last.get("firstpagenum") or 1) + position - last["startpage"]
        after.insert(0, {**last, "startpage": position + 2, "firstpagenum": first})
    return [*before, {"startpage": position, "prefix": "", "style": "", "firstpagenum": 1}, *after]


def add_edition_to_pdf(
    pdf_bytes: bytes, edition: Edition, *, language: str, replace_page: Optional[int] = None, add_page: bool = True
) -> bytes:
    """
    Writes the copyright page and the document properties.

    replace_page is the page whose text the new copyright page takes the place of. Without it, a leaf is added
    after the first page: two pages, so that right-hand pages stay right-hand pages.
    """
    faults = edition.faults()
    if faults:
        raise ValueError(" ".join(faults))
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        if replace_page is not None:
            if not 1 <= replace_page <= len(doc):
                raise ValueError(f"The book has no page {replace_page}.")
            page = doc[replace_page - 1]
            if page.rotation:
                page.set_rotation(0)
            for key, value in {"Contents": "null", "Annots": "null", "Resources": "<<>>"}.items():
                doc.xref_set_key(page.xref, key, value)
            _draw_copyright_page(doc[replace_page - 1], edition, language)
        elif add_page:
            position = min(1, len(doc))
            labels = _labels_with_leaf(doc, position)
            size = doc[0].rect
            for _ in range(2):
                doc.new_page(position, width=size.width, height=size.height)
            # On the back of the page before it: the new leaf's first page follows page 1.
            _draw_copyright_page(doc[position], edition, language)
            doc.set_page_labels(labels)
        doc.set_metadata(
            {
                **{k: v for k, v in (doc.metadata or {}).items() if k in ("creator", "producer", "creationDate")},
                "title": ": ".join(v for v in (edition.title, edition.subtitle) if v),
                "author": edition.author,
                "subject": f"ISBN {_plain_isbn(edition.isbn_ebook or edition.isbn_print)}"
                if edition.isbn_ebook or edition.isbn_print
                else "",
                "keywords": edition.publisher,
            }
        )
        doc.set_language(language_tag(language))
        return doc.tobytes(garbage=3, deflate=True)


def add_edition_to_epub(epub_bytes: bytes, edition: Edition, *, language: str) -> bytes:
    """Writes title, people, publisher, language and ISBN into the package data that shops and readers use."""
    faults = edition.faults()
    if faults:
        raise ValueError(" ".join(faults))
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as book:
        files = {item.filename: book.read(item) for item in book.infolist() if not item.is_dir()}
    container = etree.fromstring(files["META-INF/container.xml"], _XML)
    opf_name = container.find(".//{*}rootfile").get("full-path")
    package = etree.fromstring(files[opf_name], _XML)
    identifier = _set_package_data(
        package, edition, language_tag(language), keep_identifier="META-INF/encryption.xml" in files
    )
    files[opf_name] = etree.tostring(package, xml_declaration=True, encoding="UTF-8")
    for name in [n for n in files if n.lower().endswith(".ncx")]:
        contents = etree.fromstring(files[name], _XML)
        for meta in contents.iter(f"{{{_NCX}}}meta"):
            if meta.get("name") == "dtb:uid" and identifier:
                meta.set("content", identifier)
        title = contents.find(f"{{{_NCX}}}docTitle/{{{_NCX}}}text")
        if title is not None:
            title.text = edition.title
        files[name] = etree.tostring(contents, xml_declaration=True, encoding="UTF-8")

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as book:
        # Readers recognise an EPUB by this first, uncompressed file.
        book.writestr("mimetype", b"application/epub+zip", zipfile.ZIP_STORED)
        for name, data in files.items():
            if name != "mimetype":
                book.writestr(name, data)
    return output.getvalue()


def _set_package_data(package: etree._Element, edition: Edition, language: str, *, keep_identifier: bool) -> str:
    """Returns the new unique identifier of the book, or nothing if the old one stays."""
    metadata = package.find(f"{{{_OPF}}}metadata")
    old_unique = package.get("unique-identifier")
    is_epub3 = str(package.get("version") or "").startswith("3")
    isbn = isbn_digits(edition.isbn_ebook)
    # Encrypted fonts are locked with the old identifier.
    new_unique = f"urn:isbn:{isbn}" if isbn and not keep_identifier else ""

    dropped_ids = set()

    def drop(tag: str) -> None:
        for element in metadata.findall(f"{{{_DC}}}{tag}"):
            if tag == "identifier" and element.get("id") == old_unique and not new_unique:
                continue
            dropped_ids.add(element.get("id"))
            metadata.remove(element)

    def add(tag: str, text: str, **attributes: str) -> None:
        if text:
            element = etree.SubElement(metadata, f"{{{_DC}}}{tag}", attributes)
            element.text = text

    def role(identifier: str, code: str) -> None:
        if is_epub3 and metadata.find(f"{{{_DC}}}*[@id='{identifier}']") is not None:
            meta = etree.SubElement(metadata, f"{{{_OPF}}}meta", refines=f"#{identifier}", property="role", scheme="marc:relators")
            meta.text = code

    if isbn:
        drop("identifier")
        add("identifier", new_unique or f"urn:isbn:{isbn}", id=(old_unique or "bookid") if new_unique else "edition-isbn")
    given = {
        "title": edition.title,
        "language": language,
        "creator": edition.author,
        "contributor": edition.translator,
        "publisher": edition.publisher,
        "date": edition.year,
        "rights": " ".join(
            v
            for v in (f"© {edition.copyright_holder}." if edition.copyright_holder else "", edition.rights)
            if v
        ),
    }
    for tag, value in given.items():
        if value:
            drop(tag)
            opf = {} if is_epub3 or tag not in ("creator", "contributor") else {f"{{{_OPF}}}role": "aut" if tag == "creator" else "trl"}
            add(tag, f"{value}: {edition.subtitle}" if tag == "title" and edition.subtitle else value, id=f"edition-{tag}", **opf)
    dropped_ids.discard(None)
    if new_unique:
        dropped_ids.discard(old_unique)
    for meta in metadata.findall(f"{{{_OPF}}}meta"):
        if (meta.get("refines") or "").lstrip("#") in dropped_ids:
            metadata.remove(meta)
    role("edition-creator", "aut")
    role("edition-contributor", "trl")
    if new_unique and not old_unique:
        package.set("unique-identifier", "bookid")
    return new_unique


def isbn_barcode_pdf(isbn: str) -> bytes:
    """The EAN-13 barcode of an ISBN at full size, in black ink only, for the back cover."""
    from reportlab.graphics import renderPDF
    from reportlab.graphics.barcode.eanbc import Ean13BarcodeWidget
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib.colors import CMYKColor
    from reportlab.pdfgen.canvas import Canvas

    digits = isbn_digits(isbn)
    if not digits:
        raise ValueError("The ISBN is not valid.")
    black, mm = CMYKColor(0, 0, 0, 1), 72 / 25.4
    widget = Ean13BarcodeWidget(digits, barFillColor=black, textColor=black, barWidth=0.33 * mm, barHeight=22.85 * mm)
    x0, y0, x1, y1 = widget.getBounds()
    # Scanners need the white space beside the bars.
    margin, head = 4 * mm, 6 * mm
    width, height = x1 - x0 + 2 * margin, y1 - y0 + margin + head
    drawing = Drawing(width, height)
    drawing.add(widget)
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(width, height))
    renderPDF.draw(drawing, canvas, margin - x0, margin - y0)
    canvas.setFillColor(black)
    canvas.setFont("Helvetica", 9)
    canvas.drawCentredString(width / 2, height - head + 1 * mm, f"ISBN {_plain_isbn(isbn)}")
    canvas.setTitle(f"ISBN {digits}")
    canvas.save()
    with pymupdf.open(stream=buffer.getvalue(), filetype="pdf") as doc:
        embed_standard_fonts(doc)
        return doc.tobytes(garbage=3, deflate=True)
