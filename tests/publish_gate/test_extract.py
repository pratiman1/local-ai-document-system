import pymupdf

from tools.publish_gate import extract


def _book(path, pages):
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page(width=400, height=600)
        page.insert_text((50, 200), f"Page {n + 1} of the book.", fontsize=11)
        page.draw_line((50, 500), (200, 500), width=0.5)
    doc.save(str(path))
    doc.close()
    return str(path)


def test_a_long_file_read_in_several_processes_gives_the_same_pages(tmp_path):
    path = _book(tmp_path / "long.pdf", 7)
    assert extract._read_in_processes(path, 7, 3) == extract._read_range(path, 0, 7)


def test_every_gate_reads_a_file_once(tmp_path, monkeypatch):
    path = _book(tmp_path / "short.pdf", 2)
    calls = []
    read = extract._read_range
    monkeypatch.setattr(extract, "_read_range", lambda *a: calls.append(a) or read(*a))
    extract.load_spans(path), extract.full_text(path), extract.body_text(path)
    assert extract.page_rules(path)[1] and extract.page_sizes(path)[2] == (400.0, 600.0)
    assert len(calls) == 1


def test_a_changed_file_is_read_again(tmp_path):
    path = _book(tmp_path / "book.pdf", 1)
    assert "Page 1" in extract.full_text(path)
    _book(tmp_path / "book.pdf", 3)
    assert "Page 3" in extract.full_text(path)


def test_pages_are_read_one_by_one_if_a_reader_process_fails(tmp_path, monkeypatch):
    path = _book(tmp_path / "fallback.pdf", extract._PARALLEL_FROM_PAGES)
    monkeypatch.setattr(extract.os, "cpu_count", lambda: 4)

    def broken(*args):
        raise RuntimeError("no reader")

    monkeypatch.setattr(extract, "_read_in_processes", broken)
    assert len(extract.read_pages(path)) == extract._PARALLEL_FROM_PAGES


def test_text_that_runs_into_the_bottom_band_is_read_and_folios_are_not(tmp_path):
    path = tmp_path / "low.pdf"
    doc = pymupdf.open()
    for n in range(4):
        page = doc.new_page(width=400, height=600)
        page.insert_text((50, 30), "Head of the chapter", fontsize=11)
        page.insert_text((50, 200), f"Sentence {n + 1} in the middle.", fontsize=11)
        if n == 2:
            page.insert_text((50, 570), "This line ran long and is still part of the book.", fontsize=11)
        page.insert_text((50, 590), f"Running foot {n + 1}" if n < 3 else "iv", fontsize=9)
        page.insert_text((300, 590), str(n + 1), fontsize=9)
    doc.save(str(path))
    doc.close()
    text = extract.body_text(str(path))
    assert "ran long and is still part of the book." in text
    assert "Running foot" not in text and "Head of" not in text and "iv" not in text.split()
    assert text.endswith("Sentence 4 in the middle.")  # no folio follows the last page's text
    assert "Sentence 4 in the middle." in extract.body_text(str(path), exclude_pages={3})
    assert "ran long" not in extract.body_text(str(path), exclude_pages={3})
