"""tools/release_book_check.py: what counts as worse, saving a case, and one real export (no AI)."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from tools import release_book_check as check

ROOT = Path(__file__).resolve().parent.parent

GOOD = {**{flag: [] for flag in check.PAGE_FLAGS}, "pipe_characters": 0, "bottom_margin_pages": 1,
        "translation_shown": 1000, "translation_saved": 1000}


def test_same_or_better_output_passes():
    live = {**GOOD, "table_mismatch_pages": [2], "pipe_characters": 4}
    assert check.worse(live, GOOD) == []
    assert check.worse(GOOD, {**GOOD, "translation_shown": 995}) == []


@pytest.mark.parametrize("change", [
    {"table_mismatch_pages": [3]},
    {"missing_text_pages": [1]},
    {"very_small_type_pages": [1]},
    {"pipe_characters": 1},
    {"bottom_margin_pages": 2},
    {"translation_shown": 900},
])
def test_each_kind_of_damage_fails(change):
    assert len(check.worse(GOOD, {**GOOD, **change})) == 1


def test_leftover_source_text_and_repeats_do_not_count_as_translation():
    pages = [{"translated_text": "कोशिका | 1839"}]
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 100), "1839 1839 cell | cell")
        found = check.inspect_pdf(doc.tobytes(), pages)
    assert found["translation_shown"] == 4  # the year once; the English is not part of the saved translation
    assert found["pipe_characters"] == 1


def test_parse_pages():
    assert check.parse_pages("13-15, 281") == [13, 14, 15, 281]


def _book(tmp_path: Path):
    pdf, editable = tmp_path / "book.pdf", tmp_path / "editable.json"
    with fitz.open() as doc:
        for number in (1, 2, 3):
            doc.new_page().insert_text((72, 100), f"This is page number {number} of the book.", fontsize=12)
        doc.save(pdf)
    pages = [{"page_number": n, "translated_text": f"यह पुस्तक का पृष्ठ {n} है।"} for n in (1, 2, 3)]
    editable.write_text(json.dumps({"pages": pages}, ensure_ascii=False), encoding="utf-8")
    return pdf, editable


def test_add_case_keeps_only_the_chosen_pages_and_renumbers_them(tmp_path):
    pdf, editable = _book(tmp_path)
    case = check.add_case(tmp_path / "cases", "two", pdf, editable, "2-3", "eng", "hin")
    with fitz.open(case / "source.pdf") as sample:
        assert sample.page_count == 2
    pages = json.loads((case / "pages.json").read_text(encoding="utf-8"))
    assert [p["page_number"] for p in pages] == [1, 2]
    assert "2" in pages[0]["translated_text"]
    with pytest.raises(ValueError):
        check.add_case(tmp_path / "cases", "bad", pdf, editable, "9", "eng", "hin")


def test_no_cases_does_not_block(tmp_path, capsys):
    assert check.compare(tmp_path / "none", ROOT, ROOT) == 0
    assert "NOT checked" in capsys.readouterr().out


def test_real_export_of_the_same_code_passes(tmp_path, capsys):
    pdf, editable = _book(tmp_path)
    check.add_case(tmp_path / "cases", "plain", pdf, editable, "", "eng", "hin")
    assert check.compare(tmp_path / "cases", ROOT, ROOT) == 0, capsys.readouterr().out
    assert "1 of 1 case(s) passed, 0 not compared" in capsys.readouterr().out


def test_an_export_cannot_write_to_the_release_data(tmp_path):
    """The code runs from a copy, so what it writes beside itself never reaches the server's data."""
    pdf, editable = _book(tmp_path)
    case = check.add_case(tmp_path / "cases", "plain", pdf, editable, "1", "eng", "hin")
    release = tmp_path / "release"
    (release / "exporters").mkdir(parents=True)
    (release / "storage").mkdir()
    (release / "storage" / "keep").write_text("live data")
    (release / "exporters" / "__init__.py").write_text("")
    (release / "exporters" / "universal_exact_exporter.py").write_text(
        "from pathlib import Path\n"
        "def export_exact_pdf_copy(data, **_):\n"
        "    (Path(__file__).resolve().parents[1] / 'storage' / 'keep').write_text('overwritten')\n"
        "    return {'bytes': data}\n"
    )

    check.run_measure(release, case, 60)

    assert (release / "storage" / "keep").read_text() == "live data"


def test_a_release_that_cannot_export_is_refused(tmp_path):
    pdf, editable = _book(tmp_path)
    check.add_case(tmp_path / "cases", "plain", pdf, editable, "1", "eng", "hin")
    broken = tmp_path / "broken"
    (broken / "exporters").mkdir(parents=True)
    (broken / "exporters" / "__init__.py").write_text("")
    (broken / "exporters" / "universal_exact_exporter.py").write_text("raise RuntimeError('broken release')\n")
    assert check.compare(tmp_path / "cases", ROOT, broken) == 1
