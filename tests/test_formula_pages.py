"""What a book full of formulas needs: no code in place of formulas, long pages in two parts, no false warnings."""

import json

import pytest

from extractors.index_pages import read_index_page
from services.book_quality_state import why_open
from services.publishing_pipeline import run_literary_copy_editor_pass
from translation.quality_checker import looks_truncated
from translation.script_guard import formula_code

_SOURCE = (
    "The equation above has one solution on the whole interval, and this solution depends on the data without a break.\n\n"
    "We now show that no second solution exists. Suppose that there were two of them and look at their difference.\n\n"
    "This difference solves the same equation without a right side, so that it vanishes in every point of the region."
)
_GOOD = {
    "The equation": "ऊपर दिए गए समीकरण का पूरे अंतराल पर एक ही हल है, और यह हल आँकड़ों पर बिना किसी टूट के निर्भर करता है।",
    "We now": "अब हम दिखाते हैं कि कोई दूसरा हल नहीं है। मान लीजिए कि ऐसे दो हल होते और उनके अंतर को देखिए।",
    "This difference": "यह अंतर दाएँ पक्ष के बिना उसी समीकरण को हल करता है, इसलिए वह क्षेत्र के हर बिंदु पर शून्य हो जाता है।",
}


def _run(transport):
    page = {"page_number": 1, "original_text": _SOURCE, "translated_text": ""}
    result = run_literary_copy_editor_pass(
        [page], source_lang="eng", target_lang="hin", mode="publisher_transcreation", model_name="m", transport_fn=transport
    )
    return result["pages"][0]


def _source_part(payload):
    return payload["messages"][-1]["content"].split("<source_text>\n")[1].split("\n</source_text>")[0]


def _translated(part):
    return "\n\n".join(text for start, text in _GOOD.items() if start in part)


def test_a_page_whose_answer_is_cut_off_is_translated_in_parts():
    asked = []

    def transport(payload):
        part = _source_part(payload)
        asked.append(part)
        if len(part) > 250:
            raise ValueError("reply cut off")
        return _translated(part)

    assert _run(transport)["translated_text"] == "\n\n".join(_GOOD.values())
    assert asked[0] == _SOURCE and all(len(part) < 250 for part in asked[1:])


def test_a_page_with_formula_code_is_asked_for_again_and_never_kept():
    asked = []

    def transport(payload):
        asked.append(json.dumps(payload))
        return _translated(_source_part(payload)) + r" \frac{1}{2}"

    page = _run(transport)
    assert not page["translated_text"] and len(asked) == 2 and "without LaTeX" in asked[1]
    assert "program code" in why_open({**page, "original_text": _SOURCE, "translated_text": "क"})


def test_formula_code_of_the_source_is_no_fault():
    assert formula_code("x = 1/2", r"यहाँ \frac{1}{2} और $x_1$ है") == [r"\frac", "$x_1$"]
    assert formula_code(r"Write \frac{1}{2} for one half", r"आधे के लिए \frac{1}{2} लिखें") == []
    assert formula_code("It costs $5 or $6", "इसका मूल्य $5 या $6 है") == []


def test_dots_that_the_page_has_near_its_end_are_no_cut():
    assert not looks_truncated("श्रेणी इसी तरह आगे चलती रहती है और रुकती नहीं ...", "The series goes on like this and never stops ...\n12\nx")
    assert looks_truncated("श्रेणी इसी तरह आगे चलती रहती है और रुकती ...", "The series goes on like this and then it stops.")


def _page(lines):
    blocks = [
        {
            "type": 0,
            "bbox": (72, y, 300, y + 10),
            "lines": [{"bbox": (72, y, 300, y + 10), "dir": (1, 0), "spans": [{"text": t, "size": 10, "font": "F", "color": 0, "bbox": (72, y, 300, y + 10)}]}],
        }
        for y, t in zip(range(80, 700, 12), lines)
    ]
    return {"width": 612, "height": 792, "blocks": blocks}


@pytest.mark.parametrize("lines", [
    ["a + 8", "b + 2", "c + 4", "d = 9", "e + 6", "f + 1"],
    ["a, 8", "b, 2", "c, 4", "d, 9", "e, 6", "f, 1"],
])  # fmt: skip
def test_a_column_of_formulas_is_no_index(lines):
    assert read_index_page(_page(lines)) is None


def test_an_index_of_words_is_still_found():
    assert read_index_page(_page(["algebra, 8", "boundary, 12", "curve, 4", "domain, 9", "energy, 6", "flux, 1"]))
