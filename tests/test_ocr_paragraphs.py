"""Text read from a scan keeps its paragraphs and list items, and no sentence is cut at a line end."""

from ocr.tesseract_engine import _text_with_paragraphs


def _words(*lines):
    """Each line is ((block, paragraph), line number, top, text)."""
    return [(para, number, top, 25, word) for para, number, top, text in lines for word in text.split()]


def test_wrapped_lines_are_joined_and_paragraphs_kept():
    text = _text_with_paragraphs(_words(
        (("1", "1"), "1", 0, "The boats stayed tied for many weeks while the village waited pati-"),
        (("1", "1"), "2", 46, "ently for the water to go down."),
        (("1", "2"), "1", 92, "Nobody knew when the rain"),
        (("1", "2"), "2", 138, "would stop."),
    ))

    assert text == (
        "The boats stayed tied for many weeks while the village waited patiently for the water to go down."
        "\n\nNobody knew when the rain would stop."
    )


def test_a_wide_gap_starts_a_paragraph_when_tesseract_reports_one_block():
    one = ("1", "1")
    text = _text_with_paragraphs(_words(
        (one, "1", 0, "THE RIVER BOOK"),
        (one, "2", 140, "The river was high"),
        (one, "3", 186, "that year."),
        (one, "4", 232, "The boats stayed."),
        (one, "5", 350, "• Twelve were tied up."),
        (one, "6", 396, "• Three were lost."),
    ))

    assert text.split("\n\n") == [
        "THE RIVER BOOK",
        "The river was high that year. The boats stayed.",
        "• Twelve were tied up.\n• Three were lost.",
    ]


def test_evenly_double_spaced_lines_stay_one_paragraph():
    one = ("1", "1")
    text = _text_with_paragraphs(_words(*[(one, str(n), n * 90, "and so on") for n in range(5)]))

    assert "\n" not in text


def test_no_words_gives_no_text():
    assert _text_with_paragraphs([]) == ""
