"""Long words may be divided between written syllables, and the text itself must stay as it was saved."""

import pymupdf
import pytest

from exporters.hyphenation import syllables, with_break_points
from exporters.universal_exact_exporter import export_exact_pdf_copy


@pytest.mark.parametrize(
    "word",
    ["अ|न्त|र्रा|ष्ट्री|य|क|र|ण", "வி|டு|த|லைப்|போ|ராட்|டத்|தின்", "പ്ര|വർ|ത്ത|ന|ങ്ങ|ളി|ലൂ|ടെ", "ప్ర|జా|స్వా|మ్య|బ|ద్ధం|గా",
     "ಸ್ವಾ|ತಂ|ತ್ರ್ಯ|ಹೋ|ರಾ|ಟ|ಗಾ|ರ|ರು", "প্রা|তি|ষ্ঠা|নি|ক|ভা|বে", "ਸੁ|ਤੰ|ਤ|ਰ|ਤਾ", "આં|ત|ર|રા|ષ્ટ્રી|ય|ક|ર|ણ"],
)
def test_words_are_divided_between_written_syllables(word):
    assert syllables(word.replace("|", "")) == word.split("|")


def test_which_words_are_divided_and_how():
    # Two syllables stay before the break and at least two after it.
    assert with_break_points("విడిపోయినప్పటికీ", "tel", 32) == "విడి\u00adపో\u00adయి\u00adన\u00adప్ప\u00adటికీ"
    # Tamil and Malayalam are printed without a hyphen.
    assert "\u00ad" not in with_break_points("விடுதலைப்போராட்டத்தின்", "tam", 32)
    assert "\u200b" in with_break_points("விடுதலைப்போராட்டத்தின்", "tam", 32)
    # Hindi words are only divided in narrow columns, short words and other scripts never.
    assert with_break_points("अन्तर्राष्ट्रीयकरण", "hin", 32) == "अन्तर्राष्ट्रीयकरण"
    assert "\u00ad" in with_break_points("अन्तर्राष्ट्रीयकरण", "hin", 15)
    assert with_break_points("नगर internationalization بین‌الاقوامی", "hin", 15) == "नगर internationalization بین‌الاقوامی"


def test_divided_words_are_still_found_whole_in_the_pdf():
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=500)
    page.insert_textbox((60, 60, 240, 300), "The movement brought the people of the towns together. " * 7, fontsize=11, align=3)
    sentence = "സ്വാതന്ത്ര്യസമരകാലത്തെ പ്രവർത്തനങ്ങളിലൂടെ ജനങ്ങൾക്കിടയിൽ ഐക്യബോധം ഉണ്ടായി. "

    result = export_exact_pdf_copy(
        doc.tobytes(), translated_pages=[{"page_number": 1, "translated_text": sentence * 4}], target_lang="mal"
    )

    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        text = out[0].get_text()
    assert "\u200b" not in text and "\u00ad" not in text
    assert text.count("പ്രവർത്തനങ്ങളിലൂടെ") == 4
