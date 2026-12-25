import numpy as np
import pymupdf
import pytest

from config.languages import SUPPORTED_LANGUAGES
from tools.publish_gate import align
from tools.publish_gate.gates import (
    foreign_chars,
    g1_script_purity,
    g10_leftover_latin,
    normalise_numbers,
    run_all,
    visual_block_fragments,
)
from tools.publish_gate.languages import gate_language
from tools.publish_gate.toc_and_bible import _TOC_HEAD_RE, g7_consistency

SENTENCES = {
    "hin": "उसने पुस्तक पढ़ी।",
    "mar": "त्याने पुस्तक वाचले.",
    "ben": "সে বইটি পড়ল।",
    "asm": "তেওঁ কিতাপখন পঢ়িলে।",
    "pan": "ਉਸ ਨੇ ਕਿਤਾਬ ਪੜ੍ਹੀ।",
    "guj": "તેણે પુસ્તક વાંચ્યું.",
    "ori": "ସେ ବହି ପଢ଼ିଲେ।",
    "tam": "அவர் புத்தகம் படித்தார்.",
    "tel": "ఆయన పుస్తకం చదివారు.",
    "kan": "ಅವರು ಪುಸ್ತಕ ಓದಿದರು.",
    "mal": "അവർ പുസ്തകം വായിച്ചു.",
    "urd": "اللہ تعالیٰ ﷺ نے فرمایا: «پڑھو»۔ کیا تم نے سنا؟",
    "eng": "He read the café’s book.",
}


def test_every_language_of_the_app_has_gate_rules():
    assert set(SUPPORTED_LANGUAGES) <= set(SENTENCES)
    assert all(gate_language(code) for code in SUPPORTED_LANGUAGES)
    assert gate_language("ur").code == "urd" and gate_language("urd_Arab").code == "urd"
    assert gate_language("fra") is None


@pytest.mark.parametrize("code", sorted(SENTENCES))
def test_g1_accepts_each_language_in_its_own_script(code):
    assert g1_script_purity(SENTENCES[code], code)["status"] == "PASS"
    assert g1_script_purity(SENTENCES[code] + " 阿", code)["value"] == 1


def test_g1_flags_another_indic_script_and_stray_direction_marks():
    assert not foreign_chars("\ufb01eld", "hin")
    assert foreign_chars("اردو हिन्दी", "urd")
    assert foreign_chars("தமிழ் हिन्दी", "tam")
    assert not foreign_chars("\u200fاردو (Ph.M.)\u200e", "urd")
    assert foreign_chars("\u200fதமிழ்", "tam")


def test_g10_reports_english_words_left_in_urdu_but_not_in_english_output():
    assert g10_leftover_latin("یہ culture ہے (UNESCO)", target_lang="urd")["details"]["top"] == [("culture", 1)]
    assert g10_leftover_latin("a plain English line", target_lang="eng")["status"] == "PASS"


def test_digits_of_urdu_and_tamil_count_as_the_source_numbers():
    assert normalise_numbers("۱۹۰۹ اور ۵۰٬۰۰۰") == ["1909", "50000"]
    assert normalise_numbers("௧௯௦௯ ١٩٣١") == ["1909", "1931"]


def test_sentences_are_divided_and_ended_by_the_marks_of_the_language():
    urdu = align.split_sentences("وہ آیا۔ کیا تم نے دیکھا؟ ہاں۔", "urd")
    assert len(urdu) == 3
    assert len(align.split_sentences("அவர் வந்தார். நான் பார்த்தேன்.", "tam")) == 2
    long = ["یہ ایک ایسا جملہ ہے جس میں کافی الفاظ ہیں۔"]
    assert align.fragments(["A full sentence."], long, {"pairs": []}, "urd") == []
    assert align.fragments(["A full sentence."], [long[0][:-1]], {"pairs": []}, "urd")


def test_bible_terms_are_counted_as_whole_words_in_urdu_without_the_hindi_pronoun_rule():
    bible = {"biographical_honorifics": True, "entries": [{"source": "Lord", "canonical": "رب"}]}
    assert g7_consistency("the Lord", "وہ رب، ہے۔ उसने", bible, "urd")["status"] == "PASS"
    assert g7_consistency("the Lord", "عربی", bible, "urd")["status"] == "FAIL"


def _pdf(path, lines, font="notos"):
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    for i, line in enumerate(lines):
        page.insert_htmlbox(pymupdf.Rect(60, 120 + i * 18, 560, 140 + i * 18), f'<div style="font-size:11pt">{line}</div>')
    doc.save(str(path))
    doc.close()
    return str(path)


def test_urdu_paragraph_with_its_full_stop_is_no_fragment(tmp_path):
    source = _pdf(tmp_path / "en.pdf", ["He came home and then he read the whole book again."])
    words = " ".join(["کتاب"] * 30)
    whole = _pdf(tmp_path / "ur.pdf", [words + "۔"])
    broken = _pdf(tmp_path / "cut.pdf", [words])
    assert visual_block_fragments(source, whole, target_lang="urd") == []
    assert visual_block_fragments(source, broken, target_lang="urd")


def test_urdu_contents_heading_with_a_vowel_mark_is_recognised():
    assert _TOC_HEAD_RE.search("فہرستِ مضامین")


def test_run_all_applies_the_target_language(tmp_path):
    source = _pdf(tmp_path / "en.pdf", ["He read the book in 1909."])
    output = _pdf(tmp_path / "ta.pdf", ["அவர் 1909 இல் புத்தகம் படித்தார்."])

    def embed(texts):
        return np.ones((len(texts), 4), dtype="float32") / 2.0

    tamil = run_all(source, output, embed_fn=embed, run_g11=False, target_lang="tam")
    hindi = run_all(source, output, embed_fn=embed, run_g11=False)
    assert tamil["gates"]["G1"]["status"] == "PASS" and hindi["gates"]["G1"]["status"] == "FAIL"
    unknown = run_all(source, output, embed_fn=embed, run_g11=False, target_lang="fra")
    assert {unknown["gates"][g]["status"] for g in ("G1", "G2", "G3", "G6", "G10")} == {"PENDING"}


def test_export_verdict_passes_the_target_language_on(tmp_path):
    from services.publish_gate_enforcer import evaluate_publish_gates_for_export

    source = _pdf(tmp_path / "en.pdf", ["He read the book."])
    output = _pdf(tmp_path / "ur.pdf", ["اس نے کتاب پڑھی۔"])
    verdict = evaluate_publish_gates_for_export(
        source_pdf_path=source, output_pdf_path=output, target_lang="urd",
        embed_fn=lambda texts: np.ones((len(texts), 4), dtype="float32") / 2.0,
    )  # fmt: skip
    assert verdict["report"]["target_lang"] == "urd" and "G1" not in verdict["failing_gates"]
