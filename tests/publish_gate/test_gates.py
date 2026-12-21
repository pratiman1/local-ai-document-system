import pymupdf

from tools.publish_gate import config
from tools.publish_gate.extract import load_spans, page_rules, page_sizes
from tools.publish_gate.gates import (
    foreign_chars,
    g1_script_purity,
    g4_type_size,
    g5_collisions,
    g8_numbers,
    g10_leftover_latin,
    latin_leftovers,
    normalise_numbers,
)


def test_thresholds_are_the_mission_values():
    assert config.BODY_FLOOR_PT == 10.0
    assert config.SMALL_TEXT_FLOOR_PT == 8.0
    assert config.THRESHOLDS["G1"] == 0
    assert config.THRESHOLDS["G4"] == 0
    assert config.THRESHOLDS["G5"] == 0
    assert config.THRESHOLDS["G8"] == 1.0
    assert config.THRESHOLDS["G10"] == 0


def test_g1_flags_cjk_hangul_thai_arabic_polish_and_rtl_marks():
    text = "सामाजिक कार्य 阿 접 ห์ ي ł \u200f"
    cps = {c["codepoint"] for c in foreign_chars(text)}
    assert {"U+963F", "U+C811", "U+0E2B", "U+064A", "U+0142", "U+200F"} <= cps
    assert g1_script_purity(text)["status"] == "FAIL"


def test_g1_passes_clean_hindi_with_zwj_digits_and_punctuation():
    text = "1909 में एबॉट ने शिकागो विश्वविद्यालय से उपाधि प्राप्त की। (Ph.M.) \u200d"
    assert g1_script_purity(text)["status"] == "PASS"


def test_g10_allow_list_and_leftovers():
    assert latin_leftovers("UNESCO www.x.org a@b.com ISBN") == []
    assert latin_leftovers("यह social worker है") == ["social", "worker"]
    assert g10_leftover_latin("यह culture है")["status"] == "FAIL"


def test_g8_numbers_normalise_devanagari_digits_and_commas():
    assert normalise_numbers("१९०९ और 50,000") == ["1909", "50000"]
    assert g8_numbers("In 1909 she got 50,000", "१९०९ में 50,000")["status"] == "PASS"
    assert g8_numbers("In 1909 and 1931", "१९०९")["status"] == "FAIL"


def _pdf(tmp_path, draw, name="t.pdf"):
    p = tmp_path / name
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=600)
    draw(page)
    doc.save(str(p))
    doc.close()
    return str(p)


def test_g4_fails_on_small_body_text_and_passes_at_floor(tmp_path):
    small = _pdf(tmp_path, lambda pg: pg.insert_text((50, 300), "body text here", fontsize=6.0), "small.pdf")
    ok = _pdf(tmp_path, lambda pg: pg.insert_text((50, 300), "body text here", fontsize=10.0), "ok.pdf")
    assert g4_type_size(load_spans(small), page_sizes(small))["status"] == "FAIL"
    assert g4_type_size(load_spans(ok), page_sizes(ok))["status"] == "PASS"


def test_g5_detects_rule_striking_through_text(tmp_path):
    def draw(pg):
        pg.insert_text((50, 300), "struck text", fontsize=12.0)
        pg.draw_line((40, 297), (300, 297), width=0.5)

    p = _pdf(tmp_path, draw)
    res = g5_collisions(load_spans(p), page_sizes(p), page_rules(p))
    assert res["status"] == "FAIL"
    assert res["details"]["rule_strike_through"] >= 1


def test_g5_passes_clean_page(tmp_path):
    p = _pdf(tmp_path, lambda pg: pg.insert_text((50, 300), "clean text", fontsize=12.0))
    assert g5_collisions(load_spans(p), page_sizes(p), page_rules(p))["status"] == "PASS"
