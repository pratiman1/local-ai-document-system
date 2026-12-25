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


def test_g10_roman_folio_allowed_only_at_line_edge():
    assert latin_leftovers("xi \u25cf \u0938\u093e\u092e\u093e\u091c\u093f\u0915 \u0915\u093e\u0930\u094d\u092f") == []
    assert latin_leftovers("\u0938\u093e\u092e\u093e\u091c\u093f\u0915 \u0915\u093e\u0930\u094d\u092f \u25cf VIII") == []
    assert latin_leftovers("6. F (ii) .................... 305") == []
    assert latin_leftovers("\u092f\u0939 mix \u0915\u093e\u0930\u094d\u092f \u0939\u0948") == ["mix"]
    assert latin_leftovers("\u092f\u0939 ii \u0915\u093e\u0930\u094d\u092f \u0939\u0948") == ["ii"]


def test_g5_overlap_is_baseline_based_not_bbox_based(tmp_path):
    def tight_but_ok(pg):
        pg.insert_text((50, 300), "line one text", fontsize=12.0)
        pg.insert_text((50, 314), "line two text", fontsize=12.0)

    def colliding(pg):
        pg.insert_text((50, 300), "line one text", fontsize=12.0)
        pg.insert_text((50, 304), "line two text", fontsize=12.0)

    ok = _pdf(tmp_path, tight_but_ok, "ok5.pdf")
    bad = _pdf(tmp_path, colliding, "bad5.pdf")
    assert g5_collisions(load_spans(ok), page_sizes(ok), page_rules(ok))["status"] == "PASS"
    res = g5_collisions(load_spans(bad), page_sizes(bad), page_rules(bad))
    assert res["status"] == "FAIL" and res["details"]["text_overlap"] >= 1


def test_g5_adjacent_words_on_same_baseline_are_not_collisions(tmp_path):
    def draw(pg):
        pg.insert_text((50, 300), "alpha", fontsize=12.0)
        pg.insert_text((50 + pymupdf.get_text_length("alpha", fontsize=12.0) - 1.0, 300), "beta", fontsize=12.0)

    p = _pdf(tmp_path, draw, "adj5.pdf")
    assert g5_collisions(load_spans(p), page_sizes(p), page_rules(p))["status"] == "PASS"


def test_g5_double_drawn_text_on_same_baseline_is_a_collision(tmp_path):
    def draw(pg):
        pg.insert_text((50, 300), "duplicate words", fontsize=12.0)
        pg.insert_text((55, 300), "overprinted more", fontsize=12.0)

    p = _pdf(tmp_path, draw, "dup5.pdf")
    assert g5_collisions(load_spans(p), page_sizes(p), page_rules(p))["status"] == "FAIL"


def test_g8_source_folios_excluded_but_toc_refs_kept(tmp_path):
    from tools.publish_gate.gates import source_numbers_text

    def draw(pg):
        pg.insert_text((60, 20), "12", fontsize=10.0)                 # running folio in header zone
        pg.insert_text((60, 300), "Preface ........ 455", fontsize=10.0)  # TOC ref in body
        pg.insert_text((60, 330), "In 1909 she moved.", fontsize=10.0)

    p = _pdf(tmp_path, draw, "src8.pdf")
    nums = normalise_numbers(source_numbers_text(p))
    assert "12" not in nums and "455" in nums and "1909" in nums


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
