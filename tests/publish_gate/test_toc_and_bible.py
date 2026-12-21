import pymupdf

from tools.publish_gate import config
from tools.publish_gate.gates import visual_block_fragments
from tools.publish_gate.toc_and_bible import a1_advisory, g7_consistency, g9_toc


def test_all_mission_thresholds_present_and_locked():
    assert config.THRESHOLDS == {
        "G1": 0,
        "G2": 0,
        "G3": 0,
        "G4": 0,
        "G5": 0,
        "G6": 0,
        "G7": 1.0,
        "G8": 1.0,
        "G9": 1.0,
        "G10": 0,
        "G11": True,
    }


def test_g7_consistency_detects_name_drift_and_honorific_violations():
    bible = {
        "status": "locked",
        "biographical_honorifics": True,
        "entries": [
            {"source": "Abbott", "canonical": "एबॉट", "known_variants": ["ऐबट"]},
            {"source": "Ph.M.", "canonical": "Ph.M.", "known_variants": ["पी.एम."]},
        ],
    }
    src = "Grace Abbott received a Ph.M. in 1909."
    bad_hi = "1909 में ऐबट और एबॉट ने पी.एम. प्राप्त की। उसने शिकागो में काम किया।"
    res_bad = g7_consistency(src, bad_hi, bible)
    assert res_bad["status"] == "FAIL"
    assert len(res_bad["details"]["drifted_entries"]) == 2
    assert res_bad["details"]["honorific_violations"] == 1

    good_hi = "1909 में एबॉट ने Ph.M. प्राप्त की। उन्होंने शिकागो में कार्य किया।"
    res_good = g7_consistency(src, good_hi, bible)
    assert res_good["status"] == "PASS"
    assert res_good["value"] == 1.0


def _make_toc_pdf(path, lines_per_page):
    doc = pymupdf.open()
    for lns in lines_per_page:
        pg = doc.new_page(width=450, height=700)
        y = 50
        for ln in lns:
            pg.insert_htmlbox(pymupdf.Rect(40, y, 420, y + 22), f"<p style='font-size:11pt;margin:0'>{ln}</p>")
            y += 24
    doc.save(str(path))
    doc.close()
    return str(path)


def test_g9_toc_detects_missing_sections_order_and_split_dot_leaders(tmp_path):
    src = _make_toc_pdf(
        tmp_path / "src_toc.pdf",
        [[
            "Contents",
            "1. A ...... 1",
            "Grace • Edith",
            "2. B ...... 94",
            "Janie • George",
            "3. C ...... 131",
            "6. F (i) ...... 286",
            "Frank • Felix",
            "6. F (ii) ...... 305",
            "Ferdinand • Franz • Francis",
        ]],
    )
    bad = _make_toc_pdf(
        tmp_path / "bad_toc.pdf",
        [[
            "Contents",
            "3. C ......",
            "131",
            "1. A ...... 1",
            "Grace",
        ]],
    )
    res_bad = g9_toc(src, bad)
    assert res_bad["status"] == "FAIL"
    assert "2:B" in res_bad["details"]["missing_sections"]
    assert "6:F(i)" in res_bad["details"]["missing_sections"]
    assert "6:F(ii)" in res_bad["details"]["missing_sections"]
    assert len(res_bad["details"]["order_violations"]) == 1
    assert res_bad["details"]["split_dot_leaders"] == 1
    assert len(res_bad["details"]["truncated_sections"]) == 1

    good = _make_toc_pdf(
        tmp_path / "good_toc.pdf",
        [[
            "Contents",
            "1. A ...... 1",
            "ग्रेस • एडिथ",
            "2. B ...... 94",
            "जेनी • जॉर्ज",
            "3. C ...... 131",
            "6. F (i) ...... 286",
            "फ्रैंक • फेलिक्स",
            "6. F (ii) ...... 305",
            "फर्डिनेंड • फ्रांज़ • फ्रांसिस",
        ]],
    )
    res_good = g9_toc(src, good)
    assert res_good["status"] == "PASS"
    assert res_good["value"] == 1.0


def test_g3_visual_block_fragments_detects_mid_page_orphan(tmp_path):
    src = tmp_path / "src_body.pdf"
    d1 = pymupdf.open()
    p1 = d1.new_page(width=450, height=700)
    p1.insert_text((50, 120), "She worked in Chicago for thirty years to reform child labour laws and public welfare.", fontsize=11.0)
    p1.insert_text((50, 200), "She never married and remained dedicated to social work throughout her entire career.", fontsize=11.0)
    d1.save(str(src))
    d1.close()

    out = tmp_path / "out_body.pdf"
    d2 = pymupdf.open()
    p2 = d2.new_page(width=450, height=700)
    p2.insert_text((50, 120), "she worked in chicago for thirty years to reform child labour laws and", fontsize=11.0)
    p2.insert_text((50, 220), "she never married and remained dedicated to social work throughout her career.", fontsize=11.0)
    d2.save(str(out))
    d2.close()

    frags = visual_block_fragments(str(src), str(out))
    assert len(frags) == 1
    assert frags[0]["page"] == 1


def test_a1_advisory_is_never_pass_or_fail():
    adv = a1_advisory({"cosine_mean": 0.85, "lowest_cosine_pairs": [{"cos": 0.61, "src": "a", "tgt": "b"}]})
    assert adv["status"] == "ADVISORY"
    assert adv["threshold"] is None
