import numpy as np

from tools.publish_gate import align as al


def test_split_sentences_en_keeps_abbreviations_together():
    t = "Dr. Jyoti Prakash Palei did his Ph.D. in 2015. He works at J. N. U. in Delhi. Is it true? Yes!"
    s = al.split_sentences_en(t)
    assert s[0].startswith("Dr. Jyoti") and s[0].endswith("2015.")
    assert len(s) == 4


def test_split_sentences_hi_on_danda_and_question():
    s = al.split_sentences_hi("यह पहला वाक्य है। क्या यह दूसरा है? हाँ! तीसरा")
    assert s == ["यह पहला वाक्य है।", "क्या यह दूसरा है?", "हाँ!", "तीसरा"]


def _fake_embed(texts):
    """Sentence 'Sk ...' / 'Hk ...' share one-hot k, so the aligner has a known truth."""
    out = np.zeros((len(texts), 16), dtype="float32")
    for i, t in enumerate(texts):
        k = int(t.split()[0][1:])
        out[i, k] = 1.0
    return out


def test_align_detects_a_dropped_source_sentence():
    src = [f"S{k} text." for k in range(6)]
    tgt = [f"H{k} \u092a\u093e\u0920\u0964" for k in (0, 1, 2, 4, 5)]   # S3 dropped
    res = al.align(src, tgt, _fake_embed)
    assert res["unaligned_src"] == [3]
    assert len(res["pairs"]) == 5


def test_align_all_present_has_no_unaligned():
    src = [f"S{k} text." for k in range(5)]
    tgt = [f"H{k} \u092a\u093e\u0920\u0964" for k in range(5)]
    assert al.align(src, tgt, _fake_embed)["unaligned_src"] == []


def test_fragments_flags_unterminated_target_with_complete_source():
    src = [f"S{k} this is a complete sentence." for k in range(3)]
    tgt = [
        "H0 \u092f\u0939 \u092a\u0942\u0930\u093e \u0935\u093e\u0915\u094d\u092f \u0939\u0948\u0964",
        "H1 \u092f\u0939 \u0935\u093e\u0915\u094d\u092f \u0905\u0927\u0942\u0930\u093e \u0939\u0948 \u0914\u0930 \u0907\u0938\u0915\u093e \u0905\u0902\u0924 \u0928\u0939\u0940\u0902",
        "H2 \u092f\u0939 \u092d\u0940 \u092a\u0942\u0930\u093e \u0939\u0948\u0964",
    ]
    res = al.align(src, tgt, _fake_embed)
    fr = al.fragments(src, tgt, res)
    assert [f["tgt_index"] for f in fr] == [1]
