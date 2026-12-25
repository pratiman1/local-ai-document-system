"""
tests/test_wp3_entry_chunker_and_book_bible.py
----------------------------------------------
WP3 (Translation Unit & Book Bible) failing-first regression tests:
1. Degree & abbreviation masking in `translation/token_masker.py`:
   - `Ph.M.`, `Ph.D.`, `M.S.W.`, `LL.D.`, `B.A.`, `M.A.` are masked as indivisible non-translatable
     tokens and restored verbatim without period-to-danda or `पी.एम.` / `पीएचडी` corruption.
2. Entry- & paragraph-boundary chunker (`services/book_bible_engine.py`):
   - Chunks across pages by entry and paragraph boundaries (NEVER splits a sentence across chunks,
     and stitches mid-sentence cross-page breaks into one complete sentence).
   - Injects ONLY the bible entries that actually occur in that chunk, plus a short running entry
     summary and the previous 2-3 source/target sentence pairs.
3. Whole-book NER + Central Hindi Directorate (2024) + CSTT Book Bible extractor:
   - Extracts persons, organisations, places, degrees, and CSTT terms across the English source;
   - Applies CHD-2024 rules (`ऑ` for half-open 'o', nukta only for foreign sounds, no word-final
     halant, anusvara normalisation) + CSTT social-science terms (`social worker -> सामाजिक कार्यकर्ता`,
     `social work -> सामाजिक कार्य`);
   - Writes `bible/<book_id>.json` with `status: "proposed"` and marks output `provisional: True`
     until human editor locks `status: "locked"`.
4. House style sheet (`HOUSE_STYLE_SHEET_HI`) is injected into LLM prompts (`build_literary_rewrite_prompt`
   & `build_publisher_transcreation_prompt`).
5. Post-Pass-2 Bible & Biographical Honorific Enforcer (`enforce_book_bible_and_honorifics`):
   - Automatically replaces exact variant matches (`ऐबट -> एबॉट`, `ऐडम्स -> एडम्स`, `रॉकफ़र्ड -> रॉकफ़ोर्ड`,
     `समाज सेविका / समाजसेवक -> सामाजिक कार्यकर्ता`, `पी.एम. -> Ph.M.`, `पीएच.डी. -> Ph.D.`),
     enforces plural honorifics (`उसने -> उन्होंने`, `उसको -> उन्हें`) outside quotation marks,
     flags fuzzy near-matches without corrupting words, and NEVER touches `is_human_locked` segments!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def test_wp3_token_masker_protects_academic_degrees_verbatim() -> None:
    from translation.token_masker import mask_non_translatable_tokens, unmask_non_translatable_tokens

    src = "In 1909, Abbott received a Ph.M. in political science, a Ph.D. in 1905, an M.S.W., and an LL.D."
    masked, mapping = mask_non_translatable_tokens(src)
    for deg in ("Ph.M.", "Ph.D.", "M.S.W.", "LL.D."):
        assert deg not in masked, f"Expected {deg} to be masked in {masked!r}"
        assert deg in mapping.values()

    restored = unmask_non_translatable_tokens(masked, mapping)
    assert restored == src


def test_wp3_entry_chunker_stitches_page_breaks_and_injects_only_matching_bible_entries() -> None:
    from services.book_bible_engine import build_entry_Aware_chunks

    pages = [
        {
            "page_number": 13,
            "text": (
                "Grace Abbott\n\n"
                "Grace Abbott (1878-1939) was an American social worker in Chicago.\n\n"
                "She served as a political"
            ),
        },
        {
            "page_number": 14,
            "text": (
                "lobbyist for social issues in Washington, D.C. She never married.\n\n"
                "Edith Abbott\n\n"
                "Edith Abbott graduated in 1893 and earned a Ph.D. in 1905."
            ),
        },
    ]
    bible = {
        "status": "proposed",
        "entries": [
            {"source": "Grace Abbott", "canonical": "ग्रेस एबॉट"},
            {"source": "Edith Abbott", "canonical": "एडिथ एबॉट"},
            {"source": "Chicago", "canonical": "शिकागो"},
            {"source": "Rockford", "canonical": "रॉकफ़ोर्ड"},
            {"source": "social worker", "canonical": "सामाजिक कार्यकर्ता"},
        ],
    }

    chunks = build_entry_Aware_chunks(
        pages,
        bible=bible,
        max_chunk_chars=500,
        prior_sentence_pairs=[("Volume 1.", "खंड 1।")],
    )
    assert len(chunks) >= 2
    # Cross-page split sentence ("She served as a political" + "lobbyist for social issues...") MUST be stitched!
    grace_chunks = [c for c in chunks if c["entry_title"] == "Grace Abbott"]
    edith_chunks = [c for c in chunks if c["entry_title"] == "Edith Abbott"]
    assert len(grace_chunks) >= 1
    assert len(edith_chunks) >= 1
    grace_joined = " ".join(c["source_text"] for c in grace_chunks)
    assert "She served as a political lobbyist for social issues in Washington, D.C." in grace_joined

    # Only matching bible entries may be injected into each chunk (Rockford & Edith Abbott NOT in Grace chunk!)
    grace_terms = {e["source"] for e in grace_chunks[0]["injected_bible_entries"]}
    assert "Grace Abbott" in grace_terms
    assert "Chicago" in grace_terms
    assert "social worker" in grace_terms
    assert "Rockford" not in grace_terms
    assert "Edith Abbott" not in grace_terms
    assert grace_chunks[0]["entry_summary"].startswith("Entry: Grace Abbott")
    assert len(grace_chunks[0]["previous_sentence_pairs"]) >= 1


def test_wp3_extract_book_bible_chd2024_cstt_and_provisional_status(tmp_path: Path) -> None:
    from services.book_bible_engine import extract_and_propose_book_bible

    sample_en = (
        "Grace Abbott was an American social worker born in Nebraska. "
        "In 1907 she moved to Chicago and lived at Hull House, a famous settlement house. "
        "In 1909 Abbott received a Ph.M. from the University of Chicago. "
        "Jane Addams attended Rockford Seminary and dedicated her life to social work."
    )
    out_file = tmp_path / "bible" / "sample_book.json"
    bible = extract_and_propose_book_bible(
        sample_en,
        book_id="sample_book",
        title="Sample Social Work Book",
        output_path=out_file,
    )
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["status"] == "proposed"
    assert bible["provisional_until_locked"] is True

    by_src = {e["source"].lower(): e["canonical"] for e in saved["entries"]}
    assert by_src.get("social work") == "सामाजिक कार्य"
    assert by_src.get("social worker") == "सामाजिक कार्यकर्ता"
    assert by_src.get("ph.m.") == "Ph.M."
    # CHD-2024: no word-final halant on Hindi canonical renderings
    for ent in saved["entries"]:
        if ent.get("category") != "degree":
            assert not ent["canonical"].endswith("्"), f"CHD-2024 violation (word-final halant): {ent}"


def test_wp3_house_style_sheet_and_post_pass2_bible_enforcer() -> None:
    from services.book_bible_engine import HOUSE_STYLE_SHEET_HI, enforce_book_bible_and_honorifics
    from services.publishing_pipeline import build_literary_rewrite_prompt, build_publisher_transcreation_prompt

    p1 = build_literary_rewrite_prompt("hin", source_lang="eng")
    p2 = build_publisher_transcreation_prompt("hin", source_lang="eng")
    assert "वे/उन्होंने" in HOUSE_STYLE_SHEET_HI
    assert "वे/उन्होंने" in p1
    assert "वे/उन्होंने" in p2

    bible = json.loads((_REPO_ROOT / "bible" / "golden_p1-20.json").read_text(encoding="utf-8"))
    dirty_hi = (
        "1909 में ग्रेस ऐबट ने शिकागो विश्वविद्यालय से पी.एम. की उपाधि प्राप्त की। "
        "वह एक अमेरिकी समाज सेविका थीं। उसने चिकित्सक बनने का निर्णय लिया, परंतु रॉकफ़र्ड में "
        "जेन ऐडम्स ने कहा, \"उसने मेरी मदद की।\" बस्ती-गृह में पीएच.डी. समाजसेवक कार्यरत थे।"
    )
    src_en = (
        "In 1909 Grace Abbott received a Ph.M. from the University of Chicago. "
        "She was an American social worker. She decided to become a doctor, but at Rockford "
        "Jane Addams said, \"She helped me.\" Ph.D. social workers worked at the settlement house."
    )
    enforced = enforce_book_bible_and_honorifics(
        source_text=src_en,
        translated_text=dirty_hi,
        bible=bible,
        is_human_locked=False,
    )
    out = enforced["text"]
    assert "ग्रेस एबॉट" in out and "ग्रेस ऐबट" not in out
    assert "जेन एडम्स" in out and "जेन ऐडम्स" not in out
    assert "रॉकफ़ोर्ड" in out and "रॉकफ़र्ड" not in out
    assert "Ph.M." in out and "पी.एम." not in out
    assert "Ph.D." in out and "पीएच.डी." not in out
    assert "सामाजिक कार्यकर्ता" in out and "समाज सेविका" not in out and "समाजसेवक" not in out
    assert "सेटलमेंट हाउस" in out and "बस्ती-गृह" not in out
    assert "उन्होंने चिकित्सक बनने" in out
    # Direct quotation inside quotes MUST remain untouched!
    assert "\"उसने मेरी मदद की।\"" in out
    assert enforced["provisional"] is True

    # Human-locked segment MUST never be modified!
    locked_res = enforce_book_bible_and_honorifics(
        source_text=src_en,
        translated_text=dirty_hi,
        bible=bible,
        is_human_locked=True,
    )
    assert locked_res["text"] == dirty_hi
    assert locked_res["replacements_count"] == 0
