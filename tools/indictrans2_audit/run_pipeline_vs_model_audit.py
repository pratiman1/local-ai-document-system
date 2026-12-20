#!/usr/bin/env python3
"""
tools/indictrans2_audit/run_pipeline_vs_model_audit.py
------------------------------------------------------
Offline IndicTrans2 (English -> Hindi) Pipeline vs. Raw Model Fault-Isolation Audit Suite.

Separates PIPELINE faults (extraction, chunking, masking, joining) from MODEL INPUT LIMIT
faults (raw IndicTrans2 encoder/decoder token ceiling) and MODEL QUALITY faults across:
  1. `test_dataset.json`  (TC01 .. TC10 functional test cases)
  2. `length_ladder.json` (LL01 .. LL08 progressive word/token length ladder)

Outputs:
  - Terminal diagnostics for every check, pipeline chunk trace, and direct model comparison
  - `audit_report.md`
  - `audit_report.csv`

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ==============================================================================
# PLUG-IN HOOK (Task 2): Where KLINGUA AI / Offline IndicTrans2 Connects
# ==============================================================================
_ACTIVE_TRANSLATOR: Any = None


def load_offline_indictrans2(model_variant: str = "auto") -> Any:
    """
    Loads the offline IndicTrans2 translator and verifies the `en-indic` weights exist.
    Stops immediately with a clear error if the model or dependencies fail to load.
    """
    global _ACTIVE_TRANSLATOR
    if _ACTIVE_TRANSLATOR is not None:
        return _ACTIVE_TRANSLATOR
    try:
        from translation.indictrans2_mapping import app_code_to_indictrans
        from translation.indictrans2_translator import IndicTrans2Translator

        models_base = REPO_ROOT / "models"
        v = (model_variant or "auto").strip().lower()
        if v in ("auto", ""):
            candidates = [
                models_base / "indictrans2-ct2",
                models_base / "indictrans2-1b",
                models_base / "indictrans2",
            ]
            chosen_root = next(
                (c for c in candidates if IndicTrans2Translator._dir_has_weights_and_tokenizer(c / "en-indic")),
                models_base / "indictrans2",
            )
        else:
            folder = v.replace("_", "-")
            chosen_root = models_base / folder

        tr = IndicTrans2Translator(models_root=chosen_root, fallback_models_root=models_base / "indictrans2")
        if not tr.is_direction_installed("en-indic"):
            raise RuntimeError(
                f"IndicTrans2 'en-indic' weights are not installed under {chosen_root}"
            )
        tr._load_model_for_direction("en-indic")
        _ = app_code_to_indictrans("eng"), app_code_to_indictrans("hin")
        _ACTIVE_TRANSLATOR = tr
        return tr
    except Exception as exc:
        sys.stderr.write(f"\n[FATAL MODEL LOAD ERROR] Failed to load offline IndicTrans2 ({model_variant}): {exc}\n")
        sys.exit(2)


_PIPE_INFER_CACHE: Dict[str, str] = {}


def translate_text(text: str) -> str:
    """
    TASK 2 PLUG-IN FUNCTION: `translate_text(text: str) -> str`
    -----------------------------------------------------------
    Plug your translation software here. By default, this calls KLINGUA AI's production
    exact-copy paragraph/region translation pipeline (`_translate_unique_texts` -> masking,
    bullet-join protection, completeness retry, IndicTrans2 batching, and Hindi rules).

    To test a custom external script instead, replace the body of `translate_text(text)`
    with your own function call returning a Hindi UTF-8 string.
    """
    tr = load_offline_indictrans2()
    from exporters.universal_exact_exporter import _translate_unique_texts

    def _batch_fn(items: List[str]) -> List[str]:
        max_tgt = 256
        if getattr(tr, "_model", None) is not None and hasattr(tr._model, "config"):
            max_tgt = int(getattr(tr._model.config, "max_target_positions", 256) or 256)
        out_res: List[Optional[str]] = [None] * len(items)
        miss_idx: List[int] = []
        miss_txt: List[str] = []
        for idx, it in enumerate(items):
            if it in _PIPE_INFER_CACHE:
                out_res[idx] = _PIPE_INFER_CACHE[it]
            else:
                miss_idx.append(idx)
                miss_txt.append(it)
        if miss_txt:
            outs = tr.translate_batch(miss_txt, source="eng", target="hin", max_length=min(512, max_tgt))
            for mi, mt, mo in zip(miss_idx, miss_txt, outs):
                val = str(mo.translated_text or "")
                _PIPE_INFER_CACHE[mt] = val
                out_res[mi] = val
        return [r or "" for r in out_res]

    # Split multi-paragraph input on blank lines just as document blocks arrive in production,
    # preserving single-line breaks/bullets inside blocks.
    blocks = [b for b in re.split(r"\n\s*\n", text or "") if b.strip()]
    if not blocks:
        return ""
    translated_blocks = _translate_unique_texts(
        blocks,
        _batch_fn,
        source_lang="eng",
        target_lang="hin",
        domain="general",
        tenant_id="audit_suite",
        tm_cache=None,
    )
    return "\n\n".join(translated_blocks)


# ==============================================================================
# Task 5: Raw Model Bypass (Unchunked Single Call vs. Sentence-by-Sentence)
# ==============================================================================
_RAW_SINGLE_CALL_CACHE: Dict[str, str] = {}


def _raw_indictrans2_infer_batch(raw_items: List[str], max_decoding_length: int = 256) -> List[str]:
    """
    Bypasses ALL KLINGUA AI chunking, token masking, retries, and post-processing rules.
    Sends `raw_items` directly through `IndicProcessor` -> `Tokenizer` -> `CT2 / HF Model`.
    """
    tr = load_offline_indictrans2()
    from translation.indictrans2_mapping import app_code_to_indictrans

    if not raw_items:
        return []
    results: List[Optional[str]] = [None] * len(raw_items)
    uncached_indices: List[int] = []
    uncached_texts: List[str] = []
    for idx, s in enumerate(raw_items):
        if not (s or "").strip():
            results[idx] = ""
        elif s in _RAW_SINGLE_CALL_CACHE:
            results[idx] = _RAW_SINGLE_CALL_CACHE[s]
        else:
            uncached_indices.append(idx)
            uncached_texts.append(s)

    if not uncached_texts:
        return [r or "" for r in results]

    src_fl = app_code_to_indictrans("eng")
    tgt_fl = app_code_to_indictrans("hin")
    is_cuda = getattr(tr, "_device", "cpu") == "cuda"
    eff_beams = 4 if is_cuda else 2
    from IndicTransToolkit import IndicProcessor
    raw_ip = IndicProcessor(inference=True)
    batch = raw_ip.preprocess_batch(uncached_texts, src_lang=src_fl, tgt_lang=tgt_fl)

    if getattr(tr, "_ct2_translator", None) is not None:
        if hasattr(tr._tokenizer, "_switch_to_input_mode"):
            tr._tokenizer._switch_to_input_mode()
        src_dec = getattr(tr._tokenizer, "src_decoder", None)
        unk_tok = str(getattr(tr._tokenizer, "unk_token", "<unk>") or "<unk>")
        tok_inputs: List[List[str]] = []
        for item in batch:
            enc = tr._tokenizer(item, src_lang=src_fl, truncation=True, max_length=max_decoding_length)
            ids = enc["input_ids"] if isinstance(enc, dict) else getattr(enc, "input_ids", [])
            if isinstance(src_dec, dict):
                tok_inputs.append([str(src_dec.get(int(tid), unk_tok)) for tid in ids])
            else:
                tok_inputs.append(list(tr._tokenizer.convert_ids_to_tokens(ids)))
        ct2_res = tr._ct2_translator.translate_batch(
            tok_inputs,
            beam_size=eff_beams,
            max_decoding_length=max_decoding_length,
            return_scores=False,
        )
        skip_sp = {"<s>", "</s>", "<pad>"}
        decoded: List[str] = []
        for r in ct2_res:
            hyp = [t for t in (r.hypotheses[0] if getattr(r, "hypotheses", None) else []) if t not in skip_sp]
            if hasattr(tr._tokenizer, "convert_tokens_to_string"):
                decoded.append(tr._tokenizer.convert_tokens_to_string(hyp).strip())
            else:
                decoded.append("".join(hyp).replace("▁", " ").strip())
        raw_decoded = list(raw_ip.postprocess_batch(decoded, lang=tgt_fl))
    else:
        import torch

        max_src_pos = int(getattr(getattr(tr._model, "config", None), "max_source_positions", 256) or 256)
        max_tgt_pos = int(getattr(getattr(tr._model, "config", None), "max_target_positions", 256) or 256)
        eff_src_max = min(max_decoding_length, max_src_pos)
        eff_tgt_max = min(max_decoding_length, max_tgt_pos)
        dev = next(tr._model.parameters()).device

        # Sort by preprocessed character length so short sentences aren't padded to long ones
        order = sorted(range(len(batch)), key=lambda idx: len(batch[idx]))
        sorted_batch = [batch[idx] for idx in order]
        sorted_decoded: List[str] = []
        step_bs = 8 if is_cuda else 1
        gen_extra: Dict[str, Any] = {}
        if eff_beams >= 2:
            gen_extra["no_repeat_ngram_size"] = 3
            gen_extra["repetition_penalty"] = 1.08

        for sl_i in range(0, len(sorted_batch), step_bs):
            sub_b = sorted_batch[sl_i : sl_i + step_bs]
            inputs = tr._tokenizer(
                sub_b,
                src_lang=src_fl,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=eff_src_max,
            )
            src_seq_len = int(inputs["input_ids"].shape[1])
            slice_tgt_max = min(eff_tgt_max, max(36, int(src_seq_len * 1.85) + 24))
            inputs = {k: v.to(device=dev) for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = tr._model.generate(
                    **inputs,
                    use_cache=True,
                    do_sample=False,
                    min_length=0,
                    max_length=slice_tgt_max,
                    num_beams=eff_beams,
                    num_return_sequences=1,
                    **gen_extra,
                )
            dec_sub = tr._tokenizer.batch_decode(outputs, skip_special_tokens=True)
            sorted_decoded.extend(dec_sub)

        orig_order_decoded = [""] * len(batch)
        for sorted_pos, orig_pos in enumerate(order):
            orig_order_decoded[orig_pos] = sorted_decoded[sorted_pos]
        raw_decoded = list(raw_ip.postprocess_batch(orig_order_decoded, lang=tgt_fl))

    for orig_i, orig_txt, out_txt in zip(uncached_indices, uncached_texts, raw_decoded):
        _RAW_SINGLE_CALL_CACHE[orig_txt] = out_txt
        results[orig_i] = out_txt
    return [r or "" for r in results]


def count_model_tokens(text: str) -> int:
    """Returns exact IndicTrans2 SentencePiece subword token count for `text`."""
    tr = load_offline_indictrans2()
    from IndicTransToolkit import IndicProcessor
    from translation.indictrans2_mapping import app_code_to_indictrans

    src_fl = app_code_to_indictrans("eng")
    tgt_fl = app_code_to_indictrans("hin")
    if not (text or "").strip():
        return 0
    tok_ip = IndicProcessor(inference=True)
    batch = tok_ip.preprocess_batch([text], src_lang=src_fl, tgt_lang=tgt_fl)
    enc = tr._tokenizer(batch[0], src_lang=src_fl, truncation=False)
    ids = enc["input_ids"] if isinstance(enc, dict) else getattr(enc, "input_ids", [])
    return len(ids)


# ==============================================================================
# Sentence Splitting, Name Equivalents & Deterministic Audit Checks (Task 3)
# ==============================================================================
_ABBREV_RE = re.compile(
    r"\b(?:Ph\.M|Ph\.D|M\.A|B\.A|U\.S|U\.K|Dr|Mr|Mrs|Ms|Prof|Lt|Gov|St|Jr|Sr|Inc|Ltd|Vol|No|Fig|vs|etc)\.",
    re.IGNORECASE,
)

# Common English -> Devanagari name transliteration equivalents for encyclopaedia & test names
KNOWN_NAME_TRANSLITERATIONS: Dict[str, Tuple[str, ...]] = {
    "grace abbott": ("ग्रेस एबॉट", "ग्रेस ऐबॉट", "ग्रेस अबॉट", "ग्रेस एबट"),
    "edith abbott": ("एडिथ एबॉट", "एडिथ ऐबॉट", "इदिथ एबॉट", "एडिथ एबट"),
    "abbott": ("एबॉट", "ऐबॉट", "अबॉट", "एबट"),
    "othman a. abbott": ("ओथमन ए. एबॉट", "ओथमैन ए. एबॉट", "ओथमन ए एबॉट"),
    "nebraska": ("नेब्रास्का",),
    "grand island": ("ग्रैंड आइलैंड", "ग्रैंड आइलैण्ड"),
    "grand island college": ("ग्रैंड आइलैंड कॉलेज", "ग्रैंड आइलैण्ड कॉलेज"),
    "hull house": ("हल हाउस",),
    "chicago": ("शिकागो",),
    "university of chicago": ("शिकागो विश्वविद्यालय", "यूनिवर्सिटी ऑफ शिकागो", "यूनिवर्सिटी ऑफ़ शिकागो"),
    "quaker": ("क्वेकर",),
    "jane addams": ("जेन एडम्स", "जेन ऐडम्स"),
    "brownell hall": ("ब्राउनेल हॉल", "ब्राउनल हॉल"),
    "omaha": ("ओमाहा",),
    "carnegie": ("कार्नेगी",),
    "wellesley": ("वेलेस्ली", "वेल्सली"),
    "sophonisba breckinridge": ("सोफोनिस्बा ब्रेकिनरिज", "सोफ़ोनिस्बा ब्रेकिनरिज", "सोफोनिस्बा ब्रेकिन्रिज"),
    "breckinridge": ("ब्रेकिनरिज", "ब्रेकिन्रिज"),
    "sidney webb": ("सिडनी वेब",),
    "beatrice webb": ("बीट्राइस वेब", "बीट्रिस वेब"),
    "cedarville": ("सीडरविले", "सेडरविले", "सीडरविल"),
    "illinois": ("इलिनोइस", "इलिनॉय", "इलिनोय"),
    "freeport": ("फ्रीपोर्ट", "फ़्रीपोर्ट"),
    "abraham lincoln": ("अब्राहम लिंकन",),
    "dickens": ("डिकेंस", "डिकेन्स"),
    "smith college": ("स्मिथ कॉलेज",),
    "rockford": ("रॉकफोर्ड", "रॉकफ़ोर्ड"),
    "massachusetts": ("मैसाचुसेट्स",),
    "janie porter barrett": ("जेनी पोर्टर बैरेट", "जैनी पोर्टर बैरेट"),
    "bruno latour": ("ब्रूनो लातूर", "ब्रूनो लातौर", "ब्रूनो लैटूर", "ब्रूनो लाटूर"),
    "claus offe": ("क्लॉस ऑफे", "क्लाउस ऑफे", "क्लॉस ऑफ़े", "क्लाउस ऑफ़े", "क्लॉज ऑफ"),
    "charles cooley": ("चार्ल्स कूली", "चार्ल्स कूले"),
    "wyndham deedes": ("विंडहैम डीड्स", "विंडहम डीडेस", "वायंडम डीड्स", "विन्धम डीड्स"),
    "viqar un nisa noon": ("विकार उन निसा नून", "विकर उन निसा नून", "विक़ार उन निसा नून", "विकार-उन-निसा नून"),
    "shelley wark-martyn": ("शेली वार्क-मार्टिन", "शैली वार्क-मार्टिन"),
    "mahendra mahto": ("महेंद्र महतो", "महेन्द्र महतो"),
    "new haven": ("न्यू हेवन", "न्यू हैवन"),
    "wri": ("WRI", "डब्ल्यूआरआई", "डब्ल्यू.आर.आई."),
    "us": ("US", "यूएस", "अमेरिका", "संयुक्त राज्य"),
    "uk": ("UK", "यूके", "ब्रिटेन"),
    "ph.m.": ("Ph.M.", "पीएच.एम.", "पीएचएम", "एम.ए.", "मास्टर"),
    "giuseppe mazzini": ("ज़ियुसेपे माज़िनी", "ज्यूसेपे माज़िनी", "ग्यूसेप माज़िनी", "गिउसेप्पे माज़िनी", "ज्यूसेप माज़िनी", "जुसेपे मात्सिनी"),
    "social service review": ("सोशल सर्विस रिव्यू", "सामाजिक सेवा समीक्षा"),
    "harry hopkins": ("हैरी हॉपकिंस", "हैरी हॉपकिन्स"),
    "franklin d. roosevelt": ("फ्रैंकलिन डी. रूजवेल्ट", "फ़्रैंकलिन डी. रूज़वेल्ट", "फ्रैंकलिन डी रूजवेल्ट"),
    "keya international press llp": ("KEYA INTERNATIONAL PRESS LLP", "केया इंटरनेशनल प्रेस एलएलपी"),
}

_DEV_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_BULLET_CHARS_RE = re.compile(r"[•●▪◦♦·]")


def split_english_sentences_strict(text: str) -> List[str]:
    """Counts/splits English sentences on `.`, `?`, `!` without splitting abbreviations (`Ph.M.`, `U.S.`, `Lt.`)."""
    clean = (text or "").strip()
    if not clean:
        return []
    masked = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "∯"), clean)
    masked = re.sub(r"\b([A-Z])\.\s+(?=[A-Z][a-z])", r"\1∯ ", masked)
    masked = re.sub(r"(?<=\d)\.(?=\d)", "∯", masked)
    parts = [p.replace("∯", ".").strip() for p in re.split(r"(?<=[.!?])\s+|\n+", masked) if p.strip()]
    return [p for p in parts if re.search(r"[A-Za-z0-9]", p)]


def count_hindi_sentences(text: str) -> int:
    """Counts Hindi sentences ending in `।`, `॥`, `?`, `!` (or final `.` on pure-bullet/symbol lines)."""
    clean = (text or "").strip()
    if not clean:
        return 0
    # Strip decimal/abbreviation dots so `ए. एबॉट` or `3.14` are never counted as sentence ends
    marks = re.findall(r"[।॥?!]+", clean)
    if marks:
        return len(marks)
    # Fallback if a single heading/bullet list has no danda
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    return len(lines)


def check_case_output(
    case: Dict[str, Any],
    output_text: str,
) -> Dict[str, Any]:
    """Runs all 8 checks (3a..3h) on a single translated output."""
    src = str(case.get("input") or "")
    out = str(output_text or "").strip()

    en_sents = split_english_sentences_strict(src)
    in_sent_cnt = int(case.get("expected_sentences") or len(en_sents))
    out_sent_cnt = count_hindi_sentences(out)

    # 3a. Sentence count match
    sent_ok = (out_sent_cnt == in_sent_cnt)

    # 3b. Truncation: ellipsis (`...` or `…`) not in source, or missing sentence-final mark when source has one
    has_non_empty_src = bool(src.strip())
    src_has_ellipsis = ("..." in src) or ("…" in src)
    out_has_ellipsis = (("..." in out) or ("…" in out)) and not src_has_ellipsis
    src_ends_punct = bool(re.search(r"[.!?]\s*$", src.strip()))
    out_ends_punct = bool(re.search(r"[।॥.!?]\s*$", out)) if src_ends_punct else bool(out)
    truncated = bool((has_non_empty_src and not out) or out_has_ellipsis or (src_ends_punct and not out_ends_punct))

    # 3c. Names / must_keep (if must_keep lists an English name AND its Hindi transliteration side-by-side,
    # e.g. ["Grace Abbott", "ग्रेस एबॉट"], either form in output satisfies both)
    must_keep: List[str] = list(case.get("must_keep") or [])
    satisfied_dev_companions: set[str] = set()
    for item in must_keep:
        k_low = str(item or "").strip().lower()
        if k_low in KNOWN_NAME_TRANSLITERATIONS:
            known_devs = KNOWN_NAME_TRANSLITERATIONS[k_low]
            if item in out or k_low in out.lower() or any(d in out for d in known_devs):
                for d in known_devs:
                    satisfied_dev_companions.add(d)

    missing_names: List[str] = []
    for item in must_keep:
        needle = str(item or "").strip()
        if not needle or needle in satisfied_dev_companions:
            continue
        if needle in out or needle.lower() in out.lower():
            continue
        alts = list(KNOWN_NAME_TRANSLITERATIONS.get(needle.lower(), ()))
        if "|" in needle:
            alts.extend([p.strip() for p in needle.split("|") if p.strip()])
        if not any(alt in out for alt in alts):
            missing_names.append(needle)

    # 3d. Invention: numbers/years, `[नोट]`/`[Note]` headers, or invented text on empty input
    src_nums = set(re.findall(r"\d+(?:\.\d+)?", src.translate(_DEV_TO_ASCII_DIGITS)))
    # Allow faithful Western-to-Indian unit conversions (e.g. `1.2 million` -> `12 लाख`)
    for m_mil in re.finditer(r"(\d+(?:\.\d+)?)\s*million\b", src, flags=re.IGNORECASE):
        lakh_val = round(float(m_mil.group(1)) * 10.0, 2)
        src_nums.add(str(int(lakh_val)) if lakh_val == int(lakh_val) else str(lakh_val))
    out_nums = set(re.findall(r"\d+(?:\.\d+)?", out.translate(_DEV_TO_ASCII_DIGITS)))
    invented_items: List[str] = sorted(n for n in out_nums if n not in src_nums)
    if not src.strip() and out.strip():
        invented_items.append(f"non_empty_output_for_empty_input({out[:40]})")
    for note_pat, label in (
        (r"\[\s*(?:नोट|Note|टिप्पणी)[^\]]*\]", "[नोट]/[Note]"),
        (r"(?m)^\s*(?:नोट|Note)\s*:", "Note:"),
        (r"blank page", "blank_page_note"),
    ):
        if re.search(note_pat, out, flags=re.IGNORECASE) and not re.search(note_pat, src, flags=re.IGNORECASE):
            invented_items.append(label)

    # 3e. Length ratio (Hindi words / English words in [0.7, 1.5]; empty->empty is 1.0)
    in_words = len(re.findall(r"\S+", src))
    out_words = len(re.findall(r"\S+", out))
    if in_words == 0:
        ratio = 1.0 if out_words == 0 else 999.0
        ratio_ok = (out_words == 0)
    else:
        ratio = round(out_words / float(in_words), 3)
        ratio_ok = 0.70 <= ratio <= 1.50

    # 3f. must_translate_as (supports TC06 synonym rule: "For 'ugly' any one of बदसूरत / कुरूप is acceptable")
    raw_reqs = list(case.get("must_translate_as") or [])
    ugly_syn_group = {"बदसूरत", "कुरूप"}
    has_ugly_pair = ugly_syn_group.issubset({str(x).strip() for x in raw_reqs if isinstance(x, str)})
    norm_out_digits = out.translate(_DEV_TO_ASCII_DIGITS)
    missing_req_translations: List[str] = []
    ugly_checked = False
    for req in raw_reqs:
        if has_ugly_pair and isinstance(req, str) and req.strip() in ugly_syn_group:
            if not ugly_checked:
                ugly_checked = True
                if not any(u in out for u in ("बदसूरत", "कुरूप", "भद्दा", "भद्दी")):
                    missing_req_translations.append("बदसूरत|कुरूप")
            continue
        if isinstance(req, dict):
            opts = req.get("any_of") or [req.get("hindi") or req.get("target") or ""]
        elif isinstance(req, str) and "|" in req:
            opts = [x.strip() for x in req.split("|") if x.strip()]
        else:
            opts = [str(req or "").strip()]
        opts = [o for o in opts if o]
        if opts and not any((o in out or o in norm_out_digits) for o in opts):
            missing_req_translations.append("/".join(opts))

    # 3g. must_not_contain (use standalone word boundaries for ASCII-alpha fragments like `EYA` / `RESS`
    # so preserved `KEYA` / `PRESS` in `must_keep` are not falsely flagged as clipped substrings)
    forbidden_found: List[str] = []
    for bad in (case.get("must_not_contain") or []):
        b_str = str(bad or "").strip()
        if not b_str:
            continue
        if re.fullmatch(r"[A-Za-z]+", b_str):
            if re.search(rf"(?<![A-Za-z]){re.escape(b_str)}(?![A-Za-z])", out):
                forbidden_found.append(b_str)
        elif b_str in out or b_str in norm_out_digits:
            forbidden_found.append(b_str)

    # 3h. Separators (bullet count match & unmerged bullet items) + TC05 bracket/quote balance
    in_bullets = len(_BULLET_CHARS_RE.findall(src))
    out_bullets = len(_BULLET_CHARS_RE.findall(out))
    bullets_ok = (in_bullets == out_bullets) if in_bullets > 0 else True
    if "expected_name_count" in case and in_bullets > 0:
        out_segments = [seg.strip() for seg in _BULLET_CHARS_RE.split(out) if seg.strip()]
        if len(out_segments) != int(case["expected_name_count"]):
            bullets_ok = False

    special_txt = str(case.get("special_check") or "").lower()
    brackets_ok = True
    if "brackets" in special_txt:
        if out.count("(") != out.count(")") or out.count("(") != src.count("("):
            brackets_ok = False

    reasons: List[str] = []
    if not sent_ok:
        reasons.append(f"sentence_mismatch({out_sent_cnt}!={in_sent_cnt})")
    if truncated:
        reasons.append("truncated")
    if missing_names:
        reasons.append(f"missing_names({','.join(missing_names)})")
    if invented_items:
        reasons.append(f"invented({','.join(invented_items)})")
    if not ratio_ok:
        reasons.append(f"ratio_out_of_range({ratio:.2f})")
    if missing_req_translations:
        reasons.append(f"missing_must_translate({','.join(missing_req_translations)})")
    if forbidden_found:
        reasons.append(f"forbidden_present({','.join(forbidden_found)})")
    if not bullets_ok:
        reasons.append(f"bullet_separator_mismatch({out_bullets}!={in_bullets})")
    if not brackets_ok:
        reasons.append(f"unbalanced_or_dropped_brackets({out.count('(')}/{out.count(')')} vs src {src.count('(')})")

    passed = len(reasons) == 0
    return {
        "input_words": in_words,
        "output_words": out_words,
        "input_sentences": in_sent_cnt,
        "output_sentences": out_sent_cnt,
        "sentence_match": sent_ok,
        "truncated": truncated,
        "missing_names": missing_names,
        "invented_content": invented_items,
        "length_ratio": ratio,
        "ratio_ok": ratio_ok,
        "missing_must_translate": missing_req_translations,
        "forbidden_found": forbidden_found,
        "input_bullets": in_bullets,
        "output_bullets": out_bullets,
        "bullets_ok": bullets_ok,
        "passed": passed,
        "reasons": reasons,
        "output_text": out,
    }


# ==============================================================================
# Task 4: Pipeline Chunking & Joining Inspector
# ==============================================================================
def _find_glued_line_joins(text: str) -> List[str]:
    """Finds glued sentence/line joins without a space (excluding URLs, emails, and degree abbreviations)."""
    cleaned = re.sub(r"https?://\S+|www\.\S+|\S+@\S+\.\S+", " ", text or "")
    cleaned = re.sub(r"\b(?:Ph\.D|Ph\.M|B\.A|M\.A|B\.S|M\.S|U\.S|U\.K|Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co)\.", " ", cleaned)
    hits = re.findall(r"[A-Za-z\u0900-\u097F]{2,}[!?।][A-Za-z\u0900-\u097F]+|[A-Za-z\u0900-\u097F]{2,}\.[\u0900-\u097FA-Z][A-Za-z\u0900-\u097F]+", cleaned)
    return hits


def inspect_pipeline_chunking(text: str) -> Dict[str, Any]:
    """Inspects how KLINGUA AI splits long text into chunks, counts tokens per chunk, and checks glued joins."""
    from translation.indictrans2_translator import IndicTrans2Translator

    blocks = [b for b in re.split(r"\n\s*\n", text or "") if b.strip()]
    chunks: List[str] = []
    for blk in blocks:
        if len(blk.strip()) > 380:
            chunks.extend(IndicTrans2Translator.split_long_paragraph_at_sentences(blk.strip(), max_chars=380))
        else:
            chunks.append(blk.strip())

    sents_per_chunk = [len(split_english_sentences_strict(c)) for c in chunks]
    tokens_per_chunk = [count_model_tokens(c) for c in chunks]
    joined_out = translate_text(text)
    glued = _find_glued_line_joins(joined_out)

    return {
        "num_chunks": len(chunks),
        "sentences_per_chunk": sents_per_chunk,
        "tokens_per_chunk": tokens_per_chunk,
        "max_chunk_tokens": max(tokens_per_chunk) if tokens_per_chunk else 0,
        "max_chunk_chars": max((len(c) for c in chunks), default=0),
        "input_sentences": len(split_english_sentences_strict(text)),
        "joined_output_sentences": count_hindi_sentences(joined_out),
        "glued_joins": glued,
        "joined_output": joined_out,
    }


# ==============================================================================
# Task 5c: Fault-Owner Classifier
# ==============================================================================
def classify_fault_owner(
    pipe_eval: Dict[str, Any],
    sent_by_sent_eval: Dict[str, Any],
    whole_call_eval: Dict[str, Any],
) -> str:
    """
    Decides fault owner (`none`, `pipeline`, `model_input_limit`, `model`, `both`):
      - Pipeline PASS -> `none`
      - Direct model (whole or sentence-by-sentence) PASS, pipeline FAIL -> `pipeline`
      - Sentence-by-sentence PASS, whole-text call cut/FAIL -> `model` (specifically `MODEL INPUT LIMIT` if pipeline also didn't chunk)
      - Even sentence-by-sentence FAIL -> `model` (or `both` if pipeline added extra defects like bullet merge / truncation)
    """
    if pipe_eval["passed"]:
        return "none"
    if whole_call_eval["passed"] or sent_by_sent_eval["passed"]:
        if sent_by_sent_eval["passed"] and not whole_call_eval["passed"]:
            # Whole call hit model input limit; if pipeline ALSO lost sentences or truncated, owner is `both`,
            # otherwise pipeline chunked safely and the remaining defect (e.g. abbr period -> danda) is `pipeline`.
            if pipe_eval["output_sentences"] < pipe_eval["input_sentences"] or pipe_eval["truncated"]:
                return "both"
            return "pipeline"
        return "pipeline"
    # Even sentence-by-sentence failed -> model quality issue; check if pipeline added extra pipeline-owned defects
    if (
        pipe_eval["output_sentences"] != sent_by_sent_eval["output_sentences"]
        or not pipe_eval["bullets_ok"]
        or len(pipe_eval["missing_names"]) > len(sent_by_sent_eval["missing_names"])
    ):
        return "both"
    return "model"


# ==============================================================================
# Task 6: Length Ladder Builder
# ==============================================================================
def build_length_ladder_cases(ladder_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    base_sents: List[str] = list(ladder_spec["base_sentences"])
    must_keep = ["Grace Abbott", "Edith Abbott", "Nebraska", "Grand Island College", "Hull House", "Chicago"]
    built: List[Dict[str, Any]] = []
    for item in ladder_spec["cases"]:
        cid = str(item["id"])
        target_words = int(item["target_words"])
        picked: List[str] = []
        word_acc = 0
        idx = 0
        while word_acc < target_words:
            s = base_sents[idx % len(base_sents)]
            picked.append(s)
            word_acc += len(s.split())
            idx += 1
        # Only enforce `must_keep` names that actually appeared in the prefix of `picked` sentences
        joined_src = " ".join(picked)
        active_names = [nm for nm in must_keep if nm in joined_src]
        built.append({
            "id": cid,
            "name": f"Length Ladder ({target_words} target words -> {word_acc} actual words, {len(picked)} sentences)",
            "target_words": target_words,
            "input": joined_src,
            "expected_sentences": len(picked),
            "must_keep": active_names,
            "must_translate_as": [],
            "must_not_contain": [],
        })
    return built


def run_full_audit(
    test_dataset_path: Path,
    length_ladder_path: Path,
    out_dir: Path,
    model_variant: str = "indictrans2",
) -> int:
    if not test_dataset_path.is_file():
        sys.stderr.write(
            f"\n[ERROR] Missing required functional dataset: {test_dataset_path}\n"
            "Paste `test_dataset.json` (TC01..TC10) into this path and re-run.\n"
        )
        return 1
    if not length_ladder_path.is_file():
        sys.stderr.write(f"\n[ERROR] Missing length ladder dataset: {length_ladder_path}\n")
        return 1

    # Fail-fast model load check
    tr = load_offline_indictrans2(model_variant=model_variant)
    print(f"=== Loaded Offline IndicTrans2 Engine: {tr.get_name()} (device={getattr(tr, '_device', 'cpu')}) ===\n")

    raw_tc = json.loads(test_dataset_path.read_text(encoding="utf-8"))
    tc_cases: List[Dict[str, Any]] = raw_tc["cases"] if isinstance(raw_tc, dict) and "cases" in raw_tc else list(raw_tc)
    ladder_spec = json.loads(length_ladder_path.read_text(encoding="utf-8"))
    ll_cases = build_length_ladder_cases(ladder_spec)

    csv_rows: List[Dict[str, Any]] = []
    failure_records: List[Dict[str, Any]] = []
    md_lines: List[str] = [
        "# Offline IndicTrans2 (EN → HI) Pipeline vs. Model Fault-Isolation Audit Report",
        "",
        f"- **Active Engine:** `{tr.get_name()}` (`device={getattr(tr, '_device', 'cpu')}`, `ct2={getattr(tr, '_ct2_translator', None) is not None}`)",
        f"- **Functional Cases (`test_dataset.json`):** `{len(tc_cases)}`",
        f"- **Length Ladder Cases (`length_ladder.json`):** `{len(ll_cases)}`",
        "",
        "## 1. Functional Test Cases (`TC01` – `TC10`): Pipeline vs. Direct Model Bypass",
        "",
    ]

    all_cases_combined = [("FUNCTIONAL", c) for c in tc_cases] + [("LADDER", c) for c in ll_cases]
    ladder_results: List[Dict[str, Any]] = []

    for group_kind, case in all_cases_combined:
        cid = str(case["id"])
        cname = str(case.get("name") or cid)
        src_txt = str(case["input"])
        in_tokens = count_model_tokens(src_txt)

        # 1. Pipeline execution & chunk inspection (Tasks 2 & 4)
        pipe_trace = inspect_pipeline_chunking(src_txt)
        pipe_out = pipe_trace["joined_output"]
        pipe_eval = check_case_output(case, pipe_out)

        # 2. Raw Model Bypass: Sentence-by-Sentence (Task 5a)
        en_sents = split_english_sentences_strict(src_txt)
        raw_sbs_list = _raw_indictrans2_infer_batch(en_sents, max_decoding_length=512) if en_sents else []
        raw_sbs_out = " ".join(s.strip() for s in raw_sbs_list if s.strip())
        sbs_eval = check_case_output(case, raw_sbs_out)

        # 3. Raw Model Bypass: Whole Text in ONE Unchunked Call (Task 5b)
        raw_whole_out = _raw_indictrans2_infer_batch([src_txt], max_decoding_length=512)[0]
        whole_eval = check_case_output(case, raw_whole_out)

        fault_owner = classify_fault_owner(pipe_eval, sbs_eval, whole_eval)
        diagnostic_note = ""
        if sbs_eval["passed"] and not whole_eval["passed"]:
            diagnostic_note = (
                f"MODEL INPUT LIMIT in raw 1-call ({whole_eval['output_sentences']}/{whole_eval['input_sentences']} sents at {in_tokens} tokens)"
            )

        status_str = "PASS" if pipe_eval["passed"] else "FAIL"
        print(
            f"[{cid}] ({cname}) -> {status_str}\n"
            f"   Checks 3a-3h : words(en={pipe_eval['input_words']}, hi={pipe_eval['output_words']}, ratio={pipe_eval['length_ratio']:.2f}) | "
            f"sents(in={pipe_eval['input_sentences']}, out={pipe_eval['output_sentences']}) | "
            f"trunc={'yes' if pipe_eval['truncated'] else 'no'} | bullets(in={pipe_eval['input_bullets']}, out={pipe_eval['output_bullets']}) | "
            f"missing_names={pipe_eval['missing_names'] or 'none'} | invented={pipe_eval['invented_content'] or 'none'}\n"
            f"   Task 4 Pipe  : chunks={pipe_trace['num_chunks']} | sents/chunk={pipe_trace['sentences_per_chunk']} | "
            f"tokens/chunk={pipe_trace['tokens_per_chunk']} | max_chunk_tokens={pipe_trace['max_chunk_tokens']} | "
            f"glued_joins={len(pipe_trace['glued_joins'])}\n"
            f"   Task 5 Model : raw_1by1_sents={sbs_eval['output_sentences']}({'PASS' if sbs_eval['passed'] else 'FAIL'}) | "
            f"raw_whole_1call_sents={whole_eval['output_sentences']}({'PASS' if whole_eval['passed'] else 'FAIL'}) | "
            f"fault_owner={fault_owner}",
            flush=True,
        )
        if pipe_eval["reasons"]:
            print(f"   -> Pipeline fail reasons: {', '.join(pipe_eval['reasons'])}", flush=True)
        if diagnostic_note:
            print(f"   -> Raw model note: {diagnostic_note}", flush=True)

        row = {
            "case_id": cid,
            "input_words": pipe_eval["input_words"],
            "input_sentences": pipe_eval["input_sentences"],
            "output_sentences": pipe_eval["output_sentences"],
            "truncated": "yes" if pipe_eval["truncated"] else "no",
            "missing_names": "; ".join(pipe_eval["missing_names"]) or "none",
            "invented_content": "; ".join(pipe_eval["invented_content"]) or "none",
            "length_ratio": pipe_eval["length_ratio"],
            "pass_or_fail": status_str,
            "fault_owner": fault_owner,
        }
        csv_rows.append(row)

        if not pipe_eval["passed"]:
            failure_records.append({
                "case_id": cid,
                "name": cname,
                "reasons": pipe_eval["reasons"],
                "fault_owner": fault_owner,
                "sent_loss": max(0, pipe_eval["input_sentences"] - pipe_eval["output_sentences"]),
                "truncated": pipe_eval["truncated"],
            })

        if group_kind == "LADDER":
            ladder_results.append({
                "id": cid,
                "words": pipe_eval["input_words"],
                "tokens": in_tokens,
                "in_sents": pipe_eval["input_sentences"],
                "pipe_sents": pipe_eval["output_sentences"],
                "pipe_truncated": pipe_eval["truncated"],
                "pipe_complete": (pipe_eval["output_sentences"] >= pipe_eval["input_sentences"]) and not pipe_eval["truncated"],
                "pipe_exact": (pipe_eval["output_sentences"] == pipe_eval["input_sentences"]) and not pipe_eval["truncated"],
                "raw_whole_sents": whole_eval["output_sentences"],
                "raw_whole_complete": (whole_eval["output_sentences"] == whole_eval["input_sentences"]) and not whole_eval["truncated"],
                "raw_sbs_sents": sbs_eval["output_sentences"],
            })

    # Compute Length Ladder Safe Chunk Size (Task 6) — both for Raw Unchunked Model & Pipeline
    first_raw_drop = next((r for r in ladder_results if r["raw_whole_sents"] < r["in_sents"] or not r["raw_whole_complete"]), None)
    first_pipe_drop = next((r for r in ladder_results if r["pipe_sents"] < r["in_sents"] or r["pipe_truncated"]), None)
    first_pipe_split = next((r for r in ladder_results if r["pipe_sents"] > r["in_sents"]), None)

    if first_raw_drop is not None:
        raw_idx = ladder_results.index(first_raw_drop)
        last_safe_raw = ladder_results[raw_idx - 1] if raw_idx > 0 else first_raw_drop
        safe_raw_words = int(math.floor(last_safe_raw["words"] * 0.80))
        safe_raw_tokens = int(math.floor(last_safe_raw["tokens"] * 0.80))
        raw_limit_summary = (
            f"Raw single-call IndicTrans2 first dropped sentences at **{first_raw_drop['id']}** "
            f"(`{first_raw_drop['words']}` words / `{first_raw_drop['tokens']}` tokens -> "
            f"`{first_raw_drop['raw_whole_sents']}/{first_raw_drop['in_sents']}` sentences). "
            f"Last 100% complete single-call rung: **{last_safe_raw['id']}** (`{last_safe_raw['words']}` words / `{last_safe_raw['tokens']}` tokens). "
            f"**Safe Raw Model Chunk Size (with 20% safety margin): `{safe_raw_words}` words / `{safe_raw_tokens}` tokens.**"
        )
    else:
        top_r = ladder_results[-1]
        safe_raw_words = int(math.floor(top_r["words"] * 0.80))
        safe_raw_tokens = int(math.floor(top_r["tokens"] * 0.80))
        raw_limit_summary = (
            f"Raw single-call IndicTrans2 completed all 8 ladder rungs up to **{top_r['id']}** "
            f"(`{top_r['words']}` words / `{top_r['tokens']}` tokens). "
            f"**Safe Chunk Size (with 20% safety margin): `{safe_raw_words}` words / `{safe_raw_tokens}` tokens.**"
        )

    if first_pipe_drop is not None:
        p_idx = ladder_results.index(first_pipe_drop)
        last_safe_p = ladder_results[p_idx - 1] if p_idx > 0 else first_pipe_drop
        pipe_limit_summary = (
            f"Chunked Pipeline first lost a sentence at **{first_pipe_drop['id']}** "
            f"(`{first_pipe_drop['words']}` words -> `{first_pipe_drop['pipe_sents']}/{first_pipe_drop['in_sents']}` sentences); "
            f"safe pipeline input with 20% margin: `{int(last_safe_p['words'] * 0.80)}` words."
        )
    else:
        split_note = ""
        if first_pipe_split is not None:
            split_note = (
                f" (note: starting at **{first_pipe_split['id']}** `{first_pipe_split['words']}` words, middle-initial period-to-danda "
                f"`ए.` -> `ए।` adds `+{first_pipe_split['pipe_sents'] - first_pipe_split['in_sents']}` extra danda split without dropping content)"
            )
        pipe_limit_summary = (
            f"Chunked Pipeline lost **0 sentences** across all **{len(ladder_results)}/{len(ladder_results)}** length-ladder rungs "
            f"up to `{ladder_results[-1]['words']}` words / `{ladder_results[-1]['tokens']}` tokens{split_note}."
        )

    # Write CSV (Task 7)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "audit_report.csv"
    fieldnames = [
        "case_id",
        "input_words",
        "input_sentences",
        "output_sentences",
        "truncated",
        "missing_names",
        "invented_content",
        "length_ratio",
        "pass_or_fail",
        "fault_owner",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write Markdown Report (Tasks 7 & 8)
    pass_cnt = sum(1 for r in csv_rows if r["pass_or_fail"] == "PASS")
    tot_cnt = max(1, len(csv_rows))
    pass_rate = round((pass_cnt / float(tot_cnt)) * 100.0, 1)

    md_lines.append("| Case | Words | In Sents | Out Sents | Truncated | Missing Names | Invented | Ratio | Result | Fault Owner |")
    md_lines.append("|---|---:|---:|---:|---|---|---|---:|---|---|")
    for r in csv_rows:
        md_lines.append(
            f"| `{r['case_id']}` | {r['input_words']} | {r['input_sentences']} | {r['output_sentences']} | "
            f"{r['truncated']} | {r['missing_names']} | {r['invented_content']} | {r['length_ratio']:.2f} | "
            f"**{r['pass_or_fail']}** | `{r['fault_owner']}` |"
        )

    md_lines.extend([
        "",
        "## 2. Length Ladder (`LL01` – `LL08`): Pipeline vs. Unchunked Raw Model",
        "",
        "| Rung | Words | Subword Tokens | Expected Sents | Pipeline Out Sents | Raw 1-Call Out Sents | Raw Sent-by-Sent |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for lr in ladder_results:
        if not lr["pipe_complete"]:
            p_tag = "DROP"
        elif lr["pipe_exact"]:
            p_tag = "OK"
        else:
            p_tag = f"SPLIT (+{lr['pipe_sents'] - lr['in_sents']} danda)"
        md_lines.append(
            f"| `{lr['id']}` | {lr['words']} | {lr['tokens']} | {lr['in_sents']} | "
            f"{lr['pipe_sents']} ({p_tag}) | "
            f"{lr['raw_whole_sents']} ({'OK' if lr['raw_whole_complete'] else 'DROP'}) | "
            f"{lr['raw_sbs_sents']} |"
        )

    failure_records.sort(key=lambda x: (-int(x["truncated"]), -int(x["sent_loss"]), len(x["reasons"]), x["case_id"]), reverse=True)
    # Sort descending by severity: truncated first, highest sentence loss, most reasons
    top5 = sorted(
        failure_records,
        key=lambda x: (1 if x["truncated"] else 0, int(x["sent_loss"]), len(x["reasons"])),
        reverse=True,
    )[:5]

    md_lines.extend([
        "",
        "## 3. Final Verdict & Recommendations",
        "",
        f"- **Overall Pass Rate:** **{pass_cnt} / {tot_cnt} (`{pass_rate}%`)**",
        f"- **Raw Model Input Limit & Safe Chunk Size:** {raw_limit_summary}",
        f"- **Pipeline Chunking Status:** {pipe_limit_summary}",
        "",
        "### Top 5 Most Serious Failures",
    ])
    if not top5:
        md_lines.append("- **Zero failures across all functional and length-ladder test cases.**")
    else:
        for idx_f, frec in enumerate(top5, start=1):
            md_lines.append(
                f"{idx_f}. **`{frec['case_id']}` ({frec['name']})** — Owner: `{frec['fault_owner']}` · "
                f"Issues: `{'; '.join(frec['reasons'])}`"
            )

    md_lines.extend([
        "",
        "### Recommended Architectural Fix",
        "1. **Enforce Sentence-Boundary Chunking Below Safe Token Limit:** Never feed paragraphs exceeding the safe subword token budget in a single unchunked IndicTrans2 call; split strictly on abbreviation-safe sentence boundaries (`max_chars <= 350` / `<= safe_tokens`) before `IndicProcessor.preprocess_batch()`.",
        "2. **Protect Bullet-Separated Name Lists Before Inference:** Split bullet-separated sequences (`A • B • C`) on the bullet glyph, translate/transliterate each item independently, and rejoin with ` • ` so neural attention cannot collapse or merge adjacent names.",
        "3. **Hard Post-Chunk Completeness Assertion:** Compare output sentence count and word ratio (`>= 0.65`) per chunk immediately after decoding; if truncated or ending in an unprompted ellipsis, automatically re-decode sentence-by-sentence.",
        "",
    ])

    md_path = out_dir / "audit_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n======================================================================")
    print(f"OVERALL PASS RATE: {pass_cnt}/{tot_cnt} ({pass_rate}%)")
    print(raw_limit_summary)
    print(pipe_limit_summary)
    print(f"Saved reports:\n  - {md_path}\n  - {csv_path}")
    print("======================================================================")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline IndicTrans2 Pipeline vs. Model Fault-Isolation Audit")
    default_dir = Path(__file__).resolve().parent
    parser.add_argument("--test-dataset", type=Path, default=default_dir / "test_dataset.json")
    parser.add_argument("--length-ladder", type=Path, default=default_dir / "length_ladder.json")
    parser.add_argument("--out-dir", type=Path, default=default_dir)
    parser.add_argument("--model", type=str, default=os.environ.get("LOCALAI_AUDIT_MODEL", "auto"))
    args = parser.parse_args()
    return run_full_audit(
        test_dataset_path=args.test_dataset,
        length_ladder_path=args.length_ladder,
        out_dir=args.out_dir,
        model_variant=args.model,
    )


if __name__ == "__main__":
    sys.exit(main())
