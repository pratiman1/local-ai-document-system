"""
services/originality_audit.py
-----------------------------
100% Offline Publication Naturalness, Burstiness & Originality (Plagiarism-Safety) Audit.

Helps human editors ensure translated books read as authentic, natural human-translated prose
without brittle anti-detector hacks:
  1. Machine-Translation / AI-Style Pattern & Calque Detector (English + Indic).
  2. Sentence-Length Burstiness Analyzer (coefficient of variation across sentences).
  3. 6-Word N-Gram Originality & Repetition / Reference-Overlap Checker.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+|\n+")
_WORD_RE = re.compile(r"[^\s.,!?।॥;:\"'()\[\]{}]+")

# Stiff machine-translation & generic AI-prose patterns (English + Indic)
_CALQUE_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("Hindi passive calque ('द्वारा किया गया था')", re.compile(r"द्वारा\s+किया\s+गया\s+था")),
    ("Hindi MT filler ('यह कहा जा सकता है कि')", re.compile(r"यह\s+कहा\s+जा\s+सकता\s+है\s+कि")),
    ("Hindi literal calque ('के मामले में')", re.compile(r"के\s+मामले\s+में")),
    ("Hindi cliché ('एक महत्वपूर्ण भूमिका निभाता')", re.compile(r"एक\s+महत्वपूर्ण\s+भूमिका\s+निभाता")),
    ("AI filler ('it is important to note')", re.compile(r"\bit\s+is\s+important\s+to\s+note\b", re.IGNORECASE)),
    ("AI filler ('in conclusion,')", re.compile(r"\bin\s+conclusion\s*,", re.IGNORECASE)),
    ("AI cliché ('delve into')", re.compile(r"\bdelve\s+into\b", re.IGNORECASE)),
    ("AI cliché ('tapestry of')", re.compile(r"\btapestry\s+of\b", re.IGNORECASE)),
    ("AI transition overuse ('furthermore,')", re.compile(r"\bfurthermore\s*,", re.IGNORECASE)),
    ("AI transition overuse ('moreover,')", re.compile(r"\bmoreover\s*,", re.IGNORECASE)),
)


def _tokenize_words(text: str) -> List[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "") if w.strip()]


def _extract_shingles(tokens: Sequence[str], n: int = 6) -> List[str]:
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def detect_mt_patterns(segments: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detects stiff MT calques and repetitive consecutive sentence starters per segment."""
    hits: List[Dict[str, Any]] = []
    for seg in segments:
        sid = str(seg.get("id") or "")
        ch = int(seg.get("chapter", 1))
        txt = str(seg.get("target") or seg.get("source") or "").strip()
        if not txt:
            continue

        for label, pat in _CALQUE_PATTERNS:
            matches = pat.findall(txt)
            if matches:
                hits.append({
                    "segment_id": sid,
                    "chapter": ch,
                    "pattern": label,
                    "count": len(matches),
                    "hint": "Rewrite naturally in the author's voice.",
                })

        # Flag 3+ consecutive sentences starting with the exact same word (skip bullet glyphs & bare list indices)
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(txt) if s.strip()]
        starters = []
        _SKIP_STARTERS = frozenset({"•", "●", "▪", "◦", "■", "◆", "-", "–", "—", "*"})
        for st_s in sents:
            if st_s[:1] in _SKIP_STARTERS:
                continue
            ws = _tokenize_words(st_s)
            if ws and ws[0] not in _SKIP_STARTERS and not ws[0].isdigit():
                starters.append(ws[0])
        streak = 1
        for i in range(1, len(starters)):
            if starters[i] == starters[i - 1]:
                streak += 1
                if streak == 3:
                    hits.append({
                        "segment_id": sid,
                        "chapter": ch,
                        "pattern": f"Repetitive sentence starter ('{starters[i]}')",
                        "count": 3,
                        "hint": "Vary sentence openings for natural rhythm.",
                    })
            else:
                streak = 1
    return hits


def compute_burstiness(segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes sentence-length burstiness (coefficient of variation = std / mean) across
    all translated sentences. Natural human prose typically shows CV >= 0.30.
    """
    lengths: List[int] = []
    for seg in segments:
        txt = str(seg.get("target") or seg.get("source") or "").strip()
        if not txt:
            continue
        for st_s in _SENT_SPLIT_RE.split(txt):
            ws = _tokenize_words(st_s)
            if ws:
                lengths.append(len(ws))

    if len(lengths) < 2:
        return {
            "sentence_count": len(lengths),
            "mean_words": float(lengths[0]) if lengths else 0.0,
            "std_words": 0.0,
            "cv": 0.0,
            "burstiness_score": 100 if lengths else 0,
            "flat_cadence_warning": False,
        }

    mean_v = sum(lengths) / float(len(lengths))
    var_v = sum((x - mean_v) ** 2 for x in lengths) / float(len(lengths))
    std_v = math.sqrt(var_v)
    cv = round(std_v / max(0.1, mean_v), 3)
    # Map CV [0.0 .. 0.60+] cleanly into [15 .. 100]
    score = int(max(15, min(100, round((cv / 0.50) * 100.0))))
    return {
        "sentence_count": len(lengths),
        "mean_words": round(mean_v, 2),
        "std_words": round(std_v, 2),
        "cv": cv,
        "burstiness_score": score,
        "flat_cadence_warning": cv < 0.25,
    }


def check_originality_and_overlap(
    segments: Sequence[Dict[str, Any]],
    *,
    reference_text: str = "",
    shingle_size: int = 6,
) -> Dict[str, Any]:
    """
    Checks for:
      1. Internal cross-segment / cross-chapter duplicated passages (6-word n-gram shingles).
      2. Optional overlap against an uploaded/pasted reference text (plagiarism-safety check).
    """
    n = max(4, int(shingle_size))
    shingle_owners: Dict[str, List[str]] = defaultdict(list)
    all_book_shingles: List[str] = []

    for seg in segments:
        sid = str(seg.get("id") or "")
        txt = str(seg.get("target") or seg.get("source") or "").strip()
        toks = _tokenize_words(txt)
        shingles = _extract_shingles(toks, n=n)
        all_book_shingles.extend(shingles)
        for sh in set(shingles):
            shingle_owners[sh].append(sid)

    duplicate_spans: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[str, str]] = set()
    for sh, owners in shingle_owners.items():
        if len(owners) >= 2:
            pair = (owners[0], owners[1])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                duplicate_spans.append({
                    "segment_a": owners[0],
                    "segment_b": owners[1],
                    "matched_phrase": sh,
                })

    ref_overlap_pct = 0.0
    ref_matches: List[str] = []
    if (reference_text or "").strip() and all_book_shingles:
        ref_set = set(_extract_shingles(_tokenize_words(reference_text), n=n))
        if ref_set:
            unique_book = set(all_book_shingles)
            overlap = sorted(unique_book.intersection(ref_set))
            ref_overlap_pct = round((len(overlap) / float(max(1, len(unique_book)))) * 100.0, 1)
            ref_matches = overlap[:15]

    internal_penalty = min(40, len(duplicate_spans) * 8)
    ref_penalty = int(round(ref_overlap_pct * 0.8))
    originality_score = max(0, min(100, 100 - internal_penalty - ref_penalty))

    return {
        "originality_score": originality_score,
        "duplicate_spans": duplicate_spans[:25],
        "duplicate_count": len(duplicate_spans),
        "reference_overlap_pct": ref_overlap_pct,
        "reference_matched_phrases": ref_matches,
    }


def run_naturalness_and_originality_audit(
    segments: Sequence[Dict[str, Any]],
    *,
    reference_text: str = "",
) -> Dict[str, Any]:
    """Runs the complete offline Publication Naturalness, Burstiness & Originality Audit."""
    calque_hits = detect_mt_patterns(segments)
    burst = compute_burstiness(segments)
    orig = check_originality_and_overlap(segments, reference_text=reference_text)

    calque_penalty = min(45, len(calque_hits) * 9)
    naturalness_score = max(0, min(100, int(round((burst["burstiness_score"] * 0.45) + ((100 - calque_penalty) * 0.55)))))

    recommendations: List[str] = []
    if calque_hits:
        recommendations.append(f"Rewrite {len(calque_hits)} stiff translation pattern(s) in natural author prose.")
    if burst["flat_cadence_warning"]:
        recommendations.append("Vary short and long sentences. Current sentence cadence is too uniform.")
    if orig["duplicate_count"] > 0:
        recommendations.append(f"Review {orig['duplicate_count']} repeated passage(s) across segments.")
    if orig["reference_overlap_pct"] >= 15.0:
        recommendations.append(f"High reference overlap ({orig['reference_overlap_pct']}%). Rephrase matching passages.")
    if not recommendations:
        recommendations.append("Natural cadence and high originality. Ready for publication.")

    return {
        "naturalness_score": naturalness_score,
        "burstiness": burst,
        "originality": orig,
        "calque_hits": calque_hits,
        "recommendations": recommendations,
    }
