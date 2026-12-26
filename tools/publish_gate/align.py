"""G2/G3: sentence alignment of source EN against text extracted from the final PDF.

Embeddings: LaBSE (setu4993/LaBSE through `transformers`). Alignment: monotonic dynamic programme
over 1-1, 1-2, 2-1 merges with skip moves (a light Vecalign-style aligner). A sentence is only compared
with translated sentences near the same place in the book.
`ALIGN_MIN_COSINE` is provisional: it must be calibrated on pages the editor approves.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .languages import gate_language

ALIGN_MIN_COSINE = 0.55          # provisional, see module docstring
_SRC_SKIP = -0.20
_TGT_SKIP = -0.10
_BAND_FRAC = 0.30

_ABBREV = (
    "Dr", "Prof", "Mr", "Mrs", "Ms", "St", "Jr", "Sr", "vs", "etc", "No", "Vol", "Vols", "Fig",
    "Ph.D", "Ph.M", "M.S.W", "LL.D", "U.S", "U.K", "i.e", "e.g", "Lt", "Gov", "Co", "Inc", "Ltd", "pp", "ed",
)
_EN_END = re.compile(r"(?<=[.!?])[\"\u201d\u2019')\]]*\s+(?=[\"\u201c\u2018'(\[]*[A-Z0-9])")
TERMINAL_RE = re.compile(r"[\u0964\u0965.?!][\"\u201d\u2019')\]]*\s*$")


def split_sentences_en(text: str) -> List[str]:
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if not text:
        return []
    parts: List[str] = []
    start = 0
    for m in _EN_END.finditer(text):
        end = m.start()
        head = text[start:end].rstrip("\"\u201d\u2019')]")
        last = head.split()[-1] if head.split() else ""
        if last.rstrip(".") in _ABBREV or re.fullmatch(r"(?:[A-Z]\.)+", last) or re.fullmatch(r"\(?[A-Z]\.", last):
            continue
        parts.append(text[start:m.end()].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def split_sentences_hi(text: str) -> List[str]:
    return split_sentences(text, "hin")


def split_sentences(text: str, target_lang: str) -> List[str]:
    """Sentences of the translated text, divided at the marks of its language."""
    lang = gate_language(target_lang)
    # These languages have their own sentence mark, so a full stop there is an abbreviation or a number.
    marks = lang.strong_ends() if lang.code in ("hin", "ben", "asm", "urd") else lang.ends
    end = re.compile(rf"(?<=[{re.escape(marks)}])[\"\u201d\u2019')\]\u00bb]*\s+")
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if not text:
        return []
    out, start = [], 0
    for m in end.finditer(text):
        out.append(text[start:m.end()].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


_MODEL: Dict[str, Any] = {}


def labse_embed(texts: List[str]) -> np.ndarray:
    """L2-normalised LaBSE embeddings (pooler output)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if "m" not in _MODEL:
        _MODEL["tok"] = AutoTokenizer.from_pretrained("setu4993/LaBSE")
        _MODEL["m"] = AutoModel.from_pretrained("setu4993/LaBSE").eval()
    tok, model = _MODEL["tok"], _MODEL["m"]
    if not texts:
        return np.zeros((0, 768), dtype="float32")
    # Batch sentences of like length: a batch is padded to its longest one, and padding costs time and memory.
    order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
    outs: List[np.ndarray] = []
    for i in range(0, len(order), 32):
        batch = [texts[k] for k in order[i:i + 32]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.inference_mode():
            vec = model(**enc).pooler_output
        vec = torch.nn.functional.normalize(vec, dim=1)
        outs.append(vec.cpu().numpy())
    sorted_vecs = np.vstack(outs)
    out = np.empty_like(sorted_vecs)
    out[order] = sorted_vecs
    return out


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


# How a step of the alignment was reached. The order is the order of preference when two steps score the same.
_NONE, _21, _12, _11, _DROP_SRC, _DROP_TGT = range(6)
_STEP = {_21: (2, 1), _12: (1, 2), _11: (1, 1), _DROP_SRC: (1, 0), _DROP_TGT: (0, 1)}  # (source, target) used


def _nearby(i: int, n: int, m: int) -> Tuple[int, int]:
    """Translated positions [lo, hi) that source position `i` may be matched near."""
    center = i * m / max(1, n)
    half = _BAND_FRAC * m + 25
    return max(0, math.ceil(center - half)), min(m, math.floor(center + half)) + 1


def _best_path(es: np.ndarray, et: np.ndarray, es2: np.ndarray, et2: np.ndarray) -> Tuple[List[int], List[np.ndarray]]:
    """Dynamic programme over nearby positions only.

    Only the two previous rows of scores are held, and one byte per nearby position to walk the path back, so
    memory grows with sentences x window, not with a table of every sentence against every other.
    """
    n, m = len(es), len(et)
    starts: List[int] = []
    moves: List[np.ndarray] = []
    rows: Dict[int, Tuple[int, np.ndarray]] = {}
    for i in range(n + 1):
        lo, hi = _nearby(i, n, m)
        width = hi - lo
        steps = np.full((4, width), -np.inf)  # _21, _12, _11, _DROP_SRC

        def earlier(row: int, back: int) -> Tuple[slice, np.ndarray]:
            """Scores of `row` at (j - back) for the j of this row where that position was nearby."""
            start, scores = rows[row]
            first = max(lo, start + back)
            last = max(first, min(hi, start + len(scores) + back))
            return slice(first - lo, last - lo), scores[first - back - start:last - back - start]

        def matched(kind: int, row: int, back: int, sources: np.ndarray, targets: np.ndarray) -> None:
            where, scores = earlier(row, back)
            if scores.size:
                j0 = where.start + lo - back
                sims = targets[j0:j0 + scores.size] @ sources[row]
                steps[kind - _21, where] = scores + sims - 0.5

        if i >= 2:
            matched(_21, i - 2, 1, es2, et)
        if i >= 1:
            if m > 1:
                matched(_12, i - 1, 2, es, et2)
            matched(_11, i - 1, 1, es, et)
            where, scores = earlier(i - 1, 0)
            steps[_DROP_SRC - _21, where] = scores + _SRC_SKIP
        best = steps.max(axis=0)
        how = np.where(np.isfinite(best), steps.argmax(axis=0) + _21, _NONE).astype(np.int8)
        if i == 0:
            best[0] = 0.0
        # A translated sentence may also be passed over, any number in a row: a running maximum along the row.
        drift = _TGT_SKIP * np.arange(width)
        reached = np.maximum.accumulate(best - drift) + drift
        how[reached > best + 1e-9] = _DROP_TGT
        rows[i] = (lo, reached)
        rows.pop(i - 2, None)
        starts.append(lo)
        moves.append(how)
    return starts, moves


def align(src: List[str], tgt: List[str], embed_fn: Callable[[List[str]], np.ndarray] = labse_embed) -> Dict[str, Any]:
    n, m = len(src), len(tgt)
    if n == 0 or m == 0:
        return {"pairs": [], "unaligned_src": list(range(n)), "extra_tgt": list(range(m))}
    es, et = embed_fn(src), embed_fn(tgt)
    # merged target spans (j, j+1) and merged source spans (i, i+1)
    et2 = _norm(et[:-1] + et[1:]) if m > 1 else np.zeros((0, et.shape[1]), dtype=et.dtype)
    es2 = _norm(es[:-1] + es[1:]) if n > 1 else np.zeros((0, es.shape[1]), dtype=es.dtype)

    starts, moves = _best_path(es, et, es2, et2)
    i, j = n, m
    pairs: List[Dict[str, Any]] = []
    while (i, j) != (0, 0):
        how = int(moves[i][j - starts[i]])
        if how == _NONE:
            break
        di, dj = _STEP[how]
        pi, pj = i - di, j - dj
        if di and dj:
            source = es2[pi] if di == 2 else es[pi]
            target = et2[pj] if dj == 2 else et[pj]
            name = {_21: "21", _12: "12", _11: "11"}[how]
            pairs.append(
                {"src": list(range(pi, i)), "tgt": list(range(pj, j)), "cos": round(float(source @ target), 4), "move": name}
            )
        i, j = pi, pj
    pairs.reverse()
    good = [p for p in pairs if p["cos"] >= ALIGN_MIN_COSINE]
    covered = {k for p in good for k in p["src"]}
    t_cov = {k for p in good for k in p["tgt"]}
    return {
        "pairs": good,
        "weak_pairs": [p for p in pairs if p["cos"] < ALIGN_MIN_COSINE],
        "unaligned_src": [k for k in range(n) if k not in covered],
        "extra_tgt": [k for k in range(m) if k not in t_cov],
    }


def fragments(
    src: List[str], tgt: List[str], result: Dict[str, Any], target_lang: str = "hin"
) -> List[Dict[str, Any]]:
    """Target sentences with no terminal mark whose aligned source sentence is complete."""
    frag: List[Dict[str, Any]] = []
    terminal = gate_language(target_lang).terminal()
    tgt_to_src: Dict[int, List[int]] = {}
    for p in result["pairs"] + result.get("weak_pairs", []):
        for t in p["tgt"]:
            tgt_to_src.setdefault(t, []).extend(p["src"])
    for t_idx, t_text in enumerate(tgt):
        if terminal.search(t_text) or len(t_text.split()) <= 6:
            continue
        srcs = tgt_to_src.get(t_idx, [])
        src_complete = (not srcs) or all(TERMINAL_RE.search(src[s]) for s in srcs)
        if src_complete:
            frag.append({"tgt_index": t_idx, "text": t_text[:80], "aligned_src": srcs[:2]})
    return frag
