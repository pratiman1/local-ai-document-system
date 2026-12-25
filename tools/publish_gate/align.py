"""G2/G3: sentence alignment of source EN against text extracted from the final PDF.

Embeddings: LaBSE (setu4993/LaBSE through `transformers`). Alignment: monotonic dynamic programme
over 1-1, 1-2, 2-1 merges with skip moves (a light Vecalign-style aligner).
`ALIGN_MIN_COSINE` is provisional: it must be calibrated on pages the editor approves.
"""

from __future__ import annotations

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
    outs: List[np.ndarray] = []
    for i in range(0, len(texts), 32):
        batch = texts[i:i + 32]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.inference_mode():
            vec = model(**enc).pooler_output
        vec = torch.nn.functional.normalize(vec, dim=1)
        outs.append(vec.cpu().numpy())
    return np.vstack(outs) if outs else np.zeros((0, 768), dtype="float32")


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def align(src: List[str], tgt: List[str], embed_fn: Callable[[List[str]], np.ndarray] = labse_embed) -> Dict[str, Any]:
    n, m = len(src), len(tgt)
    if n == 0 or m == 0:
        return {"pairs": [], "unaligned_src": list(range(n)), "extra_tgt": list(range(m))}
    es, et = embed_fn(src), embed_fn(tgt)
    sim11 = es @ et.T
    # merged target spans (j, j+1) and merged source spans (i, i+1)
    et2 = _norm(et[:-1] + et[1:]) if m > 1 else np.zeros((0, et.shape[1]))
    es2 = _norm(es[:-1] + es[1:]) if n > 1 else np.zeros((0, es.shape[1]))
    sim12 = es @ et2.T if m > 1 else np.zeros((n, 0))      # src i vs tgt j..j+1
    sim21 = es2 @ et.T if n > 1 else np.zeros((0, m))      # src i..i+1 vs tgt j

    NEG = -1e9
    dp = np.full((n + 1, m + 1), NEG)
    bt: Dict[Tuple[int, int], Tuple[int, int, str]] = {}
    dp[0, 0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            cur = dp[i, j]
            if cur <= NEG / 2:
                continue
            center = i * m / max(1, n)
            if abs(j - center) > _BAND_FRAC * m + 25:
                continue
            cands = []
            if i < n:
                cands.append((i + 1, j, cur + _SRC_SKIP, "skip_src"))
            if j < m:
                cands.append((i, j + 1, cur + _TGT_SKIP, "skip_tgt"))
            if i < n and j < m:
                cands.append((i + 1, j + 1, cur + float(sim11[i, j]) - 0.5, "11"))
            if i < n and j + 1 < m:
                cands.append((i + 1, j + 2, cur + float(sim12[i, j]) - 0.5, "12"))
            if i + 1 < n and j < m:
                cands.append((i + 2, j + 1, cur + float(sim21[i, j]) - 0.5, "21"))
            for ni, nj, sc, mv in cands:
                if sc > dp[ni, nj]:
                    dp[ni, nj] = sc
                    bt[(ni, nj)] = (i, j, mv)
    i, j = n, m
    pairs: List[Dict[str, Any]] = []
    while (i, j) != (0, 0) and (i, j) in bt:
        pi, pj, mv = bt[(i, j)]
        if mv in ("11", "12", "21"):
            s_idx = list(range(pi, i))
            t_idx = list(range(pj, j))
            if mv == "11":
                sc = float(sim11[pi, pj])
            elif mv == "12":
                sc = float(sim12[pi, pj])
            else:
                sc = float(sim21[pi, pj])
            pairs.append({"src": s_idx, "tgt": t_idx, "cos": round(sc, 4), "move": mv})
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
