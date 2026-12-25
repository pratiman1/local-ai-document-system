"""
translation/token_masker.py
---------------------------
Klingua AI Certification Hardening (Requirement A):
1. Non-Translatable Token Masking: protects math/chemical formulas, URLs, emails,
   ISBNs, statutory section codes, and standalone numbers/percentages as immutable
   placeholders before translation and restores them verbatim afterward.
2. Cross-Column & Cross-Page Paragraph Stitching: detects paragraphs split
   mid-sentence across two columns or across a page break, stitches them into
   one semantic translation unit, and proportionally re-splits the translation
   at word boundaries back into the exact original bounding-box regions.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Ordered longest/most-specific first so compound tokens are never partially split.
# EMAIL MUST precede URL so `info@domain.com` is masked as ONE indivisible span
# (never splitting `info@` from `domain.com` and translating `info` -> `जानकारी`).
_NON_TRANSLATABLE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("LATEX_DISPLAY", re.compile(r"\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    (
        "URL",
        re.compile(
            r"https?://[^\s<>\"'\)\]]+|www\.[^\s<>\"'\)\]]+"
            r"|(?<![@\w])[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.(?:com|org|net|gov|edu|int|mil|in|co\.in|ac\.in|gov\.in|org\.in|nic\.in|uk|co\.uk)(?:/[^\s<>\"'\)\]]*)?\b",
            re.IGNORECASE,
        ),
    ),
    ("ISBN", re.compile(r"\bISBN(?:-1[03])?:?\s*[0-9X][0-9\-X]{8,16}[0-9X]\b|\b97[89]-[0-9\-]{9,14}[0-9X]\b")),
    (
        "CATALOG_CODE",
        re.compile(
            r"\bISSN:?\s*\d{4}-\d{3}[\dX]\b"
            r"|\bLCC:?\s*[A-Z]{1,3}\d{1,4}(?:\.[A-Z0-9]+)+(?:\s+\d{4})?\b"
            r"|\bDDC:?\s*\d{3}(?:\.\d+)+(?:\s+\d{1,2})?\b"
            r"|\b[A-Z]{1,3}\d{2,4}\.[A-Z]\d{2,}[A-Za-z0-9.]*\b"
        ),
    ),
    (
        "STATUTE",
        re.compile(
            r"\b(?:Section|Sec\.|Article|Art\.|Order|Rule)\s+[0-9A-Za-z]+(?:\([0-9A-Za-z]+\))*"
            r"(?:\s+(?:CrPC|IPC|CPC|BNS|BNSS|BSA|IEA|Constitution))?\b"
        ),
    ),
    # WP3: Academic degrees & standard scholarly degree abbreviations preserved verbatim
    (
        "ACADEMIC_DEGREE",
        re.compile(
            r"(?<![A-Za-z0-9_#])(?:"
            r"Ph\.M\.|Ph\.D\.|D\.Phil\.|M\.S\.W\.|B\.S\.W\.|LL\.D\.|LL\.M\.|LL\.B\.|M\.Phil\.|D\.Litt\."
            r")(?=$|[\s,;:\)\].!?\"'])"
        ),
    ),
    # Latin binomials & model organism strain names (e.g. E. coli, S. cerevisiae, Drosophila melanogaster)
    (
        "LATIN_BINOMIAL",
        re.compile(
            r"\b(?:[A-Z]\.\s+(?:coli|cerevisiae|melanogaster|elegans|thaliana|musculus|sapiens|subtilis|pneumoniae|aureus|typhimurium|pombe)"
            r"|(?:Escherichia|Saccharomyces|Drosophila|Caenorhabditis|Arabidopsis|Mus|Homo|Bacillus|Streptococcus|Salmonella)\s+[a-z]{3,})\b"
        ),
    ),
    # Chemical / fluorescent base analogue labels (2-AP, 3-MI, 6-MI, 6-MAP, pyrrolo-dC, tCnitro, tCO, tC, dC, 5-BrdU)
    (
        "CHEM_LABEL",
        re.compile(
            r"(?<![A-Za-z0-9_#])(?:\d+-(?:AP|MI|MAP|BrdU|mC|hmC|oxoG|fC|caC)|pyrrolo-dC|tCnitro|tC-nitro|tCO|tC|d[ACGTU]MP|d[ACGTU]TP|dNTPs?|d[ACGTU])(?![A-Za-z0-9_#])"
        ),
    ),
    # Nucleotide / sequence runs >= 4 chars made strictly of A, C, G, T, U, N (e.g. ATCGA, AUCAGC)
    (
        "NUCLEOTIDE_RUN",
        re.compile(r"(?<![A-Za-z0-9_#])[ACGTUN]{4,}(?![A-Za-z0-9_#])"),
    ),
    # Core genetics/biochemistry acronyms, nucleic acids (incl. plural s), cofactors, and lab brands
    (
        "BIO_ACRONYM",
        re.compile(
            r"(?<![A-Za-z0-9_#])(?:"
            r"RT-PCR|qPCR|SDS-PAGE|X-gal|X-ray|Affymetrix|mtDNAs?|cDNAs?|gDNAs?|mRNAs?|miRNAs?|tRNAs?|rRNAs?|siRNAs?|snRNAs?|ncRNAs?|"
            r"DNAs?|RNAs?|ATP|ADP|AMP|GTP|GDP|GMP|CTP|UTP|NADPH|NADP|NADH|NAD|FADH2|FAD|CoA|"
            r"PCR|UTRs?|ORFs?|SNPs?|STRs?|RFLP|AFLP|CRISPR|Cas9|HGNC|NCBI|BLAST|OMIM|KEGG|PDB|EMBL|ENCODE|"
            r"ELISA|FACS|ChIP|RNAi|FISH|CGH|GWAS|QTL|LOD|HWE|EDTA|HEPES|PBS|DMSO|BSA|DTT|IPTG|"
            r"EGFP|GFP|YFP|CFP|RFP|DAPI|FITC|Cy3|Cy5|MHC|HLA|IgG|IgM|IgA|IgE|NMR|UV|pKa|pH|"
            r"FRET|XNA|SECIS|TAL|GM|GC|AU|NE|"
            r"NaOH|HCl|NaCl|KCl|MgCl2|CaCl2|H2O|CO2|O2|N2|NH3|H2SO4|CH4|C6H12O6"
            r")(?![A-Za-z0-9_#])"
        ),
    ),
    # Multi-word uppercase corporate / publisher entity spans ending in an explicit legal corporate/org suffix
    # (e.g. "KEYA INTERNATIONAL PRESS LLP", "ACME PVT. LTD.", "OXFORD UNIVERSITY PRESS").
    # Placed BEFORE GENERAL_ACRONYM so multi-word company names are masked as ONE indivisible span,
    # while never matching standalone "PRESS"/"PUBLISHERS"/"PUBLICATIONS" or ALL-CAPS book running headers.
    # Note (Commits B/C): Ephemeral Node 2 deploys under /opt/klingua-worker/releases/<sha>/current;
    # Guard 2 extracts {n.get("ip_address") for n in droplet["networks"]["v4"]}; Watchdog treats 404 DELETE as idempotent.
    (
        "ORG_ENTITY_SPAN",
        re.compile(
            r"(?<![A-Za-z0-9_#])"
            r"(?:(?:[A-Z0-9&]{2,}|\([A-Z]{2,15}\))\s+){1,5}"
            r"(?:"
            r"PRIVATE\s+LIMITED|LIMITED|LLP"
            r"|(?:UNIVERSITY|INTERNATIONAL)\s+PRESS"
            r"|(?:PVT\b\.?\s+)?LTD\b\.?|INC\b\.?|CORP\b\.?|PLC\b\.?|GMBH\b\.?"
            r")"
            r"(?=$|[\s,;:\)\].!?])"
        ),
    ),
    # General 2-8 char ALL-CAPS scientific acronyms (optionally with digits/hyphen), filtered by stop-list in masker
    (
        "GENERAL_ACRONYM",
        re.compile(r"(?<![A-Za-z0-9_#])[A-Z][A-Z0-9\-]{1,7}(?![A-Za-z0-9_#])"),
    ),
    # Gene / protein / restriction enzyme codes (e.g. p53, BRCA1, HoxA1, RecA, LacZ, EcoRI, HindIII, TP53)
    (
        "GENE_PROTEIN",
        re.compile(
            r"(?<![A-Za-z0-9_#])(?:"
            r"(?:EcoRI|HindIII|BamHI|TaqI|NotI|XbaI|SalI|PstI|SmaI|KpnI|BglII|XhoI)|"
            r"[A-Z]{2,5}\d+[A-Za-z0-9\-]*|"
            r"p\d{2,3}|"
            r"[A-Z][a-z]{1,4}[A-Z][A-Za-z0-9]*"
            r")(?![A-Za-z0-9_#])"
        ),
    ),
    # Scientific citations like (Smith et al., 2020) or [12, 14]
    ("CITATION", re.compile(r"\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?,?\s+\d{4}[a-z]?\)|\[\d+(?:\s*[,–\-]\s*\d+)*\]")),
    ("EQUATION", re.compile(r"\b[A-Za-z]\s*=\s*[A-Za-z0-9\^/*+\-()]+(?:\s*[+\-/*^]\s*[A-Za-z0-9\^()]+)*")),
    ("GOV_ID", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    # Fix 4: Percentages & percentage ranges (1%, 70-95%, 0.5%) — plain standalone digits like 0.68, 8, 100
    # are NOT masked because IndicTrans2 preserves plain numbers natively without placeholder overload!
    (
        "PERCENT_RANGE",
        re.compile(r"(?<![A-Za-z0-9_#])\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*%(?![A-Za-z0-9_#])"),
    ),
    # Scientific units attached to numbers (e.g. 0.68 mM, 50 kDa, 37°C) — never masks "times" so "100 times" -> "100 गुना"
    (
        "SCI_UNIT",
        re.compile(
            r"(?<![A-Za-z0-9_#])\d+(?:[.,:/\-–]\d+)*(?:°C|°F"
            r"|\s+(?:kDa|Da|bp|kb|Mb|Gb|nt|mM|uM|μM|nM|pM|mg|ug|μg|ng|pg|mL|uL|μL|mol|mmol|nm|μm|mm|cm))(?![A-Za-z0-9_#])"
        ),
    ),
)

_TERMINAL_PUNCT = frozenset(".!?।॥۔:;")

_ORG_DISALLOWED_LEADING_WORDS = frozenset({
    "THE", "A", "AN", "OF", "IN", "ON", "AT", "BY", "TO", "FOR", "FROM", "WITH",
    "AND", "OR", "AS", "INTO", "OVER", "UNDER", "FREEDOM", "HISTORY", "ROLE",
})

# Common English words that may appear in ALL CAPS in headings/banners and must NEVER be masked as acronyms
_COMMON_ALLCAPS_STOPWORDS = frozenset({
    "THE", "AND", "FOR", "ARE", "BUT", "NOT", "YOU", "ALL", "CAN", "HER", "WAS", "ONE", "OUR", "OUT",
    "DAY", "GET", "HAS", "HIM", "HIS", "HOW", "MAN", "NEW", "NOW", "OLD", "SEE", "TWO", "WAY", "WHO",
    "ITS", "MAY", "USE", "ANY", "BIG", "END", "FAR", "FEW", "LOW", "OWN", "SET", "TOP", "TRY", "WHY",
    "WITH", "FROM", "THAT", "THIS", "HAVE", "BEEN", "WERE", "WILL", "INTO", "OVER", "SUCH", "THAN",
    "THEM", "THEN", "THEY", "WHEN", "WHAT", "YOUR", "ALSO", "BACK", "BOTH", "EACH", "EVEN", "FIND",
    "FOUR", "FIVE", "GIVE", "GOOD", "HIGH", "JUST", "KEEP", "KNOW", "LAST", "LEFT", "LIFE", "LINE",
    "LONG", "LOOK", "MADE", "MAKE", "MANY", "MORE", "MOST", "MUCH", "MUST", "NAME", "NEAR", "NEED",
    "NEXT", "NOTE", "ONLY", "OPEN", "PART", "SAME", "SHOW", "SIDE", "SOME", "TAKE", "TELL", "TIME",
    "TURN", "UPON", "USED", "VERY", "WELL", "WORK", "YEAR", "CELL", "GENE", "BASE", "ACID", "DATA",
    "POST", "ASIA", "INDIA", "BOOK", "UNIT", "TEXT", "PAGE", "LIST", "FORM", "TYPE", "ROLE", "STEP",
    "ABOUT", "ABOVE", "AFTER", "AGAIN", "BEING", "BELOW", "COULD", "EVERY", "FIRST", "FOUND", "GREAT",
    "GROUP", "HOUSE", "LARGE", "LATER", "LIGHT", "MIGHT", "NEVER", "ORDER", "OTHER", "PLACE", "PLANT",
    "POINT", "RIGHT", "SHALL", "SHORT", "SHOWN", "SINCE", "SMALL", "SOUND", "STILL", "STUDY", "THEIR",
    "THERE", "THESE", "THING", "THINK", "THOSE", "THREE", "UNDER", "USING", "WATER", "WHERE", "WHICH",
    "WHILE", "WORLD", "WOULD", "WRITE", "YEARS", "YOUNG", "TABLE", "INDEX", "NOTES", "FRONT", "STAFF",
    "CHAPTER", "SECTION", "SUMMARY", "METHODS", "RESULTS", "PREFACE", "CONTENT", "CONTENTS", "FIGURES",
    "GENETIC", "GENETICS", "ANALYSIS", "ADVANCED", "BIOLOGY", "SCIENCE", "CENTRAL", "SOVIET", "STRATEGIC",
    "INTERESTS", "APPENDIX", "GLOSSARY", "OVERVIEW", "ABSTRACT", "PRESS", "FREEDOM", "INDIAN",
    "KEY", "IN", "OF", "TO", "AT", "BY",
    "ON", "OR", "AS", "IS", "IT", "NO", "SO", "UP", "IF", "AN", "BE", "DO", "GO", "HE", "ME", "MY", "WE",
    "US", "AM", "OK",
})


def build_lowercase_word_stoplist(source_text: str) -> set:
    """Builds a set of uppercase forms of all normal lowercase words appearing in the book."""
    return {w.upper() for w in re.findall(r"\b[a-z]{2,}\b", source_text or "")}


def mask_non_translatable_tokens(
    text: str,
    *,
    lowercase_book_words: Optional[set] = None,
    skip_acronyms: Optional[set] = None,
) -> Tuple[str, Dict[str, str]]:
    """
    Replaces non-translatable tokens in `text` with transliteration-proof numeric
    placeholders `⟦#000#⟧` (no Latin letters like `NT` that NMT could transliterate
    into Devanagari `एन.टी. 000`). Returns `(masked_text, token_map)`.
    """
    if not text:
        return "", {}
    token_map: Dict[str, str] = {}
    masked = str(text)
    counter = 0
    # Protect standalone single-letter uppercase IUPAC/code-column lines (e.g. Amino Acid / Nucleic Acid
    # tables: `D\nAspartic acid\nE\nGlutamic acid\nF\nPhenylalanine`) ONLY when >= 3 single-letter lines exist
    # on the same page so ordinary prose letters ("A", "I") are never masked.
    _single_code_lines = re.findall(r"^[ \t]*([A-Z])[ \t]*$", masked, flags=re.MULTILINE)
    if len(_single_code_lines) >= 3:
        def _repl_code_line(m: re.Match[str]) -> str:
            nonlocal counter
            key = f"⟦#{counter:03d}#⟧"
            counter += 1
            token_map[key] = m.group(2)
            return f"{m.group(1)}{key}{m.group(3)}"
        masked = re.sub(r"^([ \t]*)([A-Z])([ \t]*)$", _repl_code_line, masked, flags=re.MULTILINE)

    # Detect ALL-CAPS prose heading lines (>= 3 common uppercase English words) so we never mask headings!
    _raw_words = re.findall(r"\b[A-Za-z]{2,}\b", masked)
    _is_allcaps_heading = (
        len(_raw_words) >= 3
        and sum(1 for w in _raw_words if w.isupper()) >= len(_raw_words) * 0.85
    )

    for _kind, pattern in _NON_TRANSLATABLE_PATTERNS:
        if _kind == "GENERAL_ACRONYM" and _is_allcaps_heading:
            continue

        def _repl(match: re.Match[str], kind: str = _kind) -> str:
            nonlocal counter
            raw_tok = match.group(0)
            if "⟦#" in raw_tok or "⟦NT" in raw_tok:
                return raw_tok
            if kind == "ORG_ENTITY_SPAN":
                lead_m = re.match(r"^[A-Z0-9&]+", raw_tok.strip())
                lead_w = lead_m.group(0) if lead_m else ""
                if not lead_w or lead_w in _ORG_DISALLOWED_LEADING_WORDS:
                    return raw_tok
            if kind == "GENERAL_ACRONYM":
                # Require at least 2 uppercase letters and reject pure Roman numerals or stop-words
                if sum(1 for ch in raw_tok if "A" <= ch <= "Z") < 2:
                    return raw_tok
                if re.match(r"^[IVXLCDM]{2,6}$", raw_tok):
                    return raw_tok
                if raw_tok in _COMMON_ALLCAPS_STOPWORDS:
                    return raw_tok
                if lowercase_book_words and raw_tok in lowercase_book_words:
                    return raw_tok
                if skip_acronyms and raw_tok.upper() in skip_acronyms:
                    return raw_tok
            key = f"⟦#{counter:03d}#⟧"
            counter += 1
            token_map[key] = raw_tok
            return key

        masked = pattern.sub(_repl, masked)

    return masked, token_map


def _insert_with_boundary_spaces(text: str, start: int, end: int, replacement: str) -> str:
    """
    Replaces `text[start:end]` with `replacement`, preserving spaces on BOTH sides whenever
    the adjacent character is a letter/digit (prevents `सेनेसेंस (जीर्णता)औरएपोप्टोसिस`).
    """
    before = text[:start]
    after = text[end:]
    rep = replacement
    if before and re.search(r"[\u0900-\u097FA-Za-z0-9\)]\Z", before) and rep and re.match(r"^[\u0900-\u097FA-Za-z0-9(]", rep):
        rep = " " + rep
    if after and re.match(r"^[\u0900-\u097FA-Za-z0-9(]", after) and rep and re.search(r"[\u0900-\u097FA-Za-z0-9\)]\Z", rep):
        rep = rep + " "
    return before + rep + after


def unmask_non_translatable_tokens(text: str, token_map: Dict[str, str]) -> str:
    """
    Restores all `⟦#000#⟧` (and legacy `⟦NT000⟧`) placeholders verbatim, preserving whitespace
    on both sides of every restored token and tolerating stray whitespace, bracket changes,
    or Devanagari transliteration (`एन.टी. 000` / `एनटी000`).
    """
    if not text or not token_map:
        return text or ""
    out = str(text)
    for key, original in token_map.items():
        if key in out:
            idx = out.find(key)
            while idx != -1:
                out = _insert_with_boundary_spaces(out, idx, idx + len(key), original)
                idx = out.find(key, idx + len(original))
            continue
        code = key.strip("⟦⟧")
        digits_m = re.search(r"(\d{3})", code)
        digits = digits_m.group(1) if digits_m else ""
        if code.startswith("#") and digits:
            fuzzy = re.compile(r"[⟦\[\(<]?\s*#\s*" + re.escape(digits) + r"\s*#?\s*[⟧\]\)>]?")
            m = fuzzy.search(out)
            if m is not None:
                while m is not None:
                    out = _insert_with_boundary_spaces(out, m.start(), m.end(), original)
                    m = fuzzy.search(out, m.start() + len(original))
                continue
        # Tolerate legacy NT000 or Devanagari transliterations ('एन.टी। 000', 'एनटी000', 'एन.टी.000')
        if digits:
            legacy_fuzzy = re.compile(
                r"[⟦\[\(<]?\s*(?:NT|एन\.?\s*टी\.?[।.]?)\s*" + re.escape(digits) + r"\s*[⟧\]\)>]?",
                re.IGNORECASE,
            )
            out = legacy_fuzzy.sub(lambda _m, orig=original: orig, out)
        else:
            fuzzy = re.compile(r"[⟦\[\(<]?\s*" + re.escape(code) + r"\s*[⟧\]\)>]?")
            out = fuzzy.sub(lambda _m, orig=original: orig, out)
    return out


_FUSED_FOOTNOTE_RE = re.compile(r"\b([A-Za-z]{3,})([.,;:])(\d{1,3})\b")
_FUSED_SUPERSCRIPT_RE = re.compile(r"(?<![/@.\-\w])([A-Za-z][a-z]{4,})(\d{1,2})\b(?![.\-\w])")
_SUPERSCRIPT_SKIP_WORDS = frozenset({
    "figure", "figures", "table", "tables", "chapter", "section", "version",
    "phase", "stage", "group", "class", "grade", "level", "layer", "block",
    "model", "llama", "gemma", "python", "covid", "omega", "alpha", "delta",
    "sheet", "track", "point", "route", "annex", "plate", "chart",
})
_SPACED_SCHEME_RE = re.compile(r"\b(https?)\s*:\s*/\s*/\s*", re.IGNORECASE)
_SPACED_WWW_RE = re.compile(r"\bwww\s*\.\s*([A-Za-z0-9\-]+(?:\s*\.\s*[A-Za-z0-9\-]+)+(?:\s*/\s*[^\s,;\"'\)\]]*)?)", re.IGNORECASE)
_SPACED_BARE_DOMAIN_RE = re.compile(
    r"\b([A-Za-z0-9][A-Za-z0-9\-]{1,61})\s*\.\s*"
    r"(?:(co|ac|gov|org|nic)\s*\.\s*(in|uk)|(com|org|net|gov|edu|in))\b"
)


_PLACEHOLDER_CORRUPTION_RE = re.compile(
    r"[⟦⟧]|(?:\b(?:ID|IT|IG)\d+[>.]?)|(?:#[0-9]{2,}#?)|(?:[>\u0900-\u097FA-Za-z]#|#[\u0900-\u097FA-Za-z])"
)


def detect_placeholder_corruption(text: str) -> List[str]:
    """Returns any corrupted/leaked placeholder fragments (ID1>, IT1., IG4., ⟦, ⟧, stray #)."""
    if not text:
        return []
    return _PLACEHOLDER_CORRUPTION_RE.findall(str(text))


def repair_glued_joins(text: str) -> str:
    """
    Inserts a missing space:
      1. After sentence-ending punctuation glued directly to the next word (`clay.These`, `signaling.Unregulated`, `है।यह`)
      2. Between a Latin protected term/acronym and a directly following Devanagari letter (`DNAनुकसान` -> `DNA नुकसान`)
      3. Between a Devanagari word and a directly following Latin letter or page/section number (`विश्लेषण32` -> `विश्लेषण 32`)
    Preserves URLs, emails, decimals (`0.68`), hyphenated compounds (`RNA-निर्भर`), and abbreviations (`e.g.`, `i.e.`, `E. coli`).
    """
    if not text:
        return ""
    out = str(text)
    # 1. Sentence-ending punctuation glued to next word
    out = re.sub(r"([\u0900-\u097F]{2,})([।!?])([\u0900-\u097FA-Za-z])", r"\1\2 \3", out)
    out = re.sub(
        r"(?<![/@\w.])([A-Za-z]{3,})([.!?])([A-Z][a-z]{2,})(?!\.(?:com|org|net|edu|gov|in|uk)\b)",
        r"\1\2 \3",
        out,
    )
    # 2. Latin letter glued directly to Devanagari letter ("DNAनुकसान" -> "DNA नुकसान")
    out = re.sub(r"([A-Za-z])([\u0900-\u097F])", r"\1 \2", out)
    # 3. Devanagari letter glued directly to Latin letter ("कोशिकाDNA" -> "कोशिका DNA")
    out = re.sub(r"([\u0900-\u097F])([A-Za-z])", r"\1 \2", out)
    # 4. Devanagari word glued directly to trailing digits ("विश्लेषण32" -> "विश्लेषण 32")
    out = re.sub(r"([\u0900-\u097F]{2,})(\d+)", r"\1 \2", out)
    return out


# Extra 1: Canonical scientific glossary with first-use gloss + subsequent single rendering
SCIENTIFIC_BOOK_GLOSSARY: Dict[str, Tuple[str, str]] = {
    # english_lower: (first_use_hindi, subsequent_hindi)
    "senescence": ("सेनेसेंस (जीर्णता)", "सेनेसेंस"),
    "quiescence": ("क्वाइएसेंस (निष्क्रियता)", "क्वाइएसेंस"),
    "cohesion": ("संसंजन", "संसंजन"),
    "apoptosis": ("एपोप्टोसिस", "एपोप्टोसिस"),
    "damage": ("क्षति", "क्षति"),
    "mutation": ("उत्परिवर्तन", "उत्परिवर्तन"),
    "mutations": ("उत्परिवर्तन", "उत्परिवर्तन"),
    "induction": ("प्रेरण", "प्रेरण"),
}


def build_book_glossary(book_text: str, *, top_n: int = 150) -> Dict[str, Any]:
    """
    Builds a deterministic book-wide glossary dictionary (suitable for JSON persistence
    with a durable job) seeded with canonical scientific locks + top technical terms by frequency.
    """
    from collections import Counter
    words = [w.lower() for w in re.findall(r"\b[A-Za-z][A-Za-z\-]{4,}\b", book_text or "")]
    stop = {
        "which", "their", "there", "these", "those", "about", "other", "would", "could", "should",
        "where", "while", "between", "through", "during", "within", "without", "because", "however",
        "therefore", "moreover", "although", "several", "different", "various", "following", "example",
        "present", "called", "known", "found", "shown", "using", "based", "under", "first", "second",
    }
    counts = Counter(w for w in words if w not in stop)
    top_terms = [w for w, _ in counts.most_common(max(1, int(top_n)))]
    return {
        "locked_renderings": {k: {"first": v[0], "subsequent": v[1]} for k, v in SCIENTIFIC_BOOK_GLOSSARY.items()},
        "top_technical_terms": top_terms,
    }


def apply_scientific_glossary_placeholders(
    text: str,
    *,
    seen_terms: Optional[set] = None,
    start_counter: int = 500,
) -> Tuple[str, Dict[str, str]]:
    """
    Replaces locked scientific glossary terms (e.g. senescence, quiescence) with numeric
    placeholders `⟦#500#⟧` mapped to their canonical Hindi rendering so NMT cannot vary
    the translation across a page or chapter.
    """
    if not text:
        return "", {}
    seen = seen_terms if seen_terms is not None else set()
    gmap: Dict[str, str] = {}
    out = str(text)
    counter = int(start_counter)
    for en_term, (first_hi, sub_hi) in SCIENTIFIC_BOOK_GLOSSARY.items():
        pat = re.compile(rf"\b{re.escape(en_term)}\b", re.IGNORECASE)
        def _sub(_m: re.Match[str], _en: str = en_term, _f: str = first_hi, _s: str = sub_hi) -> str:
            nonlocal counter
            val = _f if _en not in seen else _s
            seen.add(_en)
            key = f"⟦#{counter:03d}#⟧"
            counter += 1
            gmap[key] = val
            return key
        out = pat.sub(_sub, out)
    return out, gmap


_PROTECTED_LATIN_ALLOW_WORDS = frozenset({
    "fig", "figs", "table", "eq", "ref", "vol", "no", "pp", "et", "al", "etc", "vs", "ca",
    "coli", "cerevisiae", "melanogaster", "elegans", "thaliana", "musculus", "sapiens",
    "subtilis", "pneumoniae", "aureus", "typhimurium", "pombe", "escherichia", "saccharomyces",
    "drosophila", "caenorhabditis", "arabidopsis", "bacillus", "streptococcus", "salmonella",
    "tris", "page", "times", "mol", "mmol", "kda", "da", "bp", "kb", "mb", "gb", "nt",
})


def find_unprotected_latin_words(text: str) -> List[str]:
    """
    Scans a translated Hindi paragraph and returns all leftover English/Latin words
    that are NOT in the protected scientific/technical terms list.
    """
    if not text:
        return []
    # Mask all protected scientific terms, URLs, emails, acronyms, formulas, binomials, citations
    masked, _ = mask_non_translatable_tokens(text)
    # Remove placeholder tags so digits/brackets aren't scanned
    stripped = re.sub(r"⟦#\d{3}#⟧|⟦T\d{3}⟧", " ", masked)
    hits: List[str] = []
    for m in re.finditer(r"\b[A-Za-z][A-Za-z'\-]{1,}\b", stripped):
        w = m.group(0)
        wl = w.lower().strip("'-")
        if len(wl) <= 1 or wl in _PROTECTED_LATIN_ALLOW_WORDS:
            continue
        # Allow Roman numerals (I-XII)
        if re.match(r"^[IVXLCDM]{1,6}$", w):
            continue
        hits.append(w)
    return hits


def detach_fused_footnote_refs(text: str) -> str:
    """
    Detaches PDF superscript footnote numbers fused to English words
    (e.g., `diversity.1` -> `diversity. 1`, `policy,2` -> `policy, 2`, `security2` -> `security 2`)
    while avoiding URLs, decimals, gene/chemical codes (`BRCA1`, `Cas9`, `p53`), and version numbers.
    """
    if not text:
        return ""

    def _sub(m: re.Match[str]) -> str:
        word, punct, num = m.group(1), m.group(2), m.group(3)
        # Do not touch common file/domain/version prefixes
        if word.lower() in ("http", "https", "www", "ver", "fig", "sec", "vol", "no", "pp"):
            return m.group(0)
        return f"{word}{punct} {num}"

    def _sub_sup(m: re.Match[str]) -> str:
        word, num = m.group(1), m.group(2)
        if word.lower() in _SUPERSCRIPT_SKIP_WORDS:
            return m.group(0)
        return f"{word} {num}"

    out = _FUSED_FOOTNOTE_RE.sub(_sub, str(text))
    return _FUSED_SUPERSCRIPT_RE.sub(_sub_sup, out)


def repair_spaced_urls(text: str) -> str:
    """
    Collapses accidental whitespace injected inside URLs and bare domain names by NMT/OCR
    (e.g., `http: // www. example. com / path` -> `http://www.example.com/path`,
    `writerschoice . in` -> `writerschoice.in`).
    """
    if not text:
        return ""
    out = _SPACED_SCHEME_RE.sub(lambda m: f"{m.group(1).lower()}://", str(text))
    # Collapse spaces after http(s):// inside domain/path segments
    out = re.sub(
        r"(https?://)([A-Za-z0-9\-]+(?:\s*\.\s*[A-Za-z0-9\-]+)+(?:\s*/\s*[A-Za-z0-9_\-\.%~]+)*)",
        lambda m: m.group(1) + re.sub(r"\s+", "", m.group(2)),
        out,
    )
    out = _SPACED_WWW_RE.sub(lambda m: "www." + re.sub(r"\s+", "", m.group(1)), out)

    def _sub_bare(m: re.Match[str]) -> str:
        host = m.group(1)
        if m.group(2) and m.group(3):
            return f"{host}.{m.group(2)}.{m.group(3)}"
        return f"{host}.{m.group(4)}"

    out = _SPACED_BARE_DOMAIN_RE.sub(_sub_bare, out)
    return out


def verify_mask_survival(restored_text: str, token_map: Dict[str, str]) -> Dict[str, Any]:
    """
    Verifies that 100% of masked non-translatable tokens survived NMT/LLM processing
    with AT LEAST the same occurrence count as in `token_map` (catching partial drops
    like DNA 13 -> 7) and zero leftover placeholder artifacts.
    """
    if not token_map:
        return {"all_survived": True, "missing_tokens": [], "total_masked": 0}
    txt = str(restored_text or "")
    expected_counts: Dict[str, int] = {}
    for _key, orig in token_map.items():
        if orig:
            expected_counts[orig] = expected_counts.get(orig, 0) + 1
    missing: List[str] = [orig for orig, exp_c in expected_counts.items() if txt.count(orig) < exp_c]
    leftover = re.findall(r"⟦(?:#\d{3}#|[A-Z]{2}\d{3})⟧", txt)
    return {
        "all_survived": (len(missing) == 0 and len(leftover) == 0),
        "missing_tokens": missing,
        "total_masked": len(token_map),
    }


def _is_mid_sentence_break(prev_text: str, next_text: str) -> bool:
    """Returns True if `prev_text` ends mid-sentence and `next_text` continues it."""
    a = (prev_text or "").strip()
    b = (next_text or "").strip()
    if len(a) < 12 or len(b) < 8:
        return False
    if a[-1] in _TERMINAL_PUNCT:
        return False
    # Exclude obvious short headings/page numbers
    if len(a.split()) < 4 or len(b.split()) < 3:
        return False
    # If next starts with lowercase Latin or a non-Latin letter, treat as continuation
    first_ch = b[0]
    if first_ch.islower() or (ord(first_ch) >= 0x0900 and first_ch.isalpha()):
        return True
    return False


def stitch_cross_column_paragraphs(
    page_layouts: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Scans ordered `text_regions` across columns and page boundaries in `page_layouts`
    and returns logical translation units:
      [{"unit_id": str, "region_ids": List[str], "region_char_lens": List[int], "text": str, "stitched": bool}]
    """
    ordered_regions: List[Dict[str, Any]] = []
    for pl in page_layouts:
        for reg in pl.get("text_regions", []):
            txt = str(reg.get("text") or "").strip()
            rid = str(reg.get("region_id") or "")
            if rid and txt:
                ordered_regions.append({"region_id": rid, "text": txt, "font_size": float(reg.get("font_size", 11.0))})

    units: List[Dict[str, Any]] = []
    i = 0
    while i < len(ordered_regions):
        cur = ordered_regions[i]
        group_rids = [cur["region_id"]]
        group_lens = [len(cur["text"])]
        combined = cur["text"]
        while i + 1 < len(ordered_regions):
            nxt = ordered_regions[i + 1]
            same_style = abs(cur["font_size"] - nxt["font_size"]) <= 1.5
            if same_style and _is_mid_sentence_break(combined, nxt["text"]):
                if combined.endswith("-"):
                    combined = combined[:-1] + nxt["text"]
                else:
                    combined = combined + " " + nxt["text"]
                group_rids.append(nxt["region_id"])
                group_lens.append(len(nxt["text"]))
                i += 1
            else:
                break
        units.append({
            "unit_id": group_rids[0],
            "region_ids": group_rids,
            "region_char_lens": group_lens,
            "text": combined,
            "stitched": len(group_rids) > 1,
        })
        i += 1
    return units


def split_stitched_translation(
    translated_text: str,
    original_char_lens: Sequence[int],
) -> List[str]:
    """
    Proportionally re-splits a stitched translated string at word boundaries
    matching `original_char_lens` so every bounding box receives its exact share.
    """
    n = len(original_char_lens)
    if n <= 1:
        return [(translated_text or "").strip()]
    words = (translated_text or "").strip().split()
    if not words:
        return ["" for _ in range(n)]
    total_orig = max(1, sum(max(1, int(x)) for x in original_char_lens))
    total_words = len(words)

    parts: List[str] = []
    cursor = 0
    for idx, orig_len in enumerate(original_char_lens):
        if idx == n - 1:
            parts.append(" ".join(words[cursor:]).strip())
            break
        remaining_slots = n - 1 - idx
        share = max(1, int(round(total_words * (max(1, int(orig_len)) / float(total_orig)))))
        end = min(total_words - remaining_slots, cursor + share)
        end = max(cursor + 1, end) if cursor < total_words else cursor
        parts.append(" ".join(words[cursor:end]).strip())
        cursor = end
    return parts


_INLINE_BULLET_SEP_RE = re.compile(r"(?<=\S)([ \t]*[•●▪◦♦][ \t]*)(?=\S)")


def split_inline_bullet_list(text: str) -> Optional[Tuple[str, List[str], List[str]]]:
    """
    Detects horizontal/inline bullet-separated lists (`>= 2` inline bullet glyphs on the
    same line, such as contents-page name lists `Name 1 • Name 2 • Name 3`).
    Returns `(leading_prefix, items, separators)` where `len(items) == len(separators) + 1`,
    or `None` when `text` is not an inline multi-bullet list.
    """
    s = str(text or "")
    if not s.strip():
        return None
    matches = list(_INLINE_BULLET_SEP_RE.finditer(s))
    if len(matches) < 2:
        return None
    lead_m = re.match(r"^(\s*[•●▪◦♦]\s+)?", s)
    lead_prefix = lead_m.group(1) or "" if lead_m else ""
    body = s[len(lead_prefix):] if lead_prefix else s
    b_matches = list(_INLINE_BULLET_SEP_RE.finditer(body))
    if len(b_matches) < 2:
        return None
    items: List[str] = []
    seps: List[str] = []
    pos = 0
    for m in b_matches:
        items.append(body[pos:m.start()].strip())
        glyph = m.group(1).strip() or "•"
        seps.append(f" {glyph} ")
        pos = m.end()
    items.append(body[pos:].strip())
    if any(not it for it in items):
        return None
    return lead_prefix, items, seps


def rejoin_inline_bullet_list(
    lead_prefix: str,
    translated_items: Sequence[str],
    source_items: Sequence[str],
    separators: Sequence[str],
) -> str:
    """
    Rejoins individually translated inline-bullet items with their exact bullet separators,
    stripping any spurious sentence-final danda/period added by NMT when the corresponding
    source item did not end with sentence punctuation.
    """
    cleaned_items: List[str] = []
    for idx, tr_it in enumerate(translated_items):
        src_it = source_items[idx] if idx < len(source_items) else ""
        val = (tr_it or "").strip()
        if val and not re.search(r"[.!?।॥]\s*$", src_it.strip()):
            # Strip trailing danda (`।`/`॥`), or trailing `.` only if source item didn't end with an initial/abbrev dot
            val = re.sub(r"[।॥]+\s*$", "", val).strip()
            if not src_it.strip().endswith("."):
                val = re.sub(r"\.\s*$", "", val).strip()
        cleaned_items.append(val)
    if not cleaned_items:
        return ""
    out_parts = [cleaned_items[0]]
    for idx, sep in enumerate(separators):
        if idx + 1 < len(cleaned_items):
            out_parts.append(sep)
            out_parts.append(cleaned_items[idx + 1])
    return f"{lead_prefix}{''.join(out_parts)}".strip()
