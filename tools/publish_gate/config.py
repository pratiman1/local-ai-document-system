"""Gate thresholds and floors for tools/publish_gate.

These values come from the mission brief. Do NOT change them to make a gate pass.
If a value looks wrong, record the reason in PROGRESS.md and ask the owner.
tests/publish_gate/test_gates.py asserts these exact values.
"""

from __future__ import annotations

import re

# G4 type-size floors (points)
BODY_FLOOR_PT = 10.0
SMALL_TEXT_FLOOR_PT = 8.0  # caption / footnote / TOC / running head

# G5 / zones: fraction of page height treated as header / footer zone
HEADER_ZONE_FRAC = 0.08
FOOTER_ZONE_FRAC = 0.08

# Pass thresholds
THRESHOLDS = {
    "G1": 0,       # foreign-script / stray characters
    "G2": 0,       # unaligned source sentences (and 0 paragraphs out of band)
    "G3": 0,       # mid-sentence fragments / orphans
    "G4": 0,       # glyphs below floor
    "G5": 0,       # collisions
    "G6": 0,       # glued line-wraps (plus CER <= 0.1% and word parity 100%)
    "G7": 1.0,     # locked bible consistency (100% single rendering + honorifics)
    "G8": 1.0,     # share of source numbers present
    "G9": 1.0,     # TOC completeness, order, page numbers & unsplit dot leaders
    "G10": 0,      # leftover Latin words
    "G11": True,   # engineering suite all green
}

# Latin tokens that may stay in translated text (G10). Acronyms, ISBN/URL/email handled by patterns.
LATIN_ALLOW_PATTERNS = [
    re.compile(r"^[A-Z]{2,8}s?$"),                      # acronyms: UGC, CARs
    re.compile(r"^(?:https?://|www\.)\S+$", re.I),     # URLs
    re.compile(r"^\S+@\S+\.\S+$"),                      # emails
    re.compile(r"^(?:ISBN|ISSN)(?:-1[03])?:?$", re.I),
    re.compile(r"^[A-Za-z]\.?$"),                       # single letters (index headings)
    re.compile(r"^(?:Ph\.?[DM]\.?|M\.?S\.?W\.?|LL\.?D\.?)$", re.I),
]

# Characters allowed outside the target script (G1); see also languages.BIDI_CONTROLS: ZWJ, ZWNJ, NBSP
ALLOWED_FORMAT_CHARS = {"\u200c", "\u200d", "\u00a0"}
