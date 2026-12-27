"""Old-to-new criminal law lookup, filled from the official correspondence tables."""

from __future__ import annotations

from datetime import date

import pytest

from nyayaflow.legal_library import INDIAN_STATUTES_LIBRARY, cross_map_criminal_section, search_statutes


def test_every_section_of_the_three_new_codes_is_listed() -> None:
    for code, last in (("BNS", 358), ("BNSS", 531), ("BSA", 170)):
        listed = {int(e.section.split("(")[0]) for e in INDIAN_STATUTES_LIBRARY if e.code == code and e.section[0].isdigit()}
        assert set(range(1, last + 1)) - listed == set(), code


@pytest.mark.parametrize(
    "code_filter, old, new",
    [
        ("IPC", "379", "303(2)"),
        ("IPC", "420", "318(4)"),
        ("CRPC", "154", "173"),
        ("CRPC", "438", "482"),
        ("IEA", "65B", "63"),
        ("IEA", "27", "Proviso to section 23"),
    ],
)
def test_old_section_finds_the_new_one(code_filter: str, old: str, new: str) -> None:
    assert new in [r["section"] for r in search_statutes(old, code_filter=code_filter, limit=10)]


def test_a_bare_number_lists_its_other_readings() -> None:
    res = cross_map_criminal_section("482", incident_or_fir_date=date(2025, 1, 1))
    named = [res["primary_citation"], *res["also"]]
    assert any("528" in n for n in named) and any("482" in n for n in named)
