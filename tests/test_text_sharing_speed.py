"""The fast search for the best share of a page text finds the same shares as trying every start and end in turn."""

from __future__ import annotations

import random
import time
from collections import Counter

import pytest

from exporters import text_sharing as ts

WORDS = ["lamp", "दीपक", "library", "keeper", "12", "1905", "७", "of", "पुस्तकालय"]
MARKS = ["", "", "", "", "", ",", ".", "।"]


def _words(rng, count):
    return " ".join(rng.choice(WORDS) + rng.choice(MARKS) for _ in range(count))


def _every_way_in_turn(paragraphs, sources):
    pieces = ts._cut_points(paragraphs)
    total, count = len(pieces), len(sources)
    if not count or not total:
        return [""] * count, 0.0
    sizes = [len(text) + 1 for text, _ in pieces]
    weights = [max(1, len(source.strip())) for source in sources]
    scale = sum(sizes) / float(sum(weights))

    def ends_sentence(text):
        return text.rstrip(" \n\"'”’)»")[-1:] in tuple(ts._SENTENCE_MARKS)

    best, choices = [0.0] + [float("inf")] * total, []
    for r, source in enumerate(sources):
        expected, own = weights[r] * scale, Counter(ts._numbers(source))
        nxt, came_from = [float("inf")] * (total + 1), [0] * (total + 1)
        for start in range(total + 1):
            if best[start] == float("inf"):
                continue
            for end in range(start + 1, total + 1):
                length = sum(sizes[start:end])
                cost = (length - expected) ** 2 / (ts._LENGTH_VARIANCE * (length + expected) / 2.0)
                if length > expected and cost > ts._MOST_LENGTH_COST and end > start + 1 and r < count - 1:
                    break
                cost += best[start] + (pieces[end - 1][1] if end < total else 0.0)
                cost += ts._ENDING_MISMATCH_COST * (ends_sentence(pieces[end - 1][0]) != ends_sentence(source))
                breaks = sum(cut <= ts._LINE_END for _, cut in pieces[start : end - 1])
                cost += ts._EXTRA_PARAGRAPH_COST * max(0, breaks - source.strip().count("\n"))
                there = Counter(n for text, _ in pieces[start:end] for n in ts._numbers(text))
                unshared = sum((own - there).values()) + sum((there - own).values())
                cost += ts._NUMBER_MISMATCH_COST * min(ts._MOST_NUMBER_MISMATCHES, unshared)
                if cost < nxt[end]:
                    nxt[end], came_from[end] = cost, start
        for end in range(total + 1):
            cost = best[end] + ts._EMPTY_REGION_COST + ts._EMPTY_REGION_COST_PER_CHAR * expected
            if cost <= nxt[end] + 1e-9:
                nxt[end], came_from[end] = cost, end
        best = nxt
        choices.append(came_from)

    out, end = [], total
    for came_from in reversed(choices):
        start = came_from[end]
        text = ""
        for i in range(start, end):
            text += ("" if i == start else "\n" if pieces[i - 1][1] <= ts._LINE_END else " ") + pieces[i][0]
        out.append(text)
        end = start
    return out[::-1], best[total]


@pytest.mark.parametrize("seed", range(120))
def test_shares_are_those_of_the_plain_search(seed):
    rng = random.Random(seed)
    paragraphs = [
        "\n".join(_words(rng, rng.randint(0, 25)) for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(0, 7))
    ]
    sources = [
        "\n".join(_words(rng, rng.choice([0, 1, 3, 10, 60])) for _ in range(rng.randint(1, 2)))
        for _ in range(rng.randint(0, 7))
    ]
    shares, cost = ts.align_text(paragraphs, sources)
    expected_shares, expected_cost = _every_way_in_turn(paragraphs, sources)
    assert shares == expected_shares
    assert cost == pytest.approx(expected_cost)


def test_a_page_of_an_index_takes_no_long_time():
    rng = random.Random(1)
    paragraphs, sources = [_words(rng, 7) for _ in range(320)], [_words(rng, 18) for _ in range(114)]
    before = time.perf_counter()
    ts.align_text(paragraphs, sources)
    assert time.perf_counter() - before < 6.0, "it took more than 18 seconds with one comparison at a time"
