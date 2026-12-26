"""The cost of comparing stored statements stays in line with their length.

Every time limit is a multiple of a control of the same length made of
ordinary words, so a slow machine slows both sides alike.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

from mind_mem.contradiction_detector import _MAX_TEXT_LENGTH, _statement, _words
from mind_mem.fact_slots import changed_fact

_SIZE = _MAX_TEXT_LENGTH
_CONTROL = "円 " + "ab " * (_SIZE // 3)
_HOSTILE = {
    "digits": "円 " + "7" * (_SIZE - 2),
    "digits-and-points": "円 " + "7." * (_SIZE // 2),
    "spaces": "円" + " " * (_SIZE - 2) + "x",
    "newlines": "円" + "\n" * (_SIZE - 2) + "x",
    "digit-then-spaces": "円 7" + " " * (_SIZE - 4) + "x",
}


def _seconds(call: Callable[[], object], repeats: int = 5) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - start)
    return best


@pytest.mark.parametrize("text", _HOSTILE.values(), ids=_HOSTILE.keys())
def test_the_word_split_of_a_long_run_costs_as_much_as_words(text: str) -> None:
    limit = 20 * _seconds(lambda: _words(_CONTROL))
    assert _seconds(lambda: _words(text), repeats=3) < limit


@pytest.mark.parametrize("text", _HOSTILE.values(), ids=_HOSTILE.keys())
def test_the_changed_fact_check_of_a_long_run_costs_as_much_as_words(text: str) -> None:
    limit = 20 * _seconds(lambda: changed_fact(_CONTROL, _CONTROL))
    assert _seconds(lambda: changed_fact(text, text), repeats=3) < limit


@pytest.mark.parametrize(
    ("written", "words"),
    [
        ("50万円", ["500000", "円"]),
        ("予算は 1.5万 です", ["予", "算", "は", "15000", "で", "す"]),
        ("午後  3時 30分", ["3", "30pm"]),
        ("会議は   10時", ["会", "議", "は", "10", "00"]),
        ("오전9시", ["9", "00am"]),
        ("下午 3点", ["3", "00pm"]),
        ("123時", ["1", "23", "00"]),
    ],
)
def test_numbers_and_times_in_east_asian_text_read_as_before(written: str, words: list[str]) -> None:
    assert _words(written) == words


def test_a_stored_statement_is_compared_up_to_the_text_limit() -> None:
    assert len(_statement({"Statement": "a" * (3 * _MAX_TEXT_LENGTH)}, "")) == _MAX_TEXT_LENGTH
    assert _statement({"Statement": "  "}, "fallback") == "fallback"


_LONG_NUMBER = "9" * 5000


@pytest.mark.parametrize(
    "text",
    [
        f"the call is at {_LONG_NUMBER} uhr",
        f"the call is halb {_LONG_NUMBER}",
        f"the call is at half past {_LONG_NUMBER}",
        f"open {_LONG_NUMBER} - 11am",
    ],
    ids=["uhr", "halb", "half-past", "range"],
)
def test_a_very_long_number_before_or_after_a_time_word_is_compared(text: str) -> None:
    assert changed_fact(text, text) is False
