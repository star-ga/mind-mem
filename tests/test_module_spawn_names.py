# Copyright 2026 STARGA, Inc.
"""Every character in every position of a module name: only the documented classes pass.

A first part starts with a letter or ``_`` and goes on with letters, digits or
``_``; each dotted part follows the same rule. One table covers all four
positions, so a widened character class at any position fails a cell.
"""

from __future__ import annotations

import string
import sys

import pytest

from mind_mem import module_spawn

_FIRST = set(string.ascii_letters + "_")
_REST = _FIRST | set(string.digits)
# Letters, digits and case pairs outside ASCII that a Unicode or case-insensitive class would let in.
_NON_ASCII = {"\u00e9", "\u0130", "\u0131", "\u017f", "\u212a", "\u0430", "\uff21", "\u0661", "\u0663", "\u00b2"}
_CHARS = sorted(set(string.printable) | {"\u2028", "\x00", "\x7f"} | _NON_ASCII)
_POSITIONS = {
    "first": ("{}x", _FIRST),
    "tail": ("a{}", _REST),
    "dotted-first": ("a.{}x", _FIRST),
    "dotted-tail": ("a.b{}", _REST),
}
_CASES = [(pos, ch) for pos in _POSITIONS for ch in _CHARS]


@pytest.mark.parametrize(("position", "char"), _CASES, ids=[f"{p}-{ord(c):02x}" for p, c in _CASES])
def test_each_character_in_each_position(position: str, char: str) -> None:
    form, allowed = _POSITIONS[position]
    name = form.format(char)
    if char in allowed:
        assert module_spawn.module_command(name).argv[-1] == name
    else:
        with pytest.raises(ValueError):
            module_spawn.module_command(name)


@pytest.mark.parametrize(
    "name",
    [
        ".".join(["p"] * 12),
        "a" + "b" * 200,
        "a." + "c" * 200,
        "_." + ".".join(["x" + "9" * 40] * 6),
        ".".join(["p"] * 1000),
        "a" + "b" * 10_000,
        "a." + "c" * 10_000,
    ],
    ids=["twelve-parts", "long-first-part", "long-dotted-part", "deep-and-long", "1000-parts", "10k-first", "10k-dotted"],
)
def test_a_deep_or_long_name_is_accepted(name: str) -> None:
    assert module_spawn.module_command(name).argv[-1] == name


# The pattern has no length or depth cap, so the check must read the whole name:
# a bad character far past any plausible cut-off is still refused.
@pytest.mark.parametrize("tail", ["/x", "-x", " x", ";x", "\\nx", ".", "..x", ".9x"])
def test_a_bad_character_after_a_long_valid_prefix_is_refused(tail: str) -> None:
    with pytest.raises(ValueError):
        module_spawn.module_command("a" * 10_000 + tail)


class _HugeName(str):
    """A name that reports a huge length: a check gated on len() takes its long-name branch."""

    def __len__(self) -> int:
        return sys.maxsize


def test_a_name_that_reports_a_huge_length_is_still_checked_whole() -> None:
    good = _HugeName("mind_mem.x")
    assert module_spawn.module_command(good).argv[-1] is good
    for bad in ("a/x", "a" * 200_000 + "/x"):
        with pytest.raises(ValueError):
            module_spawn.module_command(_HugeName(bad))
