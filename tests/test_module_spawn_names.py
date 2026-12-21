# Copyright 2026 STARGA, Inc.
"""Every character in every position of a module name: only the documented classes pass.

A first part starts with a letter or ``_`` and goes on with letters, digits or
``_``; each dotted part follows the same rule. One table covers all four
positions, so a widened character class at any position fails a cell.
"""

from __future__ import annotations

import string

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
    [".".join(["p"] * 12), "a" + "b" * 200, "a." + "c" * 200, "_." + ".".join(["x" + "9" * 40] * 6)],
    ids=["twelve-parts", "long-first-part", "long-dotted-part", "deep-and-long"],
)
def test_a_deep_or_long_name_is_accepted(name: str) -> None:
    assert module_spawn.module_command(name).argv[-1] == name
