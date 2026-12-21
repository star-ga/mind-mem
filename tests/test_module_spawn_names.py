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
_CHARS = sorted(set(string.printable) | {" ", "\x00", "\x7f"})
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
