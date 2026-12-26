# Copyright 2026 STARGA, Inc.
"""Characters that a reader does not see and a model does: named in a review, refused at an approval.

:mod:`mind_mem.codepoint_sanitize` says which characters they are. The doors
that take text remove them (``ingest.sanitize_codepoints``, on by default). A
proposal can come another way, so the review shows each one as a mark
(:func:`marked`) and says how many there are and where (:func:`places`), and
an apply refuses a proposal that holds any (:func:`refusal`) while the setting
is on.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from .codepoint_sanitize import _STRIP_PATTERN, sanitize_codepoints, sanitize_enabled_for_workspace

_MAX_SHOWN = 8
_TAG_FIRST, _TAG_LAST = 0xE0020, 0xE007E  # the tag characters that mirror printable ASCII
#: A run of blanks of other widths looks like a gap and can spell a text. The doors keep it, a review names it.
_ODD_BLANKS = re.compile("[\u1680\u2000-\u200a\u202f\u205f\u2800]{4,}")


def count(text: str) -> int:
    return len(text) - len(_ODD_BLANKS.sub("", sanitize_codepoints(text)))


def marked(text: str) -> str:
    """*text* with each run of hidden characters as ``<hidden: U+200B ...>``; a run that spells ASCII is spelled out."""
    return _ODD_BLANKS.sub(lambda match: _mark(match.group(0)), _STRIP_PATTERN.sub(lambda match: _mark(match.group(0)), text))


def _mark(run: str) -> str:
    spelled = "".join(_letter(ord(char)) for char in run)
    codes = " ".join(f"U+{ord(char):04X}" for char in run[:_MAX_SHOWN])
    codes += f" and {len(run) - _MAX_SHOWN} more" if len(run) > _MAX_SHOWN else ""
    return f"<hidden: {codes}{f', spells {spelled!r}' if spelled else ''}>"


def _letter(code: int) -> str:
    """The ASCII letter that a tag character or a variation selector (as byte 16 to 255) stands for, else nothing."""
    if _TAG_FIRST <= code <= _TAG_LAST:
        return chr(code - 0xE0000)
    byte = code - 0xE0100 + 16
    return chr(byte) if 0x20 <= byte <= 0x7E else ""


def _strings(value: Any, name: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield name, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield name, str(key)
            yield from _strings(item, f"{name}.{sanitize_codepoints(str(key))}" if name else sanitize_codepoints(str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _strings(item, f"{name}[{index}]")


def places(value: Mapping[str, Any]) -> dict[str, int]:
    """``{field: count}`` of the hidden characters in every text of *value*, ops and list items too."""
    out: dict[str, int] = {}
    for name, text in _strings(value, ""):
        if found := count(text):
            out[name or "(a field name)"] = out.get(name or "(a field name)", 0) + found
    return out


def said(found: Mapping[str, int]) -> str:
    """``5 hidden character(s): 3 in Ops[0].patch, 2 in Evidence[0]``."""
    named = [f"{number} in {name}" for name, number in found.items()]
    more = f" and {len(named) - _MAX_SHOWN} more place(s)" if len(named) > _MAX_SHOWN else ""
    return f"{sum(found.values())} hidden character(s): {', '.join(named[:_MAX_SHOWN])}{more}"


def refusal(ws: str, proposal: Mapping[str, Any]) -> str | None:
    """Why *proposal* may not be applied: it holds text that a reviewer does not see. ``None`` while the setting is off."""
    if not (found := places(proposal)) or not sanitize_enabled_for_workspace(ws):
        return None
    return f"Blocked: the proposal holds {said(found)}. Propose the text again without them"
