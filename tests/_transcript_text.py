# Copyright 2026 STARGA, Inc.
"""Transcript lines whose role and content text a reader must keep as written.

Two cases join the JSON grammar cases (``_transcript_grammar``) and so the
reference corpus. ``role_text`` holds roles with compatibility characters
(``U+FB01``, full-width and super-script forms, a Roman numeral, the Angstrom
sign), composed and decomposed accents, other scripts, letters that change
under a case fold, format, control, private-use, unassigned and astral
characters, white space at the edges and a role of over 1,000 characters.
``content_text`` holds escaped control characters inside the content (NUL, TAB,
ESC, ``0x1F``, DEL and more), raw DEL and C1 characters, raw control characters
that make a line no JSON, the same character classes in the content and at its
edges, and a content of over 1 MiB. Each line is written with escaped and with
raw non-ASCII text. Each carries the ``(role, content)`` it must give, or None.
It shares no code with ``mind_mem``.
"""

from __future__ import annotations

import json

Line = tuple[bytes, tuple[str, str] | None]

#: Roles a reader keeps as written: no normalization, case fold, strip, filter or cut.
ROLES = (
    "\ufb01le-bot",
    "\uff21gent \uff26ull",
    "x\u00b2-\u216b",
    "\u212bngstr\u00f6m-sign",
    "caf\u00e9",
    "cafe\u0301",
    "A\u030angstro\u0308m",
    "\u65e5\u672c\u8a9e",
    "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u03a3\u039f\u03a6\u0399\u0391\u03c2",
    "Stra\u00dfe",
    "\u0130stanbul",
    "\u041f\u0440\u0438\u0432\u0435\u0442",
    "\u0645\u0631\u062d\u0628\u0627",
    "\u05e9\u05dc\u05d5\u05dd",
    "\u0939\u093f\u0928\u094d\u0926\u0940",
    "MixedCase-Assistant",
    "agent\u200bzero\u200f\u00ad\ufeff",
    "nbsp\u00a0role\u3000wide",
    "nul\x00esc\x1bus\x1fdel\x7ftab\tnel\x85role",
    "line\u2028sep",
    "line\nfeed\rrole",
    "\u2029para-role\u2028",
    "\ue000edge-private\ue001",
    "\u0378edge-unassigned\u0378",
    "\u2603 edge-symbol \U0001f600",
    "private\ue000\U000f0000use",
    "unassigned\u0378",
    "emoji \U0001f600 \u2603",
    "  padded role\t",
    "\u0301mark-first",
    "\x00edge-controls\x7f",
    "\u200bedge-format\u200f",
    "r" * 1500 + "-end",
)

_LONG = "We decided to use long text " * ((1 << 20) // 28 + 64) + "END"

#: Contents a reader keeps as written inside; only white space at the edges goes (``str.strip``).
CONTENTS = (
    "keep\x00this",
    "tab\there and\tthere",
    "line\nfeed and cr\rinside",
    "esc\x1b[0m code",
    "unit\x1fseparator",
    "del\x7fchar",
    "nel\x85and c1 \x80\x9f controls",
    "bell\x07 backspace\x08 vt\x0b ff\x0c fs\x1c inside",
    "\x00leading nul",
    "trailing del\x7f",
    "\x1bedge escape\x07",
    "\ufb01nal \ufb01x",
    "x\u00b2 \u216b \uff46\uff55\uff4c\uff4c \u212b",
    "caf\u00e9 and cafe\u0301",
    "Stra\u00dfe \u03a3\u039f\u03a6\u0399\u0391\u03c2 \u0130stanbul MiXeD",
    "\u65e5\u672c\u8a9e \u0645\u0631\u062d\u0628\u0627 \u0939\u093f\u0928\u094d\u0926\u0940",
    "zero\u200bwidth bom\ufeffinside rlm\u200f soft\u00adhyphen zwj \U0001f468\u200d\U0001f469",
    "nbsp\u00a0inside ideographic\u3000space line\u2028and\u2029para",
    "private\ue000 unassigned\u0378 emoji \U0001f600 \u2603",
    "\u0301mark first",
    "\u200bedge format\u200f",
    "\ue000edge private\U0001f600",
    "\u0378edge unassigned\u0378",
    _LONG,
)

#: Raw control characters inside a JSON string: strict JSON rejects the line.
_RAW = (
    b'{"role":"user","content":"raw \x01 start of heading"}',
    b'{"role":"user","content":"raw \x0b vertical tab"}',
    b'{"role":"user","content":"raw \x1e record separator"}',
    b'{"role":"us\x1fer","content":"a raw unit separator in the role"}',
)


def _lines(record: dict, want: tuple[str, str]) -> list[Line]:
    return [(json.dumps(record, ensure_ascii=flag).encode("utf-8"), want) for flag in (True, False)]


def role_lines() -> list[Line]:
    """Each role as ``role``, as the role of a nested turn and as a ``type``; escaped and raw."""
    lines: list[Line] = []
    for k, role in enumerate(ROLES):
        lines += _lines({"role": role, "content": f"role line {k}"}, (role, f"role line {k}"))
    lines += _lines({"message": {"role": ROLES[0], "content": "a nested role"}}, (ROLES[0], "a nested role"))
    lines += _lines({"type": ROLES[1], "content": "a type as the role"}, (ROLES[1], "a type as the role"))
    lines.append(
        (
            b'{"role":"lone \\ud800 surrogate","content":"an escaped lone surrogate role"}',
            ("lone \\ud800 surrogate", "an escaped lone surrogate role"),
        )
    )
    lines.append(
        (
            b'{"role":"\\udfffedge-surrogate\\ud800","content":"lone surrogates at the edges"}',
            ("\\udfffedge-surrogate\\ud800", "lone surrogates at the edges"),
        )
    )
    return lines


def content_lines() -> list[Line]:
    """Each content as written, padded with white space, and as a text block; escaped and raw."""
    lines: list[Line] = []
    for k, content in enumerate(CONTENTS):
        lines += _lines({"role": "user", "content": content}, ("user", content))
        if len(content) < 1000:
            lines += _lines({"role": "user", "content": f" \u3000\t{content}\u00a0\n"}, ("user", content))
            lines += _lines({"message": {"role": "assistant", "content": [{"type": "text", "text": content}]}}, ("assistant", content))
    lines += [(raw, None) for raw in _RAW]
    lines.append((b'{"role":"user","content":"\\ud800 lone \\udbff\\udc00x\\udfff"}', ("user", "\\ud800 lone \U0010fc00x\\udfff")))
    lines.append(
        (
            '{"role":"user","content":"raw DEL \x7f and C1 \x85\x9f and \u2028 inside"}'.encode(),
            ("user", "raw DEL \x7f and C1 \x85\x9f and \u2028 inside"),
        )
    )
    return lines
