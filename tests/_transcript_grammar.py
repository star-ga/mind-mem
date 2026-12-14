# Copyright 2026 STARGA, Inc.
"""Transcript lines that test the JSON grammar of one line, with the message each must give.

One case per class: a raw control character inside a JSON string (strict JSON
rejects the line), a repeated ``content``, ``role`` or ``message`` key (the
last value wins), ``NaN``, ``Infinity`` and ``-Infinity`` outside the content,
big integers and floats with exponents, escaped and raw non-ASCII, nested
objects and arrays in the content, white space around the line and between its
tokens, a top-level value that is not an object, and role and content text
that a reader keeps as written (``_transcript_text``). A last case holds every
line. Each line carries the ``(role, content)`` it must give, or None for a
line that gives no message. It shares no code with ``mind_mem``.
"""

from __future__ import annotations

import json

from _transcript_text import content_lines, role_lines

#: (line, (role, content) or None)
Line = tuple[bytes, tuple[str, str] | None]


def _ok(content: str, role: str = "user") -> Line:
    return json.dumps({"role": role, "content": content}).encode(), (role, content)


_RAW_CONTROL: list[Line] = [
    _ok("first"),
    (b'{"role":"user","content":"a\traw tab"}', None),
    (b'{"role":"user","content":"nul \x00 byte"}', None),
    (b'{"role":"user","content":"escape \x1b[0m"}', None),
    (b'{"role":"user","content":"unit \x1f separator"}', None),
    (b'{"role":"user\x01","content":"a control character in the role"}', None),
    (b'{"role":"user","content":"an escaped \\t tab"}', ("user", "an escaped \t tab")),
    (b'{"role":"user","content":"DEL \x7f is no JSON control character"}', ("user", "DEL \x7f is no JSON control character")),
]
_DUPLICATE_KEY: list[Line] = [
    _ok("first"),
    (b'{"role":"user","content":"first value","content":"last value"}', ("user", "last value")),
    (b'{"role":"assistant","role":"user","content":"a repeated role"}', ("user", "a repeated role")),
    (
        b'{"message":{"role":"user","content":"first turn"},"message":{"role":"assistant","content":"last turn"}}',
        ("assistant", "last turn"),
    ),
    (b'{"role":"user","content":"kept only if the first wins","content":""}', None),
    (b'{"role":"user","content":"","content":"an empty first value"}', ("user", "an empty first value")),
    (b'{"message":{"content":"inner first","role":"user","content":"inner last"}}', ("user", "inner last")),
]
_NAN: list[Line] = [
    _ok("first"),
    (b'{"role":"user","content":"has a NaN score","score":NaN}', ("user", "has a NaN score")),
    (b'{"role":"user","content":"has both infinities","hi":Infinity,"lo":-Infinity}', ("user", "has both infinities")),
    (b'{"role":NaN,"type":"assistant","content":"NaN as the role"}', ("assistant", "NaN as the role")),
    (b'{"role":-Infinity,"content":"minus infinity as the role"}', ("unknown", "minus infinity as the role")),
    (b'{"content":Infinity,"message":"the turn after an Infinity content"}', ("unknown", "the turn after an Infinity content")),
    (b'{"role":"user","content":"a NaN in a nested value","meta":[NaN,{"x":-Infinity}]}', ("user", "a NaN in a nested value")),
    (b'{"role":"user","content":"lower-case nan is not JSON","score":nan}', None),
]
_BIG_NUMBER: list[Line] = [
    _ok("first"),
    (b'{"role":"user","content":"a big integer","id":123456789012345678901234567890123456789}', ("user", "a big integer")),
    (b'{"role":12345678901234567890,"type":"user","content":"an integer as the role"}', ("user", "an integer as the role")),
    (b'{"role":1.5e300,"type":"assistant","content":"an exponent role"}', ("assistant", "an exponent role")),
    (b'{"role":"user","content":"exponents","a":1E+2,"b":-2.5e-308,"c":1e400,"d":-0.0,"e":0e0}', ("user", "exponents")),
    (b'{"content":4.2e1,"role":"user","message":{"content":"to the turn"}}', ("user", "to the turn")),
    (b'{"role":"user","content":"a leading zero is not JSON","n":012}', None),
    (b'{"role":"user","content":"a bare exponent is not JSON","n":1e}', None),
]
_NON_ASCII: list[Line] = [
    _ok("first"),
    ('{"role":"user","content":"raw café 日本語 \U0001f600"}'.encode(), ("user", "raw café 日本語 \U0001f600")),
    (b'{"role":"user","content":"escaped caf\\u00e9 \\u65e5\\u672c\\u8a9e \\ud83d\\ude00"}', ("user", "escaped café 日本語 \U0001f600")),
    (b'{"role":"user","content":"an escaped line\\u2028separator"}', ("user", "an escaped line separator")),
    (b'{"role":"user","content":"upper-case hex \\u00C9cole"}', ("user", "upper-case hex École")),
    (b'{"role":"\\u0075ser","content":"an escaped role"}', ("user", "an escaped role")),
    ('{"role":"usér","content":"a raw non-ASCII role"}'.encode(), ("usér", "a raw non-ASCII role")),
    (b'{"role":"user","content":"a bad \\x41 escape"}', None),
    (b'{"role":"user","content":"a short \\u12 escape"}', None),
]
_NESTED: list[Line] = [
    _ok("first"),
    (
        b'{"role":"user","content":[{"type":"text","text":"block one"},{"type":"image","source":{"data":"x"}},'
        b'["an","array"],7,null,"a bare string",{"type":"text","text":{"not":"a string"}}]}',
        ("user", "block one\na bare string\n{'not': 'a string'}"),
    ),
    (b'{"role":"user","content":{"content":"a turn as the content"}}', ("user", "a turn as the content")),
    (b'{"message":{"role":"assistant","content":{"content":[{"type":"text","text":"deep text"}]}}}', ("assistant", "deep text")),
    (b'{"role":"user","content":[{"type":"tool_use","input":{"a":[1,{"b":2}]}}]}', None),
    (b'{"role":"user","content":[{"type":"text"},{"type":"text","text":"after an empty block"}]}', ("user", "after an empty block")),
    (b'{"role":"user","content":[["a list in a list"]]}', None),
]
_WHITESPACE: list[Line] = [
    _ok("first"),
    (b'  {"role":"user","content":"spaces around"}  ', ("user", "spaces around")),
    (b'\t{ "role" : "user" ,\t"content" : "white space between tokens" }\t', ("user", "white space between tokens")),
    ('　{"role":"user","content":"an ideographic space"}\x0c'.encode(), ("user", "an ideographic space")),
    ('\x85{"role":"user","content":"a next-line character"}'.encode(), ("user", "a next-line character")),
    ('​{"role":"user","content":"a zero-width space is no white space"}'.encode(), None),
    (b'{"role":"user","content":"trailing data"} x', None),
    (b'{"role":"user","content":"two objects"}{"role":"user","content":"on one line"}', None),
    (b'{"role":"user","content":"  inner padding  "}', ("user", "inner padding")),
]
_NOT_OBJECT: list[Line] = [
    _ok("first"),
    (b'[{"role":"user","content":"an object in an array"}]', None),
    (b'"{\\"role\\":\\"user\\",\\"content\\":\\"an object in a string\\"}"', None),
    *[(value, None) for value in (b"42", b"-1.5e3", b"true", b"false", b"null", b"NaN", b"[]", b'""', b"{}")],
    _ok("last"),
]

#: name -> (feature, lines, line end)
CASES: dict[str, tuple[str, list[Line], bytes]] = {
    "raw_control": ("json_raw_control", _RAW_CONTROL, b"\n"),
    "duplicate_key": ("json_duplicate_key", _DUPLICATE_KEY, b"\r\n"),
    "nan_infinity": ("json_nan_infinity", _NAN, b"\r"),
    "big_number": ("json_big_number", _BIG_NUMBER, b"\n"),
    "non_ascii": ("json_non_ascii", _NON_ASCII, b"\r\n"),
    "nested_content": ("json_nested_content", _NESTED, b"\r"),
    "whitespace": ("json_whitespace", _WHITESPACE, b"\n"),
    "not_object": ("json_top_level_non_object", _NOT_OBJECT, b"\r\n"),
    "role_text": ("json_role_text", role_lines(), b"\n"),
    "content_text": ("json_content_text", content_lines(), b"\r\n"),
}
NAMES = (*CASES, "all")


def lines_of(name: str) -> list[Line]:
    """The lines of case *name*; ``all`` holds the lines of every case."""
    if name == "all":
        return [line for _, lines, _ in CASES.values() for line in lines]
    return CASES[name][1]


def build(name: str) -> tuple[bytes, tuple[int, ...], tuple[tuple[str, str], ...], tuple[str, ...]]:
    """The bytes of case *name*, the numbers of its message lines, their ``(role, content)`` and its features."""
    lines = lines_of(name)
    end = b"\n" if name == "all" else CASES[name][2]
    data = end.join(text for text, _ in lines) + end
    numbers = tuple(n for n, (_, want) in enumerate(lines, 1) if want is not None)
    expected = tuple(want for _, want in lines if want is not None)
    features = tuple(feature for feature, _, _ in CASES.values()) if name == "all" else (CASES[name][0],)
    return data, numbers, expected, ("json_grammar", *features)
