# Copyright 2026 STARGA, Inc.
"""A seeded generator of transcript files for the reference corpus tests.

Each case is a function of the seed and its index only. The generator writes
encoded surrogates and other invalid UTF-8 at random offsets, decomposed and
composed accents as raw UTF-8, JSON-escaped lone surrogates, lines over 1 MiB,
files over 2 MiB with the messages at the end, two files over 16 MiB with
messages at the start, after 8 MiB and at the very end (one of them in over
16,000 lines), 1 to 500 messages, LF, CRLF, lone CR and mixed line ends,
a byte order mark, empty lines and Unicode white space around the JSON. The
last cases (``_transcript_grammar``) test the JSON grammar of one line: raw
control characters in a string, repeated keys, NaN and Infinity, big numbers
and exponents, escaped and raw non-ASCII, nested content, white space around
the line and top-level values that are not objects. It
records the line number of every message line it writes, so a test can check
the reference against the construction. It shares no code with ``mind_mem``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from _transcript_grammar import NAMES as _GRAMMAR
from _transcript_grammar import build as _grammar

SEED = 20261213
GENERATED = 320
CASES = GENERATED + len(_GRAMMAR)
MIB = 1 << 20
BOM = b"\xef\xbb\xbf"

#: (feature, word): decomposed and composed accents, other scripts, line and paragraph separators.
_WORDS = (
    ("composed", "café"),
    ("decomposed", "café"),
    ("composed", "Ångström"),
    ("decomposed", "Ångström"),
    ("other_script", "日本語"),
    ("astral", "smile \U0001f600"),
    ("separator", "one two"),
    ("separator", "next\x85line"),
    ("plain", "plain"),
    ("lone_surrogate", "cut \ud800 pair \udfff end"),
)
_PHRASES = (
    "We decided to use {w} for build {k}",
    "always use {w} in the tests, item {k}",
    "the fix was in ./src/{w}_{k}.py today",
    "Notes about Topic{k} and {w}",
)
#: (feature, bytes) that are not UTF-8: an encoded surrogate, stray, overlong, over-range and cut bytes.
_BAD = (
    ("encoded_surrogate", b"\xed\xa0\x80"),
    ("encoded_surrogate", b"\xed\xbf\xbf"),
    ("stray_byte", b"\xff"),
    ("stray_byte", b"\x80"),
    ("cut_sequence", b"\xc3"),
    ("cut_sequence", b"\xf0\x9f\x98"),
    ("overlong", b"\xc0\xaf"),
    ("over_range", b"\xf4\x90\x80\x80"),
)
#: White space that ``str.strip`` removes but no line reader splits on.
_PADS = ("", "", "", " ", "\t", "　", "\x0c", "\x1c", " ", "\x85")
_ENDS = ("\n", "\r\n", "\r")


@dataclass(frozen=True)
class Case:
    """One generated file: its bytes, the line numbers of its message lines, and its features."""

    index: int
    data: bytes
    message_lines: tuple[int, ...]
    features: frozenset[str]


def generate(index: int) -> Case:
    """The case at *index*; the same bytes on every call and every host."""
    if index >= GENERATED:
        data, numbers, _, features = _grammar(_GRAMMAR[index - GENERATED])
        return Case(index, data, numbers, frozenset(features))
    fixed = _LARGE[index]() if index in _LARGE else _FIXED.get(index)
    if fixed is not None:
        data, lines, tags = fixed
        return Case(index, data, lines, frozenset(tags))
    return _Builder(random.Random(f"{SEED}:{index}"), index).build()


_ONE = json.dumps({"role": "user", "content": "We decided to use one line only"}).encode()
_FIXED: dict[int, tuple[bytes, tuple[int, ...], tuple[str, ...]]] = {
    0: (b"", (), ("empty_file",)),
    1: (b"\n\n\r\n\r", (), ("empty_lines",)),
    2: (BOM, (), ("bom",)),
    3: (_ONE, (1,), ("no_final_newline",)),
    4: (BOM + _ONE + b"\n", (), ("bom",)),
    5: (b"\n" + _ONE + b"\r\n\r\n" + _ONE, (2, 4), ("empty_lines", "no_final_newline")),
}


def _over_16mib(pad: bytes, end: bytes, last_end: bytes, tags: tuple[str, ...]) -> tuple[bytes, tuple[int, ...], tuple[str, ...]]:
    """Messages at line 1, right after 8 MiB, right after 16 MiB and as the last line; *pad* lines between."""
    rows = [json.dumps({"role": "user", "content": f"We decided to use Late{k} for the build"}).encode() for k in range(4)]
    per = (8 * MIB) // (len(pad) + len(end)) + 1
    lines = [rows[0], *[pad] * per, rows[1], *[pad] * per, rows[2], rows[3]]
    data = end.join(lines) + last_end
    numbers = (1, per + 2, 2 * per + 3, 2 * per + 4)
    return data, numbers, ("file_over_16mib", "messages_after_8mib", "message_at_the_end", *tags)


_LARGE = {
    6: lambda: _over_16mib(json.dumps({"type": "snapshot", "blob": "pad " * (MIB // 4)}).encode(), b"\n", b"\n", ("lf",)),
    7: lambda: _over_16mib(b" " * 1022, b"\r\n", b"", ("crlf", "no_final_newline", "over_16000_lines")),
}


class _Builder:
    def __init__(self, rng: random.Random, index: int) -> None:
        self.rng = rng
        self.index = index
        self.tags: set[str] = set()
        self.lines: list[tuple[str, bool]] = []  # (text, is a message line)

    def build(self) -> Case:
        rng = self.rng
        count = rng.choice((rng.randint(1, 5), rng.randint(6, 120), rng.randint(6, 120), rng.randint(121, 500)))
        self.tags.add("over_400_messages" if count > 400 else "up_to_5_messages" if count <= 5 else "messages")
        bom = rng.random() < 0.15
        if rng.random() < 0.06:
            self._char_across_64k(bom)
        if rng.random() < 0.07:
            self._pad_over_2mib()
        big_at = rng.randrange(count) if rng.random() < 0.08 else -1
        for k in range(count):
            if k == big_at:
                self.lines.append((self._big_message(k), True))
                self.tags.add("line_over_1mib")
            else:
                self.lines.append((self._message(k), True))
            while rng.random() < 0.2:
                self.lines.append(self._other())
        data = self._join(bom)
        if rng.random() < 0.2:
            data = self._spoil(data)
        lines = self._message_line_numbers(bom)
        if len(data) > 2 * MIB and "file_over_2mib" in self.tags:
            self.tags.add("messages_after_2mib")
        return Case(self.index, data, lines, frozenset(self.tags))

    # -- lines ------------------------------------------------------------------------------------

    def _text(self, k: int, raw: bool) -> str:
        feature, word = self.rng.choice(_WORDS)
        self.tags.add(f"{feature}_raw" if raw and feature != "lone_surrogate" else feature)
        text = self.rng.choice(_PHRASES).format(w=word, k=k)
        if self.rng.random() < 0.1:
            text = self.rng.choice(_PADS) + " " + text + " " + self.rng.choice(_PADS)
        return text

    def _message(self, k: int) -> str:
        raw = self.rng.random() < 0.6  # raw UTF-8 (ensure_ascii False) or escaped
        text, role = self._text(k, raw), self.rng.choice(("user", "assistant", "", None))
        shape = self.rng.randrange(6)
        if shape == 0:
            record: dict = {"content": text} if role is None else {"role": role, "content": text}
        elif shape == 1:
            record = {"type": role or "user", "message": {"role": role or "user", "content": text}}
        elif shape == 2:
            blocks = [{"type": "tool_use", "id": f"t{k}"}, {"type": "text", "text": text}]
            record = {"type": "assistant", "message": {"role": "assistant", "content": blocks}}
        elif shape == 3:
            record = {"type": role or "user", "message": {"content": text}}
        elif shape == 4:
            record = {"type": "system", "message": text}
        else:
            record = {"role": role or "assistant", "content": [text, {"type": "text", "text": f"more {k}"}]}
        lone = any(0xD800 <= ord(c) <= 0xDFFF for c in text)  # UTF-8 cannot hold it: the JSON escape only
        return self._pad(json.dumps(record, ensure_ascii=lone or not raw))

    def _big_message(self, k: int) -> str:
        filler = "word café Topic " * (MIB // 16 + 4096)
        record = {"role": "user", "content": f"We decided to use the big line {k} {filler} end {k}"}
        return json.dumps(record, ensure_ascii=self.rng.random() < 0.5)

    def _other(self) -> tuple[str, bool]:
        self.tags.add("non_message_lines")
        choice = self.rng.randrange(7)
        if choice <= 1:
            self.tags.add("empty_lines")
            return self.rng.choice(("", "", " ", "\t ")), False
        others = (
            '{"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use"}]}}',
            '{"role": "user", "content": "  \\u2028 "}',
            self.rng.choice(("[1, 2]", '"text"', "42", "null")),
            self.rng.choice(("{not json", '{"role": "user", "content": }')),
            '{"type": "summary", "leafUuid": "x"}',
        )
        return self._pad(others[choice - 2]), False

    def _pad(self, line: str) -> str:
        if self.rng.random() < 0.08:
            self.tags.add("unicode_padding")
            return self.rng.choice(_PADS[3:]) + line + self.rng.choice(_PADS)
        return line

    def _char_across_64k(self, bom: bool) -> None:
        """A first message line whose 4-byte character starts at byte 65,534 of the file."""
        head = len(json.dumps({"role": "user", "content": ""}, ensure_ascii=False).encode()) - 2
        filler = "ab " * ((65534 - (3 if bom else 0) - head) // 3 + 1)
        filler = filler[: 65534 - (3 if bom else 0) - head]
        record = {"role": "user", "content": filler + "\U0001f600 after the edge"}
        self.lines.append((json.dumps(record, ensure_ascii=False), True))
        self.tags.add("char_across_64k")

    def _pad_over_2mib(self) -> None:
        for n in range(3):
            self.lines.append((json.dumps({"type": "snapshot", "blob": f"{n} " + "pad bytes " * (MIB * 3 // 40)}), False))
        self.tags.add("file_over_2mib")

    # -- bytes ------------------------------------------------------------------------------------

    def _join(self, bom: bool) -> bytes:
        style = self.rng.choice(("lf", "crlf", "cr", "mixed"))
        self.tags.add(style)
        ends = [self._end(style) for _ in self.lines]
        for i in range(len(ends) - 1):  # a lone CR before an empty line and an LF would read as one CRLF
            if ends[i] == "\r" and self.lines[i + 1][0] == "" and ends[i + 1].startswith("\n"):
                ends[i] = "\r\n"
        if self.rng.random() < 0.15:
            ends[-1] = ""
            self.tags.add("no_final_newline")
        body = "".join(text + end for (text, _), end in zip(self.lines, ends))
        if bom:
            self.tags.add("bom")
        return (BOM if bom else b"") + body.encode("utf-8")

    def _end(self, style: str) -> str:
        if style == "mixed":
            return self.rng.choice(_ENDS)
        return {"lf": "\n", "crlf": "\r\n", "cr": "\r"}[style]

    def _spoil(self, data: bytes) -> bytes:
        self.tags.add("invalid")
        for _ in range(self.rng.randint(1, 2)):
            feature, bad = self.rng.choice(_BAD)
            self.tags.add(feature)
            at = self.rng.randrange(len(data) + 1)
            data = data[:at] + bad + data[at:]
        return data

    def _message_line_numbers(self, bom: bool) -> tuple[int, ...]:
        numbers = tuple(n for n, (_, is_message) in enumerate(self.lines, 1) if is_message)
        return numbers[1:] if bom and numbers[:1] == (1,) else numbers  # a BOM spoils the JSON of line 1
