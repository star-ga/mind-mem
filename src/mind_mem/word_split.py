# Copyright 2026 STARGA, Inc.
"""The words of a text, for every script: one rule for the recall tokenizer and the duplicate filter.

* A run of letters, digits, underscores and combining marks is a word, in any script.
* One digit or one letter on its own is a word: it is what tells "Phase 2" from "Phase 3". The one letter
  after an apostrophe ("don't", "project's") is not.
* A script that writes no space between its words (Chinese, Japanese, Thai, Lao, Burmese, Khmer) gives the
  pairs of neighbour characters, so that a short query meets a long run.
"""

from __future__ import annotations

import re

__all__ = ["is_name", "name_words", "has_unspaced", "named_apart", "runs", "words"]

#: Combining marks: ``\w`` leaves them out, and without them a Hindi or a pointed Hebrew word falls apart.
_MARKS = (
    "\u0300-\u036f\u0483-\u0489\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7\u0610-\u061a\u064b-\u065f\u0670"
    "\u06d6-\u06dc\u06df-\u06e4\u06e7\u06e8\u06ea-\u06ed\u0711\u0730-\u074a\u07a6-\u07b0\u07eb-\u07f3\u0816-\u082d\u0859-\u085b"
    "\u08d3-\u0963\u0981-\u09e3\u0a01-\u0ae3\u0b01-\u0b63\u0b82-\u0be5\u0c00-\u0c65\u0c81-\u0ce5\u0d00-\u0d65\u0d81-\u0df3"
    "\u0e31-\u0e3a\u0e47-\u0e4e\u0eb1-\u0ebc\u0ec8-\u0ece\u0f71-\u0f84\u0f8d-\u0fbc\u102b-\u103e\u1056-\u109d\u135d-\u135f"
    "\u17b4-\u17d3\u1a55-\u1a7f\u1ab0-\u1aff\u1b00-\u1b04\u1b34-\u1b44\u1dc0-\u1dff\u20d0-\u20f0\u302a-\u302f\u3099\u309a"
    "\ua8e0-\ua8f1\ufe20-\ufe2f"
)
#: The scripts that write no space between words.
_UNSPACED = (
    "\u0e01-\u0e4e\u0e81-\u0ece\u1000-\u109f\u1780-\u17d3\u3041-\u309f\u30a1-\u30ff"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
)
_ASCII_WORD = re.compile(r"[A-Za-z0-9_]{2,}|(?<![A-Za-z0-9_]')[A-Za-z0-9]")
_WORD = re.compile(rf"[\w{_MARKS}]{{2,}}|(?<!\w['\u2019])[^\W_]")
_PIECE = re.compile(rf"[{_UNSPACED}]+|[^{_UNSPACED}]+")
_UNSPACED_CHAR = re.compile(rf"[{_UNSPACED}]")

#: A block id and a calendar date with its time: they say where or when a text was written, not what it names.
_STAMP = re.compile(r"\b[A-Za-z]{1,12}-\d{8}-\d{3,}(?:\.\d+)?\b|\b\d{4}-\d{2}-\d{2}(?:[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?")

#: "Plan A": a capital in the middle of a sentence is a name, and no article.
_LETTER_A = re.compile(r"(?<=\w )A(?!\w)")

#: "5.0.7" is one name: its parts alone do not tell it from "5.0.5".
_VERSION = re.compile(r"\d+(?:\.\d+)+")


def has_unspaced(text: str) -> bool:
    """True when *text* holds a character of a script that writes no space between its words."""
    return not text.isascii() and bool(_UNSPACED_CHAR.search(text))


def runs(text: str) -> list[str]:
    """The runs of word characters of *text*, whole: how a full-text index of SQLite cuts it."""
    return (_ASCII_WORD if text.isascii() else _WORD).findall(text)


def words(text: str) -> list[str]:
    """The words of *text*, in order, in the case of the text."""
    if text.isascii():
        return _ASCII_WORD.findall(text)
    found: list[str] = []
    for run in runs(text):
        if run.isascii() or not _UNSPACED_CHAR.search(run):
            found.append(run)
            continue
        for piece in _PIECE.findall(run):
            if len(piece) == 1 or not _UNSPACED_CHAR.match(piece):
                found.append(piece)
            else:
                found.extend(piece[i : i + 2] for i in range(len(piece) - 1))
    return found


def is_name(word: str) -> bool:
    """True for a word that numbers or letters a thing: one that holds a digit, or one letter of an alphabet."""
    return any(char.isdigit() for char in word) or (len(word) == 1 and not _UNSPACED_CHAR.match(word))


def name_words(text: str, leave_out: frozenset[str] = frozenset()) -> frozenset[str]:
    """The words of *text* that number or letter a thing (*leave_out*: stop words), without block ids and dates."""
    plain = _STAMP.sub(" ", text)
    names = {word for word in words(plain.lower().replace("_", " ")) if word not in leave_out and is_name(word)}
    names.update(_VERSION.findall(plain))
    return frozenset(names | {"A"} if _LETTER_A.search(plain) else names)


def named_apart(one: frozenset[str], other: frozenset[str]) -> bool:
    """True when each side names something that the other does not: "Phase 2" and "Phase 3" are two things."""
    return bool(one - other) and bool(other - one)
