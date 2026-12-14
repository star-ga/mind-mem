# Copyright 2026 STARGA, Inc.
"""A summary accepts a transcript hash of 16 ASCII hex characters only.

A digest is ``hexdigest()[:16]``: the characters 0-9 and a-f. Python's ``\\d``,
``str.isdigit``, ``str.isdecimal`` and ``int(text, 16)`` all accept digits of
other scripts (Arabic-Indic, full-width and every other decimal digit class),
and ``int`` also accepts ``_``, a sign, white space and a ``0x`` prefix. Each
such hash must raise ValueError and write nothing: a hash that is not a digest
of the bytes is a dedup key that no later summary of the bytes matches.
"""

from __future__ import annotations

import os
import string
import sys
import unicodedata

import pytest

from mind_mem import session_summarizer
from mind_mem.init_workspace import init

_MESSAGES = [{"role": "user", "content": f"We decided to ship part {k} on friday."} for k in range(3)]


def _lookalikes() -> list[str]:
    """Every non-ASCII character that a digit, number or hex test of Python can take for a hex digit."""
    out = []
    for code in range(0x80, sys.maxunicode + 1):
        c = chr(code)
        if (
            unicodedata.category(c) in {"Nd", "Nl", "No"}
            or c.isdigit()
            or c.isdecimal()
            or c.isnumeric()
            or unicodedata.normalize("NFKC", c).lower() in string.hexdigits
            or c.lower() in string.hexdigits
            or c.casefold() in string.hexdigits
        ):
            out.append(c)
    return out


def _summary(workspace: str, digest: object, dry_run: bool = False) -> object:
    path = os.path.join(workspace, "absent.jsonl")
    return session_summarizer.write_summary(workspace, path, _MESSAGES, dry_run=dry_run, transcript_hash=digest)  # type: ignore[arg-type]


@pytest.fixture
def workspace(tmp_path) -> str:
    path = str(tmp_path / "ws")
    init(path)
    return path


def _nothing_written(workspace: str) -> bool:
    folder = os.path.join(workspace, "summaries", "daily")
    return not os.path.exists(folder) or os.listdir(folder) == []


def test_every_non_ascii_digit_class_is_refused(workspace) -> None:
    lookalikes = _lookalikes()
    assert "٠" in lookalikes and "０" in lookalikes and "ａ" in lookalikes  # Arabic-Indic 0, full-width 0 and a
    assert sum(unicodedata.category(c) == "Nd" for c in lookalikes) >= 600, "the positive control: every Nd script is in"
    accepted = []
    for c in lookalikes:
        for digest in (c * 16, "0" * 15 + c, c + "f" * 15):
            try:
                _summary(workspace, digest, dry_run=True)  # a dry run: an accepted hash prints, and the loop stays fast
            except ValueError:
                continue
            accepted.append((hex(ord(c)), digest))
    assert accepted == [], accepted[:10]
    assert _nothing_written(workspace)


@pytest.mark.parametrize(
    "digest",
    [
        "٠" * 16,  # Arabic-Indic digit zero
        "۰" * 16,  # Extended Arabic-Indic digit zero
        "０" * 16,  # full-width digit zero
        "ａ" * 16,  # full-width small a
        "\U0001d7ce" * 16,  # mathematical bold digit zero
        "²" * 16,  # superscript two (isdigit, not isdecimal)
        "Ⅰ" * 16,  # Roman numeral one (isnumeric)
        "0" * 15 + "०",  # one Devanagari zero at the end
        "",
        "abc",
        "0" * 15,
        "0" * 17,
        "0123456789ABCDEF",
        "0123456789abcdeg",
        "0x23456789abcdef",
        "0_23456789abcdef",
        "+123456789abcdef",
        "-123456789abcdef",
        " 123456789abcdef",
        "0123456789abcdef\n",
        "0123456789abcde\n",
        "\t0123456789abcde",
    ],
)
def test_a_hash_that_is_not_16_ascii_hex_characters_is_refused(digest, workspace) -> None:
    with pytest.raises(ValueError):
        _summary(workspace, digest)
    assert _nothing_written(workspace)


@pytest.mark.parametrize("digest", [b"0123456789abcdef", 1234567890123456, None])
def test_a_hash_that_is_not_text_is_refused_or_read(digest, workspace) -> None:
    """None means "hash the file": the absent file then raises. Bytes and numbers raise."""
    with pytest.raises((TypeError, ValueError, FileNotFoundError)):
        _summary(workspace, digest)
    assert _nothing_written(workspace)


@pytest.mark.parametrize("digest", ["0123456789abcdef", "f" * 16, "0" * 16])
def test_a_16_ascii_hex_hash_is_accepted(digest, workspace) -> None:
    """The positive control: the validator refuses no digest."""
    assert _summary(workspace, digest)
    assert not _nothing_written(workspace)
