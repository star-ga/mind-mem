# Copyright 2026 STARGA, Inc.
"""Every transform of the role or content text of a transcript line shows.

A fault is planted in the one line parse of the reader (``_parse_lines``): the
role or the content goes through one transform before it is stored. There is
one fault for each Unicode normal form, each case change, the removal and the
edge strip of each character class, the removal and the replacement of each
control and separator character, the folds of white space and line ends, an
ASCII escape, and a cut at each plausible length. Each fault must make
``read_transcript`` differ from the independent reference on the text case
(``_transcript_text``) of its target. A transform that ``str.strip`` already
does on the content is an equivalent fault, and a test shows that it is.
"""

from __future__ import annotations

import inspect
import textwrap
import unicodedata
from collections.abc import Callable
from typing import Any

import pytest
from _transcript_grammar import build
from _transcript_reference import reference_read

from mind_mem import transcript_capture
from mind_mem.transcript_capture import parse_transcript, read_transcript

_INNER = {"role": 'role or "unknown"', "content": "content.strip()"}
_CASE = {"role": "role_text", "content": "content_text"}
_CLASSES = ("Cc", "Cf", "Cs", "Co", "Cn", "Mn", "Mc", "Zs", "Zl", "Zp", "So", "Lo")
_CHARS = {"NUL": "\x00", "TAB": "\t", "LF": "\n", "CR": "\r", "ESC": "\x1b", "US": "\x1f", "DEL": "\x7f", "NEL": "\x85", "LS": " "}
_ROLE_CUTS = (1, 8, 16, 32, 64, 100, 128, 255, 256, 512, 1000, 1024)
_CONTENT_CUTS = (64, 100, 255, 256, 500, 512, 1000, 1024, 2000, 4096, 8192, 10000, 16384, 32768, 65535, 65536, 100000, 1 << 20)


def _in(cls: str) -> Callable[[str], bool]:
    return lambda c: unicodedata.category(c) == cls


def _drop(test: Callable[[str], bool]) -> Callable[[str], str]:
    return lambda s: "".join(c for c in s if not test(c))


def _edge(test: Callable[[str], bool]) -> Callable[[str], str]:
    def strip(s: str) -> str:
        start, end = 0, len(s)
        while start < end and test(s[start]):
            start += 1
        while end > start and test(s[end - 1]):
            end -= 1
        return s[start:end]

    return strip


def _transforms(target: str) -> dict[str, Callable[[str], str]]:
    found: dict[str, Callable[[str], str]] = {
        form: (lambda s, f=form: unicodedata.normalize(f, s)) for form in ("NFC", "NFD", "NFKC", "NFKD")
    }
    found.update({"casefold": str.casefold, "lower": str.lower, "upper": str.upper, "strip": str.strip})
    for cls in _CLASSES:
        found[f"drop {cls}"] = _drop(_in(cls))
        found[f"edge strip {cls}"] = _edge(_in(cls))
    found["drop non-ASCII"] = _drop(lambda c: ord(c) > 127)
    found["drop astral"] = _drop(lambda c: ord(c) > 0xFFFF)
    found["edge strip non-ASCII"] = _edge(lambda c: ord(c) > 127)
    for name, char in _CHARS.items():
        found[f"drop {name}"] = lambda s, c=char: s.replace(c, "")
        found[f"{name} to space"] = lambda s, c=char: s.replace(c, " ")
    found["fold white space"] = lambda s: " ".join(s.split())
    found["fold line ends"] = lambda s: "\n".join(s.splitlines())
    found["ASCII escape"] = lambda s: s.encode("ascii", "backslashreplace").decode("ascii")
    for cut in _ROLE_CUTS if target == "role" else _CONTENT_CUTS:
        found[f"cut at {cut}"] = lambda s, n=cut: s[:n]
    return found


#: Equivalent on the content: ``str.strip`` already removes every such character at the edges.
_EQUIVALENT = {"content": ("strip", "edge strip Zs", "edge strip Zl", "edge strip Zp")}
_FAULTS = [(t, name) for t in _INNER for name in _transforms(t) if name not in _EQUIVALENT.get(t, ())]


def _planted(target: str, transform: Callable[[str], str]) -> Callable[..., list[dict]]:
    """``_parse_lines`` with *transform* on the *target* text; the source must hold that call once."""
    source = textwrap.dedent(inspect.getsource(transcript_capture._parse_lines))
    old = f"encodable_text({_INNER[target]})"
    assert source.count(old) == 1, f"the parse no longer holds {old!r}"
    source = source.replace(old, f"encodable_text(_fault({_INNER[target]}))")
    scope: dict[str, Any] = {**vars(transcript_capture), "_fault": transform}
    exec(compile(source, transcript_capture.__file__, "exec"), scope)  # noqa: S102 - the planted fault
    return scope["_parse_lines"]


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    folder = tmp_path_factory.mktemp("text")
    paths = {}
    for name in ("role_text", "content_text"):
        paths[name] = str(folder / f"{name}.jsonl")
        with open(paths[name], "wb") as handle:
            handle.write(build(name)[0])
    return paths


def _differs(path: str) -> bool:
    want = reference_read(path)
    try:
        return read_transcript(path) != (list(want.messages), want.digest) or parse_transcript(path) != list(want.messages)
    except Exception:  # noqa: BLE001 - a raise where the reference reads is a difference
        return True


def test_the_text_cases_give_the_text_of_their_construction(cases) -> None:
    for name, path in cases.items():
        want = reference_read(path)
        assert want.error is None
        assert tuple((m["role"], m["content"]) for m in want.messages) == build(name)[2]
        assert read_transcript(path) == (list(want.messages), want.digest)


@pytest.mark.parametrize("target", sorted(_INNER))
def test_the_identity_plant_changes_nothing(target, cases, monkeypatch) -> None:
    """The control: the same rewrite with no transform shows no difference."""
    monkeypatch.setattr(transcript_capture, "_parse_lines", _planted(target, lambda s: s))
    assert not any(_differs(path) for path in cases.values())


@pytest.mark.parametrize(("target", "name"), _FAULTS, ids=[f"{t}: {n}" for t, n in _FAULTS])
def test_a_planted_text_transform_shows(target, name, cases, monkeypatch) -> None:
    monkeypatch.setattr(transcript_capture, "_parse_lines", _planted(target, _transforms(target)[name]))
    assert _differs(cases[_CASE[target]]), f"{target}: {name} kept every text of the case"


@pytest.mark.parametrize("name", _EQUIVALENT["content"])
def test_an_equivalent_content_transform_changes_nothing(name, cases, monkeypatch) -> None:
    """``str.strip`` removes every character of Zs, Zl and Zp at the edges: these faults are equivalent."""
    assert all(c.isspace() for c in map(chr, range(0x110000)) if unicodedata.category(c) in ("Zs", "Zl", "Zp"))
    monkeypatch.setattr(transcript_capture, "_parse_lines", _planted("content", _transforms("content")[name]))
    assert not _differs(cases["content_text"])
