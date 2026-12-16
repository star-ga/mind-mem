# Copyright 2026 STARGA, Inc.
"""The JSON grammar of a transcript line: each reader equals the reference, and each parse fault shows.

The grammar cases (``_transcript_grammar``) are also in the reference corpus,
where every reader runs on them under the read hook. Here each case must give
the messages of its construction. Then a fault is planted in the one JSON parse
of the reader: one for each ``json.loads`` option (``strict``,
``object_pairs_hook``, ``object_hook``, ``parse_constant``, ``parse_float``,
``parse_int``, ``cls``) and one for each case. Each fault must make
``read_transcript`` differ from the independent reference on the case it
targets, so a reader that parses a line with other JSON rules than
``json.loads`` with its defaults fails a test.
"""

from __future__ import annotations

import json
import types
from collections.abc import Callable
from typing import Any

import pytest
from _transcript_grammar import NAMES, build
from _transcript_reference import reference_read

from mind_mem import transcript_capture
from mind_mem.transcript_capture import parse_transcript, read_transcript


def _write(tmp_path: Any, name: str) -> str:
    path = str(tmp_path / f"{name}.jsonl")
    with open(path, "wb") as handle:
        handle.write(build(name)[0])
    return path


@pytest.mark.parametrize("name", NAMES)
def test_each_grammar_case_gives_the_messages_of_its_construction(name, tmp_path) -> None:
    path = _write(tmp_path, name)
    _, numbers, expected, _ = build(name)
    want = reference_read(path)
    assert want.error is None
    assert tuple(m["line"] for m in want.messages) == numbers
    assert tuple((m["role"], m["content"]) for m in want.messages) == expected
    assert read_transcript(path) == (list(want.messages), want.digest)
    assert parse_transcript(path) == list(want.messages)


def _reject(_value: str) -> Any:
    raise json.JSONDecodeError("rejected by the fault", "", 0)


def _first_key_wins(pairs: list[tuple[str, Any]]) -> dict:
    return dict(reversed(pairs))


def _drop_objects_in_lists(record: dict) -> dict:
    return {k: [x for x in v if not isinstance(x, dict)] if isinstance(v, list) else v for k, v in record.items()}


class _FirstValueDecoder(json.JSONDecoder):
    """A decoder that takes the first JSON value of a line and ignores what follows it."""

    def decode(self, s: str, *args: Any, **kwargs: Any) -> Any:
        return self.raw_decode(s.lstrip())[0]


def _unwrap(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        return value[0]
    return json.loads(value) if isinstance(value, str) else value


#: fault -> (the parse it plants, the cases that must show it)
_FAULTS: dict[str, tuple[Callable[[str], Any], tuple[str, ...]]] = {
    "strict=False": (lambda s: json.loads(s, strict=False), ("raw_control", "all")),
    "object_pairs_hook=first key wins": (lambda s: json.loads(s, object_pairs_hook=_first_key_wins), ("duplicate_key", "all")),
    "object_hook=drop objects in lists": (lambda s: json.loads(s, object_hook=_drop_objects_in_lists), ("nested_content", "all")),
    "parse_constant=reject": (lambda s: json.loads(s, parse_constant=_reject), ("nan_infinity", "all")),
    "parse_constant=str": (lambda s: json.loads(s, parse_constant=str), ("nan_infinity", "all")),
    "parse_float=reject": (lambda s: json.loads(s, parse_float=_reject), ("big_number", "all")),
    "parse_float=str": (lambda s: json.loads(s, parse_float=str), ("big_number", "all")),
    "parse_int=reject": (lambda s: json.loads(s, parse_int=_reject), ("big_number", "all")),
    "parse_int=str": (lambda s: json.loads(s, parse_int=str), ("big_number", "all")),
    "cls=first value only": (lambda s: json.loads(s, cls=_FirstValueDecoder), ("whitespace", "all")),
    "raw non-ASCII read as Latin-1": (lambda s: json.loads(s.encode("utf-8").decode("latin-1")), ("non_ascii", "all")),
    "escapes kept as text": (lambda s: json.loads(s.replace("\\u", "\\\\u")), ("non_ascii", "all")),
    "white space kept around the line": (lambda s: json.loads(" \x0c" + s), ("whitespace", "all")),
    "a value in an array or a string unwrapped": (lambda s: _unwrap(json.loads(s)), ("not_object", "all")),
}


def _differs(path: str) -> bool:
    want = reference_read(path)
    try:
        return read_transcript(path) != (list(want.messages), want.digest)
    except Exception:  # noqa: BLE001 - a raise where the reference reads is a difference
        return True


def _shown_by(loads: Callable[[str], Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> set[str]:
    shim = types.SimpleNamespace(loads=loads, JSONDecodeError=json.JSONDecodeError)
    paths = {name: _write(tmp_path, name) for name in NAMES}
    with monkeypatch.context() as patch:
        patch.setattr(transcript_capture, "json", shim)
        return {name for name, path in paths.items() if _differs(path)}


def test_the_parse_shim_alone_changes_nothing(tmp_path, monkeypatch) -> None:
    """The control: a shim that calls ``json.loads`` with its defaults shows no difference."""
    assert _shown_by(json.loads, tmp_path, monkeypatch) == set()


@pytest.mark.parametrize("fault", sorted(_FAULTS))
def test_a_planted_parse_fault_shows_on_its_case(fault, tmp_path, monkeypatch) -> None:
    loads, targets = _FAULTS[fault]
    shown = _shown_by(loads, tmp_path, monkeypatch)
    assert set(targets) <= shown, f"{fault}: shown on {sorted(shown)}, expected {sorted(targets)}"
