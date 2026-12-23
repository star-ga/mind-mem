# Copyright 2026 STARGA, Inc.
"""A tombstone in any form of a ``Status`` value is withheld, also when its id is released.

The parser and the stores give a status as a text, a list, and in other forms.
``is_tombstoned`` reads the tombstone word in each of them:

* a text, when one of its lines (spaces and case ignored) is the word,
* a list, tuple, set or frozenset, when one of its items is a tombstone,
* a dict, when one of its keys or values is a tombstone.

Only a whole line or a whole item counts: ``tombstoned-x``, ``nottombstoned``
and ``tombstone`` are not tombstones, and a released block with such a status
stays served. Each admission function gives the same answer, with and without
the ``include_pending`` widening, and the live-status map of a stale index keeps
the tombstone of each form.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem.admissibility import admissible, admit_corpus, admit_leg, live_statuses, with_live_statuses
from mind_mem.derivation_closure import is_tombstoned
from mind_mem.init_workspace import init

T = "INBOX-20260101-001"
RELEASED = frozenset({T})
ALLOWS = (frozenset(), frozenset({"pending"}))
_LISTS: tuple[list[Any], ...] = (["tombstoned", "x"], ["x", "tombstoned"], [" Tombstoned ", "x"])
#: Each status form that holds the tombstone word: withheld although the id is released.
WITHHELD: tuple[Any, ...] = (
    "tombstoned",
    *_LISTS,
    *(tuple(items) for items in _LISTS),
    *(set(items) for items in _LISTS[::2]),  # the first two lists are one set
    *(frozenset(items) for items in _LISTS[::2]),
    {"note": "tombstoned"},
    {"tombstoned": "note"},
    [["tombstoned"], "x"],
    ("x", ("y", " TOMBSTONED")),
    [{"k": ["x", "tombstoned"]}],
    "tombstoned\nx",
    "x\ntombstoned",
    "x\r\n Tombstoned \r\ny",
)
#: Released forms with no whole tombstone line or item: served. ``[]`` is unstated and served with no release.
ADMITTED: tuple[tuple[Any, frozenset[str]], ...] = (
    (["pending", "x"], RELEASED),
    ("pending", RELEASED),
    (["tombstone", "x"], RELEASED),
    ("tombstoned-x", RELEASED),
    ("nottombstoned", RELEASED),
    ({"tombstone": "x tombstoned y"}, RELEASED),
    ("x tombstoned", RELEASED),
    ([], frozenset()),
)


def _form_id(value: Any) -> str:
    """A test id that does not depend on the hash seed (a set prints its items in hash order)."""
    if isinstance(value, (set, frozenset)):
        return f"{type(value).__name__}{sorted(map(repr, value))}"
    return repr(value)


def _answers(status: Any, releases: frozenset[str], allow: frozenset[str]) -> dict[str, bool]:
    """Whether each admission function serves one block with *status*."""
    block = {"_id": T, "Status": status, "Statement": "s"}
    hit = {"_id": T, "status": status, "score": 1.0}
    return {
        "admissible": T in admissible([block], releases=releases, allow=allow),
        "admit_corpus": [b["_id"] for b in admit_corpus([block], releases=releases, allow=allow)] == [T],
        "admit_leg": [h["_id"] for h in admit_leg([hit], releases=releases, allow=allow)] == [T],
    }


@pytest.mark.parametrize("allow", ALLOWS, ids=("plain", "include_pending"))
@pytest.mark.parametrize("status", WITHHELD, ids=_form_id)
def test_a_released_tombstone_of_each_form_is_withheld(status: Any, allow: frozenset[str]) -> None:
    assert _answers(status, RELEASED, allow) == dict.fromkeys(("admissible", "admit_corpus", "admit_leg"), False)


@pytest.mark.parametrize("allow", ALLOWS, ids=("plain", "include_pending"))
@pytest.mark.parametrize(("status", "releases"), ADMITTED, ids=_form_id)
def test_a_status_with_no_whole_tombstone_item_is_served(status: Any, releases: frozenset[str], allow: frozenset[str]) -> None:
    assert _answers(status, releases, allow) == dict.fromkeys(("admissible", "admit_corpus", "admit_leg"), True)


@pytest.mark.parametrize("status", (None, "", (), [], {}, set(), 0, 1, True, False, 1.5, b"tombstoned", bytearray(b"tombstoned"), object()))
def test_values_that_hold_no_tombstone_text_are_not_tombstones(status: Any) -> None:
    assert is_tombstoned(status) is False


@pytest.mark.parametrize("status", WITHHELD, ids=_form_id)
def test_the_one_predicate_reads_each_form(status: Any) -> None:
    assert is_tombstoned(status) is True


# --- the live-status map of a stale index keeps the tombstone (T5) ---------------------------------


def _stale_index_workspace(tmp_path: Path) -> str:
    """A workspace with a built index whose inbox file changed after the build (so the index is stale)."""
    from mind_mem.sqlite_index import build_index, is_stale

    ws = str(tmp_path / "w")
    os.makedirs(ws)
    init(ws)
    inbox = Path(ws, "memory", "INBOX.md")
    inbox.write_text(f"[{T}]\nStatement: s\nStatus: pending\n", encoding="utf-8")
    build_index(ws, incremental=False)
    inbox.write_text(f"[{T}]\nStatement: s changed\nStatus: pending\n", encoding="utf-8")
    assert is_stale(ws), "premise: the index is stale, so the live-status map is read"
    return ws


def _live_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: Any, releases: frozenset[str], allow: frozenset[str]) -> bool:
    """Serve a stale index hit for *T* through the live-status map, where the corpus gives *status*."""
    ws = _stale_index_workspace(tmp_path)
    monkeypatch.setattr("mind_mem.block_parser.parse_bytes", lambda _data, _path: [{"_id": T, "Status": status}])
    live = live_statuses(ws)
    assert T in live, "positive control: the live-status map covers the block"
    hits = with_live_statuses([{"_id": T, "status": "active", "score": 1.0}], live)
    return [h["_id"] for h in admit_leg(hits, releases=releases, allow=allow)] == [T]


@pytest.mark.parametrize("allow", ALLOWS, ids=("plain", "include_pending"))
@pytest.mark.parametrize("status", WITHHELD, ids=_form_id)
def test_the_live_status_map_keeps_the_tombstone_of_each_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: Any, allow: frozenset[str]
) -> None:
    served = _live_answer(tmp_path, monkeypatch, status, RELEASED, allow)
    assert served is False
    assert served == _answers(status, RELEASED, allow)["admit_leg"], "the live path and the raw value agree"


@pytest.mark.parametrize("allow", ALLOWS, ids=("plain", "include_pending"))
@pytest.mark.parametrize(("status", "releases"), ADMITTED, ids=_form_id)
def test_the_live_status_map_serves_each_released_form_with_no_tombstone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: Any, releases: frozenset[str], allow: frozenset[str]
) -> None:
    served = _live_answer(tmp_path, monkeypatch, status, releases, allow)
    assert served is True
    assert served == _answers(status, releases, allow)["admit_leg"], "the live path and the raw value agree"
