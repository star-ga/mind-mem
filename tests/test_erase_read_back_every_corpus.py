# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" and "corpus" fixtures are the arguments of each test)
"""The read after the tombstone writes reads every corpus it touched, and it runs whether or not a write happened.

A twin is one corpus holding two copies of a derived id, the first tombstoned and the
second live. A tombstone write reaches only the first copy, so it writes nothing and the
live copy stays served. The plan's own copy check (``unwritable``) is taken out here, so
only the read after the writes can stop the erase before the source goes.

* Every corpus: the twin sits in the root corpus, in ``shared/``, in ``agents/bob/`` and
  in the declared custom namespace ``projects/``, next to derived blocks in the other
  corpora that do get a write. A read back of only some corpora leaves the source removed.
* No write: the twin is the only block the source reaches, so no tombstone is written.
  A read back that runs only after a write leaves the source removed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_erase_namespaced_corpora import corpus  # noqa: F401
from test_erase_reaches_derived_blocks import S, erase
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

TWIN, LONE = "IMP-D6TWIN-09", "D-20260101-671"
REFUSED = "Delete refused by governance."
#: the corpus that holds the twin -> the file it is written to
WHERE = {
    "root": "memory/IMPORTED.md",
    "shared": "shared/memory/IMPORTED.md",
    "agents/bob": "agents/bob/memory/IMPORTED.md",
    "projects": "projects/memory/IMPORTED.md",
}


def _twins(root: Path, rel: str, source: str) -> None:
    dead = _blk(TWIN, "zqTWIN9dead", extra=f"\nDerivedFrom: {source}").replace("Status: active", "Status: tombstoned")
    _w(root, rel, dead + _blk(TWIN, "zqTWIN9live", extra=f"\nDerivedFrom: {source}"))


def _status(root: Path, block_id: str) -> object:
    from mind_mem.storage import get_block_store

    return (get_block_store(str(root)).get_by_id(block_id) or {}).get("Status")


def _statuses(root: Path, rel: str, block_id: str) -> list[str]:
    from mind_mem.block_parser import parse_file

    return [str(block.get("Status")) for block in parse_file(str(root / rel)) if block.get("_id") == block_id]


def _take_the_copy_check_out(monkeypatch: pytest.MonkeyPatch) -> None:
    import mind_mem.derivation_corpora as derivation_corpora

    monkeypatch.setattr(derivation_corpora, "unwritable", lambda *_args: None)


def _erase(root: Path, source: str) -> dict[str, Any]:
    assert _status(root, source) == "active", "positive control: the source is there before the erase"
    body: dict[str, Any] = json.loads(erase(root, source))
    return body


@pytest.mark.parametrize("held_in", sorted(WHERE))
def test_the_read_back_reads_the_corpus_of_a_twin_next_to_written_corpora(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, held_in: str
) -> None:
    from mind_mem.derivation_closure import plan_delete

    _twins(corpus, WHERE[held_in], S)
    _take_the_copy_check_out(monkeypatch)
    touched = {copy.corpus.namespace or "root" for held in plan_delete(str(corpus), {S}).copies.values() for copy in held}
    assert len(touched) > 1 and held_in in touched, f"positive control: the erase touches more corpora than the twin's ({touched})"
    body = _erase(corpus, S)
    assert TWIN in body["erase_incomplete"]["still_live"] and f"{TWIN} keep a live copy" in body.get("detail", ""), body
    assert _status(corpus, S) == "active", f"the source went although the twin in {held_in} stays live"


@pytest.mark.parametrize("held_in", sorted(WHERE))
def test_the_read_back_runs_when_no_tombstone_was_written(corpus: Path, monkeypatch: pytest.MonkeyPatch, held_in: str) -> None:
    from mind_mem.derivation_closure import plan_delete

    _w(corpus, "decisions/DECISIONS.md", _blk(LONE, "zqLONEsource"))
    _twins(corpus, WHERE[held_in], LONE)
    _take_the_copy_check_out(monkeypatch)
    assert sorted(plan_delete(str(corpus), {LONE}).reached) == [TWIN], "positive control: the twin is the only reached id"
    body = _erase(corpus, LONE)
    assert body.get("error") == REFUSED and f"{TWIN} keep a live copy" in body.get("detail", ""), body
    assert _status(corpus, LONE) == "active", f"the source went although the twin in {held_in} stays live"
    assert _statuses(corpus, WHERE[held_in], TWIN) == ["tombstoned", "active"], "no tombstone was written: the write reaches the first copy"


def test_the_read_back_reads_a_namespace_twin_behind_a_root_copy(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The id's first copy sits in the root corpus; its twin in ``shared/`` is the only reason to read that corpus back."""
    from mind_mem.derivation_closure import plan_delete

    _w(corpus, "decisions/DECISIONS.md", _blk(LONE, "zqLONEsource"))
    _w(corpus, WHERE["root"], _blk(TWIN, "zqTWIN9root", extra=f"\nDerivedFrom: {LONE}"))
    _twins(corpus, WHERE["shared"], LONE)
    _take_the_copy_check_out(monkeypatch)
    plan = plan_delete(str(corpus), {LONE})
    assert sorted(plan.reached) == [TWIN], "positive control: the twin is the only reached id"
    assert [copy.corpus.namespace for copy in plan.copies[TWIN]] == ["", "shared", "shared"], "positive control: root copy first"
    body = _erase(corpus, LONE)
    assert body["erase_incomplete"]["still_live"] == [TWIN] and f"{TWIN} keep a live copy" in body.get("detail", ""), body
    assert _status(corpus, LONE) == "active", "the source went although the shared twin stays live"
