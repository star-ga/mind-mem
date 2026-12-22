# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" and "corpus" fixtures are the arguments of each test)
"""A tombstoned copy never hides a live copy, and an encrypted root keeps the file of each copy.

* Twin: one corpus holds two copies of a derived id, the first tombstoned and the
  second live. A write reaches only the first copy, so the plan refuses the erase,
  and the source stays. A tombstoned copy in another corpus refuses nothing.
* Canonical file: a root copy outside the file a write reaches refuses the plan on
  the Markdown and on the encrypted backend (the encrypted root is read file by
  file, so each copy keeps its path).
* Check after the writes: with the plan's own copy check taken out, a write that
  reached another copy than the live one still stops the erase before the source
  goes, because a new read finds the live copy.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_erase_namespaced_corpora import corpus, status_in  # noqa: F401
from test_erase_reaches_derived_blocks import S, erase
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

LEGACY, TWIN, SPLIT = "D-20260101-641", "IMP-D6TWIN-01", "D-20260101-661"
REFUSED = "Delete refused by governance."


def _encrypted(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = root / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["block_store"] = {"backend": "encrypted"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "d6-twin-canonical")


def _twins(root: Path) -> None:
    dead = _blk(TWIN, "zqTWINdead", extra=f"\nDerivedFrom: {S}").replace("Status: active", "Status: tombstoned")
    _w(root, "memory/IMPORTED.md", dead + _blk(TWIN, "zqTWINlive", extra=f"\nDerivedFrom: {S}"))


def _legacy(root: Path) -> None:
    _w(root, "decisions/LEGACY.md", _blk(LEGACY, "zqROOTLEGACYcanary", extra=f"\nDerivedFrom: {S}"))


def _source(root: Path) -> object:
    from mind_mem.storage import get_block_store

    return (get_block_store(str(root)).get_by_id(S) or {}).get("Status")


def _statuses(root: Path, rel: str, block_id: str) -> list[str]:
    from mind_mem.block_parser import parse_file

    return [str(block.get("Status")) for block in parse_file(str(root / rel)) if block.get("_id") == block_id]


def test_a_tombstoned_twin_does_not_hide_a_live_twin(corpus: Path) -> None:
    from mind_mem.derivation_closure import ClosureRefused, plan_delete

    _twins(corpus)
    with pytest.raises(ClosureRefused, match="more than one copy"):
        plan_delete(str(corpus), {S})


def test_the_door_refuses_a_twin_and_keeps_the_source(corpus: Path) -> None:
    _twins(corpus)
    body = json.loads(erase(corpus))
    assert body.get("error") == REFUSED and "more than one copy" in body.get("detail", ""), body
    assert _source(corpus) == "active"
    assert _statuses(corpus, "memory/IMPORTED.md", TWIN) == ["tombstoned", "active"]


def test_a_tombstoned_copy_in_another_corpus_refuses_nothing(corpus: Path) -> None:
    dead = _blk(SPLIT, "zqSPLITdead", extra=f"\nDerivedFrom: {S}").replace("Status: active", "Status: tombstoned")
    _w(corpus, "shared/decisions/DECISIONS.md", dead)
    _w(corpus, "decisions/DECISIONS.md", _blk(SPLIT, "zqSPLITlive", extra=f"\nDerivedFrom: {S}"))
    body = json.loads(erase(corpus))
    assert body.get("error") is None, body
    assert status_in(corpus, "decisions/DECISIONS.md", SPLIT) == "tombstoned"
    assert status_in(corpus, "decisions/DECISIONS.md", S) is None


@pytest.mark.parametrize("backend", ["markdown", "encrypted"])
def test_a_root_copy_outside_its_canonical_file_refuses_the_plan(corpus: Path, monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    from mind_mem.derivation_closure import ClosureRefused, plan_delete

    if backend == "encrypted":
        _encrypted(corpus, monkeypatch)
    _legacy(corpus)
    with pytest.raises(ClosureRefused, match=r"outside the canonical file a write reaches \(LEGACY.md\)"):
        plan_delete(str(corpus), {S})


def test_the_encrypted_root_reads_each_copy_with_its_file(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.derivation_corpora import corpora, corpus_copies

    _encrypted(corpus, monkeypatch)
    _legacy(corpus)
    root = corpora(str(corpus))[0]
    _blocks, copies = corpus_copies((root,))
    assert [Path(str(copy.path)).name for copy in copies[LEGACY]] == ["LEGACY.md"]
    assert all(copy.path is not None for held in copies.values() for copy in held)


@pytest.mark.parametrize("case", ["twin", "encrypted-legacy"])
def test_a_write_that_missed_the_live_copy_stops_the_erase(corpus: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    import mind_mem.derivation_corpora as derivation_corpora

    if case == "twin":
        _twins(corpus)
        live_id = TWIN
    else:
        _encrypted(corpus, monkeypatch)
        _legacy(corpus)
        live_id = LEGACY
    assert _source(corpus) == "active"  # positive control: the source is there before the erase
    monkeypatch.setattr(derivation_corpora, "unwritable", lambda *_args: None)  # the plan's own copy check taken out
    body = json.loads(erase(corpus))
    assert live_id in body["erase_incomplete"]["still_live"], body
    assert f"{live_id} keep a live copy after the tombstone write" in body.get("detail", ""), body
    assert _source(corpus) == "active", "the source went although a derived copy stays live"
