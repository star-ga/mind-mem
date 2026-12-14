# Copyright 2026 STARGA, Inc.
"""Unit rules of the erase corpora: a row store, an unmapped id, a plan with no copy, and the stamped keys."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

S, D1 = "D-20260101-501", "IMP-D6-D1"


class _RowStore:
    """A store with no files: every block is a row."""

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return [{"_id": D1, "Status": "active", "DerivedFrom": S}]


def test_a_row_store_is_one_corpus_whose_copies_have_no_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from mind_mem import derivation_corpora, storage

    monkeypatch.setattr(storage, "_backend_name", lambda *_args, **_kw: "postgres")
    monkeypatch.setattr(storage, "get_block_store", lambda *_args, **_kw: _RowStore())
    (tmp_path / "shared" / "decisions").mkdir(parents=True)
    (corpus,) = derivation_corpora.corpora(str(tmp_path))
    assert corpus.namespace == "" and isinstance(corpus.store, _RowStore), "a row store holds every namespace itself"
    blocks, copies = derivation_corpora.corpus_copies([corpus])
    assert [block["_id"] for block in blocks] == [D1]
    assert [(copy.path, copy.status) for copy in copies[D1]] == [(None, "active")]
    assert derivation_corpora.unwritable(D1, copies[D1]) is None, "a row is written by id, with no canonical file"


def test_an_id_with_no_canonical_file_cannot_be_tombstoned(tmp_path: Path) -> None:
    from mind_mem.block_store import MarkdownBlockStore
    from mind_mem.derivation_corpora import Copy, Corpus, unwritable

    corpus = Corpus("shared", MarkdownBlockStore(str(tmp_path)), str(tmp_path))
    reason = unwritable("FACT-SH-1", [Copy(corpus, str(tmp_path / "intelligence" / "LEDGER.md"), "active")])
    assert reason is not None and "outside the canonical file" in reason, reason
    assert unwritable("FACT-SH-1", [Copy(corpus, str(tmp_path / "x.md"), "tombstoned")]) is None, "a tombstone needs no write"


def test_a_plan_id_with_no_stored_copy_stops_the_tombstone_writes() -> None:
    from mind_mem.derivation_closure import ERASE, RELATION_EDGE, ClosureRefused, ErasePlan, tombstone_closure

    class _Gate:
        def admit_batch(self, **_kw: Any) -> Any:
            from contextlib import nullcontext

            return nullcontext()

    with pytest.raises(ClosureRefused, match=f"derived block {D1} has no stored copy to tombstone"):
        tombstone_closure(_Gate(), ErasePlan(frozenset({S}), ERASE, {D1: RELATION_EDGE}), "test", "")


def test_caller_metadata_cannot_forge_the_namespace_or_absent_keys() -> None:
    from mind_mem.derivation_closure import ERASE, RELATION_EDGE, RETIRE, ErasePlan

    forged = {"door": "x", "closure_namespaces": {D1: ["shared"]}, "closure_absent": [D1]}
    assert ErasePlan(frozenset({S}), RETIRE).stamp(forged) == {"door": "x", "delete_class": "retire"}
    stamped = ErasePlan(frozenset({S}), ERASE, {}, {"D-GHOST-1": RELATION_EDGE}).stamp(forged)
    assert stamped["closure_namespaces"] == {} and stamped["closure_absent"] == ["D-GHOST-1"], stamped
