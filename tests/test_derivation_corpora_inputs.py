# Copyright 2026 STARGA, Inc.
"""The corpus read and the write rules on inputs at their edges: rows with no id or a number id, read errors of each kind,
an empty block id, and a corpus directory reached through a link."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_create import BlockStoreError
from mind_mem.block_store import MarkdownBlockStore
from mind_mem.derivation_closure import ClosureRefused
from mind_mem.derivation_corpora import Copy, Corpus, corpus_copies, unwritable


class _Rows:
    def __init__(self, rows: list[dict[str, Any]] | None = None, error: Exception | None = None) -> None:
        self._rows, self._error = rows or [], error

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        if self._error is not None:
            raise self._error
        return [dict(row) for row in self._rows]


def test_a_row_with_no_id_is_read_but_holds_no_copy_and_an_id_is_text() -> None:
    rows = [{"Status": "active"}, {"_id": "", "Status": "active"}, {"_id": None}, {"_id": 5, "Status": "tombstoned"}, {}]
    blocks, copies = corpus_copies([Corpus("", _Rows(rows), None)])
    assert blocks == rows
    assert list(copies) == ["5"]
    assert [(copy.path, copy.status) for copy in copies["5"]] == [(None, "tombstoned")]


@pytest.mark.parametrize(
    "error",
    [OSError("disk"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad byte"), ValueError("bad row"), BlockStoreError("schema")],
    ids=["os", "unicode", "value", "store"],
)
def test_each_kind_of_read_error_refuses_the_erase_and_names_the_corpus(error: Exception) -> None:
    with pytest.raises(ClosureRefused) as caught:
        corpus_copies([Corpus("shared", _Rows(error=error), None)])
    assert str(caught.value) == f"refusing the erase: shared cannot be read ({error}), so its closure is unknown"
    assert caught.value.__cause__ is error


def test_an_empty_block_id_is_checked_by_every_rule(tmp_path: Path) -> None:
    root = str(tmp_path / "ws")
    corpus = Corpus("", MarkdownBlockStore(root), root)
    twin = [Copy(corpus, os.path.join(root, "a.md"), "active"), Copy(corpus, os.path.join(root, "a.md"), "active")]
    assert unwritable("", twin) == "derived block  in the workspace root has more than one copy there, and one write reaches only one"
    assert unwritable("", [Copy(corpus, os.path.join(root, "b.md"), "active")]) == (
        "derived block  in the workspace root is outside the canonical file a write reaches (b.md)"
    )


def test_a_corpus_directory_reached_through_a_link_is_compared_by_its_real_path(tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "decisions").mkdir(parents=True)
    (real / "decisions" / "DECISIONS.md").write_text("", encoding="utf-8")
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:  # a platform without symlink rights
        pytest.skip(f"no symlink here: {exc}")
    corpus = Corpus("", MarkdownBlockStore(str(link)), str(link))
    assert unwritable("D-20260101-001", [Copy(corpus, str(real / "decisions" / "DECISIONS.md"), "active")]) is None
    stray = Copy(corpus, str(real / "decisions" / "OTHER.md"), "active")
    assert unwritable("D-20260101-001", [stray]) == (
        "derived block D-20260101-001 in the workspace root is outside the canonical file a write reaches (OTHER.md)"
    )
