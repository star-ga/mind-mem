# Copyright 2026 STARGA, Inc.
"""Why a held copy cannot be tombstoned, and which ids keep a live copy, on a table of copy sets.

Each case names the exact refusal text, so a rule that is skipped, reordered or worded
without its block id, corpus or file name fails on a named case.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.derivation_corpora import Copy, Corpus, corpora, corpus_copies, still_live, unwritable

D = "D-20260101-701"


def _corpora(tmp_path: Path) -> dict[str, Corpus]:
    root = str(tmp_path / "ws")
    shared = os.path.join(root, "shared")
    return {
        "root": Corpus("", MarkdownBlockStore(root), root),
        "shared": Corpus("shared", MarkdownBlockStore(shared), shared),
        "cipher": Corpus("shared", MarkdownBlockStore(shared), shared, writable=False),
        "rows": Corpus("", object(), None),
    }


def _canonical(corpus: Corpus) -> str:
    assert corpus.root is not None
    return os.path.join(corpus.root, "decisions", "DECISIONS.md")


def test_a_copy_set_with_no_live_copy_needs_no_write(tmp_path: Path) -> None:
    c = _corpora(tmp_path)
    assert unwritable(D, []) is None
    assert unwritable(D, iter([])) is None
    assert unwritable(D, [Copy(c["cipher"], _canonical(c["cipher"]), "tombstoned")]) is None
    assert unwritable(D, [Copy(c["root"], "/elsewhere/x.md", " TOMBSTONED ")]) is None


def test_one_canonical_live_copy_per_corpus_is_writable(tmp_path: Path) -> None:
    c = _corpora(tmp_path)
    assert unwritable(D, [Copy(c["root"], _canonical(c["root"]), "active")]) is None
    assert unwritable(D, iter([Copy(c["root"], _canonical(c["root"]), "active"), Copy(c["shared"], _canonical(c["shared"]), None)])) is None
    assert unwritable(D, [Copy(c["rows"], None, "active")]) is None, "a row is written by id"
    assert unwritable(D, [Copy(c["root"], None, "active")]) is None, "no file: written by id"
    assert unwritable(D, [Copy(Corpus("", object(), None), "/any/file.md", "active")]) is None, "no corpus directory: nothing to compare"


@pytest.mark.parametrize("label_key", ["cipher"])
def test_a_live_copy_in_ciphertext_is_refused_with_its_corpus(tmp_path: Path, label_key: str) -> None:
    c = _corpora(tmp_path)
    copy = Copy(c[label_key], _canonical(c[label_key]), "active")
    assert unwritable(D, [copy]) == f"derived block {D} in shared is ciphertext under a namespace root, which an erase cannot tombstone"
    assert unwritable("", [copy]) == "derived block  in shared is ciphertext under a namespace root, which an erase cannot tombstone"
    root_cipher = Corpus("", MarkdownBlockStore(str(tmp_path)), str(tmp_path), writable=False)
    assert unwritable(D, [Copy(root_cipher, None, "active")]) == (
        f"derived block {D} in the workspace root is ciphertext under a namespace root, which an erase cannot tombstone"
    )


def test_two_copies_in_one_corpus_are_refused_even_when_one_is_a_tombstone(tmp_path: Path) -> None:
    c = _corpora(tmp_path)
    twin = [Copy(c["root"], _canonical(c["root"]), "tombstoned"), Copy(c["root"], _canonical(c["root"]), "active")]
    assert unwritable(D, twin) == f"derived block {D} in the workspace root has more than one copy there, and one write reaches only one"
    assert unwritable(D, reversed(twin)) == unwritable(D, twin)
    spread = [Copy(c["root"], _canonical(c["root"]), "active"), Copy(c["shared"], _canonical(c["shared"]), "active")]
    assert unwritable(D, spread) is None, "one copy in each of two corpora is two writes, one each"
    rows = [Copy(c["rows"], None, "active"), Copy(c["rows"], None, "active")]
    assert unwritable(D, rows) == f"derived block {D} in the workspace root has more than one copy there, and one write reaches only one"


def test_a_live_copy_outside_its_canonical_file_is_refused_with_the_file_name(tmp_path: Path) -> None:
    c = _corpora(tmp_path)
    stray = os.path.join(c["root"].root or "", "memory", "IMPORTED.md")
    assert unwritable(D, [Copy(c["root"], stray, "active")]) == (
        f"derived block {D} in the workspace root is outside the canonical file a write reaches (IMPORTED.md)"
    )
    assert unwritable("NOPREFIX", [Copy(c["shared"], _canonical(c["shared"]), "active")]) == (
        "derived block NOPREFIX in shared is outside the canonical file a write reaches (DECISIONS.md)"
    )
    os.makedirs(os.path.join(c["root"].root or "", "decisions"), exist_ok=True)
    Path(_canonical(c["root"])).write_text("", encoding="utf-8")
    link = tmp_path / "link.md"
    try:
        link.symlink_to(_canonical(c["root"]))
    except (OSError, NotImplementedError) as exc:  # a platform without symlink rights
        pytest.skip(f"no symlink here: {exc}")
    assert unwritable(D, [Copy(c["root"], str(link), "active")]) is None, "a link to the canonical file is that file"


def test_the_first_copy_that_breaks_a_rule_names_the_refusal(tmp_path: Path) -> None:
    c = _corpora(tmp_path)
    good = Copy(c["root"], _canonical(c["root"]), "active")
    cipher = Copy(c["cipher"], _canonical(c["cipher"]), "active")
    stray = Copy(c["root"], "/x/STRAY.md", "active")
    assert (
        unwritable(D, [good, cipher])
        == f"derived block {D} in shared is ciphertext under a namespace root, which an erase cannot tombstone"
    )
    assert unwritable(D, [cipher, Copy(c["shared"], "/y/S.md", "active")]).startswith(f"derived block {D} in shared is ciphertext")
    assert unwritable(D, [Copy(c["shared"], "/y/S.md", "active"), cipher]).endswith("one write reaches only one")
    assert unwritable(D, [stray]).endswith("(STRAY.md)")


def _block(block_id: str, status: str) -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: s {block_id}\nStatus: {status}\n\n"


def test_still_live_reads_the_corpora_again_and_names_each_id_with_a_live_copy(tmp_path: Path) -> None:
    from mind_mem.init_workspace import init

    ws = str(tmp_path / "ws")
    init(ws)
    a, b, gone = "D-20260101-711", "D-20260101-712", "D-20260101-713"
    path = Path(ws) / "decisions" / "DECISIONS.md"
    path.write_text(path.read_text(encoding="utf-8") + _block(a, "active") + _block(b, "active") + _block(gone, "active"), encoding="utf-8")
    _blocks, copies = corpus_copies(corpora(ws))
    held = {bid: copies[bid] for bid in (a, b, gone)}
    assert still_live(held) == [a, b, gone]
    text = path.read_text(encoding="utf-8").replace(_block(a, "active"), _block(a, "tombstoned")).replace(_block(gone, "active"), "")
    path.write_text(text, encoding="utf-8")
    assert still_live(held) == [b], "a tombstoned id and an id no corpus holds now are not live"
    assert still_live({b: held[b]}) == [b]
    assert still_live({}) == []
    assert still_live({b: ()}) == [], "an id with no copy names no corpus to read"
    assert still_live({a: held[a], b: ()}) == [b], "the corpus read for one id finds the live copy of another"
