# Copyright 2026 STARGA, Inc.
"""The good-passphrase run of every entry: its key derivations, the life of its stores, and no new plaintext.

The workspace is sealed before its first index build, and the token is in a
block of a sealed file. For each entry of the sweep:

* COUNT: the key derivations of the call (PBKDF2, 600,000 rounds each) are at
  or below the entry's row of the ceiling table ``_f6_counts.COUNTS`` (measured;
  a row only goes down), and 0 on the plain path (no encryption selected). The
  answer of each entry of ``_f6_work_rows.SEALED_DONE`` is checked too; an entry
  that does no work here has its row in ``test_encrypted_start_work_counts.py``.
* LIFETIME: every store built during an in-process call is collected after the
  call returns and one full collection: no store, and so no key, outlives it.
* PLAINTEXT: no file under the workspace outside the set, and no file of the
  process temporary folder, holds the token, unless ``(entry, path pattern)`` is
  a row of :data:`PLAINTEXT_AT_BASE` (measured at the base, owned by a named row).
"""

from __future__ import annotations

import fnmatch
import gc
import os
import shutil
import tempfile
import threading

import pytest
from _f6_counts import COUNTS
from _f6_sites import TOKEN, build, watched
from _f6_sweep import copy
from _f6_work import missing_words, recorded
from _f6_work_rows import SEALED_DONE
from test_encrypted_start_entry_sweep import _SKIP, ENTRIES, run
from test_encrypted_start_refuses_doors import GOOD

#: ``(entry, path pattern) -> (base SHA, the command that measured the hit at the base, the row that owns the sink)``. Only goes down.
PLAINTEXT_AT_BASE: dict[tuple[str, str], tuple[str, str, str]] = {
    ("http:_handle_clear", "memory/deleted_blocks.jsonl"): (
        "c194bdad",
        "PYTHONPATH=<base tree>/src python3 tests/f6_plaintext_at_base.py http:_handle_clear",
        "the delete journal: it keeps each deleted block as written, by its contract; its sealing at rest is its own change",
    ),
}
#: Reading entries that the cost line of the changelog names, and each entry whose count is 3 or more: no start for each file.
PER_FILE = sorted(
    {"mcp:recall", "mcp:approve_apply#1", "mcp:scan", "sub:sqlite_index build", "mcp:propose_update#1", "sub:mm anchor"}
    | {e for e, n in COUNTS.items() if n >= 3}
)
CALLED = [e for e in ENTRIES if e not in _SKIP]


@pytest.fixture(scope="module")
def sealed_first(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-good-run")), "backend", index_first=False)


@pytest.fixture(scope="module")
def plain_template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-plain-run")), "passphrase", index_first=False)


def _own_tmp(tmp_path, monkeypatch) -> str:
    tmp = str(tmp_path / "process-tmp")
    os.makedirs(tmp)
    monkeypatch.setenv("TMPDIR", tmp)
    monkeypatch.setattr(tempfile, "tempdir", tmp)
    return tmp


def _hits(ws: str, tmp: str) -> list[str]:
    inside = watched(ws)
    found = []
    for root in (ws, tmp):
        for folder, _dirs, names in os.walk(root):
            for name in names:
                path = os.path.join(folder, name)
                if os.path.realpath(path) in inside or os.path.islink(path):
                    continue
                with open(path, "rb") as fh:
                    if TOKEN.encode() in fh.read():
                        found.append(os.path.relpath(path, root if root == ws else os.path.dirname(tmp)))
    return sorted(found)


def _good_run(entry: str, template, tmp_path, monkeypatch) -> tuple[dict, list[str]]:
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    tmp = _own_tmp(tmp_path, monkeypatch)
    answer, seen = run(entry, ws, template["staged"], tmp_path)
    return {**seen, "answer": answer}, _hits(ws, tmp)


@pytest.mark.parametrize("entry", CALLED)
def test_each_entry_with_the_good_passphrase_stays_under_its_count_keeps_no_store_and_writes_no_plaintext(
    sealed_first, tmp_path, monkeypatch, entry
) -> None:
    seen, hits = _good_run(entry, sealed_first, tmp_path, monkeypatch)
    recorded(entry, seen["kdf"])
    assert entry in COUNTS, f"{entry} has no row in the ceiling table (measured {seen['kdf']})"
    assert seen["kdf"] <= COUNTS[entry], f"{entry} derived the key {seen['kdf']} times, above its ceiling {COUNTS[entry]}"
    assert missing_words(SEALED_DONE.get(entry, ()), seen["answer"]) == [], f"{entry} did not do its work: {seen['answer'][:600]}"
    stores = seen.get("stores", [])
    gc.collect()
    alive = [type(ref()).__name__ for ref in stores if ref() is not None]
    assert alive == [], f"{entry} kept {alive} alive after the call"
    stray = [h for h in hits if not any(e == entry and fnmatch.fnmatch(h, pat) for e, pat in PLAINTEXT_AT_BASE)]
    assert stray == [], f"{entry} wrote the text of a sealed file outside the set: {stray}"


@pytest.mark.parametrize("entry", CALLED)
def test_on_the_plain_path_no_entry_derives_a_key(plain_template, tmp_path, monkeypatch, entry) -> None:
    ws = copy(plain_template, "unsealed", tmp_path, monkeypatch, None)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)  # the markdown backend and no passphrase
    _answer, seen = run(entry, ws, plain_template["staged"], tmp_path)
    assert seen["kdf"] == 0, f"{entry} derived a key {seen['kdf']} times with no encryption selected"


def _doubled(template, tmp_path, monkeypatch) -> dict:
    """The template with each decision and entity file present twice: a twin with new block ids, sealed under the same key."""
    import re

    from mind_mem.block_store_encrypted import encrypt_workspace

    out = dict(template)
    ws = str(tmp_path / "doubled-ws")
    shutil.copytree(template["plain"], ws, symlinks=True)
    for path in sorted(watched(ws)):
        if path.endswith(".md") and (os.sep + "decisions" + os.sep in path or os.sep + "entities" + os.sep in path):
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            text = re.sub(r"^\[([A-Z]+)-(\d{8})-\d(\d\d)\]", r"[\1-\2-9\3]", text, flags=re.M)
            text = re.sub(r"^\[(PER|PRJ|TOOL)-([A-Z0-9-]+)\]", r"[\1-\2TWIN]", text, flags=re.M)
            with open(path[:-3] + "-twin.md", "w", encoding="utf-8") as fh:
                fh.write(text)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    assert encrypt_workspace(ws)["failed"] == 0
    out["ws"] = ws
    return out


@pytest.mark.parametrize("entry", PER_FILE)
def test_the_count_does_not_grow_with_the_corpus(sealed_first, tmp_path, monkeypatch, entry) -> None:
    one, _hits_one = _good_run(entry, sealed_first, tmp_path / "one", monkeypatch)
    two, _hits_two = _good_run(entry, _doubled(sealed_first, tmp_path, monkeypatch), tmp_path / "two", monkeypatch)
    assert one["kdf"] == two["kdf"], f"{entry}: {one['kdf']} derivations on the template, {two['kdf']} with twice the files"


def test_control_the_plain_twin_holds_the_token_in_its_index(sealed_first, tmp_path, monkeypatch) -> None:
    from mind_mem.sqlite_index import build_index

    ws = copy(sealed_first, "unsealed", tmp_path, monkeypatch, None)
    build_index(ws, incremental=False)
    assert any(h.startswith(".mind-mem-index") for h in _hits(ws, _own_tmp(tmp_path, monkeypatch)))


def test_control_a_planted_writer_and_a_left_temp_file_are_hits(sealed_first, tmp_path, monkeypatch) -> None:
    ws = copy(sealed_first, "sealed", tmp_path, monkeypatch, None)
    tmp = _own_tmp(tmp_path, monkeypatch)
    with open(os.path.join(ws, "f6-planted.json"), "w", encoding="utf-8") as fh:
        fh.write(TOKEN)
    with open(os.path.join(tmp, "left.md"), "w", encoding="utf-8") as fh:
        fh.write(TOKEN)
    assert _hits(ws, tmp) == ["f6-planted.json", os.path.join("process-tmp", "left.md")]


def test_control_a_second_start_planted_in_a_swept_entry_is_above_its_ceiling(sealed_first, tmp_path, monkeypatch) -> None:
    import mind_mem.mcp.tools.governance as governance

    real = governance.start_reader

    def twice(workspace, *, root=None):
        # A second start in the same search derives no key now; a start in a bare thread, outside the search's
        # key scope, derives one more, and the sweep must see it.
        extra = threading.Thread(target=real, args=(workspace,), kwargs={"root": root})
        extra.start()
        extra.join()
        return real(workspace, root=root)

    monkeypatch.setattr(governance, "start_reader", twice)
    seen, _hits_seen = _good_run("mcp:scan", sealed_first, tmp_path, monkeypatch)
    assert seen["kdf"] > COUNTS["mcp:scan"]


def test_control_a_store_kept_in_a_module_dict_outlives_its_entry(sealed_first, tmp_path, monkeypatch) -> None:
    import mind_mem.storage as storage

    kept: dict[str, object] = {}
    real = storage._local_store

    def keep(workspace, backend, *, root=None):
        kept[workspace] = store = real(workspace, backend, root=root)
        return store

    monkeypatch.setattr(storage, "_local_store", keep)
    seen, _hits_seen = _good_run("mcp:scan", sealed_first, tmp_path, monkeypatch)
    gc.collect()
    assert [ref for ref in seen["stores"] if ref() is not None], "the planted cache should keep a store alive"
