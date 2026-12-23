"""A workspace with no sealed file: the same recall bytes, and no additional file read.

Each case runs the recall door twice on identical workspaces: once as shipped,
and once with every sealed-file hook neutralised (the count reads 0 without
opening anything, and the non-encrypted reader is plain ``parse_file``). The
replies must match byte for byte, and each file must be opened as many times.

Each workspace is built right after it is made, so both are on the same side of
the window in which a file just changed is hashed once more, however long an
encrypted build takes. All workspaces of the module share one salt, and the key
of that salt is derived one time for the module: the product's rounds stay.
"""

from __future__ import annotations

import builtins
import functools
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_TOKEN, make_workspace

from mind_mem.sqlite_index import build_index

INSTANT = "2026-06-02"


@pytest.fixture(scope="module", autouse=True)
def _one_key(tmp_path_factory: pytest.TempPathFactory):
    """One salt for every workspace of the module, and its key derived one time."""
    from mind_mem import encryption

    keys = tmp_path_factory.mktemp("keys") / ".mind-mem-keys"
    encryption.EncryptionManager(str(keys.parent), PASSPHRASE)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(encryption, "_pbkdf2", functools.lru_cache(maxsize=4)(encryption._pbkdf2))
        yield keys


def _made(root: Path, store: str, keys: Path, indexed: bool, build=build_index) -> Path:
    """A workspace with the module's keys, built at once when *indexed*."""
    ws = make_workspace(root, backend=store)
    if os.environ.get("MIND_MEM_ENCRYPTION_PASSPHRASE"):  # the plain store with no passphrase has no key anywhere
        shutil.copytree(keys, ws / ".mind-mem-keys")
    if indexed:
        build(str(ws), incremental=False)
    return ws


def _neutralise(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sqlite_index
    from mind_mem.block_parser import parse_file
    from mind_mem.mcp.tools import recall as recall_tool
    from mind_mem.storage import corpus_files

    for module in (recall_tool, sqlite_index):  # the lexical leg of hybrid imports it from sqlite_index
        monkeypatch.setattr(module, "index_sealed_count", lambda workspace: 0)
    monkeypatch.setattr(corpus_files, "sealed_refusing_reader", parse_file)


def _run(ws: Path, backend: str, monkeypatch: pytest.MonkeyPatch) -> tuple[str, list[str]]:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import recall as recall_tool

    opened: list[str] = []
    real_open, real_connect = builtins.open, sqlite3.connect
    root = str(ws)

    def note(target: object) -> None:
        text = str(target).removeprefix("file:").split("?", 1)[0]
        if text.startswith(root):
            opened.append(text[len(root) :])

    def spy_open(file, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        note(file)
        return real_open(file, *args, **kwargs)

    def spy_connect(database, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        note(database)
        return real_connect(database, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(builtins, "open", spy_open)
        m.setattr(sqlite3, "connect", spy_connect)
        with use_workspace(root):
            envelope = json.loads(recall_tool.recall(PLAIN_TOKEN, limit=5, backend=backend, scoring_instant=INSTANT))
    reply = json.dumps({k: envelope.get(k) for k in ("results", "backend", "warnings")}, sort_keys=True)
    return reply.replace(root, "<ws>"), sorted(opened)


@pytest.mark.parametrize("store", ["encrypted", "markdown", "markdown-no-passphrase"])
@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "no-index"])
@pytest.mark.parametrize("backend", ["bm25", "hybrid"])
def test_a_workspace_with_no_sealed_file_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _one_key: Path, store: str, indexed: bool, backend: str
) -> None:
    _same_with_and_without_hooks(tmp_path, monkeypatch, _one_key, store, indexed, backend, build_index)


def test_a_slow_build_leaves_the_two_workspaces_alike(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _one_key: Path) -> None:
    """A build that takes 2.5 s more: the first workspace is not left inside the window of the second's build."""

    def slow(workspace: str, **kwargs):  # noqa: ANN003, ANN202
        out = build_index(workspace, **kwargs)
        time.sleep(2.5)  # past the window of 2 s: an encrypted build that derives its key takes 1 to 2 s
        return out

    _same_with_and_without_hooks(tmp_path, monkeypatch, _one_key, "encrypted", True, "bm25", slow)


def _same_with_and_without_hooks(tmp_path, monkeypatch, keys, store, indexed, backend, build) -> None:  # noqa: ANN001
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    if store == "markdown-no-passphrase":  # the plain store as most workspaces run it: no key anywhere
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
        store = "markdown"
    shipped = _made(tmp_path / "a", store, keys, indexed, build)
    plain = _made(tmp_path / "b", store, keys, indexed, build)
    _run(_made(tmp_path / "warm", store, keys, False), backend, monkeypatch)  # process-wide first-use reads land here
    reply, opened = _run(shipped, backend, monkeypatch)
    with monkeypatch.context() as m:
        _neutralise(m)
        base_reply, base_opened = _run(plain, backend, monkeypatch)
    assert '"results": []' not in reply  # positive control: the plain block is found
    assert reply == base_reply
    assert opened == base_opened
