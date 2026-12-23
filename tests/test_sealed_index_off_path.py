"""A workspace with no sealed file: the same recall bytes, and no additional file read.

Each case runs the recall door twice on identical workspaces: once as shipped,
and once with every sealed-file hook neutralised (the count reads 0 without
opening anything, and the non-encrypted reader is plain ``parse_file``). The
replies must match byte for byte, and each file must be opened as many times.
"""

from __future__ import annotations

import builtins
import json
import sqlite3
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_TOKEN, make_workspace

from mind_mem.sqlite_index import build_index

INSTANT = "2026-06-02"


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: str, indexed: bool, backend: str
) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    if store == "markdown-no-passphrase":  # the plain store as most workspaces run it: no key anywhere
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
        store = "markdown"
    shipped = make_workspace(tmp_path / "a", backend=store)
    plain = make_workspace(tmp_path / "b", backend=store)
    if indexed:
        build_index(str(shipped), incremental=False)
        build_index(str(plain), incremental=False)
    _run(make_workspace(tmp_path / "warm", backend=store), backend, monkeypatch)  # process-wide first-use reads land here
    reply, opened = _run(shipped, backend, monkeypatch)
    with monkeypatch.context() as m:
        _neutralise(m)
        base_reply, base_opened = _run(plain, backend, monkeypatch)
    assert '"results": []' not in reply  # positive control: the plain block is found
    assert reply == base_reply
    assert opened == base_opened
