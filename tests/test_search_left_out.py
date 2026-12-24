# Copyright 2026 STARGA, Inc.
"""A corpus file that cannot be read now: its rows are left out, and every door says how many files it could not read.

The rows of such a file cannot be checked, so none of them is served; an answer
that left them out says so in its ``degraded`` marker, an empty one too, so it
never reads as "nothing found". A local command also names the file; a remote
door (MCP, REST, gRPC) never does. An audit hook makes the open of
``decisions/DECISIONS.md`` fail, as a file with no right to read it does, also
for a process that runs as root.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from _search_exits import DECISIONS, OTHER, QUERY, SRC, make

from mind_mem import _recall_core, recall_vector, sqlite_index
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.recall_vector import VectorBackend, search_batch

SAID = "cannot be read now"
NAMED = f"not read now: {DECISIONS}"
_DENY: list[str] = []


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if _DENY and event == "open" and isinstance(args[0], str) and args[0].replace("\\", "/").endswith(tuple(_DENY)):
        raise PermissionError(13, "Permission denied", args[0])


sys.addaudithook(_hook)


@pytest.fixture
def unreadable() -> Iterator[Callable[[], None]]:
    """Call the fixture to make the open of the decisions file fail until the test ends."""
    yield lambda: _DENY.append(DECISIONS)
    _DENY.clear()


def _config(root: str) -> dict[str, Any]:
    return json.loads(Path(root, "mind-mem.json").read_text(encoding="utf-8"))["recall"]


def _carrier(rows: Any) -> str:
    return json.dumps({"rows": [r.get("_id") for r in rows], "degraded": getattr(rows, "degraded", None)})


def _command(main: Callable[[], Any], argv: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    capsys.readouterr()
    try:
        main()
    except SystemExit:
        pass
    out = capsys.readouterr()
    return out.out + "\n#stderr\n" + out.err


def _mcp(root: str, **_: Any) -> str:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    with use_workspace(root):
        return _recall_impl(QUERY)


def _rest(root: str, monkeypatch: pytest.MonkeyPatch, **_: Any) -> str:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    for name in ("MIND_MEM_API_KEY_DB", "MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", "1")
    app = rest.create_app(root, _local_anonymous_capability=rest._enforce_fail_closed("127.0.0.1", True))
    with TestClient(app, raise_server_exceptions=True) as client:
        return client.post("/v1/recall", json={"query": QUERY}).text


def _grpc(root: str, **_: Any) -> str:
    from mind_mem.api.grpc_server import RecallRequest, handle_recall
    from mind_mem.mcp.infra.workspace import use_workspace

    with use_workspace(root):
        return handle_recall(RecallRequest(query=QUERY)).payload


REMOTE = {"MCP": _mcp, "REST": _rest, "gRPC": _grpc}
PYTHON: dict[str, Callable[[str], Any]] = {
    "recall()": lambda root: _recall_core.recall(root, QUERY, limit=8),
    "query_index": lambda root: sqlite_index.query_index(root, QUERY),
    "VectorBackend.search": lambda root: VectorBackend(_config(root)).search(root, QUERY, 8),
    "search_batch": lambda root: search_batch(root, QUERY, limit=8, config=_config(root)),
    "HybridBackend.search": lambda root: HybridBackend(_config(root)).search(QUERY, root, limit=8),
}
COMMANDS: dict[str, Callable[[str], tuple[Callable[[], Any], list[str]]]] = {
    "mm recall": lambda root: (lambda: __import__("mind_mem.mm_cli", fromlist=["main"]).main(["recall", QUERY]), []),
    "mind-mem-recall": lambda root: (_recall_core.main, ["--query", QUERY, "--workspace", root, "--json"]),
    "recall_vector --query": lambda root: (recall_vector.main, ["--query", QUERY, "--workspace", root, "--json"]),
}
#: The doors that a form of index has.
FORMS = {
    "scan": ["recall()", "mm recall", "mind-mem-recall", *REMOTE],
    "sqlite": ["recall()", "query_index", "mm recall", "mind-mem-recall", *REMOTE],
    "local": [
        "recall()",
        "query_index",
        "VectorBackend.search",
        "search_batch",
        "mm recall",
        "mind-mem-recall",
        "recall_vector --query",
        *REMOTE,
    ],
    "hybrid": [*PYTHON, *COMMANDS, *REMOTE],
}
CELLS = [(form, door) for form, doors in FORMS.items() for door in doors]


@pytest.mark.parametrize(("form", "door"), CELLS, ids=[f"{f}-{d}" for f, d in CELLS])
def test_each_door_says_that_it_left_out_the_rows_of_a_file_it_could_not_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unreadable: Callable[[], None],
    form: str,
    door: str,
) -> None:
    root = make(tmp_path, monkeypatch, form)

    def ask() -> str:
        if door in REMOTE:
            return REMOTE[door](root, monkeypatch=monkeypatch)
        if door in PYTHON:
            return _carrier(PYTHON[door](root))
        return _command(*COMMANDS[door](root), capsys, monkeypatch)

    assert SRC in ask()  # control: served while the file can be read
    unreadable()
    answer = ask()
    assert SRC not in answer and SAID in answer, answer[:1500]
    if door in REMOTE:
        assert DECISIONS not in answer and "DECISIONS" not in answer, answer[:1500]  # a remote door never names the file
    if door in COMMANDS:
        assert NAMED in answer, answer[-1500:]


@pytest.mark.parametrize("door", list(REMOTE))
def test_an_answer_with_no_row_left_says_so_and_not_nothing_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unreadable: Callable[[], None], door: str
) -> None:
    root = make(tmp_path, monkeypatch, "hybrid")
    _DENY.append("tasks/TASKS.md")
    unreadable()
    answer = REMOTE[door](root, monkeypatch=monkeypatch)
    assert OTHER not in answer and "2 corpus files cannot be read now" in answer and "No matching blocks" not in answer, answer[:1500]
