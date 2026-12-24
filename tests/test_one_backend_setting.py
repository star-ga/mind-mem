# Copyright 2026 STARGA, Inc.
"""``recall.backend`` gives the same legs at every door: Python ``recall()``, ``mm recall``, the recall command, MCP, REST, gRPC.

``hybrid`` runs BM25 and vector, ``vector`` runs vector only, and every other
value (and none) runs BM25 only. The serving doors ran the hybrid search for
every value; ``recall()`` and the commands ran the BM25 scan alone for
``hybrid`` and said so only in a log line.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import pytest
from _search_exits import QUERY, make

from mind_mem import _recall_core, sqlite_index
from mind_mem.recall_vector import VectorBackend

#: The legs each value of the setting names.
VALUES = [None, "scan", "bm25", "tfidf", "sqlite", "vector", "hybrid", "hybird"]
ENABLED = [True, False, None]  # ``recall.vector_enabled``: true, false, or not set
BOTH, WORD = {"bm25", "vector"}, {"bm25"}


def legs_of(value: str | None, enabled: bool | None) -> set[str]:
    """The table: ``vector`` alone; both legs when vector recall is on, and for ``hybrid`` also when it is not set."""
    if value == "vector":
        return {"vector"}
    return BOTH if enabled is True or (value == "hybrid" and enabled is None) else WORD


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None, enabled: bool | None = True) -> str:
    """A workspace with a full-text and a vector index, ``recall.backend`` set to *value*, ``vector_enabled`` to *enabled*."""
    root = make(tmp_path, monkeypatch, "hybrid")
    path = Path(root, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    for key, given in (("backend", value), ("vector_enabled", enabled)):
        config["recall"].pop(key, None)
        if given is not None:
            config["recall"][key] = given
    path.write_text(json.dumps(config), encoding="utf-8")
    return root


def _legs(monkeypatch: pytest.MonkeyPatch, call: Callable[[], Any]) -> set[str]:
    """The legs that *call* runs: ``bm25`` (the scan or the full-text index) and ``vector``."""
    from mind_mem.mcp.tools import recall as mcp_recall

    ran: set[str] = set()

    def spy(obj: Any, name: str, leg: str) -> None:
        real = getattr(obj, name)
        monkeypatch.setattr(obj, name, lambda *a, **k: (ran.add(leg), real(*a, **k))[1])

    spy(sqlite_index, "query_index", "bm25")
    spy(mcp_recall, "fts_query", "bm25")
    spy(_recall_core, "bm25f_score_terms", "bm25")
    spy(VectorBackend, "search", "vector")
    call()
    return ran


def _python(root: str) -> None:
    from mind_mem.recall import recall

    assert list(recall(root, QUERY, limit=5))


def _mm(root: str) -> None:
    from mind_mem import mm_cli

    assert mm_cli.main(["recall", QUERY]) == 0


def _command(root: str) -> None:
    sys.argv = ["mind-mem-recall", "--query", QUERY, "--workspace", root, "--json"]
    _recall_core.main()


def _mcp(root: str) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    with use_workspace(root):
        assert json.loads(_recall_impl(QUERY))["results"]


def _rest(root: str) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    app = rest.create_app(root, _local_anonymous_capability=rest._enforce_fail_closed("127.0.0.1", True))
    with TestClient(app, raise_server_exceptions=True) as client:
        got = client.post("/v1/recall", json={"query": QUERY})
    assert got.status_code == 200 and got.json()["results"], got.text


def _grpc(root: str) -> None:
    from mind_mem.api.grpc_server import RecallRequest, handle_recall
    from mind_mem.mcp.infra.workspace import use_workspace

    with use_workspace(root):
        assert json.loads(handle_recall(RecallRequest(query=QUERY)).payload)["results"]


DOORS = {"python": _python, "mm recall": _mm, "recall command": _command, "mcp": _mcp, "rest": _rest, "grpc": _grpc}


def _open_doors(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MIND_MEM_API_KEY_DB", "MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", "1")
    monkeypatch.setattr(sys, "argv", list(sys.argv))


@pytest.mark.parametrize("door", list(DOORS))
@pytest.mark.parametrize("enabled", ENABLED, ids=[f"vector_enabled={e}" for e in ENABLED])
@pytest.mark.parametrize("value", VALUES, ids=[str(v) for v in VALUES])
def test_the_setting_gives_the_same_legs_at_every_door(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str | None,
    enabled: bool | None,
    door: str,
) -> None:
    _open_doors(monkeypatch)
    root = _workspace(tmp_path, monkeypatch, value, enabled)
    ran = _legs(monkeypatch, lambda: DOORS[door](root))
    capsys.readouterr()
    assert ran == legs_of(value, enabled), f"recall.backend={value!r}, vector_enabled={enabled!r} at {door}: {sorted(ran)}"


def test_the_hybrid_search_s_own_bm25_leg_runs_the_scan_and_not_the_hybrid_search_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a full-text index the BM25 leg of the hybrid search calls ``recall()``: that call runs the scan."""
    from mind_mem.hybrid_recall import HybridBackend
    from mind_mem.recall import recall

    root = _workspace(tmp_path, monkeypatch, "hybrid")
    for name in ("recall.db", "recall.db-wal", "recall.db-shm"):
        Path(root, ".mind-mem-index", name).unlink(missing_ok=True)
    calls: list[int] = []
    real = HybridBackend.search

    def counted(self: HybridBackend, *a: Any, **k: Any) -> Any:
        calls.append(1)
        return [] if len(calls) > 1 else real(self, *a, **k)  # a second hybrid search is counted, not run again

    monkeypatch.setattr(HybridBackend, "search", counted)
    assert list(recall(root, QUERY, limit=5))
    assert calls == [1]  # one hybrid search; its BM25 leg was the scan


def test_recall_with_the_hybrid_setting_applies_the_validity_gate_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The hybrid search runs the validity gate itself; ``recall()`` adds no second pass over its rows."""
    import mind_mem.validity_gate as validity_gate
    from mind_mem.recall import recall

    root = _workspace(tmp_path, monkeypatch, "hybrid")
    calls: list[int] = []
    real = validity_gate.apply_validity_gate

    def counted(*a: Any, **k: Any) -> Any:
        calls.append(1)
        return real(*a, **k)

    for module in [m for name, m in sys.modules.items() if name.startswith("mind_mem") and m is not None]:
        if getattr(module, "apply_validity_gate", None) is real:
            monkeypatch.setattr(module, "apply_validity_gate", counted)
    assert list(recall(root, QUERY, limit=5))
    assert calls == [1]


def test_hybrid_with_vector_recall_off_runs_bm25_once_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The hybrid search runs with its vector leg off; no second BM25 search follows, and the answer names ``bm25``."""
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    root = _workspace(tmp_path, monkeypatch, "hybrid", False)
    with use_workspace(root):
        answer = json.loads(_recall_impl(QUERY))
    assert answer["results"] and answer["backend"] == "bm25", answer.get("backend")
