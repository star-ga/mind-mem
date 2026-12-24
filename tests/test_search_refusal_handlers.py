# Copyright 2026 STARGA, Inc.
"""A store that refuses in a step of the search is the answer of the search, never a smaller one.

Each step that reads the store has a broad handler for its own errors (a
release lookup, the live statuses, the leg of the configured backend). A refusal of the store passes each of them: the search raises it, and
it never becomes an empty release set, an old status or a scan in its place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _search_exits import QUERY, _config, make

from mind_mem import _recall_core, hybrid_recall, sqlite_index
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.recall_vector import VectorBackend
from mind_mem.storage.refusal import StoreRefused
from mind_mem.store_unavailable import refused


def _refuse(*_a: Any, **_k: Any) -> Any:
    raise refused("ws")


#: (where the step is read, the name it is read by, the backend of the workspace, the search that meets it)
STEPS: list[tuple[Any, str, str, str]] = [
    (_recall_core, "live_statuses", "sqlite", "recall()"),
    (VectorBackend, "search", "local", "recall()"),
]


def _search(door: str, root: str) -> Any:
    if door == "HybridBackend.search":
        return HybridBackend.from_config({"recall": _config(root)}).search(QUERY, root, limit=10)
    if door == "query_index":
        return sqlite_index.query_index(root, QUERY, limit=10)
    return _recall_core.recall(root, QUERY, limit=10)


@pytest.mark.parametrize(("where", "name", "backend", "door"), STEPS, ids=[f"{s[1]}@{s[3]}" for s in STEPS])
def test_a_refusal_in_a_step_is_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: Any, name: str, backend: str, door: str
) -> None:
    root = make(tmp_path, monkeypatch, backend)
    if not hasattr(where, name):
        pytest.fail(f"{name} is not read there")
    monkeypatch.setattr(where, name, _refuse)
    with pytest.raises(StoreRefused):
        _search(door, root)


HELD = [{"_id": "D-20260101-009", "status": "quarantined"}]  # a row bound to no file: the plain id path


@pytest.mark.parametrize("step", ["core admission", "hybrid admission", "index admission"])
def test_a_refusal_of_the_release_lookup_is_the_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    """A held-back hit asks for the releases; a store that refuses then is no empty release set."""
    root = make(tmp_path, monkeypatch, "hybrid")
    where = {"core admission": _recall_core, "hybrid admission": hybrid_recall, "index admission": sqlite_index}[step]
    monkeypatch.setattr(where, "workspace_release_ids", _refuse)
    with pytest.raises(StoreRefused):
        if step == "core admission":
            _recall_core._withhold_inadmissible([dict(h) for h in HELD], root, status_key="status")
        elif step == "hybrid admission":
            HybridBackend.from_config({"recall": _config(root)})._admit(
                [dict(h) for h in HELD], root, leg=hybrid_recall.Leg.BM25, overrides={}
            )
        else:
            sqlite_index._release_set(root)


def test_a_refusal_in_a_prefetch_signal_is_the_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A signal whose recall meets a refusing store is no empty list among the others: the prefetch raises it."""
    root = make(tmp_path, monkeypatch, "sqlite")
    monkeypatch.setattr(_recall_core, "recall", _refuse)
    with pytest.raises(StoreRefused):
        _recall_core.prefetch_context(root, [QUERY, "plan"], limit=3)


def test_the_vector_command_names_the_refusal_and_no_error_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    from mind_mem import recall_vector

    root = make(tmp_path, monkeypatch, "local")
    monkeypatch.setattr(VectorBackend, "search", _refuse)
    monkeypatch.setattr(sys, "argv", ["recall_vector", "--query", QUERY, "--workspace", root])
    with pytest.raises(SystemExit) as end:
        recall_vector.main()
    said = capsys.readouterr().err + str(end.value.code)
    assert end.value.code not in (0, None) and "store_unavailable" in said, said


def test_the_mcp_prefetch_answers_with_the_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from mind_mem.mcp.infra import rate_limit
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import prefetch

    root = make(tmp_path, monkeypatch, "sqlite")
    monkeypatch.setattr(_recall_core, "recall", _refuse)
    rate_limit._rate_limiters.clear()
    with use_workspace(root):
        answer = json.loads(prefetch(QUERY))
    assert "store_unavailable" in json.dumps(answer) and answer.get("error") != "Prefetch failed", answer


def test_a_refusal_in_a_signal_alone_is_the_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no category to pull in, only the recall of a signal meets the refusal: the prefetch still raises it."""
    from mind_mem.category_distiller import CategoryDistiller

    root = make(tmp_path, monkeypatch, "sqlite")
    monkeypatch.setattr(CategoryDistiller, "get_categories_for_query", lambda self, query: [])
    monkeypatch.setattr(_recall_core, "recall", _refuse)
    with pytest.raises(StoreRefused):
        _recall_core.prefetch_context(root, [QUERY, "plan"], limit=3)
