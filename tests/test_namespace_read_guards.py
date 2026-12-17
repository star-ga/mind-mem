# Copyright 2026 STARGA, Inc.
"""Each namespace guard of the read path, pinned on its own.

The read path checks the namespace ACL in layers: the ``get_block`` selector,
the namespace resolver, the shared source decision in ``read_authz``, the
indexed-hit filter, the resource post-filter and the read-scope refusal. A
sweep sees only the outermost layer that refuses, so a later layer can be
removed with no sweep going red. These tests call each layer directly, or
show that an earlier layer refuses before a later one runs, so every guard
has a test of its own. The workspace is the stdio reach workspace
(``tests/stdio_reach_fixture.py``).
"""

# ruff: noqa: F811
from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from stdio_reach_fixture import add_custom_namespace, classes_in
from test_read_surface_acl_enumeration import _call, _read_resource, _tools
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

from mind_mem.audit_context import bind_current_agent
from mind_mem.mcp.infra.workspace import use_workspace

BOB_DECISIONS = "agents/bob/decisions/DECISIONS.md"
SHARED_DECISIONS = "shared/decisions/DECISIONS.md"


@pytest.fixture
def uws(ws: Path) -> Path:
    add_custom_namespace(ws)
    return ws


def _grant_eve(ws: Path, *paths: str) -> None:
    acl_path = ws / "mind-mem-acl.json"
    acl = json.loads(acl_path.read_text(encoding="utf-8"))
    acl["agents"]["eve"]["read"] = [*acl["agents"]["eve"]["read"], *paths]
    acl_path.write_text(json.dumps(acl), encoding="utf-8")


def _symlink_lab_to_bob(ws: Path) -> None:
    shutil.rmtree(ws / "lab")
    os.symlink(ws / "agents" / "bob", ws / "lab", target_is_directory=True)


def _spy(monkeypatch: pytest.MonkeyPatch, name: str) -> list[tuple[Any, ...]]:
    from mind_mem.mcp.tools import memory_ops

    calls: list[tuple[Any, ...]] = []
    real: Callable[..., Any] = getattr(memory_ops, name)

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(memory_ops, name, spy)
    return calls


def _spy_resolver(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    return _spy(monkeypatch, "_resolve_block_for_read")


# --- get_block: the selector is decided before any source is read --------------------


def test_get_block_refuses_an_unreadable_selected_namespace_before_reading_it(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _spy_resolver(monkeypatch)
    fn = _tools()["get_block"]
    body = _call(fn, uws, "eve", block_id="D-LAB-ACT", namespace="lab")
    assert not classes_in(body.replace("D-LAB-ACT", "")), body[:300]
    assert calls == [], "the namespace eve cannot read was resolved before the ACL decided"
    # Positive control: eve's own namespace is resolved and served.
    assert "zqSHAREDACTIVEcanary" in _call(fn, uws, "eve", block_id="D-SHARED-ACT", namespace="shared")
    assert len(calls) == 1


def test_get_block_refuses_a_symlinked_namespace_before_reading_it(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fn = _tools()["get_block"]
    assert "zqLABACTIVEcanary" in _call(fn, uws, None, block_id="D-LAB-ACT", namespace="lab")  # positive control
    _symlink_lab_to_bob(uws)
    calls = _spy_resolver(monkeypatch)
    body = _call(fn, uws, None, block_id="D-BOB-ACT", namespace="lab")
    assert not classes_in(body.replace("D-BOB-ACT", "")), body[:300]
    assert calls == [], "a symlinked namespace was resolved"


# --- the namespace resolver ------------------------------------------------------------


def test_the_namespace_resolver_refuses_a_symlinked_namespace_before_reading_it(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools.memory_ops import _resolve_block_in_namespace

    reads = _spy(monkeypatch, "_read_direct_source")
    listed = _spy(monkeypatch, "discover_corpus_files")
    assert _resolve_block_in_namespace(str(uws), "D-LAB-ACT", "lab")[0] is not None and reads and listed, "positive control"
    _symlink_lab_to_bob(uws)
    reads.clear()
    listed.clear()
    block, _where = _resolve_block_in_namespace(str(uws), "D-BOB-ACT", "lab")
    assert block is None and reads == [] and listed == [], (block, reads, listed)


def test_the_namespace_resolver_never_lists_a_namespace_outside_the_workspace(
    uws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.mcp.tools.memory_ops import _resolve_block_in_namespace

    _w(tmp_path / "outside", "lab/decisions/DECISIONS.md", _blk("D-OUT-ACT", "zqOUTSIDEcanary"))
    os.symlink(tmp_path / "outside", uws / "team", target_is_directory=True)
    listed = _spy(monkeypatch, "discover_corpus_files")
    assert _resolve_block_in_namespace(str(uws), "D-LAB-ACT", "lab")[0] is not None and listed, "positive control"
    listed.clear()
    block, _where = _resolve_block_in_namespace(str(uws), "D-OUT-ACT", "team/lab")
    assert block is None and listed == [], (block, listed)


def test_the_store_resolver_drops_a_source_the_bound_caller_cannot_read(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools import memory_ops

    rows = [{"_id": "D-LAB-ACT", "_source_file": "lab/decisions/DECISIONS.md"}, {"_id": "T-LAB-ACT", "_source_file": "lab/tasks/TASKS.md"}]

    class _Store:
        def get_all(self, active_only: bool = True) -> list[dict[str, Any]]:
            return [dict(r) for r in rows]

    monkeypatch.setattr(memory_ops, "_is_markdown_backend", lambda _ws: False)
    monkeypatch.setattr(memory_ops, "get_block_store", lambda _ws: _Store())
    _grant_eve(uws, "lab/decisions")
    with use_workspace(str(uws)), bind_current_agent("eve"):
        granted, where = memory_ops._resolve_block_in_namespace(str(uws), "D-LAB-ACT", "lab")
        denied, _where = memory_ops._resolve_block_in_namespace(str(uws), "T-LAB-ACT", "lab")
    assert granted is not None and where == "store", "positive control: eve reads lab/decisions from the store"
    assert denied is None, denied


def test_the_namespace_resolver_drops_a_file_the_bound_caller_cannot_read(uws: Path) -> None:
    from mind_mem.mcp.tools.memory_ops import _resolve_block_in_namespace

    _w(uws, "lab/tasks/TASKS.md", _blk("T-LAB-ACT", "zqLABTASKcanary", "Task"))
    _grant_eve(uws, "lab/decisions")
    with use_workspace(str(uws)), bind_current_agent("eve"):
        granted, _w1 = _resolve_block_in_namespace(str(uws), "D-LAB-ACT", "lab")
        denied, _w2 = _resolve_block_in_namespace(str(uws), "T-LAB-ACT", "lab")
    assert granted is not None, "positive control: eve reads lab/decisions"
    assert denied is None, denied


# --- read_authz: the shared source decision --------------------------------------------


def test_readable_blocks_keeps_only_sources_a_bound_caller_may_read(uws: Path) -> None:
    from mind_mem.read_authz import readable_blocks

    blocks = [{"_id": "D-BOB-ACT", "_source_file": BOB_DECISIONS}, {"_id": "D-SHARED-ACT", "_source_file": SHARED_DECISIONS}]
    assert [b["_id"] for b in readable_blocks(str(uws), blocks, "eve")] == ["D-SHARED-ACT"]
    assert [b["_id"] for b in readable_blocks(str(uws), blocks, None)] == ["D-BOB-ACT", "D-SHARED-ACT"]


def test_source_readable_checks_the_real_path_for_a_bound_caller(uws: Path) -> None:
    from mind_mem.read_authz import source_readable

    link = uws / "shared" / "decisions" / "LINK.md"
    os.symlink(uws / BOB_DECISIONS, link)
    assert source_readable(str(uws), SHARED_DECISIONS, "eve")  # positive control
    assert not source_readable(str(uws), "shared/decisions/LINK.md", "eve"), "a shared path that resolves into agents/bob"


# --- the indexed-hit filter ------------------------------------------------------------


def test_indexed_hits_are_filtered_for_a_bound_caller_and_fail_closed_without_a_manager(uws: Path) -> None:
    from mind_mem._recall_core import _filter_indexed_hits_for_agent
    from mind_mem.namespaces import NamespaceManager

    hits = [{"_id": "D-BOB-ACT", "file": BOB_DECISIONS}, {"_id": "D-SHARED-ACT", "file": SHARED_DECISIONS}]
    manager = NamespaceManager(str(uws), agent_id="eve")
    assert [h["_id"] for h in _filter_indexed_hits_for_agent(str(uws), hits, agent_id="eve", namespace_manager=manager)] == ["D-SHARED-ACT"]
    assert _filter_indexed_hits_for_agent(str(uws), hits, agent_id="eve", namespace_manager=None) == []
    # unbound: the scan leg's reach -- the root corpus and a source-less hit, never shared/ or agents/
    root = [{"_id": "D-ROOT", "file": "decisions/DECISIONS.md"}, {"_id": "D-NOSOURCE"}]
    assert _filter_indexed_hits_for_agent(str(uws), hits + root, agent_id=None, namespace_manager=None) == root
    assert _filter_indexed_hits_for_agent(str(uws), root, agent_id=None, namespace_manager=None) is root


# --- the recall resource post-filter ---------------------------------------------------


def test_the_recall_resource_drops_an_engine_result_the_caller_cannot_read(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp import resources

    served = [
        {"_id": "D-BOB-ACT", "Statement": "zqBOBACTIVEcanary", "_source_file": BOB_DECISIONS},
        {"_id": "D-SHARED-ACT", "Statement": "zqSHAREDACTIVEcanary", "_source_file": SHARED_DECISIONS},
    ]
    monkeypatch.setattr(resources, "recall_engine", lambda *_a, **_k: [dict(b) for b in served])
    body = _read_resource(uws, "eve", "mind-mem://recall/frost")
    assert "zqSHAREDACTIVEcanary" in body, "positive control: the shared result is served"
    assert "zqBOB" not in body, body[:300]


# --- the read-scope refusal ------------------------------------------------------------


def test_read_scope_refuses_an_identity_that_cannot_be_resolved(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools._helpers import _read_scope_or_denied

    scope, refusal = _read_scope_or_denied(str(uws))
    assert scope is not None and refusal is None, "positive control: an unbound caller has a scope"

    def broken() -> None:
        raise RuntimeError("token provider unavailable")

    monkeypatch.setattr("mind_mem.mcp.infra.acl.get_access_token", broken)
    scope, refusal = _read_scope_or_denied(str(uws))
    assert scope is None and refusal is not None and "namespace access denied" in refusal
