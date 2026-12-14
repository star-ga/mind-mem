# Copyright 2026 STARGA, Inc.
"""``mind-mem-acl.json`` that exists but is invalid fails closed.

One loader (:mod:`mind_mem.acl_file`) answers ABSENT, VALID or INVALID for
both :class:`~mind_mem.namespaces.NamespaceManager` and
:func:`~mind_mem.read_authz.namespace_acl_configured`. For INVALID a bound
agent (the admin-token principal too) reads nothing, writes nothing and has
no namespace; the unbound caller keeps workspace-level access with no
exception; every workspace-level transport refuses reads and liveness still
answers. Every probe has a control under the valid ACL. The registry sweep
over the same states is ``tests/test_acl_invalid_sweep.py``.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import pytest
from acl_invalid_states import STATES, plant

from mind_mem import acl_file, read_authz
from mind_mem.init_workspace import init
from mind_mem.namespaces import DEFAULT_ACL, NamespaceManager, init_multi_agent_workspace

GRANT = {"namespaces": ["shared", "agents/eve"], "read": ["shared", "agents/eve", "decisions"], "write": ["agents/eve"]}
VALID = {"default_policy": "deny", "agents": {"eve": GRANT, "admin": GRANT}}
CANARY = "zqSHAREDINVALIDACLcanary"
ROOT_CANARY = "zqROOTINVALIDACLcanary"
NOTHING = {"namespaces": [], "write": [], "read": []}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "ws"
    init(str(root))
    block = f"[D-SHARED-ACT]\nType: Decision\nDate: 2026-01-01\nStatement: {CANARY} frost telemetry rollout\nStatus: active\n\n"
    (root / "shared" / "decisions").mkdir(parents=True, exist_ok=True)
    (root / "shared" / "decisions" / "DECISIONS.md").write_text(block, encoding="utf-8")
    with (root / "decisions" / "DECISIONS.md").open("a", encoding="utf-8") as handle:
        handle.write("\n" + block.replace("D-SHARED-ACT", "D-ROOT-ACT").replace(CANARY, ROOT_CANARY))
    (root / "mind-mem-acl.json").write_text(json.dumps(VALID), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_CONFIG", str(root / "mind-mem.json"))
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    return root


# --- the loader ----------------------------------------------------------------------


def test_control_valid_and_absent(ws: Path) -> None:
    assert acl_file.load_acl_file(str(ws)).state is acl_file.AclState.VALID
    assert acl_file.acl_state(str(ws)) == "valid"
    (ws / "mind-mem-acl.json").unlink()
    loaded = acl_file.load_acl_file(str(ws))
    assert loaded.state is acl_file.AclState.ABSENT and loaded.acl == DEFAULT_ACL
    assert read_authz.namespace_acl_configured(str(ws)) is False


@pytest.mark.parametrize("state", STATES)
def test_every_state_is_invalid_and_configured(ws: Path, state: str) -> None:
    plant(ws, state)
    loaded = acl_file.load_acl_file(str(ws))
    assert loaded.state is acl_file.AclState.INVALID and loaded.reason
    assert acl_file.acl_state(str(ws)) == "invalid"
    assert read_authz.namespace_acl_configured(str(ws)) is True


def test_absent_returns_a_fresh_copy_and_init_leaves_the_default_alone(tmp_path: Path) -> None:
    before = copy.deepcopy(DEFAULT_ACL)
    first = acl_file.load_acl_file(str(tmp_path)).acl
    first["agents"]["*"]["read"].append("agents")
    assert acl_file.load_acl_file(str(tmp_path)).acl == before
    init_multi_agent_workspace(str(tmp_path / "multi"), ["coder-1"])
    assert DEFAULT_ACL == before
    written = acl_file.load_acl_file(str(tmp_path / "multi"))
    assert written.state is acl_file.AclState.VALID and "coder-1" in written.acl["agents"]
    for broken in ("[", "[]"):  # one read failure, one validation failure
        (tmp_path / "multi" / "mind-mem-acl.json").write_text(broken, encoding="utf-8")
        acl_file.load_acl_file(str(tmp_path / "multi")).acl["agents"]["eve"] = {"read": ["shared"]}
        assert acl_file.load_acl_file(str(tmp_path / "multi")).acl == acl_file.DENY_ALL_ACL == {"default_policy": "deny", "agents": {}}


def test_a_workspace_that_cannot_be_searched_is_invalid_not_absent(ws: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root searches a mode 600 directory")
    ws.chmod(0o600)
    try:
        assert acl_file.load_acl_file(str(ws)).state is acl_file.AclState.INVALID
    finally:
        ws.chmod(0o700)


@pytest.mark.parametrize("state", ["directory", "dangling_link"])
def test_init_leaves_an_occupied_acl_path_alone(ws: Path, state: str) -> None:
    plant(ws, state)
    init_multi_agent_workspace(str(ws), ["coder-1"])
    assert not (ws / "no-such-acl-target.json").exists()
    assert acl_file.load_acl_file(str(ws)).state is acl_file.AclState.INVALID


def test_init_writes_the_acl_with_one_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import client_config_io

    replaced: list[str] = []
    real = client_config_io.os.replace
    monkeypatch.setattr(client_config_io.os, "replace", lambda src, dst: (replaced.append(str(dst)), real(src, dst))[1])
    init_multi_agent_workspace(str(tmp_path), ["coder-1"])
    assert replaced == [str(tmp_path / "mind-mem-acl.json")]


def test_an_invalid_file_logs_a_warning_with_its_reason(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import namespaces

    seen: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(namespaces._log, "warning", lambda event, **kw: seen.append((event, kw)))
    NamespaceManager(str(ws), agent_id="eve")
    assert seen == []  # control: a valid file logs nothing
    plant(ws, "agents_list")
    NamespaceManager(str(ws), agent_id="eve")
    assert seen == [("acl_invalid", {"reason": "agents is not an object"})]


# --- NamespaceManager: bound and unbound ---------------------------------------------


def _bound_view(ws: Path, agent: str) -> tuple[bool, bool, list[str], dict[str, Any]]:
    ns = NamespaceManager(str(ws), agent_id=agent)
    return (
        ns.can_read("shared/decisions/DECISIONS.md"),
        ns.can_write("agents/eve/decisions/DECISIONS.md"),
        ns.resolve_corpus_paths("decisions/DECISIONS.md"),
        ns._agent_policy,
    )


@pytest.mark.parametrize("agent", ["eve", "admin"])
def test_control_the_valid_grant_reads_and_writes(ws: Path, agent: str) -> None:
    can_read, can_write, paths, _policy = _bound_view(ws, agent)
    assert can_read and can_write and len(paths) == 1


@pytest.mark.parametrize("agent", ["eve", "admin"])
@pytest.mark.parametrize("state", STATES)
def test_a_bound_agent_gets_nothing(ws: Path, state: str, agent: str) -> None:
    plant(ws, state)
    assert _bound_view(ws, agent) == (False, False, [], NOTHING)


@pytest.mark.parametrize("state", STATES)
def test_the_unbound_caller_is_unchanged_and_never_raises(ws: Path, state: str) -> None:
    valid = NamespaceManager(str(ws))
    plant(ws, state)
    ns = NamespaceManager(str(ws))
    assert ns._agent_policy == valid._agent_policy
    assert ns.can_read("shared/decisions/DECISIONS.md") and ns.can_write("agents/eve/x.md")
    assert ns.resolve_corpus_paths("decisions/DECISIONS.md") == valid.resolve_corpus_paths("decisions/DECISIONS.md")


# --- transports -----------------------------------------------------------------------

STATE_SAMPLE = ("truncated", "agents_list", "read_string", "default_policy_Deny", "dangling_link", "directory")


@pytest.mark.parametrize("state", STATE_SAMPLE)
def test_stdlib_http_and_grpc_reads_stay_refused(ws: Path, state: str) -> None:
    from mind_mem import http_transport as ht
    from mind_mem.api import grpc_server as g
    from mind_mem.mcp.infra.workspace import use_workspace

    plant(ws, state)
    status, payload = ht._handle_query(str(ws), {"query": "frost telemetry rollout", "limit": 10})
    assert status == 403 and CANARY not in json.dumps(payload)
    with use_workspace(str(ws)), pytest.raises(PermissionError):
        g.handle_recall(g.RecallRequest(query="frost telemetry rollout"))


def test_stdlib_http_liveness_still_answers(ws: Path) -> None:
    from test_read_surface_acl import _http, _serve_http

    plant(ws, "truncated")
    port, stop = _serve_http(ws)
    try:
        assert _http(port, "GET", "/status")[0] == 200
        assert _http(port, "POST", "/query", {"query": "frost telemetry rollout", "limit": 5})[0] == 403
    finally:
        stop()
