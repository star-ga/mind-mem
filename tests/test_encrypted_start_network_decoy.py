# Copyright 2026 STARGA, Inc.
"""DECOY for the network doors: a tool or route argument that names a folder is a root of the door.

The workspace of the server (``MIND_MEM_WORKSPACE``) is a decoy that starts
well. The target, named only by the folder argument (``repo``, ``path``,
``vault_root``), has a damaged salt. The answer is the refusal body with the
cause ``salt_damaged`` and the target's base name; the call opens no file of
the target's set and changes no file under it. The REST and HTTP routes take no
folder argument today: a registry check keeps that true.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
import sys

import pytest
from _f6_entries import mcp_tools
from _f6_order import src_name
from _f6_sites import TOKEN, build
from _f6_sweep import copy, fill, no_leak, pinned, snapshot
from test_encrypted_start_entry_sweep import ENTRIES
from test_encrypted_start_refuses_doors import _as_admin

from mind_mem.mcp.infra.workspace import ROOT_PARAMS as DOOR_ROOT_PARAMS
from mind_mem.mcp.infra.workspace import SERVER_WORKSPACE_TOOLS

#: The argument names of a folder that a network door serves.
ROOT_PARAMS = ("repo", "path", "vault_root")
DECOY = sorted(e for e, spec in ENTRIES.items() if spec[0] == "mcp" and any(str(spec[2].get(p, "")).startswith("$WS") for p in ROOT_PARAMS))


#: The argument with which a tool of the both-roots list reads the server's workspace.
READS_SERVER: dict[str, dict] = {"mcp:vault_sync": {"include_links": True}}
_TOUCHED: dict = {"root": "", "names": set()}


def _touch(event: str, args: tuple) -> None:
    """Record each file or folder under the watched root that a call opens, lists or connects to (inert while the root is empty)."""
    if _TOUCHED["root"] and event in ("open", "os.listdir", "os.scandir", "sqlite3.connect") and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0]).removeprefix("file:").split("?")[0]
        _TOUCHED["names"].add(src_name(os.path.realpath(path), _TOUCHED["root"]))


sys.addaudithook(_touch)


def _call_with_server_workspace(
    entry: str, target: str, server_ws: str, staged: str, watch: str = "", options: dict | None = None
) -> tuple[str, dict]:
    """Call the MCP tool bound to *server_ws*, with its folder argument naming *target*; the pins watch *watch* (default *target*)."""
    import contextlib
    import io

    import mind_mem.mcp.infra.rate_limit as rate_limit

    _kind, name, kwargs = ENTRIES[entry]
    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    with pinned(watch or target) as seen, _as_admin(server_ws), contextlib.redirect_stdout(io.StringIO()):
        try:
            answer = str(mcp_tools()[name](**fill(kwargs, target, staged), **(options or {})))
        except Exception as exc:  # noqa: BLE001 - recorded, then judged
            answer = f"EXC {type(exc).__name__}: {exc}"
    return answer, seen


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-net-decoy")), "backend")


def test_the_decoy_list_is_the_registry_and_rest_and_http_take_no_folder_argument() -> None:
    assert {"mcp:vault_scan", "mcp:arch_history", "mcp:sign_model_tool"} <= set(DECOY)
    folder_args = [e for e, spec in ENTRIES.items() if spec[0] in ("rest", "http") and "$WS" in json.dumps(spec[2:])]
    assert folder_args == [], f"a REST or HTTP route takes a folder argument: add it to the decoy run: {folder_args}"


@pytest.mark.parametrize("entry", DECOY)
def test_a_folder_argument_is_a_root_a_good_decoy_workspace_does_not_hide_the_target(template, tmp_path, monkeypatch, entry) -> None:
    target = copy(template, "sealed", tmp_path, monkeypatch, "backend:damaged-salt")
    decoy = str(tmp_path / "decoy")
    shutil.copytree(template["ws"], decoy, symlinks=True)  # sealed under the good passphrase: it starts well
    monkeypatch.setenv("MIND_MEM_WORKSPACE", decoy)
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOW_ANY", "true")
    monkeypatch.chdir(decoy)
    before = snapshot(target)
    answer, seen = _call_with_server_workspace(entry, target, decoy, template["staged"])
    assert [f for p, f in seen["opens"] if p.startswith(os.path.realpath(target) + os.sep)] == [], answer[:300]
    assert snapshot(target) == before and no_leak(answer, target, TOKEN) is None
    body = json.loads(answer)
    assert body.get("cause") == "salt_damaged" and body.get("workspace") == os.path.basename(target), f"{entry} -> {answer[:300]}"


def test_each_tool_with_a_folder_argument_is_in_the_decoy_run() -> None:
    folder = {f"mcp:{n}" for n, fn in mcp_tools().items() if set(inspect.signature(fn).parameters) & DOOR_ROOT_PARAMS}
    assert folder == {e.split("#")[0] for e in DECOY} and SERVER_WORKSPACE_TOOLS == {e.split(":", 1)[1] for e in READS_SERVER}


@pytest.mark.parametrize("entry", DECOY)
def test_a_tool_serves_both_roots_only_when_its_body_reads_the_server_workspace(template, tmp_path, monkeypatch, entry) -> None:
    """Measured with two good workspaces: what the call touches of the server's, past its config and the keys that the door start reads."""
    from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path

    server = copy(template, "sealed", tmp_path, monkeypatch, None)
    target = str(tmp_path / "target")
    shutil.copytree(template["ws"], target, symlinks=True)
    KnowledgeGraph(default_db_path(server)).close()
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOW_ANY", "true")
    monkeypatch.chdir(server)
    _TOUCHED.update(root=os.path.realpath(server), names=set())
    try:
        answer, _seen = _call_with_server_workspace(entry, target, server, template["staged"], options=READS_SERVER.get(entry))
    finally:
        _TOUCHED["root"] = ""
    body = sorted(n for n in _TOUCHED["names"] if n and n != "mind-mem.json" and not n.startswith(".mind-mem-keys"))
    assert "mind-mem.json" in _TOUCHED["names"], "the hook saw no read of the server's config: the measure is vacuous"
    assert bool(body) is (entry.split(":", 1)[1] in SERVER_WORKSPACE_TOOLS), f"{entry}: {body} -> {answer[:300]}"


@pytest.mark.parametrize("entry", DECOY)
def test_a_damaged_server_workspace_does_not_refuse_a_call_that_names_a_good_folder(template, tmp_path, monkeypatch, entry) -> None:
    """The reverse decoy: the call names a good folder; the server's workspace (damaged salt) is a root only of a tool that reads it."""
    server = copy(template, "sealed", tmp_path, monkeypatch, "backend:damaged-salt")
    target = str(tmp_path / "target")
    shutil.copytree(template["ws"], target, symlinks=True)  # sealed under the good passphrase: it starts well
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOW_ANY", "true")
    monkeypatch.chdir(server)
    before = snapshot(server)
    answer, seen = _call_with_server_workspace(entry, target, server, template["staged"], watch=server)
    assert snapshot(server) == before and no_leak(answer, server, TOKEN) is None
    assert [f for p, f in seen["opens"] if p.startswith(os.path.realpath(server) + os.sep)] == [], answer[:300]
    if entry.split(":", 1)[1] in SERVER_WORKSPACE_TOOLS:
        body = json.loads(answer)
        assert body.get("cause") == "salt_damaged" and body.get("workspace") == os.path.basename(server), f"{entry} -> {answer[:300]}"
    else:
        assert "encrypted_store_refused" not in answer, f"{entry}: the server workspace refused a good folder: {answer[:300]}"


def test_the_door_reads_each_folder_argument_by_name_and_no_other_argument() -> None:
    """``root_arguments`` gives the value of each name of ``ROOT_PARAMS`` (by keyword or by position), and no other value."""
    import inspect

    from mind_mem.mcp.infra.workspace import root_arguments

    def tool(query: str, repo: str = "", path: str = "", vault_root: str = "", block_type: str = "") -> None: ...

    sig = inspect.signature(tool)
    named = {p: f"/{p}" for p in DOOR_ROOT_PARAMS}
    assert sorted(root_arguments(sig, (), {"query": "/q", "block_type": "/b", **named})) == sorted(named.values())
    assert root_arguments(sig, ("/q", "/r"), {"block_type": "/b"}) == ["/r"]
    assert root_arguments(None, (), {"query": "/q", "block_type": "/b", "vault_root": " "}) == []
