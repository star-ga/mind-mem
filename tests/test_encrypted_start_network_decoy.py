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

import json
import os
import shutil

import pytest
from _f6_entries import mcp_tools
from _f6_sites import TOKEN, build
from _f6_sweep import copy, fill, no_leak, pinned, snapshot
from test_encrypted_start_entry_sweep import ENTRIES
from test_encrypted_start_refuses_doors import _as_admin

#: The argument names of a folder that a network door serves.
ROOT_PARAMS = ("repo", "path", "vault_root")
DECOY = sorted(e for e, spec in ENTRIES.items() if spec[0] == "mcp" and any(str(spec[2].get(p, "")).startswith("$WS") for p in ROOT_PARAMS))


def _call_with_server_workspace(entry: str, target: str, server_ws: str, staged: str) -> tuple[str, dict]:
    """Call the MCP tool bound to *server_ws* (the decoy), with its folder argument naming *target*."""
    import contextlib
    import io

    import mind_mem.mcp.infra.rate_limit as rate_limit

    _kind, name, kwargs = ENTRIES[entry]
    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    with pinned(target) as seen, _as_admin(server_ws), contextlib.redirect_stdout(io.StringIO()):
        try:
            answer = str(mcp_tools()[name](**fill(kwargs, target, staged)))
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
