# Copyright 2026 STARGA, Inc.
"""The entry sweep: every registered entry, called once on a failed encrypted start, opens no corpus file.

The entries come from their registries (see ``tests/_f6_entries.py``): each MCP
tool, each REST route, each HTTP transport route, each console script and each
``python -m`` module. Each one runs once on a copy of a sealed workspace with
the ``encrypted`` backend and a passphrase under 8 characters, and must open no
file under a corpus folder (subfolders too) and no ``.md`` file of the
workspace, and leave each such file's bytes, inode and mtime as they were. An
entry the sweep cannot call is skipped with its reason, never passed. The
positive control runs the same calls with the good passphrase and sees a corpus
open at a named reading entry of each kind.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

import pytest
from _f6_entries import (
    HTTP_ARG,
    MODULE_ARGV,
    NOT_CALLED,
    REST_BODY,
    console_scripts,
    main_modules,
    mcp_kwargs,
    mcp_tools,
    rest_routes,
    script_argv,
)
from _f6_sites import build, state, watched
from test_encrypted_start_refuses_doors import ADMIN, GOOD, SHORT, TARGET, _as_admin, _counting_opens

_TS = "20261201-000000"


@pytest.fixture(scope="module")
def sealed(tmp_path_factory) -> dict[str, str]:
    return build(str(tmp_path_factory.mktemp("f6-sweep")), "backend")


def _fill(value: Any, ws: str, staged: str) -> Any:
    if isinstance(value, str):
        return value.replace("$WS", ws).replace("$STAGED", staged).replace("$TS", _TS)
    if isinstance(value, dict):
        return {k: _fill(v, ws, staged) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, ws, staged) for v in value]
    return value


def _copy(sealed, tmp_path, monkeypatch, passphrase: str) -> str:
    ws = str(tmp_path / "ws")
    shutil.copytree(sealed["ws"], ws, symlinks=True)
    for name, value in (("MIND_MEM_SCOPE", "admin"), ("MIND_MEM_ADMIN_TOKEN", ADMIN), ("MIND_MEM_ENCRYPTION_PASSPHRASE", passphrase)):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    return ws


def _call_mcp(name: str, ws: str, staged: str) -> str:
    import mind_mem.mcp.infra.rate_limit as rate_limit

    tools = mcp_tools()
    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    kwargs = _fill(mcp_kwargs(name, tools[name]), ws, staged)
    with _as_admin(ws), contextlib.redirect_stdout(io.StringIO()):
        try:
            return str(tools[name](**kwargs))
        except Exception as exc:  # noqa: BLE001 - a raised refusal is an answer too
            return f"EXC {type(exc).__name__}: {exc}"


def _call_rest(entry: str, ws: str, staged: str) -> str:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    method, path = entry.split(" ", 1)
    url = re.sub(r"\{[^}]*\}", TARGET, path)
    body = _fill(REST_BODY.get(path, {}), ws, staged)
    with TestClient(create_app(ws), raise_server_exceptions=False) as client:
        response = client.request(method, url, json=body, headers={"Authorization": f"Bearer {ADMIN}"})
    return f"{response.status_code} {response.text[:200]}"


def _call_http(name: str, ws: str, staged: str) -> str:
    import inspect

    from mind_mem import http_transport

    route = next(r for r in http_transport.ROUTES if r.handler.__name__ == name)
    arg = {"workspace": None, "params": {}}.get(route.takes, HTTP_ARG.get(name, {}))
    args = (ws,) if arg is None else (ws, _fill(arg, ws, staged))
    kwargs = {"actor": "alice"} if "actor" in inspect.signature(route.handler).parameters else {}
    try:
        return str(route.handler(*args, **kwargs))
    except Exception as exc:  # noqa: BLE001
        return f"EXC {type(exc).__name__}: {exc}"


_CHILD = """
import importlib, json, os, runpy, sys
watch = set(json.load(open(os.environ.pop("F6_WATCH"), encoding="utf-8")))
out = os.environ.pop("F6_OPENS")
opens = []
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)) and os.path.realpath(os.fsdecode(args[0])) in watch:
        opens.append(os.fsdecode(args[0]))
sys.addaudithook(hook)
import atexit
atexit.register(lambda: open(out, "w", encoding="utf-8").write(json.dumps(opens)))
kind, target = sys.argv[1], sys.argv[2]
sys.argv = [target, *sys.argv[3:]]
if kind == "module":
    runpy.run_module(target, run_name="__main__", alter_sys=True)
else:
    module, func = target.split(":")
    sys.exit(getattr(importlib.import_module(module), func)())
"""


def _call_child(kind: str, target: str, argv: list[str], ws: str, tmp_path) -> tuple[int, list[str], str]:
    watch_file, opens_file = tmp_path / "watch.json", tmp_path / "opens.json"
    watch_file.write_text(json.dumps(sorted(watched(ws))), encoding="utf-8")
    env = dict(os.environ, F6_WATCH=str(watch_file), F6_OPENS=str(opens_file))
    proc = subprocess.run(  # noqa: S603 — this interpreter, a fixed script, a registered entry
        [sys.executable, "-c", _CHILD, kind, target, *argv],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        stdin=subprocess.DEVNULL,
    )
    opens = json.loads(opens_file.read_text(encoding="utf-8")) if opens_file.exists() else ["<child wrote no open record>"]
    return proc.returncode, opens, proc.stderr[-4000:]


def _entries() -> list[str]:
    from mind_mem import http_transport

    out = [f"mcp:{name}" for name in sorted(mcp_tools())]
    out += [f"rest:{method} {path}" for method, path in rest_routes()]
    out += [f"http:{route.handler.__name__}" for route in http_transport.ROUTES]
    out += [f"script:{name}" for name in sorted(console_scripts())]
    out += [f"module:{name}" for name in main_modules()]
    return out


ENTRIES = _entries()


def _run(entry: str, ws: str, staged: str, tmp_path) -> tuple[list[str], str]:
    kind, name = entry.split(":", 1)
    if kind in ("mcp", "rest", "http"):
        call = {"mcp": _call_mcp, "rest": _call_rest, "http": _call_http}[kind]
        with _counting_opens(watched(ws)) as opens:
            answer = call(name, ws, staged)
            return list(opens), answer
    if kind == "script":
        target = console_scripts()[name]
        rc, opens, err = _call_child("script", target, [a.replace("$WS", ws) for a in script_argv(target)], ws, tmp_path)
    else:
        rc, opens, err = _call_child("module", name, [a.replace("$WS", ws) for a in MODULE_ARGV[name]], ws, tmp_path)
    return opens, f"rc={rc} {err}"


@pytest.mark.parametrize("entry", ENTRIES)
def test_each_entry_opens_no_corpus_file_on_a_failed_start(sealed, tmp_path, monkeypatch, entry) -> None:
    if entry in NOT_CALLED:
        pytest.skip(f"not called: {NOT_CALLED[entry]}")
    ws = _copy(sealed, tmp_path, monkeypatch, SHORT)
    before = state(ws)
    opens, answer = _run(entry, ws, sealed["staged"], tmp_path)
    assert opens == [], f"{entry} opened corpus files on a failed start: {sorted(set(opens))[:5]} -> {answer[:300]}"
    assert state(ws) == before, f"{entry} changed a corpus file on a failed start -> {answer[:300]}"
    assert GOOD not in answer


def test_the_not_called_list_names_only_registered_entries() -> None:
    assert set(NOT_CALLED) <= set(ENTRIES)
    assert len(ENTRIES) > 150, "a registry looks truncated; the sweep would be vacuous"


_READERS = ["mcp:recall", "rest:POST /v1/recall", "http:_handle_query", "script:mind-mem-scan", "module:mind_mem.intel_scan"]


@pytest.mark.parametrize("entry", _READERS)
def test_control_with_the_good_passphrase_a_reading_entry_opens_the_corpus(sealed, tmp_path, monkeypatch, entry) -> None:
    ws = _copy(sealed, tmp_path, monkeypatch, GOOD)
    opens, answer = _run(entry, ws, sealed["staged"], tmp_path)
    assert opens, f"{entry} opened no corpus file with the good passphrase -> {answer[:300]}"
