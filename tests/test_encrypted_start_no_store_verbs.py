# Copyright 2026 STARGA, Inc.
"""Each ``mm`` verb that does not start the store at its door has a reason, and a run on a failed start proves it.

A verb of ``mm_cli._NO_STORE_VERBS`` is in one of two groups. The first group is
on the list of answers without the store, and the entry sweep runs it. The second
group is in ``_f6_entries.SUB_NOT_CALLED``. This file runs that group: a server
stays up and refuses each request that needs the store, and every other verb
opens no corpus file and changes no file of the workspace. These runs have an
empty home folder and no network.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest
from _f6_entries import PROGRAMS, SUB_NOT_CALLED, parser_of, subcommands
from _f6_lists import ANSWERS_WITHOUT_STORE
from _f6_sites import build
from _f6_sweep import call_child, copy, everything, snapshot
from test_encrypted_start_entry_sweep import ENTRIES, PINNED_AUDIT
from test_encrypted_start_refuses_doors import ADMIN

from mind_mem.hook_installer import AGENT_REGISTRY
from mind_mem.http_transport import AUTH_HEADER
from mind_mem.mm_cli import _NO_STORE_VERBS

CASE = "backend:short-passphrase"
#: server verb -> (its liveness route, its query route).
SERVERS = {"mm serve": ("/v1/health", "/v1/recall"), "mm http-serve": ("/status", "/query")}
#: Every other row of ``SUB_NOT_CALLED`` -> the argv of its run here.
RUNS: dict[str, list[str]] = {
    "mm uninstall-all": ["uninstall-all"],
    "mm install-model": ["install-model", "--dry-run"],
    "mm self-update": ["self-update", "--check"],
}
#: Verbs that the door leaves alone and that start the store themselves before they write: the sweep of the refusals runs them.
OWN_START = {"mm trust", "mm seal"}
_DEAD_PROXY = "http://127.0.0.1:1"


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-no-store")), "backend")


@pytest.fixture
def failed(template, tmp_path, monkeypatch) -> str:
    """A workspace whose store does not start, with an empty home folder and no way to the network."""
    ws = copy(template, "sealed", tmp_path, monkeypatch, CASE)
    home = tmp_path / "home"
    home.mkdir()
    for name in ("HOME", "USERPROFILE", "APPDATA", "MIND_MEM_STATE_DIR"):
        monkeypatch.setenv(name, str(home))
    for spec in AGENT_REGISTRY.values():  # a variable that moves the config of a client out of the home folder
        for name in spec.mcp_env_override[:1]:
            monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(name, _DEAD_PROXY)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    return ws


def _leaves() -> dict[str, list[str]]:
    """Each no-store verb -> its leaf commands, from the parser object."""
    subs = [path for path, _sub in subcommands("mm", parser_of(PROGRAMS["mm"][2]))]
    parents = {path.rsplit(" ", 1)[0] for path in subs}
    return {v: [p for p in subs if p not in parents and p.split(" ")[1] == v] for v in _NO_STORE_VERBS}


def test_each_no_store_verb_is_swept_or_has_a_run_here() -> None:
    swept = {key[len("sub:") :] for key in ANSWERS_WITHOUT_STORE if key.startswith("sub:mm ")}
    assert PINNED_AUDIT in ENTRIES
    swept.add(PINNED_AUDIT.removeprefix("sub:"))  # the sweep requires a successful audit with zero starts
    assert set(SUB_NOT_CALLED) == {*SERVERS, *RUNS}, "a row with no run here"
    leaves = _leaves()
    assert all(leaves.values()), f"a verb that the parser does not have: {[v for v, found in leaves.items() if not found]}"
    assert {f"sub:{verb}" for verb in OWN_START} <= set(ENTRIES), "a verb that the sweep does not run"
    assert [p for found in leaves.values() for p in found if p not in swept and p not in SUB_NOT_CALLED and p not in OWN_START] == []


def test_no_client_config_that_uninstall_all_edits_is_in_the_workspace() -> None:
    assert [name for name, spec in AGENT_REGISTRY.items() if "{ws}" in str(spec.mcp_path_tmpl)] == []


def test_audit_pinned_checks_the_selected_config_without_a_store(failed, tmp_path, monkeypatch) -> None:
    from test_mm_cli_audit_pinned_tilde import _clean_checkpoint

    monkeypatch.delenv("MIND_MEM_WORKSPACE")
    config = tmp_path / "pins.json"
    _clean_checkpoint(tmp_path / "checkpoint")
    config.write_text(json.dumps({"audit_pinned_models": ["checkpoint"]}), encoding="utf-8")
    before = snapshot(failed)
    args = ["audit-pinned", "--config", str(config), "--fail-on-missing", "--json"]
    answer, seen = call_child("script", "mind_mem.mm_cli:main", args, failed, tmp_path, watch=everything(failed))
    response = json.loads(answer)
    assert response["rc"] == 0, answer
    [finding] = json.loads(response["out"])["findings"]
    assert finding["path"] == "checkpoint" and finding["audit_passed"] is True
    assert seen["built"] == seen["readers"] == [] and seen["kdf"] == 0
    assert not any(event[0] == "start" for event in seen["events"])
    assert {path for path, _frame in seen["opens"]} <= {os.path.realpath(os.path.join(failed, "mind-mem.json"))}
    assert snapshot(failed) == before


@pytest.mark.parametrize("row", RUNS)
def test_a_verb_that_takes_no_store_reads_no_corpus_file_and_changes_nothing(failed, tmp_path, row) -> None:
    before = snapshot(failed)
    config = os.path.realpath(os.path.join(failed, "mind-mem.json"))  # every mm run reads its auto_update section
    answer, seen = call_child("script", "mind_mem.mm_cli:main", RUNS[row], failed, tmp_path, watch=everything(failed))
    assert {path for path, _frame in seen["opens"]} <= {config}, answer[:400]
    assert snapshot(failed) == before and seen["built"] == [], answer[:400]
    assert [root for kind, root, _frame in seen["events"] if kind == "start"] == [], answer[:400]
    assert "Traceback" not in answer and "<no record>" not in str(seen["opens"]), answer[:600]


def _get(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Authorization": f"Bearer {ADMIN}", AUTH_HEADER: ADMIN, "Content-Type": "application/json"}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, data=data, headers=headers), timeout=20) as answer:  # noqa: S310 - loopback
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as refused:
        return refused.code, json.loads(refused.read())


@contextlib.contextmanager
def _served(verb: str, ws: str, live: str) -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    argv = [sys.executable, "-P", "-m", "mind_mem.mm_cli", verb, "--port", str(port)]
    proc = subprocess.Popen(argv, cwd=ws, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 45
        while True:
            assert proc.poll() is None, f"mm {verb} ended with {proc.returncode}"
            with contextlib.suppress(urllib.error.URLError, ConnectionError):
                _get(url + live)
                break
            assert time.monotonic() < deadline, f"mm {verb} did not answer"
            time.sleep(0.1)
        yield url
    finally:
        proc.kill()
        proc.wait(timeout=20)


@pytest.mark.parametrize("row", SERVERS)
def test_a_server_stays_up_and_refuses_each_request_that_needs_the_store(failed, row) -> None:
    pytest.importorskip("uvicorn")
    live, query = SERVERS[row]
    before = snapshot(failed)
    with _served(row.split(" ")[1], failed, live) as url:
        status, body = _get(url + query, {"query": "alpha service plan"})
        assert (status, body.get("code"), body.get("cause")) == (500, "encrypted_store_refused", "passphrase_too_short"), body
        assert _get(url + live)[0] in (200, 500), "the server stopped after a refusal"
    assert snapshot(failed) == before
