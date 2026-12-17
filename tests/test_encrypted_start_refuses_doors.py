# Copyright 2026 STARGA, Inc.
"""Each door refuses a failed encrypted start and touches no corpus file.

A sealed workspace on the ``encrypted`` backend, one applied proposal (its
receipt is the rollback target) and one staged proposal. Four start causes:
a passphrase under 8 characters, a damaged salt file, a key directory that
cannot be created, and the backend with no passphrase. Each cause must give
:class:`BlockStoreError` through a real entry of every door (MCP, REST, CLI,
the apply engine, the rollback path), with 0 opens of a corpus file and each
corpus file's bytes, inode and modification time unchanged.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from unittest.mock import patch

import pytest
from test_apply_rollback_rows import _apply, _propose_mode, _seed, _stage

from mind_mem import apply_engine
from mind_mem.block_store import BlockStoreError
from mind_mem.corpus_registry import CORPUS_DIRS, discover_corpus_files
from mind_mem.init_workspace import init

GOOD = "a-passphrase-long-enough-for-the-kdf"
SHORT = "short1"
ADMIN = "f6-admin-token-for-local-tests"
TARGET, OTHER = "D-20261201-001", "D-20261201-002"
REASON = "operator rollback in a test"

_OPENS: list[str] = []
_WATCH: set[str] = set()


def _audit(event: str, args: tuple) -> None:
    if event == "open" and _WATCH and isinstance(args[0], (str, bytes)):
        path = os.path.realpath(os.fsdecode(args[0]))
        if path in _WATCH:
            _OPENS.append(path)


sys.addaudithook(_audit)  # inert while _WATCH is empty


@contextlib.contextmanager
def _counting_opens(paths: set[str]) -> Iterator[list[str]]:
    _OPENS.clear()
    _WATCH.update(paths)
    try:
        yield _OPENS
    finally:
        _WATCH.clear()


def _corpus(ws: str) -> set[str]:
    out = set()
    for sub in CORPUS_DIRS:
        folder = os.path.join(ws, sub)
        for name in os.listdir(folder) if os.path.isdir(folder) else ():
            path = os.path.join(folder, name)
            if name.endswith(".md") and os.path.isfile(path):
                out.add(os.path.realpath(path))
    return out


def _state(ws: str) -> dict[str, tuple[bytes, int, int]]:
    state = {}
    for path in sorted(_corpus(ws)):
        st = os.stat(path)
        with open(path, "rb") as fh:
            state[path] = (fh.read(), st.st_ino, st.st_mtime_ns)
    return state


def _clear_window(ws: str) -> None:
    path = os.path.join(ws, "memory", "intel-state.json")
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    data["last_apply_ts"] = "2020-01-01T00:00:00Z"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Iterator[dict[str, str]]:
    """A sealed workspace with a rollback receipt and a staged proposal, built once."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
        mp.setenv("MIND_MEM_SCOPE", "admin")
        ws = str(tmp_path_factory.mktemp("f6") / "ws")
        os.makedirs(ws)
        init(ws, backend="encrypted")
        _propose_mode(ws)
        _seed(ws, [(TARGET, "The alpha service uses plan 1."), (OTHER, "The bravo service uses plan 2.")])
        applied, _ = _stage(ws, TARGET, "alpha")
        ok, message = _apply(ws, applied)  # the corpus is plain until it is sealed below
        assert ok, message
        _clear_window(ws)
        staged, _ = _stage(ws, OTHER, "bravo")
        from mind_mem.encryption import EncryptionManager

        em = EncryptionManager(ws, GOOD)
        for _label, rel in discover_corpus_files(ws):
            path = os.path.join(ws, rel)
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                em.encrypt_file(path)
        assert em.is_encrypted(os.path.join(ws, "decisions", "DECISIONS.md"))
        ts = os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].strip()))
        yield {"ws": ws, "ts": ts, "staged": staged}


@pytest.fixture
def sealed(template, tmp_path, monkeypatch) -> dict[str, str]:
    ws = str(tmp_path / "ws")
    shutil.copytree(template["ws"], ws, symlinks=True)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    return {**template, "ws": ws}


def _short(ws: str, mp: pytest.MonkeyPatch) -> str:
    mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", SHORT)
    return "at least 8 characters"


def _damaged_salt(ws: str, mp: pytest.MonkeyPatch) -> str:
    with open(os.path.join(ws, ".mind-mem-keys", "salt"), "wb") as fh:
        fh.write(b"torn")
    return "salt file"


def _key_dir_unwritable(ws: str, mp: pytest.MonkeyPatch) -> str:
    keys = os.path.join(ws, ".mind-mem-keys")
    os.rename(keys, keys + ".kept")
    with open(keys, "wb"):  # a file in its place: the key directory cannot be created or written
        pass
    return ".mind-mem-keys"


def _no_passphrase(ws: str, mp: pytest.MonkeyPatch) -> str:
    mp.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    return "MIND_MEM_ENCRYPTION_PASSPHRASE"


CAUSES: dict[str, Callable[[str, pytest.MonkeyPatch], str]] = {
    "short-passphrase": _short,
    "damaged-salt": _damaged_salt,
    "key-dir-unwritable": _key_dir_unwritable,
    "no-passphrase": _no_passphrase,
}


def _as_admin(ws: str):
    from fastmcp.server.auth import AccessToken

    from mind_mem.mcp.infra.workspace import use_workspace

    token = AccessToken(token="fixture", client_id="fixture", scopes=["admin"], claims={"sub": "reviewer"})
    stack = contextlib.ExitStack()
    stack.enter_context(patch("mind_mem.mcp.infra.acl.get_access_token", return_value=token))
    stack.enter_context(use_workspace(ws))
    return stack


def _door_mcp(env: dict[str, str]) -> None:
    from mind_mem.mcp.tools.governance import approve_apply

    with _as_admin(env["ws"]):
        approve_apply(proposal_id=env["staged"], dry_run=False)


def _door_rest(env: dict[str, str]) -> None:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    with TestClient(create_app(env["ws"])) as client:
        client.post("/v1/rollback_proposal", json={"receipt_ts": env["ts"], "reason": REASON}, headers={"Authorization": f"Bearer {ADMIN}"})


def _door_apply(env: dict[str, str]) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        apply_engine.apply_proposal(env["ws"], env["staged"])


def _door_rollback(env: dict[str, str]) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        apply_engine.rollback(env["ws"], env["ts"], reason=REASON)


def _door_rollback_window(env: dict[str, str]) -> None:
    from mind_mem.rollback_window import _encryption_of

    _encryption_of(env["ws"])


IN_PROCESS = {
    "mcp-approve_apply": _door_mcp,
    "rest-rollback_proposal": _door_rest,
    "apply-engine": _door_apply,
    "rollback-engine": _door_rollback,
    "rollback-window": _door_rollback_window,
}


@pytest.mark.parametrize("door", sorted(IN_PROCESS))
@pytest.mark.parametrize("cause", sorted(CAUSES))
def test_each_cause_refuses_through_each_door_and_touches_no_corpus_file(sealed, monkeypatch, cause, door) -> None:
    ws = sealed["ws"]
    named = CAUSES[cause](ws, monkeypatch)
    before = _state(ws)
    with _counting_opens(_corpus(ws)) as opens, pytest.raises(BlockStoreError) as caught:
        IN_PROCESS[door](sealed)
    assert named in str(caught.value) and ws in str(caught.value)
    assert GOOD not in str(caught.value)
    assert opens == [], f"{door} opened corpus files before the refusal: {sorted(set(opens))}"
    assert _state(ws) == before


@pytest.mark.parametrize("cause", sorted(CAUSES))
def test_each_cause_refuses_through_the_mcp_delete_tool(sealed, monkeypatch, cause) -> None:
    """A second MCP tool: it answers with an error envelope, which carries the refusal."""
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    ws = sealed["ws"]
    named = CAUSES[cause](ws, monkeypatch)
    before = _state(ws)
    with _counting_opens(_corpus(ws)) as opens, _as_admin(ws):
        answer = json.loads(delete_memory_item(block_id=OTHER, rationale="delete in a start-failure test"))
    assert "cannot start" in answer["error"] or "requires the MIND_MEM_ENCRYPTION_PASSPHRASE" in answer["error"]
    assert named in answer["error"] and GOOD not in answer["error"]
    assert opens == [] and _state(ws) == before


_CLI = """
import json, os, runpy, sys
watch = set(json.loads(os.environ.pop("F6_CORPUS")))
out = os.environ.pop("F6_OPENS")
opens = []
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)) and os.path.realpath(os.fsdecode(args[0])) in watch:
        opens.append(os.fsdecode(args[0]))
sys.addaudithook(hook)
import atexit
atexit.register(lambda: open(out, "w", encoding="utf-8").write(json.dumps(opens)))
sys.argv = ["mind_mem.apply_engine", *sys.argv[1:]]
runpy.run_module("mind_mem.apply_engine", run_name="__main__", alter_sys=True)
"""


def _cli_rollback(env: dict[str, str], tmp_path) -> tuple[subprocess.CompletedProcess, list[str]]:
    opens_file = str(tmp_path / "opens.json")
    child_env = dict(os.environ, F6_CORPUS=json.dumps(sorted(_corpus(env["ws"]))), F6_OPENS=opens_file)
    proc = subprocess.run(  # noqa: S603 — this interpreter, a fixed script, the operator CLI of the apply engine
        [sys.executable, "-c", _CLI, "--rollback", env["ts"]],
        cwd=env["ws"],
        env=child_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=240,
    )
    with open(opens_file, encoding="utf-8") as fh:
        return proc, json.load(fh)


@pytest.mark.parametrize("cause", sorted(CAUSES))
def test_each_cause_refuses_through_the_cli(sealed, monkeypatch, tmp_path, cause) -> None:
    ws = sealed["ws"]
    named = CAUSES[cause](ws, monkeypatch)
    before = _state(ws)
    proc, opens = _cli_rollback(sealed, tmp_path)
    assert proc.returncode != 0
    assert "BlockStoreError" in proc.stderr and named in proc.stderr
    assert GOOD not in proc.stderr + proc.stdout
    assert opens == [] and _state(ws) == before


def test_control_the_open_hook_counts_a_corpus_read(sealed) -> None:
    path = os.path.join(sealed["ws"], "decisions", "DECISIONS.md")
    with _counting_opens(_corpus(sealed["ws"])) as opens:
        with open(path, "rb") as fh:
            fh.read(1)
    assert opens == [os.path.realpath(path)]


def test_control_the_cli_hook_counts_a_corpus_read_when_the_store_starts(sealed, tmp_path) -> None:
    """With the good passphrase the same CLI reaches the corpus, so a count of 0 above is a refusal."""
    _proc, opens = _cli_rollback(sealed, tmp_path)
    assert opens, "the CLI hook saw no corpus open on a rollback that starts its store"
