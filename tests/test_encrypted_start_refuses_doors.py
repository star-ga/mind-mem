# Copyright 2026 STARGA, Inc.
"""Each door refuses a failed encrypted start and touches no corpus file.

A workspace sealed by the shipped ``encrypt_workspace``, with one applied proposal (its receipt is the rollback
target) and one staged proposal. Two modes select the encrypted store: the ``encrypted`` backend, and the passphrase
alone on a workspace with no backend set. Five start causes: a passphrase under 8 characters, a damaged salt file, a
missing salt file, a key directory that cannot be created, and the backend with no passphrase (backend mode only).
Each gives :class:`BlockStoreError` through every door (MCP, REST, CLI, apply engine, rollback path), with 0 opens of a
file under a corpus folder (each subfolder too; a missing salt reads headers only: :mod:`_header_reads`), bytes unchanged.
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

import _header_reads
import pytest
from test_apply_rollback_rows import _apply, _propose_mode, _seed, _stage

from mind_mem import apply_engine
from mind_mem.block_store import BlockStoreError
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.corpus_registry import CORPUS_DIRS
from mind_mem.encryption import EncryptionManager
from mind_mem.init_workspace import init
from mind_mem.workspace_registry import register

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
        if _header_reads.in_header_read():  # the one exception, held by _header_reads.check
            _header_reads.note_open(path, args[2] if len(args) > 2 else None)
        elif path in _WATCH:
            _OPENS.append(path)


sys.addaudithook(_audit)  # inert while _WATCH is empty


@contextlib.contextmanager
def _counting_opens(paths: set[str]) -> Iterator[list[str]]:
    _OPENS.clear()
    _header_reads.restart()
    _WATCH.update(paths)
    try:
        yield _OPENS
    finally:
        _WATCH.clear()
    _header_reads.check()


def _corpus(ws: str) -> set[str]:
    """Every file under a corpus folder and its subfolders (proposals and snapshots too)."""
    out = set()
    for sub in CORPUS_DIRS:
        for root, _dirs, names in os.walk(os.path.join(ws, sub)):
            out.update(os.path.realpath(os.path.join(root, name)) for name in names)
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


def _build(root: str, mode: str) -> dict[str, str]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
        mp.setenv("MIND_MEM_SCOPE", "admin")
        ws = os.path.join(root, "ws")
        os.makedirs(ws)
        init(ws, backend="encrypted") if mode == "backend" else init(ws)
        _propose_mode(ws)
        _seed(ws, [(TARGET, "The alpha service uses plan 1."), (OTHER, "The bravo service uses plan 2.")])
        applied, _ = _stage(ws, TARGET, "alpha")
        ok, message = _apply(ws, applied)  # the corpus is plain until it is sealed below
        assert ok, message
        _clear_window(ws)
        staged, _ = _stage(ws, OTHER, "bravo")
        source = _proposal_file(ws, staged)  # found by its plain bytes, before the seal
        result = encrypt_workspace(ws)  # the shipped sealer: every .md under a corpus folder, subfolders too
        assert result["failed"] == 0 and result["encrypted"] > 0, result
        assert EncryptionManager(ws, GOOD).is_encrypted(source), "the staged proposal file is not sealed"
        ts = os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].strip()))
        return {"ws": ws, "ts": ts, "staged": staged, "proposal_file": os.path.realpath(source), "mode": mode}


def assert_refusal_body(answer: str, ws: str, cause: str) -> None:
    """A network answer to a refusal: the code, the cause, the base name; no passphrase and no absolute path."""
    from mind_mem.storage.refusal import StoreRefused, refusal_body

    body = json.loads(answer)
    assert body == refusal_body(StoreRefused("", cause=cause, workspace=ws)), body  # exactly: no field holds the exception text
    assert GOOD not in answer and SHORT not in answer and ws not in answer and os.path.dirname(ws) not in answer


def _proposal_file(ws: str, proposal_id: str) -> str:
    for root, _dirs, names in os.walk(os.path.join(ws, "intelligence", "proposed")):
        for name in names:
            path = os.path.join(root, name)
            with open(path, "rb") as fh:
                if proposal_id.encode("utf-8") in fh.read():
                    return path
    raise AssertionError(f"no file under intelligence/proposed holds {proposal_id}")


@pytest.fixture(scope="module")
def templates(tmp_path_factory) -> Callable[[str], dict[str, str]]:
    """One template workspace per mode, built on first use."""
    built: dict[str, dict[str, str]] = {}

    def get(mode: str) -> dict[str, str]:
        if mode not in built:
            built[mode] = _build(str(tmp_path_factory.mktemp(f"f6-{mode}")), mode)
        return built[mode]

    return get


def _sealed(templates, tmp_path, monkeypatch, mode: str) -> dict[str, str]:
    template = templates(mode)
    ws = str(tmp_path / "ws")
    shutil.copytree(template["ws"], ws, symlinks=True)
    register(ws)  # a workspace of the user, also as the current folder
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    proposal_file = os.path.join(ws, os.path.relpath(template["proposal_file"], template["ws"]))
    return {**template, "ws": ws, "proposal_file": os.path.realpath(proposal_file)}


def _short(ws: str, mp: pytest.MonkeyPatch) -> str:
    mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", SHORT)
    return "at least 8 characters"


def _damaged_salt(ws: str, mp: pytest.MonkeyPatch) -> str:
    with open(os.path.join(ws, ".mind-mem-keys", "salt"), "wb") as fh:
        fh.write(b"torn")
    return "salt file"


def _missing_salt(ws: str, mp: pytest.MonkeyPatch) -> str:
    os.remove(os.path.join(ws, ".mind-mem-keys", "salt"))  # the workspace's corpus is sealed under it
    return "Restore it from a backup"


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
    "missing-salt": _missing_salt,
    "key-dir-unwritable": _key_dir_unwritable,
    "no-passphrase": _no_passphrase,
}
#: The cause code of each cause, as a network door answers it.
CODES = {
    "short-passphrase": "passphrase_too_short",
    "damaged-salt": "salt_damaged",
    "missing-salt": "salt_missing",
    "key-dir-unwritable": "key_dir_unwritable",
    "no-passphrase": "passphrase_missing",
}
MODES = ("backend", "passphrase")
CASES = [f"{mode}:{cause}" for mode in MODES for cause in sorted(CAUSES) if (mode, cause) != ("passphrase", "no-passphrase")]


def _case(templates, tmp_path, monkeypatch, case: str) -> tuple[dict[str, str], str]:
    """The copied workspace of the case's mode, with the case's cause in place; returns it and the cause text."""
    mode, cause = case.split(":")
    env = _sealed(templates, tmp_path, monkeypatch, mode)
    return env, _header_reads.begin(cause, env["ws"], CAUSES[cause](env["ws"], monkeypatch))


def _as_admin(ws: str):
    from fastmcp.server.auth import AccessToken

    from mind_mem.mcp.infra.workspace import use_workspace

    token = AccessToken(token="fixture", client_id="fixture", scopes=["admin"], claims={"sub": "reviewer"})
    stack = contextlib.ExitStack()
    stack.enter_context(patch("mind_mem.mcp.infra.acl.get_access_token", return_value=token))
    stack.enter_context(use_workspace(ws))
    return stack


def _door_mcp(env: dict[str, str]) -> str:
    from mind_mem.mcp.tools.governance import approve_apply

    with _as_admin(env["ws"]):
        return approve_apply(proposal_id=env["staged"], dry_run=False)


def _door_rest(env: dict[str, str]) -> str:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    with TestClient(create_app(env["ws"])) as client:
        return client.post(
            "/v1/rollback_proposal", json={"receipt_ts": env["ts"], "reason": REASON}, headers={"Authorization": f"Bearer {ADMIN}"}
        ).text


def _door_mcp_get_block(env: dict[str, str]) -> str:
    from mind_mem.mcp.tools.memory_ops import get_block

    with _as_admin(env["ws"]):
        return get_block(block_id=TARGET)


def _door_rest_get_block(env: dict[str, str]) -> str:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    with TestClient(create_app(env["ws"])) as client:
        return client.get(f"/v1/block/{TARGET}", headers={"Authorization": f"Bearer {ADMIN}"}).text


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
    "mcp-get_block": _door_mcp_get_block,
    "rest-get_block": _door_rest_get_block,
    "rest-rollback_proposal": _door_rest,
    "apply-engine": _door_apply,
    "rollback-engine": _door_rollback,
    "rollback-window": _door_rollback_window,
}


@pytest.mark.parametrize("door", sorted(IN_PROCESS))
@pytest.mark.parametrize("case", CASES)
def test_each_cause_refuses_through_each_door_and_touches_no_corpus_file(templates, tmp_path, monkeypatch, case, door) -> None:
    env, named = _case(templates, tmp_path, monkeypatch, case)
    ws = env["ws"]
    before = _state(ws)
    with _counting_opens(_corpus(ws)) as opens:
        try:  # the refusal is raised (the full text), or it is the refusal body of a door that answers (a code)
            answer = IN_PROCESS[door](env)
        except BlockStoreError as exc:
            assert named in str(exc) and repr(ws) in str(exc) and GOOD not in str(exc)
            assert getattr(exc, "cause", None) == CODES[case.split(":")[1]]
        else:
            assert_refusal_body(answer, ws, CODES[case.split(":")[1]])
    assert opens == [], f"{door} opened corpus files before the refusal: {sorted(set(opens))}"
    assert _state(ws) == before


@pytest.mark.parametrize("case", CASES)
def test_each_cause_refuses_through_the_mcp_delete_tool(templates, tmp_path, monkeypatch, case) -> None:
    """A tool that answers with an error envelope, which carries the refusal."""
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    env, named = _case(templates, tmp_path, monkeypatch, case)
    ws = env["ws"]
    before = _state(ws)
    with _counting_opens(_corpus(ws)) as opens, _as_admin(ws):
        answer = delete_memory_item(block_id=OTHER, rationale="delete in a start-failure test")
    assert_refusal_body(answer, ws, CODES[case.split(":")[1]])
    assert opens == [] and _state(ws) == before


_CLI = """
import json, os, runpy, sys
watch = set(json.loads(os.environ.pop("F6_CORPUS")))
out = os.environ.pop("F6_OPENS")
rec = {"opens": []}
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)) and in_header_read(sys._getframe(1)):
        rec["headers"].append([os.path.realpath(os.fsdecode(args[0])), args[2] if len(args) > 2 else None])
    elif event == "open" and isinstance(args[0], (str, bytes)) and os.path.realpath(os.fsdecode(args[0])) in watch:
        rec["opens"].append(os.fsdecode(args[0]))
sys.addaudithook(hook)
import atexit
atexit.register(lambda: open(out, "w", encoding="utf-8").write(json.dumps(rec)))
sys.argv = ["mind_mem.apply_engine", *sys.argv[1:]]
runpy.run_module("mind_mem.apply_engine", run_name="__main__", alter_sys=True)
"""
_CLI = _CLI.replace('rec = {"opens": []}\n', 'rec = {"opens": []}\n' + _header_reads.CHILD)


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
        rec = json.load(fh)
    _header_reads.check(rec["headers"], rec["reads"], rec["walks"])
    return proc, rec["opens"]


@pytest.mark.parametrize("case", CASES)
def test_each_cause_refuses_through_the_cli(templates, monkeypatch, tmp_path, case) -> None:
    env, named = _case(templates, tmp_path, monkeypatch, case)
    ws = env["ws"]
    before = _state(ws)
    proc, opens = _cli_rollback(env, tmp_path)
    assert proc.returncode != 0
    assert named in proc.stderr and f"cause: {CODES[case.split(':')[1]]}" in proc.stderr  # the CLI keeps the full text on stderr
    assert (
        "Traceback (most recent call last)" not in proc.stderr and proc.stderr.count("ERROR: ") == 1
    )  # the door answers, never a traceback
    assert GOOD not in proc.stderr + proc.stdout
    assert opens == [] and _state(ws) == before


@pytest.mark.parametrize("mode", MODES)
def test_control_the_open_hook_counts_a_corpus_read_in_a_subfolder(templates, tmp_path, monkeypatch, mode) -> None:
    """The walk watches the staged proposal under intelligence/proposed, and a read of it counts."""
    env = _sealed(templates, tmp_path, monkeypatch, mode)
    assert env["proposal_file"] in _corpus(env["ws"])
    with _counting_opens(_corpus(env["ws"])) as opens:
        with open(env["proposal_file"], "rb") as fh:
            fh.read(1)
    assert opens == [env["proposal_file"]]


@pytest.mark.parametrize("case", [c for c in CASES if c.endswith(":short-passphrase")])
def test_apply_refuses_before_find_proposal_reads_a_file(templates, tmp_path, monkeypatch, case) -> None:
    """The store starts first: find_proposal never opens the sealed proposal file."""
    env, _named = _case(templates, tmp_path, monkeypatch, case)
    calls: list[str] = []
    real = apply_engine.find_proposal
    monkeypatch.setattr(apply_engine, "find_proposal", lambda ws, pid: calls.append(pid) or real(ws, pid))
    with _counting_opens({env["proposal_file"]}) as opens, pytest.raises(BlockStoreError):
        _door_apply(env)
    assert calls == [] and opens == []


@pytest.mark.parametrize("mode", MODES)
def test_control_the_cli_hook_counts_a_corpus_read_when_the_store_starts(templates, tmp_path, monkeypatch, mode) -> None:
    """With the good passphrase the same CLI reaches the corpus, so a count of 0 above is a refusal."""
    _proc, opens = _cli_rollback(_sealed(templates, tmp_path, monkeypatch, mode), tmp_path)
    assert opens, "the CLI hook saw no corpus open on a rollback that starts its store"
