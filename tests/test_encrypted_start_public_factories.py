# Copyright 2026 STARGA, Inc.
"""Every public factory that builds or starts a store refuses each cause, and a malformed ``block_store`` section refuses.

The factories are the names in ``__all__`` of ``mind_mem.storage``,
``mind_mem.storage.corpus_files`` and ``mind_mem.block_store_encrypted`` that
build, start or walk a store. Each one starts by the one path of the seam: with
encryption selected (the passphrase, or the ``encrypted`` backend) a failed
start raises the refusal with its cause, opens no corpus file and changes none.
A ``block_store`` section that is not an object (``"block_store": "encrypted"``)
refuses with the cause ``start_failed``, with or without a passphrase, as
``get_block_store`` already raises on it: never the plain store.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
from collections.abc import Callable
from typing import Any

import _header_reads
import pytest
from _f6_sites import TOKEN, watched
from test_encrypted_start_refuses_doors import CASES, CAUSES, CODES, GOOD, _counting_opens

from mind_mem import block_store_encrypted, storage
from mind_mem.block_store import BlockStoreError
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager
from mind_mem.init_workspace import init
from mind_mem.storage import corpus_files as seam
from mind_mem.storage.corpus_files import is_refusal


def _door(ws: str) -> None:
    with seam.cli_door(ws):
        pass


#: Each public name that builds, starts or walks a store -> a call of it on one workspace.
FACTORIES: dict[str, Callable[[str], Any]] = {
    "storage.get_block_store": storage.get_block_store,
    "storage.corpus_store": storage.corpus_store,
    "storage.iter_blocks": storage.iter_blocks,
    "storage.iter_active_blocks": storage.iter_active_blocks,
    "storage.get_active_blocks": storage.get_active_blocks,
    "block_store_encrypted.get_block_store": block_store_encrypted.get_block_store,
    "block_store_encrypted.start_encrypted_store": lambda ws: block_store_encrypted.start_encrypted_store(
        ws, block_store_encrypted._passphrase()
    ),
    "corpus_files.start_reader": seam.start_reader,
    "corpus_files.search_reader": lambda ws: seam.search_reader(ws, storage._backend_name(ws)),
    "corpus_files.start_root": seam.start_root,
    "corpus_files.corpus_files": seam.corpus_files,
    "corpus_files.corpus_blocks": lambda ws: seam.corpus_blocks(ws, skip=lambda exc: None),
    "corpus_files.cli_door": _door,
}
#: Each other public name of the three modules, with the reason it builds no store.
NOT_FACTORIES: dict[str, str] = {
    "corpus_files.Reader": "a type",
    "corpus_files.at_door": "takes a store that its door started",
    "corpus_files.has_seals": "a predicate on the first bytes of the files: it reads no text",
    "corpus_files.in_one_thread": "hands the store of the open search to one thread; builds none (tests/test_starts_once.py)",
    "corpus_files.one_request": "opens a block in which a search takes the store of its door; builds none (tests/test_starts_once.py)",
    "corpus_files.refuse_a_gap": "asks the store of the open search whether a sealed file is gone; refuses or returns",
    "corpus_files.refuse_unread_seals": "a predicate on the first bytes of the files that refuses with no passphrase; builds none",
    "corpus_files.encryption_selected": "the predicate",
    "corpus_files.has_seal": "a predicate on the first bytes of a file: it reads no text",
    "corpus_files.holds_sealed": "a predicate on the first bytes of the files: it reads no text",
    "corpus_files.is_refusal": "a predicate on an exception",
    "corpus_files.is_workspace": "a predicate on a folder",
    "corpus_files.one_search": "opens a block in which the readers of a search share one store; builds none (tests/test_starts_once.py)",
    "corpus_files.opened_store": "gives the store of the open search, or calls the start function that it is given",
    "corpus_files.pass_refusal": "raises an exception it is given",
    "corpus_files.reader_of": "takes a started store",
    "corpus_files.refusal_line": "formats a refusal",
    "corpus_files.start_backend": "the backend check of every start (tested here through each factory)",
    "corpus_files.starts_once": "opens a block in which start_reader starts a store one time; builds none (tests/test_starts_once.py)",
    "corpus_files.store_root": "a folder search, no start",
    "block_store_encrypted.EncryptedBlockStore": "the store class: its constructor takes the passphrase (tested below)",
    "block_store_encrypted.encrypt_workspace": "the sealer: it needs the passphrase and builds no store",
}
_MODULES = {"storage": storage, "corpus_files": seam, "block_store_encrypted": block_store_encrypted}


def _template(root: str, mode: str) -> str:
    """A workspace with a token block and a salt (one good start); *mode* ``backend`` sets the ``encrypted`` backend."""
    ws = os.path.join(root, "ws")
    os.makedirs(ws)
    with contextlib.redirect_stdout(io.StringIO()):
        init(ws, backend="encrypted") if mode == "backend" else init(ws)
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as fh:
        fh.write(f"\n[D-20261218-001]\nDate: 2026-12-18\nStatus: active\nStatement: The alpha plan {TOKEN}.\n")
    EncryptionManager(ws, GOOD)  # makes the salt, so the damaged-salt and key-folder causes have a key folder
    return ws


@pytest.fixture(scope="module")
def templates(tmp_path_factory) -> Callable[[str, str], str]:
    """(mode, state) -> a template workspace; ``sealed`` is sealed by the shipped sealer."""
    built: dict[tuple[str, str], str] = {}

    def get(mode: str, state: str) -> str:
        if (mode, state) not in built:
            ws = _template(str(tmp_path_factory.mktemp(f"f6-fac-{mode}-{state}")), mode)
            if state == "sealed":
                with pytest.MonkeyPatch.context() as mp:
                    mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
                    assert encrypt_workspace(ws)["failed"] == 0
            built[(mode, state)] = ws
        return built[(mode, state)]

    return get


def _copy(template: str, tmp_path, monkeypatch) -> str:
    ws = str(tmp_path / "ws")
    shutil.copytree(template, ws, symlinks=True)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    return ws


def _files(ws: str) -> dict[str, bytes]:
    out = {}
    for root, _dirs, names in os.walk(ws):
        for name in names:
            with open(os.path.join(root, name), "rb") as fh:
                out[os.path.relpath(os.path.join(root, name), ws)] = fh.read()
    return out


def _refusal_of(factory: Callable[[str], Any], ws: str) -> BaseException:
    """The refusal of *factory* on *ws* (a CLI door's exit carries it as its cause); a result fails with its type."""
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            got = factory(ws)
    except SystemExit as stop:
        assert stop.code == 1 and stop.__cause__ is not None, stop
        return stop.__cause__
    except BlockStoreError as exc:
        return exc
    pytest.fail(f"a failed start gave {type(got).__name__} instead of the refusal")


def test_each_public_name_of_the_three_modules_is_a_factory_here_or_has_its_reason() -> None:
    names = {f"{label}.{n}" for label, module in _MODULES.items() for n in module.__all__}
    assert names == set(FACTORIES) | set(NOT_FACTORIES), sorted(names ^ (set(FACTORIES) | set(NOT_FACTORIES)))


@pytest.mark.parametrize(("case", "state"), _header_reads.refusal_cases(CASES))
@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_each_factory_refuses_each_cause_and_touches_no_file(templates, tmp_path, monkeypatch, name, case, state) -> None:
    mode, cause = case.split(":")
    ws = _copy(templates(mode, state), tmp_path, monkeypatch)
    _header_reads.begin(cause, ws, CAUSES[cause](ws, monkeypatch))
    before = _files(ws)
    with _counting_opens(watched(ws)) as opens:
        exc = _refusal_of(FACTORIES[name], ws)
    assert is_refusal(exc) and getattr(exc, "cause", None) == CODES[cause], f"{name}: {type(exc).__name__}: {exc}"
    assert opens == [], f"{name} opened {opens[:3]}"
    assert _files(ws) == before, f"{name} changed a file under the workspace"
    assert GOOD not in str(exc)


@pytest.mark.parametrize("cause", sorted(CAUSES))
def test_the_store_class_never_constructs_on_a_cause(templates, tmp_path, monkeypatch, cause) -> None:
    """The class takes its passphrase as an argument: each cause raises, so no store exists to read with."""
    ws = _copy(templates("backend", "sealed"), tmp_path, monkeypatch)
    _header_reads.begin(cause, ws, CAUSES[cause](ws, monkeypatch))
    with pytest.raises((ValueError, OSError, BlockStoreError)):
        block_store_encrypted.EncryptedBlockStore(ws, passphrase=block_store_encrypted._passphrase() or "")


# --- a malformed block_store section ----------------------------------------------------------

#: The factories that refuse a malformed section. ``storage.get_block_store`` raises ValueError on it (documented), and
#: ``start_encrypted_store`` takes its passphrase as an argument and reads no config (its callers check the section).
_MALFORMED_REFUSE = sorted(set(FACTORIES) - {"storage.get_block_store", "block_store_encrypted.start_encrypted_store"})


def _malformed(ws: str, monkeypatch, passphrase: str | None) -> None:
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        config = json.load(fh)
    config["block_store"] = "encrypted"  # a string, not an object
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config, fh)
    if passphrase is None:
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)


@pytest.mark.parametrize("passphrase", [GOOD, None], ids=["passphrase", "no-passphrase"])
@pytest.mark.parametrize("name", _MALFORMED_REFUSE)
def test_a_malformed_section_refuses_at_each_factory(templates, tmp_path, monkeypatch, name, passphrase) -> None:
    ws = _copy(templates("backend", "sealed"), tmp_path, monkeypatch)
    _malformed(ws, monkeypatch, passphrase)
    with _counting_opens(watched(ws)) as opens:
        exc = _refusal_of(FACTORIES[name], ws)
    assert is_refusal(exc) and exc.cause == "start_failed" and "block_store must be an object" in str(exc), f"{name}: {exc}"
    assert opens == []


def test_get_block_store_keeps_its_value_error_on_a_malformed_section(templates, tmp_path, monkeypatch) -> None:
    ws = _copy(templates("backend", "sealed"), tmp_path, monkeypatch)
    _malformed(ws, monkeypatch, None)
    with pytest.raises(ValueError, match="block_store must be an object"):
        storage.get_block_store(ws)


@pytest.mark.parametrize("state", ["sealed", "unsealed"])
@pytest.mark.parametrize("passphrase", [GOOD, None], ids=["passphrase", "no-passphrase"])
@pytest.mark.parametrize("argv", [["recall", "alpha"], ["vault", "scan", "$WS"], ["vault", "scan", "$WS/decisions"]])
def test_mm_refuses_a_malformed_section_and_opens_nothing(templates, tmp_path, monkeypatch, capsys, argv, passphrase, state) -> None:
    from mind_mem import mm_cli

    ws = _copy(templates("backend", state), tmp_path, monkeypatch)
    _malformed(ws, monkeypatch, passphrase)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    before = _files(ws)
    with _counting_opens(watched(ws)) as opens, pytest.raises(SystemExit) as stop:
        mm_cli.main([a.replace("$WS", ws) for a in argv])
    out = capsys.readouterr()
    assert stop.value.code == 1 and "cause: start_failed" in out.err, out.err[-400:]
    assert opens == [] and _files(ws) == before
    assert TOKEN not in out.out + out.err and GOOD not in out.out + out.err


@pytest.mark.parametrize("passphrase", [GOOD, None], ids=["passphrase", "no-passphrase"])
def test_the_mcp_door_refuses_a_malformed_section_before_the_tool_body(templates, tmp_path, monkeypatch, passphrase) -> None:
    from _f6_sweep import call_mcp

    ws = _copy(templates("backend", "unsealed"), tmp_path, monkeypatch)
    _malformed(ws, monkeypatch, passphrase)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with _counting_opens(watched(ws)) as opens:
        answer = call_mcp("recall", {"query": "alpha"}, ws, "")
    body = json.loads(answer)
    assert body.get("code") == "encrypted_store_refused" and body.get("cause") == "start_failed", answer[:300]
    assert opens == [] and ws not in answer and TOKEN not in answer


def test_control_a_well_formed_plain_workspace_opens_the_plain_store(templates, tmp_path, monkeypatch) -> None:
    from mind_mem.block_store import MarkdownBlockStore

    ws = _copy(templates("passphrase", "unsealed"), tmp_path, monkeypatch)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    for name in ("storage.corpus_store", "block_store_encrypted.get_block_store", "storage.get_block_store"):
        assert type(FACTORIES[name](ws)) is MarkdownBlockStore, name
    assert any(TOKEN in str(b.get("Statement")) for b in storage.iter_active_blocks(ws))
