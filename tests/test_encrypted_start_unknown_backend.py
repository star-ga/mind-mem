# Copyright 2026 STARGA, Inc.
"""A backend name that the factory does not know refuses at the seam, with or without encryption selected.

``get_block_store`` rejects an unknown ``block_store.backend``. ``corpus_store``
is the seam of every local reader, and it applies the same rule: a refusal with
a cause code, never the plain store. A misspelled backend (``"Encrypted"``) on a
sealed workspace with the passphrase set would else read the corpus in plain.
Only ``postgres`` keeps the plain store of the local files (documented).
"""

from __future__ import annotations

import contextlib
import io
import json
import os

import pytest

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.init_workspace import init
from mind_mem.storage import corpus_store
from mind_mem.storage.corpus_files import is_refusal
from mind_mem.storage.refusal import StoreRefused

GOOD = "a-passphrase-long-enough-for-the-kdf"


def _workspace(tmp_path, backend: str) -> str:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    with contextlib.redirect_stdout(io.StringIO()):
        init(ws, backend="encrypted")
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        config = json.load(fh)
    config["block_store"] = {"backend": backend, **({"dsn": "postgresql://none@127.0.0.1:1/none"} if backend == "postgres" else {})}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config, fh)
    return ws


@pytest.mark.parametrize("passphrase", [GOOD, None], ids=["passphrase", "no-passphrase"])
@pytest.mark.parametrize("backend", ["Encrypted", "sqlite", "markdwon"])
def test_an_unknown_backend_refuses_at_the_seam(tmp_path, monkeypatch, backend, passphrase) -> None:
    if passphrase:
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", passphrase)
    else:
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = _workspace(tmp_path, backend)
    with pytest.raises(StoreRefused) as got:
        corpus_store(ws)
    assert is_refusal(got.value) and got.value.cause == "start_failed" and backend in str(got.value)


def test_postgres_keeps_the_plain_store_of_the_local_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    assert type(corpus_store(_workspace(tmp_path, "postgres"))) is MarkdownBlockStore


@pytest.mark.parametrize("passphrase", [GOOD, None], ids=["passphrase", "no-passphrase"])
def test_the_mcp_door_refuses_an_unknown_backend_before_the_tool_body(tmp_path, monkeypatch, passphrase) -> None:
    from _f6_sites import counting
    from _f6_sweep import call_mcp

    if passphrase:
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", passphrase)
    else:
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = _workspace(tmp_path, "Encrypted")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    with counting(ws) as opens:
        answer = call_mcp("recall", {"query": "alpha"}, ws, "")
    body = json.loads(answer)
    assert body.get("code") == "encrypted_store_refused" and body.get("cause") == "start_failed", answer[:300]
    assert opens == [] and ws not in answer
    assert body["field"] == "block_store.backend" and "Encrypted" not in answer  # the field, never its value


def test_rest_names_the_field_too(tmp_path) -> None:
    from mind_mem.storage.refusal import refusal_body

    ws = _workspace(tmp_path, "Encrypted")
    with pytest.raises(StoreRefused) as got:
        corpus_store(ws)
    body = refusal_body(got.value)
    assert body["field"] == "block_store.backend" and refusal_body(StoreRefused.of_body(body)) == body
    assert "field" not in refusal_body(StoreRefused.of_body({**body, "field": "a value of the config"}))


def test_mm_vault_scan_on_an_unknown_backend_refuses_and_reads_nothing(tmp_path, monkeypatch, capsys) -> None:
    from _f6_sites import counting

    from mind_mem import mm_cli

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path, "Encrypted")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    with counting(ws) as opens, pytest.raises(SystemExit) as stop:
        mm_cli.main(["vault", "scan", ws])
    assert stop.value.code == 1 and "cause: start_failed" in capsys.readouterr().err
    assert opens == []


@pytest.mark.parametrize("section", [{"backend": "Encrypted"}, "encrypted"], ids=["backend", "section"])
def test_each_http_route_names_the_field(tmp_path, monkeypatch, section) -> None:
    from mind_mem import http_transport
    from mind_mem.storage import get_block_store

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = _workspace(tmp_path, "markdown")
    config = os.path.join(ws, "mind-mem.json")
    with open(config, "w", encoding="utf-8") as handle:
        json.dump({"block_store": section}, handle)
    field = "block_store.backend" if isinstance(section, dict) else "block_store"
    answers = [
        http_transport._handle_list_memories(ws, {}),
        http_transport._handle_delete_memory(ws, "D-20260101-001"),
        http_transport._handle_clear(
            ws, {"confirm": "yes-i-really-want-to-clear", "rationale": "a test of the refusal of a wrong section"}
        ),
    ]
    for status, body in answers:
        assert (status, body.get("code"), body.get("field")) == (500, "encrypted_store_refused", field), body
        assert "Encrypted" not in json.dumps(body)
    with pytest.raises(ValueError):  # the type that callers of the factory catch
        get_block_store(ws)
