# Copyright 2026 STARGA, Inc.
"""The REST answer to a refusal is the refusal body, exactly, from any route.

A route that raises a refusal whose text names the absolute path of the key
folder and the error answers 500 with :func:`refusal_body`: the code, the
cause and the base name of the workspace. No field carries the path or the
exception text. A corpus encoding error, which is not a refusal, gets the generic answer.
"""

from __future__ import annotations

import os

import pytest

from mind_mem.block_store import BlockStoreError, CorpusEncodingError
from mind_mem.storage.refusal import StoreRefused, refusal_body

pytest.importorskip("fastapi")


def _app_with_a_planted_route(ws: str, exc: Exception):
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    app = create_app(ws)

    @app.get("/f6-planted-refusal")
    def planted() -> None:
        raise exc

    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def ws(tmp_path, monkeypatch) -> str:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    root = tmp_path / "f6-rest-ws"
    (root / "decisions").mkdir(parents=True)
    return str(root)


@pytest.mark.parametrize("cause", ["salt_damaged", "passphrase_too_short", "key_dir_unwritable", "decrypt_failed"])
def test_a_route_that_raises_a_path_bearing_refusal_answers_exactly_the_refusal_body(ws, cause) -> None:
    key_file = os.path.join(ws, ".mind-mem-keys", "salt")
    text = f"encrypted store cannot start ({key_file}): ValueError: the salt file {key_file} has 3 bytes"
    exc = StoreRefused(text, cause=cause, workspace=ws)
    with _app_with_a_planted_route(ws, exc) as client:
        got = client.get("/f6-planted-refusal")
    assert got.status_code == 500
    assert (
        got.json()
        == refusal_body(exc)
        == {
            "error": "encrypted store cannot start",
            "code": "encrypted_store_refused",
            "cause": cause,
            "workspace": os.path.basename(ws),
        }
    )
    assert ws not in got.text and os.path.dirname(ws) not in got.text, "an absolute path in a network answer"
    assert "salt file" not in got.text and "ValueError" not in got.text and "cannot start (" not in got.text


def test_a_raw_store_error_with_a_path_answers_the_refusal_body_with_no_path(ws) -> None:
    """A bare ``BlockStoreError`` is a refusal (see ``is_refusal``): the body has the code, ``start_failed`` and no path."""
    exc = BlockStoreError(f"encrypted store cannot start ({ws}): OSError: denied")
    with _app_with_a_planted_route(ws, exc) as client:
        got = client.get("/f6-planted-refusal")
    assert got.status_code == 500 and got.json() == refusal_body(exc)
    assert got.json()["cause"] == "start_failed" and ws not in got.text and "OSError" not in got.text


def test_control_a_corpus_encoding_error_is_not_a_refusal_and_gets_the_generic_answer(ws) -> None:
    with _app_with_a_planted_route(ws, CorpusEncodingError(os.path.join(ws, "decisions", "D.md"), "bad byte")) as client:
        got = client.get("/f6-planted-refusal")
    assert got.status_code == 500 and "encrypted_store_refused" not in got.text
    assert ws not in got.text and got.json()["error"] == "internal_server_error"
