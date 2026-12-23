# Copyright 2026 STARGA, Inc.
"""A failed encrypted-store start refuses; it never opens the plain store.

Up to 5.0.3 two sites turned a failed start into a plain ``MarkdownBlockStore``:
``block_store_encrypted.get_block_store`` caught every start error and returned
the plain store with one warning, and ``apply_engine._store_for`` caught every
factory error with no log. On a sealed workspace the plain store reads
ciphertext as text and writes plaintext beside it. Both sites now raise
:class:`BlockStoreError` that names the cause and the workspace.
"""

from __future__ import annotations

import json
import os

import pytest

from mind_mem import block_store_encrypted
from mind_mem.apply_engine import _store_for
from mind_mem.block_store import BlockStoreError, MarkdownBlockStore
from mind_mem.storage import get_block_store

GOOD = "a-passphrase-long-enough-for-the-kdf"
SHORT = "short1"  # under 8 characters: EncryptionManager refuses it


def _workspace(tmp_path, backend: str | None) -> str:
    ws = tmp_path / "ws"
    for sub in ("decisions", "tasks", "entities", "intelligence"):
        (ws / sub).mkdir(parents=True)
    (ws / "decisions" / "DECISIONS.md").write_text("[D-20261216-001]\nStatement: x\nStatus: active\n", encoding="utf-8")
    if backend is not None:
        (ws / "mind-mem.json").write_text(json.dumps({"block_store": {"backend": backend}}), encoding="utf-8")
    return str(ws)


def _injected_start_failure(monkeypatch) -> None:
    def refuse(self, workspace, passphrase):  # noqa: ARG001 — the signature of EncryptionManager.__init__
        raise RuntimeError("injected start failure")

    monkeypatch.setattr("mind_mem.encryption.EncryptionManager.__init__", refuse)


def _refused(factory, ws: str) -> BlockStoreError:
    """The refusal *factory* gives for *ws*; a store in its place fails the test with the store's type."""
    try:
        store = factory(ws)
    except BlockStoreError as exc:
        return exc
    pytest.fail(f"a failed encrypted start returned {type(store).__name__} instead of raising BlockStoreError")


# --- site 1: the env factory of block_store_encrypted -----------------------------------------


def test_site1_an_injected_start_failure_raises(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, None)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    _injected_start_failure(monkeypatch)
    exc = _refused(block_store_encrypted.get_block_store, ws)
    assert "injected start failure" in str(exc) and repr(ws) in str(exc)
    assert isinstance(exc.__cause__, RuntimeError)


def test_site1_a_short_passphrase_raises(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, None)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", SHORT)
    exc = _refused(block_store_encrypted.get_block_store, ws)
    assert "at least 8 characters" in str(exc)


def test_site1_without_a_passphrase_stays_plain(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    assert isinstance(block_store_encrypted.get_block_store(_workspace(tmp_path, None)), MarkdownBlockStore)


# --- site 2: apply_engine._store_for ----------------------------------------------------------


def test_site2_an_injected_start_failure_raises(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, "encrypted")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    _injected_start_failure(monkeypatch)
    exc = _refused(_store_for, ws)
    assert "injected start failure" in str(exc) and repr(ws) in str(exc)


def test_site2_the_encrypted_backend_with_no_passphrase_raises(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    exc = _refused(_store_for, _workspace(tmp_path, "encrypted"))
    assert "MIND_MEM_ENCRYPTION_PASSPHRASE" in str(exc)


def test_control_no_config_and_no_passphrase_opens_the_plain_store(tmp_path, monkeypatch) -> None:
    """Green on the base and after: the plain path is unchanged."""
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = _workspace(tmp_path, None)
    assert not os.path.exists(os.path.join(ws, "mind-mem.json"))
    store = _store_for(ws)
    assert type(store) is MarkdownBlockStore
    assert [b["_id"] for b in store.get_all()] == ["D-20261216-001"]


# --- the live factory and the corpus reader ---------------------------------------------------


def test_the_refusal_is_not_a_value_error() -> None:
    """The corpus walk skips one file on ValueError; a start failure is the whole workspace."""
    assert not issubclass(BlockStoreError, ValueError) and not issubclass(BlockStoreError, OSError)


@pytest.mark.parametrize("passphrase", ["", SHORT])
def test_the_live_factory_wraps_both_encrypted_refusals(tmp_path, monkeypatch, passphrase) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", passphrase)
    ws = _workspace(tmp_path, "encrypted")
    exc = _refused(get_block_store, ws)
    assert repr(ws) in str(exc)


def test_the_corpus_reader_start_raises_block_store_error(tmp_path, monkeypatch) -> None:
    from mind_mem.encryption import EncryptionManager
    from mind_mem.storage import _corpus_parse_fn

    ws = _workspace(tmp_path, "encrypted")
    EncryptionManager(ws, GOOD).encrypt_file(os.path.join(ws, "decisions", "DECISIONS.md"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", SHORT)
    with pytest.raises(BlockStoreError, match="at least 8 characters"):
        _corpus_parse_fn(ws, "encrypted")


def test_the_message_and_the_log_never_hold_the_passphrase(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, "encrypted")
    keys = os.path.join(ws, ".mind-mem-keys")
    os.makedirs(keys)
    with open(os.path.join(keys, "salt"), "wb") as fh:
        fh.write(b"torn")  # a damaged salt: 4 bytes, not 32
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    logged: list[tuple[str, dict]] = []
    monkeypatch.setattr(block_store_encrypted._log, "error", lambda event, **data: logged.append((event, data)))
    exc = _refused(_store_for, ws)
    assert "salt" in str(exc) and repr(os.path.join(keys, "salt")) in str(exc)
    assert [event for event, _ in logged] == ["encrypted_block_store_start_failed"]
    assert logged[0][1]["workspace"] == ws and "salt" in logged[0][1]["error"]
    for text in (str(exc), repr(exc), repr(logged)):
        assert GOOD not in text


def test_an_exception_text_that_holds_the_passphrase_is_masked(tmp_path, monkeypatch) -> None:
    def leak(self, workspace, passphrase):  # noqa: ARG001
        raise ValueError(f"bad key material for {passphrase}")

    monkeypatch.setattr("mind_mem.encryption.EncryptionManager.__init__", leak)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    logged: list[tuple[str, dict]] = []
    monkeypatch.setattr(block_store_encrypted._log, "error", lambda event, **data: logged.append((event, data)))
    exc = _refused(block_store_encrypted.get_block_store, _workspace(tmp_path, None))
    assert GOOD not in str(exc) and "<passphrase>" in str(exc)
    assert len(logged) == 1 and "<passphrase>" in logged[0][1]["error"]
    assert GOOD not in repr(logged), "the log holds the passphrase of an exception text"


@pytest.mark.parametrize(("cause", "named"), [("injected", "RuntimeError: injected start failure"), ("short", "ValueError: Passphrase")])
def test_the_cause_names_the_exception_type(tmp_path, monkeypatch, cause, named) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD if cause == "injected" else SHORT)
    if cause == "injected":
        _injected_start_failure(monkeypatch)
    exc = _refused(get_block_store, _workspace(tmp_path, "encrypted"))
    assert named in str(exc)


# --- the passphrase alone selects the encrypted store -----------------------------------------


@pytest.mark.parametrize("backend", [None, "markdown"])
@pytest.mark.parametrize("factory", [get_block_store, _store_for, block_store_encrypted.get_block_store])
def test_the_passphrase_alone_refuses_a_failed_start(tmp_path, monkeypatch, backend, factory) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", SHORT)
    ws = _workspace(tmp_path, backend)
    exc = _refused(factory, ws)
    assert "at least 8 characters" in str(exc) and repr(ws) in str(exc)


def test_a_passphrase_on_a_plain_never_sealed_workspace(tmp_path, monkeypatch) -> None:
    """The encrypted store starts (it makes the key folder and salt); reads and new writes stay plaintext."""
    from test_apply_rollback_rows import _seed

    from mind_mem.block_store_encrypted import EncryptedBlockStore
    from mind_mem.encryption import has_magic
    from mind_mem.init_workspace import init

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    store = get_block_store(ws)
    assert type(store) is EncryptedBlockStore and os.path.isfile(os.path.join(ws, ".mind-mem-keys", "salt"))
    _seed(ws, [("D-20261216-009", "A plain decision on a plain workspace.")])
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "rb") as fh:
        raw = fh.read()
    assert not has_magic(raw[:16]) and b"A plain decision on a plain workspace." in raw
    assert "D-20261216-009" in [b["_id"] for b in store.get_all()]


def test_no_passphrase_and_no_encrypted_backend_stays_plain(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = _workspace(tmp_path, "markdown")
    assert type(get_block_store(ws)) is MarkdownBlockStore and not os.path.exists(os.path.join(ws, ".mind-mem-keys"))


# --- one passphrase read for every reader -----------------------------------------------------


def test_every_reader_strips_the_passphrase_the_same_way(tmp_path, monkeypatch) -> None:
    from mind_mem.encryption import EncryptionManager
    from mind_mem.mcp.tools.encryption import _encryption_passphrase
    from mind_mem.storage import iter_active_blocks

    ws = _workspace(tmp_path, "encrypted")
    EncryptionManager(ws, GOOD).encrypt_file(os.path.join(ws, "decisions", "DECISIONS.md"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", f"  {GOOD} \t")
    assert _encryption_passphrase() == GOOD and block_store_encrypted._passphrase() == GOOD
    for store in (get_block_store(ws), get_block_store(ws, config={}), block_store_encrypted.get_block_store(ws)):
        assert [b["_id"] for b in store.get_all()] == ["D-20261216-001"]
    assert [b["_id"] for b in iter_active_blocks(ws)] == ["D-20261216-001"]


# --- the corpus reader starts the store before any read ---------------------------------------


@pytest.mark.parametrize(
    ("backend", "passphrase", "sealed"),
    [("encrypted", "", False), ("encrypted", SHORT, False), ("encrypted", "", True), (None, SHORT, False), (None, SHORT, True)],
)
def test_the_corpus_reader_refuses_before_any_read(tmp_path, monkeypatch, backend, passphrase, sealed) -> None:
    from mind_mem.encryption import EncryptionManager
    from mind_mem.storage import _corpus_parse_fn, iter_active_blocks

    ws = _workspace(tmp_path, backend)
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    if sealed:
        EncryptionManager(ws, GOOD).encrypt_file(path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", passphrase)
    opens: list[str] = []
    real_open = open
    monkeypatch.setattr("builtins.open", lambda f, *a, **k: opens.append(os.fspath(f)) or real_open(f, *a, **k))
    for call in (lambda: _corpus_parse_fn(ws, backend or "markdown", sources=["decisions/DECISIONS.md"]), lambda: iter_active_blocks(ws)):
        with pytest.raises(BlockStoreError) as caught:
            call()
        assert not isinstance(caught.value, ValueError) and repr(ws) in str(caught.value)
    assert path not in opens


def test_control_no_passphrase_on_the_markdown_backend_reads_plain(tmp_path, monkeypatch) -> None:
    from mind_mem.block_parser import parse_file
    from mind_mem.storage import _corpus_parse_fn
    from mind_mem.storage.corpus_files import sealed_refusing_reader

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = _workspace(tmp_path, None)
    read = _corpus_parse_fn(ws, "markdown")
    assert read is sealed_refusing_reader
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    assert read(path) == parse_file(path) != []
