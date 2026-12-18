"""The lazy corpus reader of recall's corpus load (``storage.corpus_reader``).

No key appears here: a sealed file is the encryption marker followed by bytes
that only the decrypting reader would read, and that reader is replaced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mind_mem.block_create import BlockStoreError
from mind_mem.block_parser import parse_file
from mind_mem.encryption import _MAGIC
from mind_mem.init_workspace import init
from mind_mem.storage import corpus_reader
from mind_mem.storage.corpus_reader import lazy_corpus_parse_fn

PLAIN = "[D-LAZY-1]\nType: Decision\nStatement: lazy reader plaintext\nStatus: active\n\n"


def _files(tmp_path: Path) -> tuple[str, str]:
    plain = tmp_path / "plain.md"
    plain.write_text(PLAIN, encoding="utf-8")
    sealed = tmp_path / "sealed.md"
    sealed.write_bytes(_MAGIC + b"\x00sealed-bytes")
    return str(plain), str(sealed)


def test_markdown_backend_reads_a_plain_file_as_parse_file_does(tmp_path: Path) -> None:
    plain, _sealed = _files(tmp_path)
    crlf = tmp_path / "crlf.md"
    crlf.write_bytes(PLAIN.replace("\n", "\r\n").encode("utf-8") + b"\xff\n")
    read = lazy_corpus_parse_fn(str(tmp_path), "markdown")
    for path in (plain, str(crlf)):
        assert read(path) == parse_file(path)


def test_markdown_backend_refuses_a_sealed_file(tmp_path: Path) -> None:
    # parse_file reads ciphertext as an empty document; the reply must be the refusal instead.
    _plain, sealed = _files(tmp_path)
    assert parse_file(sealed) == []
    with pytest.raises(BlockStoreError, match="sealed corpus file"):
        lazy_corpus_parse_fn(str(tmp_path), "markdown")(sealed)


def test_plaintext_files_build_no_decrypting_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_workspace: str) -> None:
        raise AssertionError("the decrypting reader was built for a plaintext corpus")

    monkeypatch.setattr(corpus_reader, "decrypting_reader", boom)
    plain, _sealed = _files(tmp_path)
    read = lazy_corpus_parse_fn(str(tmp_path), "encrypted")
    assert [b["_id"] for b in read(plain)] == ["D-LAZY-1"]


def test_the_first_sealed_file_builds_the_reader_once_and_later_files_use_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []
    seen: list[str] = []

    def fake(workspace: str):
        built.append(workspace)
        return lambda path: seen.append(path) or [{"_id": "D-SEALED-1"}]

    monkeypatch.setattr(corpus_reader, "decrypting_reader", fake)
    plain, sealed = _files(tmp_path)
    read = lazy_corpus_parse_fn(str(tmp_path), "encrypted")
    assert read(plain)[0]["_id"] == "D-LAZY-1" and not built
    assert read(sealed) == [{"_id": "D-SEALED-1"}] and read(plain) == [{"_id": "D-SEALED-1"}]
    assert built == [str(tmp_path)] and seen == [sealed, plain]


def test_a_sealed_file_without_a_passphrase_is_an_error_not_an_empty_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    _plain, sealed = _files(tmp_path)
    with pytest.raises(BlockStoreError, match="MIND_MEM_ENCRYPTION_PASSPHRASE"):
        lazy_corpus_parse_fn(str(tmp_path), "encrypted")(sealed)
    assert not issubclass(BlockStoreError, ValueError), "the corpus walk would skip the error as one bad file"


def test_recall_over_a_sealed_workspace_without_a_passphrase_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The scan leg refuses to report a sealed corpus as an empty one."""
    from mind_mem._recall_core import recall

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config["block_store"] = {"backend": "encrypted"}
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / "decisions" / "DECISIONS.md").write_bytes(_MAGIC + b"\x00sealed-bytes")
    with pytest.raises(BlockStoreError):
        recall(str(ws), "lazy reader", limit=5)
