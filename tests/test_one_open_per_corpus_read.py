"""Each corpus reader opens a file once and parses the bytes it looked at.

The reader of a store that cannot decrypt, the encrypted store's own reader
and the walk that leaves sealed files out each read the first bytes of a file
to see whether it is sealed, and then opened the file again to parse it. A
seal between the two opens made a plain file read as a file with no block, so
a search answered "nothing found" where it had to give the blocks or refuse.
Each reader now reads the bytes once, looks at their header and parses those
bytes, so a plain file costs one open again.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem import file_share
from mind_mem.encryption import EncryptionManager

PASSPHRASE = "one-open-test-passphrase"
BLOCK = "[D-20260601-001]\nStatement: the decision stands\nStatus: active\nDate: 2026-06-01\n\n---\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    root = tmp_path / "ws"
    (root / "decisions").mkdir(parents=True)
    (root / "mind-mem.json").write_text(json.dumps({"block_store": {"backend": "encrypted"}}), encoding="utf-8")
    (root / "decisions" / "DECISIONS.md").write_text(BLOCK, encoding="utf-8")
    EncryptionManager(str(root), PASSPHRASE)  # the keys
    return root


def _everywhere(monkeypatch: pytest.MonkeyPatch, name: str, value: Any) -> None:
    """Replace *name* in ``file_share`` and in each module that took its own reference to it."""
    from mind_mem import block_parser, block_store_encrypted

    for module in (file_share, block_parser, block_store_encrypted):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)


def _readers(ws: Path) -> dict[str, Callable[[str], list[dict[str, Any]]]]:
    from mind_mem.block_store_encrypted import EncryptedBlockStore
    from mind_mem.sealed_index import parse_unless_sealed
    from mind_mem.storage import corpus_store
    from mind_mem.storage.corpus_files import sealed_refusing_reader

    store = corpus_store(str(ws))
    assert isinstance(store, EncryptedBlockStore)
    return {
        "sealed_refusing_reader": sealed_refusing_reader,
        "encrypted store": store._parse_maybe_encrypted,
        "parse_unless_sealed": lambda p: parse_unless_sealed(p, sealed_refusing_reader),
    }


@pytest.mark.parametrize("reader", ["sealed_refusing_reader", "encrypted store", "parse_unless_sealed"])
def test_a_plain_file_is_opened_once(ws: Path, monkeypatch: pytest.MonkeyPatch, reader: str) -> None:
    path = str(ws / "decisions" / "DECISIONS.md")
    read = _readers(ws)[reader]
    opens: list[str] = []
    real_bytes, real_text = file_share.open_bytes, file_share.open_text
    _everywhere(monkeypatch, "open_bytes", lambda p, *a, **k: (opens.append("rb"), real_bytes(p, *a, **k))[1])
    _everywhere(monkeypatch, "open_text", lambda p, *a, **k: (opens.append("r"), real_text(p, *a, **k))[1])
    blocks = read(path)
    assert [b["_id"] for b in blocks] == ["D-20260601-001"] and opens == ["rb"], opens


@pytest.mark.parametrize("reader", ["sealed_refusing_reader", "encrypted store", "parse_unless_sealed"])
def test_a_seal_right_after_the_first_open_never_reads_as_no_block(ws: Path, monkeypatch: pytest.MonkeyPatch, reader: str) -> None:
    path = str(ws / "decisions" / "DECISIONS.md")
    read = _readers(ws)[reader]
    real = file_share.open_bytes
    sealed: list[bool] = []

    @contextlib.contextmanager
    def then_seal(p: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
        with real(p, *args, **kwargs) as handle:
            yield handle
        if str(p) == path and not sealed:  # the file is sealed as soon as its first open closes
            sealed.append(True)
            EncryptionManager(str(ws), PASSPHRASE).encrypt_file(path)

    _everywhere(monkeypatch, "open_bytes", then_seal)
    try:
        blocks = read(path)
    except Exception as exc:  # a refusal is an answer; an empty list is not
        assert type(exc).__name__ in ("StoreRefused", "BlockStoreError"), exc
        return
    assert [b["_id"] for b in blocks] == ["D-20260601-001"]  # the bytes that were looked at, parsed


def test_a_build_with_no_change_reads_each_plain_file_once_to_parse_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sqlite_index import build_index

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    root = tmp_path / "plain"
    (root / "decisions").mkdir(parents=True)
    for n in range(5):
        (root / "decisions" / f"D{n}.md").write_text(BLOCK.replace("001]", f"00{n + 1}]"), encoding="utf-8")
    build_index(str(root), incremental=False)
    opened: list[str] = []
    real = file_share.open_bytes
    _everywhere(monkeypatch, "open_bytes", lambda p, *a, **k: (opened.append(str(p)), real(p, *a, **k))[1])
    build_index(str(root), incremental=True)
    reads = [p for p in opened if p.endswith(".md") and "/decisions/D" in p]
    assert sorted(reads) == sorted(str(root / "decisions" / f"D{n}.md") for n in range(5)), reads  # the sealed count asks no second look
