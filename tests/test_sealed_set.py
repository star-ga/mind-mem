# Copyright 2026 STARGA, Inc.
"""The files that may be sealed are one closed set, and each door refuses every other file by name.

``encrypt_file`` took any file of the workspace. On the salt it answered ``encrypted: true``, and from then on no sealed
file of the workspace could be opened by any passphrase. The set is the one of ``encrypt_workspace``: ``.md`` below the
corpus folders, never through a link to another file.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

import pytest
from test_sealed_proposal_append import GOOD

from mind_mem import sealed_text
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.mcp.tools.encryption import decrypt_file, encrypt_file

TEXT = "# Decisions\n\n[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: the plank service uses plan 1\n"
NOT_CORPUS = (
    ".mind-mem-keys/salt",
    "mind-mem.json",
    "mind-mem-acl.json",
    ".mind-mem-index/recall.db",
    "memory/hash_chain_v2.db",
    "memory/evidence_chain.jsonl",
    "memory/notes.md",
    "decisions/OTHER.md.lock",
    "decisions/.mind-mem-keys/odd.md",
    "README.md",
)


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace with one sealed corpus file, its key folder and one file of each other kind."""
    root = tmp_path / "ws"
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    for rel in ("decisions/DECISIONS.md", "tasks/TASKS.md", *NOT_CORPUS[1:]):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(TEXT.encode())
    (root / ".mind-mem-index" / "recall.db").unlink()
    with contextlib.closing(sqlite3.connect(root / ".mind-mem-index" / "recall.db")) as db:
        db.execute("CREATE TABLE side (x)")
    (root / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
    EncryptionManager(str(root), GOOD).encrypt_file(str(root / "decisions" / "DECISIONS.md"))
    return root


def _opens(root: Path, rel: str = "decisions/DECISIONS.md") -> bool:
    return EncryptionManager(str(root), GOOD).decrypt_file(str(root / rel)) == TEXT.encode()


@pytest.mark.parametrize("door", [encrypt_file, decrypt_file], ids=["encrypt_file", "decrypt_file"])
@pytest.mark.parametrize("rel", NOT_CORPUS)
def test_a_file_that_is_not_corpus_is_refused_by_name(ws: Path, door, rel: str) -> None:
    before = _tree(ws)
    out = json.loads(door(str(ws / rel)))
    assert "encrypted" not in out and "plaintext_b64" not in out
    assert repr(rel) in out["error"] and "corpus" in out["error"], out
    assert _tree(ws) == before, "a refusal wrote something"
    assert _opens(ws)


#: Files that 5.0.4 sealed for anyone who asked, and files that a door of this version seals outside of the corpus folders.
ANYWHERE = (
    "memory/archive-2025.md",
    "memory/2025-01-02.md",
    "shared/intelligence/LEDGER.md",
    "summaries/daily/2025-01-02.md",
    "agents/coder/decisions/DECISIONS.md",
    "intelligence/applied/20260101-000000/APPLY_RECEIPT.md",
    "maintenance/tracked/notes.md",
    "handbook.md",
    "notes/odd.txt",
)


@pytest.mark.parametrize("rel", ANYWHERE)
def test_decrypt_file_opens_each_sealed_file_wherever_it_stands(ws: Path, rel: str) -> None:
    (ws / rel).parent.mkdir(parents=True, exist_ok=True)
    (ws / rel).write_bytes(TEXT.encode())
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / rel))
    sealed = (ws / rel).read_bytes()
    out = json.loads(decrypt_file(str(ws / rel)))
    assert base64.b64decode(out["plaintext_b64"]) == TEXT.encode() and (ws / rel).read_bytes() == sealed


def _by_encrypt_file(ws: Path) -> None:
    assert json.loads(encrypt_file(str(ws / "tasks" / "TASKS.md")))["encrypted"] is True


def _by_the_seal_run(ws: Path) -> None:
    assert encrypt_workspace(str(ws))["encrypted"]


def _by_an_append(ws: Path) -> None:
    """The seam seals the file that sealed text goes into, as a compaction does with the archive of a year."""
    key = sealed_text.sealed_key(str(ws / "decisions" / "DECISIONS.md"))
    for rel in ANYWHERE[:-1]:
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        with sealed_text.write_lock(str(ws / rel), seal_with=key):
            sealed_text.append_text(str(ws / rel), "a line\n", seal_with=key)


def _by_a_new_block(ws: Path) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore
    from mind_mem.governance_gate import get_gate

    for stand_in in ("hash_chain_v2.db", "evidence_chain.jsonl"):
        (ws / "memory" / stand_in).unlink()  # text of the fixture, no ledger
    block = {"_id": "INC-20260101-001", "Date": "2026-01-01", "Status": "active", "Statement": "the plank fell"}
    with get_gate(str(ws)).admit_proposal(proposal_id="P-1", content="[]", actor="t"):
        EncryptedBlockStore(str(ws), passphrase=GOOD).write_block(block)


@pytest.mark.parametrize("seal", [_by_encrypt_file, _by_the_seal_run, _by_an_append, _by_a_new_block])
def test_no_door_seals_a_file_that_decrypt_file_refuses(ws: Path, seal) -> None:
    before = {rel for rel, data in _tree(ws).items() if has_magic(data[:6])}
    seal(ws)
    new = {rel for rel, data in _tree(ws).items() if has_magic(data[:6])} - before
    assert new, "the door sealed nothing"
    for rel in new:
        assert "plaintext_b64" in json.loads(decrypt_file(str(ws / rel))), rel


def test_a_file_outside_the_workspace_is_refused(ws: Path, tmp_path: Path) -> None:
    other = tmp_path / "decisions" / "OTHER.md"
    other.parent.mkdir()
    other.write_text(TEXT, encoding="utf-8")
    assert "error" in json.loads(encrypt_file(str(other))) and "error" in json.loads(decrypt_file(str(other)))
    assert other.read_text(encoding="utf-8") == TEXT


def test_a_refusal_makes_no_key_folder(ws: Path) -> None:
    shutil.rmtree(ws / ".mind-mem-keys")
    assert "error" in json.loads(encrypt_file(str(ws / "mind-mem.json")))
    assert not (ws / ".mind-mem-keys").exists()


@pytest.mark.parametrize("rel", ["tasks/TASKS.md", "intelligence/applied/20260101-000000/APPLY_RECEIPT.md"])
def test_a_file_of_the_corpus_is_sealed_and_opened(ws: Path, rel: str) -> None:
    (ws / rel).parent.mkdir(parents=True, exist_ok=True)
    (ws / rel).write_bytes(TEXT.encode())
    assert json.loads(encrypt_file(str(ws / rel)))["encrypted"] is True
    assert has_magic((ws / rel).read_bytes()[:6]) and _opens(ws, rel)
    assert "plaintext_b64" in json.loads(decrypt_file(str(ws / rel)))


def test_the_seal_run_never_seals_through_a_link(ws: Path, tmp_path: Path) -> None:
    """A link in a corpus folder to the config, to the salt or to a file elsewhere: that file stays, and the run says so."""
    outside = tmp_path / "elsewhere.md"
    outside.write_text(TEXT, encoding="utf-8")
    shutil.rmtree(ws / "decisions" / ".mind-mem-keys")
    targets = [outside, ws / "mind-mem.json", ws / ".mind-mem-keys" / "salt"]
    try:
        for number, target in enumerate(targets):
            os.symlink(target, ws / "decisions" / f"link{number}.md")
        os.symlink(ws / "tasks" / "TASKS.md", ws / "decisions" / "inside.md")
    except OSError:
        pytest.skip("no symlinks here")
    before = [t.read_bytes() for t in targets]
    got = encrypt_workspace(str(ws))
    assert [t.read_bytes() for t in targets] == before
    assert (
        got["left_out"] == ["decisions/inside.md", *(f"decisions/link{n}.md" for n in range(3))]
        and _opens(ws)
        and _opens(ws, "tasks/TASKS.md")
    ), got
