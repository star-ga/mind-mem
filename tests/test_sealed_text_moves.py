"""Text moved between files keeps its seal, and a sealed file that cannot be read says why in public words.

A sealed daily log seals the archive it goes into; a sealed CRLF file reads like its plain twin; a sealed file that
decrypts but holds no UTF-8 text, or that cannot be read, refuses in words of its own that name no full path.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_sealed_proposal_append import GOOD, NEW, _opened, _seal, sealed_workspace

from mind_mem.encryption import EncryptionManager
from mind_mem.storage.refusal import StoreRefused


@pytest.fixture
def sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    return sealed_workspace(tmp_path, monkeypatch)


def test_a_sealed_file_that_is_not_utf8_has_its_own_words(sealed) -> None:
    from mind_mem.proposal_sink import stage_proposal_block

    manager = EncryptionManager(sealed[0], GOOD)
    manager.put(sealed[1], manager.record_for(sealed[1], b"\xff\xfe not text"), Path(sealed[1]).read_bytes())
    with pytest.raises(StoreRefused, match="not UTF-8 text") as info:
        stage_proposal_block(sealed[1], NEW)
    assert "may be wrong" not in str(info.value) and info.value.cause == "decrypt_failed"


def test_a_read_error_names_no_full_path(sealed, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.encryption import EncryptionManager as Manager
    from mind_mem.proposal_sink import stage_proposal_block

    def denied(self, path):
        raise PermissionError(13, "Permission denied", os.path.abspath(path))

    monkeypatch.setattr(Manager, "decrypt_file", denied)
    with pytest.raises(StoreRefused) as info:
        stage_proposal_block(sealed[1], NEW)
    assert os.path.dirname(os.path.abspath(sealed[1])) not in str(info.value) and "PermissionError" in str(info.value)


def test_a_sealed_crlf_file_rewrites_like_its_plain_twin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.proposal_sink import write_proposal_status
    from mind_mem.sealed_text import text_of

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    body = "# Proposed\r\n\r\n[P-20261223-001]\r\nProposalId: P-20261223-001\r\nProposedBy: anonymous\r\nType: edit\r\nStatus: staged\r\n"
    texts, first = [], []
    for side in ("plain", "sealed"):
        ws = tmp_path / side
        (ws / "intelligence" / "proposed").mkdir(parents=True)
        (ws / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
        path = ws / "intelligence" / "proposed" / "EDITS_PROPOSED.md"
        path.write_bytes(body.encode())
        if side == "sealed":
            _seal(str(ws), str(path))
        first.append(text_of(str(path)))  # what the id scan and the backlog count read
        write_proposal_status(str(path), "P-20261223-001", "rejected", [("Reason", "a reason here")])
        landed = _opened(str(ws), str(path)) if side == "sealed" else path.read_bytes().decode().replace(os.linesep, "\n")
        texts.append(landed)  # the plain file has the line ends of the system
        assert text_of(str(path)).count("ProposalId: P-20261223-001\n") == 1
    assert first[0] == first[1] and "\r" not in first[1]
    assert texts[0] == texts[1] and "Status: rejected" in texts[1]


TOKEN = b"tok-9f3a2c-private"


def _memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archive_text: str | None) -> tuple[str, Path, Path]:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    (ws / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
    archive = ws / "memory" / "archive-2020.md"
    if archive_text is not None:
        archive.write_text(archive_text, encoding="utf-8")
    log = ws / "memory" / "2020-01-02.md"
    log.write_text("the sealed day " + TOKEN.decode() + "\n", encoding="utf-8")
    _seal(str(ws), str(log))
    return str(ws), archive, log


def _token_files(ws: str) -> list[str]:
    return [p.name for p in Path(ws, "memory").iterdir() if p.is_file() and TOKEN in p.read_bytes()]


@pytest.mark.parametrize("archive_text", [None, "\n# 2020-01-01\n\nan earlier plain day\n---\n"], ids=["missing", "plain"])
def test_a_sealed_daily_log_seals_a_missing_or_plain_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archive_text) -> None:
    from mind_mem.compaction import cleanup_daily_logs

    ws, archive, log = _memory(tmp_path, monkeypatch, archive_text)
    assert cleanup_daily_logs(ws, days=30) == ["Archived 2020-01-02.md -> archive-2020.md"]
    text = _opened(ws, str(archive))
    assert ("an earlier plain day" in text) == (archive_text is not None) and TOKEN.decode() in text and not log.exists()
    assert _token_files(ws) == []


def test_two_logs_of_which_one_is_sealed_leave_no_plain_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.compaction import cleanup_daily_logs

    ws, archive, _log = _memory(tmp_path, monkeypatch, None)
    Path(ws, "memory", "2020-01-01.md").write_text("a plain earlier day\n", encoding="utf-8")
    assert len(cleanup_daily_logs(ws, days=30)) == 2
    text = _opened(ws, str(archive))
    assert "a plain earlier day" in text and TOKEN.decode() in text and _token_files(ws) == []


def test_a_sealed_log_with_no_key_and_a_plain_archive_refuses_and_keeps_both(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.compaction import cleanup_daily_logs

    ws, archive, log = _memory(tmp_path, monkeypatch, "\n# 2020-01-01\n\nan earlier plain day\n---\n")
    before = (archive.read_bytes(), log.read_bytes())
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    with pytest.raises(StoreRefused):
        cleanup_daily_logs(ws, days=30)
    assert (archive.read_bytes(), log.read_bytes()) == before
