# Copyright 2026 STARGA, Inc.
"""A staged proposal on a sealed proposal file: opened with its key and written back whole, sealed.

Before, the sink appended plain text after the sealed bytes: the file kept its
seal header and no longer decrypted, and every proposal in it was lost. Each
caller of the sink, the status rewrite and the resolver's batch now keep a
sealed file sealed and every proposal in it readable. A plain file is written
byte for byte as before. A sealed file with no usable key refuses with the
cause, and the file stays byte-equal. A kill before the replace leaves the file
as it was, and the temp file it leaves holds sealed bytes only.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mind_mem.encryption import _MAGIC, EncryptionManager, has_magic
from mind_mem.key_check import WorkspaceKeyError
from mind_mem.sealed_text import write_lock
from mind_mem.storage.refusal import StoreRefused

GOOD = "a-passphrase-long-enough-for-the-kdf"
OLD = "\n[P-20260101-001]\nProposalId: P-20260101-001\nType: edit\nStatus: staged\nStatement: an earlier proposal stays readable\n"
NEW = "\n[P-20261223-099]\nProposalId: P-20261223-099\nType: edit\nStatus: staged\nStatement: the new one\n"


def _seal(root: str, path: str) -> bytes:
    EncryptionManager(root, GOOD).encrypt_file(path)
    raw = Path(path).read_bytes()
    assert has_magic(raw[: len(_MAGIC)])
    return raw


def _opened(root: str, path: str) -> str:
    raw = Path(path).read_bytes()
    assert has_magic(raw[: len(_MAGIC)]), "the file is no longer sealed"
    return EncryptionManager(root, GOOD).decrypt_file(path).decode("utf-8")  # raises when the file does not decrypt


@pytest.fixture
def sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    return sealed_workspace(tmp_path, monkeypatch)


def sealed_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """A workspace on the encrypted backend whose proposal file holds one proposal and is sealed."""
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = tmp_path / "ws"
    (ws / "intelligence" / "proposed").mkdir(parents=True)
    (ws / "decisions").mkdir()
    (ws / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
    path = ws / "intelligence" / "proposed" / "EDITS_PROPOSED.md"
    path.write_text("# Proposed Edits\n" + OLD, encoding="utf-8")
    _seal(str(ws), str(path))
    return str(ws), str(path)


def test_the_sink_keeps_a_sealed_file_sealed_and_every_proposal_readable(sealed) -> None:
    from mind_mem.proposal_sink import stage_proposal_block

    ws, path = sealed
    with write_lock(path):  # the callers' order: the rotation lock, then the file's
        written = stage_proposal_block(path, NEW)
    text = _opened(ws, path)
    assert text == "# Proposed Edits\n" + OLD + written and "P-20261223-099" in written and "ProposedBy:" in written


def test_the_status_rewrite_keeps_a_sealed_file_sealed(sealed) -> None:
    from mind_mem.proposal_sink import write_proposal_status

    ws, path = sealed
    with write_lock(path):
        write_proposal_status(path, "P-20260101-001", "rejected", [("Reason", "a written reason")])
    text = _opened(ws, path)
    assert "Status: rejected\nReason: a written reason\n" in text and "an earlier proposal stays readable" in text


@pytest.mark.parametrize("how", ["no passphrase", "wrong passphrase"])
def test_with_no_usable_key_it_refuses_and_the_file_stays(sealed, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    from mind_mem.proposal_sink import stage_proposal_block, write_proposal_status

    ws, path = sealed
    before = Path(path).read_bytes()
    if how == "no passphrase":
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    else:
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "another-passphrase-long-enough-for-it")
    with pytest.raises(StoreRefused) as caught:
        stage_proposal_block(path, NEW)
    assert caught.value.cause == ("passphrase_missing" if how == "no passphrase" else "decrypt_failed")
    with pytest.raises(StoreRefused):
        write_proposal_status(path, "P-20260101-001", "rejected")
    assert Path(path).read_bytes() == before


def test_a_sealed_file_on_the_markdown_backend_with_no_passphrase_refuses(sealed, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.proposal_sink import stage_proposal_block

    ws, path = sealed
    Path(ws, "mind-mem.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    before = Path(path).read_bytes()
    with pytest.raises(StoreRefused) as caught:
        stage_proposal_block(path, NEW)
    assert caught.value.cause == "passphrase_missing" and Path(path).read_bytes() == before


@pytest.mark.parametrize("ending", ["\n", ""], ids=["ends-with-a-break", "ends-mid-line"])
def test_a_plain_file_is_written_byte_for_byte_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str) -> None:
    from mind_mem.proposal_sink import stage_proposal_block, stamped_block

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    path = tmp_path / "EDITS_PROPOSED.md"
    start = ("# Proposed Edits\n" + OLD).rstrip("\n") + ending
    path.write_text(start, encoding="utf-8")
    written = stage_proposal_block(str(path), NEW)
    expected = start + ("\n" if ending == "" else "") + stamped_block(NEW)
    assert path.read_bytes() == expected.encode("utf-8") and written == expected[len(start) :]


_KILL = """
import os, sys
sys.path[:0] = [{src!r}]
os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"] = {good!r}
import mind_mem.encryption as encryption
def killed(*a, **k):
    os._exit(9)  # the process ends between the temp file and the replace
encryption.replace_file = killed
from mind_mem.proposal_sink import stage_proposal_block
from mind_mem.sealed_text import write_lock
with write_lock({path!r}):
    stage_proposal_block({path!r}, {new!r})
"""


def test_a_kill_before_the_replace_leaves_the_file_and_a_sealed_temp_file(sealed) -> None:
    ws, path = sealed
    before = Path(path).read_bytes()
    src = str(Path(__file__).resolve().parents[1] / "src")
    code = _KILL.format(src=src, good=GOOD, path=path, new=NEW)
    done = subprocess.run([sys.executable, "-c", code], cwd=ws, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 9, done.stderr
    assert Path(path).read_bytes() == before
    left = [p for p in Path(path).parent.iterdir() if p.name.startswith(".enc-") and p.name.endswith(".tmp")]
    assert len(left) == 1 and has_magic(left[0].read_bytes()[: len(_MAGIC)]), left
    assert b"the new one" not in left[0].read_bytes() and b"earlier proposal" not in left[0].read_bytes()


def test_the_resolver_batch_keeps_a_sealed_file_sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_conflict_resolver_id_counter import _proposed_path, _resolution, _workspace

    from mind_mem.conflict_resolver import generate_resolution_proposals

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path)
    assert generate_resolution_proposals(ws, [_resolution(1)]) == 1
    path = str(_proposed_path(ws))
    _seal(ws, path)
    assert generate_resolution_proposals(ws, [_resolution(2)]) == 1
    text = _opened(ws, path)
    assert text.count("[R-") == 2 and text.count("Advisory: true") == 2


def _stage_supersede(tmp_path: Path) -> tuple[str, str, Any]:
    from test_apply_rollback_rows import _propose_mode, _seed

    from mind_mem.apply_engine import SUPERSEDE_PROPOSAL_FILE, stage_supersede_decision
    from mind_mem.init_workspace import init

    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    _propose_mode(ws)
    _seed(ws, [("D-20260101-001", "The alpha service uses plan 1."), ("D-20260101-002", "The bravo service uses plan 2.")])

    def stage(target: str) -> str:
        return stage_supersede_decision(
            ws, target=target, statement=f"{target} now uses plan nine.", rationale="a rationale text", tags=["x"]
        )

    stage("D-20260101-001")
    return ws, os.path.join(ws, SUPERSEDE_PROPOSAL_FILE), stage


def test_a_supersede_on_a_sealed_proposal_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws, path, stage = _stage_supersede(tmp_path)
    _seal(ws, path)
    proposal = stage("D-20260101-002")
    text = _opened(ws, path)
    assert proposal["ProposalId"] in text and text.count("ProposalId: ") == 2 and proposal["_record_digest"]


def test_a_lint_repair_on_a_sealed_proposal_file(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_lint_autofix import FIXED_NOW, _by_rule, _make_ws

    from mind_mem.lint import RULE_STALE_DATE
    from mind_mem.lint_autofix import PROPOSAL_FILE, lint_autofix

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _make_ws()
    path = os.path.join(ws, PROPOSAL_FILE)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(OLD)
    _seal(ws, path)
    proposal_id = lint_autofix(ws, _by_rule(ws)[RULE_STALE_DATE].finding_id, now=FIXED_NOW)
    text = _opened(ws, path)
    assert f"ProposalId: {proposal_id}" in text and "an earlier proposal stays readable" in text


def test_a_slot_update_on_a_sealed_proposal_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_m4_closed_set_slots import _decl, _workspace

    from mind_mem.closed_slots import PROPOSAL_FILE, stage_slot_update

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _workspace(tmp_path, declarations=_decl())
    path = os.path.join(str(ws), PROPOSAL_FILE)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(OLD)
    _seal(str(ws), path)
    staged = stage_slot_update(str(ws), "profile", "status", "active", rationale="the profile is active")
    text = _opened(str(ws), path)
    assert staged["status"] == "staged" and f"ProposalId: {staged['proposal_id']}" in text and "an earlier proposal stays readable" in text


def test_an_import_release_on_a_sealed_proposal_file(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_importers_quarantine import FIXED_NOW, VAULT, _governed_ws

    from mind_mem.importers import run_import
    from mind_mem.importers.quarantine import RELEASE_PROPOSAL_FILE, propose_import_release

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = _governed_ws()
    result = run_import(ws, "markdown", VAULT)
    path = os.path.join(ws, RELEASE_PROPOSAL_FILE)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(OLD)
    _seal(ws, path)
    proposal_id = propose_import_release(ws, result.block_ids, system="markdown", batch=result.batch, now=FIXED_NOW)
    text = _opened(ws, path)
    assert f"ProposalId: {proposal_id}" in text and "an earlier proposal stays readable" in text


def test_a_scan_proposal_on_a_sealed_proposal_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_intel_scan import TestE2EProposalToApply

    from mind_mem.intel_scan import IntelReport, generate_proposals

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    TestE2EProposalToApply()._scaffold_workspace(ws)
    contradictions = [
        {
            "sig1": {
                "decision": "D-20260214-001",
                "sig": {
                    "id": "CS-010",
                    "axis": {"key": "db"},
                    "modality": "must",
                    "predicate": "use",
                    "object": "PostgreSQL",
                    "priority": 5,
                },
            },
            "sig2": {
                "decision": "D-20260214-002",
                "sig": {"id": "CS-011", "axis": {"key": "db"}, "modality": "must", "predicate": "use", "object": "MySQL", "priority": 3},
            },
            "severity": "critical",
            "reason": "competing hard requirements on axis=db",
        }
    ]
    sealed_paths = []
    for name in ("DECISIONS_PROPOSED.md", "TASKS_PROPOSED.md", "EDITS_PROPOSED.md"):
        path = os.path.join(ws, "intelligence", "proposed", name)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(OLD)
        _seal(ws, path)
        sealed_paths.append(path)
    count = generate_proposals(contradictions, [], ws, {"mode": "propose", "counters": {}}, IntelReport())
    texts = [_opened(ws, p) for p in sealed_paths]
    assert count >= 1 and all("an earlier proposal stays readable" in t for t in texts)
    assert sum(t.count("ProposalId: ") for t in texts) == 3 + count


def test_a_sealed_file_that_ends_mid_line_gets_a_line_break_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.proposal_sink import stage_proposal_block

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = tmp_path / "ws"
    (ws / "intelligence" / "proposed").mkdir(parents=True)
    path = ws / "intelligence" / "proposed" / "EDITS_PROPOSED.md"
    path.write_text(("# Proposed Edits\n" + OLD).rstrip("\n"), encoding="utf-8")
    _seal(str(ws), str(path))
    with write_lock(str(path)):
        written = stage_proposal_block(str(path), NEW)
    text = _opened(str(ws), str(path))
    assert written.startswith("\n\n[P-20261223-099]") and "stays readable\n\n[P-20261223-099]" in text


def test_a_cipher_that_does_not_open_its_own_output_leaves_the_file_byte_equal(sealed, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.encryption import EncryptionManager as Manager
    from mind_mem.proposal_sink import stage_proposal_block

    before = Path(sealed[1]).read_bytes()
    real = Manager.encrypt
    monkeypatch.setattr(Manager, "encrypt", lambda self, data: real(self, data + b"changed on the way"))
    with write_lock(sealed[1]), pytest.raises(ValueError, match="do not open to the text") as caught:
        stage_proposal_block(sealed[1], NEW)
    assert not isinstance(caught.value, WorkspaceKeyError)
    assert Path(sealed[1]).read_bytes() == before


def test_a_sealed_write_that_does_not_read_back_as_written_raises(sealed, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import encryption
    from mind_mem.proposal_sink import stage_proposal_block

    real = encryption._replace_corpus_file
    other = EncryptionManager(sealed[0], GOOD).encrypt(b"other text on the disk")
    monkeypatch.setattr(encryption, "_replace_corpus_file", lambda path, data: real(path, other))
    with write_lock(sealed[1]), pytest.raises(ValueError, match="did not read back as written"):
        stage_proposal_block(sealed[1], NEW)


def _daily(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path, Path]:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    (ws / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
    archive = ws / "memory" / "archive-2020.md"
    archive.write_text("\n# 2020-01-01\n\nan earlier day stays readable\n---\n", encoding="utf-8")
    _seal(str(ws), str(archive))
    log = ws / "memory" / "2020-01-02.md"
    log.write_text("the day being archived\n", encoding="utf-8")
    return str(ws), archive, log


def test_the_compaction_archive_append_keeps_a_sealed_archive_sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.compaction import cleanup_daily_logs

    ws, archive, log = _daily(tmp_path, monkeypatch)
    assert cleanup_daily_logs(ws, days=30) == ["Archived 2020-01-02.md -> archive-2020.md"]
    text = _opened(ws, str(archive))
    assert "an earlier day stays readable" in text and "\n# 2020-01-02\n\nthe day being archived\n\n---\n" in text and not log.exists()


def test_the_compaction_archive_with_no_key_refuses_and_keeps_both_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.compaction import cleanup_daily_logs

    ws, archive, log = _daily(tmp_path, monkeypatch)
    before = archive.read_bytes()
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    with pytest.raises(StoreRefused):
        cleanup_daily_logs(ws, days=30)
    assert archive.read_bytes() == before and log.read_text(encoding="utf-8") == "the day being archived\n"


def test_a_sealed_daily_log_goes_into_the_archive_as_its_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.compaction import cleanup_daily_logs

    ws, archive, log = _daily(tmp_path, monkeypatch)
    _seal(ws, str(log))
    assert cleanup_daily_logs(ws, days=30) == ["Archived 2020-01-02.md -> archive-2020.md"]
    assert "\n# 2020-01-02\n\nthe day being archived\n\n---\n" in _opened(ws, str(archive)) and not log.exists()
