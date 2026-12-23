# Copyright 2026 STARGA, Inc.
"""A workspace with every corpus, proposal and daily-log file sealed, and its plain twin copied before the seal.

A door gives the same answer on both. :func:`answer` runs one door in this process and gives its return value or its
printed text, with the names that differ by construction (the folder, times, digests) replaced.
"""

from __future__ import annotations

import contextlib
import datetime
import io
import json
import os
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

PASSPHRASE = "twin-doors-passphrase"
#: In the text of a daily log and of a task title, and in no id: a byte search for it finds the text of a sealed file.
TOKEN = "quorumwharf"
LIVE, TARGET, CITED = "D-20260101-001", "D-20260101-002", "D-20260101-777"
IMPORTED = "IMP-abc-001"
TODAY = datetime.date.today().isoformat()
FOLDERS = ("decisions", "tasks", "entities", "intelligence", "memory", "summaries")
FACT = f"The index rollout of {TOKEN} is a repeated fact."
_TASK = "\n[T-20250101-{n}]\nTitle: {title}\nDate: 2025-01-01\nStatus: {status}\nPriority: P1\nStatement: Ship the alpha service.\n\n---\n"
_OLD_SIGNAL = "\n[SIG-20200101-001]\nDate: 2020-01-01\nStatus: resolved\nExcerpt: old\n"
_SIGNAL = f"\n[SIG-{TODAY.replace('-', '')}-001]\nDate: {TODAY}\nStatus: pending\nType: decision\nExcerpt: use the rocketbox now\n"
_PROPOSAL = (
    f"\n[P-20260101-001]\nProposalId: P-20260101-001\nType: edit\nTargetBlock: {LIVE}\nRisk: low\nEvidence:\n- {TOKEN}\n"
    f"Rollback: restore_snapshot\nOps:\n- op: set_status\n  file: decisions/DECISIONS.md\n  target: {LIVE}\n  status: revoked\n"
    "Fingerprint: 0011223344556677\nStatus: staged\n"
)
_LOG = f"# log\n\nWe decided to use sqlite for the {TOKEN} index going forward.\nhttps://github.com/acme/zephyrkit is new.\n{FACT}\n"
_DAYS_AGO = [(datetime.date.today() - datetime.timedelta(days=n)).isoformat() for n in (1, 2)]
_TEXT = {
    "tasks/TASKS.md": _TASK.format(n="001", title=f"Ship {TOKEN}", status="done")
    + _TASK.format(n="002", title=f"Blocked {TOKEN}", status="blocked"),
    "intelligence/SIGNALS.md": _OLD_SIGNAL + _SIGNAL,
    "intelligence/CONTRADICTIONS.md": f"\n[C-20260101-001]\nDate: 2026-01-01\nStatus: open\nObjects: {LIVE}, {TARGET}\n",
    "intelligence/BRIEFINGS.md": f"\n# An old briefing\nabout {TOKEN}\n",
    "intelligence/proposed/EDITS_PROPOSED.md": _PROPOSAL,
    "entities/people.md": "\n[PER-ALICE]\nType: Person\nName: Alice\nStatus: active\nStatement: Alice owns alpha.\n",
    "memory/IMPORTED.md": f"\n[{IMPORTED}]\nStatus: quarantined\nStatement: An imported fact.\nDate: 2026-01-01\n",
    f"memory/{TODAY}.md": _LOG,
    **{f"memory/{day}.md": f"# log\n\n{FACT}\n" for day in _DAYS_AGO},
}


def _decision(block_id: str, statement: str) -> dict[str, Any]:
    fixed = {"Date": "2026-01-01", "Status": "active", "Type": "decision", "Scope": "global", "Rationale": "seed", "Supersedes": "none"}
    return {"_id": block_id, "Statement": statement, **fixed, "Tags": "seed", "Sources": ["seed"]}


def make(root: Path) -> tuple[Path, Path]:
    """The sealed workspace and its plain twin under *root*. The passphrase is set in the environment by the caller."""
    from mind_mem.encryption import EncryptionManager
    from mind_mem.governance_gate import get_gate
    from mind_mem.init_workspace import init
    from mind_mem.storage import get_block_store

    ws, plain = root / "sealed" / "ws", root / "plain" / "ws"
    ws.mkdir(parents=True)
    with contextlib.redirect_stdout(io.StringIO()):
        init(str(ws), backend="encrypted")
    store = get_block_store(str(ws))
    for block in (_decision(LIVE, "The alpha service uses plan 1."), _decision(TARGET, f"The bravo service uses plan 2, see {CITED}.")):
        with get_gate(str(ws)).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(block)
    for rel, text in _TEXT.items():
        with open(ws / rel, "a", encoding="utf-8") as handle:
            handle.write(text)
    shutil.copytree(ws, plain, symlinks=True)
    manager = EncryptionManager(str(ws), PASSPHRASE)
    for path in ws.rglob("*.md"):
        if path.relative_to(ws).parts[0] in FOLDERS:
            manager.encrypt_file(str(path))
    return ws, plain


def without_key(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sealed workspace on the ``markdown`` backend with no passphrase: no store of it opens a sealed file."""
    from mind_mem.spec_binding import SpecBindingManager

    config = ws / "mind-mem.json"
    settings = {**json.loads(config.read_text(encoding="utf-8")), "block_store": {"backend": "markdown"}}
    config.write_text(json.dumps(settings), encoding="utf-8")
    SpecBindingManager(str(config)).rebind(str(config))
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")


def fixed(text: str, ws: Path) -> str:
    """*text* with the folder, the times and the digests replaced."""
    text = text.replace(str(ws.parent), "<ROOT>")
    text = re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(\+00:00|Z)?", "<TIME>", text)
    return re.sub(r"[0-9a-f]{12,}", "<HEX>", text)


def answer(door: Callable[[str], Any], ws: Path) -> str:
    """What *door* returns and prints on *ws*, with an exit code when it exits, made comparable by :func:`fixed`."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            got = repr(door(str(ws)))
        except SystemExit as stop:
            got = f"exit {stop.code}"
    return fixed(f"{got}\n{out.getvalue()}", ws)


def cli(module: str, *argv: str) -> Callable[[str], Any]:
    """The door ``python -m mind_mem.<module>``; ``$WS`` in *argv* is the workspace."""

    def run(ws: str) -> Any:
        import importlib

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "argv", [module, *(arg.replace("$WS", ws) for arg in argv)])
            return importlib.import_module(f"mind_mem.{module}").main()

    return run


def plain_files_with(ws: Path, token: str) -> list[str]:
    """Each file under *ws* whose bytes hold *token*."""
    held = (p for p in ws.rglob("*") if p.is_file() and token.encode() in p.read_bytes())
    return sorted(p.relative_to(ws).as_posix() for p in held)


def sealed_text(ws: Path, rel: str) -> str:
    """The text of the sealed file *rel*, opened with the key of the workspace; an assertion fails when it is not sealed."""
    from mind_mem.encryption import EncryptionManager, has_magic

    assert has_magic((ws / rel).read_bytes()), f"{rel} is plain on disk"
    return EncryptionManager(str(ws), os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"]).decrypt_file(str(ws / rel)).decode("utf-8")


@pytest.fixture(scope="session")
def twin_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sealed-twin")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
        patch.setenv("MIND_MEM_SCOPE", "admin")
        make(root)
    return root


@pytest.fixture
def twins(twin_template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A fresh copy of the sealed workspace and of its plain twin, with the passphrase set."""
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    for side in ("sealed", "plain"):
        shutil.copytree(twin_template / side, tmp_path / side, symlinks=True)
    return tmp_path / "sealed" / "ws", tmp_path / "plain" / "ws"
