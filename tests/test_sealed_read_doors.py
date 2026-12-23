# Copyright 2026 STARGA, Inc.
"""A door that reads the text of a corpus file or a daily log gives the answer of the plain twin on a sealed workspace.

These doors opened the file as text: on a sealed file they raised ``UnicodeDecodeError``, counted an error, or listed
the sealed bytes as text. Each door runs on both copies and the answers are compared. A file that a door makes from the
text of a sealed one is sealed too. With no key each door refuses with the cause, and never answers "nothing found".
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _sealed_twin import (  # noqa: F401  (fixtures)
    FACT,
    IMPORTED,
    LIVE,
    TODAY,
    TOKEN,
    answer,
    cli,
    plain_files_with,
    sealed_text,
    twin_template,
    twins,
    without_key,
)

from mind_mem.storage.refusal import StoreRefused


def _append_signal(ws: str) -> Any:
    from mind_mem.capture import append_signals

    signal = {"line": 1, "type": "decision", "text": "use the delta plan", "pattern": "x", "confidence": "high", "priority": "P1"}
    return append_signals(ws, [{**signal, "structure": {}}], TODAY), _ids(ws, "SIG-")


def _ids(ws: str, prefix: str) -> list[str]:
    from mind_mem.storage import get_block_store

    return sorted(str(b["_id"]) for b in get_block_store(ws).get_all() if str(b["_id"]).startswith(prefix))


def _release(ws: str) -> Any:
    from mind_mem.importers.quarantine import propose_import_release

    return propose_import_release(ws, block_ids=[IMPORTED], system="files", batch="b1", corpus_file="memory/IMPORTED.md")


def _scan_log(ws: str) -> Any:
    from mind_mem.capture import scan_log

    return scan_log(f"{ws}/memory/{TODAY}.md")


def _bootstrap_logs(ws: str) -> Any:
    import io

    from mind_mem.bootstrap_corpus import _phase_logs

    mined: list[str] = []
    return _phase_logs(ws, dry_run=True, entity_text=mined, out=io.StringIO()), sorted(mined)


def _vault(ws: str) -> Any:
    from mind_mem.agent_bridge import VaultBridge

    return sorted((b.relative_path, b.block_id, b.title, b.body) for b in VaultBridge(ws).scan())


def _vault_folder(ws: str) -> Any:
    from mind_mem.agent_bridge import VaultBridge

    return sorted((b.relative_path, b.body) for b in VaultBridge(f"{ws}/tasks").scan())


#: Door -> how it runs, and a text that its answer on the plain twin holds (so the door did its work).
DOORS: dict[str, tuple[Callable[[str], Any], str]] = {
    "capture.append_signals": (_append_signal, "(1, ["),
    "capture.scan_log": (_scan_log, TOKEN),
    "mind-mem-capture": (cli("capture", "$WS"), "1 new signals"),
    "mind-mem-capture --scan-all": (cli("capture", "$WS", "--scan-all"), "scanned 3 log(s)"),
    "import release": (_release, "P-"),
    "mind-mem-bootstrap, the logs": (_bootstrap_logs, TOKEN),
    "mind-mem-validate": (cli("validate_py", "$WS"), "V2.9"),
    "mind-mem-scan": (cli("intel_scan", "$WS"), f"Blocked {TOKEN}"),
    "dream cycle": (cli("dream_cycle", "$WS"), "Consolidation: 1"),
    "dream cycle, stale": (cli("dream_cycle", "$WS", "--pass", "stale_detection", "--stale-days", "-1"), "stale_detection: "),
    "dream cycle, citations": (cli("dream_cycle", "$WS", "--pass", "citation_repair"), "D-20260101-777"),
    "dream cycle, entities": (cli("dream_cycle", "$WS", "--pass", "entity_discovery"), "entity_discovery: "),
    "dream cycle, consolidation": (cli("dream_cycle", "$WS", "--pass", "consolidation"), FACT),
    "entity ingest": (cli("entity_ingest", "$WS", "--dry-run"), "zephyrkit"),
    "entity ingest, a named file": (cli("entity_ingest", "$WS", "--dry-run", "--source", f"$WS/memory/{TODAY}.md"), "zephyrkit"),
    "compiled truth scan": (cli("compiled_truth", "scan", "$WS"), "[3x]"),
    "vault scan of the workspace": (_vault, LIVE),
    "vault scan of a corpus folder": (_vault_folder, TOKEN),
}


@pytest.mark.parametrize("door", list(DOORS))
def test_the_door_answers_as_on_the_plain_twin(twins: tuple[Path, Path], door: str) -> None:  # noqa: F811
    sealed, plain = twins
    run, work = DOORS[door]
    want = answer(run, plain)
    assert work in want
    assert answer(run, sealed) == want


@pytest.mark.parametrize("door", list(DOORS))
def test_with_no_key_the_door_refuses_and_names_the_cause(
    twins: tuple[Path, Path],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    door: str,
) -> None:
    sealed, _plain = twins
    without_key(sealed, monkeypatch)
    try:
        got = answer(DOORS[door][0], sealed)
    except StoreRefused as refused:
        assert refused.cause == "passphrase_missing"
        return
    assert got.startswith("exit ") and "passphrase_missing" in got + capsys.readouterr().err


@pytest.mark.parametrize(
    ("door", "made"),
    [
        ("mind-mem-scan", ["maintenance/derived/BRIEFINGS.md", "maintenance/intel-report.txt"]),
        ("dream cycle", [f"memory/dream-cycle-{TODAY}.md"]),
    ],
)
def test_a_report_made_from_a_sealed_file_is_sealed(twins: tuple[Path, Path], door: str, made: list[str]) -> None:  # noqa: F811
    sealed, plain = twins
    assert plain_files_with(sealed, TOKEN) == []
    for ws in (sealed, plain):
        answer(DOORS[door][0], ws)
    assert [rel for rel in made if TOKEN in (plain / rel).read_text(encoding="utf-8")] == made
    assert [rel for rel in made if TOKEN in sealed_text(sealed, rel)] == made
    assert plain_files_with(sealed, TOKEN) == []


def test_a_truth_page_made_from_sealed_logs_is_sealed_and_reads_back(twins: tuple[Path, Path]) -> None:  # noqa: F811
    from mind_mem.compiled_truth import load_truth_page, save_truth_page
    from mind_mem.dream_cycle import run_dream_cycle

    pages = {}
    for ws in twins:
        report = run_dream_cycle(str(ws), auto_repair=True)
        (page_id,) = [a.target for a in report.repair_actions if a.action_type == "truth_promoted"]
        pages[ws] = load_truth_page(str(ws), page_id)
    sealed, plain = twins
    assert pages[sealed] is not None and pages[plain] is not None
    assert pages[sealed].compiled_section == pages[plain].compiled_section and TOKEN in pages[sealed].compiled_section
    assert plain_files_with(sealed, TOKEN) == []
    save_truth_page(str(sealed), pages[sealed])  # a later save, with no key named, keeps the seal
    assert plain_files_with(sealed, TOKEN) == []


def test_the_recent_window_of_the_gate_reads_a_sealed_signal_file(twins: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pytest.importorskip("fastmcp")
    from mind_mem.mcp.tools import governance

    sealed, plain = twins
    want = [text for text, _at in governance._recent_statements(str(plain))]
    assert want and [text for text, _at in governance._recent_statements(str(sealed))] == want
    monkeypatch.setattr(governance, "_RECENT_TAIL_BYTES", 60)  # the tail of the text, not of the sealed bytes
    assert [t for t, _at in governance._recent_statements(str(sealed))] == [t for t, _at in governance._recent_statements(str(plain))]
    without_key(sealed, monkeypatch)
    with pytest.raises(StoreRefused) as refused:
        governance._recent_statements(str(sealed))
    assert refused.value.cause == "passphrase_missing"


def test_a_sealed_file_with_windows_line_ends_reads_as_its_plain_copy(twins: tuple[Path, Path]) -> None:  # noqa: F811
    from _sealed_twin import PASSPHRASE

    from mind_mem.encryption import EncryptionManager
    from mind_mem.sealed_text import text_by, text_of
    from mind_mem.storage.corpus_files import start_reader

    sealed, plain = twins
    for ws in twins:
        (ws / "tasks" / "TASKS.md").write_bytes(b"[T-20260101-001]\r\nStatus: active\rTitle: x\n")
    EncryptionManager(str(sealed), PASSPHRASE).encrypt_file(str(sealed / "tasks" / "TASKS.md"))
    want = "[T-20260101-001]\nStatus: active\nTitle: x\n"
    for ws in twins:
        path = str(ws / "tasks" / "TASKS.md")
        assert text_by(start_reader(str(ws)), path) == text_of(path) == want
