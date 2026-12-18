# Copyright 2026 STARGA, Inc.
"""Shared fixtures for the sealed-workspace path tests.

A sealed workspace and its plain twin hold the same two decisions. Each entry
(the scan, the staging of a supersede proposal, a governed apply, and an apply
whose post-check fails and rolls back) runs in a child process, so its exit
status and its output are what an operator sees. The child can record every
ciphertext that the workspace's decrypt path opens, by the sha256 of the bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from mind_mem.corpus_registry import CORPUS_DIRS
from mind_mem.encryption import has_magic

PASSPHRASE = "row-r-good-passphrase-for-tests"
WRONG = "row-r-wrong-passphrase-for-tests"
TOKEN = "lanternquarrytoken"
FIRST, SECOND = "D-20261201-001", "D-20261201-002"
STAMP = "2026-12-01T12:00:00+00:00"
_SRC = str(Path(__file__).resolve().parent.parent / "src")

RUNNER = r"""
import contextlib, hashlib, io, json, os, sys
from datetime import datetime
log = os.environ.get("ROW_R_DECRYPT_LOG")
if log:
    from mind_mem import encryption
    real = encryption.EncryptionManager.decrypt
    def recording(self, data):
        out = real(self, data)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(hashlib.sha256(bytes(data)).hexdigest() + "\n")
        return out
    encryption.EncryptionManager.decrypt = recording
step, ws = sys.argv[1], sys.argv[2]
if step == "scan":
    from mind_mem.intel_scan import main
    sys.argv = ["mind-mem-scan", ws]
    sys.exit(main())
from mind_mem import apply_engine
if step == "stage":
    p = apply_engine.stage_supersede_decision(ws, target=sys.argv[3], statement=f"The {sys.argv[3]} service now uses plan nine.",
        rationale="row r rationale", tags=["x"], now=datetime.fromisoformat(sys.argv[4]))
    new_id = next(l for l in p["Ops"][0]["patch"].splitlines() if l.startswith("[")).strip("[]")
    print("RESULT " + json.dumps({"proposal": p["ProposalId"], "new_id": new_id}))
    sys.exit(0)
if step == "apply_fail":
    real_check, calls = apply_engine.check_preconditions, []
    def fails_after(w):
        calls.append(w)
        return real_check(w) if len(calls) == 1 else (False, ["FAIL: planted post-check failure"])
    apply_engine.check_preconditions = fails_after
if step in ("apply", "apply_fail"):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok, msg = apply_engine.apply_proposal(ws, sys.argv[3])
    sys.stdout.write(buf.getvalue())
    print("RESULT " + json.dumps({"ok": bool(ok), "message": str(msg)}))
    sys.exit(0 if ok else 3)
if step == "blocks":
    from mind_mem.storage import get_block_store
    rows = {str(b["_id"]): [b.get("Status"), b.get("Statement")] for b in get_block_store(ws).get_all(active_only=False)}
    print("RESULT " + json.dumps(rows, sort_keys=True))
    sys.exit(0)
sys.exit(f"unknown step {step}")
"""


def _decision(block_id: str, statement: str) -> dict:
    return {
        "_id": block_id,
        "Statement": statement,
        "Date": "2026-12-01",
        "Status": "active",
        "Type": "decision",
        "Scope": "global",
        "Rationale": "seed",
        "Supersedes": "none",
        "Tags": "seed",
        "Sources": ["seed"],
    }


def make_workspace(path: Path, *, sealed: bool, planted: str = "") -> Path:
    """Build a workspace in propose mode with two decisions; seal it with ``encrypt_workspace`` when *sealed*.

    *planted* is a corpus-relative ``.md`` path written before the seal: a file in the
    sealed set that no entry reads.
    """
    from mind_mem.block_store_encrypted import encrypt_workspace
    from mind_mem.governance_gate import config_path_for, get_gate
    from mind_mem.init_workspace import init
    from mind_mem.spec_binding import SpecBindingManager
    from mind_mem.storage import get_block_store

    path.mkdir(parents=True)
    ws = str(path)
    saved = {k: os.environ.get(k) for k in ("MIND_MEM_ENCRYPTION_PASSPHRASE", "MIND_MEM_SCOPE")}
    os.environ.pop("MIND_MEM_ENCRYPTION_PASSPHRASE", None)
    os.environ["MIND_MEM_SCOPE"] = "admin"
    try:
        init(ws)
        config = config_path_for(ws)
        with open(config, encoding="utf-8") as handle:
            data = json.load(handle)
        data["governance_mode"] = "propose"
        with open(config, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        SpecBindingManager(config).rebind(config)
        store = get_block_store(ws)
        for block_id, statement in ((FIRST, f"The alpha service uses plan 1 {TOKEN}."), (SECOND, "The bravo service uses plan 2.")):
            with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
                store.write_block(_decision(block_id, statement))
        if planted:
            target = path / planted
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"# Planted\n\nA note no entry reads, {TOKEN}.\n", encoding="utf-8")
        if sealed:
            os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"] = PASSPHRASE
            summary = encrypt_workspace(ws)
            assert summary["failed"] == 0 and summary["encrypted"] > 0, summary
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return path


def tree(ws: Path) -> dict[str, bytes]:
    """Every file under the workspace root, by relative path, as bytes."""
    return {str(p.relative_to(ws)): p.read_bytes() for p in sorted(ws.rglob("*")) if p.is_file()}


def corpus_markdown(ws: Path) -> set[str]:
    """The files the ``encrypt_workspace`` walk would seal: non-empty ``.md`` under the corpus folders."""
    out = set()
    for folder in CORPUS_DIRS:
        for p in (ws / folder).rglob("*.md") if (ws / folder).is_dir() else ():
            if p.is_file() and p.stat().st_size:
                out.add(str(p.relative_to(ws)))
    return out


def sealed(ws: Path) -> set[str]:
    """Files under the workspace root that carry a sealed-record header."""
    return {rel for rel, data in tree(ws).items() if has_magic(data)}


def _run(step: str, ws: Path, *args: str, passphrase: str | None = PASSPHRASE, log: Path | None = None) -> tuple[int, str, dict]:
    """Run one entry in a child process; returns (exit status, stdout and stderr, the RESULT json or {})."""
    env = {**os.environ, "MIND_MEM_SCOPE": "admin", "PYTHONPATH": os.pathsep.join([_SRC, os.environ.get("PYTHONPATH", "")])}
    env.pop("MIND_MEM_ENCRYPTION_PASSPHRASE", None)
    env.pop("ROW_R_DECRYPT_LOG", None)
    if passphrase is not None:
        env["MIND_MEM_ENCRYPTION_PASSPHRASE"] = passphrase
    if log is not None:
        env["ROW_R_DECRYPT_LOG"] = str(log)
    proc = subprocess.run(
        [sys.executable, "-c", RUNNER, step, str(ws), *args],
        env=env,
        cwd=str(ws.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    out = proc.stdout + proc.stderr
    result = next((json.loads(line[7:]) for line in proc.stdout.splitlines() if line.startswith("RESULT ")), {})
    return proc.returncode, out, result


def scan_result(ws: Path, status: int, out: str) -> dict:
    """What a scan reports, with the run's own path and clock left out."""
    keep = ("Date:", "Workspace:", "OK: Snapshot saved:")
    lines = [line.rstrip() for line in out.splitlines() if not line.startswith("{") and not line.strip().startswith(keep)]
    snaps = sorted((ws / "intelligence" / "state" / "snapshots").glob("S-*.json"))
    snapshot = json.loads(snaps[-1].read_text(encoding="utf-8")) if snaps else None
    if snapshot:
        snapshot.pop("generated_at", None)
    return {"status": status, "report": lines, "snapshot": snapshot}


def flow(ws: Path, *, log: Path | None = None, seen: dict[str, str] | None = None) -> dict:
    """Scan, stage two supersedes, apply one with a failing post-check (rolled back) and one in full.

    *seen* collects ``sha256 -> relative path`` for every file the tree held before and after each entry.
    """

    def run(step: str, ws: Path, *args: str, log: Path | None = None) -> tuple[int, str, dict]:
        if seen is not None:
            seen.update({digest(data): rel for rel, data in tree(ws).items()})
        outcome = _run(step, ws, *args, log=log)
        if seen is not None:
            seen.update({digest(data): rel for rel, data in tree(ws).items()})
        return outcome

    results: dict = {}
    status, out, _ = run("scan", ws, log=log)
    results["scan"] = scan_result(ws, status, out)
    staged = {}
    for target in (FIRST, SECOND):
        status, out, staged[target] = run("stage", ws, target, STAMP, log=log)
        if status:
            results["error"] = f"staging {target} failed (exit {status}):\n{out[-3000:]}"
            return results
    results["staged"] = staged
    kept = ("decisions/DECISIONS.md", "intelligence/SIGNALS.md", "tasks/TASKS.md")
    before_fail = {rel: data for rel, data in tree(ws).items() if rel in kept}
    status, out, results["apply_fail"] = run("apply_fail", ws, staged[FIRST]["proposal"], log=log)
    results["rolled_back"] = {rel: data for rel, data in tree(ws).items() if rel in kept} == before_fail
    status, out, results["apply"] = run("apply", ws, staged[SECOND]["proposal"], log=log)
    status, out, results["blocks"] = run("blocks", ws, log=log)
    return results


run = _run


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
