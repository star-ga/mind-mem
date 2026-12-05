#!/usr/bin/env python3
"""Mind Mem Apply Engine v1.0 — Atomic proposal application with rollback.

Reads proposals from intelligence/proposed/, validates, executes Ops,
runs post-checks, and rolls back on failure.

Usage:
    python3 maintenance/apply_engine.py <ProposalId> [workspace_path]
    python3 maintenance/apply_engine.py P-20260213-002
    python3 maintenance/apply_engine.py P-20260213-002 --dry-run
    python3 maintenance/apply_engine.py --rollback <ReceiptTS>

Exit codes: 0 = applied, 1 = failed (rolled back), 2 = validation error
"""

import contextlib
import difflib
import hashlib
import importlib.util
import json
import os
import re
import subprocess  # nosec B404 — subprocess is used with a fixed argument list (shell=False) for internal tooling; no user input reaches the command
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Final, Optional

# Import block parser from same directory
from .admission import GovernanceBypassError, current_admission
from .apply_state import holding_apply_locks, later_write_refusal, record_applied_state
from .backup_restore import WAL
from .block_cas import ensure_unchanged, read_for_write, write_unchanged
from .block_parser import get_by_id, parse_blocks, parse_file
from .block_store import (
    SNAPSHOT_FILES,
    MarkdownBlockStore,
    _atomic_write,
    _is_in_excluded_dir,
    _read_manifest,  # noqa: F401 — re-exported; tests import from apply_engine
    _safe_child_path,
    _safe_copy,  # noqa: F401 — re-exported; tests import from apply_engine
)
from .corpus_registry import SNAPSHOT_DIRS
from .enums import IngestTier
from .mind_filelock import FileLock, LockTimeout
from .namespaces import NamespaceManager
from .observability import get_logger
from .record_restore import orphan_removable, track_file_op, undo_wal_entry, withdrawn_by_restore
from .rollback_rows import create_snapshot, restore_only, rows_written_by_apply, run_apply  # noqa: F401  (create_snapshot re-exported)

_log = get_logger("apply_engine")

# ═══════════════════════════════════════════════
# Audit-trail clock
# ═══════════════════════════════════════════════

#: Wire format for every timestamp this module writes into a durable,
#: auditable artifact (apply state, proposal status blocks, receipts).
#: The trailing ``Z`` is the UTC designator, so the instant it labels
#: MUST be UTC — a naive *local* time under a ``Z`` suffix mislabels the
#: record by the host's offset (up to 14 hours) and silently corrupts the
#: audit trail on every machine that is not on UTC.
AUDIT_TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _utc_now() -> datetime:
    """Timezone-aware UTC "now" — the clock behind every audit timestamp."""
    return datetime.now(timezone.utc)


def _utc_stamp() -> str:
    """Current instant as a genuinely-UTC ``YYYY-MM-DDTHH:MM:SSZ`` string."""
    return _utc_now().strftime(AUDIT_TS_FORMAT)


def _parse_audit_ts(raw: str) -> datetime:
    """Read an audit timestamp back as a timezone-aware UTC instant.

    Values written before the UTC fix carry no offset once the ``Z`` is
    stripped; they are read as UTC as well, which is what they always
    claimed to be.
    """
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


# ═══════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════

VALID_OPS = {
    "append_block",
    "insert_after_block",
    "update_field",
    "append_list_item",
    "replace_range",
    "set_status",
    "supersede_decision",
}

VALID_RISKS = {"low", "medium", "high"}
VALID_STATUSES = {"staged", "applied", "rejected", "deferred", "expired", "rolled_back"}
VALID_TYPES = {"decision", "task", "edit"}


#: :attr:`ApplyAborted.stage` values — the phase of the apply that withdrew
#: its own work. Additive detail, not a new outcome: the gate still records
#: ``scope_outcome=error`` for both, so a reader that knows only ``ok`` and
#: ``error`` loses nothing by ignoring the stage.
STAGE_OP: Final = "op"
STAGE_POST_CHECK: Final = "post_check"
#: The proposal's ``Status: applied`` line could not be written.
STAGE_STATUS: Final = "status"


class ApplyAborted(Exception):
    """An apply undid its own work and must leave the admission scope by raising.

    The governance gate writes one close record on **both** exits of a
    write scope, and it reads ``outcome=ok`` for any exit that was not an
    exception — including a plain ``return``. The op-failure branch used
    to ``return False`` from inside the still-open
    :meth:`~mind_mem.governance_gate.GovernanceGate.admit_proposal`
    scope, so a rolled-back apply closed its scope claiming success.
    Measured on a fresh workspace with ``execute_op`` forced to fail:
    ``APPLY(P-…) → ROLLBACK(restore:…) → CLOSE outcome=ok landed=0``,
    against a control run's ``APPLY → CLOSE outcome=ok landed=1``. The
    two differed only in ``landed`` and in a sibling ``RESTORE`` row an
    auditor had to think to join — the close record itself said the same
    word for a landed apply and an undone one.

    Raising instead of returning is the whole fix: the exception is what
    the gate needs in order to write ``outcome=error``, and it is caught
    immediately outside the ``with`` so the caller still receives the
    ordinary ``(False, message)`` tuple. It is deliberately *not* part of
    the public surface — no caller of ``apply_proposal`` should ever see
    it — which is why the ``except`` clause sits as tightly around the
    scope as the ``with`` does.

    Three branches raise it, and they are the *only* paths that undo a
    committed op: the op-failure branch, the post-check branch, and the
    status branch (the proposal's ``applied`` status could not be
    written). The second is why the post-checks moved inside the scope —
    see the comment at that call site; the third is inside for the same
    reason.

    Attributes:
        step: Index of the op that failed, or ``None`` when the abort was
            not attributable to a single op (the post-check branch).
        stage: Which phase withdrew the work — :data:`STAGE_OP`,
            :data:`STAGE_POST_CHECK` or :data:`STAGE_STATUS`. Carried for the transcript and for
            the tests; the chain records both as ``scope_outcome=error``,
            because "the work did not stand" is one fact, not two.
        message: The message ``apply_proposal`` returns to its caller.
    """

    def __init__(self, step: Optional[int], message: str, *, stage: str = STAGE_OP) -> None:
        super().__init__(message)
        self.step = step
        self.stage = stage
        self.message = message


PROPOSED_FILES = [
    "intelligence/proposed/DECISIONS_PROPOSED.md",
    "intelligence/proposed/TASKS_PROPOSED.md",
    "intelligence/proposed/EDITS_PROPOSED.md",
]

# SNAPSHOT_FILES imported from block_store (moved in v3.2.0 §1.4 PR-3)
# SNAPSHOT_DIRS imported from corpus_registry


def _list_workspace_files(ws):
    """List all files in workspace (relative paths) for orphan detection.

    Honours v3.2.0 §2.2 exclusions: ``maintenance/append-only/`` and
    ``intelligence/applied/`` are both walked-but-skipped so neither
    bloats the snapshot nor shows up as an orphan during rollback.
    """
    result = set()
    for d in SNAPSHOT_DIRS:
        dirpath = os.path.join(ws, d)
        if os.path.isdir(dirpath):
            for root, dirs, files in os.walk(dirpath):
                if _is_in_excluded_dir(ws, root):
                    continue
                for f in files:
                    result.add(os.path.relpath(os.path.join(root, f), ws))
    for f in SNAPSHOT_FILES:
        if os.path.isfile(os.path.join(ws, f)):
            result.add(f)
    # Intelligence files (excluding applied/)
    intel_dir = os.path.join(ws, "intelligence")
    if os.path.isdir(intel_dir):
        for root, dirs, files in os.walk(intel_dir):
            if _is_in_excluded_dir(ws, root):
                continue
            for f in files:
                result.add(os.path.relpath(os.path.join(root, f), ws))
    return result


def _cleanup_orphan_files(ws, pre_apply_files):
    """Delete files created during a failed transaction (orphan cleanup).

    **Never a ledger of record.** The sweep is "files that were not here
    before the apply", and on a workspace's *first* apply that set
    contains ``memory/evidence_chain.jsonl`` and
    ``memory/hash_chain_v2.db``: the gate is constructed after the
    pre-apply inventory is taken, so the ledgers it creates look brand
    new to this function. Measured before the fix, with ``execute_op``
    forced to fail on a freshly-``init``-ed workspace::

        Cleaned orphan: memory/evidence_chain.jsonl
        Cleaned orphan: memory/hash_chain_v2.db
        EvidenceChainCompromisedError: ... the store this chain was
        loaded from no longer exists

    — the rollback destroyed the record of the rollback, and the close
    record the gate then tried to write raised out of ``apply_proposal``
    instead of returning ``(False, msg)``. The exclusion is
    :func:`~mind_mem.record_restore.orphan_removable` (the ledger predicates of
    ``corpus_registry``); it also keeps a new file that holds another door's record.

    On Windows, SQLite connections may still hold a handle on ``.db``
    files created during the aborted op; :func:`os.remove` then raises
    ``PermissionError: [WinError 32]``. Those locks release when the
    connection garbage-collects, so we treat lock-failures on ``.db``
    as soft — the GC cycle removes the file on the next workspace
    init, and the rollback integrity check does not depend on the
    immediate delete succeeding.
    """
    current_files = _list_workspace_files(ws)
    orphans = {f for f in current_files - pre_apply_files if orphan_removable(ws, f)}  # a file holding another door's record stays
    for orphan in orphans:
        path = os.path.join(ws, orphan)
        if os.path.isfile(path):
            try:
                os.remove(path)
                print(f"  Cleaned orphan: {orphan}")
            except PermissionError as exc:
                # Windows-only: SQLite handle still open. Skip and let
                # GC release the handle; the orphan will be reaped by
                # the next workspace init. Surface as a visible warning
                # so operators are not misled into thinking the rollback
                # is incomplete.
                print(f"  Deferred orphan cleanup (file locked): {orphan} — {exc}")


# ═══════════════════════════════════════════════
# Path Safety
# ═══════════════════════════════════════════════


def _safe_resolve(ws, rel_path):
    """Resolve rel_path within ws, rejecting traversal and symlink escapes.

    Returns the resolved absolute path.
    Raises ValueError if the path escapes the workspace.
    """
    ws_real = os.path.realpath(ws)
    resolved = os.path.realpath(os.path.join(ws, rel_path))
    if resolved == ws_real:
        return ws_real
    if not resolved.startswith(ws_real + os.sep):
        raise ValueError(f"Path escapes workspace: {rel_path}")
    return resolved


# ═══════════════════════════════════════════════
# Proposal Discovery & Validation
# ═══════════════════════════════════════════════


def find_proposal(ws, proposal_id):
    """Find a proposal block by ProposalId across all proposed files."""
    for pfile in PROPOSED_FILES:
        path = os.path.join(ws, pfile)
        if not os.path.isfile(path):
            continue
        try:
            blocks = parse_file(path)
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        for b in blocks:
            if b.get("ProposalId") == proposal_id or b.get("_id") == proposal_id:
                return b, path
    return None, None


def validate_proposal(proposal):
    """Validate a proposal block before execution. Returns list of errors."""
    errors = []

    # Required fields
    for field in ("ProposalId", "Type", "TargetBlock", "Risk", "Status", "Evidence", "Rollback", "Fingerprint"):
        if not proposal.get(field):
            errors.append(f"Missing required field: {field}")

    # Enum checks
    if proposal.get("Risk") not in VALID_RISKS:
        errors.append(f"Invalid Risk: {proposal.get('Risk')} (must be {VALID_RISKS})")
    if proposal.get("Type") not in VALID_TYPES:
        errors.append(f"Invalid Type: {proposal.get('Type')} (must be {VALID_TYPES})")
    if proposal.get("Status") != "staged":
        errors.append(f"Status must be 'staged' to apply (got '{proposal.get('Status')}')")

    # Evidence must be non-empty
    evidence = proposal.get("Evidence", [])
    if isinstance(evidence, str):
        evidence = [evidence]
    evidence = [e for e in evidence if isinstance(e, str) and e.strip()]
    if not evidence:
        errors.append("Evidence is empty")

    # Ops validation
    ops = proposal.get("Ops", [])
    if not ops:
        errors.append("No Ops defined")
    for i, op in enumerate(ops):
        op_type = op.get("op")
        if op_type not in VALID_OPS:
            errors.append(f"Ops[{i}]: invalid op type '{op_type}'")
        if not op.get("file"):
            errors.append(f"Ops[{i}]: missing 'file'")
        if op_type in (
            "update_field",
            "append_list_item",
            "set_status",
            "replace_range",
            "insert_after_block",
            "supersede_decision",
        ) and not op.get("target"):
            errors.append(f"Ops[{i}]: op '{op_type}' requires 'target'")

    # Reject paths with traversal components
    for i, op in enumerate(ops):
        f = op.get("file", "")
        if ".." in f.split(os.sep) or ".." in f.split("/") or os.path.isabs(f) or f.startswith("/"):
            errors.append(f"Ops[{i}]: path '{f}' contains traversal or is absolute")

    # FilesTouched must match Ops files
    files_touched = set(proposal.get("FilesTouched", []))
    ops_files = set(op.get("file", "") for op in ops)
    if files_touched and ops_files and not ops_files.issubset(files_touched):
        errors.append(f"Ops reference files not in FilesTouched: {ops_files - files_touched}")

    # Fingerprint integrity: recompute and verify against stored value
    stored_fp = proposal.get("Fingerprint", "")
    if stored_fp and ops:
        computed_fp = compute_fingerprint(proposal)
        if computed_fp != stored_fp:
            errors.append(f"Fingerprint mismatch: stored={stored_fp}, computed={computed_fp} (proposal may have been tampered)")

    return errors


# ═══════════════════════════════════════════════
# Precondition Checks
# ═══════════════════════════════════════════════


def check_preconditions(ws):
    """Run validate.sh and intel_scan.py. Returns (ok, report)."""
    report = []
    # Use scripts from our own installation directory, not from the workspace
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _pkg_root = os.path.dirname(os.path.dirname(_script_dir))

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    if _pkg_root:
        env["PYTHONPATH"] = _pkg_root if not existing_pythonpath else _pkg_root + os.pathsep + existing_pythonpath

    # P2: the validator, called DIRECTLY -- no bash in the path.
    #
    # This used to run `bash validate.sh <ws>`. On the Windows CI runner a bare
    # `bash` resolves to C:\Windows\System32\bash.exe -- the WSL launcher --
    # which has no distribution installed, so it printed (in UTF-16LE)
    # "Windows Subsystem for Linux has no installed distributions." and exited 1.
    # validate.sh never ran, there was no TOTAL line, and every governed apply
    # was refused. The shim is only a backward-compat forwarder to
    # `python -m mind_mem.validate_py`; going through a shell to reach our own
    # module bought nothing and cost a whole class of platform fragility.
    # intel_scan below already calls sys.executable directly -- this now matches.
    try:
        # encoding is explicit: `text=True` alone decodes with the locale
        # preferred encoding, which is cp1252 on Windows, so any non-ASCII the
        # validator prints comes back as mojibake or raises.
        # nosec B603 — fixed argument list, sys.executable, shell=False
        result = subprocess.run(  # nosec B603
            [sys.executable, "-m", "mind_mem.validate_py", ws],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            env=env,
        )
        # Find the TOTAL line (contains "issues")
        total_line = ""
        for line in result.stdout.strip().split("\n"):
            if "issues" in line and "TOTAL" in line:
                total_line = line.strip()
                break
        if re.search(r"\b0 issues\b", total_line):
            report.append(f"validate: PASS ({total_line})")
        else:
            # Carry the validator's own stderr. Without it a crash inside
            # validate_py reports only "no TOTAL line found" -- true, useless,
            # and indistinguishable from a validator that ran and said nothing.
            why = total_line or "no TOTAL line found"
            tail = (result.stderr or "").strip().splitlines()
            noise = ("[mind-mem][deprecation]", "Canonical:", "Bypass:", "The bash shim")
            tail = [ln for ln in tail if ln.strip() and not ln.strip().startswith(noise)]
            if tail:
                why += " | stderr: " + " / ".join(tail[-4:])
            # stdout too: the validator writes its own refusals there (e.g. the
            # "No mind-mem.json found" path), so an empty stderr does not mean
            # it said nothing -- it means it said it somewhere else.
            out = [ln.strip() for ln in (result.stdout or "").strip().splitlines() if ln.strip()]
            why += " | stdout: " + (" / ".join(out[:4]) if out else "(completely empty)")
            why += f" | rc={result.returncode}"
            report.append(f"validate: FAIL ({why})")
            return False, report
    except Exception as e:
        # The report reaches approve_apply callers; the detail stays in the log.
        _log.warning("precondition_check_error", check="validate", error=str(e))
        report.append("validate: ERROR (see the server log)")
        return False, report

    # P3: intel_scan, run as a module (from installation, not workspace).
    #
    # The gate must probe the same thing the subprocess below needs --
    # importability of ``mind_mem.intel_scan`` -- not the presence of an
    # ``intel_scan.py`` file next to this one. Those are different questions:
    # a deployment that ships the package without source files beside it
    # (zipimport/zipapp, pyc-only) answers "no file" while ``python -m
    # mind_mem.intel_scan`` would have run perfectly, and the apply pipeline
    # then proceeds with the critical-findings scan silently never run.
    try:
        intel_scan_spec = importlib.util.find_spec("mind_mem.intel_scan")
    except (ImportError, ValueError):  # pragma: no cover — defensive
        intel_scan_spec = None
    if intel_scan_spec is None:
        report.append("intel_scan: SKIP (module not importable)")
        return True, report
    try:
        result = subprocess.run(  # nosec B603 — fixed argument list using sys.executable; no user input in args; shell=False (default)
            [sys.executable, "-m", "mind_mem.intel_scan", ws],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
            encoding="utf-8",
            errors="replace",
        )
        # Find the TOTAL line
        total_line = ""
        for line in result.stdout.strip().split("\n"):
            if "critical" in line and "TOTAL" in line:
                total_line = line.strip()
                break
        if "0 critical" in total_line:
            report.append(f"intel_scan: PASS ({total_line})")
        else:
            detail = total_line
            if not detail:
                stderr_lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
                detail = stderr_lines[-1] if stderr_lines else f"exit code {result.returncode}"
            report.append(f"intel_scan: FAIL ({detail})")
            return False, report
    except Exception as e:
        _log.warning("precondition_check_error", check="intel_scan", error=str(e))
        report.append("intel_scan: ERROR (see the server log)")
        return False, report

    return True, report


# ═══════════════════════════════════════════════
# Snapshot & Rollback
# ═══════════════════════════════════════════════


def _store_for(ws):
    """Resolve the active BlockStore for *ws* via the storage factory.

    v3.2.0 §1.4 PR-6 — routes through ``mind_mem.storage.get_block_store``
    which reads ``mind-mem.json`` ``block_store.backend`` and returns
    the matching implementation (Markdown default, Postgres opt-in,
    Encrypted wrapper when passphrase is set). Falls back to a direct
    :class:`MarkdownBlockStore` construction when the factory raises —
    keeps apply_engine resilient on first-run / misconfigured workspaces.
    """
    try:
        from .storage import get_block_store

        return get_block_store(ws)
    except Exception:
        return MarkdownBlockStore(ws)


#: Verb every whole-corpus restore records. Classified by
#: ``governance_gate._ACTION_MAP`` to the EXISTING
#: :attr:`~mind_mem.evidence_objects.EvidenceAction.ROLLBACK` member — a
#: restore withdraws every block written since the snapshot — so no enum
#: member is added and a 5.0.1 reader parses the record unchanged. The raw
#: verb survives in the hash chain's ``action`` column and in
#: ``metadata["action_verb"]``, which is what keeps a restore legible as a
#: restore rather than as the rollback of one proposal.
RESTORE_VERB = "RESTORE"

#: Verb :func:`rollback` records: the deliberate undo of one applied
#: proposal. Same evidence class, different fact.
ROLLBACK_VERB = "ROLLBACK"


def _manifest_files(snap_dir):
    """The snapshot's file list: its MANIFEST.json, or a walk for legacy ones.

    Returns ``(files, source)`` where *source* is ``"manifest"`` or
    ``"walk"``. ``restore`` treats a snapshot with no MANIFEST.json as a
    legacy copytree restore, so the record has to describe what that walk
    will actually put back rather than claim a manifest that is not there.
    """
    manifest_data = _read_manifest(snap_dir)
    if manifest_data is not None:
        return [str(f) for f in manifest_data.get("files", [])], "manifest"
    files = []
    for root, _dirs, names in os.walk(snap_dir):
        for name in names:
            if name == "MANIFEST.json":
                continue
            files.append(os.path.relpath(os.path.join(root, name), snap_dir).replace(os.sep, "/"))
    return sorted(files), "walk"


def _manifest_digest(snap_dir, files, source):
    """A content hash naming exactly which snapshot a restore put back.

    Over the raw MANIFEST.json bytes when one exists — that file is the
    artifact, and hashing it means the record cannot be made to name a
    different manifest than the one the restore read. Over the canonical
    sorted walk otherwise.
    """
    if source == "manifest":
        manifest_path = os.path.join(snap_dir, "MANIFEST.json")
        try:
            with open(manifest_path, "rb") as fh:
                return hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            pass
    canonical = "\n".join(sorted(files)).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _block_ids_in_snapshot(snap_dir, files):
    """Block ids the snapshot will put back, parsed from its own copies.

    The ids come from the snapshot, not from the live workspace: the
    record has to name the blocks the restore *reinstates*, and the live
    tree is about to stop being evidence of anything.
    """
    ids = []
    seen = set()
    for rel in files:
        if not rel.endswith(".md"):
            continue
        try:
            # The same containment guard the restore itself applies to
            # this same list: BlockStore.restore routes every manifest
            # entry through _safe_child_path and skips the ones that
            # escape, so an escaping entry is never copied back. Counting
            # its ids here would make the record claim a reinstatement
            # that did not happen — and because `withdrawn` is computed
            # as the live ids MINUS these, a crafted MANIFEST.json naming
            # a file outside the snapshot could delete ids from the one
            # list the record has to spell out. Guarding in one place and
            # not the other is what made that possible.
            path = _safe_child_path(snap_dir, rel.replace("/", os.sep))
        except ValueError as exc:
            _log.warning(
                "restore_record_unsafe_manifest_entry",
                snap_dir=snap_dir,
                entry=rel,
                reason=str(exc),
            )
            continue
        if not os.path.isfile(path):
            continue
        try:
            blocks = parse_file(path)
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        for block in blocks:
            bid = str(block.get("_id", "") or "")
            if bid and bid not in seen:
                seen.add(bid)
                ids.append(bid)
    return ids


#: How many ids a record spells out before it switches to a digest.
#: The list of *withdrawn* ids is the part of the record nothing else can
#: reproduce, so it is spelled out; the cap exists so one restore of a very
#: large corpus cannot write a multi-megabyte row into an append-only
#: ledger. The digest is always present, so a truncated list can never hide
#: what went.
_MAX_IDS_IN_RECORD = 500


def _live_block_ids(ws):
    """Block ids currently in the workspace, before a restore overwrites it.

    Uses the same file listing the orphan sweep is driven from, so the two
    agree about what a restore reaches.
    """
    ids = []
    seen = set()
    for rel in sorted(_list_workspace_files(ws)):
        if not rel.endswith(".md"):
            continue
        try:
            blocks = parse_file(os.path.join(ws, rel))
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        for block in blocks:
            bid = str(block.get("_id", "") or "")
            if bid and bid not in seen:
                seen.add(bid)
                ids.append(bid)
    return ids


def _id_digest(ids):
    """SHA-256 over the canonical sorted id list."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _snapshot_target_file(ws, snap_dir):
    """What the RESTORE record names as its target: *snap_dir* relative to *ws* when that exists.

    ``os.path.relpath`` raises ``ValueError`` on Windows when the two paths
    are on different drives -- a snapshot under ``C:\\Temp`` restored into a
    workspace on ``D:`` -- and through 5.0.1 that ValueError escaped from the
    one function every apply-engine restore goes through, so the restore
    itself failed on a path spelling (measured on every Windows CI row by
    ``test_apply_engine_backend_routing``). There is no relative path in that
    case; the absolute one is the honest record. ``audit_chain.append``
    already makes the same choice for the same reason.
    """
    if not os.path.isabs(snap_dir):
        return snap_dir
    try:
        return os.path.relpath(snap_dir, ws)
    except ValueError:  # different drives on Windows: no relative path exists
        return snap_dir


#: Files a restore must leave exactly as it found them: the config the gate
#: reads, and the binding that attests it. Restoring either rewinds settings
#: (not memory) and puts the pair out of step, which is drift.
_LIVE_GOVERNANCE_FILES = ("mind-mem.json", ".spec_binding.json")


def _read_live(path):
    """The bytes at *path*, or ``None`` when it does not exist. Any other error raises."""
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def _live_config_kept(ws, *, fill_missing=False):
    """Leave the live config and its spec binding exactly as they were, whatever the body restores.

    A restore rewinds MEMORY, never configuration. For each governance file
    (:data:`_LIVE_GOVERNANCE_FILES`): if it existed, its live bytes are put
    back; if it did NOT exist, whatever the body landed there is removed —
    previously an absent live config let the snapshot's copy land, which is
    the same rewind by another route.

    ``fill_missing`` is for a backup restored into a workspace that has
    neither file (disaster recovery onto an empty directory): there is no
    live configuration to protect, so the archive's pair is allowed to land
    as a consistent pair. With either file live, it has no effect.

    A live file that exists but cannot be read raises here, before the body
    runs: a restore that cannot preserve the attested config is refused,
    not performed with the config left to chance.
    """
    from .governance_gate import config_path_for

    config = config_path_for(ws)
    paths = [config, os.path.join(os.path.dirname(config), _LIVE_GOVERNANCE_FILES[1])]
    live = {path: _read_live(path) for path in paths}
    keep_absent = not (fill_missing and all(v is None for v in live.values()))
    try:
        yield
    finally:
        for path, data in live.items():
            if data is not None:
                tmp = path + ".restore_tmp"
                with open(tmp, "wb") as handle:
                    handle.write(data)
                os.replace(tmp, path)
            elif keep_absent and os.path.lexists(path):
                os.remove(path)


def restore_snapshot(ws, snap_dir, *, action=RESTORE_VERB, actor="apply_engine", metadata=None):
    """Restore workspace from a snapshot directory, inside a recorded scope.

    Routes through the configured BlockStore (v3.2.0 §1.4 PR-6).

    A restore is the most destructive operation in the product: it withdraws
    every block written since the snapshot and reinstates the versions under
    it. Until 5.0.2 it wrote nothing to either chain, so the chain went on
    asserting that an apply which had just been undone still stood, and a
    block written after the snapshot vanished with no record it had existed.
    The scope is opened *here*, in the one function every apply-engine
    restore goes through, rather than in each of the four callers — a caller
    cannot restore without recording it, because recording is not something
    the caller does.

    The record names the snapshot's manifest digest and the block ids the
    snapshot holds, so an auditor can tell which restore this was and what
    it reinstated. It is a carrying tier
    (:attr:`~mind_mem.enums.IngestTier.RESTAMP`): a restore reinstates
    blocks that were already admitted once and mints no status of its own.

    Args:
        action: :data:`RESTORE_VERB` (default) or :data:`ROLLBACK_VERB`.
            Both classify to the same evidence action; the raw verb is what
            separates "a failed apply undid itself" from "an operator rolled
            a proposal back".
        metadata: merged into the record under the door's own fields. Used
            by :func:`rollback` to name the proposal and the receipt.

    Raises:
        GovernanceBypassError: the gate refused. The restore does NOT run —
            an unrecordable restore is refused rather than performed
            silently, which is the whole point of the scope.
    """
    from .governance_gate import get_gate

    # A failed required-provenance apply still has to restore the bytes its
    # first operation changed. Reuse the immutable provenance bound to the
    # active proposal scope for this nested RESTAMP admission; otherwise the
    # rollback itself is refused for missing provenance and masks the original
    # write refusal.
    active_receipt = current_admission()
    restore_provenance = dict(active_receipt.provenance) if active_receipt is not None else None

    files, source = _manifest_files(snap_dir)
    digest = _manifest_digest(snap_dir, files, source)
    reinstated = _block_ids_in_snapshot(snap_dir, files)
    # What this restore DESTROYS. Reinstated ids are recoverable from the
    # snapshot the manifest digest names; withdrawn ids are recoverable from
    # nothing once the restore lands, so they are the half the record has to
    # spell out. Computed before the restore, from the live tree.
    withdrawn = withdrawn_by_restore(_live_block_ids(ws), reinstated)  # in a failed apply: only its own records
    block_ids = sorted(set(reinstated) | set(withdrawn))
    snap_name = os.path.basename(os.path.normpath(snap_dir))
    record = {
        "snapshot": snap_name,
        "manifest_digest": digest,
        "manifest_source": source,
        "reinstated_block_ids": sorted(reinstated),
        "withdrawn_block_ids": withdrawn,
    }
    door_metadata = {
        "door": "apply_engine.restore_snapshot",
        "snapshot": snap_name,
        "manifest_digest": digest,
        "manifest_source": source,
        "file_count": len(files),
        "reinstated_count": len(reinstated),
        "reinstated_digest": _id_digest(reinstated),
        "withdrawn_count": len(withdrawn),
        "withdrawn_digest": _id_digest(withdrawn),
        "withdrawn_block_ids": withdrawn[:_MAX_IDS_IN_RECORD],
        "withdrawn_truncated": len(withdrawn) > _MAX_IDS_IN_RECORD,
    }
    if metadata:
        door_metadata.update(metadata)

    with get_gate(ws).admit_batch(
        action=action,
        batch_id=f"{action.lower()}:{snap_name}",
        block_ids=block_ids,
        content=json.dumps(record, sort_keys=True, default=str),
        tier=IngestTier.RESTAMP,
        actor=actor,
        target_file=_snapshot_target_file(ws, snap_dir),
        metadata=door_metadata,
        provenance=restore_provenance,
    ) as receipt:
        # A restore rewinds MEMORY, never configuration. The snapshot carries
        # a copy of mind-mem.json, and putting it back silently undid every
        # setting attested after the snapshot (and left the config out of
        # step with its spec binding, so this scope's own CLOSE record was
        # refused as drift and the workspace stayed write-blocked).
        with _live_config_kept(ws), restore_only(rows_written_by_apply(active_receipt)):
            _store_for(ws).restore(snap_dir)
        _log.info(
            "restore_recorded",
            snapshot=snap_name,
            action=action,
            reinstated=len(reinstated),
            withdrawn=len(withdrawn),
            admission=receipt.entry_id,
        )


def snapshot_diff(ws, snap_dir):
    """Return list of files that differ between current workspace and snapshot.

    Routes through the configured BlockStore (v3.2.0 §1.4 PR-6).
    """
    return _store_for(ws).diff(snap_dir)


# ═══════════════════════════════════════════════
# Apply Receipt
# ═══════════════════════════════════════════════


def write_receipt(snap_dir, proposal, ts, pre_checks, status="in_progress"):
    """Write APPLY_RECEIPT.md."""
    receipt_path = os.path.join(snap_dir, "APPLY_RECEIPT.md")
    ops_desc = ", ".join(op.get("op", "?") for op in proposal.get("Ops", []))
    lines = [
        f"[AR-{ts}]",
        # UTC, like every other stamp this module writes into a durable
        # artifact: a local calendar date next to a UTC ``last_apply_ts``
        # dates the same apply to two different days on a far-from-UTC host.
        f"Date: {_utc_now().strftime('%Y-%m-%d')}",
        f"Proposal: {proposal.get('ProposalId', '?')}",
        f"Action: {ops_desc}",
        f"Result: {status}",
        f"Snapshot: {ts}",
        f"Risk: {proposal.get('Risk', '?')}",
        f"TargetBlock: {proposal.get('TargetBlock', '?')}",
        "FilesTouched:",
    ]
    files_touched = proposal.get("FilesTouched", [])
    if not files_touched:
        files_touched = list({op.get("file", "") for op in proposal.get("Ops", []) if op.get("file")})
    for f in files_touched:
        lines.append(f"- {f}")
    lines.append("PreChecks:")
    for c in pre_checks:
        lines.append(f"- {c}")
    rb = proposal.get("Rollback", "?")
    rb_val = rb[0] if isinstance(rb, list) else rb
    lines.append(f"RollbackPlan: {rb_val}")
    lines.append(f"Status: {status}")
    lines.append("")

    with open(receipt_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return receipt_path


def update_receipt(receipt_path, post_checks, delta, status, diff_text=None):
    """Update receipt with post-check results and diff."""
    with open(receipt_path, "a", encoding="utf-8") as fh:
        fh.write("PostChecks:\n")
        for c in post_checks:
            fh.write(f"- {c}\n")
        fh.write("Delta:\n")
        for k, v in delta.items():
            fh.write(f"- {k}: {v}\n")

        if diff_text:
            fh.write("DIFF:\n")
            # Indent diff lines for block inclusion
            for line in diff_text.split("\n"):
                fh.write(f"  {line}\n")

        fh.write(f"Result: {status}\n")


def _get_mode(ws="."):
    """Current ``governance_mode``, read from the file the gate attests.

    The apply gate and the governance gate now read **one** file. They
    did not: this function read ``memory/intel-state.json`` while
    :class:`~mind_mem.governance_gate.GovernanceGate` read
    ``mind-mem.json``, so an edit to the unattested file flipped what
    the engine would apply while the attested file — the one whose
    changes the spec binding records as ``DRIFT`` — said otherwise. Two
    files, one word, and only one of them accountable. Measured before
    the change: setting ``governance_mode`` to ``propose`` in
    ``mind-mem.json`` alone left the engine printing
    ``Mode: detect_only`` and refusing the apply.

    ``intel-state.json`` is no longer consulted for this key by the
    engine or by :mod:`mind_mem.review_queue`, which reports what the
    engine will do and therefore has to read what the engine reads.

    The strict answer here is :data:`~mind_mem.governance_gate.DETECT_ONLY_MODE`,
    not ``ENFORCE_MODE``: an apply proceeds under ``enforce``, so a
    config nobody can read must land on the mode that refuses, and an
    absent key lands on the package's shipped default (also
    ``detect_only``). Legacy ``self_correcting_mode`` is not read here
    for the same reason the gate does not read it — the
    :mod:`mind_mem.schema_version` 2.0 → 2.1 migration renames it in
    both files, and an unmigrated config falls to the blocking default
    rather than to a mode this reader guessed.
    """
    from .governance_gate import DETECT_ONLY_MODE, config_path_for, read_governance_mode

    mode = read_governance_mode(config_path_for(ws))
    return DETECT_ONLY_MODE if mode is None else mode


# ═══════════════════════════════════════════════
# Op Executors
# ═══════════════════════════════════════════════


def execute_op(ws, op, *, store=None):
    """Execute a single op. Returns (success, message).

    v3.2.2: accepts an optional ``store`` BlockStore kwarg so block-
    level ops route through ``store.write_block`` instead of speaking
    raw ``open()``/``shutil`` directly. When ``store`` is None (legacy
    callers), the active BlockStore is resolved via :func:`_store_for`.
    The Markdown backend's ``write_block`` performs the same atomic
    file write as the pre-v3.2.2 file ops, so behaviour is identical
    for Markdown deployments — the change is load-bearing for the
    Postgres backend where the DB must see the write.
    """
    op_type = op.get("op")
    raw_file = op.get("file", "")

    # Security: reject path traversal and symlink escape
    try:
        filepath = _safe_resolve(ws, raw_file)
    except ValueError as e:
        return False, f"SECURITY: {e}"

    if not os.path.isfile(filepath):
        return False, f"File not found: {filepath}"

    if store is None:
        store = _store_for(ws)

    try:
        if op_type == "append_block":
            return _op_append_block(filepath, op, store=store, ws=ws)
        elif op_type == "insert_after_block":
            return track_file_op(filepath, lambda: _op_insert_after_block(filepath, op))
        elif op_type == "update_field":
            return _op_update_field(filepath, op, ws=ws, store=store)
        elif op_type == "append_list_item":
            return _op_append_list_item(filepath, op, store=store)
        elif op_type == "set_status":
            return _op_set_status(filepath, op, ws=ws, store=store)
        elif op_type == "replace_range":
            return track_file_op(filepath, lambda: _op_replace_range(filepath, op))
        elif op_type == "supersede_decision":
            return _op_supersede_decision(filepath, op, store=store, ws=ws)
        else:
            return False, f"Unknown op: {op_type}"
    except (OSError, IOError, ValueError, KeyError, IndexError, GovernanceBypassError) as e:
        return False, f"Op {op_type} failed: {e}"


def _op_append_block(filepath, op, store=None, ws=None):
    """Append a new block. With ``store``, the patch is parsed and each block is created only if its id is free; else raw file append."""
    patch = op.get("patch", "")
    if not patch:
        return False, "append_block: empty patch"

    if store is not None:
        from .block_parser import parse_blocks

        try:
            blocks = parse_blocks(patch)
        except Exception as exc:
            return False, f"append_block: parse failed: {exc}"
        if not blocks:
            return False, "append_block: patch did not parse as any block"
        for block in blocks:
            if not block.get("_id"):
                return False, "append_block: parsed block is missing '_id'"
        if ws is not None:
            from .closed_slots import ClosedSlotError, _validate_slot_payload

            try:
                active = store.get_all(active_only=True) if store is not None else parse_file(filepath)
                _validate_slot_payload(ws, blocks, active_blocks=active)
            except ClosedSlotError as exc:
                return False, f"append_block: {exc}"
        from .apply_create import create_new_blocks

        refusal = create_new_blocks(store, blocks, "append_block")
        if refusal:
            return False, refusal
        return True, f"append_block: wrote {len(blocks)} block(s) via BlockStore"

    if ws is not None:
        from .closed_slots import ClosedSlotError, _validate_slot_payload

        try:
            blocks = parse_blocks(patch)
            active = parse_file(filepath)
            _validate_slot_payload(ws, blocks, active_blocks=active)
        except ClosedSlotError as exc:
            return False, f"append_block: {exc}"
        except Exception as exc:
            return False, f"append_block: parse failed: {exc}"

    with open(filepath, "a", encoding="utf-8") as f:
        f.write(f"\n{patch}\n")
    return True, "append_block: OK"


def _op_insert_after_block(filepath, op):
    """Insert block after target block ID.

    Commits through ``FileLock`` + :func:`_atomic_write` — the same
    temp-file + ``os.replace`` path every other op in this module ends
    up on — so the read-modify-write is serialized against concurrent
    writers and a failure partway through emitting the new content
    cannot leave the corpus file truncated. A raw ``open(filepath, "w")``
    truncates the destination the instant it opens it, which turns any
    mid-write error into corpus loss with no rollback source.
    """
    target = op.get("target")
    patch = op.get("patch", "")
    if not target or not patch:
        return False, "insert_after_block: missing target or patch"

    with FileLock(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # Find end of target block (next block header or EOF)
        target_pattern = re.compile(rf"^\[{re.escape(target)}\]")
        found = False
        insert_at = None

        for i, line in enumerate(lines):
            if target_pattern.match(line):
                found = True
                continue
            if found and re.match(r"^\[[A-Z]+-[^\]]+\]\s*$", line):
                insert_at = i
                break

        if not found:
            return False, f"insert_after_block: target {target} not found"

        if insert_at is None:
            insert_at = len(lines)

        # Insert patch
        patch_lines = [line + "\n" for line in patch.split("\n")]
        lines[insert_at:insert_at] = ["\n"] + patch_lines

        _atomic_write(filepath, "".join(lines))
    return True, f"insert_after_block: inserted after {target}"


def _op_update_field(filepath, op, ws=None, store=None):
    """Update a field value within a specific block.

    v3.2.2: when ``store`` is provided, the mutation routes through
    ``store.get_by_id`` + ``store.write_block`` so non-Markdown
    backends see the write. Markdown's ``write_block`` is itself
    atomic file ops so behaviour on Markdown deployments is
    identical to the pre-v3.2.2 path.

    When ``ws`` is provided the before/after values are piped
    through :class:`field_audit.FieldAuditor` so every field
    mutation leaves an audit-chain entry (integration finding #3).
    """
    target = op.get("target")
    field = op.get("field")
    value = op.get("value")
    if not target or not field:
        return False, "update_field: missing target or field"

    # v3.2.2 — prefer BlockStore path when available.
    if store is not None:
        block, seen = read_for_write(store, target)
        if block is None:
            return False, f"update_field: block {target} not found"
        if field not in block:
            return False, f"update_field: field '{field}' not found in block {target}"
        old_value = str(block[field])
        block[field] = value
        write_unchanged(store, block, seen)

        if ws:
            try:
                from .field_audit import FieldAuditor

                FieldAuditor(ws).record_change(
                    block_id=target,
                    target=os.path.relpath(filepath, ws) if ws != "." else filepath,
                    field=field,
                    old_value=old_value,
                    new_value=str(value),
                    agent=op.get("agent", "apply_engine"),
                    reason=op.get("reason", ""),
                )
            except Exception as exc:  # pragma: no cover — audit is best-effort
                _log.warning(
                    "field_audit_record_failed",
                    target=target,
                    field=field,
                    error=str(exc),
                )

        return True, f"update_field: {target}.{field} = {value}"

    # Legacy path — kept for callers that haven't threaded store yet.
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    target_pattern = re.compile(rf"^\[{re.escape(target)}\]")
    field_value_pattern = re.compile(rf"^{re.escape(field)}:\s+(.*)$")
    in_target = False
    updated = False
    old_value_legacy: str = ""

    for i, line in enumerate(lines):
        if target_pattern.match(line):
            in_target = True
            continue
        if in_target and re.match(r"^\[[A-Z]+-[^\]]+\]\s*$", line):
            break
        if in_target:
            field_match = field_value_pattern.match(line)
            if field_match:
                old_value_legacy = field_match.group(1).rstrip()
                lines[i] = f"{field}: {value}\n"
                updated = True
                break

    if not updated:
        return False, f"update_field: field '{field}' not found in block {target}"

    with open(filepath, "w", encoding="utf-8") as f:
        f.writelines(lines)

    if ws:
        try:
            from .field_audit import FieldAuditor

            FieldAuditor(ws).record_change(
                block_id=target,
                target=os.path.relpath(filepath, ws) if ws != "." else filepath,
                field=field,
                old_value=old_value_legacy,
                new_value=str(value),
                agent=op.get("agent", "apply_engine"),
                reason=op.get("reason", ""),
            )
        except Exception as exc:  # pragma: no cover — audit is best-effort
            _log.warning(
                "field_audit_record_failed",
                target=target,
                field=field,
                error=str(exc),
            )

    return True, f"update_field: {target}.{field} = {value}"


def _op_append_list_item(filepath, op, store=None):
    """Append an item to a list field within a block.

    v3.2.2: routes through ``store.get_by_id`` + ``store.write_block``
    when a store is provided, so non-Markdown backends see the write.
    """
    target = op.get("target")
    list_field = op.get("list")
    item = op.get("item", "")
    if not target or not list_field:
        return False, "append_list_item: missing target or list"

    # Clean item — remove surrounding quotes if present.
    item_clean = item.strip().strip('"').strip("'")

    # v3.2.2 — BlockStore path.
    if store is not None:
        block, seen = read_for_write(store, target)
        if block is None:
            return False, f"append_list_item: block {target} not found"
        if list_field not in block:
            return False, f"append_list_item: list '{list_field}' not found in {target}"
        current = block.get(list_field)
        if isinstance(current, list):
            current.append(item_clean)
            block[list_field] = current
        elif isinstance(current, str):
            # Single-value field being converted to a list by appending.
            block[list_field] = [current, item_clean]
        else:
            block[list_field] = [item_clean]
        write_unchanged(store, block, seen)
        return True, f"append_list_item: added to {target}.{list_field}"

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    target_pattern = re.compile(rf"^\[{re.escape(target)}\]")
    in_target = False
    in_list = False
    insert_at = None

    for i, line in enumerate(lines):
        if target_pattern.match(line):
            in_target = True
            continue
        if in_target and re.match(r"^\[[A-Z]+-[^\]]+\]\s*$", line):
            break
        if in_target:
            # Find the list field
            if re.match(rf"^{re.escape(list_field)}:", line):
                in_list = True
                insert_at = i + 1
                continue
            if in_list:
                # Keep tracking list items
                if line.startswith("- ") or line.startswith("  -"):
                    insert_at = i + 1
                elif line.strip() == "":
                    insert_at = i
                    break
                else:
                    # New field = end of list
                    insert_at = i
                    break

    if insert_at is None:
        return False, f"append_list_item: list '{list_field}' not found in {target}"

    lines.insert(insert_at, f"- {item_clean}\n")

    with open(filepath, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return True, f"append_list_item: added to {target}.{list_field}"


def _op_set_status(filepath, op, ws=None, store=None):
    """Update Status field + auto-append History entry.

    v3.2.2: passes ``store`` through to the two underlying ops so
    the BlockStore write path is used when configured.
    """
    target = op.get("target")
    status = op.get("status")
    history = op.get("history", "")
    if not target or not status:
        return False, "set_status: missing target or status"

    # First update the Status field
    ok, msg = _op_update_field(
        filepath,
        {"target": target, "field": "Status", "value": status},
        ws=ws,
        store=store,
    )
    if not ok:
        return False, f"set_status: field update failed: {msg}"

    # Then append History entry if provided
    if history:
        ok2, msg2 = _op_append_list_item(
            filepath,
            {"target": target, "list": "History", "item": history},
            store=store,
        )
        if not ok2:
            return False, f"set_status: history append failed: {msg2}"

    return True, f"set_status: {target} -> {status}"


def _op_replace_range(filepath, op):
    """Replace content between start/end markers within a block.

    Commits through ``FileLock`` + :func:`_atomic_write`, for the same
    reason as :func:`_op_insert_after_block`: the destination must not be
    opened for writing until a complete replacement file exists, or a
    failure partway through the write truncates the corpus.
    """
    target = op.get("target")
    range_spec = op.get("range", {})
    patch = op.get("patch", "")
    start_marker = range_spec.get("start", "")
    end_marker = range_spec.get("end", "")

    if not target or not start_marker or not end_marker:
        return False, "replace_range: missing target, range.start, or range.end"

    with FileLock(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        target_pattern = re.compile(rf"^\[{re.escape(target)}\]")
        in_target = False
        start_line = None
        end_line = None

        for i, line in enumerate(lines):
            if target_pattern.match(line):
                in_target = True
                continue
            if in_target and re.match(r"^\[[A-Z]+-[^\]]+\]\s*$", line):
                break
            if in_target:
                if start_marker in line and start_line is None:
                    start_line = i
                if end_marker in line and start_line is not None:
                    end_line = i
                    break

        if start_line is None or end_line is None:
            return False, f"replace_range: markers not found in {target}"

        # Replace lines between markers (exclusive of end marker line)
        patch_lines = [line + "\n" for line in patch.split("\n")]
        lines[start_line:end_line] = patch_lines

        _atomic_write(filepath, "".join(lines))
    return True, f"replace_range: replaced {end_line - start_line} lines in {target}"


#: Header line of a block in a corpus file, e.g. ``[D-20260904-001]``.
#: The capture group is the block id.
_BLOCK_HEADER_RE = re.compile(r"^\[([A-Z]+-[^\]]+)\]\s*$")


def _first_block_id(block_text: str) -> str:
    """The id on the first block header in *block_text*, or ``""``.

    Used by the legacy filesystem supersede path, which has the successor
    only as raw text. Returns the empty string rather than raising so a
    malformed payload degrades to "no pointer written" instead of
    aborting a supersession that would otherwise succeed.
    """
    for line in block_text.split("\n"):
        m = _BLOCK_HEADER_RE.match(line)
        if m:
            return m.group(1)
    return ""


def _with_supersedes_field(block_text: str, target: str) -> str:
    """Return *block_text* carrying ``Supersedes: <target>``.

    Replaces an existing ``Supersedes:`` line inside the first block, or
    inserts one directly after its header. The op's ``target`` is
    authoritative: it is the predecessor this write is retiring, so a
    stale value the proposer supplied is corrected rather than kept.
    Text with no recognisable header is returned unchanged.
    """
    lines = block_text.split("\n")
    header = None
    for i, line in enumerate(lines):
        if _BLOCK_HEADER_RE.match(line):
            header = i
            break
    if header is None:
        return block_text
    for i in range(header + 1, len(lines)):
        if _BLOCK_HEADER_RE.match(lines[i]):
            break
        if re.match(r"^Supersedes:\s*", lines[i]):
            lines[i] = f"Supersedes: {target}"
            return "\n".join(lines)
    lines.insert(header + 1, f"Supersedes: {target}")
    return "\n".join(lines)


def _slot_identity(block: dict[str, Any]) -> tuple[str, str] | None:
    """Return a closed-slot identity carried by *block*, if any.

    The apply engine stays agnostic about slot declarations, but it must not
    let two concurrently prepared supersessions create two active occupants.
    M4 metadata is additive, so ordinary decision supersessions keep the
    historical path unchanged.
    """
    namespace = block.get("SlotNamespace")
    slot = block.get("SlotName")
    if isinstance(namespace, str) and isinstance(slot, str) and namespace and slot:
        return namespace, slot
    return None


def _op_supersede_decision(filepath, op, store=None, ws=None):
    """Atomic supersede: append new block + mark old as superseded.

    v3.2.2: when ``store`` is provided, both phases route through
    ``store.write_block`` — the old block's Status is mutated and
    written, then the new block (parsed from ``new_block``/``patch``
    text) is written. Legacy filesystem path is preserved for
    callers that don't pass a store.

    5.0.2: both directions of the supersession pointer are written here —
    ``SupersededBy`` onto the retired block and ``Supersedes`` onto its
    successor. This is the one place in the product where both ids are in
    hand; flipping ``Status`` alone dropped the successor pointer on the
    floor, and five readers (``sqlite_index`` xrefs, ``_recall_scoring``'s
    cross-reference graph, ``evidence_bundle`` relations, the ADR schema,
    the conflict resolver's report) were left reading a field nothing
    wrote. Both paths write it.
    """
    target = op.get("target")
    new_block = op.get("new_block") or op.get("patch", "")
    if not target or not new_block:
        return False, "supersede_decision: missing target or new_block/patch"

    # Check that target exists and is not invariant enforcement
    if store is not None:
        old, seen = read_for_write(store, target)
    else:
        blocks = parse_file(filepath)
        old = get_by_id(blocks, target)
    if not old:
        return False, f"supersede_decision: target {target} not found"

    # Invariant check
    sigs = old.get("ConstraintSignatures", [])
    has_invariant = any(s.get("enforcement") == "invariant" for s in sigs)
    if has_invariant:
        return False, (
            f"supersede_decision: {target} has invariant enforcement (manual edit required — invariants cannot be modified by automation)"
        )

    # v3.2.2 — BlockStore path.
    if store is not None:
        try:
            new_blocks = parse_blocks(new_block)
        except Exception as exc:
            return False, f"supersede_decision: parse failed: {exc}"
        if not new_blocks or not all(b.get("_id") for b in new_blocks):
            return False, "supersede_decision: new_block missing or has no '_id'"

        if ws is not None:
            from .closed_slots import ClosedSlotError, _validate_slot_payload

            try:
                _validate_slot_payload(ws, new_blocks, active_blocks=store.get_all(active_only=True), target=old)
            except ClosedSlotError as exc:
                return False, f"supersede_decision: {exc}"

        successor_id = str(new_blocks[0].get("_id"))
        old["Status"] = "superseded"
        old["SupersededBy"] = successor_id
        new_blocks[0]["Supersedes"] = target
        from .apply_create import create_new_blocks

        refusal = ensure_unchanged(store, target, seen) or create_new_blocks(store, new_blocks, "supersede_decision")  # stale: no write
        if refusal:
            return False, refusal
        write_unchanged(store, old, seen)
        return True, f"supersede_decision: superseded {target} → {successor_id}"

    # A prepared M4 proposal can outlive another approval.  Check the
    # closed-slot target while holding this operation's transaction so a
    # stale proposal cannot create a second active occupant.
    try:
        new_parsed = parse_blocks(new_block)
    except Exception as exc:
        return False, f"supersede_decision: parse failed: {exc}"
    if ws is not None:
        from .closed_slots import ClosedSlotError, _validate_slot_payload

        try:
            _validate_slot_payload(ws, new_parsed, active_blocks=blocks, target=old)
        except ClosedSlotError as exc:
            return False, f"supersede_decision: {exc}"

    # Build the complete new file content in memory, then write atomically.
    # Reading the file once here avoids two separate read-modify-write cycles.
    with open(filepath, "r", encoding="utf-8") as fh:
        lines = fh.readlines()

    # Mark the old block's Status field as superseded and point it at its
    # successor. The whole target block is scanned (not stopped at Status)
    # so an existing SupersededBy is updated in place rather than
    # duplicated.
    successor_id = _first_block_id(new_block)
    target_pattern = re.compile(rf"^\[{re.escape(target)}\]")
    in_target = False
    status_line = None
    superseded_by_line = None
    for i, line in enumerate(lines):
        if target_pattern.match(line):
            in_target = True
            continue
        if in_target and re.match(r"^\[[A-Z]+-[^\]]+\]\s*$", line):
            break
        if in_target:
            if status_line is None and re.match(r"^Status:\s+", line):
                status_line = i
            elif superseded_by_line is None and re.match(r"^SupersededBy:\s*", line):
                superseded_by_line = i

    if status_line is None:
        return False, f"supersede_decision step 1: 'Status' field not found in block {target}"

    lines[status_line] = "Status: superseded\n"
    if successor_id:
        if superseded_by_line is not None:
            lines[superseded_by_line] = f"SupersededBy: {successor_id}\n"
        else:
            lines.insert(status_line + 1, f"SupersededBy: {successor_id}\n")
        new_block = _with_supersedes_field(new_block, target)

    # Append new block at the end
    new_content = "".join(lines).rstrip("\n") + f"\n\n{new_block}\n"

    # Atomic write via temp file + rename
    tmp = filepath + ".supersede_tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(new_content)
        os.replace(tmp, filepath)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

    return True, f"supersede_decision: {target} -> superseded, new block appended"


# ═══════════════════════════════════════════════
# Supersede staging (MCP propose_update(supersedes=...))
# ═══════════════════════════════════════════════

#: Where a staged supersession is queued; ``Type: edit`` routes here.
SUPERSEDE_PROPOSAL_FILE: Final = "intelligence/proposed/EDITS_PROPOSED.md"
#: The one corpus file ``supersede_decision`` retires decisions in.
SUPERSEDE_DECISION_FILE: Final = "decisions/DECISIONS.md"
#: A decision id as the corpus writes it (``D-20261001-001``). Anything else --
#: spaces, newlines, brackets -- is refused before it can reach a block field.
_SUPERSEDE_TARGET_RE = re.compile(r"^D-[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
#: Statuses a supersession may retire: a live decision.
_SUPERSEDABLE_STATUSES = frozenset({"active", "in_progress", "monitoring", "completed"})
#: Provenance fields copied onto the staged proposal, in emission order.
_SUPERSEDE_PROVENANCE_ORDER: Final = ("ActorId", "ActorRole", "SessionId", "ToolId", "Purpose", "ContentSource")


class SupersedeStagingError(ValueError):
    """A supersede proposal was refused; nothing was staged."""


def _one_line(text: str, limit: int) -> str:
    """Collapse whitespace so a value can never open a second block field."""
    return " ".join(str(text).split())[:limit]


def resolve_supersede_target(ws: str, target: str) -> dict[str, Any]:
    """Return the live decision *target* names, or raise :class:`SupersedeStagingError`.

    Read-only: the format is checked before any lookup, and the lookup goes
    through the configured block store so a Postgres workspace resolves the
    same id the apply will retire.
    """
    if not isinstance(target, str) or not _SUPERSEDE_TARGET_RE.fullmatch(target):
        raise SupersedeStagingError(f"invalid supersedes id {target!r}: expected a decision id such as D-YYYYMMDD-NNN")
    from .storage import get_block_store

    block = get_block_store(ws).get_by_id(target)
    if not block:
        raise SupersedeStagingError(f"supersedes target {target} not found")
    status = str(block.get("Status", "")).strip().lower()
    if status not in _SUPERSEDABLE_STATUSES:
        raise SupersedeStagingError(f"supersedes target {target} is not active (Status: {status or 'none'})")
    return block


def _render_supersede_proposal(proposal: dict[str, Any]) -> str:
    op = proposal["Ops"][0]
    patch = "\n".join(f"    {line}" for line in str(op["patch"]).splitlines())
    provenance = "".join(f"{field}: {proposal[field]}\n" for field in _SUPERSEDE_PROVENANCE_ORDER if proposal.get(field))
    evidence = "\n".join(f"- {line}" for line in proposal["Evidence"])
    return (
        f"\n[{proposal['ProposalId']}]\n"
        f"ProposalId: {proposal['ProposalId']}\nType: {proposal['Type']}\n"
        f"TargetBlock: {proposal['TargetBlock']}\nRisk: {proposal['Risk']}\n"
        f"Evidence:\n{evidence}\nRollback: {proposal['Rollback']}\nOps:\n"
        f"- op: {op['op']}\n  file: {op['file']}\n  target: {op['target']}\n  patch: |\n{patch}\n"
        f"Fingerprint: {proposal['Fingerprint']}\nStatus: {proposal['Status']}\n"
        f"{provenance}"
        f"FilesTouched:\n- {SUPERSEDE_DECISION_FILE}\nSources:\n- mcp:propose_update\n"
    )


def build_supersede_proposal(
    ws: str,
    *,
    target: str,
    statement: str,
    rationale: str,
    tags: list[str],
    provenance: dict[str, str],
    proposal_id: str,
    new_id: str,
    date_iso: str,
) -> dict[str, Any]:
    """Build the staged ``supersede_decision`` proposal for a correction (no writes).

    *provenance* maps block field names (``ActorId`` ...) to cleaned values.
    The successor inherits the retired block's ``Scope`` so a project-scoped
    fact is corrected inside its project rather than promoted to global.
    """
    from .block_store import _render_block

    old = resolve_supersede_target(ws, target)
    block: dict[str, Any] = {
        "_id": new_id,
        "Statement": _one_line(statement, 500),
        "Date": date_iso,
        "Status": "active",
        "Type": "decision",
        "Scope": _one_line(old.get("Scope") or "global", 200),
        "Rationale": _one_line(rationale, 2000),
        "Supersedes": target,
        "Sources": ["mcp:propose_update"],
    }
    # Tags is a required decision field (validate_py): the caller's, else the
    # retired block's, so the successor stays findable under the same labels.
    inherited = old.get("Tags")
    if tags:
        block["Tags"] = ", ".join(_one_line(t, 64) for t in tags)
    elif isinstance(inherited, str) and inherited.strip():
        block["Tags"] = _one_line(inherited, 1024)
    else:
        block["Tags"] = "correction"
    block.update({field: _one_line(value, 500) for field, value in provenance.items() if value})
    patch = _render_block(block).rstrip("\n")
    proposal: dict[str, Any] = {
        "ProposalId": proposal_id,
        "Type": "edit",
        "TargetBlock": target,
        "Risk": "medium",
        "Evidence": [_one_line(f"Correction of {target} proposed via MCP propose_update(supersedes={target})", 280)],
        "Rollback": "restore_snapshot",
        "Ops": [{"op": "supersede_decision", "file": SUPERSEDE_DECISION_FILE, "target": target, "patch": patch}],
        "Status": "staged",
        "FilesTouched": [SUPERSEDE_DECISION_FILE],
        "Sources": ["mcp:propose_update"],
    }
    proposal.update({field: block[field] for field in provenance if field in block})
    proposal["Fingerprint"] = compute_fingerprint(proposal)
    return proposal


def _staged_supersede_of(ws: str, target: str) -> str:
    """ProposalId of a staged ``supersede_decision`` of *target*, or ``""``."""
    for pfile in PROPOSED_FILES:
        path = os.path.join(ws, pfile)
        if not os.path.isfile(path):
            continue
        for proposal in parse_file(path):
            if proposal.get("Status") != "staged":
                continue
            ops = proposal.get("Ops")
            if isinstance(ops, list) and any(
                isinstance(op, dict) and op.get("op") == "supersede_decision" and op.get("target") == target for op in ops
            ):
                return str(proposal.get("ProposalId") or proposal.get("_id", ""))
    return ""


def stage_supersede_decision(
    ws: str,
    *,
    target: str,
    statement: str,
    rationale: str,
    tags: list[str] | None = None,
    provenance: dict[str, str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Stage a ``supersede_decision`` that retires *target* in favour of *statement*.

    Never touches source truth: it appends one proposal to
    :data:`SUPERSEDE_PROPOSAL_FILE` for ``approve_apply``. The proposal is
    built, validated and admitted (backlog limit, fingerprint dedup) under the
    proposal-file lock, so two concurrent corrections cannot allocate the same
    proposal or block id. Raises :class:`SupersedeStagingError` (nothing
    written) when the target is not a live decision or admission refuses.
    """
    from .closed_slots import ClosedSlotError, _next_block_id, _next_proposal_id

    stamp = now or datetime.now(timezone.utc)
    date_iso = stamp.astimezone(timezone.utc).strftime("%Y-%m-%d")
    date_compact = date_iso.replace("-", "")
    path = os.path.join(ws, SUPERSEDE_PROPOSAL_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with FileLock(path):
        staged_text = ""
        for pfile in PROPOSED_FILES:
            ppath = os.path.join(ws, pfile)
            if os.path.isfile(ppath):
                with open(ppath, encoding="utf-8") as handle:
                    staged_text += handle.read() + "\n"
        try:
            new_id = _next_block_id(ws, date_compact, staged_text)
            proposal_id = _next_proposal_id(staged_text, date_compact)
        except ClosedSlotError as exc:
            raise SupersedeStagingError(str(exc)) from exc
        proposal = build_supersede_proposal(
            ws,
            target=target,
            statement=statement,
            rationale=rationale,
            tags=list(tags or []),
            provenance=dict(provenance or {}),
            proposal_id=proposal_id,
            new_id=new_id,
            date_iso=date_iso,
        )
        errors = validate_proposal(proposal)
        if errors:
            raise SupersedeStagingError(f"generated supersede proposal failed validation: {errors}")
        backlog_count, over_limit = check_backlog_limit(ws)
        if over_limit:
            raise SupersedeStagingError(f"proposal backlog limit exceeded ({backlog_count} staged)")
        pending = _staged_supersede_of(ws, target)
        if pending:
            # A second staged supersession of the same block could only fail
            # at apply (its target is no longer active) -- or, applied in the
            # other order, retire the correction the reviewer just approved.
            raise SupersedeStagingError(f"a supersede proposal for {target} is already staged as {pending}")
        duplicate, duplicate_id = check_fingerprint_dedup(ws, proposal)
        if duplicate:
            raise SupersedeStagingError(f"an identical supersede proposal is already staged as {duplicate_id}")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(_render_supersede_proposal(proposal))
        from .block_create import verify_text_block  # read-after-write of the staged P- id, under the lock

        proposal["_record_digest"] = verify_text_block(path, _render_supersede_proposal(proposal))
    return proposal


# ═══════════════════════════════════════════════
# v2.1.2 Operational Hardening
# ═══════════════════════════════════════════════


def compute_fingerprint(proposal):
    """Deterministic fingerprint from proposal content. Prevents duplicates.

    Includes op payload fields (value, patch, status) to distinguish proposals
    targeting the same block with different mutations.
    """
    canon = json.dumps(
        {
            "type": proposal.get("Type", ""),
            "target": proposal.get("TargetBlock", ""),
            "ops": [
                {
                    "op": op.get("op"),
                    "file": op.get("file"),
                    "target": op.get("target"),
                    "value": op.get("value", ""),
                    "patch": op.get("patch", ""),
                    "status": op.get("status", ""),
                }
                for op in proposal.get("Ops", [])
            ],
        },
        sort_keys=True,
    )
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def check_fingerprint_dedup(ws, proposal):
    """Check if a different proposal with same fingerprint already exists (staged or deferred)."""
    fp = compute_fingerprint(proposal)
    my_id = proposal.get("ProposalId", proposal.get("_id", ""))
    for pfile in PROPOSED_FILES:
        path = os.path.join(ws, pfile)
        if not os.path.isfile(path):
            continue
        blocks = parse_file(path)
        for b in blocks:
            if b.get("Status") in ("staged", "deferred"):
                bid = b.get("ProposalId", b.get("_id", ""))
                if bid == my_id:
                    continue  # Skip self
                existing_fp = b.get("Fingerprint", "")
                if existing_fp == fp:
                    return True, bid
    return False, None


def check_backlog_limit(ws):
    """Count staged proposals. Returns (count, limit_exceeded)."""
    # Read limit from mind-mem.json (source of truth for config), not intel-state.json
    config_path = os.path.join(ws, "mind-mem.json")
    try:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError, ValueError):
        config = {}
    limit = config.get("proposal_budget", {}).get("backlog_limit", 30)
    count = 0
    for pfile in PROPOSED_FILES:
        path = os.path.join(ws, pfile)
        if not os.path.isfile(path):
            continue
        blocks = parse_file(path)
        count += sum(1 for b in blocks if b.get("Status") == "staged")
    return count, count >= limit


def check_no_touch_window(ws):
    """Check if enough time has passed since last apply. Returns (ok, reason)."""
    state = _load_intel_state(ws)
    last_ts = state.get("last_apply_ts")
    if not last_ts:
        return True, "No previous apply"
    try:
        # Both sides are timezone-aware UTC: the stored value is UTC (the
        # "Z" it carries), so comparing it against a naive *local* clock
        # would offset the window by the host's UTC offset.
        last = _parse_audit_ts(last_ts)
        delta = _utc_now() - last
        if delta < timedelta(minutes=10):
            remaining = timedelta(minutes=10) - delta
            return False, f"No-touch window: {remaining.seconds // 60}m {remaining.seconds % 60}s remaining"
    except (ValueError, TypeError):
        pass
    return True, "Cooldown clear"


def check_deferred_cooldown(ws, proposal):
    """Check if a rejected/deferred proposal for same target is still in cooldown."""
    state = _load_intel_state(ws)
    cooldown_days = state.get("defer_cooldown_days", 7)
    target = proposal.get("TargetBlock", "")
    if not target:
        return True, "No target"

    # Both sides must be timezone-aware UTC. ``Created:`` is authored outside
    # this package and routinely carries the "Z" designator, which
    # ``fromisoformat`` parses into an AWARE datetime on 3.11+; comparing that
    # against a naive local cutoff raises TypeError, the handler below swallows
    # it, and the cooldown silently passes every proposal that spelled its
    # timestamp the documented way. Same hazard as check_no_touch_window.
    cutoff = _utc_now() - timedelta(days=cooldown_days)

    for pfile in PROPOSED_FILES:
        path = os.path.join(ws, pfile)
        if not os.path.isfile(path):
            continue
        blocks = parse_file(path)
        for b in blocks:
            if b.get("Status") in ("rejected", "deferred") and b.get("TargetBlock") == target:
                created = b.get("Created", "")
                try:
                    created_dt = _parse_audit_ts(created)
                    if created_dt > cutoff:
                        pid = b.get("ProposalId")
                        return False, (f"Target {target} has {b.get('Status')} proposal {pid} within {cooldown_days}d cooldown")
                except (ValueError, TypeError):
                    pass
    return True, "No cooldown conflict"


def update_last_apply_ts(ws):
    """Record the timestamp of the last apply."""
    state = _load_intel_state(ws)
    state["last_apply_ts"] = _utc_stamp()
    _save_intel_state(ws, state)


def generate_diff_text(ws, snap_dir, files_touched):
    """Generate unified diff showing what changed during apply."""
    diff_lines = []
    ws_real = os.path.realpath(ws)
    for rel_path in files_touched:
        # Normalise: if rel_path is absolute (e.g. from _safe_resolve), convert to
        # a workspace-relative path so os.path.join(snap_dir, rel_path) doesn't
        # discard snap_dir (Python behaviour when the second arg is absolute).
        abs_candidate = os.path.realpath(rel_path) if os.path.isabs(rel_path) else None
        if abs_candidate and abs_candidate.startswith(ws_real + os.sep):
            rel_path = os.path.relpath(abs_candidate, ws_real)
        # Confine BOTH sides. FilesTouched is proposal-supplied and only its
        # ops' files are traversal-checked; an EXTRA entry reaches here
        # unvalidated, and the normalisation above only catches ABSOLUTE paths.
        # _safe_resolve is the validator this module already uses elsewhere.
        try:
            old_path = _safe_resolve(snap_dir, rel_path)
            new_path = _safe_resolve(ws, rel_path)
        except ValueError:
            continue  # a FilesTouched entry escaping the workspace reads nothing

        old_lines = []
        new_lines = []
        if os.path.isfile(old_path):
            with open(old_path, "r", encoding="utf-8", errors="replace") as f:
                old_lines = f.readlines()
        if os.path.isfile(new_path):
            with open(new_path, "r", encoding="utf-8", errors="replace") as f:
                new_lines = f.readlines()

        diff = difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel_path}", tofile=f"b/{rel_path}", lineterm="")
        diff_text = "\n".join(diff)
        if diff_text:
            diff_lines.append(diff_text)

    if not diff_lines:
        return "(no differences detected)"
    return "\n\n".join(diff_lines)


def _load_intel_state(ws):
    """Load intel-state.json."""
    path = os.path.join(ws, "memory/intel-state.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _save_intel_state(ws, state):
    """Save intel-state.json atomically (write to temp, then rename).

    Uses FileLock to prevent race conditions with intel_scan.py's
    save_intel_state which locks the same file.
    """
    path = os.path.join(ws, "memory/intel-state.json")
    tmp_path = path + ".tmp"
    with FileLock(path):
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, path)


# ═══════════════════════════════════════════════
# Main Apply Pipeline
# ═══════════════════════════════════════════════


def _get_workspace_lock_path(ws):
    """Return the path for the workspace-wide apply lock."""
    return os.path.join(ws, ".mind-mem-apply")


def apply_proposal(ws, proposal_id, dry_run=False, agent_id=None):
    """Main apply pipeline. Returns (success, message).

    Args:
        ws: Workspace path.
        proposal_id: Proposal ID to apply.
        dry_run: Validate without executing.
        agent_id: Optional agent ID for namespace ACL enforcement.
    """
    # Resolve symlinks early so all downstream code uses canonical paths.
    # Fixes macOS /var → /private/var mismatch in relpath computations.
    ws = os.path.realpath(ws)
    print("═══ Mind Mem Apply Engine v1.0 ═══")
    print(f"Proposal: {proposal_id}")
    print(f"Workspace: {ws}")
    print(f"Dry run: {dry_run}")
    print()

    # 0. Mode gate: detect_only blocks all apply/dry-run
    mode = _get_mode(ws)
    print(f"Mode: {mode}")
    if mode == "detect_only":
        print("ERROR: Cannot apply proposals in detect_only mode.")
        print("Switch to 'propose' or 'enforce' mode first.")
        return False, "Blocked: detect_only mode does not allow apply"

    # 1. Find proposal
    proposal, source_file = find_proposal(ws, proposal_id)
    if not proposal:
        print(f"ERROR: Proposal {proposal_id} not found in proposed/ files.")
        return False, "Proposal not found"

    print(f"Found in: {source_file}")
    print(f"Type: {proposal.get('Type')}  Risk: {proposal.get('Risk')}  Status: {proposal.get('Status')}")

    # 2. Validate proposal
    errors = validate_proposal(proposal)
    if errors:
        print(f"\nVALIDATION ERRORS ({len(errors)}):")
        for e in errors:
            print(f"  - {e}")
        return False, f"Validation failed: {len(errors)} error(s)"

    print("Proposal validation: PASS")

    # 2b. Fingerprint
    fp = compute_fingerprint(proposal)
    print(f"Fingerprint: {fp}")

    # 2c. v2.1.2 hardening checks (hard fail)
    print("\n--- Hardening Checks ---")

    # Dedup check
    is_dup, dup_id = check_fingerprint_dedup(ws, proposal)
    if is_dup:
        print(f"  FAIL: Duplicate fingerprint — matches {dup_id}")
        return False, f"Duplicate proposal (matches {dup_id})"
    print("  Dedup: PASS")

    # Backlog limit
    backlog_count, over_limit = check_backlog_limit(ws)
    if over_limit:
        print(f"  FAIL: Backlog limit exceeded ({backlog_count} staged)")
        return False, f"Backlog limit exceeded ({backlog_count} staged)"
    print(f"  Backlog: PASS ({backlog_count} staged)")

    # Deferred cooldown
    ok_cool, cool_reason = check_deferred_cooldown(ws, proposal)
    if not ok_cool:
        print(f"  FAIL: {cool_reason}")
        return False, cool_reason
    print("  Cooldown: PASS")

    # No-touch window (warning on dry-run, hard fail on real apply)
    ok_touch, touch_reason = check_no_touch_window(ws)
    if not ok_touch and not dry_run:
        print(f"  FAIL: {touch_reason}")
        return False, touch_reason
    elif not ok_touch:
        print(f"  WARN: {touch_reason} (dry-run, continuing)")
    else:
        print("  No-touch window: PASS")

    # --- Contradiction Detection (#432) ---
    print("\n--- Contradiction Check ---")
    try:
        from .contradiction_detector import check_proposal_contradictions

        contra_report = check_proposal_contradictions(ws, proposal)
        print(f"  {contra_report['summary']}")
        if contra_report["has_contradictions"]:
            for c in contra_report["conflicts"]:
                if c["conflict_type"] == "contradiction":
                    print(f"  ⚠️  {c['block_id']} (sim={c['similarity']:.2f}): {c['existing_excerpt'][:100]}...")

            # Check if blocking is enabled (default: true)
            block_on_detect = True
            try:
                config_path = os.path.join(ws, "mind-mem.json")
                with open(config_path, encoding="utf-8") as f:
                    cfg = json.load(f)
                block_on_detect = cfg.get("contradiction", {}).get("block_on_detect", True)
            except Exception as exc:
                _log.debug("contradiction_config_read_failed", error=str(exc))  # default to blocking

            if block_on_detect:
                print("  Contradiction blocking is ENABLED (contradiction.block_on_detect=true)")
                return False, "Blocked: contradictions detected"
            else:
                print("  Contradiction blocking is DISABLED (contradiction.block_on_detect=false), continuing")
    except Exception as e:
        contra_report = None
        print(f"  WARNING: Contradiction check failed: {e}")

    if dry_run:
        # Dry run: show ops without mutation (skip preconditions to avoid side effects)
        print("\n--- DRY RUN: would execute these ops ---")
        for i, op in enumerate(proposal.get("Ops", [])):
            print(f"  [{i}] {op.get('op')} -> {op.get('file')}:{op.get('target', 'eof')}")
        print("\nDry run complete. No changes made.")
        return True, "Dry run OK"

    # Namespace ACL check: verify agent has write permission for all target files
    if agent_id:
        ns = NamespaceManager(ws, agent_id=agent_id)
        for op in proposal.get("Ops", []):
            op_file = op.get("file", "")
            if op_file and not ns.can_write(op_file):
                print(f"\nACL DENIED: agent '{agent_id}' cannot write to '{op_file}'")
                return False, f"ACL denied: agent '{agent_id}' cannot write to '{op_file}'"
        print(f"  ACL: PASS (agent '{agent_id}' has write access)")

    # Acquire workspace-wide lock to prevent concurrent applies
    lock_path = _get_workspace_lock_path(ws)
    lock = FileLock(lock_path, timeout=30.0)
    try:
        lock.acquire()
    except Exception as e:
        # Both the message and stdout (approve_apply's ``log``) reach callers.
        _log.warning("workspace_lock_failed", lock_path=lock_path, error=str(e))
        print("\nERROR: Could not acquire workspace lock; see the server log")
        return False, "Workspace lock timeout; see the server log"

    try:
        _migrate_maintenance_layout(ws)
        return run_apply(_store_for(ws), lambda: _apply_proposal_locked(ws, proposal, proposal_id, source_file, lock))
    finally:
        lock.release()


def _migrate_maintenance_layout(ws):
    """First-run ``maintenance/`` subdivision, gated on ``v4.maintenance_layout``.

    v3.2.0 §2.2 moved the apply engine's snapshot scope from "exclude
    ``maintenance/`` wholesale" to "snapshot ``maintenance/tracked/``,
    exclude ``maintenance/append-only/``" — see :data:`SNAPSHOT_DIRS` and
    :data:`SNAPSHOT_EXCLUDE_DIRS`. A workspace created before that split
    still keeps its behavioural state flat in ``maintenance/``, where it
    is neither snapshotted (only the ``tracked/`` subdir is) nor
    explicitly excluded — so it silently escapes snapshot AND rollback,
    which is the exact atomicity hole §2.2 closed. ``maintenance_migrate``
    was written to perform that split and its docstring has always named
    this auto-invocation; the call was never written, so the fix has only
    ever applied to workspaces that happened to be laid out correctly
    already.

    Placement is load-bearing, on three counts:

    * under the workspace apply lock, so two concurrent applies cannot
      both walk ``maintenance/`` and race each other's ``shutil.move``;
    * before ``_list_workspace_files`` records the pre-apply inventory,
      so files that land in ``maintenance/tracked/`` (a SNAPSHOT_DIR) are
      not seen as post-apply orphans and deleted by rollback cleanup;
    * before ``create_snapshot``, so this apply's snapshot already covers
      the relocated state rather than the run after it.

    OFF by default: with the flag unset ``migrate_if_enabled`` returns
    ``None`` without touching the filesystem or printing anything, so the
    apply transcript is byte-identical to the pre-wiring engine.
    """
    from .maintenance_migrate import migrate_if_enabled

    try:
        counts = migrate_if_enabled(ws)
    except OSError as exc:
        # A layout migration must never be the thing that fails an apply:
        # the pre-§2.2 flat layout is what the engine did for years, so
        # falling back to it is a degradation, not a corruption. Loud,
        # though — a silent skip here is indistinguishable from the flag
        # being off, and the operator would never learn their state files
        # are still outside the snapshot.
        print(f"  WARNING: maintenance layout migration skipped: {exc}")
        _log.warning("maintenance_migrate_failed", workspace=ws, error=str(exc))
        return
    if counts and (counts["tracked"] or counts["append-only"]):
        print(f"\n  Maintenance layout: split flat maintenance/ → tracked={counts['tracked']} append-only={counts['append-only']}")
        _log.info("maintenance_migrated", workspace=ws, tracked=counts["tracked"], append_only=counts["append-only"])


def _apply_proposal_locked(ws, proposal, proposal_id, source_file, lock):
    """Execute the apply pipeline while holding the workspace lock."""

    # 2d. Re-read + re-validate status UNDER the lock (TOCTOU guard): a
    # concurrent apply may have advanced the proposal past 'staged' since
    # apply_proposal() checked it before taking the lock.
    fresh_proposal, fresh_source = find_proposal(ws, proposal_id)
    if not fresh_proposal:
        return False, f"Proposal {proposal_id} no longer present (applied or removed by a concurrent apply)"
    if fresh_proposal.get("Status") != "staged":
        return False, f"Proposal {proposal_id} is no longer staged (status: '{fresh_proposal.get('Status')}') — concurrent apply"
    # Operate on the freshly-read copy + its current source file.
    proposal = fresh_proposal
    source_file = fresh_source

    from .apply_create import taken_new_ids

    if taken := taken_new_ids(_store_for(ws), proposal):  # refuse before a snapshot exists, so no rollback runs
        return False, f"Proposal {proposal_id} adds {', '.join(taken)}, which another record holds; nothing was changed, stage it again"

    # 3. Replay WAL from any prior crash BEFORE snapshotting (ensures clean state)
    wal = WAL(ws)
    replayed = wal.replay()
    if replayed:
        print(f"\n  WAL: Replayed {replayed} pending entry(ies) from prior crash")

    # 4. Create snapshot AFTER WAL recovery (O1: snapshot before any mutation)
    # UTC: this ts names the snapshot directory and is the receipt id quoted back
    # on rollback, a durable audit identifier, so it never follows the host's local clock.
    ts = _utc_now().strftime("%Y%m%d-%H%M%S")
    print(f"\n--- Creating Snapshot: {ts} ---")
    # Record pre-apply file listing for orphan detection
    pre_apply_files = _list_workspace_files(ws)
    # Minimal snapshot: only files the proposal will touch (O(touched) vs O(workspace))
    files_touched = proposal.get("FilesTouched", [])
    if not files_touched:
        files_touched = list({op.get("file", "") for op in proposal.get("Ops", []) if op.get("file")})
    snap_dir = create_snapshot(ws, ts, files_touched=files_touched or None)
    ts = os.path.basename(snap_dir)  # the id the snapshot claimed (``<ts>-<n>`` when another apply held ``ts``)
    snap_mode = "minimal" if files_touched else "full"
    print(f"  Snapshot: {snap_dir} ({snap_mode}, {len(files_touched)} files)")

    # 5. Check preconditions (may run validate.sh + intel_scan.py which write reports)
    print("\n--- Precondition Checks ---")
    ok, pre_report = check_preconditions(ws)
    for r in pre_report:
        print(f"  {r}")
    if not ok:
        print("PRECONDITIONS FAILED — rolling back.")
        restore_snapshot(ws, snap_dir)
        _cleanup_orphan_files(ws, pre_apply_files)
        # Name the failing check. "Precondition check failed" identifies nothing:
        # the report lines are printed to stdout, which a caller capturing only
        # the return value never sees, and a CI failure then says an apply was
        # refused without saying by what. The report is short and already built.
        detail = "; ".join(r for r in pre_report if "FAIL" in r or "SKIP" in r) or "; ".join(pre_report)
        return False, f"Precondition check failed: {detail}" if detail else "Precondition check failed"

    receipt_path = write_receipt(snap_dir, proposal, ts, pre_report)
    print(f"  Receipt: {receipt_path}")

    # Governance gate: verify spec-hash BEFORE any ops execute.
    # GovernanceBypassError propagates up to abort the apply.
    from .block_provenance import extract_provenance
    from .governance_gate import get_gate

    gate = get_gate(ws)
    proposal_provenance = extract_provenance(proposal)
    # One admission per proposal, opened BEFORE any op runs and held
    # for the whole execution: the ops below write blocks through
    # store.write_block, which refuses a write with no receipt open.
    # The op-failure branch below rolls the workspace back and must leave
    # this scope by RAISING: the gate writes its close record on both exits
    # and reads a plain ``return`` as outcome=ok, which is how a rolled-back
    # apply used to close its scope claiming success. ApplyAborted is caught
    # immediately below, so the caller still gets the (False, message) tuple.
    try:
        with gate.admit_proposal(
            proposal_id,
            json.dumps(proposal.get("Ops", []), default=str),
            actor="apply_engine",
            target_file=source_file,
            metadata={"proposal_id": proposal_id, "phase": "pre_apply"},
            provenance=proposal_provenance,
        ):
            # 6. Execute ops with WAL protection
            print(f"\n--- Executing {len(proposal.get('Ops', []))} Ops (WAL-protected) ---")
            delta: dict[str, list[str]] = {"created": [], "modified": []}
            wal_entries = []  # Track WAL entries for this apply
            actually_modified_files: set[str] = set()  # Track all files modified during execution
            # Resolve the BlockStore once for the whole proposal — avoids
            # re-resolving on every op and gives all ops a consistent view
            # of the configured backend (v3.2.1).
            store = _store_for(ws)
            for i, op in enumerate(proposal.get("Ops", [])):
                raw_file = op.get("file", "")
                try:
                    filepath = _safe_resolve(ws, raw_file)
                except ValueError:
                    filepath = raw_file

                # WAL: log intention before mutation
                wal_id = wal.begin(
                    operation=op.get("op", "unknown"),
                    target_path=filepath,
                    content=json.dumps(op, default=str),
                )
                wal_entries.append(wal_id)

                ok, msg = execute_op(ws, op, store=store)
                print(f"  [{i}] {op.get('op')}: {msg}")
                if not ok:
                    # WAL: undo this failed op's entry, record by record (its whole-file copy rewound other doors' writes)
                    undo_wal_entry(wal, wal_id)
                    print(f"\nOP FAILED at step {i} — rolling back.")
                    # Also rollback any previously committed WAL entries via snapshot
                    restore_snapshot(ws, snap_dir)
                    _cleanup_orphan_files(ws, pre_apply_files)
                    update_receipt(receipt_path, ["ABORTED: op failure"], delta, "rolled_back")
                    raise ApplyAborted(i, f"Op {i} failed: {msg}", stage=STAGE_OP)

                # WAL: commit successful op
                wal.commit(wal_id)

                # Track actually modified files for accurate rollback scope
                if filepath:
                    actually_modified_files.add(filepath)

                # Track delta
                target = op.get("target", "")
                if op.get("op") in ("append_block", "insert_after_block", "supersede_decision"):
                    delta["created"].append(target or "new")
                else:
                    delta["modified"].append(target)
            # 6b. Post-checks — INSIDE the scope, because they can still roll
            # the whole apply back, and a rollback that happens after the scope
            # has closed cannot change the word the close record already wrote.
            # Measured on a fresh workspace before this moved: a post-check
            # failure closed the proposal's scope `outcome=ok landed=1` —
            # byte-identical to the successful control's close record — while
            # the receipt and the proposal status both said `rolled_back`. The
            # scope IS the transaction: every path that withdraws the work
            # leaves it by raising, and its only normal exit is an apply that
            # stands. `tests/test_scope_outcome_is_truthful.py` holds that
            # shape structurally, so the next branch added here cannot quietly
            # put a rollback back outside the scope.
            print("\n--- Post-checks ---")
            ok, post_report = check_preconditions(ws)
            for r in post_report:
                print(f"  {r}")

            if not ok:
                print("\nPOST-CHECKS FAILED — rolling back.")
                print(
                    "  WARNING: WAL entries were already committed. Recovery relies on "
                    "snapshot restore. If files_touched is incomplete, workspace may be "
                    "inconsistent. Actually modified files: %s" % sorted(actually_modified_files)
                )
                restore_snapshot(ws, snap_dir)
                _cleanup_orphan_files(ws, pre_apply_files)
                update_receipt(receipt_path, post_report, delta, "rolled_back")
                # Also mark proposal as rolled back
                _mark_proposal_status(source_file, proposal_id, "rolled_back")
                _record_belief_update(ws, proposal.get("TargetBlock", ""), 0.0, "rollback")
                raise ApplyAborted(None, "Post-checks failed, rolled back", stage=STAGE_POST_CHECK)

            # 6c. Record the proposal as applied — INSIDE the scope, and
            # checked. The status line is what stops a second apply
            # (validate_proposal requires 'staged'), so an apply whose status
            # write failed used to report success, write an `applied`
            # receipt, and leave the proposal `staged` for anyone to apply
            # again. A status that cannot be recorded withdraws the apply,
            # by raising, like every other withdrawal in this scope.
            landed = current_admission().landings.block_ids  # kept with the snapshot for an operator rollback
            if not _mark_proposal_status(source_file, proposal_id, "applied"):
                print("\nPROPOSAL STATUS WRITE FAILED — rolling back.")
                restore_snapshot(ws, snap_dir)
                _cleanup_orphan_files(ws, pre_apply_files)
                update_receipt(receipt_path, ["ABORTED: proposal status could not be recorded"], delta, "rolled_back")
                raise ApplyAborted(
                    None,
                    f"Proposal status could not be recorded as applied in {source_file}; rolled back",
                    stage=STAGE_STATUS,
                )
    except ApplyAborted as aborted:
        # The rollback, the receipt, the proposal status and the WAL entry were
        # all handled inside the scope; the exception exists to end the scope
        # truthfully, not to signal unfinished cleanup. Nothing above this line
        # re-raises it, so ApplyAborted never reaches a caller of apply_proposal.
        return False, aborted.message

    # 7. Generate DIFF text
    # Use actually_modified_files to ensure all touched files are included in diff
    files_touched = proposal.get("FilesTouched", [])
    if not files_touched:
        # Derive from Ops when FilesTouched is absent
        files_touched = list({op.get("file", "") for op in proposal.get("Ops", []) if op.get("file")})
    # Merge in any files that were actually modified but not listed
    all_touched = set(files_touched) | actually_modified_files
    diff_text = generate_diff_text(ws, snap_dir, list(all_touched))

    # 8. Commit receipt + update last_apply_ts (the proposal status was
    # recorded, and checked, inside the scope — step 6c)
    update_receipt(receipt_path, post_report, delta, "applied", diff_text)
    update_last_apply_ts(ws)
    _record_belief_update(ws, proposal.get("TargetBlock", ""), 1.0, "approve_apply")
    record_applied_state(ws, snap_dir, landed)
    print(f"\n═══ APPLIED: {proposal_id} ═══")
    print(f"Receipt: {receipt_path}")
    return True, f"Applied successfully. Receipt: {receipt_path}"


def _record_belief_update(ws: str, block_id: str, observation: float, source: str) -> None:
    """Push an observation through BeliefStore. Best-effort; never raises.

    Wires :mod:`kalman_belief` into the apply/rollback paths so the
    per-block Kalman confidence state accumulates evidence. Callers
    must not rely on success — a missing or corrupt beliefs DB must
    never block an apply.
    """
    if not block_id:
        return
    try:
        from .kalman_belief import BeliefStore

        db_path = os.path.join(ws, "intelligence", "beliefs.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        BeliefStore(db_path=db_path).update_belief(block_id, observation, source)
    except Exception as exc:  # pragma: no cover — belief is best-effort
        _log.warning("belief_update_failed", block_id=block_id, error=str(exc))


def _sanitize_reason_for_markdown(reason: str) -> str:
    """Escape Markdown control chars so a rationale can't break block framing.

    The reason is written into a ``Reason: <text>`` line inside the
    proposal's Markdown block and must not let a malicious operator
    terminate the block early (``[TYPE-id]``) or inject new headers
    / block-quotes that could mimic a status change.
    """
    normalized = reason.replace("\r\n", "\n")
    out_lines = []
    for ln in normalized.split("\n"):
        if re.match(r"^\[[A-Z]+-[^\]]+\]", ln):
            # New proposal-block delimiter — escape so parsing stops only
            # where we placed the boundary.
            out_lines.append("\\" + ln)
        elif re.match(r"^\s*#", ln):
            # Markdown header that could render as a section break.
            out_lines.append("\\" + ln.lstrip())
        elif re.match(r"^\s*(Status|Applied|Rejected|RolledBack|Reason|Proposal):", ln):
            # Key-like line that looks like a governance field — escape
            # the leading keyword so readers don't mistake it for a real
            # state transition.
            out_lines.append("\\" + ln.lstrip())
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)


_PROPOSAL_BLOCK_HEADER_RE = re.compile(r"^\[[A-Z]+-[^\]]+\]")


def _proposal_status_line(lines, proposal_id):
    """Index of the ``Status:`` line of *proposal_id*'s block in *lines*, or ``-1``.

    The block is the span from its ``[ID]`` header to the next header, and
    it is the one whose ``ProposalId:`` line is exactly *proposal_id* (not a
    prefix of a longer id). Field order inside a block is free — the parser
    that ``find_proposal`` uses accepts ``Status:`` before ``ProposalId:`` —
    so the Status line is searched for in the whole block, not only after
    the ProposalId line.
    """
    target = f"ProposalId: {proposal_id}"
    for idx, line in enumerate(lines):
        if line.strip() != target:
            continue
        start = idx
        while start > 0 and not _PROPOSAL_BLOCK_HEADER_RE.match(lines[start]):
            start -= 1
        end = idx + 1
        while end < len(lines) and not _PROPOSAL_BLOCK_HEADER_RE.match(lines[end]):
            end += 1
        for j in range(start, end):
            if lines[j].startswith("Status:"):
                return j
        return -1
    return -1


def _mark_proposal_status(source_file, proposal_id, new_status, *, reason=""):
    """Update the Status field in the proposal's source file.

    v3.6.1: when ``reason`` is provided, append a ``Reason: <text>``
    line inside the proposal block (directly after the Status line) so
    the rationale is preserved next to the status change in the same
    Markdown block the proposal lives in.

    Safety:
    - File lock via :class:`FileLock` to serialize concurrent
      rejection/rollback calls on the same proposal file.
    - Bounds-checked insertion — if Status is the last line, reason
      rows are appended without an IndexError.
    - Every status change appends a fresh (timestamped) audit block,
      even if a prior ``Reason:`` line exists from an earlier state
      transition. This preserves the complete rejection-then-rollback
      history instead of silently dropping the new rationale.
    - Reason text is escaped so ``[FOO-bar]`` at line start cannot
      terminate the proposal block early (Markdown injection).

    Returns:
        bool: ``True`` when the status change + rationale were persisted.
        ``False`` on LockTimeout or I/O failure — callers must surface
        the failure up through the MCP return shape so operators don't
        get a false-success confirmation.
    """
    lock = FileLock(source_file + ".lock", timeout=5.0)
    try:
        with lock:
            with open(source_file, "r", encoding="utf-8") as f:
                content = f.read()
            lines = content.split("\n")
            status_idx = _proposal_status_line(lines, proposal_id)
            if status_idx < 0:
                # Nothing to write: no block carries this exact ProposalId,
                # or its block has no Status line. Reporting success here is
                # what let an apply write an `applied` receipt while the
                # proposal stayed `staged` (the Status line came before the
                # ProposalId line, which the old forward-only scan missed).
                print(
                    f"WARNING: no Status line for proposal {proposal_id} in {source_file}; status not recorded",
                    file=sys.stderr,
                )
                return False
            lines[status_idx] = f"Status: {new_status}"
            if reason and status_idx >= 0:
                sanitized = _sanitize_reason_for_markdown(reason.strip())
                first, *rest = sanitized.split("\n")
                timestamp = _utc_stamp()
                reason_lines = [f"{new_status.capitalize()}: {timestamp}", f"Reason: {first}"]
                for line in rest:
                    reason_lines.append(f"  {line}")
                # Always append the new status + reason block after the
                # Status line, even when an older Reason: already exists —
                # that way a proposal that cycles rejected → reopened →
                # rejected-again keeps both rationales, not just the first.
                # Bounds-safe: slice assignment works at len(lines), so
                # inserting after the final line just appends.
                insert_at = min(status_idx + 1, len(lines))
                lines[insert_at:insert_at] = reason_lines
            tmp_path = source_file + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            os.replace(tmp_path, source_file)
            # Read it back: the status is only recorded if the file now says so.
            with open(source_file, "r", encoding="utf-8") as f:
                landed = f.read().split("\n")
            landed_idx = _proposal_status_line(landed, proposal_id)
            if landed_idx < 0 or landed[landed_idx].strip() != f"Status: {new_status}":
                print(f"WARNING: proposal status write for {proposal_id} did not land in {source_file}", file=sys.stderr)
                return False
        return True
    except LockTimeout as e:
        print(
            f"WARNING: Could not acquire lock for proposal status update in {source_file}: {e}",
            file=sys.stderr,
        )
        return False
    except (OSError, IOError, json.JSONDecodeError) as e:
        print(f"WARNING: Could not update proposal status in {source_file}: {e}", file=sys.stderr)
        return False


def _proposal_id_from_receipt(receipt_path):
    """The ``Proposal:`` id an APPLY_RECEIPT.md names, or ``None``.

    Tolerant by design: it feeds an audit record and a status update, and a
    receipt that cannot be read is a reason to record the rollback without
    a proposal id, never a reason not to record it.
    """
    try:
        with open(receipt_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Proposal:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def _receipt_result(receipt_path):
    """The receipt's current state: its LAST ``Result:`` line, or ``None``.

    :func:`write_receipt` writes ``Result: in_progress`` and every later
    transition appends another ``Result:`` line, so the last one wins.
    An unreadable receipt reports ``None``, which no caller treats as
    ``applied``.
    """
    result = None
    try:
        with open(receipt_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Result:"):
                    result = line.split(":", 1)[1].strip()
    except OSError:
        return None
    return result


def _rollback_refusal(ws, snap_dir, receipt_ts):
    """Why the snapshot at *snap_dir* may NOT be rolled back, or ``None``. Reads only; restores nothing.

    Returns ``(reason, receipt_path)``. ``reason`` is ``None`` only when all
    of these hold:

    * neither the snapshot directory nor its ``APPLY_RECEIPT.md`` is a
      symlink, and the receipt is a regular file inside the snapshot;
    * the receipt names a ``Proposal:``;
    * the receipt's current state (its last ``Result:`` line) is
      ``applied`` and it carries no ``RolledBack:`` line;
    * if that proposal is still on file, its ``Status`` is ``applied``
      (a proposal already rolled back has nothing left to undo).

    A snapshot directory with no receipt is never a rollback target: it is
    what an apply that failed its preconditions leaves behind, and it
    proves nothing was applied.
    """
    # The lexical (unresolved) path is what the symlink checks need, so it
    # cannot go through realpath; confine it to the applied dir by hand so a
    # hostile *receipt_ts* ("..", absolute) never reaches a filesystem call.
    applied_root = os.path.normpath(os.path.join(ws, "intelligence", "applied"))
    literal_snap = os.path.normpath(os.path.join(applied_root, receipt_ts))
    if not literal_snap.startswith(applied_root + os.sep):
        return "snapshot path escapes the applied directory", None
    if os.path.islink(literal_snap):
        return "the snapshot directory is a symlink", None
    literal_receipt = os.path.join(literal_snap, "APPLY_RECEIPT.md")
    if os.path.islink(literal_receipt):
        return "APPLY_RECEIPT.md is a symlink, not a receipt this workspace wrote", None
    if not os.path.lexists(literal_receipt):
        return "no APPLY_RECEIPT.md — a snapshot without a receipt proves no applied proposal", None
    try:
        receipt_path = _safe_resolve(snap_dir, "APPLY_RECEIPT.md")
    except ValueError as exc:
        return f"receipt path escaped the snapshot dir: {exc}", None
    if not os.path.isfile(receipt_path):
        return "APPLY_RECEIPT.md is not a regular file", None
    proposal_id = _proposal_id_from_receipt(receipt_path)
    if not proposal_id:
        return "the receipt names no Proposal", None
    state = _receipt_result(receipt_path)
    if state != "applied":
        return f"receipt state is {state!r}, not 'applied'", None
    try:
        with open(receipt_path, "r", encoding="utf-8") as fh:
            if any(line.startswith("RolledBack:") for line in fh):
                return "the receipt records an earlier rollback", None
    except OSError as exc:
        return f"receipt unreadable: {exc}", None
    proposal, _source = find_proposal(ws, proposal_id)
    if proposal is not None:
        status = str(proposal.get("Status", "")).strip()
        if status != "applied":
            return f"proposal {proposal_id} is {status!r}, not 'applied'", None
    return None, receipt_path


@holding_apply_locks
def rollback(ws, receipt_ts, reason="", strict=False):
    """Rollback from a receipt timestamp.

    Args:
        ws: Workspace path.
        receipt_ts: Receipt timestamp in YYYYMMDD-HHMMSS format.
        reason: Human-written rationale for the rollback. Required by the
            MCP-tool layer (``rollback_proposal``); empty strings are
            permitted here so internal callers (tests, snapshots) keep
            working without the discipline gate.
        strict: when ``True``, a restored workspace that fails the
            post-rollback precondition checks makes this return ``False``.
            Default ``False`` keeps the return value meaning "the restore
            happened" for the MCP layer, which uses it to decide whether to
            flush the recall cache — a stale cache over a restored tree is
            worse than a validation warning. The CLI opts in, so an
            automated caller reading only the exit code is never told a
            workspace that fails validation is sound.
    """
    ws = os.path.realpath(ws)
    # Sanitize receipt_ts: must match YYYYMMDD-HHMMSS format (no traversal)
    # \Z, not $: `$` also matches just before a trailing newline, so
    # "20260101-120000\n" passed this gate. No traversal followed (the class
    # admits no separator), but the gate is the stated reason the snapshot
    # path is safe, so it states exactly what it accepts.
    if not re.match(r"^\d{8}-\d{6}(?:-\d{1,2})?\Z", receipt_ts):
        print(f"ERROR: Invalid receipt timestamp format: {receipt_ts} (expected YYYYMMDD-HHMMSS)")
        return False

    try:
        snap_dir = _safe_resolve(ws, os.path.join("intelligence/applied", receipt_ts))
    except ValueError as e:
        print(f"ERROR: {e}")
        return False

    if not os.path.isdir(snap_dir):  # nosec — snap_dir is the resolved path from _safe_resolve; traversal already rejected
        print(f"ERROR: Snapshot directory not found: {snap_dir}")
        return False

    # Decide whether this snapshot may be rolled back at all — BEFORE the
    # restore. Only a snapshot whose receipt proves an applied, not yet
    # rolled-back proposal is a rollback target. Each check below closes a
    # path that used to rewind every write made after the snapshot:
    # a receipt-less snapshot dir (left by an apply that failed its
    # preconditions), a deleted receipt on an already rolled-back snapshot,
    # and a symlinked receipt (whose state check was skipped while the
    # restore still ran, so the caller heard "refused" after the rewind).
    refusal, _pre_receipt = _rollback_refusal(ws, snap_dir, receipt_ts)
    refusal, landed = later_write_refusal(ws, snap_dir) if refusal is None else (refusal, None)
    if refusal is not None:
        msg = f"ERROR: refusing rollback of {receipt_ts}: {refusal}"
        print(msg)
        print(msg, file=sys.stderr)
        _log.warning("rollback_refused", receipt_ts=receipt_ts, reason=refusal)
        return False
    rolled_back_proposal = _proposal_id_from_receipt(_pre_receipt) or ""
    print(f"Restoring from snapshot: {snap_dir}")
    with restore_only(landed):  # on Postgres exactly the rows the apply landed go back
        restore_snapshot(  # nosec — snap_dir validated by _safe_resolve above
            ws,
            snap_dir,
            action=ROLLBACK_VERB,
            actor="rollback",
            metadata={
                "door": "apply_engine.rollback",
                "receipt_ts": receipt_ts,
                "proposal_id": rolled_back_proposal,
                "strict": bool(strict),
            },
        )

    # Re-run checks
    print("\n--- Post-rollback checks ---")
    postcheck_ok, report = check_preconditions(ws)
    for r in report:
        print(f"  {r}")
    if not postcheck_ok:
        # check_preconditions shells out to the validator and the intel scan;
        # discarding its verdict here meant a rollback whose restored corpus
        # fails validation reported exactly like a clean one. Announced on
        # stdout (the MCP layer captures stdout into its `log`) and on stderr
        # (for the operator), and carried into the closing banner below.
        warning = (
            "WARNING: post-rollback validation FAILED — the workspace was restored, "
            "but the restored corpus does not pass the precondition checks above."
        )
        print(warning)
        print(warning, file=sys.stderr)
        _log.warning("rollback_postcheck_failed", receipt_ts=receipt_ts)

    # Update receipt under a FileLock; the redundant _safe_resolve makes the traversal guard explicit for CodeQL.
    try:
        receipt_path = _safe_resolve(snap_dir, "APPLY_RECEIPT.md")  # nosec — snap_dir validated; "APPLY_RECEIPT.md" is a literal constant
    except ValueError as exc:
        print(f"ERROR: receipt path escaped snapshot dir: {exc}", file=sys.stderr)
        return False
    if os.path.isfile(receipt_path):  # nosec — receipt_path validated by _safe_resolve
        receipt_lock = FileLock(receipt_path + ".lock", timeout=5.0)
        try:
            with receipt_lock, open(receipt_path, "a", encoding="utf-8") as f:  # nosec — receipt_path validated by _safe_resolve
                f.write(f"\nRolledBack: {_utc_stamp()}\n")
                f.write("Result: rolled_back\n")
                if reason:
                    # Same sanitization as _mark_proposal_status so a
                    # crafted reason can't corrupt the receipt's chain
                    # of Proposal/Status/Reason key lines.
                    sanitized = _sanitize_reason_for_markdown(reason.strip())
                    first, *rest = sanitized.split("\n")
                    f.write(f"Reason: {first}\n")  # nosec — first is from sanitized (no raw user input)
                    for line in rest:
                        f.write(f"  {line}\n")
        except LockTimeout as exc:
            print(
                f"WARNING: Could not acquire lock for rollback receipt {receipt_path}: {exc}",
                file=sys.stderr,
            )
        proposal_id = _proposal_id_from_receipt(receipt_path)
        status_persisted = True
        if proposal_id:
            _proposal, source_file = find_proposal(ws, proposal_id)
            if source_file:
                status_persisted = _mark_proposal_status(source_file, proposal_id, "rolled_back", reason=reason)
            if _proposal:
                _record_belief_update(ws, _proposal.get("TargetBlock", ""), 0.0, "rollback")
        if not status_persisted:
            print(
                "WARNING: rollback completed on workspace but proposal status update failed "
                "(lock contention or I/O). The file system reflects the rollback; the "
                "Markdown status marker does not.",
                file=sys.stderr,
            )
            return False
    else:  # pragma: no cover - _rollback_refusal proved the receipt exists before the restore
        msg = f"WARNING: APPLY_RECEIPT.md in {snap_dir} disappeared during the rollback; no rollback record was appended."
        print(msg)
        print(msg, file=sys.stderr)
        _log.warning("rollback_receipt_vanished", receipt_ts=receipt_ts, snap_dir=snap_dir)
        return False

    if not postcheck_ok:
        print(f"\n═══ ROLLED BACK from {receipt_ts} — POST-ROLLBACK VALIDATION FAILED ═══")
        if strict:
            return False
    else:
        print(f"\n═══ ROLLED BACK from {receipt_ts} ═══")
    return True


# ═══════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Mind Mem Apply Engine v1.0")
    parser.add_argument("proposal_id", nargs="?", help="ProposalId to apply (e.g. P-20260213-002)")
    parser.add_argument("workspace", nargs="?", default=".", help="Workspace path")
    parser.add_argument("--dry-run", action="store_true", help="Validate and show ops without executing")
    parser.add_argument("--rollback", metavar="TS", help="Rollback to receipt timestamp")
    args = parser.parse_args()

    ws = os.path.abspath(args.workspace)
    os.chdir(ws)

    if args.rollback:
        # strict: exit non-zero when the restored workspace fails validation,
        # so a CI step that reads only the exit code cannot mistake a corpus
        # that still fails its checks for a sound one.
        ok = rollback(ws, args.rollback, strict=True)
        sys.exit(0 if ok else 1)

    if not args.proposal_id:
        parser.error("proposal_id is required (or use --rollback)")

    ok, msg = apply_proposal(ws, args.proposal_id, dry_run=args.dry_run)
    print(f"\n{msg}")
    sys.exit(0 if ok else 1)
