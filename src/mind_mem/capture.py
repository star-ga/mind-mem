#!/usr/bin/env python3
"""mind-mem Auto-Capture Engine with Structured Extraction. Zero external deps.

SAFETY: This engine ONLY writes to intelligence/SIGNALS.md.
It NEVER writes to decisions/DECISIONS.md or tasks/TASKS.md directly.
All captured signals must go through /apply to become formal blocks.
This prevents memory poisoning from automated extraction errors.

Structured extraction pipeline:
1. Scans daily log for decision/task-like language
2. Extracts structured fields (subject, predicate, confidence)
3. Classifies signal priority based on language strength
4. Deduplicates against existing signals
5. Appends to intelligence/SIGNALS.md with full metadata

Usage:
    python3 -m mind_mem.capture [workspace_path]
    python3 -m mind_mem.capture . --scan-all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

from .block_provenance import PROVENANCE_FIELDS, clean_provenance_value
from .capture_block import SignalLanding, _one_line, _signal_block, _signal_status, landing_reply  # noqa: F401
from .enums import IngestTier
from .mind_filelock import FileLock
from .observability import get_logger, metrics
from .secret_text import privacy_filter, scrubbed
from .settings_text import one_call
from .storage.corpus_files import cli_door

_log = get_logger("capture")

#: Lock path suffix for the "read the file, derive the next id, write the
#: blocks" critical section.
#:
#: Deliberately NOT ``SIGNALS.md`` itself. ``BlockStore.write_block`` takes
#: ``FileLock(intelligence/SIGNALS.md)`` for its own splice, and
#: :class:`~mind_mem.mind_filelock.FileLock`'s intra-process layer is a plain
#: ``threading.Lock`` keyed on the lock path — not an ``RLock`` — so holding
#: the file's lock across the store call would deadlock capture against
#: itself and surface as a ``LockTimeout`` ten seconds later. A separate
#: path gives concurrent capture runs the mutual exclusion the daily id
#: counter needs, and leaves the file's own lock to the writer that actually
#: touches the bytes.
_DERIVE_LOCK_SUFFIX = ".capture"
#: Seconds a writer waits for the id lock of a day: long enough for many writers queued behind one another.
_DERIVE_LOCK_WAIT = 60.0


# --------------------------------------------------------------------------- Pattern definitions with confidence and priority
# ---------------------------------------------------------------------------

DECISION_PATTERNS = [
    # High confidence decision patterns
    (r"\bwe(?:'ll| will| decided| agreed| chose| went with)\b", "decision", "high"),
    (r"\bdecided to\b", "decision", "high"),
    (r"\bfrom now on\b", "decision", "high"),
    (r"\bgoing forward\b", "decision", "high"),
    (r"\bno longer\b", "decision", "high"),
    # Medium confidence decision patterns
    (r"\blet'?s go with\b", "decision", "medium"),
    (r"\bswitching to\b", "decision", "medium"),
    (r"\binstead of\b", "decision", "medium"),
    (r"\bwe('re| are) (moving|switching|changing)\b", "decision", "medium"),
    (r"\bapproved\b", "decision", "medium"),
    (r"\bfinalized\b", "decision", "medium"),
    # Low confidence decision patterns (contextual)
    (r"\bprefer\b.*\bover\b", "decision", "low"),
    (r"\bdefault\b.*\bwill be\b", "decision", "low"),
    # High confidence task patterns
    (r"\baction item\b", "task", "high"),
    (r"\bdeadline\b", "task", "high"),
    (r"\bby end of\b", "task", "high"),
    (r"\bmust\b.*\bbefore\b", "task", "high"),
    (r"\bblocked on\b", "task", "high"),
    # Medium confidence task patterns
    (r"\bneed to\b", "task", "medium"),
    (r"\btodo\b", "task", "medium"),  # English prose detector — not a TaskStatus comparison
    (r"\bfollow up\b", "task", "medium"),
    (r"\bshould\b.*\bbefore\b", "task", "medium"),
    (r"\bnext step\b", "task", "medium"),
    (r"\brequires\b", "task", "medium"),
    # Low confidence task patterns
    (r"\bwould be nice\b", "task", "low"),
    (r"\bsomeday\b", "task", "low"),
    (r"\bmaybe\b.*\bshould\b", "task", "low"),
]

# Patterns that indicate a line IS already cross-referenced
XREF_PATTERN = re.compile(r"\b[DT]-\d{8}-\d{3}\b")

# Priority mapping from confidence
CONFIDENCE_TO_PRIORITY = {"high": "P1", "medium": "P2", "low": "P3"}


def content_hash(text: str) -> str:
    """SHA256 hash of normalized text for dedup.

    Normalization: lowercase, collapse whitespace, strip.
    """
    normalized = re.sub(r"\s+", " ", text.lower().strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Structured extraction
# ---------------------------------------------------------------------------


def extract_structure(text: str, sig_type: str, pattern: str) -> dict:
    """Extract structured fields from captured text.

    Returns dict with subject, predicate, object, and tags.
    Uses simple heuristic extraction — not NLP, but good enough
    for triage purposes.
    """
    tags: list[str] = []
    structure: dict = {
        "subject": "",
        "predicate": "",
        "object": "",
        "tags": tags,
    }

    text_lower = text.lower()

    # Extract subject: first noun-like phrase before the verb
    # Decision: "We decided to use PostgreSQL" -> subject="we"
    # Task: "Need to fix the auth module" -> subject=""
    if sig_type == "decision":
        subject_match = re.match(r"^([\w\s]+?)(?:decided|agreed|chose|will|'ll)", text_lower)
        if subject_match:
            structure["subject"] = subject_match.group(1).strip()

    # Extract object: key phrase after the verb
    obj_patterns = [
        r"(?:use|using|chose|with|to)\s+(\S+(?:\s+\S+)?)",
        r"(?:switching to|moving to)\s+(\S+(?:\s+\S+)?)",
        r"(?:fix|update|implement|add|remove|create)\s+(?:the\s+)?(\S+(?:\s+\S+)?)",
    ]
    for pat in obj_patterns:
        m = re.search(pat, text_lower)
        if m:
            structure["object"] = m.group(1).strip()[:50]
            break

    # Extract tags from common keywords
    tag_keywords = {  # nosec B105 — values are tag-category labels, not passwords; "security" refers to the tag name
        "database": "database",
        "db": "database",
        "postgres": "database",
        "auth": "security",
        "security": "security",
        "token": "security",
        "api": "api",
        "endpoint": "api",
        "rest": "api",
        "deploy": "deployment",
        "ci": "deployment",
        "cd": "deployment",
        "test": "testing",
        "spec": "testing",
        "coverage": "testing",
        "bug": "bugfix",
        "fix": "bugfix",
        "error": "bugfix",
        "infra": "infrastructure",
        "server": "infrastructure",
        "perf": "performance",
        "latency": "performance",
        "slow": "performance",
    }
    for keyword, tag in tag_keywords.items():
        if keyword in text_lower and tag not in tags:
            tags.append(tag)

    return structure


# ---------------------------------------------------------------------------
# Log scanning
# ---------------------------------------------------------------------------


def find_today_log(workspace: str) -> tuple[str | None, str]:
    """Find today's daily log file."""
    today = datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(workspace, "memory", f"{today}.md")
    if os.path.isfile(path):
        return path, today
    return None, today


def find_all_logs(workspace: str, days: int = 7) -> list[tuple[str, str]]:
    """Find recent daily log files for batch scanning. Only a missing ``memory`` folder gives none: every other error raises."""
    try:
        with os.scandir(os.path.join(workspace, "memory")) as entries:
            files = {entry.name: entry.path for entry in entries if entry.is_file()}
    except FileNotFoundError:
        return []
    logs: list[tuple[str, str]] = []
    cutoff = datetime.now()
    for _ in range(days):
        date = cutoff.strftime("%Y-%m-%d")
        if f"{date}.md" in files:
            logs.append((files[f"{date}.md"], date))
        cutoff = cutoff - timedelta(days=1)
    return logs


def scan_log(log_path: str) -> list[dict]:
    """Scan a daily log for uncaptured decisions/tasks with structured extraction."""
    signals = []
    with open(log_path, "r", encoding="utf-8") as f:
        lines = privacy_filter(f.read()).split("\n")

    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # Skip if already cross-referenced
        if XREF_PATTERN.search(stripped):
            continue

        for pattern, sig_type, confidence in DECISION_PATTERNS:
            if re.search(pattern, stripped, re.IGNORECASE):
                structure = extract_structure(stripped, sig_type, pattern)
                # Coding-schema classifier (ADR/CODE/PERF/ALGO/BUG) —
                # overrides the pattern type when the text clearly
                # matches a specialised coding schema. Keeps the
                # original pattern-based type as a fallback when no
                # coding schema applies.
                coding_type = _classify_coding_type(stripped)
                if coding_type:
                    sig_type = coding_type
                signals.append(
                    {
                        "line": i,
                        "type": sig_type,
                        "text": stripped[:150],
                        "pattern": pattern,
                        "confidence": confidence,
                        "priority": CONFIDENCE_TO_PRIORITY[confidence],
                        "structure": structure,
                    }
                )
                break  # one match per line is enough

    return signals


def _classify_coding_type(text: str) -> str | None:
    """Best-effort coding-schema classification. Never raises."""
    try:
        from .coding_schemas import classify_coding_block

        return classify_coding_block(text)
    except Exception:  # pragma: no cover — best-effort
        return None


def _store_day_index(store: Any, today_compact: str, counter: int) -> tuple[dict[str, str], int]:
    """``{ContentHash: id}`` of today's blocks the store holds from *counter* on, and the next id.

    The Markdown backend returns ``({}, counter)`` without a store call:
    there the file already holds every block. Elsewhere the contiguous run
    of taken ids is read, so their ``ContentHash`` values join the dedup
    set. A block beyond a gap in that run is not read: it keeps its id,
    but a repeat of it lands as a new block.
    """
    from .block_store import MarkdownBlockStore

    if isinstance(store, MarkdownBlockStore):
        return {}, counter
    found: dict[str, str] = {}
    n = counter
    while n < 1000:
        sig_id = f"SIG-{today_compact}-{n:03d}"
        block = store.get_by_id(sig_id)
        if block is None:
            break
        if block.get("ContentHash"):
            found.setdefault(str(block["ContentHash"]), sig_id)
        n += 1
    return found, n


def _store_day_run(store: Any, today_compact: str, counter: int) -> tuple[set[str], int]:
    """Hashes of today's blocks the store holds from *counter* on, and the next id after them."""
    found, n = _store_day_index(store, today_compact, counter)
    return set(found), n


def _free_signal_ids(store: Any, today_compact: str, counter: int, wanted: int) -> list[str]:
    """Return *wanted* unused ``SIG-<today>-NNN`` ids, counting from *counter*.

    *counter* comes from ``intelligence/SIGNALS.md``, which is the whole
    corpus only for the Markdown backend; any other backend (Postgres) is
    asked id by id. The write is create-only (:func:`land_signals`), so an
    id taken after this probe is refused there, never replaced.

    Raises :class:`~mind_mem.block_create.IdSpaceExhausted` when the day has
    fewer than *wanted* free ids (at most 999): a signal is never left out
    while the call reports success.
    """
    import itertools

    from .block_create import IdSpaceExhausted
    from .block_store import MarkdownBlockStore

    candidates = (f"SIG-{today_compact}-{n:03d}" for n in range(counter, 1000))
    if isinstance(store, MarkdownBlockStore):
        free = [sig_id for _, sig_id in zip(range(wanted), candidates)]
    else:  # shortcut: one get_by_id per probed id; upgrade to one prefix query when days carry hundreds
        free = list(itertools.islice((sig_id for sig_id in candidates if store.get_by_id(sig_id) is None), wanted))
    if len(free) < wanted:
        raise IdSpaceExhausted(f"SIG-{today_compact}: {wanted} new signal id(s) needed, {len(free)} free of 999; not written")
    return free


def signal_key(sig: dict) -> str:
    """The identity of a proposal: its text, and the rationale, tags and confidence that go with it.

    A bare text keeps the plain :func:`content_hash`, so earlier stores match. The structured form is a JSON array."""
    structure = sig.get("structure") or {}
    rationale = str(structure.get("rationale") or "")
    tags = [str(tag) for tag in structure.get("tags") or []]
    if not rationale:
        return content_hash(sig["text"])
    extra = [str(sig.get(key, "")) for key in ("confidence", "type")]
    return content_hash(json.dumps(["signal-v2", str(sig["text"]), rationale, tags, *extra]))  # a JSON array: no boundary moves


def _hash_index(text: str) -> dict[str, str]:
    """``{ContentHash: SIG id}`` for the blocks of *text* (the SIGNALS.md file)."""
    out: dict[str, str] = {}
    current = ""
    for line in text.splitlines():
        found = re.match(r"\[(SIG-\d{8}-\d{3})\]", line)
        if found:
            current = found.group(1)
        elif line.startswith("ContentHash: "):
            out.setdefault(line[len("ContentHash: ") :].strip(), current)
    return out


def land_signals(
    workspace: str,
    signals: list[dict],
    date_str: str,
    *,
    provenance: Mapping[str, object] | None = None,
) -> SignalLanding:
    """Land captured signals as governed ``SIG-`` blocks. Returns a :class:`SignalLanding`.

    Every signal goes through ``BlockStore.write_block`` inside one
    :meth:`~mind_mem.governance_gate.GovernanceGate.admit_batch` scope at
    :attr:`~mind_mem.enums.IngestTier.AUTO_CAPTURE`, so the receipt is
    minted before a byte lands and ``write_block``'s first statement —
    :func:`~mind_mem.admission.require_admission` — refuses any write the
    receipt does not cover, and any status the tier may not mint.

    **Why it is not an ``open(..., "a")`` any more.** This function used
    to hand-write the ``[SIG-…]`` text into ``intelligence/SIGNALS.md``
    with the admission as a *conditional* scope::

        _gate = _get_gate(workspace)          # except Exception: return None
        _scope = _gate.admit_batch(...) if _gate is not None else nullcontext()

    which is fail-OPEN in the one direction that matters: a gate that
    cannot be constructed produced ``None``, the conditional silently
    substituted a no-op scope, and the signal was written anyway with a
    success returned. Measured on a fresh workspace, with
    ``memory/hash_chain_v2.db`` replaced by a directory (an unwritable or
    corrupted ledger — the realistic trigger, not a monkeypatch):
    ``get_gate`` raised ``OperationalError`` and ``append_signals``
    returned 1 with the block in the corpus, the hash chain at +0 and the
    evidence chain at +0. ``tests/test_governed_write_paths`` passed
    throughout, because ``admit_batch`` appears textually in the function
    and the scanner could not see that a conditional expression had an
    ungated arm — which is why that scanner now rejects the shape.

    There is no fallback now, by construction rather than by an
    ``except`` clause someone must remember to keep narrow: nothing here
    can write a corpus file, because nothing here opens one. A gate that
    cannot open cannot mint a receipt, and ``write_block`` without a
    receipt raises :class:`~mind_mem.admission.UngatedWriteError`. The
    caller sees the failure instead of a count.

    The daily counter starts from ``intelligence/SIGNALS.md`` on disk,
    which is authoritative only while ``get_block_store`` resolves to the
    Markdown backend (the default). On any other backend the file stops
    changing, so :func:`_free_signal_ids` asks the store for each
    candidate id and skips the taken ones. Before that check, a
    Postgres-backed workspace gave every signal of a day the id ``-001``
    and ``write_block`` replaced the block written before it: one SIG
    block survived per day while every call returned 1.

    deferred: on a non-Markdown backend the ``ContentHash`` dedup covers the
    file plus today's run of store blocks (:func:`_store_day_run`), so an
    exact repeat of a signal from an earlier day lands as a new block
    instead of being skipped. That duplicates, it does not destroy.
    Upgrade path: derive the whole hash set through the store as
    ``intel_scan._recorded_findings`` does, once it can be done without
    paying a whole-corpus parse per call (measured 0.25 s for ``get_all``
    against 0.005 s for the file read on a 2,750-block workspace, on a
    path that includes the ``observe_signal`` MCP tool).

    **Ids are claimed, not assumed.** Each block is written with
    :func:`~mind_mem.block_create.create_block`, which stores a block only
    when its id is free. The counter is read from the file and the store, but
    another writer (a second workspace folder on the same Postgres database,
    another host) can take an id between that read and the write; the write
    then fails, the round ends and the signals not yet landed are planned
    again from a fresh read. No stored signal is replaced, and every landed
    block is read back by its id before the call returns.

    **Retries are told apart from new content.** A signal whose :func:`signal_key` is already
    stored lands nothing and is reported in ``SignalLanding.duplicates`` with the id that holds
    it. A signal that shares only its opening words with a stored one is a new signal.
    """
    from .codepoint_sanitize import sanitize_enabled_for_workspace, sanitize_structure

    if sanitize_enabled_for_workspace(workspace):  # a character that a reviewer does not see never lands
        signals = [sanitize_structure(sig) for sig in signals]
    signals_path = os.path.join(workspace, "intelligence", "SIGNALS.md")
    try:  # no SIGNALS.md: nothing lands; every other stat error reaches the caller
        os.stat(signals_path)
    except FileNotFoundError:
        return SignalLanding()

    from .block_create import land_batch
    from .governance_gate import get_gate
    from .storage import get_block_store

    today_compact = date_str.replace("-", "")
    duplicates: list[tuple[str, str]] = []
    planned_text: list[str] = []
    # shortcut: the id walk under this lock reads once per stored id of the day (0.2 s at 240);
    # upgrade to one prefix query when days carry thousands.
    with FileLock(signals_path + _DERIVE_LOCK_SUFFIX, timeout=_DERIVE_LOCK_WAIT):
        # Built before any scope opens: a store that cannot be constructed
        # must not leave an authorisation record behind for a write that
        # never happened.
        store = get_block_store(workspace)

        def plan(pending: Any) -> list[tuple[dict, dict[str, Any]]]:
            # Re-read on every round: a writer that took an id since the last
            # round has also moved the counter and may have stored a repeat.
            with open(signals_path, "r", encoding="utf-8") as f:
                existing = f.read()
            today_ids = [eid for eid in re.findall(r"\[SIG-(\d{8}-\d{3})\]", existing) if eid.startswith(today_compact)]
            counter = max((int(eid[9:]) for eid in today_ids), default=0) + 1
            held = _hash_index(existing)
            day_held, counter = _store_day_index(store, today_compact, counter)
            held.update(day_held)
            excerpts = set(re.findall(r"^Excerpt: (.*)$", existing, re.MULTILINE))
            fresh: list[dict] = []
            for sig in pending:
                sig_hash = signal_key(sig)
                plain = sig_hash == content_hash(sig["text"])
                if sig_hash in held or (plain and _one_line(str(sig["text"])[:500]) in excerpts):
                    if (sig_hash, held.get(sig_hash, "")) not in duplicates:
                        duplicates.append((sig_hash, held.get(sig_hash, "")))
                    continue
                sig["content_hash"] = sig_hash
                fresh.append(sig)
            # At most 999 signals per day (``SIG-YYYYMMDD-###``); more raise IdSpaceExhausted.
            ids = _free_signal_ids(store, today_compact, counter, len(fresh))
            blocks = [_signal_block(sig, sig_id, date_str) for sig, sig_id in zip(fresh, ids)]
            # Bind the gate's side mapping to the payload that will actually be
            # persisted. Otherwise required provenance can pass the gate while
            # _signal_block emits no corresponding fields.
            for block in blocks if provenance else ():
                for prov_param, prov_field in PROVENANCE_FIELDS.items():
                    prov_val = provenance.get(prov_param, provenance.get(prov_field))  # type: ignore[union-attr]
                    prov_clean = clean_provenance_value(prov_param, prov_val) if prov_val is not None else ""
                    if prov_clean:
                        block[prov_field] = prov_clean
            planned_text[:] = [str(sig["text"]) for sig in fresh[: len(blocks)]]
            return list(zip(fresh, blocks))

        def scope(ids: list[str]) -> Any:
            return get_gate(workspace).admit_batch(
                action="WRITE",
                batch_id=f"capture-{today_compact}",
                block_ids=ids,
                content="\n".join(planned_text),
                tier=IngestTier.AUTO_CAPTURE,
                actor="capture",
                target_file=signals_path,
                provenance=provenance,
            )

        blocks = land_batch(store, signals, plan, scope, readback=(readback := dict[str, str]()))
        digests = tuple((str(block["_id"]), readback[str(block["_id"])]) for block in blocks)
    return SignalLanding(tuple(blocks), tuple(duplicates), digests)


def _by_policy(workspace: str, signals: list[dict]) -> tuple[list[dict], int]:
    """The signals as ``v4.redaction`` lets them reach disk, and how many it left out."""
    from .compliance.text_screen import TextRefused, TextScreen

    if not signals:
        return signals, 0
    try:
        screen = TextScreen(workspace)
    except TextRefused:
        return [], len(signals)
    if screen.is_off:
        return signals, 0
    kept = []
    for signal in signals:
        try:
            kept.append(screen.structure(signal, target="signals"))
        except TextRefused:
            continue
    return kept, len(signals) - len(kept)


@one_call()
def append_signals(
    workspace: str,
    signals: list[dict],
    date_str: str,
    *,
    provenance: Mapping[str, object] | None = None,
) -> int:
    """Land captured signals as governed ``SIG-`` blocks. Returns the count that landed.

    See :func:`land_signals` for the ids, the dedup rule and the read-back.

    The credentials in every text are masked first, before a hash, an id or a
    receipt is made of it: what lands here was found by a scan, and nobody
    chose its words. Then the ``v4.redaction`` policy of the workspace decides:
    ``redact`` masks its findings, and ``reject`` leaves the signal out. A
    policy that is malformed leaves out every signal. The count goes to stderr,
    and no error leaves here for it: a hook goes on.
    """
    signals, left_out = _by_policy(workspace, [scrubbed(sig) for sig in signals])
    if left_out:
        _log.warning("signals_left_out", count=left_out)
        print(f"{left_out} signal(s) left out by the v4.redaction policy", file=sys.stderr)
    # The number of blocks that actually landed, not ``len(signals)``: the two
    # differ once the daily cap bites or a signal is already stored.
    return len(land_signals(workspace, signals, date_str, provenance=provenance).landed)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mind-mem-capture",
        description="Scan the daily log for uncaptured decisions and tasks and append them as signals.",
    )
    parser.add_argument("workspace", nargs="?", default=".", help="workspace directory (default: .)")
    parser.add_argument("--scan-all", action="store_true", help="scan the last 7 days of logs, not only today's")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    with cli_door((args := _parse_args(argv)).workspace):  # a failed start: ERROR, the cause and the workspace on stderr, exit 1
        workspace = os.path.abspath(args.workspace)

        scan_all = args.scan_all

        if scan_all:
            logs = find_all_logs(workspace, days=7)
            if not logs:
                print("capture: no daily logs found in last 7 days")
                return
            total_detected = 0
            total_written = 0
            for log_path, date_str in logs:
                signals = scan_log(log_path)
                if signals:
                    written = append_signals(workspace, signals, date_str)
                    total_detected += len(signals)
                    total_written += written
            _log.info("batch_scan_complete", logs=len(logs), detected=total_detected, written=total_written)
            metrics.inc("signals_detected", total_detected)
            metrics.inc("signals_written", total_written)
            print(f"capture: scanned {len(logs)} log(s) — {total_detected} detected, {total_written} new signals")
        else:
            log_path, date_str = find_today_log(workspace)  # type: ignore[assignment]
            if not log_path:
                print(f"capture: no daily log for {date_str}, nothing to scan")
                return

            signals = scan_log(log_path)
            if not signals:
                print(f"capture: {date_str} — 0 uncaptured items")
                return

            written = append_signals(workspace, signals, date_str)
            _log.info("scan_complete", date=date_str, detected=len(signals), written=written)
            metrics.inc("signals_detected", len(signals))
            metrics.inc("signals_written", written)
            print(f"capture: {date_str} — {len(signals)} detected, {written} new signals appended")


if __name__ == "__main__":
    main()
