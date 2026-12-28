#!/usr/bin/env python3
"""mind-mem Session Summarizer. Zero external deps.

Generates structured session summaries from Claude Code JSONL
transcripts. Extracts topics, files touched, decisions, and duration.

Writes:
  - Summary blocks [SESS-YYYYMMDD-NNN] to summaries/daily/YYYY-MM-DD.md
  - Linking signal to intelligence/SIGNALS.md

GOVERNANCE. Both writes are admitted under
:attr:`~mind_mem.enums.IngestTier.AUTO_CAPTURE` before a byte lands. That
tier's :data:`~mind_mem.enums.INITIAL_STATUS` row is ``PENDING``, which is
not in :data:`~mind_mem.enums.SERVABLE`, so nothing this module writes is
recallable until a governance proposal releases it. The summary block
carries that status explicitly rather than inheriting it by accident:
``summaries/`` is outside ``_recall_constants.CORPUS_FILES`` today, and a
door whose safety rests on a directory listing somewhere else is one
refactor away from being a leak.

The content is transcript text the operator never reviewed -- a summary is
a DERIVED artifact, not a trusted one -- so it goes through the same door
as any other auto-capture.

Usage:
    python3 -m mind_mem.session_summarizer workspace/ --transcript path/to.jsonl
    python3 -m mind_mem.session_summarizer workspace/ --scan-recent
"""

from __future__ import annotations

import os
import re
from collections import Counter
from datetime import datetime

from .block_create import verify_text_block
from .capture import append_signals
from .enums import INITIAL_STATUS, IngestTier
from .mind_filelock import FileLock
from .observability import get_logger, metrics
from .private_files import make_dirs
from .sealed_text import append_text, blocks_reader, text_of
from .secret_text import privacy_filter
from .storage.corpus_files import cli_door, start_reader
from .transcript_capture import SCAN_NOTE, TRANSCRIPT_PATTERNS, encodable_text, find_recent_transcripts, read_listed, read_transcript

_log = get_logger("session_summarizer")

#: The tier every write in this module is admitted under. A session summary
#: is transcript-derived text nobody reviewed, which is exactly what
#: AUTO_CAPTURE names -- the same tier ``capture.append_signals`` already
#: uses for the linking signal this module emits beside the summary.
SUMMARY_TIER = IngestTier.AUTO_CAPTURE

#: The status the summary block declares, READ OFF the one table that
#: decides it rather than spelled as a literal here. A second hand-written
#: copy of "pending" is a second place for the answer to drift; this way a
#: change to INITIAL_STATUS moves the block with it.
_SUMMARY_STATUS_OR_NONE = INITIAL_STATUS[SUMMARY_TIER]
#: Fail at import if this tier mints no status. ``INITIAL_STATUS`` maps some
#: tiers to ``None`` on purpose (RESTAMP and STORE_MIGRATION carry the existing
#: status forward), and an UNSTATED status is SERVABLE -- so a ``None`` here
#: would silently publish every session summary instead of withholding it.
#: This is the invariant, not a type-checker appeasement: if someone retiers
#: the summarizer to a carry-forward tier, the import fails loudly rather than
#: the summaries quietly becoming world-readable.
if _SUMMARY_STATUS_OR_NONE is None:  # pragma: no cover - import-time invariant
    # NOT an ``assert``: ``python -O`` strips those, and an invariant that
    # disappears under an optimisation flag is not an invariant. This one
    # decides whether session summaries are withheld or published, so it has to hold in every interpreter mode.
    raise RuntimeError(
        f"session summaries are written under tier {SUMMARY_TIER!r}, which mints "
        "no initial status; an unstated status is SERVABLE, so this would "
        "publish them"
    )
SUMMARY_STATUS = _SUMMARY_STATUS_OR_NONE


# ---------------------------------------------------------------------------
# File path extraction
# ---------------------------------------------------------------------------

FILE_PATH_RE = re.compile(r"(?:/home/\w+/[\w./-]+|(?:\./|\.\./)[\w./-]+|[\w-]+/[\w./-]+\.\w{1,6})")

# Proper noun / topic extraction (capitalized words, 2+ chars, not common words)
COMMON_WORDS = frozenset(
    {
        "redacted",  # the mark of a removed credential, no topic
        "the",
        "and",
        "for",
        "are",
        "but",
        "not",
        "you",
        "all",
        "can",
        "has",
        "her",
        "was",
        "one",
        "our",
        "out",
        "its",
        "his",
        "how",
        "man",
        "new",
        "now",
        "old",
        "see",
        "way",
        "may",
        "day",
        "too",
        "any",
        "who",
        "boy",
        "did",
        "get",
        "let",
        "say",
        "she",
        "use",
        "been",
        "call",
        "each",
        "from",
        "have",
        "just",
        "make",
        "than",
        "that",
        "them",
        "then",
        "this",
        "very",
        "when",
        "with",
        "also",
        "back",
        "been",
        "come",
        "could",
        "first",
        "into",
        "like",
        "long",
        "look",
        "only",
        "over",
        "such",
        "take",
        "will",
        "about",
        "could",
        "every",
        "found",
        "great",
        "here",
        "still",
        "their",
        "these",
        "think",
        "those",
        "under",
        "where",
        "which",
        "while",
        "would",
        "after",
        "before",
        "should",
        "right",
        "through",
        "true",
        "false",
        "none",
        "null",
        "error",
        "warning",
        "info",
        "debug",
        "import",
        "export",
        "return",
        "function",
        "class",
        "const",
        "file",
        "line",
        "type",
        "name",
        "path",
        "data",
        "code",
        "test",
        "added",
        "instead",
        "using",
        "here",
        "need",
        "want",
        "sure",
        "okay",
        "done",
        "note",
        "update",
        "change",
        "check",
        "create",
        "delete",
        "read",
        "write",
        "run",
        "start",
        "stop",
        "open",
        "close",
    }
)

TOPIC_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_-]{2,})\b")


def file_hash(path: str) -> str:
    """The ``read_transcript`` digest of *path* (the same reader: full 64 KB prefix, UTF-8 checked); errors raise."""
    return read_transcript(path)[1]


# ---------------------------------------------------------------------------
# Summary extraction
# ---------------------------------------------------------------------------


def extract_summary(messages: list[dict]) -> dict:
    """Extract structured summary from parsed transcript messages.

    Returns dict with: topics, files, decisions, message_count, roles.
    """
    all_text = []
    files: Counter[str] = Counter()
    topics: Counter[str] = Counter()
    decisions = []
    roles: Counter[str] = Counter()

    for msg in messages:
        text = privacy_filter(msg["content"])
        role = msg["role"]
        all_text.append(text)
        roles[role] += 1

        # Extract file paths
        for fp in FILE_PATH_RE.findall(text):
            # Normalize: strip trailing punctuation
            fp = fp.rstrip(".,;:)")
            if len(fp) > 5:
                files[fp] += 1

        # Extract topics (proper nouns / identifiers)
        for t in TOPIC_RE.findall(text):
            if t.lower() not in COMMON_WORDS and len(t) > 2:
                topics[t] += 1

        # Check for decision/correction patterns
        for pattern, sig_type, confidence in TRANSCRIPT_PATTERNS:
            if pattern.search(text):
                excerpt = text[:150].strip()
                if excerpt and len(excerpt) > 15:
                    decisions.append(
                        {
                            "type": sig_type,
                            "confidence": confidence,
                            "excerpt": excerpt,
                            "role": role,
                        }
                    )
                break

    return {
        "topics": topics.most_common(15),
        "files": files.most_common(20),
        "decisions": decisions[:10],
        "message_count": len(messages),
        "roles": dict(roles),
    }


def format_summary_block(
    sess_id: str,
    transcript_path: str,
    summary: dict,
    transcript_hash: str,
) -> str:
    """Format a SESS block for summaries/daily/*.md. Each value from the transcript goes through the store's value escape."""
    from .block_store import _stored_value as esc  # a message line never adds a field, a block or an end of block

    lines = [
        f"[{sess_id}]",
        f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        # Declared, not implied: `is_servable` fails closed on a block with no Status at all,
        # and a block that states its own withheld status is auditable by reading it.
        f"Status: {SUMMARY_STATUS.value}",
        f"Source: {esc(encodable_text(transcript_path))}",
        f"Messages: {summary['message_count']}",
        f"Roles: {esc(', '.join(f'{k}={v}' for k, v in summary['roles'].items()))}",
    ]

    if summary["topics"]:
        top_topics = [f"{t} ({c})" for t, c in summary["topics"][:10]]
        lines.append(f"Topics: {esc(', '.join(top_topics))}")

    if summary["files"]:
        lines.append(f"Files: {esc(', '.join(f for f, _ in summary['files'][:10]))}")

    if summary["decisions"]:
        lines.append("Decisions:")
        for d in summary["decisions"][:5]:
            item = f"[{d['confidence']}] {d['type']}: {d['excerpt'][:80]}"
            lines.append(f"  - {esc(item, list_item=True)}")

    lines += [f"TranscriptHash: {transcript_hash}", ""]  # last: a block that was cut by a full disk is not taken for a whole one
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Write summary
# ---------------------------------------------------------------------------


def _read_text(path: str) -> str:
    """The text of *path*, or "" when it does not exist. Every other error reaches the caller."""
    try:
        return text_of(path)  # a sealed file is opened with its key
    except FileNotFoundError:
        return ""


def _next_sess_id(day_text: str, today_compact: str) -> str:
    """The next free session id of the day, read from the text of the day's file."""
    used = re.findall(rf"\[SESS-{today_compact}-(\d{{3}})\]", day_text)
    return f"SESS-{today_compact}-{max((int(x) for x in used), default=0) + 1:03d}"


def _link(workspace: str, sess_id: str, transcript_path: str, summary: dict, today: str) -> None:
    """Land the signal that names the summary *sess_id*."""
    name = encodable_text(os.path.basename(transcript_path))
    counts = f"{summary['message_count']} msgs, {len(summary['topics'])} topics, {len(summary['decisions'])} decisions"
    signal = {
        "line": 0,
        "type": "summary",
        "text": f"Session summary {sess_id} from {name} ({counts})",
        "pattern": "auto-capture-summary",
        "confidence": "medium",
        "priority": "P2",
        "structure": {"subject": sess_id, "object": name, "tags": ["session-summary"]},
    }
    append_signals(workspace, [signal], today)


def _link_again(workspace: str, transcript_path: str, messages: list[dict], t_hash: str, day_text: str, today: str) -> None:
    """Land the signal of a summary that is stored without it: the run that wrote the summary ended before its signal landed."""
    above = re.findall(r"^\[(SESS-\d{8}-\d{3})\]", day_text.partition(t_hash)[0], re.M)
    if above and f"Session summary {above[-1]} from" not in _read_text(os.path.join(workspace, "intelligence", "SIGNALS.md")):
        _link(workspace, above[-1], transcript_path, extract_summary(messages), today)


def write_summary(
    workspace: str,
    transcript_path: str,
    messages: list[dict],
    dry_run: bool = False,
    transcript_hash: str | None = None,
) -> str | None:
    """Write a session summary; its ID, or None if skipped (dedup). *transcript_hash* is the
    ``read_transcript`` digest (16 hex chars, else ValueError) of the bytes *messages* came from;
    without it the file is read once here, and that one digest serves every check and record."""
    today = datetime.now().strftime("%Y-%m-%d")
    summary_dir = os.path.join(workspace, "summaries", "daily")
    summary_file = os.path.join(summary_dir, f"{today}.md")

    if transcript_hash is not None and not re.fullmatch(r"[0-9a-f]{16}", transcript_hash):
        raise ValueError(f"transcript_hash is not a 16-hex digest: {transcript_hash!r}")
    start_reader(workspace)  # the store starts first: a failed encrypted start refuses before any read
    t_hash = file_hash(transcript_path) if transcript_hash is None else transcript_hash  # dedup key and TranscriptHash
    if t_hash in (day_text := _read_text(summary_file)):
        _log.info("summary_skipped_dedup", transcript=transcript_path, hash=t_hash)
        if not dry_run:
            _link_again(workspace, transcript_path, messages, t_hash, day_text, today)
        return None

    summary = extract_summary(messages)
    if summary["message_count"] < 3:
        _log.info("summary_skipped_too_short", messages=summary["message_count"])
        return None
    today_compact = today.replace("-", "")
    if dry_run:
        sess_id = _next_sess_id(day_text, today_compact)
        print(f"[DRY RUN] Would write {sess_id}:\n{format_summary_block(sess_id, transcript_path, summary, t_hash)}")
        return sess_id

    # Admit BEFORE the bytes land and let a refusal propagate: a door that writes when it cannot
    # reach the gate is a door with no gate. The dedup check and the id counter are read under the
    # file lock, so two writers on one day never pick the same id. Lazy import: governance_gate
    # pulls in the hash chain, and this module is also a plain CLI.
    from .compliance.text_screen import TextRefused, TextScreen
    from .governance_gate import get_gate

    make_dirs(summary_dir)  # here, not above: a dry run creates no folder
    with FileLock(summary_file):
        if t_hash in (day_text := _read_text(summary_file)):
            _log.info("summary_skipped_dedup", transcript=transcript_path, hash=t_hash)
            return None
        sess_id = _next_sess_id(day_text, today_compact)
        block = format_summary_block(sess_id, transcript_path, summary, t_hash)
        try:
            block = TextScreen(workspace).texts({"summary": block}, target=f"session_summary.{sess_id}")["summary"]
        except TextRefused as exc:
            _log.warning("summary_text_refused", hash=t_hash, reason=str(exc))
            return None
        with get_gate(workspace).admit_block(
            action="WRITE",
            block_id=sess_id,
            content=block,
            tier=SUMMARY_TIER,
            actor="session_summarizer",
            target_file=summary_file,
            metadata={"source": encodable_text(os.path.basename(transcript_path)), "transcript_hash": t_hash},
        ):
            header = f"# Session Summaries — {today}\n\n---\n\n"  # read under this lock: a new (or empty) day file
            if day_text:
                header = "" if day_text.endswith("\n") else "\n"  # the end of a line that a full disk cut
            append_text(summary_file, f"{header}{block}\n---\n\n")
            verify_text_block(summary_file, block, read=blocks_reader(start_reader(workspace)))  # read-after-write, still under the lock

    _link(workspace, sess_id, transcript_path, summary, today)

    _log.info(
        "summary_written",
        sess_id=sess_id,
        messages=summary["message_count"],
        topics=len(summary["topics"]),
        decisions=len(summary["decisions"]),
    )
    metrics.inc("summaries_written")
    return sess_id


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="mind-mem Session Summarizer")
    parser.add_argument("workspace", nargs="?", default=".")
    parser.add_argument("--transcript", "-t", help="Path to specific .jsonl transcript")
    parser.add_argument("--scan-recent", action="store_true", help="Scan recent transcripts from ~/.claude/projects/")
    parser.add_argument("--days", type=int, default=3, help="Days to look back (default: 3)")
    parser.add_argument("--dry-run", action="store_true", help="Show summaries without writing")
    with cli_door((args := parser.parse_args()).workspace):  # a failed start: ERROR, the cause and the workspace on stderr, exit 1
        ws = os.path.abspath(args.workspace)

        if args.transcript:
            transcripts = [args.transcript]
        elif args.scan_recent:
            print(SCAN_NOTE)
            transcripts = find_recent_transcripts(days=args.days)
            if not transcripts:
                print(f"No transcripts found in last {args.days} day(s)")
                return
            print(f"Found {len(transcripts)} recent transcript(s)")
        else:
            parser.print_help()
            return

        written = 0
        skipped = 0

        for t_path in transcripts:
            read = read_listed(lambda: read_transcript(t_path), t_path, bool(args.transcript))
            if read is None:
                continue
            messages, t_hash = read
            if not messages:
                continue
            sess_id = write_summary(ws, t_path, messages, dry_run=args.dry_run, transcript_hash=t_hash)
            if sess_id:
                written += 1
                print(f"  {sess_id} <- {encodable_text(os.path.basename(t_path))} ({len(messages)} msgs)")
            else:
                skipped += 1

        print(f"\nSummaries: {written} written, {skipped} skipped (dedup/too short)")


if __name__ == "__main__":
    main()
