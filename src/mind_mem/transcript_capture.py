#!/usr/bin/env python3
"""mind-mem Transcript JSONL Capture. Zero external deps.

Scans Claude Code transcript JSONL files for:
- Decision-like language (same patterns as capture.py)
- User corrections ("don't do X", "always do Y", "never use Z")
- Convention discoveries ("the pattern is", "the convention is")
- Bug fix insights ("the fix was", "the issue was", "root cause")

Extracts structured signals and writes them to SIGNALS.md for review.

Usage:
    python3 -m mind_mem.transcript_capture workspace/ --transcript path/to/session.jsonl
    python3 -m mind_mem.transcript_capture workspace/ --scan-recent  # scans ~/.claude/projects/
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, TextIO, TypeVar

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

from .capture import CONFIDENCE_TO_PRIORITY, append_signals, extract_structure
from .observability import get_logger, metrics
from .secret_text import privacy_filter
from .storage.corpus_files import cli_door

_log = get_logger("transcript_capture")

# Patterns specific to transcript capture (user corrections, conventions)
TRANSCRIPT_PATTERNS: list[tuple[re.Pattern, str, str]] = [
    # User corrections — highest value signals
    (re.compile(r"\bdon'?t\s+(ever\s+)?use\b", re.I), "correction", "high"),
    (re.compile(r"\bnever\s+(do|use|add|make|create)\b", re.I), "correction", "high"),
    (re.compile(r"\balways\s+(use|do|add|make|check|ensure)\b", re.I), "correction", "high"),
    (re.compile(r"\bstop\s+(doing|using|adding)\b", re.I), "correction", "high"),
    (re.compile(r"\bthat'?s\s+(wrong|incorrect|not right)\b", re.I), "correction", "high"),
    (re.compile(r"\bno,?\s+(use|do|try|make)\b", re.I), "correction", "medium"),
    (re.compile(r"\binstead\s+(of|use|do)\b", re.I), "correction", "medium"),
    # Convention discoveries
    (re.compile(r"\bthe (pattern|convention|standard|rule) is\b", re.I), "convention", "high"),
    (re.compile(r"\bwe (follow|use|prefer|adopt)\b", re.I), "convention", "medium"),
    (re.compile(r"\bour (convention|pattern|standard|approach) is\b", re.I), "convention", "high"),
    # Bug fix insights
    (re.compile(r"\bthe (fix|solution|answer) (is|was)\b", re.I), "insight", "medium"),
    (re.compile(r"\broot cause (is|was)\b", re.I), "insight", "high"),
    (re.compile(r"\bthe (issue|problem|bug) (is|was)\b", re.I), "insight", "medium"),
    # Architectural decisions in conversation
    (re.compile(r"\blet'?s (go with|use|switch to|adopt)\b", re.I), "decision", "medium"),
    (re.compile(r"\bwe should (use|switch|migrate|adopt)\b", re.I), "decision", "medium"),
    (re.compile(r"\bdecided to\b", re.I), "decision", "high"),
]

# Cross-reference pattern (same as capture.py)
XREF_PATTERN = re.compile(r"\b[A-Z]+-\d{8}-\d{3}\b")


def _content_text(raw: object) -> str:
    """Text carried by a transcript ``content`` value.

    Accepts the three shapes a transcript line uses: a plain string, a
    list of content blocks (``{"type": "text", "text": ...}`` or bare
    strings), or a nested turn object whose own ``content`` holds one of
    the first two. Anything else (tool_use / tool_result / thinking
    blocks, numbers, None) contributes nothing.
    """
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        out = ""
        for block in raw:
            if isinstance(block, dict) and block.get("type") == "text":
                out += str(block.get("text", "")) + "\n"
            elif isinstance(block, str):
                out += block + "\n"
        return out
    if isinstance(raw, dict):
        return _content_text(raw.get("content"))
    return ""


#: Bytes of a transcript that its dedup digest covers. Existing summary
#: blocks carry digests of this prefix, so the width is part of the format:
#: two transcripts that differ only after the first 64 KB have one digest,
#: and the second is a dedup skip. A full-content digest would be a new field.
DIGEST_PREFIX_BYTES = 65536


def encodable_text(text: str) -> str:
    """*text* as UTF-8 can write it: each lone surrogate becomes its escape (``\\ud800``).

    A transcript line can hold a JSON-escaped lone surrogate, and a file name an
    undecodable byte (``\\udcff`` after the file system decoding). Neither is a
    character UTF-8 can encode, so a writer of either text raised. The escape is
    the six characters the transcript itself holds and names the exact code
    point; every other character stays. Text that already holds those six
    characters reads the same after the write.
    """
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def transcript_digest(data: bytes) -> str:
    """The dedup digest of transcript bytes: SHA-256 of the first 64KB, 16 hex chars."""
    return hashlib.sha256(data[:DIGEST_PREFIX_BYTES]).hexdigest()[:16]


class _PrefixHashingReader(io.RawIOBase):
    """A raw reader that passes a file's bytes on and hashes the first 64 KB that pass.

    The first end of file ends the read: a text reader asks again after it, and
    bytes a writer appends then would join a line the read already ended.
    """

    def __init__(self, source: io.RawIOBase) -> None:
        super().__init__()
        self._source = source
        self._sha = hashlib.sha256()
        self._hashed = 0
        self._ended = False

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: WriteableBuffer) -> int:
        if self._ended:
            return 0
        n = self._source.readinto(buffer)
        if not n:
            self._ended = True
            return 0
        if self._hashed < DIGEST_PREFIX_BYTES:
            take = min(n, DIGEST_PREFIX_BYTES - self._hashed)
            self._sha.update(memoryview(buffer)[:take])
            self._hashed += take
        return n

    def digest(self) -> str:
        """``transcript_digest`` of the bytes read so far; call it after the last line."""
        return self._sha.hexdigest()[:16]


def decode_transcript(stream: io.BufferedReader) -> io.TextIOWrapper:
    """The text lines of a binary transcript *stream*: UTF-8, strict errors, universal newlines.

    It is the decoding of ``open(path, "r", encoding="utf-8")``, and the one
    decoding every reader of a transcript uses. Lines are decoded as they are
    read: the file is never held in memory whole.
    """
    return io.TextIOWrapper(stream, encoding="utf-8", errors="strict", newline=None)


def read_transcript(jsonl_path: str) -> tuple[list[dict], str]:
    """Read a transcript ONCE: ``(messages, digest)`` of the same bytes.

    One open, one forward pass that ends at the first end of file. Every
    message comes from the bytes of that pass, and the digest is the
    ``transcript_digest`` of the first 64 KB of the same bytes, taken after
    the last line. A summary that parses the file and hashes it in two reads
    can record a digest of content it never summarised when the file changes
    in between. The digest covers only the first 64 KB
    (``DIGEST_PREFIX_BYTES``): a change after that prefix keeps the digest.
    """
    with open(jsonl_path, "rb", buffering=0) as raw:
        reader = _PrefixHashingReader(raw)
        text = decode_transcript(io.BufferedReader(reader))
        messages = _parse_lines(text, jsonl_path)
        return messages, reader.digest()


def parse_transcript(jsonl_path: str) -> list[dict]:
    """Parse a JSONL transcript file into message dicts (the messages of ``read_transcript``).

    A conversational line stores its turn under ``message`` as an object
    (``{"role": ..., "content": ...}``), not as a string — reading only
    ``message`` when it is a ``str`` dropped every real user and
    assistant turn and left only the bookkeeping lines that happen to
    carry a top-level ``content`` string, so a ``--role user`` scan
    matched nothing while reporting success.

    Args:
        jsonl_path: Path to the .jsonl transcript file

    Returns:
        List of message dicts with role, content, and line number
    """
    return read_transcript(jsonl_path)[0]


def _parse_lines(lines: Iterable[str], jsonl_path: str) -> list[dict]:
    """The messages of transcript *lines*; *jsonl_path* only names them in the log."""
    messages = []
    skipped = 0
    for i, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if not isinstance(msg, dict):
            skipped += 1
            continue

        # Extract text content: top-level first, then the nested turn.
        content = _content_text(msg.get("content"))
        role = msg.get("role")
        nested = msg.get("message")
        if isinstance(nested, dict):
            if not content:
                content = _content_text(nested)
            if not isinstance(role, str) or not role:
                role = nested.get("role")
        elif isinstance(nested, str) and not content:
            content = nested

        if content.strip():
            if not isinstance(role, str) or not role:
                role = msg.get("type") if isinstance(msg.get("type"), str) else None
            messages.append(
                {
                    "line": i,
                    "role": encodable_text(role or "unknown"),
                    "content": encodable_text(content.strip()),
                }
            )
        else:
            # Lines with no readable text (tool calls, snapshots,
            # attachments) are expected — count them so a transcript
            # that yields nothing is visibly a parse miss, not a
            # quiet success.
            skipped += 1

    _log.info("transcript_parsed", path=jsonl_path, messages=len(messages), skipped=skipped)
    return messages


def scan_transcript(jsonl_path: str, role_filter: str | None = None) -> list[dict]:
    """Scan a transcript for decision/correction/convention signals.

    Args:
        jsonl_path: Path to .jsonl transcript
        role_filter: Only scan messages from this role (e.g., "user" for corrections)

    Returns:
        List of signal dicts compatible with append_signals()
    """
    return scan_messages(parse_transcript(jsonl_path), jsonl_path, role_filter)


def scan_messages(messages: list[dict], jsonl_path: str, role_filter: str | None = None) -> list[dict]:
    """The signals of parsed transcript *messages*; *jsonl_path* only names them in the log."""
    signals = []

    for msg in messages:
        role = msg["role"]
        if role_filter and role != role_filter:
            continue

        # Split content into lines for per-line scanning
        lines = privacy_filter(msg["content"]).split("\n")
        for line_offset, text in enumerate(lines):
            text = text.strip()
            if not text or len(text) < 15:
                continue
            if text.startswith("#") or text.startswith("```"):
                continue
            if XREF_PATTERN.search(text):
                continue  # Already cross-referenced

            for pattern, sig_type, confidence in TRANSCRIPT_PATTERNS:
                if pattern.search(text):
                    structure = extract_structure(text, sig_type, pattern.pattern)
                    signals.append(
                        {
                            "line": msg["line"],
                            "type": sig_type,
                            "text": text[:200],
                            "pattern": pattern.pattern,
                            "confidence": confidence,
                            "priority": CONFIDENCE_TO_PRIORITY.get(confidence, "P2"),
                            "structure": structure,
                            "source_role": role,
                        }
                    )
                    break  # First match wins

    _log.info("transcript_scan_complete", path=jsonl_path, messages=len(messages), signals=len(signals))
    metrics.inc("transcript_signals", len(signals))
    return signals


def _walk_error(error: OSError) -> None:
    """``os.walk`` hands over a folder it cannot list: a missing one is skipped, every other error raises."""
    if not isinstance(error, FileNotFoundError):
        raise error


#: What a run of ``--scan-recent`` says before it reads.
SCAN_NOTE = "Reading the Claude Code transcripts of every project of this user below ~/.claude/projects/."


_Read = TypeVar("_Read")


def read_listed(read: Callable[[], _Read], path: str, named: bool = False, out: TextIO | None = None) -> _Read | None:
    """What *read* gives for the transcript *path* of a scan. ``None``, with a line that names it, when it is gone since the listing.

    A file that the user *named* must be there, and every other error reaches the caller.
    """
    try:
        return read()
    except (FileNotFoundError, NotADirectoryError):  # Windows gives the first one for both
        if named:
            raise
        print(f"  Gone since it was listed: {path}", file=out)
        return None


def find_recent_transcripts(days: int = 3) -> list[str]:
    """Find recent Claude Code transcript JSONL files.

    Looks in common locations:
    - ~/.claude/projects/*/

    Returns list of .jsonl file paths sorted by modification time (newest first).
    """
    paths = []
    # Both the cutoff and each file's mtime are read as timezone-aware UTC,
    # so the rolling window measures elapsed time rather than wall-clock
    # difference (a naive local pair drifts by an hour across a DST change).
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    # Check ~/.claude/projects/
    claude_dir = os.path.expanduser("~/.claude/projects")
    for root, dirs, files in os.walk(claude_dir, onerror=_walk_error):
        for f in files:
            if f.endswith(".jsonl"):
                path = os.path.join(root, f)
                try:
                    mtime = datetime.fromtimestamp(os.path.getmtime(path), timezone.utc)
                    if mtime >= cutoff:
                        paths.append((path, mtime))
                except FileNotFoundError:
                    continue  # removed after the walk listed it: not in the window; other errors reach the caller

    # Sort by modification time, newest first
    paths.sort(key=lambda x: x[1], reverse=True)
    return [p for p, _ in paths]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="mind-mem Transcript Capture")
    parser.add_argument("workspace", nargs="?", default=".")
    parser.add_argument("--transcript", "-t", help="Path to specific .jsonl transcript")
    parser.add_argument("--scan-recent", action="store_true", help="Scan recent transcripts from ~/.claude/projects/")
    parser.add_argument("--days", type=int, default=3, help="Days to look back (default: 3)")
    parser.add_argument("--role", choices=["user", "assistant"], default=None, help="Only scan messages from this role")
    parser.add_argument("--dry-run", action="store_true", help="Show signals without writing")
    with cli_door((args := parser.parse_args()).workspace):  # a failed start: ERROR, the cause and the workspace on stderr, exit 1
        ws = os.path.abspath(args.workspace)
        today = datetime.now().strftime("%Y-%m-%d")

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

        total_detected = 0
        total_written = 0

        for t_path in transcripts:
            signals = read_listed(lambda: scan_transcript(t_path, role_filter=args.role), t_path, bool(args.transcript))
            if signals is None:
                continue
            total_detected += len(signals)

            if signals and not args.dry_run:
                written = append_signals(ws, signals, today)
                total_written += written

            if signals:
                print(f"\n{encodable_text(t_path)}:")
                for sig in signals[:5]:  # Show first 5
                    role_tag = f" [{sig.get('source_role', '?')}]" if sig.get("source_role") else ""
                    print(f"  [{sig['confidence']}] {sig['type']}{role_tag}: {sig['text'][:80]}...")
                if len(signals) > 5:
                    print(f"  ... and {len(signals) - 5} more")

        print(f"\nTotal: {total_detected} signal(s) detected, {total_written} new signal(s) written")


if __name__ == "__main__":
    main()
