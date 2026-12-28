# Copyright 2026 STARGA, Inc.
"""What one run of ``mind-mem-bootstrap`` found and wrote, and how the command prints it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import IO


@dataclass(frozen=True)
class BootstrapReport:
    """What one backfill run found and wrote. Immutable by construction."""

    transcripts: int = 0
    logs: int = 0
    markdown_files: int = 0
    signals_detected: int = 0
    signals_written: int = 0
    entities_proposed: int = 0
    summaries_created: int = 0
    dry_run: bool = False


def print_report(report: BootstrapReport, stream: IO[str]) -> None:
    """The closing lines of the command."""
    print("=" * 60, file=stream)
    print("Bootstrap Corpus Complete", file=stream)
    print("=" * 60, file=stream)
    print(f"  Transcripts processed:  {report.transcripts}", file=stream)
    print(f"  Daily logs scanned:     {report.logs}", file=stream)
    print(f"  Markdown files scanned: {report.markdown_files}", file=stream)
    print(f"  Total signals found:    {report.signals_detected}", file=stream)
    print(f"  New signals written:    {report.signals_written}", file=stream)
    print(f"  Entities proposed:      {report.entities_proposed}", file=stream)
    print(f"  Summaries created:      {report.summaries_created}", file=stream)
    print("  Everything written is PENDING — recall withholds it until a", file=stream)
    print("  governance proposal releases it. Review with: mm scan", file=stream)
    if report.dry_run:
        print("  (DRY RUN — nothing was written)", file=stream)
    print(file=stream)
