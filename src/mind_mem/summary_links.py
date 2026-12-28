# Copyright 2026 STARGA, Inc.
"""Session summaries that no signal names, for ``mm doctor``. Reads only.

The summarizer lands a summary, then the signal that points a reviewer at it. A run that ended between the two adds the
signal on its next run of the same day. After that day nothing does, so the report names the summary and its file.

A signal that was reviewed and removed since is in the deletion journal, so its summary is not named.
"""

from __future__ import annotations

import os
import re
from typing import Any, Final

from .deletion_journal import EVER, in_database, read_journal
from .operator_text import redact_dsn
from .schema_step import without_schema_step
from .sealed_text import text_of

__all__ = ["summary_report", "summaries_without_signal"]

_HEADER = re.compile(r"^\[(SESS-\d{8}-\d{3})\]", re.M)
_LINK = re.compile(r"Session summary (SESS-\d{8}-\d{3}) from")
_ADVICE: Final = "no signal points a reviewer at these summaries: read them in the files named here"


def _summaries(workspace: str) -> list[dict[str, str]]:
    folder = os.path.join(workspace, "summaries", "daily")
    found = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".md"):
            found += [{"id": sid, "file": f"summaries/daily/{name}"} for sid in _HEADER.findall(text_of(os.path.join(folder, name)))]
    return found


def _named(workspace: str, store: Any) -> set[str]:
    """The summaries that a signal names or named: the signals of the store, and those that were deleted."""
    path = os.path.join(workspace, "intelligence", "SIGNALS.md")
    texts = [text_of(path)] if os.path.isfile(path) else []
    if in_database(store):
        with without_schema_step():  # a report changes nothing in the database
            texts += [str(block) for block in store.get_all(active_only=False) if str(block.get("_id")).startswith("SIG-")]
    texts += [entry.content for entry in read_journal(workspace, store, since=EVER) if entry.block_id.startswith("SIG-")]
    return {sid for text in texts for sid in _LINK.findall(text)}


def summaries_without_signal(workspace: str, store: Any) -> list[dict[str, str]]:
    """``{"id", "file"}`` of each session summary of *workspace* that no signal of *store* names."""
    summaries = _summaries(workspace)
    named = _named(workspace, store) if summaries else set()
    return [summary for summary in summaries if summary["id"] not in named]


def summary_report(workspace: str, store: Any) -> dict[str, Any]:
    """The fields of the ``mm doctor`` report; empty when every summary has its signal."""
    from .storage.refusal import StoreRefused

    try:
        found = summaries_without_signal(workspace, store)
    except StoreRefused:  # a refused start is the answer of the command
        raise
    except Exception as exc:  # a file or a store that can not be read is a line of the report
        return {"summaries_without_signal_error": f"{type(exc).__name__}: {redact_dsn(str(exc), workspace)}"}
    return {"summaries_without_signal": found, "summaries_without_signal_advice": _ADVICE} if found else {}
