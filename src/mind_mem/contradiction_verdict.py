# Copyright 2026 STARGA, Inc.
"""The contradiction check of an apply runs before the apply lock, and its verdict is used under the lock only for the same texts.

The check compares a proposal with every committed record: about 13 s for
20,000 records, while each other apply of the workspace waited. Inside
:func:`remembering` a verdict is kept with a digest of what it was read from:
the proposal, the settings and every corpus file (:func:`_inputs`). The check
under the lock reads those again. The same digest gives the same verdict;
one changed byte, by another apply or by hand, runs the whole check again.

A corpus that is not plain Markdown files has no such digest here, so its check
runs under the lock as before.
"""

from __future__ import annotations

import copy
import hashlib
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from .observability import get_logger
from .path_redact import public_cause

_log = get_logger("contradiction_verdict")
_SEEN: ContextVar[dict[str, dict[str, Any]] | None] = ContextVar("mind_mem_contradiction_verdicts", default=None)


@contextmanager
def remembering() -> Iterator[None]:
    """Inside: a verdict is kept for the next check of the same inputs. One approval, one block; nothing outlives it."""
    if _SEEN.get() is not None:
        yield
        return
    token = _SEEN.set({})
    try:
        yield
    finally:
        _SEEN.reset(token)


def _texts(ws: str) -> list[str]:
    """Every file that recall or the scan of the committed corpus can read: the settings, and the corpus files of the
    workspace, of each folder in it (``shared``, a namespace that the settings declare) and of each agent."""
    from .contradiction_detector import COMMITTED_CORPUS_FILES
    from .corpus_registry import discover_corpus_files

    def folders(parent: str) -> list[str]:
        root = os.path.join(ws, parent)
        names = sorted(os.listdir(root)) if os.path.isdir(root) else []
        return [os.path.join(parent, name) for name in names if not name.startswith(".") and os.path.isdir(os.path.join(root, name))]

    names = {"mind-mem.json", "mind-mem-acl.json", *COMMITTED_CORPUS_FILES}
    for folder in ("", *folders(""), *folders("agents")):
        names.update(os.path.join(folder, rel) for _label, rel in discover_corpus_files(os.path.join(ws, folder)))
    return sorted(names)


def _inputs(ws: str, proposal: Mapping[str, Any]) -> str | None:
    """A digest of everything the verdict is read from, or ``None`` when the corpus is not in plain Markdown files."""
    from .contradiction_detector import check_proposal_contradictions
    from .landed_text import in_markdown
    from .proposal_fingerprint import proposal_digest

    if not in_markdown(ws):
        return None
    day = datetime.now(timezone.utc).date().isoformat()  # recall scores against the day
    out = hashlib.sha256(f"{os.path.realpath(ws)}\n{proposal_digest(proposal)}\n{day}\n{id(check_proposal_contradictions)}\n".encode())
    for name in _texts(ws):
        try:
            with open(os.path.join(ws, name), "rb") as handle:
                out.update(f"{name}\0{hashlib.sha256(handle.read()).hexdigest()}\n".encode())
        except (FileNotFoundError, NotADirectoryError):
            continue  # a file that comes or goes adds or takes a line
    return out.hexdigest()


def check(ws: str, proposal: dict[str, Any]) -> dict[str, Any]:
    """``check_proposal_contradictions``, or the verdict that it gave inside this block for exactly these inputs."""
    from . import contradiction_detector

    seen = _SEEN.get()
    before = _inputs(ws, proposal) if seen is not None else None
    if seen is None or before is None:
        return contradiction_detector.check_proposal_contradictions(ws, proposal)
    if before not in seen:
        report = contradiction_detector.check_proposal_contradictions(ws, proposal)
        if _inputs(ws, proposal) != before:  # a write came between: this verdict is of no one text
            return report
        seen[before] = copy.deepcopy(report)
    return copy.deepcopy(seen[before])


def prepare(ws: str, proposal: dict[str, Any]) -> None:
    """Before the lock: run the check, so that the one under the lock finds its verdict. It refuses nothing by itself."""
    from .landed_text import in_markdown

    if not in_markdown(ws):
        return
    try:
        check(ws, proposal)
    except Exception as exc:  # the check under the lock meets the same cause, refuses and names it
        _log.info("contradiction_check_not_prepared", reason=public_cause(exc))
