# Copyright 2026 STARGA, Inc.
"""The text of a delete that failed, for the local log only.

A reply of a delete door names the class of an error, never its text (:mod:`mind_mem.erase_door`). The log holds the
text of the error and of each error behind it: each secret-shaped value and each password of a connection string is
replaced, and the paths of the workspace are relative to it.
"""

from __future__ import annotations

from .operator_text import redact_dsn
from .path_redact import redacted_cause

__all__ = ["logged_cause", "logged_text", "logged_trace"]


def logged_text(exc: BaseException, workspace: str) -> str:
    """``Type: text`` of *exc* as the log may hold it; the type alone when the redaction itself fails (a detector plugin)."""
    try:
        return redact_dsn(redacted_cause(exc, workspace), workspace)
    except Exception as broken:  # a log line must never hide the error that it is about, nor show an unredacted text
        return f"{type(exc).__name__}: text withheld, the redaction failed ({type(broken).__name__})"


def _chain(exc: BaseException) -> list[BaseException]:
    """*exc*, then each error it was raised from or that was being handled, as Python's own traceback follows them."""
    chain = [exc]
    while True:
        last = chain[-1]
        before = last.__cause__ if last.__cause__ is not None or last.__suppress_context__ else last.__context__
        if before is None or any(before is seen for seen in chain):
            return chain
        chain.append(before)


def logged_cause(exc: BaseException, workspace: str) -> dict[str, str]:
    """The log fields of *exc*: its own text and, as ``cause``, the texts of the errors behind it."""
    first, *rest = (logged_text(one, workspace) for one in _chain(exc))
    return {"error": first, "cause": " <- ".join(rest)}


def logged_trace(exc: BaseException, workspace: str) -> BaseException:
    """*exc* and its chain for ``exc_info``: the same frames, with the text of the log in place of each error's own."""
    twin: BaseException | None = None
    for one in reversed(_chain(exc)):
        shown = RuntimeError(logged_text(one, workspace)).with_traceback(one.__traceback__)
        shown.__cause__, twin = twin, shown
    return twin or exc
