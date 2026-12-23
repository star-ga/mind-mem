# Copyright 2026 STARGA, Inc.
"""A search whose store cannot be read now: its rows are withheld, and a search with no row left refuses.

The row check of an indexed search reads each row's current block from its
source. When a source cannot be read (a store that is down), the cache cannot
know whether the block was erased, so no row of that source is served. Rows of
other sources are served, and the answer is marked degraded with the reason. A
search that has no row left because a source could not be read refuses with the
cause ``store_unavailable``: an empty answer would read as "nothing found". No
reply, log line or exception text holds the error text of the store, which can
name a connection string.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .observability import get_logger

_log = get_logger("store_unavailable")

#: The cause of the refusal, in the closed set of :mod:`mind_mem.storage.refusal`.
CAUSE = "store_unavailable"
#: The words of the refusal and of the degraded marker: no host, user, database or error text.
MESSAGE = "the store of this workspace cannot be read now: no row of it was checked, so none is served"

__all__ = ["CAUSE", "MESSAGE", "grpc_answer", "judge", "note"]


def note(exc: BaseException, tally: dict[str, Any] | None) -> dict[Any, Any]:
    """Record in *tally* (the row check's tally of this search) that a source could not be read; an empty read.

    A refusal of the whole store (a failed encrypted start) goes on as it is.
    """
    from .storage.corpus_files import pass_refusal

    pass_refusal(exc)
    _log.warning("index_row_source_unreadable", error=type(exc).__name__)  # the type only: the text can name a DSN
    if tally is not None:
        tally["unreadable"] = True
    return {}


def judge(workspace: str, results: list[dict[str, Any]], tally: dict[str, Any] | None) -> list[dict[str, Any]]:
    """*results* as they are; marked degraded when a source could not be read; a refusal when none is left."""
    if not tally or not tally.get("unreadable"):
        return results
    if not results:
        from .storage.refusal import StoreRefused

        raise StoreRefused(MESSAGE, cause=CAUSE, workspace=workspace)
    from .hybrid_recall import RecallResults

    marked = results if isinstance(results, RecallResults) else RecallResults(results)
    if marked.degraded is None:
        marked.degraded = {"leg": "index", "reason": CAUSE, "message": MESSAGE}
    return marked


def grpc_answer(context: Any, call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """The answer of a gRPC call; this refusal sets the status ``UNAVAILABLE`` (a client can retry) and gives the body."""
    from .storage.refusal import StoreRefused, refusal_body

    try:
        return call()
    except StoreRefused as exc:
        if exc.cause != CAUSE:
            raise
        import grpc

        context.set_code(grpc.StatusCode.UNAVAILABLE)
        context.set_details(MESSAGE)
        return {"payload": json.dumps(refusal_body(exc)), "took_ms": 0.0}
