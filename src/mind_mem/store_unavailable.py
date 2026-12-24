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

__all__ = ["CAUSE", "MESSAGE", "grpc_answer", "is_unreachable", "judge", "pass_refusal", "refused"]

#: The class names of a database that cannot be reached now, in the MRO of the error a driver raises:
#: psycopg's ``OperationalError`` (a refused or timed-out connection) and the pool's ``PoolTimeout``, which is one.
_UNREACHABLE = frozenset({"OperationalError", "PoolTimeout", "InterfaceError"})


def is_unreachable(exc: BaseException) -> bool:
    """Whether *exc* says that the database of the store cannot be reached now (a retry can succeed)."""
    return isinstance(exc, (ConnectionError, TimeoutError)) or any(c.__name__ in _UNREACHABLE for c in type(exc).__mro__)


def refused(workspace: str) -> BaseException:
    """The refusal of a store that cannot be read now: the cause and the words, never the store's own error text."""
    from .storage.refusal import StoreRefused

    return StoreRefused(MESSAGE, cause=CAUSE, workspace=workspace)


def pass_refusal(exc: BaseException, tally: dict[str, Any] | None) -> None:
    """A refusal of the whole store (a failed encrypted start) goes on as it is; else record in *tally* (the row check's
    tally of this search) that a source could not be read."""
    from .storage.corpus_files import pass_refusal

    pass_refusal(exc)
    _log.warning("index_row_source_unreadable", error=type(exc).__name__)  # the type only: the text can name a DSN
    if tally is not None:
        tally["unreadable"] = True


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
        answer = call()
    except StoreRefused as exc:
        if exc.cause != CAUSE:
            raise
        answer = {"payload": json.dumps(refusal_body(exc)), "took_ms": 0.0}
    try:
        body = json.loads(answer.get("payload") or "{}")
    except (TypeError, ValueError):
        body = {}
    if isinstance(body, dict) and body.get("code") == CAUSE:  # also a refusal body that the tool answered with
        import grpc

        context.set_code(grpc.StatusCode.UNAVAILABLE)
        context.set_details(MESSAGE)
    return answer
