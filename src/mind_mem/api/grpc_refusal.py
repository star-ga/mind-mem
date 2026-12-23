# Copyright 2026 STARGA, Inc.
"""How the gRPC transport answers when the store of the workspace refuses.

A refusal (the encrypted store cannot start, or a sealed file does not open)
is the payload of the response: the body that every network door gives, with
the code and the cause. The name of the file and the text of the error go to
the log only. A servicer context gets the status ``FAILED_PRECONDITION`` with
the same body as its details, so a client reads it from the status too.
"""

from __future__ import annotations

import json
from typing import Any, Callable, TypeVar

from mind_mem.observability import get_logger
from mind_mem.storage.refusal import REFUSAL_CODE, refusal_body

__all__ = ["answer_or_refusal", "told"]

_log = get_logger("grpc_server")
_Response = TypeVar("_Response")


def answer_or_refusal(fn: Callable[..., str], operation: str, /, **kwargs: Any) -> str:
    """What *fn* answers, or the body of its refusal. Any other error is raised as it is."""
    from mind_mem.storage.corpus_files import is_refusal

    try:
        return fn(**kwargs)
    except Exception as exc:
        if not is_refusal(exc):
            raise
        _log.error("grpc_store_refused", operation=operation, error=str(exc))
        return json.dumps(refusal_body(exc))


def told(response: _Response, context: Any) -> _Response:
    """*response* as it is. When its payload is a refusal, *context* gets the status that says so."""
    payload = str(getattr(response, "payload", ""))
    if REFUSAL_CODE not in payload or not hasattr(context, "set_code"):
        return response
    try:
        body = json.loads(payload)
    except json.JSONDecodeError:
        return response
    if isinstance(body, dict) and body.get("code") == REFUSAL_CODE:
        import grpc  # type: ignore

        context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
        context.set_details(payload)
    return response
