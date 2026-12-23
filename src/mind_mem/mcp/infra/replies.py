# Copyright 2026 STARGA, Inc.
"""What a tool tells its caller when something failed.

An exception's text can name a server path or a stored value, so a reply never
carries the text of an error the tool did not expect. The local log holds the
cause; the reply names what failed, the error type and where to look.

* :func:`failed` -- the fixed text for a broad handler (``except Exception``,
  ``except OSError``).
* :func:`governance_refusal` -- the fixed reply for a refusal of the governance
  gate, with the command that repairs the usual cause.
* :func:`caller_text` -- the text of an error that was written for the caller,
  unless an OS error, a host path or a secret-shaped value got into it.
* :func:`log_tail` -- the end of a captured log, cut between two lines.
"""

from __future__ import annotations

import json

from mind_mem.observability import get_logger
from mind_mem.path_redact import withholds

from .constants import MCP_SCHEMA_VERSION

__all__ = ["GOVERNANCE_REFUSED", "caller_text", "failed", "governance_advice", "governance_refusal", "log_tail", "logged"]

_log = get_logger("mcp_server")

#: The reply key of an operation the governance gate refused.
GOVERNANCE_REFUSED = "governance_refused"


def failed(event: str, what: str, exc: BaseException, **context: object) -> str:
    """Log *exc* under *event*; return *what* with the error type and a pointer to the log, never the text of *exc*.

    For the broad handler of a tool: a refusal of the store is raised again, so the door answers its code and its cause.
    """
    from ...storage.corpus_files import pass_refusal

    pass_refusal(exc)
    return logged(event, what, exc, **context)


def logged(event: str, what: str, exc: BaseException, **context: object) -> str:
    """:func:`failed` for a caller outside the door of a tool: any error is logged, a refusal of the store too."""
    _log.warning(event, error_type=type(exc).__name__, error=str(exc), **context)
    return f"{what} ({type(exc).__name__}); the server log holds the cause"


def governance_advice(act: str) -> str:
    """What the operator does after the gate refused *act*."""
    return (
        f"Governance refused the {act}. Usual cause: mind-mem.json or its binding changed. Review mind-mem.json, then run "
        "`mm bind` (`mm bind --rebind` after an intended change). The server log holds the cause"
    )


def governance_refusal(event: str, act: str, exc: BaseException, **ids: str) -> str:
    """The JSON reply for *act* refused by the gate. *ids* go to the reply and to the log; the gate's text to the log only."""
    _log.error(event, error_type=type(exc).__name__, error=str(exc), **ids)
    return json.dumps({"_schema_version": MCP_SCHEMA_VERSION, "error": GOVERNANCE_REFUSED, "message": governance_advice(act), **ids})


def caller_text(event: str, exc: BaseException) -> str:
    """The text of *exc*, or the fixed text of :func:`failed` when *exc* is an OS error or :func:`withholds` its text."""
    if isinstance(exc, OSError) or withholds(str(exc)):
        return failed(event, "the call failed", exc)
    return str(exc)


#: The longest captured log of a reply.
LOG_TAIL = 2000


def log_tail(text: str) -> str:
    """The last :data:`LOG_TAIL` characters of *text*, from the start of a line: a path cut in two is no path any more."""
    tail = text[-LOG_TAIL:]
    if len(text) <= LOG_TAIL or text[-LOG_TAIL - 1] == "\n":
        return tail
    return tail.partition("\n")[2]
