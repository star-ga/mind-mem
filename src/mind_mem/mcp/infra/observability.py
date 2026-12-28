"""Observability + DB-busy helpers for the MCP surface.

Extracted from ``mcp_server.py`` in the v3.2.0 §1.2 decomposition
(see docs/v3.2.0-mcp-decomposition-plan.md PR-1). Provides:

* :func:`mcp_tool_observe` — the cross-cutting decorator applied
  to every ``@mcp.tool`` body. Enforces the rate limiter + ACL
  gates and emits structured JSON logs + counters per call.
* :func:`_sqlite_busy_error` — canonical JSON payload returned
  when SQLite reports ``database is locked``.
* :func:`_is_db_locked` — predicate for ``sqlite3.OperationalError``.

Behavior is bit-for-bit identical to the pre-move version — the
log category ``mcp_server`` is preserved, the metric names
(``mcp_tool_duration_ms``, ``mcp_tool_success``,
``mcp_tool_failure``) are unchanged, and the rate-limit + ACL
ordering is identical.
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import sqlite3
import time
from typing import Any

from mind_mem.approval_identity import transport_call
from mind_mem.observability import get_logger, log_context_active, metrics

from ...settings_text import one_call
from .acl import (
    ADMIN_TOOLS,
    USER_STAGING_WRITES,
    USER_TOOLS,
    WRITE_GATED_TOOLS,
    _get_request_scope,
    bind_auth_snapshot,
    check_tool_acl,
    check_write_mode_acl,
    write_mode_of,
)
from .anon_http import refusal
from .constants import MCP_SCHEMA_VERSION
from .rate_limit import _get_client_id, _get_client_rate_limiter

_log = get_logger("mcp_server")


def _sqlite_busy_error() -> str:
    """Return structured JSON error for SQLite database locked (#29)."""
    return json.dumps(
        {
            "_schema_version": MCP_SCHEMA_VERSION,
            "error": "database_busy",
            "message": "Database is temporarily locked by another process",
            "retry_after_seconds": 1,
        }
    )


def _is_db_locked(exc: sqlite3.OperationalError) -> bool:
    """Check if a sqlite3.OperationalError is a database-locked error."""
    return "database is locked" in str(exc).lower()


def _is_db_error(exc: BaseException) -> bool:
    """True if *exc* is a database error from EITHER supported backend.

    Used as the MCP-server crash backstop: a backend error must become a
    structured tool response, never propagate out of the stdio server and
    drop every tool mid-session. SQLite errors subclass ``sqlite3.Error``;
    Postgres errors subclass ``psycopg.Error`` (which is NOT a
    ``sqlite3.Error``, so per-tool ``except sqlite3.OperationalError``
    guards miss it entirely — the original crash-loop cause). psycopg is an
    optional dependency, so import it lazily and tolerate its absence.
    """
    if isinstance(exc, sqlite3.Error):
        return True
    try:
        import psycopg
    except Exception:
        return False
    return isinstance(exc, psycopg.Error)


def _bound(signature: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]) -> inspect.BoundArguments | None:
    """The call on its signature; ``None`` when it does not bind, and the body then raises ``TypeError`` itself."""
    try:
        return signature.bind(*args, **kwargs) if signature is not None else None
    except TypeError:
        return None


def _stores(tool_name: str, signature: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Does this call store something: an admin tool, a staging write, or a write mode of a reading tool?"""
    if tool_name in ADMIN_TOOLS or tool_name in USER_STAGING_WRITES:
        return True
    if tool_name not in WRITE_GATED_TOOLS or (bound := _bound(signature, args, kwargs)) is None:
        return False
    bound.apply_defaults()
    return write_mode_of(tool_name, dict(bound.arguments)) is not None


def _screened_call(
    tool_name: str, signature: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any], str | None]:
    """The arguments of a storing call as ``v4.redaction`` lets them reach disk, or the refusal: of the policy, or for want of a key."""
    from ...compliance.door_screen import OWN_SCREEN, WRITES_NO_MEMORY, screened
    from ...compliance.text_screen import TextRefused
    from ...sealed_writes import refuse_without_key
    from ...storage.refusal import StoreRefused, refusal_body
    from .workspace import _workspace

    if tool_name not in WRITES_NO_MEMORY:
        try:
            refuse_without_key(_workspace())
        except StoreRefused as exc:
            _log.error("mcp_tool_store_refused", tool_name=tool_name, error=str(exc))
            return args, kwargs, json.dumps({**refusal_body(exc), "tool": tool_name, "_schema_version": "1.0"})
    if (bound := _bound(signature, args, kwargs)) is None:
        return args, kwargs, None
    own = tool_name in OWN_SCREEN  # its arguments have a screen of their own; what the request says of itself has not
    try:
        given = screened(_workspace(), f"mcp.{tool_name}", {} if own else bound.arguments, repairs=tool_name in WRITES_NO_MEMORY)
        bound.arguments.update(given)
    except TextRefused as exc:
        metrics.inc("compliance_redaction_refusals")
        return args, kwargs, json.dumps({"error": str(exc), "_schema_version": MCP_SCHEMA_VERSION})
    return bound.args, bound.kwargs, None


def mcp_tool_observe(fn):
    """Decorator that wraps MCP tool calls with observability logging (#31).

    Logs structured JSON for every call: tool_name, duration_ms, success,
    error_type, result_size.  Also increments success/failure counters.

    When the v4 ``logging_context`` surface is armed, each call additionally
    runs inside a fresh correlation-ID scope, so every log line the tool (and
    everything it calls) emits carries the id of the call that produced it.
    """

    try:
        _signature = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover - builtins only
        _signature = None

    from ...storage.corpus_files import one_request

    @functools.wraps(fn)
    @one_request()
    def _observed_body(*args, **kwargs):
        tool_name = fn.__name__

        # Rate limit enforcement (#475): per-client sliding window
        client_id = _get_client_id()
        limiter = _get_client_rate_limiter(client_id)
        allowed, retry_after = limiter.allow()
        if not allowed:
            _log.warning("rate_limit_exceeded", tool=tool_name, client=client_id, retry_after=retry_after)
            return json.dumps(
                {
                    "error": "Rate limit exceeded. Try again later.",
                    "retry_after_seconds": round(retry_after, 1),
                    "_schema_version": MCP_SCHEMA_VERSION,
                }
            )

        # ACL enforcement (issue #508 / N-01 / T-002): default-ON.
        # Admin tools require MIND_MEM_SCOPE=admin (stdio) or a valid
        # Authorization header (http). When MIND_MEM_ADMIN_TOKEN is unset
        # the request scope still defaults to "user", so admin tools are
        # blocked by default — closing the original gap where a poisoned
        # agent could call delete_memory_item / decrypt_file / etc.
        # Operators who genuinely want the legacy open behaviour set
        # MIND_MEM_ACL_DISABLED=true.
        request_scope = _get_request_scope()
        # Issue #526: "deny" is a fail-closed sentinel from
        # _get_request_scope when token introspection raised. Honour it
        # against EVERY tool (user + admin) before any other gate so a
        # transient introspection error cannot silently degrade to
        # "user" via the `or` default below.
        if request_scope == "deny":
            return check_tool_acl(tool_name, "deny")
        acl_scope = request_scope or os.environ.get("MIND_MEM_SCOPE", "user")
        # Audit S-8: MIND_MEM_ACL_DISABLED used to silence the ACL check
        # entirely and emit a single one-shot warning, so a poisoned env
        # could silently disable admin protections for delete_memory_item,
        # decrypt_file, encrypt_file, rollback_proposal, etc. The override
        # is preserved for test/dev workflows but every bypassed admin
        # call is now logged so operators can detect misuse in real time.
        acl_disabled = os.environ.get("MIND_MEM_ACL_DISABLED", "").lower() in ("1", "true", "yes")
        if acl_disabled:
            if tool_name in ADMIN_TOOLS:
                _log.warning(
                    "acl_bypassed_via_env",
                    extra={
                        "tool": tool_name,
                        "reason": "MIND_MEM_ACL_DISABLED",
                        "scope": acl_scope,
                    },
                )
            # Note: no early return — fall through to the normal flow so
            # USER_TOOLS gate still applies (avoids accidentally opening
            # unknown-tool calls).
            if tool_name not in ADMIN_TOOLS and tool_name not in USER_TOOLS:
                _log.warning("acl_unknown_tool", tool=tool_name)
                return json.dumps({"error": f"Tool '{tool_name}' is not in ACL policy", "_schema_version": "1.0"})
        elif tool_name in ADMIN_TOOLS:
            acl_error = check_tool_acl(tool_name, acl_scope)
            if acl_error:
                _log.warning("acl_blocked", tool=tool_name, scope=acl_scope)
                return acl_error
        elif tool_name not in USER_TOOLS:
            _log.warning("acl_unknown_tool", tool=tool_name)
            return json.dumps({"error": f"Tool '{tool_name}' is not in ACL policy", "_schema_version": "1.0"})

        # F14: a user-scope tool's WRITE mode is admin-scope. The arguments
        # are bound to the signature (defaults applied) so a positional and a
        # keyword call are judged alike. A call that does not bind will raise
        # TypeError in ``fn`` before any body runs, so it needs no verdict.
        if tool_name in WRITE_GATED_TOOLS:
            if _signature is None:  # pragma: no cover - a gated tool is a plain def
                return json.dumps({"error": f"Tool '{tool_name}' write-mode gate cannot inspect its arguments"})
            try:
                bound = _signature.bind(*args, **kwargs)
            except TypeError:
                bound = None
            if bound is not None:
                bound.apply_defaults()
                if acl_disabled:
                    gate = write_mode_of(tool_name, dict(bound.arguments))
                    if gate is not None:
                        _log.warning(
                            "acl_bypassed_via_env",
                            extra={"tool": tool_name, "write_mode": gate.capability, "scope": acl_scope},
                        )
                else:
                    write_error = check_write_mode_acl(tool_name, dict(bound.arguments), acl_scope)
                    if write_error:
                        return write_error

        from .workspace import _door_refusal, root_arguments

        if (refused := _door_refusal(tool_name, root_arguments(_signature, args, kwargs))) is not None:
            return refused
        if _stores(tool_name, _signature, args, kwargs):
            args, kwargs, refused = _screened_call(tool_name, _signature, args, kwargs)
            if refused is not None:
                return refused
        start = time.monotonic()
        error_type = None
        success = True
        result = ""
        try:
            result = fn(*args, **kwargs)
            return result
        except Exception as exc:
            success = False
            error_type = type(exc).__name__
            # Crash backstop: a database error from either backend must not
            # escape the stdio MCP server (it would drop every tool
            # mid-session). Convert it to a structured tool response — the
            # same JSON-string shape tools already return for handled
            # errors. Full detail is logged server-side; the client gets the
            # error class only, never raw paths/DSN. Non-DB exceptions still
            # propagate, preserving the decorator's error-surfacing contract.
            from ...storage.corpus_files import is_refusal

            if is_refusal(exc):  # a failed encrypted start: the code and the cause, never the path or the error text
                from ...storage.refusal import refusal_body

                _log.error("mcp_tool_store_refused", tool_name=tool_name, error=str(exc))
                result = json.dumps({**refusal_body(exc), "tool": tool_name, "_schema_version": "1.0"})
                return result
            if _is_db_error(exc):
                _log.error("mcp_tool_db_error", tool_name=tool_name, error_type=error_type, error=str(exc))
                result = json.dumps(
                    {
                        "error": "database backend error",
                        "error_type": error_type,
                        "tool": tool_name,
                        "_schema_version": "1.0",
                    }
                )
                return result
            raise
        finally:
            duration_ms = round((time.monotonic() - start) * 1000, 2)
            result_size = len(result) if isinstance(result, str) else 0
            _log.info(
                "mcp_tool_call",
                tool_name=tool_name,
                duration_ms=duration_ms,
                success=success,
                error_type=error_type,
                result_size=result_size,
            )
            metrics.observe("mcp_tool_duration_ms", duration_ms)
            if success:
                metrics.inc("mcp_tool_success")
            else:
                metrics.inc("mcp_tool_failure")

    @functools.wraps(fn)
    def _observed(*args, **kwargs):
        # Resolve token, scope, principal and rate identity once.  The
        # snapshot remains bound through the body and is reset in the
        # contextmanager's finally block, including early ACL returns.
        # ``transport_call`` is the one marker that a call came over a transport:
        # an approval inside it approves as the bound identity only.
        with bind_auth_snapshot() as auth, transport_call(), one_call():
            if auth.status == "denied":
                return check_tool_acl(fn.__name__, "deny")
            if auth.status == "refused":
                return refusal(fn.__name__)
            return _observed_body(*args, **kwargs)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        # v4.logging_context (flag-gated, default OFF). ``log_context_active``
        # is an in-memory bool, so with the flag off this is one attribute
        # read and ``_observed`` runs exactly as it did before.
        #
        # The scope is per CALL, not per decoration: decorating
        # ``mcp_tool_observe`` itself would run ``with_correlation_id`` once at
        # import time and hand every tool call in the process the same id,
        # which is the opposite of what a correlation id is for.
        if not log_context_active():
            return _observed(*args, **kwargs)
        try:
            from mind_mem.v4.logging_context import with_correlation_id
        except Exception:  # pragma: no cover - surface armed implies importable
            return _observed(*args, **kwargs)
        return with_correlation_id(_observed)(*args, **kwargs)

    return wrapper
