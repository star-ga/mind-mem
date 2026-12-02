# Copyright 2026 STARGA, Inc.
"""W3C ``traceparent`` handling: validate, bound, join the caller's trace.

A trace or span id is a lookup key beside the records, never part of them:
nothing here is imported by the hash chain, the audit chain, an anchor or an
evidence record. A malformed value is dropped without being logged or echoed.
"""

from __future__ import annotations

from typing import Any, Callable, Final, Mapping, Optional

__all__ = [
    "HEADER_TRACEPARENT",
    "MAX_TRACEPARENT_LEN",
    "current_traceparent",
    "onward_trace_headers",
    "otel_parent_context",
    "parse_traceparent",
    "read_traceparent",
    "traceparent_from_mcp_request",
    "traceparent_from_meta",
]

HEADER_TRACEPARENT: Final[str] = "traceparent"
#: version(2) + trace id(32) + span id(16) + flags(2) + three dashes.
MAX_TRACEPARENT_LEN: Final[int] = 55
_HEX = frozenset("0123456789abcdef")


def _is_hex(text: str) -> bool:
    return bool(text) and all(ch in _HEX for ch in text)


def parse_traceparent(raw: object) -> str:
    """Return *raw* when it is a valid version-00 traceparent, else ``""``.

    The length is checked before any other work, so an oversized value is
    rejected at constant cost.
    """
    if not isinstance(raw, str) or len(raw) != MAX_TRACEPARENT_LEN:
        return ""
    parts = raw.split("-")
    if len(parts) != 4 or [len(p) for p in parts] != [2, 32, 16, 2]:
        return ""
    version, trace_id, span_id, flags = parts
    if version != "00" or not all(_is_hex(p) for p in parts):
        return ""
    if trace_id == "0" * 32 or span_id == "0" * 16:
        return ""
    return raw


def traceparent_from_meta(meta: object) -> str:
    """Validated traceparent from an MCP request ``_meta`` mapping or object."""
    if isinstance(meta, Mapping):
        return parse_traceparent(meta.get(HEADER_TRACEPARENT))
    return parse_traceparent(getattr(meta, HEADER_TRACEPARENT, None)) if meta is not None else ""


def traceparent_from_mcp_request() -> str:
    """Traceparent in the ``_meta`` of the MCP request being served, or ``""``."""
    try:
        from mcp.server.lowlevel.server import request_ctx  # noqa: PLC0415

        return traceparent_from_meta(request_ctx.get().meta)
    except (ImportError, LookupError, AttributeError):
        return ""


def otel_parent_context(traceparent: str) -> Any:
    """OTel context whose current span is the remote parent, or ``None``."""
    if not traceparent:
        return None
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator  # noqa: PLC0415

    return TraceContextTextMapPropagator().extract({HEADER_TRACEPARENT: traceparent})


def current_traceparent() -> str:
    """Traceparent of the active valid span, or ``""`` (also when OTel is absent)."""
    try:
        from opentelemetry import trace  # noqa: PLC0415
    except ImportError:
        return ""
    span_ctx = trace.get_current_span().get_span_context()
    if not span_ctx.is_valid:
        return ""
    return f"00-{span_ctx.trace_id:032x}-{span_ctx.span_id:016x}-{int(span_ctx.trace_flags):02x}"


def read_traceparent(getter: Callable[[str], Optional[str]]) -> str:
    """Validated traceparent from a header getter; with OTel absent the header is not even read."""
    from mind_mem.telemetry import _HAS_OTEL  # noqa: PLC0415

    return parse_traceparent(getter(HEADER_TRACEPARENT)) if _HAS_OTEL else ""


def onward_trace_headers(received: str) -> dict[str, str]:
    """The ``traceparent`` header to send on: the active span's, else the one *received*; ``{}`` if none."""
    from mind_mem.telemetry import _HAS_OTEL  # noqa: PLC0415

    onward = (current_traceparent() or received) if _HAS_OTEL else ""
    return {HEADER_TRACEPARENT: onward} if onward else {}
