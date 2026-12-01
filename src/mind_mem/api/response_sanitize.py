# Copyright 2026 STARGA, Inc.
"""Removal of server-side diagnostic fields from REST response bodies."""

from __future__ import annotations

from typing import Any

_SENSITIVE_LOG_KEYS = frozenset({"log", "traceback", "stack_trace", "exception"})


def _strip_sensitive_fields(data: Any) -> Any:
    """Recursively remove internal log/traceback fields before returning to clients.

    Prevents stack-trace-exposure (CodeQL py/stack-trace-exposure) by ensuring
    that fields carrying server-side diagnostic text never reach the wire.
    """
    if isinstance(data, dict):
        return {k: _strip_sensitive_fields(v) for k, v in data.items() if k not in _SENSITIVE_LOG_KEYS}
    if isinstance(data, list):
        return [_strip_sensitive_fields(item) for item in data]
    return data
