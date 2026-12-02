# Copyright 2026 STARGA, Inc.
"""The ``degraded`` marker hand-off of the serving entry (moved out of ``recall``)."""

from __future__ import annotations

from typing import Any


def carry_degraded(raw: Any, served: Any) -> None:
    """Copy a ``degraded`` marker from the engine's result onto the served one.

    One implementation for both return paths of :func:`mind_mem.recall.recall`, so a marker
    cannot be preserved on one and silently dropped on the other again.
    """
    degraded = getattr(raw, "degraded", None)
    if isinstance(degraded, dict):
        served.degraded = degraded
