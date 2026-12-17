"""Canonical Top-K order of memory contract v1 (Group U).

Descending score, then ascending stable id on ties. Every ranked vector result
list that the contract covers is sorted with :func:`topk_key`, on the raw score
before any rounding for display, so two implementations that agree on scores
agree on order, and a tie never falls back to index or insertion order.
"""

from __future__ import annotations


def topk_key(score: float, stable_id: str) -> tuple[float, str]:
    """Sort key: higher score first, then the smaller stable id first."""
    return (-score, stable_id)
