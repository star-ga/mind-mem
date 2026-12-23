# Copyright 2026 STARGA, Inc.
"""The config part of ``mm doctor``: a ``MIND_MEM_CONFIG`` that names no usable config is a failed check.

:func:`mind_mem.doctor_cache.failed_checks` names the check; this module reports it, says by which config the vocabulary
check runs then, and gives the exit status.
"""

from __future__ import annotations

from typing import Any


def config_variable_check() -> dict[str, Any]:
    """The report field ``config_variable`` when ``MIND_MEM_CONFIG`` names no usable config, else nothing to add."""
    from .v4.config_variable import ADVICE, VARIABLE, problem

    fault = problem()
    return {"config_variable": {"ok": False, "variable": VARIABLE, "error": fault, "advice": ADVICE}} if fault else {}


def vocabulary_is_on(workspace: str, report: dict[str, Any]) -> bool:
    """Whether the vocabulary check runs: by the active config, or by that of *workspace* when the active one is not usable."""
    from .v4.feature_flags import is_enabled_for_workspace, is_enabled_quiet

    return is_enabled_for_workspace(workspace, "vocabulary") if "config_variable" in report else is_enabled_quiet("vocabulary")


def exit_status(failed: list[str], *, rebuild: bool, migrate: bool) -> int:
    """1 when a check failed. ``--migrate-recall-log`` alone repairs another table, so only the config decides there."""
    return 1 if failed and (rebuild or not migrate or "config_variable" in failed) else 0
