# Copyright 2026 STARGA, Inc.
"""The one switch for :mod:`mind_mem.ergonomics`: ``v4.agent_ergonomics``."""

from __future__ import annotations

FLAG = "agent_ergonomics"
KEY = "v4.agent_ergonomics.enabled"
DISABLED = f"agent ergonomics are off: set {KEY} = true in mind-mem.json"


def enabled(workspace: str) -> bool:
    """True when ``v4.agent_ergonomics.enabled`` is ``true`` for *workspace*.

    Workspace config first, then the ambient config. Reads only, logs
    nothing, raises nothing, so the off path is the build without the feature.
    """
    from ..v4.feature_flags import is_enabled_for_workspace

    return is_enabled_for_workspace(workspace, "agent_ergonomics")
