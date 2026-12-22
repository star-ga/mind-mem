# Copyright 2026 STARGA, Inc.
"""A model may not bring its own code.

A checkpoint loaded with ``trust_remote_code`` runs Python from its own
repository while it loads: a model name in ``mind-mem.json`` would then run
code that nobody reviewed. So every in-process load runs with the flag off.
An operator can name a model that may run its own code, one by one, under
``extraction.trust_remote_code`` (a list of model names, matched exactly);
nothing else turns it on. The model audit refuses a checkpoint that asks for
it, and its finding says the same as :data:`RISK`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .observability import get_logger

_log = get_logger("remote_code")

#: The key of the ``extraction`` section that names the models that may run their own code.
CONFIG_KEY = "trust_remote_code"

#: What the flag does, in the words the audit's finding and this default share.
RISK = (
    "a model loaded with trust_remote_code runs Python from its repository when it loads; "
    "mind-mem loads every model with it off unless extraction.trust_remote_code names that model"
)

__all__ = ["CONFIG_KEY", "RISK", "allowed"]


def allowed(model: str, config: Mapping[str, Any] | None) -> bool:
    """Whether *model* may run its own code: only when ``extraction.trust_remote_code`` lists it by name."""
    names = (config or {}).get(CONFIG_KEY)
    if names is None:
        return False
    if not isinstance(names, list):
        _log.warning("remote_code_key_ignored", key=f"extraction.{CONFIG_KEY}", reason="not a list of model names")
        return False
    return model in [n for n in names if isinstance(n, str)]
