# Copyright 2026 STARGA, Inc.
"""The folders of this host that an operator opened for a tool that takes a host path.

One form for every such tool: an environment variable with a list of folders.
The vault tools ask it of every caller. The arch tools and the signing of a
model ask it of a caller over a network only (:func:`over_a_network`): the one
local client that started a stdio server has the rights of its user anyway.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

__all__ = ["allow_any", "folders_of", "inside", "over_a_network"]


def folders_of(variable: str) -> list[str]:
    """The resolved folders that the environment *variable* lists; empty when it is not set.

    The list is split on ``os.pathsep`` and on ``;``. A split on ``:`` would cut
    a Windows path at its drive letter, and ``;`` is taken everywhere.
    """
    raw = os.environ.get(variable, "").replace(";", os.pathsep)
    return [os.path.realpath(part.strip()) for part in raw.split(os.pathsep) if part.strip()]


def allow_any(variable: str) -> bool:
    """True when the environment *variable* opens every folder."""
    return os.environ.get(variable, "").lower() in ("1", "true", "yes")


def inside(path: str, folders: Iterable[str]) -> bool:
    """True when the resolved *path* is one of the resolved *folders* or lies below one."""
    target = os.path.realpath(path.strip())
    for folder in folders:
        try:
            if os.path.commonpath([target, folder]) == folder:
                return True
        except ValueError:  # another drive
            continue
    return False


def over_a_network() -> bool:
    """True when the active call came from another program than the local client of a stdio server.

    A caller with a token is one, also when its identity cannot be read, and so is each caller of an MCP HTTP server
    without a token. A call from Python (the CLI) is none.
    """
    from mind_mem.read_authz import CallerUnresolved, caller_principal

    from . import anon_http
    from .local_door import is_local

    if is_local():
        return False
    try:
        return caller_principal() is not None or anon_http.is_served()
    except CallerUnresolved:
        return True
