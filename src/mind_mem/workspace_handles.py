# Copyright 2026 STARGA, Inc.
"""Close the cached database handles of one workspace before its folder goes.

The index and the calibration store each keep a bounded cache of connection
managers, one per database, so that recalls reuse their connections. That
cache is meant to live, but a caller that removes a workspace folder must
close that workspace's entries first: an open file cannot be removed on
Windows, and elsewhere its descriptors would outlive the folder. A sealed
workspace also has a record in the home of the user, which goes with it.
"""

from __future__ import annotations

import os
from typing import Any


def _under(path: str, root: str) -> bool:
    return os.path.realpath(path).startswith(root)


def _release(module: Any, root: str) -> int:
    with module._conn_managers_lock:
        victims = [module._conn_managers.pop(p) for p in [p for p in module._conn_managers if _under(p, root)]]
    for mgr in victims:
        module._leases.close_or_retire(mgr)  # a manager still leased by a running query closes when it ends
    return len(victims)


def release_workspace(workspace: str) -> int:
    """Close and drop the cached managers of every database below *workspace*, and its sealed record; return how many managers."""
    from . import calibration, sealed_mark, sqlite_index

    root = os.path.realpath(workspace) + os.sep
    closed = _release(sqlite_index, root) + _release(calibration, root)
    sealed_mark.forget(workspace)
    return closed
