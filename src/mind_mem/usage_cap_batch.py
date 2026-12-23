# Copyright 2026 STARGA, Inc.
"""Read the daily token cap once for a batch of model calls.

The usage meter reads the cap from ``mind-mem.json`` at each check and at each
record. A batch, such as the enrichment of a recall's results, makes two calls
for each block, so those reads grow with the blocks. Inside :func:`one_cap_read`
the cap of each workspace is read on its first use and kept until the block
ends. The ledger is still read and written at each call, so the count of
recorded calls stays exact and the cap still stops a batch in the middle.
"""

from __future__ import annotations

import contextvars
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Optional

_CAPS: contextvars.ContextVar[Optional[dict[str, Optional[int]]]] = contextvars.ContextVar("usage_batch_caps", default=None)


@contextmanager
def one_cap_read() -> Iterator[None]:
    """Inside the block, each workspace's cap is read once."""
    token = _CAPS.set({})
    try:
        yield
    finally:
        _CAPS.reset(token)


def cached(workspace: str, read: Callable[[str], Optional[int]]) -> Optional[int]:
    """The cap of *workspace*: read with *read*, once per :func:`one_cap_read` block, or at each call outside one."""
    caps = _CAPS.get()
    if caps is None:
        return read(workspace)
    key = os.path.abspath(workspace)
    if key not in caps:
        caps[key] = read(workspace)
    return caps[key]
