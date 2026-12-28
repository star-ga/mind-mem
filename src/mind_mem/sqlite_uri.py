# Copyright 2026 STARGA, Inc.
"""The URI of a SQLite database that is opened read-only by its path."""

from __future__ import annotations

import os
from urllib.parse import quote

__all__ = ["read_only_uri"]


def read_only_uri(path: str) -> str:
    """The ``file:`` URI that opens *path* with ``mode=ro``, for any path the file system can hold.

    ``#``, ``?`` and ``%`` delimit a URI, so an unescaped path opened another file or none. The escape works on
    the path's bytes (:func:`os.fsencode`): a POSIX name that is not valid UTF-8 has no text form to escape.
    """
    return f"file:{quote(os.fsencode(path))}?mode=ro"
