# Copyright 2026 STARGA, Inc.
"""The one ``file:`` URI that opens a SQLite database read-only.

SQLite reads a ``file:`` URI by its own rules: ``?`` starts the query, ``#``
starts a fragment and ``%`` starts an escape. A path pasted into the URI as
it is stops at the first ``?`` or ``#`` it holds, so the database that is
opened is another file, named by the part before it, and ``mode=ro`` is
lost with the rest: SQLite then opens that other file to write, and creates
it when it is missing. A ``%`` in the path is read as an escape. Every
read-only open in the package builds its URI here, and
``tests/test_sqlite_ro_uri.py`` fails on a ``file:`` URI built anywhere else.
"""

from __future__ import annotations

import os
from urllib.parse import quote


def read_only_uri(path: str | os.PathLike[str]) -> str:
    """``file:<path>?mode=ro``, with every character of *path* but ``/`` percent-encoded.

    SQLite decodes the escapes back to the bytes of the path, so the file
    opened is *path* itself. A Windows path keeps its drive and its
    backslashes, which decode back unchanged.
    """
    return f"file:{quote(os.fspath(path), safe='/')}?mode=ro"
