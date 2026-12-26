# Copyright 2026 STARGA, Inc.
"""Move a processed inbox drop into its archive folder under a name no other file holds.

The archive path was ``<staging>/<UTC second>/<file name>`` and the move was
``shutil.move``, which replaces on POSIX: two drops with one name in one
second kept only the second original, and the ``.error.txt`` beside it was
opened with ``"w"``. For a PDF, image or audio drop that original is the
source. :func:`move_to_staging` claims the target name with an exclusive
create first (``name``, then ``name-2``, ``name-3`` ...), so nothing is ever
replaced.
"""

from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone

from .private_files import make_dirs, owner_only

#: Names tried per archived file (the file name, then ``-2`` .. ``-<n>``).
MAX_ARCHIVE_NAMES = 1000


def claim_name(target_dir: str, name: str) -> str:
    """Create an empty file under the first free name of *name* in *target_dir*. Returns its path."""
    stem, ext = os.path.splitext(name)
    for n in range(1, MAX_ARCHIVE_NAMES + 1):
        candidate = os.path.join(target_dir, name if n == 1 else f"{stem}-{n}{ext}")
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        os.close(fd)
        return candidate
    raise FileExistsError(f"{name!r} and its next {MAX_ARCHIVE_NAMES - 1} names are taken in {target_dir}")


def move_to_staging(file_path: str, staging_root: str, error_text: str | None = None) -> str:
    """Move *file_path* under *staging_root*/<ts>/ without replacing a file there. Returns the new path."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target_dir = os.path.join(staging_root, ts)
    make_dirs(target_dir)
    target = claim_name(target_dir, os.path.basename(file_path))
    shutil.move(file_path, target)  # replaces only the empty file this call claimed
    if error_text is not None:
        with open(claim_name(target_dir, os.path.basename(target) + ".error.txt"), "w", encoding="utf-8", opener=owner_only) as fh:
            fh.write(error_text)
    return target
