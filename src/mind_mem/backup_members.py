# Copyright 2026 STARGA, Inc.
"""The members of a backup archive: which one is safe to extract, where the ledgers ride, and the blocks it holds."""

from __future__ import annotations

import os
import tarfile
from collections.abc import Callable

from .block_parser import parse_blocks
from .corpus_registry import is_ledger_path

__all__ = ["LEDGER_ARCHIVE_PREFIX", "block_ids_in_archive", "is_safe_tar_member"]

#: Where the append-only ledgers ride in the archive.
#:
#: Not their live path, and that is the whole point. ``BACKUP_DIRS``
#: includes ``memory/``, so before 5.0.2 an archive held
#: ``memory/hash_chain_v2.db`` under its real name and ``restore --force``
#: wrote it straight back over the live chain: measured evidence −1,
#: hash_chain −1, and a block written after the backup gone with no record
#: it had existed.
#:
#: Excluding the ledgers outright would have closed the rewind by throwing
#: away a real capability — a backup is how an audit chain survives a lost
#: machine. Relocating closes it instead: the live path is *absent from the
#: archive*, so no restore can write it however hard it tries, while the
#: bytes are still there for an operator to take out by hand::
#:
#:     tar -xzf backup.tar.gz ledger-archive/
#:
#: :func:`mind_mem.backup_restore.restore_workspace` never extracts this prefix; it names it in the
#: result so the operator knows the chain is in the archive and where.
LEDGER_ARCHIVE_PREFIX = "ledger-archive"


def is_safe_tar_member(member: tarfile.TarInfo, ws: str) -> bool:
    """Validate a tar member is safe to extract into workspace.

    Rejects: absolute paths, traversal via .., symlinks, hardlinks,
    device files, and any path that resolves outside the workspace.
    """
    # Reject absolute paths
    if os.path.isabs(member.name) or member.name.startswith("/"):
        return False
    # Reject .. components
    if ".." in member.name.split(os.sep) or ".." in member.name.split("/"):
        return False
    # Reject symlinks and hardlinks (can point outside workspace)
    if member.issym() or member.islnk():
        return False
    # Reject device files
    if member.isdev():
        return False
    # Final check: resolved path must be inside workspace
    dest = os.path.realpath(os.path.join(ws, member.name))
    ws_real = os.path.realpath(ws)
    try:
        if os.path.commonpath([ws_real, dest]) != ws_real:
            return False
    except ValueError:
        # Different drives on Windows
        return False
    return True


#: Members this restore parses to name the blocks it is putting back.
#: Bounded so a crafted archive cannot make the pre-scan read an arbitrary
#: amount into memory before a single byte has been written.
_MAX_PRESCAN_MEMBER_BYTES = 8 * 1024 * 1024


def block_ids_in_archive(tar: tarfile.TarFile, ws: str, opened: Callable[[str, bytes], bytes | None]) -> list[str]:
    """Block ids the archive will reinstate, read from the archive itself.

    Read *before* extraction, because the scope has to be open before the
    workspace changes and afterwards the archive's version and the live
    version are the same thing. *opened* gives the plain bytes of a member,
    by its name: a sealed one is opened, and ``None`` is one that does not
    open and that the restore leaves in the archive.
    """
    ids: list[str] = []
    seen: set[str] = set()
    for member in tar.getmembers():
        if not member.isfile() or not member.name.endswith(".md"):
            continue
        if member.name.startswith(LEDGER_ARCHIVE_PREFIX + "/") or is_ledger_path(member.name):
            continue
        if not is_safe_tar_member(member, ws) or member.size > _MAX_PRESCAN_MEMBER_BYTES:
            continue
        handle = tar.extractfile(member)
        if handle is None:
            continue
        with handle:
            try:
                data = opened(member.name, handle.read())
                if data is None:
                    continue
                text = data.decode("utf-8")
            except (UnicodeDecodeError, OSError):
                continue
        try:
            blocks = parse_blocks(text)
        except (ValueError, TypeError):
            continue
        for block in blocks:
            bid = str(block.get("_id", "") or "")
            if bid and bid not in seen:
                seen.add(bid)
                ids.append(bid)
    return ids
