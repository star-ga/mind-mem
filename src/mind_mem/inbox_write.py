# Copyright 2026 STARGA, Inc.
"""Land one inbox block under an id that no other record holds.

An inbox id is ``INBOX-[<tag>-]<UTC second>-<file name>``. Two drops with the
same file name in the same second (from two folders, or a name that only
differs in characters the id cannot carry) mint the same id. Up to 5.0.3
the door ended in ``write_block``, which replaces: the first record was
gone and both calls reported success.

:func:`land_inbox_block` creates the block only if its id is free. When a
record with the same source and text already holds the id, the call is a
retry and returns that id, also when that retry landed it while this call
was creating it. When another record holds it, the block takes the
next free id (``-2``, ``-3`` ...). Every landed block is read back before the
id is returned. When no free id is left, the call raises.

The claim of an id is the create-only write, which checks and writes under
the store's own lock (the block file's create lock on Markdown, the unique key
on Postgres). After a refused claim the holder is read again past the
Markdown store's cached file list (:func:`~mind_mem.block_create.held_now`):
a process that first looked before ``memory/INBOX.md`` existed never saw the
record that refused it, and stored the same drop again under ``-2``.
"""

from __future__ import annotations

import os
from typing import Any

from .block_create import BlockExistsError, BlockStoreError, create_verified, held_now
from .read_own_write import get_by_id_current

#: Ids tried per drop (the minted id, then ``-2`` .. ``-<n>``).
MAX_INBOX_IDS = 32


def _same_drop(stored: dict[str, Any] | None, block: dict[str, Any]) -> bool:
    return stored is not None and all(str(stored.get(k, "")) == str(block.get(k, "")) for k in ("Source", "Statement", "Subject"))


def land_inbox_block(workspace: str, file_path: str, block: dict[str, Any], *, content: str) -> str:
    """Create *block* under its id or the next free one, inside the inbox's admission scope. Returns the id."""
    from .compliance.text_screen import TextScreen
    from .enums import IngestTier
    from .governance_gate import get_gate
    from .pipeline_hash import stamp_transform_hash
    from .storage import get_block_store

    screened = TextScreen(workspace).block(block, target=f"inbox.{block['_id']}")
    if screened != block:  # the ledger commits to the text that lands
        block, content = screened, str(screened["Statement"])
    store = get_block_store(workspace)
    gate = get_gate(workspace)
    base_id = str(block["_id"])
    for n in range(1, MAX_INBOX_IDS + 1):
        block_id = base_id if n == 1 else f"{base_id}-{n}"
        stamped = stamp_transform_hash(workspace, {**block, "_id": block_id})
        if _same_drop(get_by_id_current(store, block_id), stamped):
            return block_id  # the same drop sent again: one record, no second write
        try:
            with gate.admit_block(
                action="INGEST",
                block_id=block_id,
                content=content,
                tier=IngestTier.EXTERNAL_INGEST,
                actor="inbox",
                metadata={"source": os.path.basename(file_path)},
            ):
                create_verified(store, stamped)
        except BlockExistsError:  # the create-only write is the atomic claim; read its holder past any cached file list
            if _same_drop(held_now(store, block_id), stamped):
                return block_id  # the same drop, landed by a retry that ran at the same time
            continue
        return block_id
    raise BlockStoreError(f"inbox: {base_id} and its next {MAX_INBOX_IDS - 1} ids are all taken; {file_path!r} was not written")
