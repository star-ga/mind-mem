"""The one writer of a staged governance proposal's proposer stamp.

Every door that stages a proposal for ``approve_apply`` (``propose_update``
corrections, closed-slot proposals, ``lint_autofix`` repairs, scan
proposals, import releases) renders its block and hands it here. The sink
stamps ``ProposedBy`` from the principal the transport bound, or the
unattributed identity when none is bound
(:func:`mind_mem.approval_identity.proposer_stamp`), and drops any
``ProposedBy`` line the rendered text carried, so the stamp is never a
caller claim and no door can stage a proposal without it. Before a byte
lands, the sink reads its own output back with the block parser and
requires one block, one ``ProposalId`` and one ``ProposedBy`` equal to the
stamp, with no replaced value; otherwise it raises and writes nothing.

Relation signals take the same stamp here (:func:`stamped_signal_block`),
called by the one builder of a signal block. Graph proposals take it from
:func:`mind_mem.approval_identity.stamp_graph_proposer`.

The caller holds the proposal-file lock (it allocated the ``P-`` id under
it). Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from .approval_identity import PROPOSER_FIELD, proposer_stamp
from .block_parser import parse_blocks

__all__ = ["stage_proposal_block", "stamped_block", "stamped_signal_block"]

_ID_FIELD = "ProposalId"


def _check_read_back(stamped: str, stamp: str) -> None:
    """Raise :class:`ValueError` unless the reader sees exactly the one stamped proposal."""
    blocks = parse_blocks(stamped)
    if len(blocks) != 1:
        raise ValueError(f"a staged proposal must read back as exactly one block, found {len(blocks)}")
    block = blocks[0]
    replaced = [line for line in block.get("_unparsed", ()) if str(line).startswith((f"{PROPOSER_FIELD}:", f"{_ID_FIELD}:"))]
    if replaced or not block.get(_ID_FIELD) or block.get(PROPOSER_FIELD) != stamp:
        raise ValueError(f"a staged proposal must read back with one {_ID_FIELD} and one {PROPOSER_FIELD} equal to the stamp")


def stamped_block(block_text: str) -> str:
    """*block_text* (one rendered proposal) with the transport-bound ``ProposedBy`` line.

    Raises :class:`ValueError` when the text holds a carriage return (the
    file reader turns it into a line break the stamp did not see), unless
    the text holds exactly one ``ProposalId:`` line, or when the result does
    not read back as one block carrying exactly that stamp.
    """
    if "\r" in block_text:
        raise ValueError("a staged proposal block must not hold a carriage return")
    stamp = proposer_stamp()[PROPOSER_FIELD].strip()
    if not stamp or "\n" in stamp:
        raise ValueError("the proposer stamp must be one non-blank line")
    lines = [line for line in block_text.split("\n") if not line.startswith(f"{PROPOSER_FIELD}:")]
    at = [index for index, line in enumerate(lines) if line.startswith(f"{_ID_FIELD}:")]
    if len(at) != 1:
        raise ValueError(f"a staged proposal block needs exactly one {_ID_FIELD}: line, found {len(at)}")
    stamped = "\n".join([*lines[: at[0] + 1], f"{PROPOSER_FIELD}: {stamp}", *lines[at[0] + 1 :]])
    _check_read_back(stamped, stamp)
    return stamped


def _ends_mid_line(path: str) -> bool:
    """True when *path* exists, is not empty and its last byte is not a line break."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                return False
            handle.seek(-1, os.SEEK_END)
            return handle.read(1) not in (b"\n", b"\r")
    except FileNotFoundError:
        return False


def stage_proposal_block(path: str, block_text: str) -> str:
    """Append the stamped *block_text* to the proposal file *path*; return the text written.

    Nothing is written when :func:`stamped_block` raises. A file that ends
    mid-line gets a line break first, so the block header starts a line.
    """
    stamped = stamped_block(block_text)
    written = ("\n" if _ends_mid_line(path) else "") + stamped
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(written)
    return written


def stamped_signal_block(block: Mapping[str, Any]) -> dict[str, Any]:
    """*block* (one relation signal) with ``ProposedBy`` from :func:`proposer_stamp`; a carried value is replaced."""
    return {**{key: value for key, value in block.items() if key != PROPOSER_FIELD}, PROPOSER_FIELD: proposer_stamp()[PROPOSER_FIELD]}
