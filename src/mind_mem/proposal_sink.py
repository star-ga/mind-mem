"""The one writer of a staged governance proposal's proposer stamp.

Every door that stages a proposal for ``approve_apply`` (``propose_update``
corrections, closed-slot proposals, ``lint_autofix`` repairs, scan
proposals, import releases) renders its block and hands it here. The sink
stamps ``ProposedBy`` from the principal the transport bound, or the
unattributed identity when none is bound, and ``ProposerParty`` when that
principal holds an API key that another credential issued
(:func:`mind_mem.approval_identity.proposer_stamp`), and drops any
line of these two that the rendered text carried, so the stamp is never a
caller claim and no door can stage a proposal without it. Before a byte
lands, the sink reads its own output back the way the file reader does
(universal newlines, :func:`_reader_view`) and requires one block, one ``ProposalId`` and one ``ProposedBy`` equal to the
stamp, with no replaced value; otherwise it raises and writes nothing.

Every later change of a staged proposal file (apply, reject, rollback,
defer: a ``Status`` line and its annotation lines) passes the one rewrite,
:func:`write_proposal_status`. It refuses a carriage return or a line feed
in every value it writes, and it reads the result back with the reader's
newline rule: the same blocks, the target block changed only in ``Status``
and the annotation keys, and ``ProposedBy`` byte-equal to the stage-time
stamp. Otherwise it raises and writes nothing.

Relation signals take the same stamp here (:func:`stamped_signal_block`),
called by the one builder of a signal block. Graph proposals take it from
:func:`mind_mem.approval_identity.stamp_graph_proposer`.

The caller holds the proposal-file lock (it allocated the ``P-`` id under
it). Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .approval_identity import PARTY_FIELD, PROPOSER_FIELD, proposer_stamp
from .block_parser import parse_blocks
from .file_share import atomic_write
from .private_files import owner_only
from .sealed_text import open_sealed, rewrite_text, sealed_key
from .sealed_writes import refuse_beside_sealed

__all__ = ["stage_proposal_block", "stamped_block", "stamped_signal_block", "write_proposal_status"]

_ID_FIELD = "ProposalId"
_STATUS_FIELD = "Status"
_FIELD_LINE = re.compile(r"^[A-Z][A-Za-z]+:")
_KEY = re.compile(r"[A-Z][A-Za-z]+")
_STATUS = re.compile(r"[a-z][a-z_]*")
_HEADER = re.compile(r"^\[[A-Z]+-[^\]]+\]\s*$")  # the parser's header rule (block_parser.BLOCK_HEADER_RE)


def _reader_view(text: str) -> list[dict[str, Any]]:
    """The blocks of *text* as :func:`~mind_mem.block_parser.parse_file` reads them (universal newlines)."""
    return parse_blocks(text.replace("\r\n", "\n").replace("\r", "\n"))


def _check_read_back(stamped: str, stamp: str, party: str | None = None) -> None:
    """Raise :class:`ValueError` unless the reader (:func:`_reader_view`) sees exactly the one stamped proposal."""
    blocks = _reader_view(stamped)
    if len(blocks) != 1:
        raise ValueError(f"a staged proposal must read back as exactly one block, found {len(blocks)}")
    block = blocks[0]
    # A replaced field means a value held a line break that started a field line of its own.
    replaced = [line for line in block.get("_unparsed", ()) if _FIELD_LINE.match(str(line))]
    if replaced or not block.get(_ID_FIELD) or block.get(PROPOSER_FIELD) != stamp:
        raise ValueError(f"a staged proposal must read back with one {_ID_FIELD} and one {PROPOSER_FIELD} equal to the stamp")
    if block.get(PARTY_FIELD) != party:
        raise ValueError(f"a staged proposal must read back with the {PARTY_FIELD} of its proposer")


def stamped_block(block_text: str) -> str:
    """*block_text* (one rendered proposal) with the transport-bound ``ProposedBy`` line.

    Raises :class:`ValueError` when the text holds a carriage return (the
    file reader turns it into a line break the stamp did not see), when the
    bound principal holds a line separator or a control character, when
    the text does not hold exactly one ``ProposalId:`` line, or when the result does
    not read back through the file reader's view as one block carrying
    exactly that stamp.
    """
    if "\r" in block_text:
        raise ValueError("a staged proposal block must not hold a carriage return")
    record = proposer_stamp()  # raises on a line separator or a control character
    stamp, party = record[PROPOSER_FIELD].strip(), record.get(PARTY_FIELD)
    if not stamp:
        raise ValueError("the proposer stamp must not be blank")
    lines = [line for line in block_text.split("\n") if not line.startswith((f"{PROPOSER_FIELD}:", f"{PARTY_FIELD}:"))]
    at = [index for index, line in enumerate(lines) if line.startswith(f"{_ID_FIELD}:")]
    if len(at) != 1:
        raise ValueError(f"a staged proposal block needs exactly one {_ID_FIELD}: line, found {len(at)}")
    stamp_lines = [f"{PROPOSER_FIELD}: {stamp}", *([f"{PARTY_FIELD}: {party}"] if party else [])]
    stamped = "\n".join([*lines[: at[0] + 1], *stamp_lines, *lines[at[0] + 1 :]])
    _check_read_back(stamped, stamp, party)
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
    mid-line gets a line break first, so the block header starts a line. A
    sealed file is opened with its key and written back whole, sealed (see
    :mod:`mind_mem.sealed_text`); with no usable key it refuses and is left as it is.
    """
    stamped = stamped_block(block_text)
    key = sealed_key(path)
    if key is not None:
        before = open_sealed(path, key)
        written = ("\n" if before and before[-1] not in "\n\r" else "") + stamped
        rewrite_text(path, before + written, key)
        return written
    refuse_beside_sealed(path)
    written = ("\n" if _ends_mid_line(path) else "") + stamped
    with open(path, "a", encoding="utf-8", opener=owner_only) as handle:
        handle.write(written)
    return written


def stamped_signal_block(block: Mapping[str, Any]) -> dict[str, Any]:
    """*block* (one relation signal) with the fields of :func:`proposer_stamp`; carried values are dropped."""
    return {**{key: value for key, value in block.items() if key not in (PROPOSER_FIELD, PARTY_FIELD)}, **proposer_stamp()}


def _one_line(value: Any, what: str) -> str:
    text = str(value)
    if "\r" in text or "\n" in text:
        raise ValueError(f"a proposal {what} must not hold a carriage return or a line feed")
    return text


def _comparable(block: Mapping[str, Any], keys: frozenset[str]) -> tuple[dict[str, Any], list[str]]:
    """*block* without the *keys* a rewrite may set and the parser's derived ``_`` keys (line, entities, dates)."""
    fields = {k: v for k, v in block.items() if k not in keys and (k == "_id" or not k.startswith("_"))}
    prefixes = tuple(f"{key}:" for key in keys)
    return fields, [str(line) for line in block.get("_unparsed", ()) if not str(line).startswith(prefixes)]


def _check_rewrite(before: str, after: str, proposal_id: str, status: str, keys: frozenset[str]) -> None:
    """Raise :class:`ValueError` unless *after* is *before* with only *proposal_id*'s *keys* changed."""
    old, new = _reader_view(before), _reader_view(after)
    if [b.get("_id") for b in old] != [b.get("_id") for b in new]:
        raise ValueError("a proposal rewrite must keep every block, in order")
    targets = 0
    for was, now in zip(old, new):
        mine = was.get(_ID_FIELD) == proposal_id
        targets += mine
        if _comparable(was, keys if mine else frozenset()) != _comparable(now, keys if mine else frozenset()):
            raise ValueError(f"a proposal rewrite changed a field it may not change (block {was.get('_id')})")
        if mine and now.get(_STATUS_FIELD) != status:
            raise ValueError(f"a proposal rewrite must leave {proposal_id} with Status: {status}")
    if targets != 1:
        raise ValueError(f"a proposal rewrite needs exactly one block with {_ID_FIELD}: {proposal_id}, found {targets}")


def _status_line(lines: list[str], proposal_id: str) -> int:
    """Index of the ``Status:`` line of *proposal_id*'s block in *lines*, or ``-1`` (field order is free)."""
    for idx, line in enumerate(lines):
        if line.strip() != f"{_ID_FIELD}: {proposal_id}":
            continue
        start = idx
        while start > 0 and not _HEADER.match(lines[start]):
            start -= 1
        end = idx + 1
        while end < len(lines) and not _HEADER.match(lines[end]):
            end += 1
        return next((j for j in range(start, end) if lines[j].startswith(f"{_STATUS_FIELD}:")), -1)
    return -1


def write_proposal_status(
    path: str,
    proposal_id: str,
    status: str,
    annotations: Sequence[tuple[str, str]] = (),
    continuation: Sequence[str] = (),
) -> None:
    """Set *proposal_id*'s ``Status`` in the proposal file *path* and insert the annotation lines after it.

    The one rewrite of a staged proposal. The caller holds ``FileLock(path)``.
    *annotations* are ``(Key, value)`` field lines and *continuation* the
    indented lines that follow them; no value may hold a CR or LF, and no key
    may be ``Status``, ``ProposalId`` or ``ProposedBy``. Raises
    :class:`LookupError` when the block or its ``Status`` line is missing and
    :class:`ValueError` when a value or the result is refused; nothing is
    written in either case. A result that does not read back as written
    raises :class:`ValueError` too.
    """
    status = _one_line(status, "status")
    if not _STATUS.fullmatch(status):
        raise ValueError(f"a proposal status must be lower-case letters, got {status!r}")
    rendered: list[str] = []
    keys = {_STATUS_FIELD}
    for key, value in annotations:
        if not _KEY.fullmatch(str(key)) or key in (_STATUS_FIELD, _ID_FIELD, PROPOSER_FIELD, PARTY_FIELD):
            raise ValueError(f"a proposal annotation may not use the key {key!r}")
        rendered.append(f"{key}: {_one_line(value, f'{key} value')}")
        keys.add(key)
    rendered += [f"  {_one_line(line, 'continuation line')}" for line in continuation]
    key = sealed_key(path)  # a sealed file is opened with its key and written back whole, sealed
    if key is not None:
        before = open_sealed(path, key, universal=True)  # line ends as the plain read below gives them
    else:
        refuse_beside_sealed(path)
        with open(path, encoding="utf-8") as handle:
            before = handle.read()
    lines = before.split("\n")
    at = _status_line(lines, proposal_id)
    if at < 0:
        raise LookupError(f"no Status line for proposal {proposal_id} in {path}")
    lines[at] = f"{_STATUS_FIELD}: {status}"
    lines[at + 1 : at + 1] = rendered
    after = "\n".join(lines)
    _check_rewrite(before, after, proposal_id, status, frozenset(keys))
    if key is not None:
        rewrite_text(path, after, key)  # reads back as written, or raises
        return
    atomic_write(path, after)
    with open(path, encoding="utf-8") as handle:
        landed = handle.read()
    if landed != after:
        raise ValueError(f"the status write of {proposal_id} did not land in {path}")
