# Copyright 2026 STARGA, Inc.
"""What identifies a staged proposal: its fingerprint, and the digest of what a reviewer was shown.

The fingerprint is a line of the proposal itself. It finds a duplicate and an
edit of an op after staging. Up to 5.0.6 it covered six fields of an op, so a
changed ``field``, ``item``, ``list``, ``range`` or ``history`` kept it valid.
Version 2 (``v2-`` and 32 hex digits) covers every field of every op. A
proposal that an older release staged keeps its 16 digits and stays valid
under the old rule; the review says so.

Anyone who can write the proposal file can also write a new fingerprint. What
ties an approval to a text is :func:`proposal_digest`, the digest of the whole
proposal as the reviewer saw it. Each door that approves takes it (``mm review
--approve ID@DIGEST``, ``proposal_digest`` of ``approve_apply``) and passes it on
(:func:`expecting`): the apply is refused when the proposal it reads under its
lock has another one (:func:`moved_since_shown`). An approval by id with no
digest lands what the proposal file holds.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .block_parser import _coerce_value

VERSION_2 = "v2-"
_DIGEST = re.compile(r"[0-9a-f]{32}")
_LEGACY = re.compile(r"[0-9a-f]{16}\Z")
_EXPECTED: ContextVar[dict[str, str] | None] = ContextVar("mind_mem_shown_proposals", default=None)
#: Said beside a proposal whose fingerprint is of the old kind.
LEGACY_NOTE = "its fingerprint is of 5.0.6 or older and does not cover the field, item, list, range and history of an op: read each op"


def _canonical(value: Any) -> Any:
    """*value* as the proposal file hands it back: a scalar in the parser's reading, an empty one as ``""``."""
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    read = _coerce_value(value) if isinstance(value, str) else value
    return "" if read is None else read


def _ops(proposal: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [op for op in proposal.get("Ops") or [] if isinstance(op, Mapping)]


def compute(proposal: Mapping[str, Any]) -> str:
    """The version 2 fingerprint: type, target and every field of every op. An empty field counts as an absent one."""
    ops = [{k: v for k, v in _canonical(op).items() if v not in ("", {}, [])} for op in _ops(proposal)]
    canon = {"type": proposal.get("Type", ""), "target": proposal.get("TargetBlock", ""), "ops": ops}
    body = json.dumps(canon, sort_keys=True, default=str)
    return VERSION_2 + hashlib.sha256(body.encode()).hexdigest()[:32]


def compute_legacy(proposal: Mapping[str, Any]) -> str:
    """The fingerprint of 5.0.6 and older: 16 digits over six fields of each op."""
    fields = {"op": None, "file": None, "target": None, "value": "", "patch": "", "status": ""}
    ops = [{name: op.get(name, default) for name, default in fields.items()} for op in _ops(proposal)]
    canon = json.dumps({"type": proposal.get("Type", ""), "target": proposal.get("TargetBlock", ""), "ops": ops}, sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def is_legacy(fingerprint: Any) -> bool:
    return bool(_LEGACY.match(str(fingerprint or "")))


def expected_for(stored: Any, proposal: Mapping[str, Any]) -> str:
    """The fingerprint that *stored* must equal: of its own version."""
    return compute_legacy(proposal) if is_legacy(stored) else compute(proposal)


def prints_in(text: str) -> frozenset[str]:
    """Every fingerprint that the proposal file *text* holds, of a proposal in any status."""
    return frozenset(re.findall(r"^Fingerprint: (\S+)", text, re.MULTILINE))


def staged_already(text: str, proposal: Mapping[str, Any]) -> bool:
    """Whether the proposal file *text* holds a proposal with the ops of *proposal*, staged by this or an older release."""
    return any(f"Fingerprint: {fp}\n" in text + "\n" for fp in (compute(proposal), compute_legacy(proposal)))


def proposal_digest(block: Mapping[str, Any]) -> str:
    """The digest of a whole proposal as parsed: every field and every line that no field took."""
    shown = {k: v for k, v in block.items() if not str(k).startswith("_") or k == "_unparsed"}
    return hashlib.sha256(json.dumps(shown, sort_keys=True, default=str).encode("utf-8", "surrogatepass")).hexdigest()[:32]


def checked_digest(digest: str | None) -> str:
    """The digest that a caller gave with an approval, or ``""`` for ``None``. :class:`ValueError` for anything else, also an
    empty text: a variable that was not set must not switch the check off."""
    if digest is None:
        return ""
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ValueError(f"malformed digest {digest!r}: copy the Digest line of mm review --show")
    return digest


@contextmanager
def expecting(proposal_id: str, digest: str) -> Iterator[None]:
    """Inside: an apply of *proposal_id* is refused unless the proposal still has *digest* (empty: no expectation)."""
    token = _EXPECTED.set({**(_EXPECTED.get() or {}), proposal_id: digest} if digest else _EXPECTED.get())
    try:
        yield
    finally:
        _EXPECTED.reset(token)


def moved_since_shown(proposal_id: str, proposal: Mapping[str, Any]) -> str | None:
    """Why *proposal*, read before and again under the apply lock, is not the one that the reviewer was shown, or ``None``."""
    shown = (_EXPECTED.get() or {}).get(proposal_id)
    if not shown or proposal_digest(proposal) == shown:
        return None
    return f"Proposal {proposal_id} is not the one that was shown (digest {shown}); nothing was changed, review it again"
