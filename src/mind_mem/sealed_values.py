# Copyright 2026 STARGA, Inc.
"""One sealed value inside a JSON journal: the text of a record of a sealed file, kept sealed beside its id and digests.

The undo journal of an apply holds each record as it was before the apply, so that a failed or a rolled back apply can
put it back, and the journal of deletions holds each removed block. For a record of a sealed file that text was plain in
the journal. It is one sealed value now:
``{"sealed": "<base64 of the sealed bytes>"}`` stands where the text stood; every other field (id, digests, write ids,
status) stays readable, so ``mm wal-status`` and the replay order need no key.

A plain text can never be taken for a sealed value: in JSON a text is a string, and its quotes are escaped.

:func:`value_files` names every file that may hold one. A passphrase rotation re-seals each of them
(:func:`reseal_values`) and refuses a workspace that holds a sealed value elsewhere.
"""

from __future__ import annotations

import base64
import binascii
import glob
import json
import os
import re
from collections.abc import Callable
from typing import Any

__all__ = ["holds_value", "is_value", "open_value", "reseal_values", "seal_value", "value_files"]

_FIELD = "sealed"
_VALUE = re.compile(rb'\{"' + _FIELD.encode() + rb'": "([A-Za-z0-9+/]+={0,2})"\}')
_PLACES = (
    (".mind-mem-wal", "*.undo.jsonl"),
    ("memory", "deleted_blocks.jsonl"),
    ("intelligence", "applied", "*", "APPLIED_STATE.json"),
    ("intelligence", "applied", "*", "UNDO_JOURNAL.jsonl"),
    ("intelligence", "applied", "*", "ROLLBACK_JOURNAL-*"),
)


def value_files(workspace: str) -> list[str]:
    """The present files of *workspace* that may hold a sealed value, sorted, as real paths."""
    root = glob.escape(os.path.realpath(workspace))
    found = {os.path.realpath(path) for place in _PLACES for path in glob.glob(os.path.join(root, *place))}
    return sorted(path for path in found if os.path.isfile(path) and not path.endswith(".tmp"))


def seal_value(value: Any, key: Any) -> Any:
    """*value* sealed with *key*; ``None`` (an absent record) and a value with no key stay as they are."""
    if key is None or value is None:
        return value
    data = json.dumps(value, ensure_ascii=False).encode("utf-8")
    sealed = bytes(key.encrypt(data))
    if bytes(key.decrypt(sealed)) != data:
        raise ValueError("the sealed bytes do not open to the value: nothing was written")
    return {_FIELD: base64.b64encode(sealed).decode("ascii")}


def is_value(stored: Any) -> bool:
    """True when *stored* is a sealed value."""
    return isinstance(stored, dict) and stored.keys() == {_FIELD} and isinstance(stored[_FIELD], str)


def open_value(stored: Any, key: Any, workspace: str) -> Any:
    """The value that :func:`seal_value` sealed; a plain value as it is.

    Raises:
        StoreRefused: the value is sealed and there is no key, or *key* does not open it.
    """
    if not is_value(stored):
        return stored
    from .storage.refusal import StoreRefused

    if key is None:
        why = "the journal holds sealed records and the store of its workspace has no key: set MIND_MEM_ENCRYPTION_PASSPHRASE"
        raise StoreRefused(why, cause="passphrase_missing", workspace=workspace)
    try:
        return json.loads(bytes(key.decrypt(base64.b64decode(stored[_FIELD], validate=True))).decode("utf-8"))
    except ValueError as exc:
        why = "a sealed record in the journal does not open with this passphrase"
        raise StoreRefused(why, cause="decrypt_failed", workspace=workspace) from exc


def _bytes_of(match: re.Match[bytes]) -> bytes | None:
    from .encryption import has_magic

    try:
        sealed = base64.b64decode(match.group(1), validate=True)
    except binascii.Error:
        return None
    return sealed if has_magic(sealed) else None


def holds_value(data: bytes) -> bool:
    """True when the bytes of a file hold a sealed value."""
    return any(_bytes_of(match) is not None for match in _VALUE.finditer(data))


def reseal_values(
    data: bytes, label: str, open_old: Callable[[bytes], Any], open_new: Callable[[bytes], Any], seal_new: Callable[[bytes], bytes]
) -> tuple[bytes, int]:
    """*data* with each sealed value under the incoming key, every other byte as it is; and the count re-sealed.

    Raises:
        RuntimeError: a value opens under neither key: the caller writes nothing.
    """
    count = 0

    def fresh(match: re.Match[bytes]) -> bytes:
        nonlocal count
        sealed = _bytes_of(match)
        if sealed is None or open_new(sealed) is not None:
            return match.group(0)
        plain = open_old(sealed)
        if plain is None:
            raise RuntimeError(f"a sealed value of {label} opens under neither the outgoing nor the incoming key")
        count += 1
        return b'{"' + _FIELD.encode() + b'": "' + base64.b64encode(seal_new(plain)) + b'"}'

    return _VALUE.sub(fresh, data), count
