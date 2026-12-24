# Copyright 2026 STARGA, Inc.
"""The refusal of an encrypted store that cannot start, with its cause as a code.

The full message (it names the workspace path and the error) goes to the log
and to a CLI's stderr. A network door answers with :func:`refusal_body`: a
code, the cause and the workspace's base name, never the path or the error text.
"""

from __future__ import annotations

import os
from typing import Any, NoReturn

from ..block_create import BlockStoreError

#: The closed set of causes.
CAUSES: tuple[str, ...] = (
    "passphrase_missing",
    "passphrase_too_short",
    "salt_damaged",
    "salt_missing",
    "data_key_missing",
    "workspace_unreadable",
    "key_dir_unwritable",
    "start_failed",
    "decrypt_failed",
    "keys_changed",
)
REFUSAL_CODE = "encrypted_store_refused"
#: The configuration fields that a refusal can name.
FIELDS: tuple[str, ...] = ("block_store", "block_store.backend")

__all__ = ["CAUSES", "REFUSAL_CODE", "StoreConfigRefused", "StoreRefused", "cause_of_start", "refusal_body", "refuse_sealed"]


class StoreRefused(BlockStoreError):
    """The encrypted store refuses: it cannot start, or a sealed file does not open. *cause* is one of :data:`CAUSES`."""

    def __init__(self, message: str, *, cause: str, workspace: str, field: str = "") -> None:
        if cause not in CAUSES:
            raise ValueError(f"unknown refusal cause {cause!r}")
        super().__init__(message)
        self.cause = cause
        self.workspace = workspace
        self.field = field  # the field of mind-mem.json that is wrong, never its value

    @classmethod
    def of_body(cls, body: dict[str, Any]) -> StoreRefused:
        """The refusal behind a :func:`refusal_body` that a tool answered with."""
        cause = str(body["cause"]) if body.get("cause") in CAUSES else "start_failed"
        field = body["field"] if body.get("field") in FIELDS else ""
        workspace = str(body.get("workspace", ""))
        return cls("the tool refused: the encrypted store cannot start", cause=cause, workspace=workspace, field=field)


class StoreConfigRefused(StoreRefused, ValueError):
    """A refusal for a ``block_store`` section that names no store; also the ``ValueError`` that callers catch."""


def refuse_sealed(path: str) -> NoReturn:
    """Refuse the sealed corpus file *path*, which the store of its workspace cannot decrypt: never "no block"."""
    from .corpus_files import store_root

    raise StoreRefused(
        f"{os.path.basename(path)} is a sealed corpus file and the store of this workspace cannot decrypt it: "
        "set block_store.backend to 'encrypted' and MIND_MEM_ENCRYPTION_PASSPHRASE to read it",
        cause="passphrase_missing",
        workspace=store_root(path) or os.path.dirname(os.path.abspath(path)),
    )


def config_refused(workspace: str, field: str, message: str) -> StoreConfigRefused:
    """The refusal of a config whose *field* is wrong; *message* goes to the log and to a CLI."""
    return StoreConfigRefused(message, cause="start_failed", workspace=workspace, field=field)


def cause_of_start(exc: BaseException) -> str:
    """The cause code of an exception raised while the encrypted store starts."""
    said = getattr(exc, "cause", None)
    if said in ("salt_missing", "data_key_missing", "workspace_unreadable"):  # the look for sealed content, when a key is gone
        return str(said)
    if isinstance(exc, OSError):
        return "key_dir_unwritable"
    text = str(exc)
    if isinstance(exc, ValueError) and "at least 8 characters" in text:
        return "passphrase_too_short"
    if isinstance(exc, ValueError) and "salt file" in text:
        return "salt_damaged"
    return "start_failed"


def refusal_body(exc: BaseException) -> dict[str, Any]:
    """The answer of every network door to a refusal: the code, the cause, the workspace's base name."""
    cause = getattr(exc, "cause", None)
    workspace = getattr(exc, "workspace", "") or ""
    field = getattr(exc, "field", "")
    return {
        "error": "encrypted store cannot start",
        "code": REFUSAL_CODE,
        "cause": cause if cause in CAUSES else "start_failed",
        "workspace": os.path.basename(os.path.normpath(workspace)) if workspace else "",
        **({"field": field} if field in FIELDS else {}),
    }
