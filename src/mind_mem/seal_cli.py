# Copyright 2026 STARGA, Inc.
"""``mm seal``: do the sealed files of a workspace fit their list, and the word of the owner that they do.

``check`` changes nothing. ``accept`` is for an owner who changed sealed files by hand: it takes them as they are and
writes the list again (:mod:`mind_mem.sealed_list`). It is a command of the person at the machine: no tool and no route has it.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from .sealed_set import KEYS_DIR

__all__ = ["add_seal_parser", "cmd_seal"]

_SAID = {
    "changed": "has other sealed bytes, and is listed with them",
    "new": "was not on the list, and is listed now",
    "plain": "is plain text now, and is off the list",
    "linked": "is a link now, and is off the list",
    "gone": "is gone, and is off the list",
    "closed": "does not open with the keys at hand, and stays refused",
}


def add_seal_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Register ``mm seal`` on *subparsers* and return its parser."""
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "seal",
        help="Check the sealed files of a workspace against their list, or accept them as they are.",
        description=(
            "check: name each sealed file that was replaced, exchanged, put back, deleted or added since the last write "
            "(exit 1 when there is one). accept: take the files as they are now. Run accept only for changes that you made."
        ),
    )
    parser.add_argument("action", choices=("check", "accept"), help="check changes nothing; accept writes the list again.")
    parser.add_argument("--workspace", default=None, help="Workspace to read (default: $MIND_MEM_WORKSPACE or cwd).")
    parser.add_argument("--json", action="store_true", help="Machine-readable output.")
    parser.set_defaults(func=cmd_seal)
    return parser


def _manager(workspace: str, *, accept: bool) -> Any:
    """The keys of *workspace*. Raises ``StoreRefused`` with the cause, as the start of a store does.

    With *accept* the list may be gone, damaged or older: the start of the store refuses then, and the owner has the word.
    """
    from .block_store_encrypted import EncryptedBlockStore, _passphrase, get_block_store
    from .encryption import EncryptionManager
    from .storage.refusal import StoreRefused

    word = _passphrase()
    try:
        store = get_block_store(workspace)
    except StoreRefused as exc:
        opens = word and os.path.isfile(os.path.join(workspace, KEYS_DIR, "salt"))
        if not accept or not opens or exc.cause not in ("sealed_files_changed", "decrypt_failed"):
            raise
        return EncryptionManager(workspace, str(word), accept=True)
    if not isinstance(store, EncryptedBlockStore):
        need = "the sealed files cannot be checked: set MIND_MEM_ENCRYPTION_PASSPHRASE"
        raise StoreRefused(need, cause="passphrase_missing", workspace=workspace)
    return store._em


def cmd_seal(args: argparse.Namespace) -> int:
    """``mm seal check`` and ``mm seal accept``."""
    from .mm_cli import _named_workspace
    from .sealed_list_whole import differences
    from .storage.corpus_files import cli_door

    workspace = os.path.realpath(_named_workspace(args))
    with cli_door():  # a refusal: ERROR, the cause and the workspace on stderr, exit 1
        if args.action == "check":
            said = differences(_manager(workspace, accept=False)._files)
            print(
                json.dumps({"ok": not said, "differences": said}, indent=2) if args.json else "\n".join(said or ["every sealed file fits"])
            )
            return 1 if said else 0
        got = _manager(workspace, accept=True).accept_files()
    if args.json:
        print(json.dumps(got, indent=2))
    else:
        lines = [f"{path!r} {_SAID[kind]}" for kind in _SAID for path in got[kind]]
        print("\n".join(lines or ["every sealed file was on the list already"]))
    return 1 if got["closed"] else 0
