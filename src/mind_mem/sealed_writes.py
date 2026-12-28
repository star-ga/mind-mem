# Copyright 2026 STARGA, Inc.
"""No clear text goes into a workspace with sealed files while the passphrase is not set.

With the passphrase the encrypted store starts at the door, and a file that it
adds to a sealed corpus is sealed. Without it the plain store opens, and each
write of it would lie in the clear beside the sealed files, where the owner
expects none. So a write is refused with the cause ``passphrase_missing``. A
read goes on: a plain file is served, and a sealed one gives no block.

Asked at the doors that store something, and at the writers of a corpus file
and of a proposal, for the programs that come through no door (the hooks, the
daemon, the scheduled jobs). ``encrypt_file`` and the restore of a backup do not
ask here: the first one needs the passphrase itself, and the second one puts
back the files as they were.
"""

from __future__ import annotations

import os

__all__ = ["refuse_beside_sealed", "refuse_without_key"]


def refuse_without_key(workspace: str) -> None:
    """Refuse a write into *workspace* when it holds a sealed corpus file and no passphrase is set.

    With a passphrase this is one environment read. With another store than the local files it is one more look at the config.

    Raises:
        StoreRefused: with the cause ``passphrase_missing``; nothing is written.
    """
    from .block_store_encrypted import _passphrase
    from .sealed_list import LIST

    if _passphrase():
        return
    from .storage import _MARKDOWN_BACKENDS, _backend_name, _corpus_has_ciphertext
    from .storage.refusal import StoreRefused

    if not os.path.lexists(os.path.join(workspace, LIST)) and not _corpus_has_ciphertext(workspace):
        return
    if _backend_name(workspace) not in _MARKDOWN_BACKENDS:
        return
    raise StoreRefused(
        f"the workspace {workspace!r} holds sealed files and no passphrase is set, so the text would be written in the clear "
        "beside them. Nothing was written: set MIND_MEM_ENCRYPTION_PASSPHRASE and do it again",
        cause="passphrase_missing",
        workspace=workspace,
    )


def refuse_beside_sealed(path: str) -> None:
    """:func:`refuse_without_key` for the workspace that holds the corpus file *path*; a file of no workspace passes."""
    from .block_store_encrypted import _passphrase
    from .storage.corpus_files import store_root

    if _passphrase():
        return
    root = store_root(os.path.dirname(os.path.abspath(path)))
    if root is not None:
        refuse_without_key(root)
