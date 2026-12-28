# Copyright 2026 STARGA, Inc.
"""The sites of the create-only write (``block_create.py``) and of the unchanged-only write (``block_cas.py``) that call ``write_block``.

They write under their caller's scope: they mint nothing and open no scope.
The create-only sites enforce the receipt (``_admit`` runs ``require_admission``
first); ``write_unchanged`` hands the block to ``write_block``, which does.
``land_batch`` is not listed: it calls ``create_block``, and the doors that
call ``land_batch`` are the LOCAL entries of ``test_governed_write_paths``.

``ERASE_TOMBSTONE_CALLERS`` holds the erase closure's tombstone writer. It calls
``write_unchanged`` inside the ``admit_batch`` (RESTAMP) scope it opens itself,
so it is a LOCAL entry: a RESTAMP tier mints no status, and the only field it
changes is the tombstone ``Status`` that the delete's authorisation row names.
"""

CREATE_ONLY_CALLERS: dict[tuple[str, str], str] = {
    ("src/mind_mem/block_create.py", "create_block"): "implementation",
    ("src/mind_mem/block_create.py", "MarkdownCreateMixin.create_block"): "implementation",
    ("src/mind_mem/block_cas.py", "write_unchanged"): "implementation",
}

#: ``"local"`` is ``LOCAL`` of ``test_governed_write_paths``: the function opens the scope itself.
ERASE_TOMBSTONE_CALLERS: dict[tuple[str, str], str] = {
    ("src/mind_mem/derivation_closure.py", "tombstone_closure"): "local",
}

#: Every entry of this module, merged into ``SANCTIONED_WRITE_BLOCK_CALLERS``.
SCOPED_WRITE_CALLERS: dict[tuple[str, str], str] = CREATE_ONLY_CALLERS | ERASE_TOMBSTONE_CALLERS
