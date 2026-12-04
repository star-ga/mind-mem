# Copyright 2026 STARGA, Inc.
"""The sites of the create-only write (``block_create.py``) that call ``write_block``.

Both enforce the receipt (``_admit`` runs ``require_admission`` first) and
write under their caller's scope: they mint nothing and open no scope.
``land_batch`` is not listed: it calls ``create_block``, and the doors that
call ``land_batch`` are the LOCAL entries of ``test_governed_write_paths``.
"""

CREATE_ONLY_CALLERS: dict[tuple[str, str], str] = {
    ("src/mind_mem/block_create.py", "create_block"): "implementation",
    ("src/mind_mem/block_create.py", "MarkdownCreateMixin.create_block"): "implementation",
}
