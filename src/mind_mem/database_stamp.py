# Copyright 2026 STARGA, Inc.
"""Name the state of the blocks of a database store, for the recall cache.

The stamp of the files cannot see a row that changes in a database.
"""

from __future__ import annotations

from .observability import get_logger
from .storage import _MARKDOWN_BACKENDS, _backend_name, _config_of, get_block_store
from .storage.corpus_files import pass_refusal

__all__ = ["database_stamp"]

_log = get_logger("database_stamp")


def database_stamp(workspace: str) -> str | None:
    """ "" for a store of files, the state of the rows for a database, None when it has no name.

    None tells the caller to bypass the cache. A store with replicas or shards has no name here.
    """
    try:
        config = _config_of(workspace)
        if _backend_name(workspace, config) in _MARKDOWN_BACKENDS:
            return ""
        store = get_block_store(workspace, config=config)
        state = getattr(store, "state_stamp", None)
        return None if state is None else str(state())
    except Exception as exc:  # an unnamed state is never cached
        pass_refusal(exc)
        _log.warning("database_stamp_unavailable", error_type=type(exc).__name__)
        return None
