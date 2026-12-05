# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the test takes the imported "seed_template" fixture as its argument)
"""``GET /memories`` rows carry ``etag`` (5.0.4): the record digest a client sends back as ``If-Match`` on ``DELETE /memories/{id}``.

This pin lives in its own file so ``tests/test_http_read_admission.py`` (above
400 lines) does not grow. Apart from this one added key the wire shape of
5.0.3 is unchanged; the DELETE side (409 on a stale ``If-Match``) is pinned in
``tests/test_undo_operator_steps.py`` (approval note N7).
"""

from __future__ import annotations

import shutil

from test_http_read_admission import _fresh, _list_memories, seed_template  # noqa: F401  (a fixture)

from mind_mem.block_cas import record_digest
from mind_mem.storage import get_block_store


def test_every_listed_row_carries_the_etag_of_its_stored_record(seed_template: str) -> None:
    workspace = _fresh(seed_template)
    try:
        _status, body = _list_memories(workspace, limit="1000", active_only="false")
        stored = {str(b.get("_id")): b for b in get_block_store(workspace).get_all(active_only=False)}
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    assert body["memories"], "positive control: the listing returned no rows at all"
    for row in body["memories"]:
        assert set(row) == {"id", "etag", "type", "category", "subject", "timestamp"}, f"the wire shape changed: {row}"
        assert row["etag"] == record_digest(stored[row["id"]]), f"the etag is not the record's digest: {row}"
