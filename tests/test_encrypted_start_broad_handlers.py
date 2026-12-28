# Copyright 2026 STARGA, Inc.
"""Each broad handler around a store read passes a refusal on: never an empty corpus, an empty list or a message with a path.

A file sealed under another key (``decrypt_failed``) and a refused start
(``passphrase_too_short``) reach the handlers of the accountability dashboard and
views, the pipeline hash, the self-editing lookup and the delete tool. Each one
raises the refusal (the delete tool answers the refusal body of its door).
"""

from __future__ import annotations

import json
import os

import pytest
from _f6_sites import build
from _f6_sweep import call_mcp, copy
from test_encrypted_start_refuses_doors import OTHER
from test_encrypted_start_wrong_key import DECISIONS, _seal_under_another_key

from mind_mem.storage.refusal import StoreRefused


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-handlers")), "backend")


def _wrong_key(template, tmp_path, monkeypatch) -> str:
    ws = copy(template, "unsealed", tmp_path, monkeypatch, None)
    _seal_under_another_key(ws, DECISIONS, tmp_path)
    return ws


def _calls():
    from mind_mem import accountability_dashboard, accountability_views, pipeline_hash
    from mind_mem.v4 import self_editing

    return {
        "accountability_dashboard._admitted_blocks": accountability_dashboard._admitted_blocks,
        "accountability_views.waste_view": accountability_views.waste_view,
        "pipeline_hash.pipeline_dirty_blocks": pipeline_hash.pipeline_dirty_blocks,
        "pipeline_hash.reextract_dirty_blocks": pipeline_hash.reextract_dirty_blocks,
        "v4.self_editing._current_block_content": lambda ws: self_editing._current_block_content(ws, OTHER),
    }


@pytest.mark.parametrize("site", sorted(_calls()))
@pytest.mark.parametrize("case", ["decrypt_failed", "passphrase_too_short"])
def test_each_broad_handler_passes_the_refusal_on(template, tmp_path, monkeypatch, site, case) -> None:
    if case == "decrypt_failed":
        ws = _wrong_key(template, tmp_path, monkeypatch)
    else:
        ws = copy(template, "unsealed", tmp_path, monkeypatch, "backend:short-passphrase")
    with pytest.raises(StoreRefused) as raised:
        _calls()[site](ws)
    assert raised.value.cause == case


def test_the_delete_tool_answers_a_file_sealed_under_another_key_with_the_code_and_no_path(template, tmp_path, monkeypatch) -> None:
    ws = _wrong_key(template, tmp_path, monkeypatch)
    answer = call_mcp("delete_memory_item", {"block_id": OTHER, "rationale": "a sufficiently long written reason"}, ws, template["staged"])
    body = json.loads(answer)
    assert body.get("code") == "encrypted_store_refused" and body.get("cause") == "decrypt_failed", answer[:300]
    assert ws not in answer and os.path.dirname(ws) not in answer
