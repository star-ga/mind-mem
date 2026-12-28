# Copyright 2026 STARGA, Inc.
"""A staged proposal in the form of 5.0.7: its op holds no digest of the block that it supersedes."""

from __future__ import annotations

import re

from mind_mem.apply_engine import compute_fingerprint, find_proposal


def without_source_digest(ws: str, proposal_id: str) -> str:
    """Rewrite the staged proposal without the digest, under the fingerprint of the op that is left. Returns the id."""
    proposal, path = find_proposal(ws, proposal_id)
    assert proposal is not None and path is not None
    op = {k: v for k, v in proposal["Ops"][0].items() if k != "source_digest"}
    with open(path, encoding="utf-8") as handle:
        text, found = re.subn(r"  source_digest: \S+\n", "", handle.read())
    assert found == 1, "the staged proposal carries no digest of its source"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(proposal["Fingerprint"], compute_fingerprint({**proposal, "Ops": [op]})))
    return proposal_id
