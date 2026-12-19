### Fixed — the scope that mints ACTIVE had seven openers and no bound

`docs/GOVERNED_WRITES.md` says the apply engine applying an approved proposal
is "the only path to `ACTIVE`". The tree did not say that. Seven functions
opened `GovernanceGate.admit_proposal`, and nothing structural bounded the
number: the write-path invariant asks whether a sanctioned caller opens *some*
admission scope, never *which*. That scope is the broad one — it mints the one
tier whose `INITIAL_STATUS` row is `ACTIVE`, and its receipt answers "yes" to
every block id it is asked about — so each opener carried ambient authority to
write any block in the corpus at a status recall serves.

Measured, with no proposal of that id anywhere: `find_proposal(ws,
"P-19990101-999")` returned `(None, None)`, and `admit_proposal("P-19990101-999",
"fabricated")` followed by a `write_block(Status: active)` landed the block,
served it, and wrote two hash-chain rows — a receipt attesting to a review that
never happened.

Two changes. `tests/test_admit_proposal_openers.py` pins the openers by
`(file, function)` and fails the build on an unlisted one, with the corpus
floor, positive control and synthetic-rogue negative control the other
structural scans carry. And knowledge-graph edges got the scope they always
needed: `GovernanceGate.admit_edge` + `IngestTier.EDGE_APPROVAL`, covering the
edge id it commits plus whatever block ids the same decision re-stamps, and
nothing else. `graph_ingest.approve_relation_signals`, `mcp.graph_add_edge` and
`mcp.approve_edge` moved onto it, leaving exactly one production opener of the
`ACTIVE`-minting scope — the apply engine, which is what the document always
claimed.

The edge tier's `INITIAL_STATUS` row is `None` because an edge has no `Status`
field, and a `None` row constrains no status — so `governance_gate.
SCOPE_BOUND_TIERS` pairs tier and scope in both directions: `EDGE_APPROVAL` is
unreachable from `admit_block` / `admit_batch`, and an edge scope can mint no
other tier. Both directions read off one table.

Not fixed, and deliberately named: `admit_proposal` still takes a proposal **id
string** and never resolves it, so the receipt above is still forgeable by a
listed opener. `TestTheScopeIsAmbient` keeps that reproduction green so nobody
reads the allowlist as a closure; making the scope take a resolved proposal
record — and giving the two benchmark seeders a tier of their own instead of
borrowing the apply scope — is the next slice.

### Fixed — one list-valued `Tags` field bricked reindex for the whole workspace

`MarkdownBlockStore.write_block` accepts a block whose `Tags` is a list, renders
it in the corpus's list form, and the parser reads a **list** back. Every
consumer downstream of the parser was written for the string form. Measured: one
such block made `build_index` raise `'list' object has no attribute 'split'`
out of `_parse_speaker_from_tags`, and because the crash is inside the per-block
insert of a whole-workspace loop, the workspace's *other* blocks never got
indexed either.

Fixed at the layer the shape belongs to. `_recall_detection.normalise_tags`
renders the field as the comma-separated string its readers expect — a `str` is
returned unchanged, so a corpus that never held a list is unaffected — and
`_parse_speaker_from_tags` normalises before splitting. The five sibling readers
that put the raw value into a result payload, a SQLite parameter binding or an
FTS5 row (`sqlite_index._insert_block`, `sqlite_index._extract_fts_fields`,
`_recall_core._pg_block_to_hit`, two more in `_recall_core.recall`, and
`_recall_context._block_to_result`) normalise too: a guard added only where the
traceback pointed would have left a list in two parameter bindings.

Honest scope: the measured reach is the store API. `propose_update` passes tags
as a comma-separated string, so whether the sanctioned proposal path can produce
such a block is unverified and is not claimed. Other `Tags` readers outside the
recall/index path (`intel_scan`, `category_distiller`, `validate_py`,
`recall_vector`) still call `.split(",")` on the raw value and are untouched by
this change.

