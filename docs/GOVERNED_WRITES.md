# Governed writes

`UngatedWriteError`, `UngatedDeleteError` and `UngatedRestoreError` point here. This is
that page: the three ways content can leave or enter the store, and the receipt each one
requires.

## The rule

**No block reaches the store without a gate receipt.**

Every `BlockStore.write_block` begins with `require_admission(block_id)`. A write with no
open admission, or with a receipt that does not cover the block being written, raises
`UngatedWriteError`. It is raised, not logged and not degraded — an ungated write *is* a
governance bypass, and the apply path already lets that class propagate to abort.

## Why it is enforced rather than agreed

The claim "every write goes through `propose_update` → `approve_apply`" used to be a
code-review convention. It was false in the tree: `GovernanceGate.admit()` had two callers
while `write_block` had thirteen. Drop-folder ingest and agent messaging wrote blocks
stamped `Status: active` — indexed, immediately recallable, with the hash chain, the
evidence chain and the audit chain all absent.

A convention that four doors already ignored is not an invariant. This one is enforced at
the store, so a new door cannot forget.

## How to write a block

Open an admission through the gate. There are five; your tier decides which one you may use:

| opener | covers | who uses it |
|---|---|---|
| `admit_block(action, block_id, content, …)` | exactly that id | a single authored block |
| `admit_batch(action, batch_id, block_ids, content, …)` | the named set | bulk ingest, migration, re-extraction |
| `admit_edge(edge_id, content, block_ids=…, …)` | that edge, plus any block ids it names | `graph_add_edge`, `approve_edge`, `approve_entity_merge`, `reverse_entity_merge` and `approve_relation_signals`, committing one edge |
| `admit_artifact(artifact_id, content, …)` | that one derived artefact, never a corpus block | the lineage, compiled-truth and causal-graph doors |
| `admit_proposal(proposal_id, content, …)` | any block, for the scope | `apply_engine` applying an approved proposal — **the only path to `ACTIVE`** |

`admit_proposal` is the broad one, and the phrase "the only path to `ACTIVE`" is a claim
about **who opens it**, not only about the tier table. In 5.0.2 that claim was checked and
found untrue of the tree: seven functions opened it, three of them to commit a
knowledge-graph edge. `tests/test_admit_proposal_openers.py` now pins the openers by name
and fails the build on an unlisted one, and the edge doors moved to `admit_edge` — a scope
whose receipt covers the ids it names instead of every id it is asked about. One production
opener remains, and it is the apply engine.

**Known limit, stated rather than implied:** `admit_proposal` takes a proposal **id
string** and does not resolve it. Opening the scope with an id that names no proposal
succeeds, and the block it lands carries a chain record naming a review that did not
happen. Bounding the openers is what 5.0.2 does about it; making the scope take a resolved
proposal record is the next slice, and `TestTheScopeIsAmbient` in that test file is the
reproduction to invert when it lands.

```python
from mind_mem.enums import IngestTier
from mind_mem.governance_gate import get_gate
with get_gate(workspace).admit_block(
    action="MESSAGE", block_id=block_id, content=text, tier=IngestTier.EXTERNAL_INGEST, actor="agent",
):
    store.write_block(block)
```

The receipt is published on a `ContextVar` by the opener and read by `write_block`. You do
not pass it, and you cannot construct one — that is deliberate: a receipt you could hand
in is a receipt you could forge.

## Tiers decide status, callers do not

`INITIAL_STATUS` is the single place an initial `Status` is chosen. `admit_block` and
`admit_batch` refuse any tier whose row is servable, so **only an approved proposal can
mint `ACTIVE`**. A source with no `IngestTier` cannot obtain a receipt at all, so a new
ingest door fails closed rather than landing recallable blocks.

Untrusted sources — the inbox drop folder, importers, agent messages — arrive
`QUARANTINED` with an external-ingest tier and stay invisible to recall until a governance
proposal releases them.

### Edges are not blocks

`admit_edge` mints `IngestTier.EDGE_APPROVAL`, whose `INITIAL_STATUS` row is `None`. That
is not an exemption granted to an ingest door: what the scope writes is a knowledge-graph
edge, which has no `Status` field, so there is no honest value to put in the row. A `None`
row constrains no status, so the narrowness has to come from somewhere else — and it does,
from two directions at once. The receipt covers the edge id and whatever block ids the
caller named, and nothing else; and `governance_gate.SCOPE_BOUND_TIERS` makes the tier
unreachable from `admit_block` / `admit_batch`, so no other door can borrow a row that
constrains nothing. `E-` is also not a prefix the block store can route, so the covered id
cannot name a corpus file even in principle.

### Confined tiers

One tier is neither an input door nor a proposal apply. `DETECTOR_FINDING` records the
integrity scanner's own findings — contradictions and drift signals — and mints
`Status: open`, which recall recognises. It is allowed to because it is **confined**:
`enums.TIER_ID_PREFIXES` names the block-id prefixes it may write (`C-`, `DREF-`), and
`require_admission` refuses its receipt for any other prefix and for any status but the
one row it mints. Two corpora, one status, no choice.

Confinement narrows *where* a tier may write; it never widens *what* it may mint —
`SERVABLE` is still `{ACTIVE}` and `admit_block`/`admit_batch` still refuse every tier that
reaches it. A confined tier's row is also excluded from `admissibility.UNADMITTED`
(`enums.mints_quarantine`), because `open` is the lifecycle state of one corpus rather than
a quarantine marker — folding it in would withhold every `open` block in the product.
`tests/test_quarantine_redteam.py` pins the confined set to exactly one tier, so a second
one has to be argued for rather than added.

## Deletes

**No block leaves the store without a delete receipt.** Every `BlockStore.delete_block`
begins with `require_delete_admission(block_id)`, exactly as every write begins with
`require_admission`. A WRITE receipt is not transferable to a delete: the two are different
operations and a receipt names one of them. The openers are `admit_delete(block_id, …)` for
one id and `admit_delete_batch(batch_id, block_ids, …)` for a named set; a proposal-scoped
receipt is refused for a delete outright, because "any block, for the scope" is ambient
authority to destroy anything.

The scope records what it destroyed, not what it was asked to destroy: the store calls
`receipt.record_removal(block_id, content)` for each block it actually removed, and the
close record carries a Merkle root over those removals. A delete that removed nothing
writes no removal record — there is nothing to claim — while the admission row that opened
the scope stays in the chain, so "asked and found nothing" is still auditable.

**An erase reaches every block derived from what it erases.** Before the authorisation row
is written, the scope computes the reverse derivation closure of its ids: every block whose
`DerivedFrom` field names one of them, united with typed `derived_from` lineage edges, at any
depth (iterative, with a visited set, so a cycle ends; no depth cap). The authorisation row
names the frozen closure ids and the relation that reached each. Each block in the closure is
then written `Status: tombstoned` under one `RESTAMP` batch scope, and only then does the door
remove its source. The shared admission predicate refuses a tombstone ahead of the per-call
allow-list and the release set, so neither `include_pending` nor a release decision serves it.
A closure larger than `derivation_closure.max_closure` in `mind-mem.json` (default 1000)
refuses the whole delete and removes nothing; a ceiling of 0 refuses any erase that reaches a
derived block, and a missing or malformed setting is the default, never unlimited. A batch's
own ids are sources, never derived blocks. Gate-owned code sets the class per door, keyed on
the code object of the door that entered the scope: `compaction.compact_signals` (the expiry
sweep) retires and does not propagate; every other door erases. No caller argument, metadata
key or function name sets the class. The tombstones are written before the door body runs,
so a door body that raises leaves them in place; when the door body is done, on either exit, a
block derived from the sources after the plan was frozen is tombstoned under its own row. The SQLite index refuses a tombstone at each
seam that admits by id (searchable rows, released withheld rows, the served block count).
A door delete has no undo; a new derivation (a new id) or an admin governed status write
lifts a tombstone. No apply op removes a block today, so no apply reaches the delete scope
and there is no apply erase-then-rollback path. A tombstone write made inside an apply's op
span goes into its undo journal like any other store write. An undo withdraws the records
that an apply created, and it does not reach their derived blocks yet: no rollback reaches
a derived block.

**A withheld block is not a removed block.** An erase removes its source and withholds each
derived block. The text of a tombstoned block stays in its corpus file, in the index and in
earlier snapshots and backups, and no recall, export or read surface serves it. A delete of the
derived block by its own id removes its text from the corpus too. The store keeps the removed
source in its local recovery journal, `memory/deleted_blocks.jsonl`.

**The expected record is compared before the first write.** A single-block delete carries the
digest that its caller expects (`If-Match`), else the digest of the door's own read. The gate
compares it before the authorisation row and before the first tombstone, so a mismatch changes
nothing: no row, no tombstone, no removal. The compare under the lock of the removal stays. A
clear reads each digest right before each removal. A call with no rationale, or to a retired
gate, is refused before any corpus is read.

**A partial erase is told, not undone.** A written tombstone is not rolled back: a withheld
derived block is the safe side. An erase that stops after its first write answers with the key
`erase_incomplete`, on the MCP door and on the HTTP door (status 409):

```json
{
  "error": "erase incomplete: the same call again finishes the erase (...)",
  "detail": "derived block T-20260101-003 in the workspace root cannot be tombstoned (PermissionError, see the server log)",
  "erase_incomplete": {
    "source_removed": false,
    "tombstoned": ["D-20260101-002"],
    "still_live": ["T-20260101-003"],
    "verified": true
  }
}
```

`source_removed` is true when the workspace store no longer holds the source. `tombstoned` and
`still_live` name every derived block of the source, as a new read of each corpus finds them.
`verified` is false when a corpus could not be read again: the lists then hold what the writes
reported. The same call again, with the same `If-Match`, finishes the erase, unless `error` names
other steps (see below). When the source was already gone, that call answers with
`source_removed`, the ids it `tombstoned` and an empty `still_live`. A call that a lasting cause
stops again, with no new write, gives the same key and the same state in place of a plain server
error. A refusal (403) keeps its own reply. "Nothing was removed" is said only when no block was
written. `POST /clear` adds `removed` and `sources_left`, and names a block that an error kept in
`failed`. A second clear does not find a removed source again, so its reply says to delete each id
of `removed` when a derived block is still live.

**A delete removes the block of the workspace store only.** A namespace (`shared/`,
`agents/<id>/`, a declared custom one) can hold another block under the same id, and no delete
door removes that one. The reply names it:

```json
{"ok": true, "id": "D-20260101-001", "admission": "...", "other_copies": {"D-20260101-001": ["agents/bob", "shared"]}}
```

`other_copies` maps an id of the call (and, in a partial erase, an id of `still_live`) to the
namespaces that still serve a live block of that id. A tombstoned copy does not count. The key is
left out when there is none. A delete that stops with no plan of the erase (the corpora were not
read, or the plan was refused) says `"verified": false` and makes no statement about copies. A store
that refuses to start answers with its refusal body and nothing else.

| The source is held by | Reply of a single-block delete |
| --- | --- |
| the root corpus | erased, derived blocks withheld |
| the root corpus and a namespace | the same, with `other_copies` |
| a namespace only | not found (404) with `other_copies`; no row, no tombstone, no removal |
| no corpus, a derived block is live | the erase is finished: `source_removed` is true |
| no corpus, no derived block is live | not found (404) |

**A copy that no door reads.** A `restore --force` with other keys moves the present files to
`.mind-mem-aside/restore-<time>/`. An erase does not look into such a folder and deletes nothing
there. While one holds a file, the reply of each delete and clear that erased something, whole or
partial, names it:

```json
{"ok": true, "id": "D-20260101-001", "admission": "...", "copy_may_be_in": [".mind-mem-aside/restore-20260101-120000"]}
```

When a partial erase removed the root block and a namespace holds that id, the same call finds no
block to start from. Then `error` says to delete each id of `still_live`. A block of `still_live`
that `other_copies` names is in a file of that namespace: the operator removes it there by hand.

**A reply names no server path and no error text.** It holds block ids, namespace names, file
names from the workspace root and the class of an error. The text of the error, and of the errors
behind it, goes to the server log. The log line of the delete door has each secret-shaped value
replaced and the paths of the workspace relative to it. Other log lines, such as the failed start
of an encrypted store, can name the workspace folder.

**Two failures have fixed words at each door.** The facts above (`detail`, `verified`,
`other_copies`) stand beside them as far as the erase knows them; a refusal before the plan of the
erase holds `detail` only:

| A single-block delete | `DELETE /memories/{id}` | MCP `delete_memory_item` |
| --- | --- | --- |
| refused by the gate before its first write | 403, `error`: `delete refused by governance` | `error`: `governance_refused`, and `message` says what the operator does |
| stopped by an error that the door does not expect, before its first write | 500, `error`: `internal block store error` | `error`: `delete_failed`, and `message` names the place (Markdown corpus or block store) |

Every other failure has the same words at both doors, with two exceptions: the MCP door names the
file or the store that does not hold a block, and a Postgres store that does not start answers over
MCP that the store is not ready and over HTTP with `internal block store error`.

**A tombstone is a valid status in every corpus.** The validators accept it, so a governed apply
runs after an erase. What a tombstoned block still names (its erased source) is not a reference
that must resolve; the same name in a served block is.

**An edge reaches the closure whatever kind its pair held first.** The edge table keeps one
row per `(src, dst)` pair and its `kind` is set once, so a `derived_from` call on a pair that
already held `supports`, `cites` or `contradicts` kept the first kind. A set-once `derives`
column now records each `derived_from` call, and the first kind stays. The closure reads the
row `kind`, every kind the `lineage_kinds` table kept for the pair, and `derives = 1`, so a
`derived_from` call made before the `derives` column is still read from `lineage_kinds`.

**Limit: an old edge whose kind was never stored.** A `derived_from` call made before
`lineage_kinds` existed, on a pair that held another typed kind, is in neither table, so an erase
of the source does not reach that derived block. Its admission row in the chain holds the triple.
Remedy: record the edge again (`add_block_edge` with kind `derived_from`), before the erase.

**The erase reads what the primary holds.** With read replicas configured, the plan and the
late pass read the corpus from the primary, so a derived block a replica has not received
yet is still tombstoned. The late pass also tombstones a new copy of a planned id that a
writer made in any namespace while the delete scope was open. A released withheld row is
matched with tombstones excluded in the query itself, so tombstones never fill the result
window and hide a released match.

**The closure reads every served corpus and fails closed.** The walk reads the root corpus
and, on a Markdown-family backend, `shared/`, each `agents/<id>/` and each declared custom
namespace: the corpora a user tool or resource serves. Each tombstone is written through
the store of the namespace that holds the block, and the authorisation row names that
namespace. A corpus that cannot be read, or a held copy that cannot be tombstoned
(ciphertext under a namespace root, a copy outside the canonical file a write reaches, two
copies in one corpus), refuses the whole delete before the authorisation row: nothing is
written or removed, and the refusal names the block and the reason. A copy that can no
longer be read or written when the tombstones are written stops the scope before the
source delete. An id that only an edge reaches and no corpus holds is not a block: the row
names it apart from the tombstones, so every tombstone it names was written. A late
tombstone pass that fails after the source went still records the removal.

Every producer that writes a block from corpus text names its sources in `DerivedFrom`, inside
the governed write of that block: recompaction proposals, relation signals, contradiction and
drift findings, dream-cycle entity stubs and entity-ingest signals. A producer that mines raw
Markdown reads admitted blocks only (`mind_mem.derivation_sources`), so the text of a
tombstoned block is never derived again under a new id. Mined text can also be prose outside every
block. A stub or signal made from it names no source, no erase of a block reaches it, and the
producer logs `entity_without_source_block` with the entity and the file.

**Edge writers.** The MCP door `add_block_edge` is admin scope (`ADMIN_TOOLS`); a USER-scope
call is denied and writes nothing. The other writers are the operator CLI and the importer's
wikilink pass (kind `cites` only), so no USER-scope caller can change a closure. The caller
that writes edges and the caller that erases are one trust class, so the fail-closed refusal
stays, with no override: an admin edge from a block that cannot be tombstoned (for example
an id with no canonical file) stops the erase of its source, and the refusal names that block.

**Remedy for each refusal.** The operator acts, then runs the erase again:

| refusal | operator remedy |
|---|---|
| closure above the ceiling (names the count) | raise `derivation_closure.max_closure` in `mind-mem.json` |
| a corpus or the edge table cannot be read | repair the named file or index, so that it reads |
| a copy outside its canonical file, or two copies in one corpus (names the block) | repair the named copy: move it to its canonical file, or remove the second copy |
| a copy that vanished or cannot be written at tombstone time (names the block) | repair the named copy, so that it can be read and written |
| a copy under a ciphertext namespace root (names the block) | no remedy exists yet; the erase of that source stays refused |

**Cost.** An erase reads the served corpora two times (the plan and the late pass), and three
times when it reaches a derived block: the third read checks the tombstone writes, in the
corpora that hold them. A late pass that finds a new derived block adds one such read, and the
reply of a partial erase adds one read. A batch pays these reads one time for all its ids, and a
retire delete reads none. No time is given here: a time is stated only with the command and the
corpus size that gave it.

## A step that ended between two of its writes

Some steps write in more than one place, and a process can end in between. The next run finds what is there and writes
the rest, one time. A ledger row that is written then says so and gives the time of the step that it is about. It is a
new row at the end of its chain, and no row is changed.

A false row is worse than a missing one. So a late row is written only when it is proven which step it belongs to. What is
not proven is listed as not known, and nothing is written.

| Step | What is written later | When | The proof |
| --- | --- | --- | --- |
| `mm import`, on every store | the audit record of the run (`late_for`) | the next `mm import` | the note that the run left in the workspace, and its admission in the evidence chain |
| A delete, on every store | the removal row (`recorded_late`, `removed_at`) | a delete of the same id again, or `mm anchor --removals` | the entry of the deletion journal names the admission of the delete, and says that the block left the store |
| `report_outcome` | the provider profile and the trajectory file | the same report again | the outcome database |
| A tier demotion or eviction | its lifecycle rows (`recorded_late`, `changed_at`, `late_for`) | the next `mind-mem-compact` | a note in the transaction of the change |
| An archived block | the same rows | the next `mind-mem-compact` | the file of the run names the blocks that it moved |
| `mm skill optimize` | the signal id in the row of its mutation | the next run for that skill | the signal names the mutation and its text |

`mind-mem-verify` ends with 13 for a delete that is proven and has no removal row. `mm anchor --removals` writes these rows
and nothing else. `mm anchor` lists them, and what is not known. `mm import` lists an import that is not known in
`records_not_known`. `mm doctor` lists the session summaries that no signal names and changes nothing.

What is not known, and changes no exit code:

- **A delete of 5.0.7 or older.** Its entry in the journal names no admission. No row is written for it.
- **A delete by another node on the same PostgreSQL schema.** Each node has ledgers of its own, so its deletes are counted
  as not compared. Look at them on that node.
- **A delete on a Markdown or encrypted store that ended near the write of the file.** The journal is written before the
  block leaves its file, and one more line after it. Without that line the block can have been taken out by hand later. On an
  encrypted store the block must also be gone now, because the sealed file can be put back as it was.
- **An import after a restore or a copy** into a workspace that does not have the ledgers of the old one.

A step that still runs is left alone. Whether it runs is asked of its process, in the same run of the same machine and
in the same container. A step of any other place counts as ended after one hour, and so does one of 5.0.7 or older. **One hour
is also the limit of a step whose process still lives.** When a step takes longer, or the machine sleeps in the middle of
it, another run can write its row while the step goes on. The step then writes its own row too, and the late one says
`recorded_late` or `late_for`. Windows and macOS do not tell when a process started. There a process number that was given
to another program waits for one hour.

The confidence values of blocks are best effort: a stop can lose one observation of them, and no later run adds it.

## Restores

**A restore is the third door, and it is admitted at the seam too.** A restore withdraws
every block written since the snapshot and reinstates the versions under it — the most
destructive operation the product has — and through 5.0.1 it was the one mutation held up
by convention: every sanctioned caller went through `apply_engine.restore_snapshot`, and
nothing made a caller that did not fail. Measured on 5.0.2 with the write and delete gates
already closed: a governed block died to a bare `store.restore(snap)` and neither ledger
moved.

Every `BlockStore.restore` now begins with `require_restore_admission(snap_dir)`, before
the snapshot is read, so an ungated caller fails by authorisation and cannot learn whether
a snapshot exists. The receipt it accepts has four properties, each refusing a receipt that
would otherwise be silently transferable into a restore:

| property | must be | why |
|---|---|---|
| `operation` | `WRITE` | a restore re-writes content; a DELETE receipt is not transferable to it |
| `kind` | `BATCH` | a restore reinstates a set and withdraws another, so it needs a receipt naming both — a block receipt covers one id, a proposal receipt covers whatever it is asked about |
| `tier` | `RESTAMP` | minted for a re-stamp of already-governed content, never for an ingest |
| `chain_verified` | true | the gate read the admission back out of the durable chain |

`apply_engine.restore_snapshot` is the opener: it hashes the snapshot manifest, computes the
ids it will reinstate and — from the live tree, before anything moves — the ids it will
withdraw, and opens `admit_batch(action="RESTORE", tier=RESTAMP, block_ids=<both sets>, …)`
around the store call. The load-bearing refusal is the `kind` row: the apply engine rolls
back from *inside* an open `admit_proposal`, and without it the proposal's ambient receipt
would authorise a bare `store.restore()` on that path.

Tests that exercise restore mechanics open the same scope through one shared helper,
`tests/_restore_scope.py::restoring(workspace, batch_id=…, block_ids=…)`, which mints a real
receipt through the gate — never a stand-in — so a test using it fails if the gate stops
minting the shape the seam accepts. Each such test file carries a positive control that an
ungated restore still raises and reverts nothing.

## Threads

`contextvars` do not cross a new `threading.Thread`. That is fail-closed and correct: a
background writer must open its own admission scope inside its thread. Do not work around
it by hoisting the receipt.

## Testing code that writes blocks

Tests that legitimately call `write_block` open a **real** admission through the gate — see
the `admitted` fixture in `tests/conftest.py`. There is deliberately no test-only
constructor, no wildcard receipt and no environment escape hatch, and the fixture is not
autouse: a suite-wide admission would silently defeat the invariant everywhere.

## What keeps this true

`tests/test_governed_write_paths.py` walks the AST for every `write_block` call and every
direct corpus append, and fails on any caller outside an allowlist that must carry a
written justification. It is built not to pass vacuously — a corpus floor, a positive
control on a known call site, and a negative control run against synthetic rogue source.
Without that test the invariant would decay at the next feature.

`tests/test_governed_restore_seam.py` does the same for the third door: it pins
`apply_engine.restore_snapshot` as the only opener of a `.restore(` call in `src/`, checks
that every `restore` implementation calls `require_restore_admission` (an import alone does
not count, and the matcher is itself tested against source that lacks the call), and runs
the ungated restore against a live block to show it raises and the block survives.
