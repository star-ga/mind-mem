## [5.0.2] - 2026-09-13

### Security

- Document the recall-path prompt-injection surface identified in
  recent long-term-memory security research: text returned by
  `recall`, `hybrid_search`, `find_similar` and `prefetch` is corpus data
  approved through `propose_update` -> `approve_apply`, not an instruction
  for the calling agent. Added a docstring note to each of those tools, a
  new SECURITY.md threat-model row, and a "Prompt Injection via Recalled
  Content" subsection explaining the mitigation (governed-write narrows,
  does not eliminate, the surface) and its limit (no content filtering or
  instruction-detection is performed on approved blocks). Docs-only; no
  behavior change.

### Fixed

- Native `top_k_mask` (`lib/kernels.c`) selected against a finite `-1e30f`
  sentinel, so any score at or below `-1e30` (down to `-FLT_MAX`) could never
  be chosen — a wrong top-k on legitimately very-negative float32 scores. The
  sentinel is now `-INFINITY`: finite scores and `+inf` are eligible, while
  `-inf` and `NaN` are never selected; the `k>=n` and partial paths share that
  contract and native-ABI tests pin the boundary.

### Roadmap

- Recorded content-category decay policy (per recent research on
  memory decay and consistency) as a genuinely open item in
  `ROADMAP.md` / `EVIDENCE.md` rather than guessing at a taxonomy and
  default TTLs: `memory_tiers.py`'s existing TTL/LRU decay is
  recency-based, not content-category-based, and picking wrong defaults
  for the latter risks silently mis-flagging real users' data.

### Added

- `supersedes` typed lineage edge kind (`block_lineage.ALLOWED_KINDS`),
  motivated by the bi-temporal validity-window model described in recent research
  (bi-temporal supersession): a `supersedes(new, old)` edge marks `old` as fully
  replaced by `new`, distinct from `contradicts` (an unresolved conflict
  between two blocks that both still claim to be current). Wired into
  `KIND_DECAY` (1.0 — decays its target at least as fast as
  `contradicts`) and `EDGE_BOOST_WEIGHT` (0.0 — a superseded block's
  score is not inflated by the edge that replaces it), so
  `lineage_staleness.propagate_lineage_staleness` demotes the superseded
  block and its dependents with no changes to that propagator. Additive
  and backward-compatible: existing workspaces with no `supersedes`
  edges are unaffected.

### Fixed

- Sync `EVIDENCE.md` row 1, the README NIAH badge/provenance note, and
  `docs/integrations.md` with reality: `benchmarks/repro/niah/` has carried
  the committed, first-party-verified 250/250 package since b36ff3a
  (2026-09-05), but the surrounding prose still said "none committed" /
  "no full-matrix artifact is committed yet". Also corrected the NIAH
  embedder in `README.md`, `benchmarks/NIAH.md` and `docs/integrations.md`
  from `BAAI/bge-large-en-v1.5` to `all-MiniLM-L6-v2` — the model the
  committed harness (`tests/test_niah.py`) actually uses ("lighter model
  to avoid OOM on large matrices"); the docs had never been updated after
  that swap. No code change; independent reproduction of row 1 is still
  outstanding.
- Isolate recall cache entries by workspace, schema, request filters and a
  versioned configuration fingerprint, including workspaces with empty governed
  anchors. Keep provider-degradation evidence through filtering and cache replay.
- Bind opt-in anticipation bundles to the configuration and schema that
  produced them, retiring bundles when those coordinates change.
- Add explicit served-run outcome attribution. Validate the current workspace's
  served ledger and block membership before recording credit; distinct run
  identities stay distinct and repeated reports remain idempotent. Historical
  unbound outcome IDs and query labels remain readable.
- Apply recall lifecycle, event, maturity and date filters through the public
  MCP surface and cache keys. Preserve filter metadata on indexed hits and
  apply compound predicates before the final result limit.
- Honor the query-expansion configuration switch, and reject malformed switch
  values without crashing retrieval.
- Refuse anonymous REST access from directly constructed ASGI apps. The
  official launcher can enable local development access only after validating
  the loopback bind and absence of configured authentication mechanisms.
- Admit new audit and evidence payloads into immutable preimage bytes before
  hashing. Reject unsupported structured values, non-string or oversized keys,
  cycles, and resource-limit violations before writing. Existing ledger rows
  and the bytes of accepted payloads remain unchanged.
- Restore pooled PostgreSQL connections to the intended transaction mode on
  every check-in; discard a connection if restoration fails.
- Route vector indexing through the configured embedding provider chain.
  Keep usage-ledger imports outside retrieval scoring while retaining token-cap
  refusals and workspace binding for model-backed query expansion.
- Make dependency, Bandit, type-checking and PostgreSQL CI gates fail on missing
  execution or unusable reports. Require named pool-isolation controls to pass.

### Added

- Opt-in ontology constraints for predicate domains and ranges. Existing
  unconstrained stores retain their behavior until validation is enabled.
- Reproducible LongMemEval-S retrieval receipts and a Chroma comparison adapter.
  Retrieval measurements remain distinct from answer accuracy and independent
  verification; the committed replay gate checks published figures against
  their raw rows.

### Added — a forked evidence chain has a way back that forges nothing

`EvidenceChain` refuses to append to a store whose history did not load
intact, and that refusal is correct: the in-memory chain is empty after a
failed load, so an append would take `_GENESIS_HASH` as its `previous_hash`
and root a second chain behind the untrusted tail. What it did not come with
was a way back — a workspace whose ledger forked once could take no governed
write ever again. Measured in the field on a 606-record store: **zero** records
loaded, first break at line 30, **275** breaks in total (204 restarts at
genesis, 71 forks from a stale head), the most recent one that same day.

Recovery is deliberately not a repair. `_freeze_and_raise` already states the
constraint the design obeys — *"repairing the history by rewriting hashes is
never this code's decision"* — so the new `evidence_recovery` module **seals**
instead:

* `survey_chain_file()` reads the file end to end and classifies every break
  (`genesis_restart`, `fork_from_stale_head`, `unknown_parent`,
  `non_genesis_root`, `self_hash_mismatch`, `unreadable_record`,
  `scheme_downgrade`). Deliberately not built on `verify_chain()`, which reads
  the *loaded* entries and therefore has nothing to look at; and deliberately
  not stopping at the first break the way the loader does, because a census
  exists to say how much.
* `recover_chain()` / `EvidenceChain.recover_by_reanchor()` archives the
  damaged file byte-for-byte to `evidence_chain.jsonl.damaged-<UTC>`, proves
  the copy faithful by digest before touching anything, drops its write bits,
  and replaces the store with a single anchor record. That record links from
  `_GENESIS_HASH`, carries the archive's sha256 **as its `payload_hash`** —
  the digest is the thing being attested to, not a value alongside it — and
  carries the record count, head hash and break census in `metadata`, which
  the v3 preimage covers, so the census is as tamper-evident as the record.

No stored hash is rewritten, no record is dropped or reordered, and the
archived history still fails to verify afterwards with the same message it
failed with before. That is the property: the break is made permanent and
citable rather than made to go away. The new segment verifies from its own
genesis and accepts governed writes again.

The anchor is written under the existing `EvidenceAction.VERIFY` with
`metadata["recovery_verb"] = "REANCHOR"`, following the precedent
`lifecycle_evidence` set: a new enum member would make every older reader fail
to load the chain, and a chain nobody older can read is a poor answer to a
chain nobody can append to.

**Explicit only.** Nothing reaches recovery from `__init__`, from `create()`,
or from any read path — a ledger that heals itself when a process opens it is
not tamper-evident. `recover_chain` refuses without `confirm=True`; the new
`mm chain recover` refuses without `--confirm`, prints the damage census
before acting on every run, and refuses outright on a chain that verifies
clean. `mm chain survey` is read-only and exits 1 on damage so it can gate CI.
`--store` exists so a recovery is rehearsed on a copy first.

### Changed — request-bound policy and served-run receipts

- Keep a genuinely absent or readable empty governed ledger distinct from an unresolved
  head. Unreadable databases, malformed rows, and broken ledger or parent links bypass
  ordinary and anticipation caches and return fresh retrieval with explicit unproven
  status, without appending a served row. The direct cache APIs also refuse unresolved
  generations; healthy and genesis anchors retain their existing behavior.
- Capture the request policy snapshot once and use that same mapping for ranking and its
  attestation. A malformed `mind-mem.json` follows the bound MCP loader's built-in
  `DEFAULT_CONFIG` fallback; this is intentionally different from the historical unbound
  engine fallback of `{}` on the malformed-config path, and the recorded hash covers the
  mapping actually consumed. The request-context read counter is diagnostic only;
  `served_proof="recorded"` indicates that a ledger row was appended with the captured
  policy coordinates, not that the counter proved context consumption. Cache hits can
  legitimately record a row without re-running the engine.
- Context-bound served runs now write the additive `ServedRunV2` row with `serve_kind`
  and `context_digest`; the reader accepts both the historical V1 rows and V2 rows without
  rewriting or re-anchoring the ledger. Upgrade every reader process to the V2-capable
  reader before enabling V2 writes: the old V1-only reader cannot parse a V2 row. A safe
  rollback must retain a V2-capable reader for existing history even if the writer is
  reverted. Never delete, rewrite, or re-anchor existing ledger rows to accommodate an
  older reader.

### Fixed — release documentation

- Align the `ServedRunV2` schema docstring with its current writer: context-bound doors
  emit V2 once a generation is resolved. The reader continues to accept historical V1
  rows, and callers without V2 context retain the V1 writer path.

### Added — a snapshot has an identity, not just a directory

`PostgresBlockStore.snapshot()` required a filesystem path and read the
snapshot's identity off that path's basename. The whole point of the Postgres
backend is that the blocks of record are rows rather than files, so a
deployment whose API host shares no filesystem with the operator could not
snapshot at all — the one thing the backend exists to make possible.

`snap_id` is now a first-class parameter on `snapshot` / `restore` / `diff`
across every backend (`BlockStore` protocol, Markdown, Postgres, encrypted,
replicated, sharded). A snapshot is addressed by directory (the identity is
its basename, exactly as before), by `snap_id` alone, or by both — in which
case they must agree, because a row filed under one id while its exported
`MANIFEST.json` sits in a directory named another is unresolvable by the
cross-backend restore that export exists for. One definition of that rule,
`block_store.resolve_snapshot_target`, so the backends cannot drift on what
"the same snapshot" means.

For the Postgres backend the manifest lives in `<schema>.snapshots.manifest`,
written in the same transaction as `<schema>.snapshot_blocks` — beside the
rows it describes, so it travels with a dump or a replica and is readable from
any host that can reach the DSN. `snap_dir`, when given, still *exports*
`MANIFEST.json` to disk for a `MarkdownBlockStore` restore; the export is a
copy, never the record. An id-addressed snapshot touches no filesystem at all.
A filesystem-backed store resolves a bare `snap_id` under
`intelligence/applied/`, the directory the apply engine already writes
rollback snapshots to, so the call means the same thing on both backends. A
sharded cluster files each shard under `<snap_id>-shard-NN`: the shards do not
share a `snapshots` table, so the index has to be part of the id.

Every id passes `reject_unsafe_snap_id` — no separators, no `.`/`..`, no
control characters — the same containment the manifest-entry hardening in
`apply_engine._block_ids_in_snapshot` established, applied to the other half
of the surface. Nothing read back out of the database is used as a path: a
Postgres restore reinstates the set of ROWS carrying the `snap_id`, never a
list of names a manifest supplied.

Purely additive: every existing path-based caller keeps its exact behaviour,
and `apply_engine` is unchanged.

### Fixed — auto-enabled expansion re-entered its own fan-out, without bound

`HybridBackend._search_expanded` fans a query's variants out and calls
`search(..., _skip_auto_features=True)` for each one. That flag exists for
exactly one purpose — stop the nested call re-entering the feature that
started the fan-out — and its docstring says so. The *auto-enable* branches
beneath it read only `expansion_active` / `decomp_active` and never the flag,
so they switched the feature back on inside the nested call, on exactly the
query types that reach them.

Variant 0 of every expansion is the original query. So a `temporal` or
`multi-hop` query expanded into a list containing itself, expanded that into
the same list again, and did so at every level — each level holding a pool
blocked in `Future.result` on the next. One process reached 30,935 OS threads
at roughly 600 threads/second, which is what the suite's thread ceiling was
added to stop (`tests/conftest.py`).

`auto_enable` defaults to `true` and a `mind-mem.json` with no
`query_expansion` section gets that default, so this was on by default. The
fix is one clause on each branch: `if not _skip_auto_features and not
expansion_active and ...`. That is the depth guard — expansion and
decomposition are depth-1 decisions, taken at the top-level search and never
re-taken inside the fan-out they start. Every pool is kept; nothing is
serialized; well-behaved queries pay nothing, and `temporal` / `multi-hop`
queries get faster because they stop touring the thread limit.

Shipped in **v3.3.0** (`0c69561a`, decomposition) and **v4.0.2** (`c9cd8f22`,
expansion) and live through 5.0.1. The engine is what
`mcp/tools/recall.py::_recall_impl_uncached` reaches on its default
`backend="auto"`, so the affected surfaces are the MCP `recall` tool,
`api/rest.py:1038`, `api/grpc_server.py:190`, `mcp/tools/public.py:132`,
`mcp/tools/agent.py:160`, `mcp/tools/walkthrough_persona.py:164`, and
`mm explain --backend hybrid`. On REST and gRPC it was remotely triggerable by
one ordinary question.

**Off the two auto-enabled query types, nothing moves.**
`benchmarks/expansion_reentrancy_identity.py --battery off-path` fingerprints
the served `(id, score)` list — scores as `float.hex()`, so a one-ULP drift is
a difference — over four single-hop queries and 27 hits against a pinned
scoring instant. Pre-fix and post-fix digests are identical, all four.

**On those two types the ranking does move, and that is a correction.** What
the pre-fix code served depended on *where the box ran out of threads*: the
terminating `RuntimeError` was swallowed into a single-query fallback, so the
answer was a function of the machine rather than of the corpus — which the
documented contract (a pure function of corpus, config and scoring instant)
does not allow. Measured without exhausting anything, by serializing the
fan-out and raising the OS's own error at a chosen depth: on the pre-fix tree
the same four-query battery over the same corpus returns a **different digest
at every depth** (fan-out entries 29 / 54 / 92 / 146, max depth 3 / 4 / 5 / 6,
for abort depths 2 / 3 / 4 / 5). On the fixed tree it returns **one digest per
query at every depth and un-instrumented** — 4 entries, max depth 1. The
served order is now the documented depth-1 RRF fusion.

**And the thread-exhaustion failure is no longer indistinguishable from a
query that simply did not expand.** `RuntimeError: can't start new thread` and
an ordinary expansion miss both logged `query_expansion_failed /
fallback=single_query` at warning level, and the request still answered — which
is precisely why three releases shipped this with nothing in any log to find.
The record now carries `failure_kind`, `thread_exhaustion` is logged at error
level, and each kind increments its own counter. Serving is deliberately
unchanged: a recall still answers.

The regression test (`tests/test_hybrid_expansion_reentrancy.py`) reproduces
the defect **without leaking a thread** — a serial executor, a depth counter,
and the assertion that the fan-out is entered exactly once — because a test
that reproduces this by exhausting the machine does not report a failure, it
reports a SIGKILL. Measured peak for the whole file: 2 live threads. Four
mutations (each guard, and the failure classifier in both directions) were
each shown to turn a named test red. `tests/test_bench_hybrid_dispatch.py`
runs green at a peak of 10 live threads against a session baseline of 1 —
inside the fixed path's whole budget of 12 (a 4-worker fan-out plus one
2-worker leg pool per variant).

### Fixed — the score column now orders the results it is attached to

`rrf_fuse` wrote `rrf_score` and never wrote `score`. The fused item is a copy
of exactly one leg's dict, so the `score` it carried was whichever leg won that
copy: an unbounded BM25F number on some hits and a `[0, 1]` cosine on others,
in one column. Measured across 45 served lists on the fused path, 24 were not
non-increasing in the `score` the API returns — the column did not order the
results it was attached to. 27 of those 45 carry two or more hits, so 27 is
the count that could have failed and 24 of them did; after the fix, none do.
The count is re-derived from a committed artifact
(`docs/evidence/5.0.2-f1/score-contract-before-6cd37e5.json`) rather than
recalled, and a test asserts it against that file.

Fusion now sets the scale it produced (`score = rrf_score`), and both legs' raw
values survive beside it under `leg_scores` instead of one of them being
destroyed by the copy.

That column is the one the cross-encoder min-maxes, so a vector-sourced hit's
original weight collapsed to roughly zero. The ensemble members normalised
nothing at all: the BGE member blended a raw logit against it and the LLM
member a 0-100 integer, which made `blend_weight` a fiction — one column
decided the order at every weight an operator could set. Both members now
min-max their own output onto `[0, 1]` within the candidate set, as the
single-model reranker already did. The raw values stay on `_bge_score` and
`_llm_rerank_score`, so nothing readable before is lost.

`_explain.final` reported a stale `rrf_score` — stale because every stage after
fusion rewrites `score` — and the runtime check guarding it compared
`rrf_score or score` against `rrf_score or score`, a field against itself, so
it could not fail and never had. `final` now reads `score`, `bm25` reads the
BM25 leg's raw value out of `leg_scores`, and the invariant asserted is the one
that can be false: the ranked hits are non-increasing in `score`. Hits the
expansion stages append are excluded, because appending after the ranked list
is their documented design rather than a violation of it.

The order the product serves by default does not move.
`benchmarks/f1_score_contract_probe.py` captures the served `(id, score)` list
of the cross-encoder-off fused path; run against a `6cd37e5` worktree it
produces the committed before/after pair under `docs/evidence/5.0.2-f1/`, and
`benchmarks/ranking_identity.py` finds the served ids identical, in rank order,
across 89 default-path cases and 1,405 hits. Eleven of the 125 cases do move,
and every one of them is a case where a stage re-sorts on `score`:
`session_boost` (3 of 3 at the default config, 7 of 9 across the session-shaped
cases) and the opt-in `temporal_decay_hot_path` (2 of 3 on the plain corpus,
4 of 6 overall) — both of which were previously re-sorting on the mixed-scale
value, that is, discarding the fusion ranking they had been handed.

Where the order moves, it does not move down. `benchmarks/paired_scorecard.py`
over 400 questions of a session-shaped corpus — every block carrying a
`SessionId`, so the session-boost gate actually opens — returns no metric
`baseline_better` at any of three leg-correlation settings. `recall_any@5` is
15-vs-5 discordant in the fix's favour at the independent setting (p=0.0414),
and MRR is 72-vs-34 (p=0.0003) and 35-vs-4 (p<0.0001) at the two correlated
ones. Both discordant directions are in the artifact, always, including the one
reading that is not in the fix's favour: at the independent-legs setting MRR's
bootstrap interval is entirely negative, [-0.0729, -0.0241], while its sign
test does not clear alpha. Two rankers that err independently give rank fusion
nothing to fuse, which is why that setting is reported and not treated as the
operating point.

The unboosted order stays reachable: `retrieval.session_boost.auto_enable:
false` shuts that gate on a corpus that would otherwise open it, giving the
stable no-boost fused order. No capability is lost by shipping this unflagged.

### Fixed — reranking over the response set could not change what was recalled

The hybrid path sliced `fused[:limit]` before the cross-encoder ran, so every
block the reranker could promote was already being served. Reranking could not
change recall@k by construction: the model's latency bought a permutation. The
scan/sqlite path never had this defect — it has always reranked over up to
`MAX_RERANK_CANDIDATES`.

The order is now fuse -> rerank over `rerank_depth` -> filters -> `[:limit]`.
The new `recall.rerank_depth` defaults to `min(50, 5 * limit)`, is capped at
`MAX_RERANK_CANDIDATES` and then floored at `limit` — the floor is applied last
so a depth under the response size can never truncate the response — and is
threaded from the MCP `recall` surface, which previously passed only `limit`.
Every retrieval leg fetches at least that depth, and a test reads the `limit`
each leg was actually called with, because a depth the legs never filled is not
a depth.

Widening is conditional on a reranker actually running, since more candidates
change what RRF sees. On the reranker-off path it therefore contributes
nothing, and that is checked rather than argued: deleting the one line the
score-contract fix adds, from this tree, reproduces the pre-change served
lists byte-for-byte across all 125 probe cases. Every difference measured on
that path is the score contract, and none of it is this.

The probe that decides whether a reranker will run reads the ensemble's enabled
flag rather than calling `create_ensemble`, which constructs its members and
logs: a probe whose answer is "no" must leave no trace. The net effect on the
off path is one fewer query classification per search (4 to 3, measured), not
one more. Sixteen mutations of the new guards were each shown to turn a named
test red.

