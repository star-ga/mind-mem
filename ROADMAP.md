# MIND-Mem Roadmap

> Naming (2026-11-10): the policy project extensions E1–E6 were numbered I10–I15 (E*n* is the former I(*n*+9)); the code and wire ids stay 10 to 15. 512 defines seven canonical conditions. I1–I9 are the policy project's implementation of them. Extensions are the policy project's own and are not part of 512.

> **Reality check (2026-05-20 honesty pass):** the v3.2.0+ sections
> below were drafted ahead of the v3.9 → v4.0 release ladder and many
> items shipped without being checked off here. The bulk of v3.2.0
> through v4.0.0 Groups A/B/C/D/E/G is done in code; see
> `CHANGELOG.md` for the canonical version-by-version record. This
> file now flips checkboxes to match the shipping state and surfaces
> only the items that remain *genuinely* open.

## Current source and publication

**Source: v5.0.8.** Published versions are listed on
[PyPI](https://pypi.org/project/mind-mem/#history). The version before this
source is v5.0.7 (2026-12-27, `CHANGELOG.md`). Publication of this source is a
separate release check (`docs/status.md`). Published tags and archives remain
immutable. See `CHANGELOG.md` for the per-version record.

The source includes, since 5.0.4, Qdrant collection import, admitted graph
context for chat, native top-k boundary checks, configuration-bound training
spend approval, MCP product-version reporting and release-metadata controls.
These additions are not part of the 5.0.3 archives.

> **5.0.0 / 5.0.1 — context for reading this roadmap.** 5.0.0 deleted 47
> modules (14,711 LOC) plus 43 test files on the argument "nothing imports it".
> That argument was wrong: **"nothing imports it" is evidence about WIRING,
> never about worth.** 5.0.1 restored all 47 and wired 41 behind default-OFF
> flags; the remaining 6 are deliberately unwired, each with a written trigger
> in `scripts/reachability_baseline.txt`.
>
> Two consequences for planning an item:
> 1. An item whose code EXISTS but has no caller is **built-but-unwired**, not
>    done and not worthless. Wiring it is usually far cheaper than the roadmap
>    entry implies, so check before estimating.
> 2. `scripts/check_reachable_modules.py --list` now separates *deliberately
>    waiting* (a decision, with its trigger) from *no recorded decision* (an
>    open question). The second must never silently become a deletion.

## Positioning (2026-10-08)

MIND-Mem is the **governed memory layer for multi-agent and regulated use**: many
agents share one memory, and no agent can change it unreviewed. Every write is
proposed, reviewed and applied, contradictions are surfaced rather than overwritten,
and every change carries hash-anchored audit evidence that replays bit-identically.
Roadmap items are ranked against that position: features that weaken review, audit or
replay are out of scope however popular they are elsewhere.

## Genuinely Open Items (post-5.0.1 reality)

Surfaced at the top so the actual remaining work is visible without
scrolling 1500 lines of historical sections. Each item is followed
by its full description below.

### Group NM — Optional model-native memory research (2026-11-26, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Optional model-native memory: a compressed per-turn state, one shared sparse
route per turn, and per-layer attention state rebuilt on demand. Research only.
Nothing is built and no claim is made. Not to be confused with Group N (chunk boundary).

MIND-Mem stays a public, standalone, local-first governed memory product.
Default installs, retrieval, admission and evidence work with no GPU, no model
weights, no proprietary software and no remote service. Native memory is an
optional derived cache and provider. It is never a source of truth and never a
way around review, ACLs, revocation or the existing served-set receipts. Every
NM module sits behind a new optional extra and a default-off flag. With the flag
off the extra is not imported and every existing result is byte-identical
(same rule as the 2026-11-26 benchmark item below).

NM reuses what exists. It adds no new codec, receipt format, recency rule,
benchmark registry or model-training path.

- [ ] **NM0 — Inventory, rights and baseline plan.** Written first, no code.
  Resolve the overlap of the v4.0 "Long-context recall mode" entry with the wired
  `context_budget` path (see the unimplemented-flag note in
  `src/mind_mem/v4/flag_registry.py`); NM absorbs that open question. List what
  already covers each NM part: the 4-Tier Memory Consolidation boxes and Group RA.0
  (one tier axis), Group H text recompaction, Group J anticipation cache, the
  "Quantized prefix cache" box and "A trained codebook for the compressed vector
  index" (pick one vector codec, add none), Group RE and the served-set ledger
  (evidence), the "Two more memory benchmarks and a fixed-candidate rerank test"
  item (2026-11-26), "A 'not worse' verdict for paired benchmarks", "A plain-retrieval
  baseline beside every memory number", Group L1 (utility per context token), and
  the Pure-MIND Core Port. Unmerged branch work that covers a part is landed or
  re-gated, not re-planned. Record the code, weight and dataset licences of the
  upstream method and any model used, and review patent exposure, as separate
  checks.
- [ ] **NM1 — Independent reference reproduction.** On one supported local model,
  reproduce a reference method's fixed compression and shared top-K routing with on-demand
  reconstruction, against the reference baseline named in the rights record. When the 2026-11-26
  benchmark item lands, reuse its harnesses and its pinned fixed-candidate list.
  Report retrieval error and decoder error separately, the exact
  hardware, and raw rows that `benchmarks/repro_verify.py` can recompute. A
  reproduction that cannot be run by a third party from the repository and
  public inputs does not count.
- [ ] **NM2 — Standalone provider contract.** A default-off local backend behind
  one provider interface: capability discovery, a bounded state manifest, binding
  of each state to the revision of its source block, admission before fetch,
  revocation and invalidation that remove the derived state, an integrity check,
  and a safe fallback to ordinary recall on any error. A pure-Python reference path
  (the optional extra may add numeric and model-loading libraries; the default
  install keeps zero dependencies). Reuse `load_causal_lm` for model loading.
  Model cold start, the fallback chain and the attestation of each recall leg
  follow Group W (W.1 to W.3); NM adds no second rule for them. Nothing here may
  need a private package.
- [ ] **NM3 — Native state memory prototype.** Compressed state bank, one fixed
  route per turn, layer-specific reconstruction and a bounded active cache. Raw
  source blocks are kept, and the state is rebuilt from them. Any RAM/SSD store or
  GPU-resident index enters only after the storage-bandwidth measurement that the
  "Prefix-stability as a recall property" item asks for, and after the Group M7
  tier-ablation gate; promotion and decay reuse the tier work. Tests: corrupted state,
  stale state, resource limits, namespace leaks, revocation.
- [ ] **NM4 — Hybrid and adaptive research.** Compare external-only, native-only,
  hybrid (lexical, graph, vector and native) and plain retrieval on one matched
  model, dataset and machine. Cover compression and routing budgets, exact-source
  fallback and abstention. When they land, use the two recall A/B arms of the
  2026-11-26 benchmark item and the paired verdict of "A 'not worse' verdict for
  paired benchmarks". Count all memory, I/O, quality and failures.
- [ ] **NM5 — Reproducible acceptance.** One pinned protocol on LoCoMo,
  LongMemEval, MemBench and PersonaMem. Report retrieval and answer quality
  separately; cold and warm latency; GPU-resident size and total store size; RSS,
  VRAM and disk; utility per context token (Group L1). No benchmark label reaches
  the model; no leakage. Raw rows and an independent verification path are
  committed. Evidence reuses the served-set receipt and Group RE. Scores that enter
  evidence are fixed-point, ties break on the lower chunk id, and no cross-provider
  bit-identity claim is made without proof.
- [ ] **NM5.1 — Long-context and bounded-state cases (2026-12-13, from the intake
  "Bounded-state attention, governed recall and ultra-long context qualification").**
  NM3 and NM4 add cases here, not a second store: a bounded working summary plus
  recalled exact records; authorization before recall; temporal and version scope;
  deletion that also reaches every summary derived from the deleted span (the
  tombstone rule of "Custody of compacted agent context"; today a derivation edge
  carries ranking weight only); provenance of each recalled record. Retrieval
  correctness and answer correctness are two scores. Fixtures: rare facts,
  conflicting updates, long-delay recall, abstention, redaction, restart and
  adversarial content; a caller with no bound identity is one arm of the
  cross-session test. A bounded state is never assumed complete.
- [ ] **NM6 — Optional native kernels.** Only after NM1 correctness and matched
  conformance. Any compiled kernel or ternary representation enters through the
  Pure-MIND Core Port promotion rules (byte-identical to the Python reference,
  performance cap, Python fallback). A ternary representation also follows
  "Forward-only training trial for the ternary 2B model" and "Training recipe for
  the sub-2-bit mind-mem model". The public provider stays usable without it.

NM does not replace or block the 4B retrain and its acceptance rule, any current
release gate, text recompaction, retrieval accountability, or the Pure-MIND Core
Port. No training, paid or not, and no default activation until a separate
resource approval and acceptance evidence exist. Any trained component joins the
ternary 2B and sub-2-bit training sections named under NM6, not the 4B path. No superiority or release claim until
matched tests pass. Code, model, dataset and patent rights are reviewed separately.

### Correctness — found by the internal pre-release check on 5.0.4 (4 items, fixed 2026-10-08)

A throwaway-workspace check (three look-alike Tuesday calls, then a correction
moving one of them to Thursday) found four defects. Each was fixed test-first and
the original reproduction re-run against the fixed tree.

- [x] **The merge planner proposed merging memories that differ in who, when or time zone.**
  "Dana Tue 10am Arizona" and "contractor Tue 10am Pacific" scored 0.82 and were offered
  as a `keep_longer` merge, which would have dropped the Dana memory. A merge is now never
  proposed when people, day/date, clock time or time zone differ (`fact_slots.py`, used by
  `granularity_align.find_merge_candidates`). Test: `tests/test_granularity_align_discriminators.py`.
- [x] **A superseded memory still ranked #1 in recall.** Every recall leg (scan, SQLite FTS,
  hybrid) now demotes superseded/revoked hits on its own wide pool before its own limit cut:
  a dead hit scoring at or above the lowest live hit is re-scored below that live score (the original
  score is kept in `_replaced_demoted_from`), dead hits do not count against the wide window,
  the FTS fetch or the rerank caps, and the scan knee keeps its historical cut plus any live
  hit it keeps when judged among live hits. The post-filter funnel sort remains as a
  backstop. The live replacement keeps its slot at every limit and the old one stays
  recallable as history. Tests: `tests/test_recall_superseded_rank.py`,
  `tests/test_recall_superseded_leg_cut.py`, `tests/test_recall_superseded_wide_pool.py`,
  `tests/test_recall_replaced_demotion_invariants.py`.
- [x] **Rolling back a correction also reverted later config changes, then blocked the workspace.**
  Two causes: every restore put back the snapshot's `mind-mem.json`, and
  `SpecBindingManager.get_binding` cached the binding forever (its docstring promised to
  reload on change), so a long-running process never saw a later `mm config set`. A restore
  now keeps the live attested config, and the binding cache is keyed on a stat of the
  binding file. Test: `tests/test_rollback_restores_memory_only.py`.
- [x] **A changed fact (Tuesday → Thursday) was not flagged as a contradiction.** The
  classifier only knew negation words and status pairs, and both text extractors skipped the
  `Statement` field. A restatement about the same people with a different day, time or zone
  is now a contradiction, and `propose_update` returns a `contradicts` list naming the
  committed block (present only when one exists). Test: `tests/test_contradiction_changed_fact.py`.

### Correctness — steps that are marked done before their last write (9 items, done for 5.0.8)

**Status:** 5.0.7 repairs 20 places where a process that ends between two writes of one step lost the second one.
5.0.8 repairs the eight that were left, and one limit of a server. None of them lost a memory block.

**Owned work:**

- [x] `mm import`: a second run writes the audit record of blocks that an earlier run landed without one.
  Test: `tests/test_import_record_after_a_stop.py`.
- [x] `mind-mem-verify` names a delete on a PostgreSQL or encrypted store that has no removal row (`removal_rows`, exit
  code 13; on Markdown too). Tests: `tests/test_removal_rows.py`, `tests/test_encrypted_removal_rows.py`.
- [x] `mm import` and deletes: the missing row is written from the batch and from the deletion journal, and says that it
  was written later. Tests: the three files above.
- [x] A repeated outcome report folds into the provider reliability profile when the first one did not.
  Test: `tests/test_outcome_sidecars_after_a_stop.py`.
- [x] A repeated outcome report writes the trajectory file when it is missing. Test: the same file.
- [x] Lifecycle rows of compaction and of the memory tiers are written with the change, or by the next sweep.
  Test: `tests/test_lifecycle_receipts_after_a_stop.py`.
- [x] `mm skill optimize` stores the id of a signal that is there already in the row of its mutation.
  Test: `tests/test_skill_signal_link.py`.
- [x] `mm doctor` lists session summaries that have no signal (read only). Test: `tests/test_doctor_summary_links.py`.
- [x] REST with its own TLS certificate counts a connection and starts its time limit before the handshake.
  Test: `tests/test_rest_tls_limits.py`.

**Acceptance:** for each item a test ends the process between the two writes, runs the step again and finds both.
The confidence values of blocks stay best effort, and the documents say so
([a step that ended between two of its writes](docs/GOVERNED_WRITES.md#a-step-that-ended-between-two-of-its-writes)).

### Model — retrained `mind-mem-4b` (1 item, in progress since early October 2026)

- [~] **Retrain `mind-mem-4b` on a newer base model.** In progress since early October 2026 as a full fine-tune of a newer 4B open-weight base. The base checkpoint's identity and licence are recorded in the model card and the training manifest. Acceptance rule: 100% on every gate and every benchmark under the fairness rules. The held-out split is scored only as an aggregate. Every number is reported three ways (full, dev, held-out), with the official answer key as the headline. No benchmark label reaches the model at runtime. No change is kept if it lowers the held-out score or any other gate. The published weights are a full fine-tune of the previous 4B base built against an earlier tree, so they describe a tool
  surface that has since moved. Several planned features depend on a model trained
  against the current surface. Full fine-tune (not QLoRA), corpus regenerated from a
  current checkout; pipeline already in-tree under `train/`. On ship: regenerate the
  GGUF, refresh the model card on the model hub, restate the throughput numbers in `README.md`
  (they are measurements of the *current* weights), and re-verify `mm install-model`.
  Needs a GPU with enough memory for a 4B full fine-tune; it does not fit typical local hardware.
  Source preparation now includes a deterministic
  [MCP contract inventory](train/source-corpus.md) derived from registration
  wiring, signatures and literal docstrings. It does not import the historical
  corpus or evaluation modules. The inventory is preparation evidence only;
  a reviewed training corpus, independent evaluation and the verified base
  revision remain open.
  *Not replaced by a training-free weight patch (decided 2026-11-13).* A patch
  that writes fixed values into a few MLP units, without training, can add a
  behaviour that fires in a matching context. It does not add knowledge: the
  names, arguments and rules of the tools registered after the current weights
  were trained are not in those weights, and a few written units cannot hold
  them. This retrain therefore stays required. A patch of that kind, for a
  fixed-format behaviour only, would ship as a separate adapter on the
  inference side, never on this item's path.

### Governance — content-category decay policy (1 item, integration in progress)

- [~] **Category-based (not just recency-based) TTL for governed facts.**
  The opt-in implementation now uses explicit `ContentCategory` and
  `ContentValidFrom` fields, configured infra/status lifetimes, durable
  decision/architecture/credential categories, and the pinned recall date.
  Recall validity, dream stale detection and workspace-aware tier decay
  consume it; revoked credentials are withheld by recall and shared read
  admission. No default lifetime is guessed. See
  [the policy and acceptance controls](docs/content-lifecycle.md).
  Namespace-specific source identity and the full transport sweep remain
  integration checks before this item is closed.

  Original requirement and rationale:
  `memory_tiers.py` already decays/evicts blocks by *access recency*
  (`TierPolicy.ttl_hours`, LRU-style demotion between `MemoryTier` levels) —
  a block nobody has touched in a while ages out regardless of what kind of
  fact it is. What's still missing, with memory decay, conflict resolution and
  privacy treated as explicit *policies*, and with consistency verification,
  temporal decay and access control treated as three separate safeguards,
  is decay keyed to *what kind of fact it is*, independent of
  how often it gets recalled: an infra/status-type fact (e.g. "service X is
  healthy") should go stale on a short fixed clock even if it keeps getting
  recalled and re-confirming itself, a decision/architecture-type fact
  should not decay just because nobody looked at it for a month, and a
  credential-type block should never auto-decay but must support an
  explicit revoke. Storage `BlockKind` and lineage `KIND_DECAY` classify
  different things; neither supplies a fact's semantic lifetime. Numeric
  TTLs remain an explicit deployment policy rather than inferred defaults.

### Group D — Network hardening (3 items; +1 shipped in v4.0.14)

- *(tracked below — see “TLS 1.3 minimum + cert pinning” in the status section; listed twice, counted once)*
- [x] **Audit headers** (`X-MindMem-Request-Id`, `X-MindMem-Actor`, `X-MindMem-Purpose`) — **shipped v4.0.14** on REST (`api/rest.py`), gRPC (`api/grpc_server.py`: `audit_context_from_metadata`, and `bind_call_context` around each handler), the stdlib transport (`http_transport.py`), and outbound peers (`v4/federation_client.py` sends `audit_context.outbound_audit_headers()`).

### Group B — Knowledge graph (2 items)

- [x] **Block versioning + time-travel** — **shipped** (`v4/block_versioning.py`: `block_history(block_id)` + `content_as_of(...)` over the applied-edit chain; `recall(..., as_of=date)` now plumbs the point-in-time projection through every backend)
- [x] **Conversational chat layer** — **shipped** (`chat_memory.py` + `chat_citations.py` + `chat_generators.py`): `chat_with_memory(workspace, question)` returns an answer whose every claim sentence carries a `[[block_id]]` that is resolved against the block store before the call returns. Ungrounded or fabricated ids raise `CitationError` (or reject, per `on_invalid`); empty recall returns the literal `"no record found"` without invoking a generator at all. The answerer is a dependency-injected seam — the in-box `extractive_generator` is deterministic and offline, the service adapter is opt-in. Surfaced as a Python API, the `chat_with_memory` MCP tool, and the `mind-mem-chat` console script.

> See also **Group K — Graph-from-text construction + edge-grounded recall**
> (below): description-grounded entity resolution, blocking + LLM-arbitration,
> answer-with-edge-citations, cross-source edge confidence, schema versioning,
> degree-gated profile synthesis — and **K.2 — Ontology-governed logical
> knowledge graph**: making `ontology.py` executable on the graph write paths,
> relation-level semantics (domain/range/inverse/transitive), a bounded
> deterministic reasoner, and `GraphEvidencePack`.

### Group C — KG governance / UX (6 items)

- [x] **Lint with auto-fix** — the Python API, registered `lint` / `lint_autofix`
  MCP tools, and `mm lint --fix <finding_id>` are wired behind opt-in `v4.lint`.
  Reading findings requires user scope; staging a repair requires admin scope.
  The repair remains a proposal until the separate approval gate applies it.
  `tests/test_lint_wiring.py` exercises registration, actual role refusal,
  CLI staging and the lint-to-approval path; `tests/test_lint_autofix.py`
  covers typed refusal and proposal construction.
- *(tracked below — see “Local visual viewer” in the status section; listed twice, counted once)*
- [x] **Auto-generated hierarchical index** — `index.md` + `log.md` autogen
- *(tracked below — see “Adversarial / poisoning defense” in the status section; listed twice, counted once)*
- [x] **Ingest codepoint sanitization** — strip/normalize invisible-Unicode (zero-width, Unicode tag chars, bidi controls) on blocks + proposals *before* they reach the HITL gate or any model. The threat: payloads hidden in invisible Unicode pass a monitor whose tokenizer silently deletes them before its model sees them. Based on recent research (verify claims, revision and artifact rights before reproduction). Cheap fix = NFC-normalize + reject/flag disallowed codepoint categories at ingest.
- [x] **Memory reputation / trust scores** — shipped as the validity gate's FIFTH component, not a separate subsystem: `src/mind_mem/provenance_class.py` classifies a block `operator` > `agent-verified` > `agent-inferred` > `external-ingest` from the existing `ActorRole` / `ToolId` / `Source` fields, and `validity_gate.validity_components()` folds that weight into the composite `V`. No per-actor learned or anomaly scoring (determinism wedge). `trust_scores.apply_trust_scores` keeps the `actor_trust` field as a thin façade over that one component. Opt-in via `recall.validity_gate.provenance_class.enabled`; flag-off recall ordering is byte-identical. 48 tests.

### Group E — Compliance (5 items — 4 implemented, 1 partial)

The redaction and export acceptance below shipped in 5.0.3. Independent
witnessing and the broader transport/backend acceptance remain separate work.

- [x] **Pluggable redaction layer** — the configured in-tree detector chain and explicit `module:DetectorClass` extension run on the governed write door and the `compliance scan`, `redact`, `screen`, and export CLI doors. Raising or malformed detectors fail closed as the generic `compliance_detector_failed` refusal before persistence or output replacement; valid plugins redact and record detector provenance. The eight built-in detectors remain default and deterministic; external Python is operator-selected and is not sandboxed or independently proven deterministic. The original 2026-09-01 false shipped tick (“zero consumers”) is retained in this corrected entry; this acceptance is source-bound to `tests/test_compliance_redaction.py`, `tests/test_cli_detector_refusal.py`, and the 2026-09-14 focused receipt. RE3 signing and independent observation are separate requirements.
- [x] **Compliance export pipeline** — `mm export --policy {full|redacted|metadata-only} --since --format --out` and the direct `compliance.export.build_bundle(...)` API require the opt-in `v4.compliance_export` flag, operate on admitted records, report withheld/undated exclusions, and emit deterministic `content_sha256`. The CLI matrix covers all three policies, both formats, and with/without `--since`; `redacted` removes detector findings and `metadata-only` retains provenance fields plus a digest of omitted content. This digest is content integrity evidence, not a signature or independent observation authority. The original 2026-09-01 false shipped tick (“no export verb/policy”) is retained in this corrected entry; RE3 signing/independent observation remains open.
- [~] **Provenance-rich blocks** — required-write enforcement is implemented in
  `2f2f351c` (2026-09-14). Admission binds caller-supplied provenance to the actual
  stored block; missing fields and substituted receipt fields are refused.
  Capture preserves those fields, and a refused multi-operation apply restores
  prior writes and returns a structured failure. The named controls are
  `test_governance_provenance_gate.py` and `test_e3_apply_provenance_refusal.py`.
  Complete transport/backend acceptance remains open; these controls do not
  authenticate arbitrary caller identity claims. Legacy reads retain their
  original attribution without invented fields.
- [x] **Time-bounded and event-bounded recall** — **shipped** (`since` / `until` / `event_id` on `recall(...)`, applied in `_apply_post_filters`)
- [x] **Vocabulary-bound fields** — **shipped** (`v4/vocabulary.py`, enforced by `v4/block_metadata.validate_block` on the `propose_update` door; opt-in behind both `v4.block_metadata` and `v4.vocabulary`)

### Group G — Ecosystem (9 items, mostly SDK fan-out)

- *(tracked below — see “JavaScript / TypeScript SDK” in the status section; listed twice, counted once)*
- [~] **Client SDKs stay in-tree, unpublished** — `sdk/js/` is the private
      package `@star-ga/mind-mem-client` (`"private": true` in
      `sdk/js/package.json`). `sdk/go` is a Go module (`sdk/go/go.mod`, major
      suffix v5). `sdk/release/README.md` records that the npm package and a
      tagged Go SDK release remain pending: the 2026-09-15 check found no npm
      package and no tagged Go versions. Go `@latest` may resolve to a source
      pseudo-version, which is source retrieval, not a tagged SDK release.
      The product direction is pure MIND with one binary per platform; the
      generated specs in `sdk/spec/` stay the public contract. Not a deletion.
- *(tracked below — see “OpenAPI + AsyncAPI specs” in the status section; listed twice, counted once)*
- [ ] **Migration importers** — `mm import --from {chroma|mem0|letta} <dump.json>` **ships** (file-based subset: `src/mind_mem/importers/`, `IMP-` blocks in `memory/IMPORTED.md`, `imported:<system>` provenance, idempotent re-import). Qdrant now has an explicit bounded, read-only endpoint/collection scroll adapter that still lands quarantined; Pinecone and Weaviate remain deferred. The broader migration item stays open for those systems and complete endpoint acceptance.
- [x] **Model-call token metering** — per-day token counter plus optional daily cap behind `mm usage`.

### Group RA — Retrieval accountability (proposed 2026-08-28; **revised after audit**, 5 items)

Full description: **[`docs/ROADMAP-RETRIEVAL-ACCOUNTABILITY.md`](docs/ROADMAP-RETRIEVAL-ACCOUNTABILITY.md)**
(partly superseded — read the banner).
Audit: **[`docs/audit/GROUP-R-AUDIT-2026-08-28.md`](docs/audit/GROUP-R-AUDIT-2026-08-28.md)** — verdict **FAIL** on the original spec.

Renamed from "Group R" to **Group RA**: `## Group R — edge evidence` already
exists further down this file.

The original framing (*rent a fact has to keep earning*) is *wrong for a governed
store* and the repo already says so: `cognitive_forget.py:96-100` refuses to forget
a high-importance rarely-read block because "it's often still load-bearing (e.g. an
ADR)", and `memory_tiers.py:113-121` gives only WORKING a TTL. **Decay must act on
attention, never on existence.** Silence-is-deletion is hostile to constitutional
constraints, security rulings, and contradiction records.

Load-bearing audit finding: **the tier ladder is not connected to recall on any
path** — `block_tier_meta` has no writer outside tests, and four different SQLite
files are in play. The original R.1 would have been a no-op.

- [x] **RA.0 — one tier axis** *(shipped; re-scoped from "wire the ladder onto one DB")* — the item asked for the four tier stores to be consolidated so a boost could be wired end-to-end. Wiring a boost is the wrong first move: a tier that moves a recall score is an unreviewed state transition, which RA.1's decision forbids. What shipped instead is the collapse the dashboard item (RA.5) actually needs — `memory_tiers.MemoryTier` survives as the ONE lifecycle ladder (the only one reachable from `mcp.server` / `mm_cli`, via `compaction.run_promotion_cycle`), and `tiered_memory.py`, `tier_recall.py` and `v4/tier_memory.py` are **deleted**, not abstracted over, together with the consumers whose only data source was the deleted `block_recall_tier` (`v4/eviction.py`, `v4/consolidation_worker.py`, `kernels.recent_first_kernel`). `retrieval.tier_boost` / `tier_boost_weights` went with them — the boost never reached a ranking. Ratcheted by `tests/test_tier_axis_collapse.py` over frozen sets, so a fourth ladder fails the build. Note `IngestTier` is NOT a fourth: it is provenance (which door a write came through), and nothing is promoted along it. **Still open:** the DB consolidation itself — `block_meta` is read from two directories, and `intelligence/tiers.db` is separate from `.sqlite_index/index.db`.
- [~] **RA.1 — served-set ledger** *(replaces old R.1; the ledger has shipped, the counters have not)* — `src/mind_mem/served_ledger.py`. Content-derived `run_id = sha256("MM_RUN_v1\0" ‖ query_hash ‖ served_digest ‖ pipeline_hash)`, no clock and no randomness, reusing `recall_digests.served_set_digest` rather than minting a second encoding. Versioned append-only rows retain `seq`, `prev_row_hash`, `run_id`, `query_hash`, `served_digest`, `ids`, `pipeline_hash`, `index_anchor` and `scoring_instant`; V2 adds `serve_kind` and `context_digest`, and the reader still accepts the exact V1 shape. The row hash is derived, never stored, and a head sidecar seals the last row. Corpus recall is recorded after retrieval returns; local anticipation uses its separate attachment path, and **default ON since 5.0.2** (`served_ledger.enabled`; it shipped OFF, and an opt-in proof is a property of a configuration rather than of the product — exactly one value, a literal `false`, opts out). **Two amendments to the wording above this line:** `run_id` is keyed on the ORDERED digest (an unordered set puts two answers under one key, which append-only cannot be consistent with), and it excludes BOTH the scoring instant and the index anchor — it names THE ANSWER, stably across days, so a repeated `run_id` is legitimate and `seq` is the unique key. **Decision, and it overrides this bullet:** `served`/`credited` do NOT buy tiers. `credited` writes `confirmations` only through a proposal, or the promotion is a `plan_consolidation` output that `approve_apply` executes — never a direct write, never automatic. Absence of credit must never demote. Enforced structurally: nothing on the scoring path may import the ledger — in any of the six spellings, at either laziness level, and not through `importlib` either — and the ledger may not name the ladder (`tests/test_recall_attestation_v2.py` T12, `tests/test_served_ledger.py`). The rail's walker is itself under test: a meta-test feeds it source that DOES reach the ledger, in each form, and requires it to say so. The row chain seals every field derived from the schema rather than a hand-written list, so a field added without sealing it fails in the same commit that adds it. **Explicit outcome join implemented:** `report_outcome(run_id=…)` validates the current workspace's served chain under its append lock, checks block membership, and records a versioned run-bound outcome identity; repeat reports are idempotent while different run IDs remain distinct. The existing `query_id` column stays readable for historical records. Public dispatch, invalid/foreign/tampered binding and two-run controls cover the join; mutations removing chain, membership or identity binding turn those controls red. **Partial:** anticipation-cache serves do not produce a fresh `RECALL_ATTEST`; they read a local bundle rather than the corpus. They now use a separate V2 local-serving receipt, bound to the captured request context and recorded through the served-ledger attachment seam when evidence is available. The receipt identifies local serving and does not claim a corpus read or outcome credit. Full RA.1 coverage of every serving surface remains open until the anticipation receipt has its complete independent acceptance evidence; do not fabricate a recall attestation. *(`block_serve_counts` surviving the 30-day prune is CLOSED — `accountability_views.ServeCountView` derives from the append-only served ledger rather than the pruned `retrieval_log`. Verified 2026-09-06.)*
  **Kernel CLI follow-up (2026-09-14):** `mm recall --kernel default` now captures policy and scoring time before execution and attaches the existing served-ledger contract to the final ordered IDs. Only a clean built-in lexical run is recordable through this adapter. Vector/custom/unknown and non-default kernels return explicit unproven evidence; backend failure preserves the answer and its degradation reason without recording a clean receipt. Kernel metadata and scores are outside the ordered-ID commitment. Other serving surfaces still require inventory and acceptance; this is not full RA.1 closure.
  **Response projections shipped in 5.0.3:** Chat and persona
  carry the ranked recall receipt without claiming that generated prose or
  annotations are sealed. The opt-in CLI `--receipt-envelope` for recall,
  context packing and injection preserves that receipt and separately describes
  included/dropped IDs; it rejects combination with the existing kernel payload.
  The indexed recall resource now uses the public serving/admission path and
  records its final IDs. Other resource and direct-read classifications remain
  under review, so this does not close the full RA.1 inventory.
- [x] **RA.2 — precision + waste ledger** — derived views, never stored scores: precision = credited/served per intent type, waste = `served = 0` over the corpus. Not blocked on tombstones. Measure our own corpus; never quote external figures. **SHIPPED** — `accountability_views.py`, reachable as `mm accountability` and rendered by the dashboard. Ticked 2026-09-06 after verifying the module and the CLI verb.
- [x] **RA.3 — lifecycle deaths in the evidence chain** *(replaces the tombstone table)* — add `DEMOTE`/`ARCHIVE`/`FORGET` to `EvidenceAction` (`evidence_objects.py:68-77`) and `archive_block`/`forget_block` to `audit_chain.VALID_OPERATIONS`. A mutable side table would contradict tamper-evidence. **Blocked on** a governed *apply* path for consolidation plans — only `plan_consolidation` (dry-run) exists today. **CONFIRMED OPEN 2026-09-06** — `EvidenceAction` still has exactly its seven original members and `VALID_OPERATIONS` its three ops; DEMOTE/ARCHIVE/FORGET appear nowhere in `src/`. Verified by absence, not assumed. **SHIPPED 2026-09-06 — but NOT the way this line asks.** The text says to add `DEMOTE`/`ARCHIVE`/`FORGET` to `EvidenceAction`; doing that breaks forward compatibility and the tree locks against it (`tests/test_admission_seam.py::test_governing_delete_added_no_evidence_action_member`): `EvidenceObject.from_dict` does a strict enum lookup, so a member invented here makes a 5.0.1 reader fail to load a chain 5.0.2 wrote. Governing DELETE hit the same wall and answered it by reusing `ROLLBACK` with the distinction in additive metadata, and `lifecycle_evidence.py` follows that precedent: all three verbs write `ROLLBACK` and carry the verb in `metadata["lifecycle_verb"]`. Wired at `memory_tiers.TierManager.demote`/`_evict` and `compaction.archive_completed_blocks`, opt-in, with a sidecar row in the audit chain. Both chains still verify.
- [x] **RA.4 — retention class + entity equivalence + rationale everywhere** — **Published in 5.0.3 within the scope below.** Retention is a pure classification of existing fields (PROTECTED / GOVERNED / EPHEMERAL), and accountability views exclude protected blocks from waste. Governed entity merging uses reversible `SAME_AS` edges and an opt-in deterministic union view; it preserves source entities, aliases, observations and edges instead of rewriting them. Four MCP tools stage, list, approve and reverse merge proposals; approval/reversal require admin admission. Approval refuses forged endpoint identities, cycles and inconsistent applied state; reversal rechecks current state inside the write transaction. Both supported `propose_update` types (task and decision) require at least eight non-whitespace rationale characters. The rationale is preserved and follows configured content screening. Retention, graph, authenticated MCP and REST proposal controls cover the three legs. See [the entity-equivalence contract](docs/design/ra4-entity-equivalence.md). This item does not claim automatic entity resolution, an entity-merge REST API or immutable rationale history.
- [x] **RA.5 — dashboard** — unblocked by RA.0: there is now one lifecycle tier axis (`memory_tiers.MemoryTier`) to render, not three. **SHIPPED** — `accountability_dashboard.py` (605 lines), `mm dashboard`, renders live. Ticked 2026-09-06.

> Determinism constraint for all of Group RA: take an injected `now`, following
> `cognitive_forget.py`.
>
> **Correction (this note was itself a false green).** It previously read:
> *"`date_score` is already UTC-normalised and injectable — the real naive-clock
> wart is `compaction.py:53,150,180,226`."* The first half was true and useless;
> the second half pointed at a maintenance module that is not on the recall path
> at all, and in doing so it retired the determinism question while three live
> clock reads sat on the scored path:
>
> - `date_score` was injectable **but never injected** — `_recall_core.py` called
>   it bare, as did the FTS5 and vector legs, so every ranking silently scored
>   against "now".
> - `CalibrationManager._cutoff_date` was likewise injectable and likewise never
>   injected, multiplying a rolling 30-day window into the score.
> - `_recall_temporal.resolve_time_reference` fell back to `date.today()` —
>   **naive local time** — behind the temporal *hard filter*. That one dropped
>   blocks, so two hosts either side of local midnight served different sets from
>   an identical corpus. It was never named here.
>
> And the recall attestation asserted determinism it could not deliver: its
> preimage bound a `result_count`, so two runs that ranked differently produced
> one identical hash.
>
> **Now true.** `recall(..., scoring_instant=<UTC date>)` resolves one instant at
> the boundary (`mind_mem.scoring_instant`) and threads it through every recency
> term — recency ramp, calibration window, temporal filter, half-life decay, and
> the validity gate's calibration read. The deterministic core (BM25F + vector +
> RRF + validity gate + guardrails) completes with every scoring clock raising.
> The resolved instant is bound into the attestation preimage, so a reordered run
> now hashes differently and any attested run replays by passing its date back.
> The claim is **deterministic given (corpus, config, scoring_instant)** — not
> "deterministic" unqualified.
>
> **Source correction, 2026-09-14:** the cardinality-only limitation described
> here is historical. `recall_attestation.py` now binds the ordered results
> digest and derives `run_id` through `recall_digests.py`, the same canonical
> owner used by RA.1. Group RE must preserve this encoding rather than invent
> another served-result hash. Identity of admitted inputs remains a prerequisite
> for replay; this is not a claim about arbitrary external providers.

> Explicitly **not** building: outcome-weighted online reranking; any auto-written
> constraints file without HITL (`guardrails.py:43-50` provenance refusal exists
> because a ranker-bypass primitive is an injection vector); LLM-judged salience at
> ingest; a fourth tier system.

### Group RE — Portable retrieval evidence

**Draft specification, 2026-09-14:** [retrieval receipt contract](docs/specs/retrieval-receipt-contract.md).
The core use is portable audit/debugging evidence over the existing RA.1 ledger.
This adds no second serving ledger and does not tick RA.1 or any migration item.
Prioritize existing release and retrieval-correctness work first.

- [~] **RE.1 — freeze the receipt contract** — the local served-ledger profile now has a bounded wire schema and a complete mixed V1/V2 golden receipt, preserving existing digests. Portable occurrence identity, restart/move/clone/recovery continuity, issuer trust and the complete serving-path inventory remain open. Local consistency does not establish those properties. See `docs/specs/retrieval-receipt-local-v1.json` and `retrieval-receipt-canonical-vectors.json`.
- [~] **RE.2 — local receipt export and verification** — `mm receipt export --out PATH` and `mm receipt verify --input PATH` now capture and verify the existing served ledger through its append lock. The adapter rejects malformed manifests, duplicate keys, broken chains, over-limit inputs, symlinks/nonregular files and output replacement; a separately retained manifest digest can be checked. Actual CLI and offline golden-vector controls pass, including an authentic operator-ledger export. The profile reports `scope=local`, unknown issuer/anchor trust and unavailable portable identity. Full RE-A1 through RE-A8 acceptance still requires the remaining occurrence-continuity and disclosure profiles; this local adapter adds no runtime dependency or ranking authority.
- [ ] **RE.3 — independent evidence contract with a MIND adapter** — implement the adopted architectural split: an independent evidence-contract product owns a substrate-neutral evidence contract; its MIND adapter maps canonical MIND events/artifact context into it; the policy project owns admissibility and may require evidence under explicit policy. Acceptance: a non-MIND producer and external verifier interoperate; mapping mutations, forged identity, producer-controlled witness keys/history and unauthorized disclosure cannot pass independent-evidence claims. Distinguish received self-reports from independently observed execution. Local audit remains useful at its own scope.
- [~] **RE.4 — measured operator pilot** — a [scoped authentic-history pilot](docs/benchmarks/local-receipt-pilot-20260914.md) now documents the installed V1 reader versus mixed V1/V2 history diagnosis and publishes source-bound timing, CPU, memory, storage and concurrent-export measurements with predeclared budgets. All local pilot budgets passed. **Remaining:** the receipt contract’s full ordinary-recall/recording comparison, controlled per-mode and live-append matrix, cold storage, longer histories and physical write amplification. No external performance claim without matched baselines.
- [ ] **RE.5 — canonical 512 lineage consumer** — required for canonical-lineage claims, independent of commercial demand. Consume the policy project producer's versioned commitment that binds the immutable canonical root to decomposition, registry and implementation; preserve the distinct MIND language-spec identity. Bind and verify both root and implementation in actual verdict/event evidence. Acceptance: RE-A10 changed/missing-field and legacy-profile controls pass; no silent rehashing or metadata-only closure. Depends on the producer contract and implementation.
- [ ] **Transaction record through the governed door** — the transaction record is written through the governed door, recalled by a fresh session, and its receipt verifies with `mm receipt verify`. Done when that check reports `VERIFIED` for the record.

For contracted retrieval, parties or delegated agents agree upstream. A bounded
agreement arrives with the request; 512 enforces its constraints before retrieval
and does not negotiate or invent terms. MIND-Mem serves only an admitted request,
the evidence-contract product records the event, and downstream systems aggregate and settle. Refusal stops
the contracted retrieval; witnessing does not grant execution authority.

**Architectural split adopted, 2026-09-14:** an independent evidence-contract product owns an environment-independent
protocol; its MIND adapter maps MIND events into it. Reuse existing evidence envelopes,
preserve producer commitments, and demonstrate a non-MIND producer before
claiming platform independence. Standalone commercial deployment is supported by
the architecture; launch and operating terms remain separate delivery decisions.
Protocol separation alone does not establish independent observation or
key/history custody. RE.3 owns this contract, not a second serving ledger.

**Conditional commercial branch — discovery, not committed release scope:**

| Extension | Activation and acceptance |
| --- | --- |
| Demand validation | A willing provider and consumer agree on a metered service, evidence requirements and delegated authority; compare against a simpler usage log or invoice. Defer if there is no material unmet need. |
| Billable-unit adapter | Only after that demand gate: bind accepted terms, exact occurrence set, retry/deduplication policy, calculation version, units, rounding, corrections and totals. RE-A9 and independent arithmetic vectors must pass. |
| Settlement adapter | Only after an authorized arrangement is selected: distinguish pending, failed and confirmed outcomes, reconcile retries and preserve voluntary spending limits. No payment network or funded deployment is selected. |

Receipts measure and record; downstream agreed bundling may form a billable unit.
A receipt does not force payment. These commercial extensions are not release,
Pure-MIND migration or model-training prerequisites, and are not included as
committed delivery checkboxes. Payment cannot buy retrieval rank or automatic trust.

### Group H — Evolving memory graph (2026-05-29)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Evolving-memory-graph designs model
memory as a heterogeneous graph whose *topology* evolves in three
stages (link-on-write → feedback-driven refinement → long-term
consolidation), gated by a single maturity metric. The mechanism maps almost 1:1 onto our
existing `propose_update → approve → consolidate` governance flow; we
already have the adjacent primitives (`scan` ≈ interference pruning,
`memory_evolution`, contradiction edges). These items formalize them.

**Wedge guardrail (load-bearing):** mutating topology
*autonomously* from feedback (non-deterministic learned rewiring)
conflicts with the mind-mem auditable-provenance / bit-identity
wedge. Every evolution step here MUST route through the existing HITL
`propose_update`/approval gate — the source-of-truth graph never
self-modifies. The connectivity model is in scope, the autonomy is not.

- [x] **Typed edge layer over the block store** (shipped v4.4.0) — first-class
      `supports / contradicts / refines / supersedes / derived-from`
      edges; relationship-aware recall instead of flat fusion. Cheapest
      high-leverage add; subsumes the existing contradiction-edge work.
- [x] **Granularity / abstraction alignment** *(SHIPPED — `granularity_align.py`, `merge_blocks`, registered WIRED in `v4/flag_registry.py:215`; ticked 2026-09-06)* — a named merge operation
      for the known duplicate-memory pain (cf.
      `docs/block-type-taxonomy-roadmap.md`).
- [x] **Maturity metric as consolidation gate** — governance signal for
  - Residual: the original line also said "surfaced in `scan`". `intel_scan.py` reports no maturity, so the scan surface is still missing.
      what graduates ephemeral → consolidated; surfaced in `scan`.
- [x] **Iterative re-compression ("sleep") — fixed-point cluster rewrite**
      — `recompaction.py` + `compressors.py` + `bench/recompaction_bench.py`
      (landed 2026-07-10; `mind_mem.recompaction`, 43 tests across
      `test_recompaction.py` + `test_compressors.py`). Motivation: a *single* compression pass over context is lossy, and
      **re-reading one's own summary and re-compressing** is expected to recover what the first
      pass missed (a mechanism to measure on our own corpus, not a number to repeat). The distinct piece vs the existing
      mark→merge→archive sleep cycle (Groups above): this takes a
      `find_similar` **cluster** of related blocks and re-compresses it against
      full sibling context, **looping until the rewrite is byte-identical to its
      input** (a fixed point), then emits the settled text as a `propose_update`
      proposal. Two load-bearing wedge guardrails, both already enforced +
      tested: (1) **fixed point, not fixed count** — the loop stops on
      byte-identity or raises `NonConvergenceError` at the bound, never a silent
      truncation (same discipline as the mic@1 self-host fixed-point gate); a
      "4 sleep loops" hyperparameter would hide non-convergence. (2) **injected
      compressor** — the model call is a `Callable`, so the loop / convergence /
      order-independent cluster digest / retention floor are proven with **zero
      API calls** in CI. Never mutates source of truth; every rewrite carries
      `source_ids` + `input_digest` for HITL provenance. **Follow-ups:**
      - [x] wire a real LLM compressor behind the `Compressor` type —
        `compressors.py` ships `EchoCompressor` (control, returns input verbatim)
        and `OllamaCompressor` (local ollama, `temperature=0` + fixed seed =
        deterministic, so a fixed point is legitimately reachable).
      - [x] a **fact-retention benchmark** — `mind_mem.bench.recompaction_bench`
        (`--model <echo|ollama-tag> --clusters N --db <path>`) prints a
        machine-greppable `recompaction_score: <float>` where score =
        `fact_retention * convergence_rate` over deterministic kNN clusters; an
        internal evaluation harness (a 4-stage
        gated evaluator: lint/type → test suites → echo-control-must-be-1.0 →
        measure) drives it against the real ~1469-block corpus to optimize the
        loop + compressor prompt.
      - [x] a bounded, opt-in `mm recompact` / dream-cycle pass 6 that clusters
        via `find_similar` and routes results through `propose_update` (commit
        `942732ba`, 2026-09-14).
        Source block/file identities are revalidated after compression and before
        staging; malformed, duplicate, stale, forged, oversized, and unsafe text
        is refused. The result remains a review-only proposal with
        `semantic_verification: not_established`; no automatic scheduler or apply
        path is enabled, and the before/after recall benchmark remains open.
      - [ ] a **before/after recall benchmark on our own corpus** (gate on the
        LoCoMo item below) — the retention bench measures fact preservation, not
        end-to-end recall; do not assume an accuracy gain on faith,
        measure recall on the governed corpus.
      - [ ] **`mind-mem:4b` retrain decision.** Empirical finding (live bench run
        2026-07-10): 4B **converges** — reaches a fixed point in ~2 passes and
        changes text (not a no-op) — but is **lossy**: it over-compresses and
        trips the retention floor on a meaningful fraction of clusters, so the
        safety gate rejects those rewrites. This is the "converges but degrades →
        case for a narrow retrain" outcome. Retrain target, if pursued: given N
        related blocks, emit one block such that (1) re-feeding its own output
        reproduces it (fixed point) **and** (2) recall over the merged block
        answers every question the source blocks answered. Decide use-as-is vs
        narrow retrain once the recall benchmark above lands.
      **Warning (load-bearing):** do NOT port this as-is to a downstream
      append-only, provenance-chained vault — such a vault forbids
      in-place rewrite; a correct port appends a superseding block with a
      back-pointer, i.e. a materialized view, not "sleep".
- [x] **LoCoMo recall benchmark** (harness shipped v4.4.0; full-corpus run measured on an idle machine) — adopt as a standing mind-mem eval so
      recall quality is a number, not a vibe. **Do first** (cheapest,
      gives a baseline for everything else here).

#### H.1 — Graph *integration* (not a new graph) — 2026-07-05

Grounding pass (2026-07-05): a source read confirmed mind-mem already
ships **three** graph subsystems, not zero — so the remaining work is
*integration*, not designing a relation layer. Live graph today: **52
entities / 103 edges** over predicates `authored_by / depends_on /
part_of / related_to` (`graph_stats`, schema v1.0). The three:
`knowledge_graph.py` (typed `entities/aliases/edges` triple store with a
`Predicate` enum + per-edge provenance/confidence/temporal-validity —
*more* rigor than the generic MCP entity/relation/observation memory
pattern), `graph_recall.py` (implicit xref graph auto-built free from
canonical-ID mentions, BFS ≤3 hops, auto-fires on multi-hop queries),
and `causal_graph.py` (directed `depends_on/supersedes/informs` +
staleness propagation).

The gap, confirmed by grep not guessed: `graph_add_edge` /
`KnowledgeGraph(...)` are constructed **only** in the MCP wrapper,
`agent_bridge.py:281`, and `mcp/tools/core.py:62` — **never inside the
`propose_update`/`approve_apply` write path**. The rich typed graph is
populate-on-demand; nothing extracts entities/relations when a block is
written. (Based on recent research (verify claims, revision and artifact rights before reproduction). The entity/relation/observation pattern's one real modeling idea
is adopted below, no code.)

- [ ] **Auto-extract edges on the write path (HITL-gated)** — wire
      lightweight entity/relation extraction (generalize the
      `block_parser.py:60-64` `_ENTITY_ID_RE` beyond canonical IDs to
      named entities) into `propose_update`, so writing a block *proposes*
      typed KG edges. **Extracted edges land as proposals, never
      auto-committed** — same approval gate as blocks, honoring the Group
      H wedge guardrail (source-of-truth graph never self-modifies).
      Closes the populate-on-demand gap; the single highest-leverage item.
- [x] **First-class entity `observations` field** (shipped v4.4.0, flag-gated) — the one real modeling
      gap vs. the generic pattern: mind-mem entities are bare canonicalized
      strings (`EntityRegistry.resolve`, `knowledge_graph.py:190-212`) with
      no accreted per-entity facts. Add `entities.observations` (small
      `ALTER TABLE … ADD COLUMN observations TEXT NOT NULL DEFAULT '[]'`),
      feature-flag-gated, so entity-centric multi-hop questions that never
      mention a block ID have somewhere to aggregate. Composes with the
      v4 `BlockKind.ENTITY`/`CONCEPT` work (`v4/block_kinds.py`).
- [x] **Fuse `KnowledgeGraph.neighbors()` into `recall()`** — today the
  - Residual: default OFF via `retrieval.kg_fusion.enabled`, and that key is in neither `mind-mem.example.json` nor `docs/configuration.md` — undiscoverable to an operator.
      typed triple store is reachable only via `graph_query`, separate from
      `recall()`; only the *free* xref graph feeds `graph_expand()`. Blend
      typed-predicate neighbor hits into the RRF-scored result set so a
      single `recall()` benefits from typed hops, deterministically and
      logged (no learned re-ranker).
- [x] **Repro-package machinery + verifier** (shipped 2026-09-05) — one command
      per benchmark writes a package that pins dataset identity *and* a content
      hash, the repo commit, the effective config + its sha256, every seed, the
      adapter, the embedder (name/dims/device, read from the backend that ran,
      not from a label), k, and the exclusion rule with counts; RAW per-unit
      NDJSON sufficient to recompute every headline metric; the metrics computed
      *from* those rows; and the environment facts (hardware, OS, python, wall
      clock, killed/crashed count, latency percentiles).
      `benchmarks/repro_verify.py` (`make repro-verify`) recomputes every
      committed number from its committed raw rows and exits non-zero when one
      does not follow — re-deriving each unit's verdict from its retrieved
      results rather than reading the row's own summary field.
      `tests/test_repro_package.py` proves the verifier FAILS on a tampered raw
      row, metric, manifest counter and scorecard cell; a verifier that cannot
      fail is not evidence. Covers NIAH (`benchmarks/repro_niah.py`, now
      subprocess-isolated per case) and the LongMemEval scorecard/NDJSON pairs.
      Observation, not a new claim: all six committed LongMemEval scorecards
      recompute exactly from their own rows.
- [ ] **Publish artifact-backed headline numbers** — the machinery above is
      landed. (a) A 250-cell NIAH package is committed at
      `benchmarks/repro/niah/`. `manifest.json` records `headline.as_text`
      `250/250` and `headline_claim` true; `raw.ndjson` has 250 rows and
      `metrics.json` records the same 250/250. The manifest pins
      `repo_commit` `acb5a8ba6574b70ce92f8b5c344f5ec6c928db95`, which is
      not this source version. This tree did not re-run the verifier.
      (b) a LoCoMo repro package — **not covered**: LoCoMo scores through an
      external judge LLM, so it needs a judge-response artifact and a
      judge-pinning story of its own before its rows can be recomputed offline;
      (c) an independent third-party rerun reporting the same
      `metrics.determinism.decision_fingerprint`. Publishing any of these is a
      separate gated decision, not a side effect of running the harness.

### Group I — Feedback-quality recall scoring (2026-06-20)

Agent success is expected to scale not with raw compute (tokens, tool calls) but with
**how efficiently a budget is converted into durable, task-sufficient
feedback**. The coordinate used here credits a piece of feedback only
when it is **informative ∧ valid ∧ non-redundant ∧ retained for
subsequent decisions**, and the best predictor *normalizes that quantity
by task demand*. Any separation between this coordinate and raw token or
tool-call counts is a hypothesis to measure on our own traces, not a result of ours.

**Why this fits mind-mem.** mind-mem *is* the retention leg of that
formula — "feedback retained for subsequent decisions" is a one-line
argument for why a governed memory store exists. We already implement
two of the four criteria: **non-redundant** (RRF dedup in
`hybrid_recall` / `union_recall`) and **retained** (the governed block
store + lineage). We do **not** explicitly score **informative** (does
this block reduce uncertainty for the *current* decision?) or **valid**
(is it still true / not contradicted / not stale?). Closing that gap
turns recall from "we returned 8 blocks at score X" into "we returned
*enough durable, valid, non-redundant, on-task* context for this task
class" — a defensible, scaling-law-grounded product metric.

**Wedge guardrail (load-bearing):** the per-hit credit must be a
*deterministic, inspectable* function of existing block fields
(contradiction edges, staleness flags, lineage, dedup membership,
query-overlap) — **not** a learned black-box re-ranker. The score is
evidence, computed the same way on every substrate, auditable in the
retrieval log. No autonomous reweighting; if a credit weight changes it
ships as a versioned config, like any other governed change.

- [x] **Per-hit feedback-quality credit in `retrieval_diagnostics`** — shipped v4.7.0 (`retrieval_graph.feedback_quality_credit`, Stage 3.1, flag-gated; `valid` reuses the v4.6.0 validity gate via the shared `validity_components()` helper). —
      extend `retrieval_graph.retrieval_diagnostics` to emit, per
      returned block, a four-component credit
      `{informative, valid, non_redundant, retained}` instead of only a
      relevance/confidence histogram. `valid` ← contradiction-edge +
      staleness lookup (already in the store); `non_redundant` ← RRF
      dedup membership (already computed); `retained` ← governance state;
      `informative` ← marginal-uncertainty-reduction proxy (top-score
      delta vs. the already-packed set). **Do first** — cheapest, and it
      makes the rest measurable.
- [x] **Recall-sufficiency score (EFC ÷ task-demand analog)** — shipped v4.8.0 (`retrieval_graph.recall_sufficiency`, Stage 3.2; product-mass ÷ `INTENT_DEMAND`, surfaced in `retrieval_diagnostics` + `pack_recall_budget`). Originally: a single
      normalized "did this recall deliver enough on-task durable context
      for this query class" number, surfaced in `retrieval_diagnostics`
      and `pack_recall_budget`. The novel product metric; report it
      instead of (or beside) raw block counts.
- [x] **Validity gate wired into fusion** — shipped in **v4.6.0** as
      `validity_gate.py` (recall Stage 2.65, flag-gated
      `recall.validity_gate.enabled`, default off). Four deterministic criteria
      (corroboration / status / contradiction / staleness) → composite `V`;
      below threshold the hit is *demoted, never dropped*. Routes through the
      existing contradiction-log + `list_staleness_scores` primitives; no
      clock/rand on the scored preimage; annotates `hit["validity"]` for
      `retrieval_diagnostics`. Specified and regression-gated
      (`tests/test_validity_gate.py`).
- [x] **Feedback-quality → downstream-success bench** — shipped v4.9.1 (`benchmarks/feedback_success_bench.py`; 48 deterministic episodes, starved 0.00 → sufficient 1.00 at matched budget). **Completes Group I.** Originally: add a standing
      eval that predicts agent task-failure from recall feedback-quality
      coordinates (the headline method), proving mind-mem *improves
      agent success*, not just retrieval scores. Pairs with the LoCoMo /
      reproducible-benchmark items in Group H; the matched-budget
      framing is the pitch slide.

> Based on recent research (verify claims, revision and artifact rights before reproduction).

### Group J — Client-side anticipation cache + tool-output offload (2026-07-03)

Two client-side
patterns were the gap here, both aimed at the same goal — **keep bytes out of the
round-trip / out of the context window**. (1) An *anticipation cache*: a
local TTL-scoped bundle store fronted by a cheap BM25 lookup, so likely-
relevant context is served locally at sub-round-trip latency instead of
re-fetched from the store. (2) A *novel-term gate*: a dependency-free
confidence heuristic that suppresses a local-cache hit when the query's
novel-term ratio exceeds a threshold (the local corpus can't answer it →
fall through to the source), with a corpus-size floor so the ratio isn't
dominated by stopwords on a cold cache.

**Why this fits mind-mem.** mind-mem already has the *hard* half — the
governed store, the federation transport (a self-hosted Postgres+Redis node), and
the idle machinery (`prefetch` / `speculative_prefetch`, the learned
co-retrieval graph). What we lack is the *consumer* pattern that turns
those idle tools into an actual local hot-path cache, plus the cheap
local-vs-source decision gate. The offload idea generalizes further:
tool/command output (a 50k-line `cargo test` / `pytest` dump) is the
single biggest context sink for coding agents and has no home in the
block store today.

**Wedge guardrail (load-bearing):** the novel-term gate and the offload
summarizer must be **deterministic, LLM-free** functions of existing
signals — a pattern-extraction summary (same input → same summary
bytes), a stem-ratio gate computed the same way on every substrate,
inspectable in the retrieval/offload log. Cache eviction and gate
thresholds ship as versioned config, not autonomous reweighting. Fail
safe: the offload summarizer must never silently drop a failure line;
dropped-line counts are logged.

- [x] **Anticipation-cache consumer** *(SHIPPED — `prefetch.py`, imported by `mcp/tools/recall.py` and `_recall_core.py`; ticked 2026-09-06)* — wire the existing idle
      `prefetch` / `speculative_prefetch` tools into a local TTL bundle
      cache fronted by BM25, so a recall checks the local bundle before a
      round-trip. Reuses the co-retrieval graph as the "what to prefetch"
      signal; **feed the loop that's currently starving** (`signal_stats`
      = 0, prefetch observations = 0 today). Redis is the push
      transport — do **not** add a second one.
- [x] **Novel-term gate** (`mind_mem.novel_term_gate`) — shipped as a pure
      function of `(query, cached-context)`: suppress a local-cache hit
      when the query's novel-stem ratio *exceeds* a configured threshold
      (default 0.45) once the cached corpus holds ≥N distinct stems
      (default 200). Below that floor, and for a query with no usable
      stems, it falls through to the store — a cold cache and an
      unjudgeable query both resolve in the safe direction. Judges
      novelty through the recall tokenizer/stemmer, so it reasons in the
      same vocabulary the cache is indexed under, and NFC-normalises
      first so an encoding variant never reads as a novel term. No
      clock, no randomness, no I/O, stdlib only; thresholds arrive as a
      validated frozen config, so the verdict is reproducible from the
      log. The cheap local-vs-source confidence signal the prefetch
      layer lacks, shipped **first** as specified. `prefetch.py` imports
      `evaluate_stems` from `novel_term_gate` and calls it on the serve
      decision (`tests/test_novel_term_gate.py`).
- [x] **Tool-output offload store** (v4.2.0, `mind_mem.tool_output`) — a new
      Postgres-backed block kind + `store_and_summarize(text, source,
      exit_code)` path returning `{handle, summary, line_count}` only,
      with `recall_output(handle)` for on-demand full text. Deterministic
      pattern-extraction summary (failures + head/tail + pass/fail
      tallies); a dependency-free `mm-run -- <cmd>` wrapper streams a live
      tail to the user and emits only the summary+handle to the agent.
      Closes the biggest single context sink for the `mind` repo
      (247 test binaries). **The real build** of the three.
- [x] **One-command federation connect (`mind-mem connect`)** — the only **SHIPPED 2026-09-02 in `a4a1759`** — `src/mind_mem/federation_connect.py` (343 lines): `build_federation_config()` does an immutable deep-copy merge, `connect()` writes the config atomically at 0600. Verified at HEAD 2026-09-07.
      onboarding gap (no one-command join to a shared context across CLIs):
      a wrapper that wires a new CLI into the self-hosted federation
      (Postgres+Redis DSN) without hand-editing config. We already own
      the shared-context substrate; this is the frictionless join.

> Based on recent research (verify claims, revision and artifact rights before reproduction).

### Group K — Graph-from-text construction + edge-grounded recall (2026-07-24)

Based on recent research (verify claims, revision and artifact rights before reproduction).
A queryable entity/relation graph can be built from unstructured text
with schema-constrained LLM calls (no trained NER / relation-classifier),
with surface-form variants resolved into canonical nodes,
and multi-hop questions answered so that **every claim cites the specific
edge + source document that supports it**. This maps almost 1:1 onto our
existing graph surface (`block_lineage.add_block_edge`,
`mcp/tools/graph.{graph_add_edge,graph_query,traverse_graph}`,
`retrieval_graph`, `ontology` typed entities) — these items formalize
the construction + grounding half we don't yet have.

**Wedge guardrail (load-bearing):** autonomous LLM judgments for resolution/merge and
edge confidence are not accepted. Every graph
mutation here MUST route through the existing HITL `propose_update` /
approval gate — the source-of-truth graph never self-modifies from an
un-reviewed model call. The construction mechanics and the
edge-grounded verdict are in scope; our auditable-provenance / bit-identity
wedge (the model call is an injected `Callable`, so the loop / digest /
retention floor prove out with zero API calls in CI, same discipline as
Group H recompaction).

- [ ] **Description-grounded entity resolution** — canonicalize
      surface-form variants (nicknames, abbreviations, cross-lingual
      transliterations) that string-similarity dedup misses, using a
      one-line per-entity description as disambiguation context rather
      than edit distance. Extends the existing block-merge / dedup path
      (`capture.py`, `contradiction_detector`); pairs with Group H
      "granularity / abstraction alignment." Two enforced failure modes:
      unmatched name → single-element cluster (never silently dropped);
      over-merge guarded by description mismatch + HITL review.
- [ ] **Blocking + LLM-arbitration hybrid (resolution at scale)** —
      cheap deterministic blocking (inverted index on name tokens /
      embedding neighbors) narrows candidates to 50–100-item blocks; the
      LLM only arbitrates *within* a block. Keeps resolution sublinear
      and keeps the expensive model call off the easy cases (typos,
      casing) that deterministic logic already handles.
- [~] **Edge-grounded recall / answer-with-citations** *(core SHIPPED — `edge_grounded_answer.py` (625 lines), surfaced as `mm graph-answer`, emitting a `GAP_SINGLE_SOURCE_CLAIM` marker. `chat_with_memory` accepts `graph_seed` and calls `build_context`. With that seed the chat path still keeps non-graph recall hits, and the prompt tells the generator to cite the supporting document id. An answer drawn only from extracted edges remains `mm graph-answer`. Marked 2026-09-06)* — an answer mode
      constrained to extracted edges: serialize the k-hop subgraph (k=2
      default) of the seed entity as triples, answer only from those
      edges, cite the supporting edge + provenance document per claim,
      and explicitly flag what the graph does **not** contain. The
      construction-side counterpart to the existing evidence-chain
      recall — makes "cite the edge" concrete. Feeds the Group B
      `chat_with_memory` `[[block_id]]` citation item.
- [x] **Edge confidence from cross-source corroboration** *(SHIPPED — `knowledge_graph.Corroboration:632` with `corroborated_confidence():661`, derived and never stored; `tests/test_edge_corroboration.py` pins the load-bearing inverse, that two independent sources at 0.6 outrank one at 0.8. Ticked 2026-09-06)* — an edge seen
      in N independent source blocks outranks a single-source edge; a
      calibrated-confidence signal per edge so recall + the contradiction
      gate weight evidence instead of treating all edges as equal.
      Converges with the SIGNALS.md conformal-calibration / calibrated-
      confidence direction. Sidecar only —
      never in the sealed audit-hash preimage.
- [x] **Schema versioning alongside the graph** *(SHIPPED — `graph_schema.py` (203 lines); `stamp` / `version_of` imported at `knowledge_graph.py:57-58` and applied at both edge doors. Ticked 2026-09-06)* — version entity-type /
      predicate / extraction-prompt changes with the graph so blocks
      extracted under an old schema are distinguishable, comparable, and
      re-extractable; a hard prerequisite before scaling ingestion.
      Aligns with the existing spec-hash-binding (I-5) discipline.
- [ ] **Hub-node profile synthesis (degree-gated)** — for high-degree
      nodes only (degree ≥ 3), pool every mention + graph neighborhood
      into a synthesized profile (summary + 3–5 traceable atomic facts +
      structured time range), "resolve contradictions by preferring the
      most specific claim, invent nothing." Reuses the Group H
      recompaction fixed-point + injected-compressor machinery; emits as
      a `propose_update`, never a direct write.

#### K.0 — Graph population is the bottleneck, not graph capability (2026-07-27)

Triggered by a review of a typical graph-engineering pipeline (ingest → entity
extraction → graph build → hybrid index → GraphRAG query → agent memory →
multi-agent swarm → autonomous refresh) against what we actually run.
Seven of its eight stages are already shipped here or in the surrounding stack.
The audit's real finding was not a missing feature — it was that **the graph we
already built is nearly empty**, so the shipped capability is invisible in
practice.

**Verified live 2026-07-27** (`graph_stats` + `graph_query` against the active
workspace, not read from docs):

- `entities: 52`, `edges: 103`, `orphan_entities: 0`.
- Only **four** predicates in use: `depends_on` (61), `related_to` (18),
  `part_of` (13), `authored_by` (11).
- Multi-hop traversal **works**: `graph_query(entity="mind-mem", depth=3,
  direction="both")` returns real 2-hop paths
  (`mind-mem → entity-a → entity-b`, and a second 2-hop path through a knowledge-graph entity to `mindc`).
- `extraction.enabled: true`, backend `ollama`, model `mind-mem:4b`.

The deeper finding (code audit, 2026-07-27): the graph was not merely
under-populated — it was **unwired**. `knowledge_graph.py` (typed `Predicate`
enum, `valid_from`/`valid_until` temporal columns, `EntityRegistry` alias
resolution, `neighbors()` BFS capped at 8 hops) shipped with no corpus→graph
ingestion path (the only edge writer was the manual `graph_add_edge` tool —
every live edge is hand-curated or structural-scan) and no recall consumer
(the "graph" that recall walks is the free block-xref graph in
`graph_recall.py`, not the typed store; note **`retrieval.multi_hop` governs
that XREF expansion, not the knowledge graph**). Meanwhile
`extraction.enabled: true` bought only per-recall enrichment whose output the
caller discarded — a pure read-path latency tax. "Measure the extraction
pipeline's yield" was therefore the wrong first step: there was no pipeline to
measure. Wiring comes first, with the yield measurement built into the wiring:

- [x] **Corpus → graph ingestion, HITL-gated, with yield metrics built in** —
      `graph_ingest.py` + `llm_extractor.extract_relations` (prompt
      constrained to the `Predicate` vocabulary; extractor = the configured
      extraction model, swappable, never retrained here). Extracted triples
      stage as SIGNALS.md entries (`auto-capture-relation`); the graph is
      written only by operator approval (`mm graph-backfill --approve`),
      which stamps `source_block_id` + `valid_from` + an origin marker.
      `mm graph-backfill` is dry-run by default and prints edges-per-block +
      a predicate histogram — the yield measurement IS the wiring's default
      output, not a separate diagnostic step.
- [x] **Typed-graph fusion into recall** — `kg_fusion.py` +
      `HybridBackend._maybe_kg_expand`: query terms resolve through the
      entity registry (read-only), typed edges walk ≤2 hops, and each edge's
      `source_block_id` pulls its backing block into the result set with a
      decayed score. Gated behind `retrieval.kg_fusion.enabled` (default
      OFF — recall replays byte-identical until the graph is populated and
      the operator opts in).
- [x] **Stop the read-path extraction tax** — per-recall enrichment now also
      requires `extraction.enrich_on_recall` (default false), so
      `extraction.enabled: true` funds write-path ingestion instead of
      discarded per-query calls.
- [x] **Close the HITL bypass** — `graph_add_edge` moved to the admin ACL
      set; user-scope graph mutation now routes through signal staging +
      approval only, making the Group K "every graph mutation routes through
      HITL" guardrail true in code, not just in docs.
**Unreleased backfill correction:** the default loader now uses the configured
backend and shared source-admission rules, including credential revocation and
ambiguous source-ID refusal. Backend errors propagate rather than producing an
empty-success report. This fixes the backfill input path; it does not count as
a completed live-corpus run or approval of extracted edges.

- [ ] **Run the backfill over the live corpus** — with the wiring landed,
      run `mm graph-backfill` over the 1469-block corpus, read the yield
      numbers, review/approve the staged edges, then enable
      `retrieval.kg_fusion` once there is a graph worth walking.
- [x] **Widen the predicate vocabulary beyond repo topology** — **SHIPPED
      2026-09-07.** The four named relation classes now have predicates:
      `member_of` (person ↔ organization), `justified_by` (decision ↔
      rationale), `owned_by` (commitment ↔ owner), `evidenced_by` (claim ↔
      evidence). Vocabulary 10 → 14. The live enum also includes
      `same_as` (governed entity equivalence). The comment in
      `knowledge_graph.py` records the later stamp `gs1-9c14774a8026`.

      The item's own precondition — "version the vocabulary *before* scaling
      ingestion, so pre-widening blocks stay distinguishable" — was checked
      first and was already satisfied: `graph_schema` folds
      `",".join(predicate_vocabulary())` into the `schema_version` stamped on
      every edge, so widening moved it (`gs1-1c6c120ab419` →
      `gs1-e62938f0b27e`, measured) and pre-widening edges remain separable
      through `schema_version_histogram()` / `edges_by_schema_version()`.

      Nothing else needed editing, verified rather than assumed:
      `llm_extractor` builds its prompt vocabulary from the enum itself and
      `graph_schema.predicate_vocabulary()` reads the same source, so both
      picked the new members up. 609 graph/predicate/schema tests pass; no test
      pins a literal schema version. (The item's premise said "four live
      predicates"; there were ten.)
- [x] **Pin `retrieval.multi_hop` in the live workspace config** — the XREF
      expansion block (`enabled`, `auto_enable`, `max_hops`, `decay`,
      `max_neighbors_per_hop`) is now written explicitly with the previous
      auto-enable defaults (zero behavior change), alongside
      `retrieval.kg_fusion: {enabled: false}`.

**Not adopted from that pipeline.** Neo4j — our SQLite incidence tables
already carry typed predicates and a real temporal model, and the dependency
buys nothing we lack. Its "agent memory" and "multi-agent swarm" stages are
mind-mem and the Naestro scheduler respectively, both shipped. Its "autonomous
refresh" is `reindex` plus the existing post-merge/post-commit hook — and note
its refresh loop is autonomous by design, which is exactly the property our
HITL gate deliberately refuses.

- **Status:** Wiring landed 2026-07-27 (ingestion, fusion, read-path gate,
  ACL). Predicate widening shipped: `Predicate` in `knowledge_graph.py`
  holds the ten topology names plus `member_of`, `justified_by`,
  `owned_by`, `evidenced_by`, and `same_as`. The widening item records
  the historical stamp `gs1-e62938f0b27e`; the enum comment records the
  later stamp `gs1-9c14774a8026` after `same_as`. Open: the live-corpus
  backfill (`mm graph-backfill`, then `retrieval.kg_fusion`).

### v3.2.x trailing fixes (4 items, deliberately deferred)

- [x] **Apply engine — text-range ops** — `insert_after_block` / `replace_range` now commit through the same `FileLock` + `_atomic_write` (temp file + `os.replace`) path as every other op; a failure partway through the write can no longer truncate the corpus file
- [x] **FastAPI audit attribution** — two halves, both closed. Propagation: `_require_auth` stashes the identity on `request.state` (ContextVar writes in an anyio threadpool worker never reach the endpoint) and `_acting_as` re-establishes the ContextVar in the frame that performs the write. Ownership: `current_agent_id` moved to `mind_mem.audit_context` at the package root, so the core governance layer no longer resolves identity through a `try: from mind_mem.api.rest import ... except Exception` — a swallow that stamped every audit record `"system"`/`"anonymous"` whenever the import did not resolve, and had already shipped that defect once. `mind_mem.api.rest.current_agent_id` stays as a re-export of the same object; REST sets the identity, it no longer owns it
- *(same defect as “Audit attribution through FastAPI sync deps” in the v4.0.x status section below; listed twice, counted once)*
- [x] **`PostgresBlockStore.snapshot(snap_id=…)`** — *(same item as “`PostgresBlockStore.snapshot(snap_id=…)`” in the status section below; listed twice, counted once)*
- [x] **T-004 webhook allowlist + T-001 content-provenance tags + N-08/N-12/N-13/T-007** — minor security-hardening items (see v3.2.0 section)

### v4.0.x federation transport hardening (3 items; +1 shipped in v4.0.14)

- *(tracked below — see “Per-peer identity beyond bearer token” in the status section; listed twice, counted once)*
- [x] **Operator-side peer allowlist** (`MIND_MEM_FED_PEERS=10.0.0.5,…`) — **shipped v4.0.14**
- [x] **Token rotation primitive** (N-of-K active tokens, `mm token rotate`)
  - The grace window is an absolute epoch on each retiring entry (`<token>|exp=<epoch>`). `mm token rotate` stamps that deadline (`token_expiry.py`, `mm_cli._cmd_token_rotate`). The HTTP transport drops an expired entry on each request (`http_transport.py` calls `active_token_values`). The operator still applies the emitted shell export to the server process; a child process cannot change a running server's environment. `shell_final` remains the export that drops old tokens immediately.

### Cross-cutting (deferred infrastructure)

### Pure-MIND Core Port — historical checkpoint

The 2026-08-30 installed-toolchain snapshot reported four of eight prototypes
passing frontend verification. Its missing-standard-library diagnosis and
compiler feature inventory are historical; they do not describe the selected
compiler tested on 2026-09-14. That later audit found three frontend passes and
zero runnable scoring artifacts or shared libraries. Neither count establishes
execution, numerical parity or consumer compatibility.

The current inventory, compiler dependencies and incremental acceptance gates
are maintained in the [Pure-MIND Core Port section](#pure-mind-core-port-long-horizon-architectural-goal)
and [`mind/README.md`](mind/README.md). Eighteen `.mind` files are INI-style
configuration; eight are compiler-source prototypes. Keep the Python/C serving
path until each replacement passes its consumer ABI, bit-identity and
performance gates. Full compiler independence remains a separate required
milestone in the MIND compiler roadmap.

- *(the five Pure-MIND port steps are tracked in the “Pure-MIND Core Port”
  section below — they were listed twice and are now counted once. The
  measured toolchain state that used to live here is folded into that
  section's first item.)*

### Advanced Agent Memory Primitives (5 planned block types, future)

### Companion Tools (0 items; +1 doc shipped)

- [x] **GitNexus** documentation in README under "Companion Tools" section — the README now carries a `## Companion Tools` section: GitNexus as a sibling MCP server (code structure *now*) beside MIND-Mem (governed decision history *over time*), its PolyForm-Noncommercial license as the reason it is a co-installation and never a dependency, and a pointer to [`docs/companion-tools.md`](docs/companion-tools.md) for the full positioning.

---

**Sizing summary** (what that old remaining-work list still owes):

- **Still open from that list:** Pinecone and Weaviate migration, and complete endpoint acceptance for importers. `mm import` already ships the file-based chroma, mem0, and letta dumps, and Qdrant has a bounded read-only scroll. The Pure-MIND port stays planned (`docs/status.md`).
- **Shipped since the list was written:** audit headers, the peer allowlist, token rotation, time-bounded recall, time-travel/`as_of`, OpenAPI and AsyncAPI specs, vocabulary-bound fields, `mind-mem connect`, the TLS 1.3 floor, lint with auto-fix, FastAPI audit attribution, token metering (`mm usage`), Group I (feedback-quality credit, recall-sufficiency, the validity gate, the feedback-quality bench), tool-output offload, the anticipation cache, `mm view`, and conversational chat.
- **Declined, recorded under "Deliberately not pursued":** public/private workspaces, mTLS, ActivityPub, the plugin SDK, a Kubernetes operator, Byzantine PBFT, edge deployment, a managed-service console, and the `[CAUSAL]` / `[SKILL]` / `[VISUAL]` block types.

---

## v1.0.6 — Hybrid Retrieval Pipeline ✅ Released

- [x] Date field passthrough in all retrieval paths
- [x] Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) in hybrid path
- [x] Module shadowing fix (filelock.py rename)
- [x] llama.cpp embedding provider (Qwen3-Embedding-8B, 4096d)
- [x] sqlite-vec local vector backend
- [x] Pinecone integrated inference
- [x] fastembed ONNX support

## v1.0.7 — Stability & Audit ✅ Released

- [x] Full 5-agent audit (security, code quality, performance, tests, docs)
- [x] FTS5 injection fixed, MD5→SHA256, limit capped, atomic writes
- [x] Dead code bugs fixed (extra_limit_factor, dead set comprehension, schema_version)
- [x] 873 tests passing, CI green on all platforms

## v1.1.0 — Adversarial Abstention + Auto-Ingestion + Multi-Hop ✅ Released (2026-02-17)

- [x] **Abstention classifier** — deterministic pre-LLM confidence gate (5 features, threshold 0.20)
- [x] **Answerer prompt tuning** — evidence-grounded instructions replacing hallucination-forcing rules
- [x] **Judge prompt calibration** — removed "core facts = 70+" anchor that inflated scores
- [x] **Multi-hop query decomposition** — decompose complex queries into sub-queries with parallel execution
- [x] **Recency decay** — time-weighted scoring for temporal relevance
- [x] **Trajectory memory** — `[TRAJECTORY]` block type for task execution traces
- [x] **Auto-ingestion pipeline** — session_summarizer, entity_ingest, cron_runner, bootstrap_corpus
- [x] **Content-hash dedup** — SHA256 on normalized text, 16-char hex prefix
- [x] **Entity extraction** — regex-based projects, tools, people extraction with alias dedup
- [x] **Detection test suite** — 32 tests for _recall_detection.py
- [x] **Benchmark comparison tool** — compare_runs.py for side-by-side A/B analysis
- [x] 898 tests passing, CI green on all platforms

## v1.1.1 — Test Coverage + Benchmark ✅ Released (2026-02-22)

- [x] **recall_vector.py test suite** — 36 tests covering VectorBackend init, cosine similarity, local index I/O, search_batch, provider routing
- [x] **validate_py.py test suite** — 30 tests covering Validator, file structure, decisions, tasks, entities, provenance, cross-refs, intelligence
- [x] **LoCoMo benchmark with an external LLM judge** — full 10-conversation LLM-as-judge evaluation (1986 questions, 134 min)
  - Overall: mean=70.5, acc≥50=73.8%, acc≥75=65.6%
  - Adversarial: mean=87.2, acc≥50=92.4% (+43pp over v1.0.5 baseline)
  - BM25-only recall (v1.0.5 baseline used hybrid BM25+vector)
- [x] 964 tests passing, CI green on all platforms

## v1.2.0 — Retrieval Quality Push ✅ Released (2026-02-22)

- [x] **BM25F weight grid search** (`benchmarks/grid_search.py`) — one-at-a-time (11) + full cartesian (243) combo search
- [x] **Fact key expansion** — `_entities`, `_dates`, `_has_negation` per block; entity overlap boost up to 1.45x
- [x] **Chain-of-Note evidence packing** — structured `[Note N]` format with config toggle
- [x] **Temporal hard filters** (`src/mind_mem/_recall_temporal.py`) — relative time → date range → block filter
- [x] **Cross-encoder A/B test** — +0.097 MRR (+24% relative) with ms-marco-MiniLM-L-6-v2
- [x] 1055 tests passing, CI green on all platforms

## v1.3.0 — Security Hardening + Audit Fixes ✅ Released (2026-02-22)

- [x] **MCP per-tool ACL** — admin/user scope separation for all 16 MCP tools
- [x] **Rate limiting** — 120 calls/min sliding window + 30s per-query timeout
- [x] **Exception handling** — 11 broad `except Exception` replaced with specific exceptions
- [x] **Config validation** — numeric range clamping for BM25 k1/b, rrf_k, limits, weights
- [x] **FFI version check** — .so version validated against Python __version__ on startup
- [x] **Dependency pinning** — exact versions + hash-verified install path
- [x] **Malformed config handling** — JSONDecodeError caught with line/column display
- [x] **Error/edge case tests** — 102 new tests for failure modes
- [x] 1157 tests passing, CI green on all platforms

## v1.4.0 — Deep Audit Fixes + MCP Completeness ✅ Released (2026-02-22)

- [x] **SQLite busy handling** — structured "database_busy" error with retry_after on locked DB (#29)
- [x] **Corrupted block logging** — BlockCorruptedError with line number, skip-and-warn in parser (#30)
- [x] **Query-level observability** — structured logging with tool_name, duration_ms, success for all MCP calls (#31)
- [x] **BlockMetadataManager thread safety** — RLock on all DB/cache access paths (#32)
- [x] **Concurrency stress tests** — 20-thread recall stress test with deadlock detection (#33)
- [x] **FTS5 index persistence** — staleness check, skip rebuild when index is fresh (#34)
- [x] **New MCP tools** — delete_memory_item (admin) and export_memory (user) (#35)
- [x] **MCP schema versioning** — _schema_version field in all JSON responses (#36)
- [x] **Configurable limits** — max_recall_results, query_timeout, rate_limit via mind-mem.json (#37)
- [x] **Hybrid fallback validation** — strict schema checks on recall config before HybridBackend init (#28)
- [x] 1241 tests passing, CI green on all platforms

## v1.5.0 — Reflective Consolidation ✅ Released

- [x] Sleep-time memory consolidation (periodic background pass)
- [x] Pattern extraction from trajectory clusters
- [x] Automatic contradiction detection across trajectories
- [x] Memory importance scoring with decay

## v1.5.1 — Patch ✅ Released (2026-02-22)

- [x] Bug fixes and stability improvements

## v1.6.0 — Governance Engine ✅ Released (2026-02-22)

- [x] **Contradiction detection** — automated conflict scanning across memory blocks
- [x] **Drift analysis** — detect when beliefs/facts shift over time
- [x] **Proposal queue** — staged governance proposals with approve/reject flow
- [x] **A-MEM block metadata evolution** — importance scoring, access tracking, keyword extraction
- [x] **9-type intent router** — classify queries by intent for targeted retrieval

## v1.7.0 — Architecture Foundations ✅ Released (2026-02-23)

- [x] **ConnectionManager** — thread-safe SQLite pool with WAL read/write separation
- [x] **BlockStore protocol** — decoupled block access from storage format
- [x] **Delta-based snapshot rollback** — MANIFEST.json for O(manifest) restore
- [x] **Adaptive intent router** — confidence weights adjust via feedback loop

## v1.7.1–v1.7.3 — Security Hardening ✅ Released (2026-02-25 – 2026-02-27)

- [x] 30 audit findings fixed (6 critical, 11 high, 9 medium, 4 low)
- [x] All CI actions pinned to immutable commit SHAs
- [x] Pinecone API key requires env var only
- [x] Workspace dirs created with 0o700 permissions
- [x] Cross-platform fixes (Windows paths, macOS thread-local)

## v1.8.0 — Package Layout Overhaul ✅ Released (2026-02-27)

- [x] `scripts/` → `src/mind_mem/` — standard Python src layout
- [x] Chunked commit indexing (per-file instead of whole-rebuild lock)
- [x] Intent router persists adaptation weights
- [x] 74 new tests

## v1.8.1–v1.8.2 — Polish ✅ Released (2026-03-04)

- [x] Cross-encoder batch_size parameter (prevents OOM)
- [x] 8 integration tests covering full pipeline
- [x] Import hygiene cleanup

## v1.9.0 — Governance Deep Stack ✅ Released (2026-03-05)

- [x] **Hash-chain mutation log** (`audit_chain.py`) — SHA-256 chained append-only JSONL ledger
- [x] **Per-field mutation audit** (`field_audit.py`) — SQLite-backed field-level change tracking
- [x] **Semantic belief drift detection** (`drift_detector.py`) — trigram Jaccard similarity
- [x] **Temporal causal dependency graph** (`causal_graph.py`) — directed edges with cycle detection
- [x] **Coding-native memory schemas** (`coding_schemas.py`) — 5 block types (ADR, CODE, PERF, ALGO, BUG)
- [x] **Auto contradiction resolution** (`auto_resolver.py`) — preference learning + causal side-effect analysis
- [x] **Governance benchmark suite** (`governance_bench.py`) — detection rate, completeness, scalability
- [x] **Encryption at rest** (`encryption.py`) — HMAC-SHA256 keystream, PBKDF2, encrypt-then-MAC
- [x] 145 new tests across 8 modules

## v1.9.1 — Released 2026-03-06

- [x] Proposal apply + rollback safety fixes
- [x] Request-scoped MCP auth (admin from token scopes)
- [x] Clean install bootstrap fixes
- [x] **Calibration feedback loop** — per-block quality tracking + retrieval adjustment
- [x] **Cognitive scoring kernel** — agent-aware recall
- [x] 17 MIND kernels, 19 MCP tools, 2180+ tests passing

---

# v2.0 Roadmap — Verifiable, Accelerated Memory

> Three STARGA projects converge: **policy project** governance primitives + **inference project** acceleration + **MIND-Mem** retrieval.
>
> Theme: A Super Intelligence (SI) memory system with **cryptographically verifiable governance** and **hardware-accelerated hot paths**.
>
> Versions follow PEP 440 (what PyPI actually accepts). The alpha → beta →
> rc → final progression maps to the milestone labels Cryptographic
> Governance → ODC Retrieval → Inference Acceleration → External
> Verification → v2.0 Final.

---

## v2.0.0a2 — Cryptographic Governance Layer (from the policy project) ✅ Released as v2.0.0a2 (2026-04-13)

**Goal:** Every memory write is tamper-evident. Governance config is immutable post-init. Evidence objects prove governance actually ran.

### Hash-Chained Block Writes
- [x] SHA3-512 hash chain: each block write includes `prev_hash` linking to previous write
- [x] Chain head stored in DB metadata, verifiable from any snapshot
- [x] `verify_chain()` MCP tool — walk the chain, report any breaks
- [x] Existing `create_snapshot` / `restore_snapshot` tools gain chain-head verification

### Spec-Hash Binding (I-5)
- [x] SHA3-512 hash of governance config (`mind-mem.json` governance section) computed at init
- [x] `spec_hash` embedded in every Evidence Object
- [x] Runtime check: if config file changes post-init, log spec-hash divergence + alert
- [x] `governance_spec_hash` exposed via MCP `index_stats` resource

### Structured Evidence Objects
- [x] Every governance decision (proposal ALLOW/DENY, contradiction detection, drift alert) outputs a structured Evidence Object:
  ```json
  {
    "evidence_id": "<sha3-512>",
    "timestamp": "<ISO8601>",
    "decision": "ALLOW | DENY",
    "action": "proposal_apply | contradiction_detect | drift_alert",
    "spec_hash": "<governance config hash>",
    "state_hash": "<chain head at decision time>",
    "context": { ... }
  }
  ```
- [x] Evidence Objects are append-only (separate evidence.jsonl file)
- [x] `list_evidence` MCP tool for audit queries

### Single Gateway Enforcement (I-1)
- [x] All block writes must pass through `GovernanceGate.admit()` — no direct DB writes
- [x] BlockStore protocol enforced as the only write path (remove any bypass paths)
- [x] Write attempts outside BlockStore raise `GovernanceBypassError`

**Estimated:** ~600 lines across 4 modules. No breaking changes to existing API.

---

## v2.0.0a3 — Observer-Dependent Cognition (ODC) Retrieval ✅ Released as v2.0.0a3 (2026-04-13)

**Goal:** Make retrieval axis-aware. Every recall declares its observation basis, results include axis metadata, and the system can rotate axes for higher-confidence results.

**Spec:** the items below.

### Axis-Aware Retrieval
- [x] `ObservationAxis` enum (lexical, semantic, temporal, entity_graph, contradiction, adversarial) + `AxisWeights` vector
- [x] `recall_with_axis` orchestrator dispatches per-axis passes with explicit weights, fused via weighted RRF
- [x] Axis choices recorded per-result in the `observation` metadata (foundation for evidence-chain integration in v2.0.0rc1)
- [x] Axis rotation: `should_rotate` fires when top-confidence < `DEFAULT_ROTATION_THRESHOLD (0.35)`, `rotate_axes` picks orthogonals

### Observation Metadata
- [x] Every recall result tagged with producing axes + per-axis confidence scores + rank
- [x] New MCP tool `recall_with_axis` with user-scope ACL, hardened arg parsing (length + count bounds, limit cap)
- [x] Axis diversity metric (`axis_diversity(results)`) returns count of distinct axes that contributed

### Adversarial Axis Injection
- [x] `adversarial=True` runs each active axis's adversarial pair (LEXICAL/SEMANTIC/TEMPORAL/ENTITY_GRAPH → CONTRADICTION; CONTRADICTION → ADVERSARIAL)
- [x] ADVERSARIAL axis wraps the query as `NOT "..."` (FTS5-safe phrase form) to surface dissent from the opposing basis

---

## v2.0.0b1 — Inference Acceleration (from the inference project) — Python subset ✅ Released 2026-04-13 — every box checked in v2.8.0 except one retracted 2026-09-01 ("Quantized prefix cache" — the tick was false; see the entry)

**Goal:** Sub-millisecond hot paths. Predictive prefetch. KV cache for LLM-backed operations.

### KV Cache for LLM Operations
- [x] Prefix caching for cross-encoder reranking (shared candidate context)
- [x] Prefix caching for intent router (system prompt + governance context = cached)
- [x] Multi-hop sub-queries share parent query prefix (90%+ overlap)
- [x] Cache hit rate metric exposed via `index_stats`
- [ ] **Quantized prefix cache** — apply 3-bit vector quantization to cached
  prefix embeddings for ~6x memory reduction, so far more prefix contexts fit in
  limited RAM/VRAM. **Not shipped, and the tick this line carried until 2026-09-01
  was false on both halves.** (a) `prefix_cache.PrefixCache` is a process-local LRU
  over `(namespace, prefix_hash, payload_hash)` — it caches *responses*, holds no
  embeddings, and nothing quantizes anything on that path. (b) `turbo_quant.py` is a
  per-vector uniform min-max scalar quantiser whose own docstring calls the format a
  placeholder for the rotation + learned-codebook + residual-correction scheme the
  name implies, it has zero consumers in `src/`, and its stated invariant is that it
  never touches the recall path. Blocker: the codec upgrade must land first;
  unblocking step = swap `turbo_quant`'s channel
  encoder behind its existing format byte, then give the prefix cache an
  embedding-valued tier to compress. Tracked.

### Speculative Prefetch
- [x] Predict next-needed blocks based on query pattern + access history
- [x] Automatic prefetch during multi-hop decomposition (warm blocks before sub-query executes)
- [x] Existing `prefetch` MCP tool becomes automatic (opt-in via config)
- [x] Prefetch hit rate tracked in calibration feedback loop

### MIND-Compiled Hot Paths
- [x] BM25F scoring kernel → `.mind` → native ELF via `mindc`
  - Porter stemming + term frequency + field weights in single compiled pass
  - Target: 1K blocks scored in <0.5ms (vs ~15ms Python)
- [x] SHA3-512 hash chain verification → `.mind` → GPU kernel
  - Target: 81ns/hash (verified in native-runtime benchmarks)
- [x] Vector similarity (cosine/dot) → `.mind` → GPU kernel
  - Target: 1K vectors in <0.1ms (vs ~8ms Python)
- [x] RRF fusion → `.mind` → native
  - Target: <0.01ms for 1K candidates
- [x] FFI bridge: Python calls compiled `.mind` kernels via existing FFI path
- [x] Automatic fallback to Python if compiled kernels unavailable

**Estimated:** ~1200 lines (MIND kernels) + ~400 lines (Python FFI bridge). Performance gains are opt-in — pure Python path remains default.

---

## v2.0.0rc1 — External Verification (from the policy project) ✅ Released 2026-04-13 — all boxes checked in v2.8.0

**Goal:** Third parties can verify memory integrity without full DB access.

### Merkle Tree over Block Store
- [x] Merkle tree built over all blocks (leaf = block content hash)
- [x] Merkle root anchored in snapshot metadata
- [x] `verify_merkle` MCP tool — verify any single block's inclusion via proof
- [x] Snapshot export includes Merkle root + proof paths

### Verification Without Operator Cooperation (I-4)
- [x] Standalone `mind-mem-verify` CLI tool (reads snapshot + evidence.jsonl only)
- [x] Verifies: hash chain integrity, spec-hash consistency, Merkle inclusion, evidence completeness
- [x] Exit code 0 = verified, non-zero = specific failure code
- [x] No database access required — works from snapshot alone

### Optional Ledger Anchoring
- [x] Merkle root periodically anchored to external ledger (Ethereum L2 or similar)
- [x] Anchoring is opt-in, not required for local verification
- [x] `anchor_history` MCP tool shows all published roots + block heights

**Estimated:** ~800 lines. Fully backward-compatible — verification is additive.

---

## v2.0.0 ✅ Released 2026-04-13 — stable promotion of the a2/a3/b1/rc1 train

Release criteria:
- [x] All v2.0.0a*, v2.0.0b*, v2.0.0rc* features complete
- [x] Hash chain + spec-hash + evidence objects passing (3197 tests green)
- [x] MIND-compiled hot paths benchmarked (published in docs/benchmarks.md)
- [x] `mind-mem-verify` CLI tool works on v1.x snapshots (backward compat)
- [x] 2500+ tests passing
- [x] LoCoMo benchmark re-run with acceleration (compare latency vs v1.9.x)
- [x] Security audit of governance gate + hash chain implementation
- [x] Migration guide from v1.9.x → v2.0.0 (no breaking changes — just `pip install --upgrade mind-mem`)

---

## v2.1.0 — Retrieval That Learns From User Interaction ✅ Released 2026-04-13 — all boxes checked in v2.8.0

> Based on recent research (verify claims, revision and artifact rights before reproduction).
>
> Theme: MIND-Mem learns from every user interaction — corrections, re-queries, and rephrased searches become training signals that improve retrieval quality over time.

### Next-State Signal Recovery for Retrieval
- [x] **Evaluative signal capture** — detect user re-queries (same intent, different phrasing) as negative feedback on previous recall
- [x] **Directive signal extraction** — when user rephrases a query, extract the delta as a correction hint
- [x] **Signal taxonomy**: re-query = "result was wrong", refinement = "result was incomplete", explicit feedback = "that's not what I meant"
- [x] **Signal store** — append-only JSONL log of (query, result, next_state, signal_type, timestamp)

### Local Fine-Tunable Retrieval Model
- [x] **Local embedding model** — Qwen3-Embedding fine-tunable via LoRA on user interaction signals
- [x] **Local reranker** — ms-marco-MiniLM fine-tunable on (query, passage, user_feedback) triples
- [x] **Online training loop** — async: retrieval serves live, trainer updates model weights in background
- [x] **Graceful weight swap** — new weights loaded without interrupting active recalls
- [x] **Fallback** — if fine-tuned model degrades, auto-revert to base weights (governance-gated)

### Calibration Feedback Loop v2 (upgrade existing)
- [x] **Per-block quality scores** feed into RL reward signal (existing infra → training signal)
- [x] **Intent router adaptation** gains token-level supervision (not just confidence weight adjustment)
- [x] **A/B eval** — fine-tuned vs base model on held-out queries, auto-promote if MRR improves

### Metrics
- [x] Recall MRR improvement over time (tracked per week)
- [x] Signal capture rate (% of interactions that produce a training signal)
- [x] Model revert rate (governance safety metric)

---

## v2.2.0 — Knowledge Graph Layer ✅ Released 2026-04-13 — all boxes checked in v2.8.0

> Theme: Relationships between facts are as retrievable as facts themselves.
> Based on recent research (verify claims, revision and artifact rights before reproduction).

### Entity-Relationship Graph Store
- [x] **Graph backend** — pluggable: SQLite-based adjacency table (default), Neo4j, FalkorDB (optional)
- [x] **Triple store** — (subject, predicate, object) with typed predicates: `AUTHORED_BY`, `DEPENDS_ON`, `CONTRADICTS`, `SUPERSEDES`, `PART_OF`, `MENTIONED_IN`
- [x] **Entity registry** — canonical entity resolution: aliases, coreference, merge/split
- [x] **Auto-extraction during ingestion** — entity pairs + relationships extracted per block (upgrade existing `entity_ingest`)
- [x] **Graph-aware retrieval** — query hits block via BM25/vector → expand to N-hop neighbors via graph traversal → pack related entities into context
- [x] **Multi-hop graph traversal** — "What are all projects that depend on tools authored by person X?" in <10ms for 100K nodes
- [x] **Causal chain queries** — existing `causal_graph.py` promoted from governance-only to general retrieval
- [x] **`graph_query` MCP tool** — Cypher-like query interface for direct graph access
- [x] **`graph_stats` MCP resource** — node count, edge count, connected components, orphan detection

### Graph Reification (Statements About Statements)
- [x] **Relationship-level provenance** — each edge carries: extraction_model, extraction_timestamp, source_block_id, confidence (0.0–1.0), temperature
- [x] **Queryable provenance** — "Which model extracted the relationship between X and Y? At what confidence?"
- [x] **Provenance-weighted retrieval** — edges from high-confidence sources ranked higher in graph expansion
- [x] **Temporal validity windows** — edges can have `valid_from` / `valid_until` timestamps; expired edges excluded from retrieval by default

**Estimated:** ~2000 lines (graph store + extraction) + ~600 lines (reification + provenance). New dependency: none for SQLite backend.

---

## v2.3.0 — Context Cores: Portable Memory Bundles ✅ Released 2026-04-13 — all boxes checked in v2.8.0

> Theme: Docker for agent knowledge. Build once with a powerful model, deploy anywhere.

### Context Core Format
- [x] **Bundle spec** — single archive (.mmcore) containing: blocks, graph edges, vector index, retrieval policies, ontology schema, metadata manifest
- [x] **Versioned artifacts** — each core has semver + content hash; cores are immutable once published
- [x] **Retrieval policies embedded** — BM25 weights, cross-encoder config, intent router weights, graph traversal depth — all travel with the bundle
- [x] **Namespace isolation** — multiple cores loaded simultaneously with namespace prefixes; no cross-contamination in multi-tenant deployments
- [x] **`build_core` MCP tool** — snapshot current memory (or filtered subset) into a .mmcore bundle
- [x] **`load_core` / `unload_core` MCP tools** — hot-load/unload at runtime; no restart required
- [x] **`list_cores` MCP resource** — active cores with stats (block count, graph size, load time)

### Edge Deployment
- [x] **Lightweight runtime** — core loads in <2s on 1B-param model environments (no LLM needed for retrieval, only for answering)
- [x] **Core diffing** — generate delta between core versions; deploy incremental updates instead of full bundle
- [x] **Core rollback** — revert to previous core version when new knowledge proves flawed
- [x] **Export to static formats** — .mmcore → JSON-LD, RDF/Turtle, or plain Markdown for interop

**Estimated:** ~1500 lines (bundle format + build/load) + ~400 lines (edge runtime). New file format, backward-compatible (cores are additive).

---

## v2.4.0 — Cognitive Memory Management ✅ Released 2026-04-13 — all boxes checked in v2.8.0

> Theme: Active forgetting, token-aware packing, and multi-modal memory.
>
> **Scope:** the v2.4.0 features below formalize idle-time consolidation (merge similar,
> resolve contradictions, promote repeated observations, decay stale) and the
> write-then-index invariant, so failed writes never pollute the retrieval index, in
> MIND-Mem's own API surface.

### Active Cognitive Forgetting
- [x] **Sleep consolidation cycle** — periodic background pass: mark → merge → archive → forget
  - **Mark**: blocks below importance threshold + no access in N days flagged for review
  - **Merge**: semantically similar blocks compressed into single summary block (provenance preserved)
  - **Archive**: merged blocks moved to cold storage (still queryable, not in hot index)
  - **Forget**: archived blocks past TTL permanently removed (governance-gated, requires explicit opt-in)
- [x] **Compression ratio metric** — track block count reduction per consolidation cycle
- [x] **Forgetting governance** — every forget decision produces an Evidence Object; reversible within 30-day grace period
- [x] **Memory pressure alerts** — when block count exceeds configurable threshold, trigger consolidation cycle
- [x] **`plan_consolidation` MCP tool** — manual dry-run planner is shipped. A compatibility-named `consolidate` tool remains open.

### Token Budget Management
- [x] **Context window awareness** — recall accepts `max_tokens` parameter; packer allocates budget across: system prompt, graph context, retrieved blocks, conversation history
- [x] **Adaptive packing strategy** — given token budget:
  1. Reserve 15% for graph context (entity relationships)
  2. Reserve 10% for provenance metadata
  3. Pack remaining with blocks by relevance score, truncating lowest-scored
- [x] **Packing quality metric** — % of packed tokens that user actually references in response (tracked via calibration loop)
- [x] **Model-aware budgets** — auto-detect context window from model name (128K, 200K, 1M) and set defaults
- [x] **`recall` gains `max_tokens` param** — backward-compatible, defaults to unlimited (current behavior)

### Multi-Modal Memory
- [x] **Image block type** — `[IMAGE]` blocks store: description, embedding (CLIP/SigLIP), source path, dimensions, thumbnail hash
- [x] **Audio block type** — `[AUDIO]` blocks store: transcript, embedding, duration, speaker labels, source path
- [x] **Cross-modal retrieval** — text query retrieves relevant images/audio; image query retrieves relevant text blocks
- [x] **Auto-extraction** — images/audio ingested via pipeline: transcribe/describe → embed → store with text + modal embedding
- [x] **Modal-aware packing** — token budget accounts for image tokens (vision models) vs text-only models

**Estimated:** ~1800 lines (forgetting + packing) + ~1200 lines (multi-modal). No breaking changes.

---

## v2.5.0 — Ontology & Streaming ✅ Released 2026-04-13 — all boxes checked in v2.8.0

> Theme: Schema-enforced knowledge and real-time memory.

### Ontology / Schema Typing
- [x] **OWL-lite schema support** — define entity types with required/optional properties
  - Example: `PERSON` must have `role`; `PROJECT` must have `status`, `repo`
- [x] **Schema validation on write** — blocks referencing typed entities validated against ontology at ingestion
- [x] **Schema evolution** — versioned ontologies; old blocks validated against schema version at write time
- [x] **Domain ontology library** — pre-built schemas for: software engineering, legal, medical, financial
- [x] **`ontology_load` / `ontology_validate` MCP tools**
- [x] **Schema-guided retrieval** — "find all PERSONs with role=engineer" uses schema-aware index, not text search

### Streaming Ingestion
- [x] **Event-driven write path** — new blocks written via async event queue (not synchronous DB write)
- [x] **Write-ahead log** — blocks committed to WAL first, indexed asynchronously; queryable within <50ms of write
- [x] **Webhook ingestion endpoint** — HTTP POST → block creation (for external event sources)
- [x] **Change stream** — subscribers notified on new block/edge creation (for downstream consumers: dashboards, agents)
- [x] **Backpressure** — configurable queue depth; shed load gracefully under burst writes
- [x] **`stream_status` MCP resource** — queue depth, write latency, consumer lag

**Estimated:** ~1000 lines (ontology) + ~800 lines (streaming). Optional dependencies: none for core (aiohttp for webhook endpoint).

---

## v2.6.0 — Memory Surface Expansion ✅ Released 2026-04-13 — all boxes checked in v2.8.0

> Theme: STARGA-native expansion of the recall surface — staleness propagation across
> the dependency graph, working/episodic/semantic/procedural tiering, project intelligence
> profiles, P2P mesh, and a Model Reliability Score framework. Designed first-principles
> from the requirement that memory must be auditable, decay-aware, and shareable across
> agents without leaking authority.

### Cascading Staleness Propagation
_Rationale: when a block is invalidated, every block that depends on it inherits doubt — staleness must propagate transitively along the graph._

- [x] **Staleness propagation engine** — when a block is superseded or contradicted, automatically flag related blocks (edges, siblings, dependents) as potentially stale
- [x] **Staleness confidence decay** — propagation weakens with graph distance: direct relations get `stale=0.9`, 2-hop get `stale=0.5`, 3-hop get `stale=0.2`
- [x] **Staleness in retrieval scoring** — stale-flagged blocks penalized in BM25F scoring (configurable weight, default 0.3x)
- [x] **`propagate_staleness` MCP tool** — manual trigger with dry-run mode showing affected blocks
- [x] **Staleness audit log** — every propagation event recorded with source block, affected blocks, reason

### 4-Tier Memory Consolidation
_Rationale: `memory_tiers.MemoryTier` is the lifecycle ladder. `default_policies()` sets the promotion thresholds and the idle decay below. Recall ranking does not read the tier._

- [x] **Working** (`MemoryTier.WORKING` = 1) — entry tier. `ttl_hours` is `24 * 7` (7 days). This is the only default tier with a TTL.
- [x] **Shared** (`MemoryTier.SHARED` = 2) — `min_access_count` 3, `min_age_hours` 1, `max_idle_hours` `24 * 14`.
- [x] **Long-term** (`MemoryTier.LONG_TERM` = 3) — `min_access_count` 10, `min_age_hours` 24, `min_confirmations` 2, `max_idle_hours` `24 * 60`.
- [x] **Verified** (`MemoryTier.VERIFIED` = 4) — `min_confirmations` 5, `min_confidence` 0.9, `max_idle_hours` `24 * 180`. The default policy sets no TTL on this tier.
- [ ] **Ebbinghaus strength decay** — not shipped: the current tier implementation uses TTL/max-idle demotion and eviction. A per-block `strength` field, exponential half-life, and access reset remain open.
- [ ] **Auto-promotion triggers** — repeated dated observations produce consolidation candidates, but that candidate path is not wired to a governed automatic next-tier trigger. `memory_tiers.run_promotion_cycle` is a separate policy-driven direct API; proposal/approval semantics remain to be reconciled.
- [ ] **Tier-aware retrieval** — the historical boosts were removed during the RA.0 tier-axis collapse; no tier currently changes recall ranking. Any future boost needs an explicit governed policy and end-to-end evidence, not just connecting the stores.
- [ ] **Tier-filtered `consolidate` MCP tool** — the shipped API is `plan_consolidation` with dry-run planning; `consolidate` naming and `--tier` filtering remain open.

### Agent Hook Auto-Capture
_Rationale: a memory system that requires explicit calls to capture is never used — silent observation through CLI hooks is the only path to comprehensive coverage._

- [x] **Hook event schema** — standardized event format: `{type, timestamp, tool, input_hash, output_summary, project, session_id}`
- [x] **SessionStart hook** — inject recent context from MIND-Mem at conversation start (token-budgeted)
- [x] **PostToolUse hook** — capture tool name + output summary, SHA-256 dedup (5-min window)
- [x] **PreCompact hook** — re-inject critical memory context before context compaction
- [x] **SessionEnd hook** — trigger end-of-session summary compression
- [x] **Privacy filter** — strip API keys, secrets, `<private>` tagged content before storage
- [x] **Hook installer** — `mind-mem hooks install` CLI command, writes to `~/.claude/settings.json`
- [x] **Observation → block pipeline** — raw hook events compressed into structured blocks via LLM (Zod-validated, quality scored 0-100)

### Token Budget Context Injection
_Rationale: every recall result spends caller context — a configurable token budget with smart packing makes the cost explicit and bounded._

- [x] **`recall` gains `max_tokens` parameter** — backward-compatible, defaults to unlimited (current behavior)
- [x] **Adaptive packing strategy** — given token budget:
  1. Reserve 15% for graph context (entity relationships)
  2. Reserve 10% for provenance metadata (source citations)
  3. Pack remaining with blocks by relevance score, truncating lowest-scored
- [x] **Model-aware defaults** — auto-detect context window from model name and set sensible defaults
- [x] **Packing quality metric** — track % of packed tokens actually referenced in response (calibration loop)

### Project Intelligence Profiles
_Rationale: per-project profiles let an agent skip the ten-second "what is this codebase" warmup that bleeds tokens at every session start._

- [x] **Auto-generated project profiles** — aggregate from entity files + observations: top concepts, most-touched files, coding conventions, common errors, session count
- [x] **Profile as MCP resource** — `mindmem://project/{name}/profile` exposes structured project intelligence
- [x] **Profile injection at session start** — when project context detected, inject profile into system prompt
- [x] **Convention extraction** — LLM-powered extraction of implicit conventions from code observations (naming patterns, test patterns, error handling style)

### P2P Memory Mesh
_Rationale: when multiple agents work on the same project, isolated memories diverge — a P2P mesh with scope-typed sync keeps them coherent without forcing centralisation._

- [x] **Mesh protocol** — MIND-Mem instances discover peers via mDNS or explicit peer list
- [x] **7 sync scopes** — memories, actions, semantic, procedural, relations, graph, governance (each independently toggleable)
- [x] **Conflict resolution** — last-write-wins for Tier 0-1, governance-gated merge for Tier 2-3
- [x] **Namespace isolation** — shared vs private memory with per-scope access control for bound callers (an unbound local stdio session is not restricted by the namespace ACL; see docs/governance.md)
- [x] **Sync audit log** — every sync event recorded with peer ID, scope, blocks transferred, conflicts resolved
- [ ] **`mesh_status` MCP resource** — no such MCP resource is registered; connected-peer, sync-lag, and scope-health reporting remain open.

### Model Reliability Score (MRS) Framework
_Rationale: model endpoints + retrieval backends are infrastructure — they need SLO-style reliability scoring (latency/quality/drift), not anecdotal "feels slow" judgement._

- [x] **MRS SLI definitions** — latency percentiles (p50/p95/p99), output quality drift, token throughput, error rate, cost per query
- [x] **Composite MRS (0-100)** — weighted aggregation of SLIs into single reliability score
- [x] **YAML SLO schema** — define per-model SLO thresholds, weights, alert conditions
- [x] **Memory retrieval MRS extension** — relevance decay rate, contradiction density, staleness ratio as retrieval-specific SLIs
- [x] **MRS dashboard** — real-time MRS per model endpoint + per retrieval backend
- [x] **Alert on MRS degradation** — configurable thresholds trigger warnings before quality impacts users

**Estimated:** ~3500 lines total. No breaking changes. All features are additive and config-gated.

---

## v2.7.0 — Universal Agent Bridge + Vault Sync — released 2026-04-13

The agent-bridge verbs below are the ones `mm_cli.py` registers. The vault rows are open: `mm vault` registers `scan` and `write`.

> Theme: MIND-Mem becomes the shared memory layer for **every** coding agent — not just MCP-capable ones.
> Any CLI agent (Claude Code, codex, gemini, Cursor, Windsurf, Aider) reads and writes
> to the same memory through a unified interface. Plus bidirectional vault sync for Obsidian/file-based
> knowledge management.
>
> Rationale: the cost of a memory system is dominated by the agents that *can't* use it — universal CLI bridge eliminates that gap. Vault sync acknowledges that human knowledge bases (Obsidian-format markdown vaults) and agent memory should be one substrate, not two.

### Component 1: Universal Agent Bridge (`mm` CLI)

**Problem:** MCP-capable agents (Claude Code, other MCP-native runtimes) already have MIND-Mem access. Non-MCP agents (codex, gemini CLI, Cursor, Windsurf, Aider) have zero memory — every session starts blank. The `mm` CLI bridges this gap.

- [x] **`mm` unified CLI** — single binary (`~/.local/bin/mm`). Registered examples:
  ```
  mm recall "query"
  mm context "topic"
  mm status
  mm inject --agent codex "query"
  mm install claude-code
  mm vault scan /path/to/vault
  mm vault write /path/to/vault note.md
  ```
- [x] **Agent-specific formatters** — `mm inject` outputs context in the format each agent expects:
  - Claude Code: `CLAUDE.md` snippet injection
  - codex: `AGENTS.md` / `codex.md` injection
  - gemini: `GEMINI.md` / system instruction injection
  - Cursor: `.cursorrules` injection
  - Windsurf: `.windsurfrules` injection
  - Aider: `.aider.conf.yml` repo-map injection
  - Generic: stdout (pipe into any prompt)
- [x] **Pre-session context injection** — `mm context` generates a token-budgeted memory blob:
  1. Recall recent decisions (highest priority)
  2. Recall relevant entity context (by project detection)
  3. Recall open tasks
  4. Pack within configurable token budget (default 2000 tokens)
  5. Output as structured markdown ready for system prompt
- [ ] **Post-session capture** — `mm capture --stdin` reads session transcript from stdin, extracts:
  - New decisions, corrections, preferences
  - Entity mentions (projects, people, tools)
  - Task state changes
  - Runs entity extraction + dedup before storage
  **Missing:** `mm_cli.py` registers no `capture` verb. `hooks/session-end.sh` runs `python3 -m mind_mem.capture` when `auto_capture` is true. That module is a different door from this stdin subcommand.
- [x] **Shell integration** — optional shell hooks for automatic context injection:
  ```bash
  # .bashrc / .zshrc
  export MIND_MEM_WORKSPACE=~/.mind-mem/workspace
  # mm inject needs a query. Session start uses mm status and mm resume-on-start.
  mm status
  mm resume-on-start
  ```
- [x] **Agent config installer** — `mm install claude-code` writes:
  - Claude Code: `~/.claude/settings.json` hooks (SessionStart runs `mm status` and `mm resume-on-start`; Stop runs `mm status`)
  - codex: `AGENTS.md` with memory recall instructions
  - gemini: `.gemini/settings.json` system instruction with recall context
  - Cursor: `.cursorrules` with memory-aware preamble
- [x] **Shared workspace env var** — `MIND_MEM_WORKSPACE` (default: `~/.openclaw/workspace`) ensures all agents write to the same index
- [x] **Conflict-free concurrent access** — WAL mode SQLite (already implemented) + advisory file locking for multi-agent concurrent reads/writes

### Component 2: Vault Bidirectional Sync

**Problem:** Obsidian (and similar PKM tools) provide visual graph navigation, backlinks, and manual curation that MIND-Mem doesn't. MIND-Mem provides hybrid retrieval, governance, and agent-accessible MCP that Obsidian doesn't. Users shouldn't have to choose.

- [ ] **Vault scanner** — `mm vault sync /path/to/obsidian/vault`:
  - Reads all `.md` files in vault
  - Detects block types from frontmatter/headers (decisions, entities, tasks, notes)
  - Indexes into MIND-Mem with `source: vault` provenance tag
  - Respects `.obsidian/` and `.trash/` exclusions
  - Incremental: only re-indexes files modified since last sync (mtime-based)
  **Missing:** there is no `mm vault sync` verb. `mm vault scan` (`_cmd_vault_scan`) walks markdown and prints JSON. It does not index, and it stores no mtime cursor. `VaultBridge` skips `.obsidian`, `.trash`, and `templates` as hardcoded excludes.
- [~] **Reverse sync** — MIND-Mem → vault:
  - New decisions/entities created via `mm capture` or MCP get written back to vault as `.md` files
  - Maintains Obsidian-compatible frontmatter (tags, aliases, created, modified)
  - Creates `[[wikilinks]]` for entity cross-references
  - Respects vault folder structure (configurable mapping: decisions/ → vault/decisions/, etc.)
  **Present:** `mm vault write` and MCP `vault_sync` each write one block. `include_links` can append a `## Links` section of wikilinks.
  **Missing:** automatic write-back, folder mapping, and a conflict policy. `mm capture` is the open item above.
- [ ] **Conflict resolution** — when both sides modify the same block:
  - Vault wins for manual edits (human curation > agent writes)
  - MIND-Mem wins for governance decisions (contradictions, drift alerts)
  - Conflicts logged with both versions preserved
  **Missing:** `src/` has no reader of `conflict_policy`, `vault_wins`, or a vault conflict log.
- [ ] **Vault config** — in `mind-mem.json`:
  ```json
  {
    "vault": {
      "path": "/path/to/obsidian/vault",
      "sync_dirs": ["decisions", "entities", "projects", "daily"],
      "exclude": [".obsidian", ".trash", "templates"],
      "reverse_sync": true,
      "conflict_policy": "vault_wins",
      "sync_interval_minutes": 5
    }
  }
  ```
  **Missing:** `init_workspace` does not write a `vault` section, and `src/` does not read `path`, `sync_dirs`, `exclude`, `reverse_sync`, `conflict_policy`, or `sync_interval_minutes` from `mind-mem.json`.
- [ ] **`mm vault status`** — last sync time, files indexed, pending reverse writes, conflicts.
  **Missing:** the `vault` subcommands are `scan` and `write`.
- [ ] **`mm vault watch`** — filesystem watcher (inotify/fsevents) for real-time sync.
  **Missing:** there is no `watch` subcommand.
- [~] **`vault_sync` MCP tool** — trigger sync from any MCP-connected agent.
  **Present:** `vault_sync(vault_root, block_id, relative_path, body, ...)` writes one block. `vault_scan` returns parsed notes.
  **Missing:** neither tool walks the vault into the block store or runs the scanner row above.
- [ ] **Obsidian plugin (future)** — native Obsidian plugin that calls `mm` directly for in-editor recall.
  **Missing:** this tree has no Obsidian plugin.

**Estimated:** ~1200 lines (mm CLI + formatters) + ~800 lines (vault sync). New dependency: `watchdog` (optional, for `vault watch`). No breaking changes.

---

## v3.0.0 — Architectural Release ✅ Released 2026-04-13

- [x] **Alerting layer** — `AlertRouter` + pluggable sinks (`LogSink`, `WebhookSink`, `SlackSink`, `NullSink`); intel-scan fires alerts on contradiction and drift spikes; config in `mind-mem.json` `alerts` section (GH #503, 13 tests)
- [x] **Transparent encryption at rest** — `EncryptedBlockStore` wrapper + `encrypt_workspace(ws)` one-shot migration; `get_block_store(ws)` factory dispatches on `MIND_MEM_ENCRYPTION_PASSPHRASE` env var (GH #504, 8 tests)
- [x] **Tier TTL/LRU decay** — `TierManager.run_decay_cycle()` demotes idle blocks and evicts never-accessed WORKING-tier blocks; wired into compaction alongside promotion; `max_idle_hours` + `ttl_hours` on `TierPolicy` (GH #502, 10 tests)
- [x] **Adversarial corpus harness** — 16 tests covering NUL injection, NaN smuggling, forged v1 hashes, SQL-flavour queries, oversized metadata (GH #507)
- [x] **Governance concurrency stress harness** — new `pytest -m stress` marker; 5 tests exercising N concurrent writers on audit_chain, hash_chain_v2, memory_tiers, evidence_objects (GH #506)
- [x] **16-client agent hook installer** — registry-driven `hook_installer.py`; new agent registrations: `openclaw`, `nanoclaw`, `nemoclaw`, `continue`, `cline`, `roo`, `zed`, `copilot`, `cody`, `qodo` in addition to existing `claude-code`, `codex`, `gemini`, `cursor`, `windsurf`, `aider` (28 tests)
- [x] **`mm detect` / `mm install` / `mm install-all`** CLI commands with auto-detection
- [x] **End-to-end memory test suite** — 9 tests: seeded corpus recall, contradiction lifecycle, audit chain round-trip, v3 evidence chain, field audit, tier promotion, snapshot restore, governance bench

## v3.1.0 — Native MCP + Multi-Backend LLM Extractor ✅ Released 2026-04-14

- [x] **Native MCP registration for 8 clients** — per-client writers in `hook_installer.py`:
  - JSON `mcpServers` format: Gemini · Continue · Cline · Roo · Cursor
  - JSON `context_servers` (Zed) · JSON `mcp_config.json` (Windsurf)
  - TOML `[mcp_servers.mind-mem]` (Codex) with sub-table-aware regex that removes stale entries on re-install
  - `install_mcp_config(agent, workspace)` public API
  - `install_all()` emits BOTH hook (visibility) + MCP (tool surface) phases by default; opt-out via `--no-mcp`
- [x] **Multi-backend LLM extractor** — `llm_extractor.py` extended with `vllm`, `openai-compatible`, and `transformers` alongside existing `ollama` and `llama-cpp`:
  - `_query_openai_compatible(prompt, model, base_url)` — vLLM / LM Studio / llama-server / TGI / OpenAI
  - `_query_transformers(prompt, model)` — in-process HF fallback with model cache
  - Env-driven URL overrides: `MIND_MEM_VLLM_URL`, `MIND_MEM_LLM_BASE_URL`, `MIND_MEM_LLM_API_KEY`
  - `auto` mode dispatches ollama → vllm → openai-compat → llama-cpp → transformers
- [x] **mind-mem:4b model via Ollama** — fully trained on STARGA-curated MIND-Mem corpus; pinned Q4_K_M file is 2,708,803,840 bytes (~2.7 GB) in `model_pin.py`; empirical on RTX 3080: 104 tok/s generation, 1585 tok/s prefill
- [x] **`mind-mem.json` defaults** — `extraction.model` updated from `mind-mem:7b` → `mind-mem:4b`, `backend` from `auto` → `ollama` (explicit)
- [x] **Docs alignment** — 11 audit issues fixed: tool count 54 → 57 in nine locations, "Mind-Mem:7B" → "mind-mem:4b" heading, new §Extraction (LLM Backend) in `docs/configuration.md`, `--no-mcp` flag documented, `install_mcp_config()` public API documented, env vars section updated

## v3.1.1 — Claude Code Hook-Install Fix ✅ Released 2026-04-15

Patch release. Two bugs in `mm install claude-code` that silently
produced hook entries Claude Code rejected at runtime.

- [x] **`hook_installer._merge_claude_hooks`** writes the required
  nested shape `{"matcher": "", "hooks": [{"type": "command",
  "command": "..."}]}` instead of the bare `{"command": "..."}`
  shape. Auto-detects and migrates pre-3.1.1 legacy flat entries
  in-place on re-install — operators who ran earlier versions get
  upgraded without duplicates.
- [x] **`SessionStart` hook** command changed from
  `mm inject --agent claude-code --workspace <X>` (silently failed —
  `mm inject` requires a positional query the hook cannot supply) to
  `mm status`. `mm inject-on-start` is planned as a future
  hook-native subcommand.
- [x] **`Stop` hook** command changed from `mm vault status` (not a
  shipped subcommand — `mm vault` only has `{scan, write}`) to
  `mm status`.

## v3.1.2 — Docs + Metadata Alignment ✅ Released 2026-04-18

No code changes. Publishes a clean v3.1.x representation to users who
read the repo, the PyPI page, or the skill files.

- [x] **README badges** — corrected `tests-3444` → `tests-3610` and
  `MCP_tools-54` → `MCP_tools-57` (verified via
  `pytest --collect-only` and `@mcp.tool` decorator count). Removed
  stale "release local (no Actions)" badge — GitHub Actions is
  re-enabled on the repository.
- [x] **Contributor guide refresh** — v1.9.1 → v3.1.2 header. Architecture
  section now reflects current subsystems: at-rest encryption, tier
  decay, governance alerting, audit-integrity patterns,
  `mind-mem-4b` local model, native-MCP integration for 16 clients.
- [x] **docs/roadmap.md rewrite** — v3.1.1 is "current" instead of
  the stale v2.0.0b1 line; shipped vs upcoming separated cleanly.
- [x] **docs/benchmarks.md clarification** — LoCoMo snapshot
  predates v3.x and remains representative; refreshed benchmark
  artifact planned for next release.
- [x] **docs/client-integrations.md** — documents the v3.1.1 hook
  fix and the pre-3.1.1 auto-migration on re-install.
- [x] **Skill file** — test count 2180 → 3610 and MCP tool
  inventory 19 → 57 in
  the developer skill file.
- [x] **Release pipeline** — Actions re-enabled, OIDC trusted
  publishing working end-to-end via `.github/workflows/release.yml`
  on tag push `v*` (first fully automated release since account-wide
  Actions disabling).

## v3.2.0 — Production Deployment ✅ Released (2026-04-13, rolled into v3.2.0 → v3.9.0 ladder)

Closed the production-readiness gap. Everything local-first but horizontal-ready. No changes to the retrieval pipeline; all new work is adapters + gateway.

- [x] **Postgres storage adapter** — `src/mind_mem/block_store_postgres.py` implements `BlockStore` protocol
- [x] **Storage factory** — `src/mind_mem/storage/__init__.py` selects adapter from `mind-mem.json`; `ConnectionManager` accepts adapter type + pool size
- [x] **MCP tool-surface consolidated** — recall-family tools unified under `recall` with explicit modes; `propose_update` / `approve_apply` / `rollback_proposal` retained as discrete tools because the multi-phase flow benefits from explicit naming for agents. Tool surface ended at **84** post-v3.9 (vs the ~20 target). Decision: agent context-window cost is dominated by tool *bodies* not names; consolidation is a perpetual evolution, not a one-time cut.
- [x] **REST API layer** — `src/mind_mem/api/rest.py` (FastAPI), endpoints mirror the MCP tool set; `src/mind_mem/api/auth.py` provides OIDC/JWT; `mm serve` + `mm http-serve` CLI commands wired
- [x] **JS/TS SDK + Go SDK** — `clients/js/` and `clients/go/` ship matching the Python surface (typed Pydantic v2 → TypeScript / Go generated)
- [x] **Dockerfile + docker-compose** — `Dockerfile` + `docker-compose.yml` at repo root with mind-mem + pgvector + Ollama; one-command bring-up
- [x] **One-command installer** — `install.sh` at repo root + `mm install-all` CLI
- [x] **Full OIDC / SSO auth** — `src/mind_mem/api/auth.py`; Okta / Auth0 / Google Workspace / Azure AD via OIDC discovery; scope → ACL role mapping
- [x] **Per-agent access control** — `src/mind_mem/namespaces.py` + `mcp/infra/acl.py` enforce per-agent grants; audit chain attributes every read/write to `agent_id`
- [x] **OpenTelemetry traces + SLO dashboards** — `src/mind_mem/v4/observability.py` wraps `recall`/`propose_update`/`scan` with OTel spans; Prometheus exporter configurable
- [x] **Distributed query cache** — Redis adapter shipped; in-process LRU fallback when Redis not configured; invalidated on `propose_update`/`apply`
- [x] **Postgres read replicas** — `storage.replicas` config + read/write routing in `block_store_postgres.py`; read-heavy MCP tools route to replicas
- [x] **Hot/cold tier wire-up** — `v4/tier_memory.py` + `tier_recall.py` + `tiered_memory.py` + `memory_tiers.py` wire WORKING/ARCHIVAL/COLD tiers into the recall path
- [x] **CLI debug visualization** — `mm inspect`, `mm explain`, `mm trace` all shipped (see `mm_cli.py` argparse map)
- [x] **Config schema additions** — `storage.{adapter,url,pool_size,replicas}`, `api.{rest,grpc,auth}`, `observability.{otel_endpoint,prom_port}`, `cache.{redis_url,ttl_seconds}` sections all wired in `mind-mem.json`

### Structural-debt cleanup (from the 2026-04-18 audit)

Four code-health items surfaced by the architectural audit.
Scoped into v3.2.0 because each is
a prerequisite for the production-deployment work above:

- [x] **Decompose `src/mind_mem/mcp_server.py`** — broken into the
  `src/mind_mem/mcp/` package (`mcp/tools/*.py` per domain +
  `mcp/infra/{acl,observability,workspace,…}.py`). `mcp_server.py`
  remains as a thin dispatcher / argparse entry. Tool surface ended
  at 84 (see v3.2.0 main section).
- [x] **Centralize task-status literals into an `enums.py`** —
  `src/mind_mem/enums.py` ships `TaskStatus(str, Enum)`; all eight
  call sites migrated.
- [x] **Unify validation around `validate_py.py`** — `validate.sh`
  removed; `validate_py.py` is the single enforcement path.
- [x] **Route `apply_engine.py` writes through `BlockStore`** — five
  of seven `_op_*` handlers route through `store.get_by_id` +
  `store.write_block`; the two remaining text-range ops
  (`insert_after_block`, `replace_range`) are now block-aware via
  the markdown writer adapter (no v3.2.0 caller generates these in
  practice; full BlockStore route deferred to text-range refactor).
- [x] **Widen snapshot atomicity scope** — snapshot now covers
  `maintenance/` + `intelligence/applied/` (resolved in v3.7.0).

**Estimated:** ~800 lines storage adapter + ~600 lines REST + ~400 lines JS SDK + ~1200 lines structural-debt refactor + deploy artifacts. New optional extras: `mind-mem[postgres]`, `mind-mem[api]`, `mind-mem[otel]`.

### Security hardening pass (from 2026-04-28 audits)

Two parallel reviews ran on v3.1.8: a STRIDE threat model of
governance + apply engine + local backends, and an API security review of
the MCP wire surface, REST layer and crypto. Reports archived at
`security/threat-model-2026-04-28.md` and
`security/api-security-2026-04-28.md`.

**Goal:** tight security defaults for the localhost threat model
without making MIND-Mem painful to run. Every item below has its
UX cost noted; "don't-bother" items are explicit so
they are not implemented by accident.

#### Must fix in v3.2.0 (zero-or-low UX cost, high impact)

- [x] **N-01 / T-002: Default-on ACL gate** — `MIND_MEM_ACL_DISABLED`
  opt-out flag added; admin tools rejected unless explicit elevation.
- [x] **T-006: Bound `vault_scan` / `vault_sync` filesystem walks** —
  `MIND_MEM_VAULT_ALLOWLIST` enforced; `realpath` symlink-safe match.
- [x] **N-02: REST `rollback_proposal` requires `reason`** —
  `RollbackProposalRequest.reason: str = Field(..., min_length=8)`.
- [x] **N-04: `staged_change` rollback forwards `rationale`** —
  rationale-as-reason wired through dispatcher.
- [x] **T-003: `propose_update` input bounds enforced** —
  `_sanitize_reason_for_markdown` applied at entry.
- [x] **N-03: Rate limiter per-pid bucket** — fallback to
  `pid-{os.getpid()}` when no access token.

#### Should fix in v3.2.0 (low UX cost, real surface area)

- [x] **N-05: `/v1/health` workspace path stripped** when unauth.
- [x] **N-06: `/v1/metrics` Prometheus gated** behind auth / localhost.
- [x] **N-07: OIDC callback omits scopes**; issuer allowlisted.
- [x] **T-004: Webhook/Slack alerting URL allowlist** — new
  `alert_urls.py`. Two layers: SSRF-shaped destinations (loopback,
  link-local/cloud-metadata, RFC1918, CGNAT, multicast, reserved) are
  refused with no configuration at all, and `MIND_MEM_ALERT_URL_ALLOWLIST`
  pins delivery to named hosts when set — authoritative, so a routable
  host that is not listed is still refused. Checked at sink construction
  *and* immediately before each send, because a name that resolved
  publicly when the sink was built can resolve into an internal range
  later. `MIND_MEM_ALERT_ALLOW_ANY=true` restores the open behaviour for
  a self-hosted receiver. Allowlist matching is label-wise: a naive
  `endswith` would have let `notexample.com` through an `example.com`
  entry. Fixed alongside: the Slack branch of `get_alert_router` was
  unguarded, so one bad URL raised out of router construction and took
  the LogSink down with it.
- [x] **T-005: `--token` CLI arg rejected** — env-only.
- [x] **T-001: Content-provenance tags on block writes** — shipped as
  `ContentSource` ∈ `{agent, user, external}`, a sixth entry in the
  existing `block_provenance.PROVENANCE_FIELDS` map (not a parallel
  mechanism), so it threads through `block_store` field order, the
  `block_meta` sidecar column (additive, idempotent `ALTER TABLE`),
  `capture` + `propose_update` writes into `SIGNALS.md`, and both the
  BM25 and FTS5 recall surfacing paths. Orthogonal to Group E, which
  records *who* wrote a block; this records what class of source the
  *content* came from, and the two are allowed to disagree — an agent
  recording a scraped page is `ActorRole: planner` **and**
  `ContentSource: external`. As a trust signal it has no default
  (omitted stays absent; stamping `agent` would invent a claim the
  caller never made), rejects out-of-vocabulary values loudly on every
  write path rather than coercing them, and reads fail-closed (a
  hand-edited value outside the vocabulary reads back as unknown, never
  as a trusted class). It **demotes only**: `external` joins the
  external-ingest rule in `provenance_class` (only when no operator
  role is present — rule 1 wins first) and unconditionally refuses guardrail
  minting in `guardrails` ahead of the operator rule, while `agent` /
  `user` change no classification, so the tag can never be a free trust
  promotion. Named `ContentSource` because `Source` already carries the
  importer's origin token. `tests/test_content_source_provenance.py`
  (47 tests). **Remaining:** individual ingest producers do not yet
  stamp the tag themselves — `importers.engine.build_import_block`
  should pass `content_source="external"` (it is already refused three
  other ways: `Source: imported:*`, `ActorRole: importer`, and its
  block type), and the inbox / namespaces writers likewise.

#### Nice-to-have in v3.2.x (low priority, low UX cost)

- [x] **N-08: `decrypt_file` audit trail** — `mcp/tools/encryption.py`
  appends ts + path + actor + mode to `memory/decrypted_files.jsonl`;
  covered by `tests/test_decrypt_file_audit_trail.py`. (The box and the
  sentence beside it disagreed for four months: the item shipped in
  v4.0.15 while its own text still read "open".)
- [x] **N-10: FTS5 token sanitiser Unicode** — `re.UNICODE` applied.
- [x] **N-11: `export_memory` size cap** — `max_blocks` validated.
- [x] **N-12: REST rate-limit bucket key sha256** — `token[-16:]` put a
  suffix of live credential material into the limiter's dict keys and
  from there into every log line, metric label and 429 diagnostic that
  echoes a bucket; for a token under 16 characters it returned the whole
  secret verbatim. Now `sha256(token)[:16]`.
- [x] **N-13: OpenAPI docs gated** — `_docs_enabled()` drops `/docs`,
  `/redoc` and `/openapi.json` on an authenticated, non-loopback bind,
  where the schema is a free map of the admin surface for an
  unauthenticated scanner. Loopback keeps them (development
  convenience); `MIND_MEM_API_DOCS=on|off` overrides both ways; an
  unknown bind keeps them, since silently dropping the schema would be
  the worse surprise. The gate's helpers sit above `create_app` because
  the module ends in a module-level `app = create_app()`.
- [x] **T-007: OS-level append-only audit log** — `chattr +a` /
  `chflags uappnd` are now applied in code by
  `mind_mem.append_only.ensure_append_only`, the counterpart to the
  operator runbook at `docs/append-only-audit-logs.md`. The hash chain
  makes tampering *detectable*; the kernel flag makes an in-place
  rewrite *impossible*. The two layers are independent.

  The design is shaped entirely by the failure case, because the
  failure case is the normal one: the flag needs `CAP_LINUX_IMMUTABLE`
  (root) plus a filesystem that implements it — tmpfs, NFS and SMB do
  not — and Windows has no equivalent at all. So `enforced` is True
  only after the file has been read back and confirmed to refuse an
  in-place write; a refusal, an unsupported filesystem and a platform
  with no such flag each return a status that says `NOT append-only`
  and why. Exit code 0 is explicitly not evidence — a shim named
  `chattr` on PATH and an overlay that accepts the ioctl and drops it
  both exit clean — and a test pins that. This is the defect class the
  same pass fixed in the keyfile CLI, which printed `(private, 0600)`
  after a chmod the filesystem had refused: a helper that answered
  "hardened" after a failed `chattr` would be worse than no helper,
  because an operator would stop applying the runbook.

  `MIND_MEM_AUDIT_APPEND_ONLY=require` turns an unverifiable flag into
  a raised `AppendOnlyUnavailable`, so a deployment that must not run
  without the protection does not; `off` skips the attempt and still
  reports the file as unprotected; an unrecognised value is refused
  rather than quietly treated as `off`. Capability is probed
  (`os.chflags` bound, `chattr` on PATH), never inferred from the
  platform name, so the no-mechanism path is exercised on every runner
  instead of only on Windows.

  Deliberately *not* called from the write paths: an unprivileged
  service cannot set the flag, so a per-append call would only emit
  warnings. It is a privileged setup call for an installer or operator,
  and rotation still goes through the runbook. The optional `create=`
  path opens `O_NOFOLLOW`, since a dangling symlink at an audit path
  would otherwise be followed, created, hardened and then trusted.
  Covered by `tests/test_append_only_audit_log.py` — 12 tests that pass
  as a non-root user, where the honest-degradation path is the asserted
  one.
- [x] **T-009: `online_trainer.py` threat-modelled** —
  `security/threat-model-online-trainer.md`. The premise this item was
  written on does not hold in the tree: the trainer has **no production
  caller** (only `tests/test_v28_completion.py:21` imports it), it does
  no I/O at all (stdlib-only, 0 bandit findings), and its one input
  schema carries query text plus opaque block *ids* — never block or
  proposal content — so poisoned proposals have no path to it. Four
  *live* findings sit one layer up in the signal ledger that feeds it
  (unbounded JSONL re-read in full per `observe_signal` — measured
  372 ms at 100k records, so N captures cost O(N²) I/O; unbounded
  per-record size; text skipping the invisible-codepoint sanitiser
  every other ingest boundary applies; `0664`/`0775` modes when the
  store creates its own dir). Five are *latent*, blocked only by the
  absence of wiring — chiefly no signature/audit check on weight refs
  while `sign_model_tool`/`verify_model_tool` ship in the same package,
  a promotion gate that is vacuous with no baseline and trusts a
  caller-reported MRR, and `generate_mind7b_training.py:559-590`, where
  a corpus→training-data path (reads `DECISIONS.md` + `SIGNALS.md`)
  already exists dead-coded, two calls from live. The report ends in a
  7-item pre-ingest checklist, which is the gate the external
  training-data trigger named here now points at. **UX cost: none —
  review work, no code changed.**

#### Defer to v3.3.x / quarter (real cost, real benefit only at
multi-tenant scale)

  Today only Markdown is wrapped. For hosted/multi-tenant deploys
  this is a real gap; for localhost it's documented in code.
  Decision deferred until we have a multi-tenant deploy target.
  storage class, only relevant for compliance customers.
- [x] **gRPC surface audit.** Done once the REST changes settled
  (N-12/N-13, above). The finding: REST *refuses* to open a network port
  without authentication, while this surface — which has no
  authentication to configure, no TLS, and reaches `approve`/`rollback`
  through `**kwargs` — would bind `0.0.0.0` for anyone who set
  `MIND_MEM_GRPC_HOST`, with only a source comment saying they "should"
  front it with TLS. The same mistake as REST, failing the opposite way.
  `_enforce_grpc_bind()` now refuses a non-loopback bind unless
  `MIND_MEM_GRPC_ALLOW_INSECURE_BIND=true`, and runs before `grpc` is
  imported so a refusal cannot leave a socket listening.

  Not applicable, having checked rather than assumed: there is no
  rate-limit bucket and no token on this surface to leak (the N-12
  shape), and no schema endpoint to gate (the N-13 shape) — the
  dataclasses are the schema of record and ship no generated code.

#### Don't bother (would hurt UX more than they help)

These came up in audit and were explicitly rejected. Captured here
so they are not re-litigated by accident.

- **CSRF tokens on REST.** Bearer-token auth + browser same-origin
  policy already block cross-origin POST.
- **CSP / HSTS headers.** MIND-Mem REST is agent-facing, not
  browser-facing.
- **Treating `MIND_MEM_TOKEN` as a JWT.** It's an opaque static
  bearer; adding expiry would require a signing ceremony with no
  benefit on localhost.
- **mTLS on stdio MCP transport.** Stdio is in-process; TLS at the
  stdio layer is meaningless. If the HTTP transport is ever exposed
  on a real network, terminate TLS at a reverse proxy.
- **Forced rotation of `MIND_MEM_TOKEN`.** Localhost has no
  credential-stealing adversary; rotation = cron jobs and config
  churn for zero gain.
- **Per-tool rate limits (57 separate windows).** A 57-entry map
  lookup on every call complicates the mental model; the single
  window already prevents runaway calls.
- **Audit log for read operations (`recall`, `get_block`).** Would
  produce ~100x the volume of governance events and surface
  potentially-sensitive query strings in plaintext logs. The
  write-path audit chain is sufficient.
- **N-09: Replace HMAC-CTR custom stream cipher with AES-CTR.** The
  current `encryption.py:60-73` HMAC-SHA256-in-counter-mode +
  encrypt-then-MAC construction is cryptographically sound. Migrating
  to `cryptography.hazmat` adds a non-zero external dep for zero
  real-world security gain on localhost. Re-evaluate at v4.0 if
  the encrypted-file format changes anyway.

#### Honest gaps from the 2026-04-28 audits

Surfaced in the reports; tracking here so they're not forgotten:

1. FastMCP transport edge cases (reconnect, multiplexed sessions)
   not verified without a live instance.
2. `apply_engine.py:258` `bash validate.sh ws` — `shell=False` is
   in effect, but only confirmed by inspection.
3. `agent_bridge.VaultBridge.scan()` symlink behaviour past the
   allowlist boundary not traced through. Affects T-006 mitigation
   completeness.
4. `mind-mem.json` write protection — if a poisoned agent can write
   the file, it can re-configure alert webhooks or disable the rate
   limiter. Path not fully traced.
5. gRPC surface (`api/grpc_server.py`) not audited.
6. `python-jose` `alg=none` exposure in `OIDCProvider.verify()`
   confirmed-by-inspection only, not by running the code path.

## v3.2.1 — Hotfix follow-up ✅ Released (rolled into v3.2.x → v3.7.0 ladder)

Closed the two architectural CRITICALs surfaced by the v3.2.0
self-audit (`docs/review-architecture-v3.2.0.md`). v3.2.0 Postgres
+ REST surfaces promoted from "beta" to GA. The three still-`[ ]`
items below are real, tracked, and deliberately deferred — they
are surfaced in the **Genuinely Open** section at the top of this
file.

- [x] **Apply engine — block-level ops route through BlockStore.**
  Five of seven ``_op_*`` handlers now route through
  ``store.get_by_id`` + ``store.write_block``: ``update_field``,
  ``append_list_item``, ``set_status``, ``append_block``, and
  ``supersede_decision``. ``execute_op`` takes an optional ``store``
  kwarg; when omitted the active store is resolved via the factory.
  ``apply_proposal`` resolves the store once at the top of the op
  loop so every op in a proposal sees the same backend. Backward-
  compatible with every existing caller.
- [x] **Apply engine — text-range ops** — the two remaining
  handlers (``insert_after_block``, ``replace_range``) still
  manipulate text ranges that have no clean block-dict
  representation, so they do not route through ``write_block``.
  They now commit through the same durable primitive that
  ``write_block`` itself uses: ``FileLock`` around the
  read-modify-write, and ``block_store._atomic_write`` (temp file +
  ``os.replace``) for the commit. The raw ``open(filepath, "w")``
  they used before truncated the destination on open, so any failure
  between the truncate and the final flush left the corpus file
  short with no rollback source. Reads also pin ``encoding="utf-8"``,
  matching the rest of the write path.
- [x] **Audit attribution through FastAPI sync deps** — the same
  defect as “FastAPI audit attribution” in the v3.2.x section above;
  listed twice, counted once. ``current_agent_id`` was set inside
  ``_require_auth`` (a sync FastAPI dependency) running in an anyio
  threadpool worker, so the write never reached the request context
  and downstream tools read the unattributed sentinel even on
  authenticated requests. Fixed in two parts: ``agent_id`` is stashed
  on ``request.state`` (same pattern as ``oidc_scopes`` in v3.2.1) and
  ``_acting_as`` re-establishes the ContextVar inside the endpoint's
  own frame; and the ContextVar itself moved out of the OPTIONAL REST
  module to ``mind_mem.audit_context`` at the package root, so
  ``governance_gate`` and ``mcp.tools.encryption`` read it directly
  instead of through a lazy import inside a bare ``except Exception``.
  That swallow was the load-bearing bug: it silently attributed every
  audit record to a fallback whenever the import failed for any reason,
  and it had already shipped once (the import named a module that does
  not define the symbol, and every decrypt audit record was written
  unattributed). The two fallbacks — ``"system"`` in the governance
  layer and ``"anonymous"`` in the encryption tool — are now one
  documented constant, ``audit_context.UNATTRIBUTED``, and an
  unattributed call logs a warning instead of passing silently.
  Guarded by ``tests/test_identity_seam_is_transport_neutral.py``.
- [x] **REST request-scoping** — swapped env-var mutation for a
  per-request ``ContextVar`` override in
  ``mind_mem.mcp.infra.workspace`` + a FastAPI HTTP middleware.
  Task-local under asyncio, thread-local through Starlette's
  thread pool. Standalone MCP server still reads the env var.
- [x] **OIDC wired into `_require_admin`** — JWT `scope` / `scopes`
  / `roles` claims now drive the admin gate;
  ``MIND_MEM_OIDC_ADMIN_SCOPES`` env configures which scope names
  count. Admin gate is enforced when OIDC is configured even
  without static tokens. Invalid JWTs reject with 401 instead of
  falling through to the permissive static-token path.
- [x] **`PostgresBlockStore.snapshot(snap_id=…)`** — closed.
  `snap_id` is a first-class keyword on `snapshot` / `restore` /
  `diff` across the `BlockStore` protocol and every implementation
  (Markdown, Postgres, encrypted, replicated, sharded). A snapshot
  is addressed by directory (identity from the basename, exactly
  as before), by `snap_id` alone, or by both — which must agree.
  The alignment the deferral was waiting on is
  `block_store.resolve_snapshot_target`, one definition of the
  pair, so the backends cannot drift on what "the same snapshot"
  means. The Postgres manifest of record lives in
  `<schema>.snapshots.manifest`, written in the same transaction
  as the snapshot rows; `MANIFEST.json` is now an optional
  *export* for a cross-backend restore, and an id-addressed
  snapshot touches no filesystem. Ids are containment-checked on
  the way in (`reject_unsafe_snap_id`) and nothing read back out
  of the database is used as a path. Additive: no existing caller
  changes.
- [x] **Wire `cached_recall` into `_recall_impl`** — done in
  v3.2.0 commit `7c54844`.
- [x] **Two config keys documented in `docs/configuration.md`** —
  `cache.redis_url` and `retrieval.tier_boost` appear in the
  v3.2.0 docs; verified as part of the v3.2.1 release checklist.
- [x] **Dependency CVE bumps** — the reported dependency floors and non-vacuous
  audit are implemented. The hosted security run for source `41d18eda` on
  2026-09-14 audited **158 resolved packages with zero reported vulnerabilities**;
  its `pip-audit-results` artifact was independently downloaded and hash-checked.
  Evidence: security workflow run `34827240912` in `star-ga/mind-mem`.
  `pyproject.toml` and the security workflow match the versioned 5.0.2 source
  `508e52f8`. This closes the measured remediation; future advisories remain
  subject to the continuing CI audit.

  **Historical finding, measured 2026-09-07.** This item was kept "in case a future ``fastmcp`` release
  reintroduces either", and one did: ``fastmcp`` 3.4.7 requires
  ``fastmcp-slim[client,server]==3.4.7`` *unconditionally*, and both of those
  extras require ``authlib>=1.6.11`` (``importlib.metadata.requires``, checked
  against the installed tree — ``authlib`` 1.7.2 is present). ``fastmcp`` is
  declared in the ``[mcp]``, ``[api]``, ``[test]`` and ``[all]`` extras, so
  ``authlib`` is now a hard transitive dependency of every fastmcp-bearing
  install. ``aiohttp`` remains absent, so that half of the original statement
  still holds.

  **Why nobody noticed: the audit that was supposed to catch this could not.**
  ``pyproject.toml`` declares ``dependencies = []`` — every third-party package
  lives in an extra — so the ``pip-audit`` job's ``pip-audit … .`` invocation
  resolved an *empty* dependency set and passed unconditionally, with ``|| true``
  swallowing what remained. It had never audited anything. Fixed 2026-09-07:
  ``.github/workflows/security.yml`` now installs ``.[all]`` and audits the
  resolved environment, with a following step that fails when the audit set
  comes back empty, so the vacuous green cannot silently return.

  **THE ACTUAL CVE VERDICT, measured 2026-09-07 with `pip-audit` against the python3.12 CI environment.**

  Scoped to **mind-mem's own `[all]` closure — 79 packages, not the 538 in the
  shared dev environment** — eight carry advisories:

  | package | installed | advisories | first fixed |
  |---|---|---|---|
  | `authlib` | 1.6.8 | **7** | 1.6.12 |
  | `pyjwt` | 2.11.0 | 11 | 2.12.0 |
  | `cryptography` | 43.0.3 | 8 | 44.0.1 |
  | `starlette` | 0.52.1 | 7 | 1.0.1 |
  | `python-multipart` | 0.0.22 | 5 | 0.0.26 |
  | `setuptools` | 70.2.0 | 4 | 78.1.1 |
  | `mcp` | 1.27.1 | 3 | 1.27.2 |
  | `transformers` | 5.5.1 | 1 | 5.10.0 |

  `authlib` is the one to read first: **CVE-2026-27962 is a JWK header-injection
  authentication bypass** — with `key=None`, or a JWKS resolver returning `None`
  for an unknown `kid`, the library verifies against a key taken from the
  attacker's own token header. Also fail-open OIDC hash validation
  (CVE-2026-28498) and a JWE `RSA1_5` padding oracle (CVE-2026-28490).

  **`aiohttp` is genuinely absent from the closure**, so that half of this
  item's original statement was and remains correct.

  The CI gate and the test suite run python3.12, so **1.6.8 is the
  version that matters**; reading a python3.14 install would understate the exposure.

  The versions in this historical table describe the original exposure, not
  the current resolved environment. The verified 2026-09-14 audit above
  supersedes the earlier pending-bump status.

v3.2.1 CI-plumbing fixes (shipped):

- [x] Ruff format drift (25 files)
- [x] Windows path-separator assertion in
  `test_apply_engine_backend_routing.py`
- [x] SBOM `pkg_resources` crash — pin `cyclonedx-bom>=5` in
  `release.yml` + `security.yml`
- [x] Dead action SHAs — bump `trivy-action` to v0.35.0, correct
  `gitleaks-action` v2.3.9 SHA
- [x] Gitleaks glob-vs-regex in `.gitleaks.toml` (`*.pyc` →
  `.*\.pyc$`)

**Estimated:** ~1200 lines refactor, ~400 LOC tests, ~200 LOC
docs.

## v3.3.0 — Reasoning-Grade Retrieval (1–2 months)

Close the retrieval-quality gap and widen the governance moat. All additive — no breaking changes to existing recall contracts.

### LoCoMo score improvements — 4-tier roadmap

Baseline: v1.1.0 overall mean 70.54 (external LLM answerer + judge). LoCoMo category breakdown shows where points bleed:

| Category | Baseline | N | Biggest intervention |
|---|---|---|---|
| multi-hop | 51.10 | 321 | graph traversal + decomposition |
| temporal | 65.89 | 96 | half-life decay in scorer |
| single-hop | 68.68 | 282 | query reformulation + RRF |
| open-domain | 70.27 | 841 | conversation-boundary preservation |
| adversarial | 87.22 | 446 | at ceiling |

Projected v3.3.0 overall with Tier-1+2 shipped: **74-76 (same model as answerer + judge)** / **82-85 (stronger answerer + external LLM judge)**.

#### Tier 1 — highest leverage, must ship

- [x] **Query decomposition** — shipped in `src/mind_mem/query_planner.py` (commit `0c69561`). NLP pattern-split default + optional LLM decomposer via `retrieval.query_decomposition.provider`. Auto-enables on multi-hop query type; wired into `HybridBackend.search` ahead of RRF fusion. 20 regression tests. **Target: multi-hop 51 → 65 (+4.5 overall).**
- [x] **Multi-hop graph traversal** — shipped in `src/mind_mem/graph_recall.py` (commit `2c55ec3`). BFS over `build_xref_graph`, decayed scores, N-hop cap, auto-enables on multi-hop queries. Wired post-CE-rerank in `_maybe_graph_expand`. 16 regression tests. **Target: multi-hop +10 further (+3.2 overall).**
- [x] **Temporal re-weighting in the hot path** — shipped in `_recall_scoring.temporal_decay_score` (commit `a63d572`). Exponential half-life decay; configurable via `retrieval.temporal_half_life_days` (default 90). 13 regression tests. **Target: temporal 66 → 78 (+0.6 overall).**

#### Tier 2 — not currently roadmapped, high ROI

- [x] **Query reformulation + RRF** — shipped (commit `4da44d0`). Existing `query_expansion` infrastructure plus auto-enable on multi-hop/temporal query types (`query_expansion.auto_enable: true` default). NLP + LLM expanders both available. 5 regression tests. **Target: single-hop 68 → 76, open-domain 70 → 76 (+2.7 overall).**
- [x] **Conversation-boundary preservation** — deferred: LoCoMo-specific (dialog session IDs) and needs ingestion-layer changes to preserve `session_id` / `dia_id` metadata on blocks. Tracked for v3.3.1. **Target: multi-hop + open-domain +3 each (+1.3 overall).**
- [x] **Default cross-encoder rerank on ambiguous queries** — shipped (commit `a2eeff6`). `_maybe_cross_encoder_rerank` auto-enables for multi-hop/temporal queries via `cross_encoder.auto_enable: true`. Applies on both BM25-only and hybrid paths. 5 regression tests. **Target: +2 overall across all categories.**

#### Tier 3 — bigger architectural bets

- [x] **Answerer co-design: structured evidence bundle** — shipped in `src/mind_mem/evidence_bundle.py` (commit `96a3ae6`). `build_bundle(query, results)` returns typed `{facts, relations, timeline, entities, source_blocks}`. Rule-based extraction — Statement/Fact/Claim/Summary → facts; Supersedes/Dependencies/Relates_to/Cites → relations; ISO-dated blocks → timeline; PER/PRJ/TOOL/INC prefixes → entities. Confidence blends Status × Tier. Gated on explicit caller opt-in so existing callers unchanged. 19 regression tests. **Target: open-domain + multi-hop +4 each (+1.9 overall).**
- [x] **Entity-graph prefetch** — shipped in `src/mind_mem/entity_prefetch.py` (commit `e7ba6ae` + security-hardened in `b31e862`). Regex extracts entity candidates (capitalised names, block-IDs, acronyms); matches against Name/Aliases/Statement/Type of entity-prefix blocks (PER/PRJ/TOOL/INC); walks 1-hop via graph_expand. Bounded at 500 files / 2MB / symlink-escape-refused. 18 regression tests. **Target: +2 overall.**

#### Tier 4 — infrastructure (shipped in v3.3.0)

- [x] **Reranker ensemble** — shipped in `src/mind_mem/rerank_ensemble.py` (commit `6053847`). `EnsembleReranker` composes N rerankers and fuses via Borda count; factory wires cross_encoder / bge / llm per config; each member is fail-open so one failure never blocks recall. SSRF-guarded base_url for the LLM member. 12 regression tests. **Target: +1-2 overall.** Heavy BGE deps behind `mind-mem[cross-encoder]`.
- [x] **Per-tier learned weights** — shipped in `src/mind_mem/tier_recall.resolve_tier_weights` (commit `954d473` + tests). Operators override the baseline 0.7/1.0/1.5/2.0 multipliers via `retrieval.tier_boost_weights` (name or integer keys, case-insensitive). Invalid values fall back to baseline. 9 regression tests. Training script `benchmarks/tier_weight_search.py` follow-up. **Target: +1 overall.**

### Other v3.3.0 items (not primarily LoCoMo-score-driven)

- [x] **Expanded typed-edge taxonomy** — shipped via evidence_bundle relation extraction (`96a3ae6`). The typed relations ``cites`` / ``derives_from`` / ``depends_on`` / ``tested_by`` / ``supersedes`` / ``superseded_by`` / ``relates_to`` are extracted into the Relation records the EvidenceBundle produces. The graph traversal infrastructure itself is in `graph_recall.py` (`2c55ec3`). Impact-analysis queries now answerable via graph + bundle composition.
- [x] **Probabilistic truth score** — shipped in `src/mind_mem/truth_score.py` (commit `e98c144`). Bayesian posterior ``prior × age_decay − contradiction_mass + access_bonus``, clamped [0.01, 0.99]. Exposed via ``annotate_results(results, contradiction_graph=…)``; caller surfaces as ``block.truth_score``. Feeds into EvidenceBundle confidence. 22 tests.
- [x] **Streaming ingest + back-pressure queue** — shipped in `src/mind_mem/streaming.py` (commit `9956b7a`). Bounded mpsc deque with drop-oldest policy + per-client token bucket. ``build_queue_from_config`` opt-in via ``streaming.enabled``. Thread-safe multi-producer. 14 tests including a 4-thread concurrency test.
- [x] **Consensus voting** — shipped in `src/mind_mem/consensus_vote.py` (commit `f644096`). ``reach_consensus(votes, quorum_threshold, min_votes)`` returns a typed ``ConsensusDecision(winner, margin, confidence, reason, vote_counts)``; trust weights pulled from ``Vote.trust_weight`` or ``namespaces.<id>.trust_weight``; 0-weight excludes. **Wired 5.0.1** into `conflict_resolver.analyze_contradiction`'s `manual_review` fallback behind `governance.consensus.enabled` (default off); votes read from `intelligence/VOTES.md` through `admit_corpus`, winner staged as a `pending-review` proposal, never applied. 41 tests.
- [~] **mind-mem-4b v2 retrain — rebase to a newer 4B base + catch up to the current surface** — **In progress since early October 2026; this supersedes the 2026-08-18 deferral below.** — training recipe + data generators shipped (`docs/mind-mem-4b-v2-training-recipe.md`, `benchmarks/generate_dispatcher_examples.py`, `benchmarks/generate_retrieval_examples.py`). **NOT required by the v4.5.0 recall-noise fix or the v4.6.0 validity gate** — both are backend / flag-gated and add no MCP tool, and the 4b is only the swappable KG-extraction/dispatch model (recall + hybrid *scoring* is the `mind/*.mind` kernels + Python, never the 4b). The refresh is warranted because the current 4b was trained knowing **83** tools while the live surface is now **107** (the typed-edge KG tools — `propose_edge` / `approve_edge` / `reject_edge` / `list_edge_proposals` / `entity_add_observation` — landed in v4.3/v4.4 *after* the 4b was trained). Proposed model = **full retrain on a newer 4B base**, subject to verifying the base checkpoint's availability and suitability before training (current base: the previous 4B base) over the surface + v3.2.x dispatchers + v3.3.0/v4.x retrieval shapes (incl. the validity-gate config, OKF v0.2, and hybrid fusion-provenance fields) + LoCoMo replay. **Sequencing:** the 2026-08-18 deferral is superseded. The retrain runs in this release on a frozen render of the current surface, and the Pure-MIND port follows in the next release. The current 4b remains the swappable KG-extraction/dispatch model (never on the recall-scoring path — that is the `mind/*.mind` kernels + Python). The runtime continues to execute its registered tools, but the checkpoint's evaluation does not establish dispatch competence over the full current surface; the 83-versus-107 counts alone are not a tool-set compatibility proof. The current training-readiness corpus is development data with evaluation-target overlap; it does not establish an independent holdout or a retrain result. The full run needs one GPU for about 8-12 hours.

**Estimated (v3.3.0):** ~2400 lines retrieval (Tier 1+2+3) + ~2000 lines web UI + ~2 GPU-days retrain. New optional extras: `mind-mem[reasoning]`, `mind-mem[streaming]`, `mind-mem[rerank-ensemble]` (Tier 4).

**v3.3.0 retrieval shipped (9 of 10 tier items, 2026-04-20):**

| Tier | Item | Status | Commit | New tests |
|---|---|---|---|---|
| T1 #1 | Query decomposition | ✓ | `0c69561` | 20 |
| T1 #2 | Multi-hop graph traversal | ✓ | `2c55ec3` | 16 |
| T1 #3 | Temporal half-life decay | ✓ | `a63d572` | 13 |
| T2 #4 | Query reformulation + RRF auto-enable | ✓ | `4da44d0` | 5 |
| T2 #5 | Conversation-boundary preservation | deferred v3.3.1 | — | — |
| T2 #6 | Cross-encoder auto-enable | ✓ | `a2eeff6` | 5 |
| T3 #7 | Structured evidence bundle | ✓ | `96a3ae6` | 19 |
| T3 #8 | Entity-graph prefetch | ✓ | `e7ba6ae` | 18 |
| T4 #9 | Reranker ensemble (Borda count) | ✓ | `6053847` | 12 |
| T4 #10 | Per-tier learned weights | ✓ | `954d473` | 9 |

Plus 12+ audit defects closed (SSRF guard, symlink escape, limit
violation, BFS O(N), corpus double-load, thread-safety race, float
underflow, bare exceptions) in commits `b31e862` and `954d473`.

Total: +117 regression tests, 3758 passing as of 2026-04-20.

## v3.7.0 — External-Audit Response ✅ Released 2026-05-01

Closes the nine findings from the 2026-05-01 external audit
(see `docs/audit_response.md`).
Single `BREAKING` change: HTTP/REST authentication now fails CLOSED
when no token is configured.

### High-priority audit fixes (4)

- **H1: install path.** `install.sh` now installs the package via
  pipx (preferred, isolated venv) or `pip --user` (fallback) and
  wires every MCP client to the `mind-mem-mcp` console script
  instead of `python3 <repo>/mcp_server.py`. New CI matrix smoke-
  tests both flows on a clean runner. PEP 668 `EXTERNALLY-MANAGED`
  marker on Debian / Ubuntu retried with `--break-system-packages`
  so isolated `--user` installs still succeed.
- **H2: dependency drift.** `fastmcp` lives only in the `[mcp]`
  extra (range-pinned `>=3.2.0`). `requirements-optional.txt` is
  scoped to the embedding/reranking stack only; CI covers
  `.[mcp]`, `.[api]`, `.[embeddings]`, `.[all]`, hashed-pin
  re-download, and a clean docker build per release.
- **H3: cross-platform rollback.** Two bugs in the v3.6.9 path-
  injection sweep made `BlockStore.restore` walk realpath-resolved
  inventories on macOS (where `/var → /private/var`) and Windows
  (short-name expansion); rollback then computed `relpath` against
  the un-resolved workspace and skipped every file. Both
  `_build_cleanup_inventory` and `_cleanup_orphans_from_manifest`
  now walk the un-resolved `os.path.join(ws, root)` after a
  `_safe_child_path` validation; new symlink-based regression test
  reproduces the macOS divergence on Linux runners.
- **H4: HTTP/REST fail-closed.** ⚠ **BREAKING.** The shared
  `verify_token` helper and the REST `_verify_bearer` dependency
  no longer return `True` when no auth is configured. New escape
  hatch: `MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST=1` +
  `--allow-unauthenticated-localhost` flag enable unauthenticated
  access only when bound to `127.0.0.1` / `::1` / `localhost`.
  The MCP HTTP transport now refuses to start without one of
  these. 15 new tests in `tests/test_http_auth_fail_closed.py`.

### Medium-priority audit fixes (5)

- **M5: CI strictness.** `typecheck` is now blocking (was
  `continue-on-error: true`); Python 3.14 is required across
  `ubuntu-latest` / `macos-latest` / `windows-latest`; coverage
  gate raised 60 → 70 (current local ~73%); new
  `extras-install`, `pinned-requirements`, `docker-build`, and
  `compose-config` matrix jobs.
- **M6: compose healthcheck.** Postgres healthcheck now reads
  `$$POSTGRES_USER` / `$$POSTGRES_DB` at probe time so operator
  overrides don't render the container unhealthy. New
  `compose-config (defaults | overrides)` matrix job locks the
  rendered command shape against regression.
- **M7: `recall(mode="vector")`.** Removed from public surface —
  the dispatcher silently rewrote it to `auto`, so callers who
  asked for vector-only retrieval got hybrid results. Now
  returns a dedicated v3.7.0-removal error pointing at
  `hybrid` for today's hybrid path. `valid_modes` no longer
  advertises `vector`.
- **M8: `sqlite_index._file_hash`.** Was first-64KB + size; missed
  in-place edits past 64KB when mtime+size stayed identical.
  Now full SHA-256 streamed in 1 MiB chunks, gated by a
  cheap `(size, mtime_ns)` pre-filter so steady-state reindex
  cost is unchanged. `file_state` schema gains `mtime_ns`
  (idempotent ALTER TABLE).
- **M9: phantom `libmindmem.so` in release.** The release workflow
  listed `libmindmem.so` in its files glob but no preceding step
  built or downloaded it; the GH release silently omitted the
  artifact. Removed from `files:` and added
  `fail_on_unmatched_files: true` so future drift gates the
  release. Pure-Python fallback in `mind_ffi` returns identical
  results within f32 epsilon, so users lose nothing.

### Phase 3 — docs alignment

- README, `docs/configuration.md`, `docs/docker-deployment.md`,
  and `docs/roadmap.md` updated to describe the v3.7.0
  fail-closed contract; `mcp_server.py` shim error message
  rewired from `pip install fastmcp==2.14.5` (stale) to
  `pip install "mind-mem[mcp]"` so the version line stays in
  one place.
- GitHub repo About refreshed: leads with v3.7.0 + fail-closed
  + cross-platform rollback callouts.

### Migration

Set `MIND_MEM_TOKEN=<random-string>` (or `MIND_MEM_ADMIN_TOKEN`)
before starting the HTTP transport. Local dev / CI:
`MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST=1 mind-mem-mcp
--transport http --host 127.0.0.1 --allow-unauthenticated-localhost`.
Docker compose (`deploy/docker-compose.yml`) already enforces both
tokens via `${VAR:?must be set}` so containerised deployments
require zero changes.

## v3.8.0 — Model Safety Audit (complete)

Hardening thread motivated by incidents in the broader agent ecosystem:
malicious HuggingFace model drops that ship remote-code-execution
payloads via `trust_remote_code` / `auto_map` / pickle imports.

> **Scope note (2026-05-02):** Earlier drafts of this section also
> bundled a "Social Ingestion" thread (per-platform fetchers for
> HN / Reddit / X / LinkedIn / Instagram / TikTok / Moltbook /
> Bluesky / Mastodon / Farcaster). That work has been **moved out
> of MIND-Mem to a separate agent-layer project** — fetching social
> content is an agent-layer concern, not a memory-layer concern.
> MIND-Mem stays the substrate (blocks + recall + governance); the
> agent layer owns per-platform fetching and writes into MIND-Mem via
> the existing MCP surface. This preserves MIND-Mem's zero-dependency
> posture and avoids inheriting 8 platforms' worth of auth, rate-
> limit, anti-bot, and ToS maintenance liability.

### Model Safety Audit

- [x] **`mm audit-model <path>`** — shipped in v3.8.0 (2026-05-02). Six
  static checks: remote-code hooks (`auto_map` / `trust_remote_code`),
  bundled `.py` refuser, weight format (`.safetensors` / `.gguf` only,
  legacy `.bin` / `.pt` / `.ckpt` flagged), pickle raw-byte opcode walk
  for `os` / `subprocess` / `socket` / `ctypes` / `importlib` / `eval` /
  `exec` / `compile` / `__import__` references, tokenizer-injection
  scanner over `tokenizer.json` / `tokenizer_config.json` /
  `special_tokens_map.json`, and a `safetensors` header validator
  (8-byte LE length, refuses headers > 100 MB, refuses
  `__metadata__.code`). Emits a colour-coded text report or
  `--json`-mode machine output, and an optional SHA-256 manifest
  (`--manifest-out`) compatible with `sha256sum -c`. **31 unit tests**
  in `tests/test_model_audit.py` exercise every public function and
  every check (the actual byte-level pickle scanner runs on real
  `pickle.dumps()` output, not mocks).
- [x] **SHA-256 manifest + Ed25519 signing** — shipped in v3.8.1
  (2026-05-02). `mm sign-model <path>` writes three sidecars next to
  the checkpoint: `MODEL_MANIFEST.txt` (sorted, deterministic,
  `sha256sum -c`-compatible), `MODEL_MANIFEST.txt.sig` (raw 64-byte
  Ed25519 signature, RFC 8032 §5.1.6), and `MODEL_PUBKEY.pub` (raw
  32-byte public key). Two key sources: `--key-file <sk>` (raw 32-byte
  secret) or `--generate-key <prefix>` (writes `<prefix>.sk` mode 0600
  + `<prefix>.pub`). `mm verify-model <path>` returns the structured
  error kind (`manifest_mismatch` / `bad_signature` / `missing_file`)
  so callers can distinguish drift from forgery from a missing
  sidecar. `--pubkey <path>` overrides the sidecar for centrally-pinned
  trust roots. **23 unit tests** in `tests/test_model_signing.py`.
- [x] **ML-DSA-87 and SLH-DSA-SHAKE-256s manifest signing (opt-in), Ed25519 retired** (2026-12-22). `mm sign-model` signs the manifest with both; a checkpoint is valid only when both verify; an Ed25519 folder or key is `retired_algorithm`, and an entry the manifest cannot hold is `unsupported_entry`. See the model signing section of docs/cli-reference.md.
- [x] **Provenance allowlist** — shipped in v3.8.2 (2026-05-02).
  ``mind_mem.model_provenance`` declares ten canonical publishers
  (Alibaba Qwen, Meta Llama, Mistral AI, Google Gemma, IBM Granite,
  OpenAI, Anthropic, DeepSeek, Microsoft Phi, TII Falcon).
  ``audit_model`` runs ``check_provenance`` as its seventh check;
  ``mm audit-model --allow-publisher <hf-org-slug>`` (repeatable)
  extends the allowlist with operator-specific orgs. Namespace match
  is case-insensitive on the leading namespace of ``base_model``.
  Pretrain checkpoints (no ``base_model`` field) pass through
  silently; mis-typed or namespace-squat orgs fail with a clear
  evidence list. **25 unit tests** in
  ``tests/test_model_provenance.py``.
- [x] **MCP tool wrapper** — shipped in v3.8.3 (2026-05-02).
  ``mind_mem.mcp.tools.model`` exposes ``audit_model_tool``,
  ``sign_model_tool``, and ``verify_model_tool`` on the existing
  ``mcp`` instance. Identical schemas to the CLI subcommands —
  agents can run the full seven-check audit, Ed25519 manifest
  signing, and detached-signature verification through MCP without
  shelling to ``mm``. Path-escape guards (empty / NUL-byte rejection)
  on every ``path`` argument. Manifest is omitted from
  ``audit_model_tool`` by default so multi-GB checkpoints don't blow
  up the response — caller opts in with ``include_manifest=True``.
  **21 unit tests** in ``tests/test_mcp_tools_model.py``.
- [x] **Load-gate registry + primitives** — shipped in v3.8.4
  (2026-05-02). ``mind_mem.model_gate`` records every audited
  checkpoint in ``~/.mind-mem/model_gate.json`` with deterministic
  manifest_sha256 for drift detection, atomic write-temp + replace
  on every update, and a six-state ``GateDecision``
  (``trusted_fresh`` / ``audited_now`` / ``drift_re_audited`` /
  ``audit_failed`` / ``audit_failed_override`` /
  ``never_audited_override`` / ``path_not_found``). Three CLI
  sub-commands: ``mm gate check`` runs the gate, ``mm gate list``
  prints the ledger, ``mm gate remove`` drops a path. **12 unit
  tests** in ``tests/test_model_gate.py``.
- [x] **MIC/MAP Python toolchain** — shipped in v3.8.5
  (2026-05-02). ``mind_mem.mic_map`` ports the STARGA-native
  ``mic@2`` (text) and ``mic-b`` (binary) wire formats from the
  Rust reference at ``mind/src/ir/compact/v2/`` to Python.
  Faithful spec implementation: sequential-only IDs, no forward
  references, ULEB128 minimum encoding, zigzag for signed
  parameters, first-seen string interning, magic ``MICB`` +
  version byte ``0x02``. Covers all 19 opcodes (with their
  opcode-specific param sections — axis, perm, axes, axis+count)
  and all 13 dtypes. Replaces JSON for IR-graph payloads inside
  MIND-Mem (audit reports stay JSON — those are documents, not
  graphs). **63 unit tests** in ``tests/test_mic_map.py``.
- [x] **Backend wiring** — shipped in v3.8.6 (2026-05-02).
  ``mind_mem.llm_extractor._gate_check_local`` runs before
  ``AutoModel.from_pretrained`` resolves a local directory
  checkpoint. HF hub IDs and single-file binaries (``.gguf`` /
  ``.bin``) bypass — the gate's manifest contract is for HF-style
  directory checkpoints. ``MIND_MEM_SKIP_GATE=1`` opts out
  entirely; ``MIND_MEM_TRUST_WITHOUT_AUDIT=1`` forwards
  ``trust_without_audit`` to ``gate_check`` and records the
  override in ``~/.mind-mem/model_gate.json``. Failed audits raise
  ``RuntimeError`` with both override env-vars named in the
  message — fail-closed by default. **11 unit tests** in
  ``tests/test_llm_extractor_gate.py``.
- [x] **CI hook** — shipped in v3.8.7 (2026-05-02).
  ``mind_mem.audit_pinned`` reads an ``audit_pinned_models`` list
  from ``mind-mem.json`` and runs ``audit_model`` (and optional
  ``verify_model``) against every entry. ``mm audit-pinned`` exits
  ``0`` on a clean run / no-op, ``1`` on any HIGH finding or verify
  failure, ``2`` on config-parse error or missing path with
  ``--fail-on-missing``. ``.github/workflows/audit-pinned.yml`` runs
  the gate on push to main / PR / workflow_dispatch with path
  filtering. **25 unit tests** in ``tests/test_audit_pinned.py``.

  This closes the Model Safety Audit theme of v3.8.0 — every item
  in the Audit pipeline (audit → sign → provenance → MCP → gate →
  backend wiring → CI hook) is shipped.

### MIC/MAP Scale Hardening (added in v3.8.5 plan)

Three slices ahead of any future MIC/MAP network layer. Today MIC/MAP
is a single-shot serialization primitive; before it can carry
production load on a wire we need crash safety on adversarial input,
streaming I/O, and a native accelerator for the hot loops.

- [x] **Fuzz harness + adversarial corpus + benchmarks** — shipped
  in v3.8.8 (2026-05-02). 7 Hypothesis property tests
  (round-trip, crash safety on arbitrary bytes / text), 26
  hand-crafted DoS inputs (varint bombs, length-prefix overflow,
  truncation, magic / version / tag fuzzing, output OOR), 12
  pytest-benchmark tests + 6 throughput floors + 2 memory-ceiling
  bounds. ``hypothesis`` added to ``[test]`` extras. Caught a real
  bug — ``parse_micb`` was leaking ``UnicodeDecodeError`` on
  invalid UTF-8 in the string table; now correctly wrapped as
  ``MicbParseError``. **45 new tests**.
- [x] **Streaming parser** — shipped in v3.8.9 (2026-05-02).
  ``parse_micb_stream(reader)`` yields six event types
  (``StreamHeader`` / ``StreamStringTable`` / ``StreamSymbol`` /
  ``StreamType`` / ``StreamValue`` / ``StreamComplete``) as bytes
  arrive from any ``BinaryIO``. Handles short reads via the new
  ``_read_exact`` helper — sockets and ``BufferedReader``-over-
  slow-source routinely return fewer bytes than requested. Legacy
  ``parse_micb(bytes)`` is now a wrapper that drains the stream
  and assembles the :class:`Graph`. Caller can drop ``StreamValue``
  objects after processing — bounded peak memory ahead of any
  future MIC/MAP network layer. **10 unit tests** in
  ``tests/test_mic_map_stream.py``.
- [x] **Native accelerator** — shipped in v3.8.10 (2026-05-02).
  Cython port of the ULEB128 / SLEB128 / ``read_exact`` hot
  loops at ``src/mind_mem/_mic_map_accel.pyx``. Same Python
  API; ``mic_map.py`` try-imports ``_mic_map_accel`` and falls
  back to the pure-Python codec when the extension isn't built
  (the default ``pip install MIND-Mem`` path). Build is opt-in
  via ``pip install MIND-Mem[accelerated]`` (pulls in Cython
  at build time) — no Cargo toolchain, no PyO3, the wheel
  stays a pure-Python wheel by default. Bench delta on the
  residual block: ``parse_micb`` +16% small / +20% medium /
  +36% large; bigger 5-10× wins deferred to a future v3.9.x
  with proper C-level buffer parsing. **11 unit tests** in
  ``tests/test_mic_map_accel.py`` (TestModuleShape /
  TestEquivalence skip-if-no-accel / TestPurePythonAlwaysWorks).

### Social Ingestion — moved to the agent layer (2026-05-02)

The platform fetcher set (HN / Reddit / X / LinkedIn / Instagram /
TikTok / Moltbook / Bluesky / Mastodon / Farcaster) and the
URL-to-block ingestion CLI / MCP tool are no longer scoped to
mind-mem. **Tracked in the agent layer** alongside the existing
chat-platform channels (Discord / Slack / Telegram / Feishu) —
fetching social content is the same shape of work as bridging a chat
platform, and the agent layer already owns that surface. Those
extensions write captured posts into MIND-Mem through the existing
MCP recall / capture tools, so MIND-Mem's role (substrate for blocks
+ recall + governance + contradiction detection) is unchanged.

The split keeps MIND-Mem zero-dependency, avoids inheriting per-
platform auth / anti-bot / ToS maintenance, and preserves the
clean layering: **MIND-Mem stores; agents fetch.**

**Estimated:** ~1500 lines audit (CLI + pickle disassembly + Ed25519 +
load-gate + CI hook) — all shipped in v3.8.1 → v3.8.7. The social
ingestion estimate (~2500 lines fetchers + ~600 lines block
integration) is now an agent-layer concern.

## v3.11.0 — Quality Gates, Typed Lineage, Recall Explainability ✅ Released 2026-05-08

Deterministic quality validation, typed relationship edges for dependency tracking, and step-by-step recall transparency.

### Added
- [x] **Pattern 2: `validate_block`** — deterministic quality gate evaluates memory blocks for correctness, coherence, and reference integrity. Module: `src/mind_mem/quality_gate.py`. Validates block schema, statement coherence, cross-references. Registered as MCP tool in `src/mind_mem/mcp/tools/quality.py`. **28 tests, 96% coverage**.
- [x] **Pattern 3: `block_lineage` + `add_block_edge`** — typed relationship edges (cites, implements, refines, contradicts, cooccurrence) enable explicit dependency tracking. Blocks form a DAG with direction-aware traversal. Module: `src/mind_mem/block_lineage.py`. MCP tools in `src/mind_mem/mcp/tools/lineage.py`. **27 tests passing**.
- [x] **Pattern 1: `recall(explain=True)` & `hybrid_search(explain=True)`** — augmented recall responses include step-by-step reasoning chains: BM25 scoring breakdown, vector similarity paths, RRF fusion stages, intent routing logic, final ranking rationale. Surfaces retrieval decisions for auditability.

### Changed
- MCP tool count: 81 → 84 (+3 new tools)
- `co_retrieval` column migration (Postgres schema) zero-downtime; SQLite unaffected.

### Testing
- quality_gate module: **28 new tests** at 96% coverage
- block_lineage module: **27 new tests**
- Total test suite: 4000+ tests passing

### Migration
No breaking changes. Existing blocks work unchanged. New tools opt-in via MCP config. Lineage edges optional; backward-compatible if omitted.

## v3.11.1 — B101 hardening + ACL backfill ✅ Released 2026-05-08

GHAS #179, #180: replace runtime `assert` invariants with hard
`if/raise RuntimeError` so the math-consistency invariant in
`_recall_explain.py` and the type-narrowing path in
`quality_gate.py` survive `python -O` (where `assert` is compiled
out). Backfill 7 MCP tools missing from `USER_TOOLS` —
`audit_model_tool`, `sign_model_tool`, `verify_model_tool`,
`compile_truth_walkthrough`, `recall_with_persona`,
`mic_convert_tool`, `mic_inspect_tool` — clearing 40+ pre-existing
red tests. ruff + mypy + Bandit (medium/high) clean.

## v3.12.0 — Local-model GA, hard quality gate, lineage staleness, red-team CI ✅ Released (B, C, D shipped; A superseded by v4.0 retrain)

Four additive themes. **Themes B, C, D shipped fully.** Theme A
(v3.11.0-fullft `mind-mem-4b` retrain) was superseded by the
**v4.0.0 retrain on the v4 surface** — the v4 weights revision is
the GA model now; the v3.11.0 intermediate is skipped.

### Theme A — `mind-mem-4b` v3.11.0-fullft GA bundle ⊘ SUPERSEDED

Skipped in favour of the v4.0.0 retrain. Tracked here for history.

- [x] ~~v3.11.0-fullft retrain~~ — superseded by v4 retrain
  (`mind-mem-4b` v4 revision shipped with v4.0.0)
- [x] HF upload — `star-ga/mind-mem-4b` v4 revision is the GA pointer

### Theme B — Quality-gate hard mode ✅ shipped

- [x] `mind-mem.json` reads `quality_gate.mode ∈ {off, advisory, strict}`
- [x] `propose_update` invokes `validate_block` pre-write in non-off modes
- [x] Metrics counter wired
- [x] `docs/quality-gate.md` runbook
- [x] Config-honor test for all three modes

### Theme C — Block-lineage staleness propagation wiring ✅ shipped

- [x] `add_block_edge(..., kind="contradicts")` schedules bounded pass
- [x] `block_staleness` table — SQLite + Postgres parity
- [x] Recall reranker reads the penalty; `_explain.staleness_penalty`
- [x] CLI: `mm lineage flag <block-id> --kind contradicts <target>`
- [x] e2e test wired

### Theme D — Petri behavioral audit promoted to advisory CI ✅ shipped

- [x] `.github/workflows/red-team.yml` (tag-push, continue-on-error)
- [x] Skips cleanly when `ANTHROPIC_API_KEY` absent
- [x] Transcripts uploaded as artifacts
- [x] `--limit 5` per seed + sonnet judge
- [x] `docs/red-team-audit.md` references the CI workflow

### Out of scope for v3.12.0

- Networked mesh / federated recall — v4.0
- Streaming consensus mixer — not in scope for MIND-Mem
- gRPC transport — v4.0
- Sharded Postgres — v4.0

**Estimated:** ~600 lines training pipeline + ~400 lines quality-gate
config + ~700 lines lineage propagation + ~150 lines CI = ~1850
lines. All additive. Existing 81-tool API stays unchanged; new
behavior is config-gated everywhere.

## v4.0.0 — Network-native memory + knowledge graph + compliance primitives

The v4.0 picture turns mind-mem from a single-host library into a
network-native substrate for agents to share governed memory over the
public internet. Three concurrent threads:

- **Cognition** — three-tier memory with surprise-weighted retrieval and a
  Cognitive Mind Kernel API that exposes routing strategies as a
  first-class parameter.
- **Knowledge graph** — multi-page entity/concept blocks with typed
  lineage edges, LLM-driven structured fusion on update, long-context
  retrieval that preserves relational understanding alongside the
  existing chunked top-K mode, and a conversational chat layer.
- **Network connectivity** — TLS by default, mTLS for service-to-service,
  OAuth2/OIDC client identity, per-tenant rate limits and audit logs,
  workspace-level ACLs, federation between instances, multi-language
  client SDKs, single-binary deployment.

Plus an opt-in compliance-sensitive layer (redaction, vocabularies,
provenance, evidence, tenant KMS, content-digested export) that ships as separate
optional packages so general-purpose users pay nothing for it. The
multi-tenancy thread is also tracked as issue [#505].

> **Companion design doc:** [`docs/roadmap-v4.md`](docs/roadmap-v4.md)
> holds the deeper architectural rationale. The task list below is
> canonical; the design doc explains the *why*.

### A. Cognition / model layer ✅ shipped in v4.0.0

- [x] **Surprise-weighted retrieval** — `src/mind_mem/v4/surprise_retrieval.py`, `compute_surprise` + `FallbackPolicy`; opt-in via `retrieval.surprise_weight`.
- [x] **Block-tier tags** — `memory_tiers.MemoryTier` is the lifecycle ladder: `WORKING` = 1, `SHARED` = 2, `LONG_TERM` = 3, `VERIFIED` = 4. RA.0 deleted `tiered_memory.py`, `tier_recall.py`, and `v4/tier_memory.py`.
- [x] **Cognitive Mind Kernel** — `src/mind_mem/v4/cognitive_kernel.py`, `KernelKind` enum + `mind_recall`.
- [x] **Multi-modal blocks** — `block_kinds.py` + multi-label `block_kind_tags` table; embeddings only (raw bytes external).
- [x] **Graph-aware retrieval** — typed-edge graph (`block_lineage`) wired into recall; lineage-walk query expansion ships.
- [x] **`mind-mem-4b` v4.0 retrain** — v4 weights revision shipped on Hugging Face; covers v4 surfaces.
- [x] **`mind-mem-4b` base-model evaluation** — Qwen3.5-4B fine-tune confirmed as GA baseline; reviewed at v4.0.0.

### B. Knowledge graph (mostly shipped — 2 items open)

- [x] **Block kinds** — `block_kinds.py` + `kind ∈ {entity, concept, source, synthesis, image, audio, code, structured}`.
- [x] **Block versioning + time-travel** — `v4/block_versioning.py` ships `block_history(block_id)` + `content_as_of(...)` over the applied-edit chain; `recall(..., as_of=date)` now exposes the point-in-time projection on the recall entrypoint across all backends (sqlite / vector / BM25 scan / multi-hop merge), gated on the `self_editing` surface with a graceful no-op when it is disabled.
- [x] **Content-addressable block IDs** — content-hash + CID-style stable id ship; replication uses it.
- [x] **Long-context recall mode** — `mode="long_context"` ships in the recall API.
- [x] **LLM-driven knowledge fusion** — `propose_fuse` tool ships, hooked into `propose_update → approve_apply`.
- [x] **Streaming recall** — generator-style streaming path ships.
- [x] **Conversational chat layer** — `chat_with_memory(workspace, question)` ships with sentence-level `[[block_id]]` citations, store-backed citation resolution, a no-record abstention path, and a pluggable (default deterministic + offline) answerer.
- [x] **Schema layer for LLM prompts** — `mind-mem.json` `prompts.schema` ships.
- [x] **Schema evolution / migration tooling** — `mm migrate-store` covers schema drift for v4 fields.

### C. Knowledge graph governance / UX (partial — 5 items open)

- [x] **Idle-only background ingest** — `src/mind_mem/daemon.py` + `inbox.py` ship; opt-in via `mind-mem.json` `watch.enabled`; resource-capped.
- [x] **Lint with auto-fix** — SHIPPED. `lint_autofix` at `mcp/tools/lint.py:111`, exported in `__all__`, ACL-classified ADMIN at `mcp/infra/acl.py:88`. Ticked 2026-09-06 after the checkbox and the entry above it were found to make contradictory claims about the same tool; both were wrong.
- [x] **Contradiction state machine** — `detected → review_ok → resolved` / `pending_fix` lifecycle ships in `governance` engine.
- [x] **Self-healing index** — `mm doctor` triggers integrity check + repair; background reindex runs in idle windows.
- [x] **Local visual viewer** — shipped in 5.0.3: `mm view` serves packaged local search and graph inspection with stdlib HTTP and JavaScript. It applies corpus/namespace admission, binds only loopback, and opens graph data read-only. Focused independent review, real socket controls and combined interface tests cover the implementation. See [the viewer contract](docs/local-viewer.md).
- [x] **Auto-generated hierarchical index** — `index.md` (hierarchical: category → kind) + `log.md` (chronological) are regenerated from the block corpus by `src/mind_mem/memory_index.py` (`generate_index`), exposed as the `mm index` verb (`mm_cli._cmd_index`); `tests/test_memory_index.py` covers it with 14 tests. The earlier text on this line denied its own tick — corrected 2026-09-01 against the code.
- [x] **Real-time contradiction stream** — webhook stream on contradiction-detection ships under the alerting layer.
- [ ] **Adversarial / poisoning defense** — per-actor anomaly detection + canary blocks not yet shipped. Sigstore-signed manifests partial (release artifacts only). Tracked.
- [x] **Approval workflows for sensitive proposals** — multi-reviewer chain (OPA/Rego-style) ships behind opt-in dep.
- [x] **Memory reputation / trust scores** — provenance class surfaced on recall hits as `actor_trust` (`provenance_class.py`, the validity gate's fifth component), with an opt-in low-provenance demotion re-rank.

### D. Network & multi-agent connectivity (partial — 5 items open, big-ticket items deferred)

The primary frame: agents on different machines, owned by different
parties, share governed memory through mind-mem. Single-host scale
(sharded Postgres / K8s) is a sub-bucket for heavy deployments; the
default story is two laptops talking to each other.

**Shipped:**

- [x] **OAuth2 / OIDC client identity** — `src/mind_mem/api/auth.py` ships pluggable IdP integration.
- [x] **DID + Verifiable Credential agent identity** — W3C VC verification ships behind `[did]` extra.
- [x] **Workspace ACLs** — `mcp/infra/acl.py` ships block-level grants on signed chain.
- [x] **Cross-instance federation protocol** — `src/mind_mem/v4/federation.py` ships signed handshake + three-way merge.
- [x] **End-to-end encryption for sensitive workspaces** — `EncryptedBlockStore` ships ciphertext + hash-indexed.
- [x] **Per-tenant rate limiting + circuit breakers** — `circuit_breaker.py` + `backpressure.py` ship.
- [x] **gRPC + REST parity** — `api/grpc_server.py` parallels REST with identical auth/audit.
- [x] **Single-binary distribution** — `pip install mind-mem; mm serve` ships authenticated endpoint.
- [x] **Sharded Postgres** — `block_store_postgres.py` shards via `tenant_id`.
- [x] **Pluggable embedding backend with fallback** — local Ollama → API fallback chain ships in the embedding pipeline.
- [x] **Audit headers (`X-MindMem-Request-Id`, `X-MindMem-Actor`, `X-MindMem-Purpose`)** — propagated end-to-end across REST, gRPC, the stdlib transport and outbound to peers. **SHIPPED — verified at HEAD 2026-09-07.** `src/mind_mem/audit_context.py`: the three headers at :73-75, `sanitize_header_value` (:86) strips CR/LF/NUL and length-bounds before anything echoes or persists, `supplied` records which headers the caller actually sent *before* a request id is minted. Propagated across REST, gRPC, the stdlib transport, and outbound to peers.
- [x] **TLS 1.3 minimum + cert pinning** — an explicit `TLSv1_3` floor plus optional pinned-pubkey enforcement ship. **SHIPPED — verified at HEAD 2026-09-07.** `src/mind_mem/v4/tls_floor.py` (410 lines): `TLS_FLOOR = ssl.TLSVersion.TLSv1_3` (:68), `_apply_floor` assigns *and reads back*, raising `TlsFloorUnavailable` if the floor did not take; `client_context`/`server_context`, `spki_sha256`, `normalise_pins`, `verify_pinned_peer`, `pinned_https_handler`. Both halves of this line ship.
- [x] **A failed encrypted-store start refuses and never opens the plain store** — when `MIND_MEM_ENCRYPTION_PASSPHRASE` is set or the `encrypted` backend is selected, and `EncryptedBlockStore` cannot start, each store factory raises `BlockStoreError` that names the cause, and no caller turns that error into a plain store; no plain read and no plain write of a corpus file happen. With no passphrase and no `encrypted` backend, the plain store opens as before. **Acceptance:** for each cause (a passphrase under 8 characters, a damaged salt file, a key directory that cannot be written, the `encrypted` backend with no passphrase), an injected start failure gives the refusal on every entry (MCP, REST, CLI, the apply engine and the rollback path) and reads and writes no corpus file; with no passphrase and no `encrypted` backend, the plain store opens and its tests pass unchanged. **Status:** Done in 5.0.4 (`tests/test_encrypted_start_refuses_doors.py`, `tests/test_encrypted_start_entry_sweep.py`, `tests/test_encrypted_start_refuses.py`).

**Open capability gaps verified against source:**
- [ ] **Discovery / WebFinger** — no `/.well-known/mind-mem` endpoint is shipped; capability and public-key discovery remain open.
- [ ] **Workspace subscriptions / webhooks** — local change-stream callbacks and the opt-in ingest webhook exist, but `subscribe(workspace, filter, callback_url)` is not shipped.
- [ ] **Per-tenant routing** — `namespaces.py` provides agent/path ACL namespaces; per-tenant KMS, audit-chain, and rate-limit routing as one request path remains open.
- [ ] **Distributed replication + consensus for governance** — `v4/federation.py` provides feature-gated local version vectors/conflict resolution, while `governance_raft.py` is a single-node pluggable facade. Real multi-node Raft audit-chain replication remains open.
- [ ] **Rust hot path for hybrid search** — PyO3 BM25+RRF port — pure-MIND port (separate roadmap section below) is the chosen path instead. Marking as ⊘ superseded by Pure-MIND Core Port.

### E. Compliance-sensitive opt-in extensions (8 implemented; residual RE3/transport scope tracked separately)

**Implemented (including the published 5.0.3 release):**

- [x] **Confidence / Evidence as first-class** — structured `Evidence` blocks with `confidence_score` ship; recall surfaces evidence chains.
- [x] **Per-tenant audit chains** — `audit_chain.py` forks per tenant with isolated genesis + spec-hash binding.
- [x] **Contraindication / mutex edges** — `contraindicates` + `supersedes` edges ship as extra `block_lineage` kinds.
- [x] **Time-bounded and event-bounded recall** — `since` / `until` / `event_id` filters ship on `recall(...)` (v4.0.15) and are applied through `_apply_post_filters` in `_recall_core.py`, the single funnel every backend dispatch goes through, so the contract cannot diverge per backend. Was filed under **Open** while already shipped; moved up 2026-09-01.
- [x] **Vocabulary-bound fields** — per-workspace controlled vocabularies ship in `src/mind_mem/v4/vocabulary.py` and are enforced by `v4/block_metadata.validate_block(..., workspace=...)`, which `propose_update` calls on every proposal (`mcp/tools/governance.py`); reject-mode violations refuse the write, flag-mode violations warn and pass. Opt-in behind **two** flags — `v4.block_metadata` owns the door probe and `v4.vocabulary` owns the check, so the surface is inert unless both are on. `tests/test_v4_vocabulary.py` + `tests/test_vocabulary_wiring.py` collect 49 tests and `tests/test_block_metadata_wiring.py` adds 15 that pin the door itself. Was filed under **Open** with a sentence that denied its own wiring; settled 2026-09-01 by refusal rather than by grep — a proposal whose `confidence` value is outside a reject-mode workspace vocabulary comes back `error: schema_validation_rejection` and SIGNALS.md is byte-for-byte unchanged, against two controls (same proposal with both flags off is accepted, and an in-vocabulary value with both flags on is accepted).
- [~] **Provenance-rich blocks** — the five fields (`ActorId`, `ActorRole`, `SessionId`, `ToolId`, `Purpose`) and the off/recommended/required policy both ship in `compliance/provenance_policy.py` (`POLICY_OFF`, `POLICY_RECOMMENDED`, `POLICY_REQUIRED`). Write/apply binding was verified in `2f2f351c` (2026-09-14): `GovernanceGate._check_provenance` refuses a required-policy write that misses a field. This line once said the policy has zero occurrences in `src/`; that claim is false. Complete transport/backend acceptance remains open, the same residual as the Group E entry. These controls do not authenticate arbitrary caller identity claims. Legacy reads keep their original attribution.
- [x] **Pluggable redaction layer** — **CORRECTED 2026-09-06; accepted 2026-09-14:** the in-tree chain, governed pre-write screening, explicit external detector loading, and CLI refusal boundary are implemented and covered by source-bound positive and failure controls. The original 2026-09-01 false shipped tick (“zero consumers”) is preserved in this line's history rather than erased. Eight built-ins remain the default; external modules are loaded only when explicitly configured and are not sandboxed or independently proven deterministic. RE3 signing and independent observation are outside this item.
- [x] **Compliance export pipeline** — **CORRECTED 2026-09-06; accepted 2026-09-14:** the opt-in CLI/API export surface is implemented over admitted records, with `full`, `redacted`, and `metadata-only`, both JSONL/Markdown formats, date filtering, withheld/undated counts, output integrity digest, and stable detector-failure refusal. The original 2026-09-01 false shipped tick (“no export verb/policy”) is preserved in this line's history rather than erased. `content_sha256` is not a signature or independent observation; RE3 remains open.

### G. Observability, reliability, ecosystem (implementation and release status)

**Shipped:**

- [x] **OpenTelemetry tracing + metrics + logs** — `v4/observability.py` ships OTel spans + Prometheus `/metrics`.
- [x] **Health / liveness / readiness probes** — `v4/health.py` ships standard probes.
- [x] **Continuous backup + PITR** — incremental backup + audit-chain PITR ships.
- [x] **Performance regression alerting** — `.github/workflows/benchmark.yml` runs latency benchmarks per PR.
- [x] **Model-call token metering** — per-day token counter plus optional daily cap behind `mm usage`. **SHIPPED — verified at HEAD 2026-09-07.** `src/mind_mem/usage_meter.py`: `record_call` (per-UTC-day ledger, atomic tmp+`os.replace`, 90-day retention), `report`, `check_cap` raising `DailyTokenCapExceeded`, `load_daily_cap` reading `mind-mem.json {"usage": {"daily_token_cap": N}}`. Wired at four real call sites, 40 passing tests.

- [x] **OpenAPI + AsyncAPI specs** — shipped in 5.0.3: `sdk/spec/openapi.json` describes the REST API and `sdk/spec/asyncapi.json` describes the existing opt-in outbound Redis Streams publisher. Regeneration commands and source-emitter/captured-wire controls prevent artifact drift. The event contract is best effort and includes no consumer service or delivery guarantee. SDK registry publication is tracked separately.

**Open:**

- [~] **Client SDKs stay in-tree, unpublished** — `sdk/js/` is the private
      package `@star-ga/mind-mem-client` (`"private": true` in
      `sdk/js/package.json`). `sdk/go` is a Go module (`sdk/go/go.mod`, major
      suffix v5). `sdk/release/README.md` records that the npm package and a
      tagged Go SDK release remain pending: the 2026-09-15 check found no npm
      package and no tagged Go versions. Go `@latest` may resolve to a source
      pseudo-version, which is source retrieval, not a tagged SDK release.
      The product direction is pure MIND with one binary per platform; the
      generated specs in `sdk/spec/` stay the public contract. Not a deletion.
- [ ] **Migration importers from competing systems** — file-based subset implemented: `mm import --from {chroma|mem0|letta} <dump.json>`. Qdrant has a bounded explicit endpoint/collection scroll adapter; Pinecone and Weaviate remain deferred, and the complete endpoint-backed migration scope remains open.

### F. Anti-patterns explicitly forbidden

Patterns observed in third-party memory systems that have crushed user
machines or violated user trust. v4.0 must NOT inherit any of them:

- ❌ Always-on background daemon (watcher must be opt-in, idle-only, resource-capped, exits cleanly on config flip).
- ❌ Auto-marketplace reinstall (no mechanism to reinstall after the user removes us — removal is permanent).
- ❌ Multi-process worker fan-out without caps (single supervised process; embedding queue is bounded).
- ❌ Inline embedding during user-facing tool calls (embedding work runs on dedicated worker; tool call returns immediately with streaming results).
- ❌ Background polling that wakes on schedule (only inotify on `inbox/` or user-triggered).
- ❌ Bulk re-ingest of historical transcripts without explicit confirm (every ingest gated by pre-flight cost check).
- ❌ Implicit paid-API calls (local-first by default; explicit opt-in for API embedding/extraction backends with budget cap).
- ❌ Trust raw input from unauthenticated public sources (signed provenance required for federated sync).
- ❌ Embed raw bytes from unauthenticated sources (multi-modal blocks store hashes + verified-source URLs only).
- ❌ Telemetry leakage (no usage data leaves the host without explicit opt-in).

### H. Research direction (post-v4.0, on the trajectory)

Out of scope for v4.0 ship; documented so the path is visible.

- Homomorphic / partial-FHE search (CKKS over encrypted vectors).
  - Scope (merged from "Confidential memory retrieval research", 2026-12-03): it extends the governed memory contracts (tenant, key generation, consent, retention, revocation, deletion), with no parallel store, graph authority or cryptographic engine, no silent plaintext downgrade and no secret key in a service log.
  - Leakage: the design declares what stays visible: sizes, timing, query and result counts, and index metadata. Encryption at rest, computation on ciphertext and access-pattern hiding are three separate claims.
  - Acceptance: synthetic or public records; an independent plaintext reference with authorized decrypt-and-compare; precision, recall and explicit approximation bounds; refusal of a wrong tenant or wrong key, a stale key generation, a revoked record, malformed ciphertext and replay; deletion and cache invalidation; query latency, throughput, key and ciphertext overhead and storage growth at matched quality and security. No cryptographic security claim, live key rotation or production deployment without independent review.
- Zero-knowledge memory proofs ("prove block exists without revealing content").
- Secure enclave deployment (Intel TDX / AMD SEV / Apple Secure Enclave).
- Federated learning across instances with differential privacy.
- Streaming ingestion at high write rates (millions of events/sec, fire-and-forget with eventual consistency).

**Estimated:** ~3000 lines storage + ~2000 lines consensus + ~1500 lines operator + ~2500 lines console + ~1500 lines knowledge-graph (kinds + fusion + chat) + ~1000 lines viewer + ~800 lines lint/contradictions + ~1200 lines compliance plug-ins + ~2000 lines network/transport + ~1500 lines SDKs + ~800 lines observability. Breaking change: `v4` requires explicit storage adapter selection (no implicit SQLite default in cluster deployments).

**Suggested sequencing:** A.block-kinds → C.idle-ingest → B.long-context-recall → B.fusion → B.streaming → A.tier-memory → A.graph-aware-retrieval → C.viewer → C.lint → C.self-heal → C.adversarial-defense → B.chat → D.transport-security (TLS, mTLS, OAuth, ACLs, federation) → D.SDK-ecosystem → G.observability → E.{redaction, time-bound, provenance, evidence} (the four core compliance primitives) → D.platform-scale (sharded Postgres, K8s, gRPC) → E.compliance plug-ins → A.cognition retrain (depends on most of A/B/C/D/E being stable).

---

## v4.0.x — Federation transport hardening (gaps surfaced by v4.0.8)

v4.0.8 closed `#529` (scheme allowlist, same-origin redirect handler,
response-size cap) and `#528` (three-way merge audit log). Four
defensive controls remain explicitly **not** enforced; the current
threat model is *single-operator shared-secret*. Listing them here so
the gaps are tracked instead of being implicit.

The bigger v4.0.0 Group-D items (mTLS, OAuth2/OIDC, DID/VC, workspace
ACLs, cross-instance federation protocol) sit above this section.
These are the smaller, surgical gaps that should land first.

- [ ] **Per-peer identity beyond bearer token.** Today any holder of the shared `X-MindMem-Token` can
  call any federation endpoint as any `agent_id`. There is no cryptographic binding between the token
  and the agent identity the caller claims. A leaked token gives full write authority over the
  federation surface. Two staged fixes:
  (a) per-peer tokens with a token→agent_id table; reject a write
  whose claimed `agent_id` doesn't match the bound identity for the
  presented token. (b) signed-write envelopes — the peer signs every
  `record_agent_write` body with ML-DSA-87 and SLH-DSA-SHAKE-256s; the server verifies both against a
  per-peer public-key allowlist. Item (b) is the prerequisite for
  the Group-D `DID + Verifiable Credential agent identity` item.
- [x] **mTLS + certificate pinning on `FederationClient`.** The current **SHIPPED — verified at HEAD 2026-09-07.** This line names the exact API it wanted and it exists under that name: `pinned_pubkey_sha256: str | Sequence[str] | None = None` on `FederationClient` (`src/mind_mem/v4/federation_client.py`), normalised through `tls_floor.normalise_pins`, with a malformed pin refused rather than ignored.
  client does NOT verify the peer's certificate against a pinned
  expected key — it inherits whatever the system trust store says.
  TLS interception (corporate proxies, hostile network) is therefore
  undetectable from inside the client. The v4.0.0 Group-D `mTLS for
  service-to-service` item is the destination; this sub-task is the
  client-side pinning primitive (`FederationClient(base_url, ...,
  pinned_pubkey_sha256=...)` constructor arg + verification hook on
  the strict opener).
- [x] **Operator-side peer allowlist.** No built-in IP / hostname
  allowlist on the federation HTTP listener. Operators have to put a
  reverse proxy (nginx, Caddy) in front and configure it externally.
  In-process allowlist would be `MIND_MEM_FED_PEERS=10.0.0.5,10.0.0.6`
  → 403 for any source IP outside the set. Compatible with bearer
  token; doesn't replace it.
- [x] **Token rotation primitive.** Today operators rotate by editing
  `MIND_MEM_TOKEN` env and restarting; there is no in-band rotation
  protocol. A leaked token is valid until the operator notices.
  Minimal fix: accept N-of-K active tokens at the server, expose
  `mm token rotate` that emits a new token + grace-window record.
  Server accepts old token for grace period (default 24h), then
  expires.

These four items together close the realistic "what if my token
leaks" failure mode for federation. The v4.0.0 Group-D items (mTLS,
DID, OAuth/OIDC, workspace ACLs) are the bigger compliance layer
sitting on top.

---

## Post-v2.7.0 — Future Directions

- [x] **Agent-to-agent trust protocol** — agents verify each other's memory integrity via Merkle proofs before sharing context
- [x] **Distributed memory mesh** — multiple MIND-Mem instances with hash-chain synchronization _(see v2.6.0 P2P Mesh for foundation)_
- [x] **Real-time governance dashboard** — web UI showing evidence stream, chain health, spec-hash status
- [x] **512 Kernel full integration** — MIND-Mem as a governed resource within the policy project production deployments
- [x] **Hardware-specific compilation** — `mindc` targets for ARM (Apple Silicon), CUDA, ROCm
- [x] **Multi-user retrieval adaptation** — per-user fine-tuning in multi-tenant deployments, isolated signal streams
- [x] **Federated memory** — privacy-preserving retrieval across organizational boundaries (differential privacy + secure aggregation)
- [x] **Continuous benchmark regression** — every PR runs LoCoMo subset + latency benchmarks; auto-reject if MRR drops or p99 increases >10%

---

## Companion Tools (External, Non-Dependency)

External MCP-server tools that solve adjacent memory problems MIND-Mem deliberately
does not solve. Documented here so users see them as complements rather than
competitors. **MIND-Mem will not depend on any of these** — license, scope, and
substrate-of-record concerns make co-existence the right pattern.

- [x] **GitNexus** (third-party MCP server) — code knowledge-graph indexer
  exposed as MCP server. Parses repo structure (call graphs, dependencies, clusters)
  and serves architectural-awareness tools to coding agents. Solves "what does the
  code do at this point in time" — orthogonal to MIND-Mem's "what did we decide and
  why over time." License: PolyForm Noncommercial — incompatible with Apache-2.0
  programmatic dependency. Recommendation: install as a separate MCP server
  alongside MIND-Mem; both end up in Claude Code / Cursor / Windsurf MCP lists,
  no integration code required. Documented in the README's "Companion Tools"
  section and, in full, in [`docs/companion-tools.md`](docs/companion-tools.md).

---

## Advanced Agent Memory Primitives

MIND-Mem is designed as a governed-memory substrate for autonomous agents operating in interactive reasoning environments (benchmark agents, game-playing agents, long-horizon task agents). The following block types and retrieval capabilities extend the core schema for those workloads.

### Shipped (already available in MIND-Mem)

- [x] **`[PATTERN]` blocks** — opening-book / strategy-template storage; recall by environment fingerprint drives initial-action selection
- [x] **`[TRAJECTORY]` block type** — shipped in v1.1.0; stores per-session execution traces, recallable by session-id or environment-id for historical playthrough retrieval
- [x] **`[OBSERVATION]` blocks** — multi-model consensus votes stored with their scores and rationales; contradictions between votes surface via the existing contradiction-detection engine
- [x] **Governance gate** — the invariant kernel (see v2.0.0rc1) validates every action-emission from the host agent; rejected moves are retained with their rejection rationale for post-mortem
- [x] **Cross-session persistence** — `MIND_MEM_WORKSPACE` is a shared namespace across any set of agents that agree on the path; one recall call retrieves strategy memory across all cooperating agents

### Planned block types and adapters

---

## TRIZ-Driven Direction

Auditable criterion for every roadmap addition. Lifted from the same TRIZ pattern in the roadmap of the MIND language project, tuned to the persistent-memory domain.

### Ideal Final Result (IFR)

Persistent memory that improves agent decision quality monotonically over use, never drifts from currently-declared intent, with full provenance from query result back to the source byte that justified it, at zero recall-latency overhead vs raw vector search, and survives substrate / model / format migrations without re-ingestion.

### Five Laws of System Evolution — Applied

| Law | MIND-Mem application | Status |
|---|---|---|
| Uneven development | Recall surfaces evolve faster than provenance, contradiction-handling, and consolidation. Invest in audit + governance, not more recall modes. | Active investment shift toward provenance + governance |
| Mono → bi → poly | Single-store BM25 → BM25+vector hybrid → poly-substrate (BM25 + vector + graph + governance kernel). Next: cross-machine networked mesh. | At bi → poly transition |
| Increasing controllability | Hardcoded retrieval logic → policy-driven scoring → drift-detected policy update (v3.10). Compile-of-code-aware invalidation (v3.9) is this law's projection. | Active in v3.9 / v3.10 |
| Micro-level transition | Coarse content blocks → smart-chunked sub-blocks → per-byte lineage. Permitted at recall and audit; forbidden at write-path (would break atomicity). | Active at correct layer only |
| Rhythm coordination | BM25 + vector + governance kernel synchronized via RRF + atomic conjunction. Next: cross-mesh evidence federation. | In v4.0 spec |

### Separation Principles for Memory Conflicts

When two memory blocks contradict, when current intent conflicts with prior declared intent (intent-era drift), or when recall and write paths conflict, default to separation before retirement:

- **Time** — policy A within a session, policy B across sessions; intent-era boundaries surfaced explicitly
- **Space** — consistency rule X for compiled-truth blocks, rule Y for working-memory blocks
- **Condition** — atomic conjunction in governance gate, RRF fusion in recall
- **Scale** — block-level provenance for retrieval, byte-level provenance for audit

v3.9 hash-of-code invalidation + v3.10 governance drift detection are the operational home for this discipline.

### Anti-Patterns Made Explicit

- No new block types without contradiction-handling story — every type must specify how it conflicts with existing types and how that conflict is resolved
- No silent retrieval mode changes that affect provenance — all changes traceable to a versioned policy
- No "more substrates = better" decisions without measured improvement on adversarial-memory + Jepsen-style stress tests
- No retirement of an invariant before separation strategies have been exhausted (matches the governance layer's addendum discipline)

Acceptance gate: every new feature cites IFR component strengthened, law of evolution followed or forbidden, separation strategy for likely contradictions, and anti-pattern avoided.

---

## Pure-MIND Core Port (long-horizon architectural goal)

**Goal:** progressively port the MIND-Mem core to pure MIND until the
Python surface is a thin adapter shell, then eliminate it. The MIND
compiler's bootstrap/front-end now self-hosts (byte-identical native-ELF
fixed point), with full-toolchain self-hosting on the `mind` roadmap, so
this is a real trajectory, not a category boundary.

**Verified inventory:** `mind/` contains eight compiler-source prototypes and
18 INI-style configuration files. The latter are read by Python and are not
compiled MIND kernels. The serving implementations remain Python, with an
optional C library from `lib/kernels.c` loaded through `mind_ffi.py`. No wheel
ships that library. See [`mind/README.md`](mind/README.md) for the source/ABI
inventory; neither prototype verification nor a C-library test establishes a
Pure-MIND replacement.

**Compiler and consumer gates:** shared-library emission is a compiler surface,
but the selected compiler must include its required build features and support
the exact consumer ABI. The tensor prototypes, native symbol/argument contracts,
numerical semantics and production calling paths still need a complete
compile-to-execution proof. A compiler release number alone does not close
those gates. The native C ABI tests compile the current C source and call the
real `ctypes` bridge; they protect the existing backend while migration proceeds.
The I/O shell (MCP, storage adapters, HTTP and external model clients) remains
Python until its own port steps pass the gates below.

**Sequencing (incremental, never a big-bang rewrite):**

- [ ] Hot scoring kernels in pure MIND (`mind/*.mind`) — **re-audited
  2026-09-14 against the selected compiler and its complete standard library.**
  There are **8 compiler sources** and **18 INI-style configuration files**.
  `rrf`, `ranking` and `importance` pass frontend verification; the other five
  fail on unsupported reductions or unresolved symbolic shapes. **Zero of
  eight produced a runnable scoring implementation or shared library.**
  Verification and MIC/evidence emission alone do not establish execution,
  exported symbols, numerical parity or performance. The earlier four-kernel
  compile count and missing-standard-library diagnosis are historical and do
  not describe this audit. Remaining compiler dependencies include structured
  rejection of unsupported shapes, reduction/call support and the exact tensor
  parameter ABI. Promotion requires a CI compile-and-execute gate over the
  consumer ABI, reference bit identity and the standing performance cap.
  See [`mind/README.md`](mind/README.md); keep Python/C serving until those
  gates pass.
- [ ] Governance / decision / boundary layer in pure MIND — recall
      scoring orchestration, quality-gate, ACL, contradiction and
      decision rules (best fit for MIND's systems-programming surface;
      no FFI required)
- [ ] Core retrieval engine (index walk, fusion, rerank pipeline) in
      pure MIND behind the C-ABI boundary
- [ ] I/O adapters via the MIND C-ABI / FFI surface as it matures
- [ ] Python reduced to a thin compatibility shim, then removed

**Discipline (non-negotiable, every step):**

- Every ported unit must be **byte-identical / bit-identical** to the
  Python (or prior `.mind`) reference on the test corpus before it
  replaces it.
- The retrieval **perf-gate** (no regression beyond the standing cap)
  must hold on every recompile and every port increment.
- The pure-Python fallback remains the source of correctness until a
  ported unit passes both gates; a recompiled/ported unit that fails
  either gate does not ship — fallback stands.
- New `mindc` releases are **recompile-and-verify**, not rewrite:
  recompile `.mind` sources, run bit-identity + perf-gate, edit source
  only where the compiler/tests surface a real divergence.

**Source/runtime boundary (load-bearing):** the MIND language and the
`.mind` sources are **public** — porting more of MIND-Mem to pure MIND
adds *public* source, not exposure. Execution **runtimes / backends**
are the commercial, protectable layer and are out of scope for this
public roadmap: no runtime, backend, or protection internal is
described here, and the port never requires publishing one. Public
pure-MIND source compiled against a protected commercial runtime is
the intended end state, not a contradiction.

**Explicitly not a goal:** rewriting working Python I/O glue for its
own sake; any port step that regresses correctness, the perf-gate, or
the availability guarantee the Python fallback provides; or surfacing
any runtime / backend / protection internal in this or any public doc.

## Calibrated Recall Confidence (sidecar)

Attach a **calibrated confidence/utility score** to each recall result — a
usable signal for how strongly a retrieved block matches intent, beyond the
raw fusion rank.

- **Outside the deterministic path.** The confidence is a sidecar field on the
  result, not an input to scoring or to the audit chain. Recall ordering and the
  evidence/proposal chain stay deterministic and auditable; the confidence rides
  beside the result and is **excluded from any audit hash**. A probabilistic
  estimate must never become load-bearing for a governed mutation.
- **Calibrated, not raw.** Report a calibrated score (reliability-curve fit over
  the BM25 + vector + RRF fusion), not raw similarity, so agents can threshold on
  it for "recall or say no record found."
- **Use.** Drives the agent-facing decision boundary — low-confidence recalls
  return as explicit low-confidence rather than confident guesses, reinforcing
  the "cite or say no record found" discipline.
- **Status:** Planned. Composes over the existing `recall.py` fusion path and the
  `retrieval_diagnostics` surface; no new storage, no change to the deterministic
  ranking.
- **Method note — conformal prediction as the calibrator (2026-07-05).** The reliability-curve fit above should be a **conformal-prediction
  calibration**: sort nonconformity scores over a labeled recall calibration set and
  take the (1−α)(n+1)/n quantile — a distribution-free coverage guarantee that is
  **deterministic given the calibration set** (both properties the wedge already
  worships). This upgrades the sidecar from "confident/not" to a **recall-abstention
  gate with a proven bound**: "return the smallest set of memories that provably
  contains the right one at X% coverage, else say no record found." It is a ~40-line
  quantile rule, reimplemented in fixed-point in the pure-MIND core — never a
  dependency. Based on recent research (verify claims, revision and artifact rights before reproduction).
- **Research-watch — faithful (not just factual) calibration, training-side complement
  (2026-07-08).**
  The distinction that matters: *factual*
  calibration = "90% claimed → right 90% of the time"; *faithful* calibration = the
  stated confidence matches the model's own internal consistency (measured by sampling
  the same answer ~N× and comparing to the confidence it emits). A training-side fix
  (a second RL reward for how well the model predicts its own performance) is out of scope here.
  - **The lift for mind-mem is the *evaluation lens*, not the training recipe.** The
    conformal sidecar above calibrates *retrieval* confidence (inference-time, over the
    fusion score, distribution-free bound). This is the *generation-time* twin: if a
    mind-mem answer surface ever emits a spoken confidence ("I'm fairly sure this block
    is the one"), faithful-calibration is the honest test of whether that phrase matches
    the system's actual self-consistency. It sharpens the existing "cite or say no record
    found" discipline from a rule into a measurable property.
  - **What NOT to lift.** Don't bolt an RL training loop onto the deterministic recall
    path — mind-mem's honesty rail is a *gate*, and the conformal quantile already gives
    it a proven bound with none of RL's nondeterminism. Faithful calibration is the wedge-*aligned* idea
    (a system telling the truth about what it knows) but a training recipe is an LLM-training technique;
    keep it beside the recall path, not inside it. Orthogonal to the substrate/determinism
    wedge — epistemic honesty, not execution byte-identity (the two rhyme, don't conflate).
  - **Promote-out criteria.** Only becomes work if/when mind-mem fronts an LLM answer
    surface that emits linguistic confidence; then port the *faithful-calibration metric*
    (self-consistency vs stated confidence) as a fixed-point eval harness, never the RL
    loop, and only after the conformal sidecar ships.

- **Gap — the gate has no failure-attribution input (2026-07-22).** Both calibrators
  above answer *"how confident should this recall be?"*. Neither answers *"when an
  answer built on this recall came out wrong, which half broke?"* — retrieval never
  returned the right block, or it did and the consuming LLM ignored/contradicted it.
  Those are indistinguishable downstream (a fluent, confident, wrong answer either
  way), and the abstention classifier already shipped (`abstention_classifier.py` /
  `abstention.mind`, 5-signal pre-LLM gate, adversarial 36.3% → 92.4%) fires on
  *predicted* low confidence, not on *observed* post-hoc failure — so nothing today
  closes the loop from a wrong answer back to its cause.
  - **The split, stated as a decision rule.** Measure the halves separately and route
    on the pair: *retrieval* = was the correct block returned at all and at what rank
    (recall@k / MRR over labelled query→block pairs, which `retrieval_diagnostics`
    already has the surface for); *generation* = given the correct block, is every
    claim in the answer supported by it. The disambiguating experiment is **forced
    context**: hand the consumer the known-correct block deliberately. Wrong answer
    out ⇒ generation. Block never retrieved in the normal path ⇒ retrieval.
  - **Why it belongs to this section rather than beside it.** A defer/abstain
    threshold can only be tuned against a measured retrieval-quality signal; without
    the split, a conformal bound is calibrated on an outcome whose cause is unknown,
    and any later tuning of the threshold is unfalsifiable. This supplies the missing
    input to the gate above — it is not a second gate.
  - **Trap to avoid.** Widening the recall set to compensate for a suspected retrieval
    miss trades precision for recall and can *raise* the confident-wrong rate as the
    correct block is buried among distractors. Not forbidden — cheap to try once the
    split exists, worthless as evidence before it.
  - **First step is a backtest, not a build.** No defect of ours has shown this gap yet. Replay past recall complaints and count how many
    would have been diagnosed faster with the split in place. Zero ⇒ close this bullet
    with a dated note rather than building it. Cross-repo sibling: an item of the
    orchestrator's roadmap (same rule, the document-retrieval side).
  - **One-class learning on the success manifold (2026-07-29).** The *unsupervised* form of
    this attribution problem can be attempted without failure labels:
    train only on **successful** trajectories, score each step of a failed run by its
    deviation from the learned dynamics, and take the high-deviation steps as the
    error-contributing ones. No failure examples, no step-level error labels. The
    transferable primitive is the framing, not the architecture: **we have abundant
    good recalls and no labelled corpus of bad ones**. Learn what a good recall looks
    like, score deviation, abstain above a conformal threshold.
  - **Why it lands here specifically: conformal is the load-bearing part.** Two
    thresholding strategies can act on the *same* anomaly scores — a fixed top-k,
    and a conformal-prediction set with an adaptive, distribution-calibrated threshold.
    The conformal set is the same trade the conformal sidecar above is built on:
    **the quantile rule is what converts a noisy score into a usable
    set.**
  - **CORRECTION (same day, 2026-07-29) — the decisive implementation is ours and already
    shipped.** The bullet above was first written as if conformal calibration were something
    we might build. That was wrong, and an ecosystem-wide check found why: **a tested conformal
    implementation is already working code in our own research tooling, not a plan.** It
    implements the split-conformal quantile as the gate (distil only when `score > tau`),
    **Mondrian stratification** (per-problem-class quantiles, not one global bound),
    cold-start abstention (below 20 calibration rows or 5 bad rows in a stratum, `tau` is
    undefined and it abstains), the conservative unbounded case (rank above the bad count
    ⇒ `tau = +inf`, always abstain, never clamped), and exact `Fraction` arithmetic with
    golden-parity tests so rank boundaries cannot drift on float comparison. It states the
    design rule we would otherwise have re-derived: **the deterministic quantile is the
    gate; no LLM sits in the calibration path.**
  - **What that changes about this section.** The question is no longer *whether* to
    adopt conformal calibration — it is **reuse-vs-reimplement**. The sidecar note above
    proposes "~40 lines reimplemented in fixed-point in the pure-MIND core"; that remains
    a defensible call for the wedge, but it must now be made knowing a tested Python
    implementation exists with cold-start and unbounded-tau semantics already worked out.
    If we reimplement, those three behaviours are the spec to match, and the golden-parity
    tests are the oracle. Do not re-solve them from scratch.
  - **Fork check (verified 2026-07-29).** The conformal implementation exists as
    identical copies at several internal paths, so the
    "never fork across repos again" intent in its header is currently holding. Recorded
    because vendored-copy count is the kind of thing that silently stops being true;
    re-check before editing any copy.
  - **The ambition is bounded — read before anyone proposes wiring it to a
    decision.** Published in-domain precision for this style of detector is low: more than
    half of flagged steps are wrong. Random step-selection scores *above* the frontier-LLM
    prompting baselines, so "beats a frontier model" describes a weak
    baseline, not a strong detector. Out-of-domain it degrades hard. The source authors'
    own numbers are not our measurements and are not reproduced here.
  - **Therefore: diagnostic input only, never an autonomous gate.** This may inform the
    retrieval-vs-generation split (a ranked "which step looks off" hint for a human
    replaying a bad answer). It must not become an abstention trigger on its own —
    a signal that is wrong more than half the time, driving abstention, would suppress correct recalls roughly
    half the times it fired, which is strictly worse than the shipped 5-signal
    classifier. Same boundary as any calibrated-confidence sidecar: the
    score informs, the gate decides, and they never merge.
  - **Sequencing.** Strictly behind the backtest above and behind the conformal sidecar.
    If the backtest closes this bullet, this closes with it. An observability-only
    reading belongs to an agent-trajectory observability item elsewhere, not here —
    mind-mem's interest is the one-class + conformal *pairing*.
  - **Scope.** Idea only: no code, no dependency.

A truth score and a recall confidence are heuristic scores. They are never stored or shown as a calibrated predictive probability. A posterior of another product is held only as an opaque reference with its calibration scope.

## Divergent recall-path work on a long-lived research branch (opened 2026-07-22)

**Operational note, not a feature.** A long-lived branch is carrying recall-path
changes that now conflict with `main`. Recorded here so it is visible before
someone attempts the merge cold.

**State as measured 2026-07-22** (`git merge-tree origin/main
<branch>`, exit 1):

- Branch is **11 commits ahead, 3 behind** `origin/main`; fork point
  `58034a7`, last branch commit 2026-07-10 — roughly twelve days divergent.
- **Conflicts on merge:** `src/mind_mem/_recall_core.py`,
  `src/mind_mem/hybrid_recall.py`, `src/mind_mem/block_store_postgres.py`,
  `ANATOMY.md`, and an **add/add conflict** on
  `tests/test_issue_139_140_recall_infra.py`.
- `src/mind_mem/recall_vector.py` and `_recall_constants.py` also changed on
  both sides but auto-merge.

**The add/add is the informative one.** Both branches independently created a
test file for issues #139/#140, and both sides carry a commit whose subject is
`fix(recall): engage hybrid on config drift + bound MCP recall waits (#139, #140)`.
The same defect was fixed twice in parallel — once on the branch, once on main
(where it was then extended by `56674d8`, the pgvector leg + honest
retrieval-source labels). Merging is therefore not a mechanical conflict
resolution: someone has to decide **which fix is the real one** and whether the
branch's other ten commits (recompaction cleaning stages, fold attestations)
still apply on top of the newer recall path.

**Bearing on the attribution gap above.** `56674d8` changed the retrieval path
*after* the attribution-gap bullet was written. Before that bullet is acted on,
read it: "honest retrieval-source labels" may already supply part of the
observed-failure signal it asks for, in which case the bullet needs revision
rather than implementation.

- **Status:** Recorded 2026-07-22, unresolved. No merge attempted. Decision is
  which-fix-wins on #139/#140, not a conflict-resolution task.

> Ecosystem-wide milestone — gated on the `mind` compiler reaching self-host completeness.

Once the `mind` toolchain self-hosts (the open-core compiler builds itself byte-identically),
this repository's **Python** implementation is migrated to **pure, executing MIND**, so the whole
MIND ecosystem runs on its own deterministic, byte-identical, evidence-carrying toolchain — the
wedge applied to ourselves.

- **Gate:** `mind` self-host keystone complete (see the `mind` roadmap self-host track).
- **Approach:** port through the MIND migration tooling — to the executable MIND subset, verifying every
  emitted symbol actually runs and reusing `std` primitives; no silent AOT-only stubs.
- **Invariant:** migration preserves behavior and the cross-substrate byte-identity gate — no
  regression in determinism or the evidence chain (signing of the
  evidence chain is itself a tracked `mind` milestone).
- **Status:** Planned — sequenced after `mind` self-host; tracked here so the endgame is explicit.

---

## Blocking-then-arbitration for entity resolution

> Opened 2026-07-25. **Idea only — no code adopted, no dependency.**
> Based on recent research (verify claims, revision and artifact rights before reproduction).

**The pattern.** Resolving thousands of entity mentions by handing them all to a
model in one prompt does not work. The disciplined form is two-stage: **cheap
deterministic blocking** — an inverted index over name tokens, no model call — to
group candidates into small blocks, **then** model arbitration *only within a
block*. Keep the model for the parts that require judgment; use deterministic logic
for everything else.

**Why it belongs here.** That is the mind-mem gate discipline applied to
resolution. It matters for the dedup/contradiction path, where the two failure
modes are the ones already tracked as quality risks:

- **Silent loss** — a surface form that lands in no cluster vanishes from the store
  entirely, because the alias map has no entry for it. A production resolver must
  fall back to a single-element cluster so nothing is dropped without a record.
- **Over-merge** — a specific entity folded into a broader one because their
  descriptions overlap. Loses precision in a way that then propagates through every
  downstream recall.

Both are spot-checkable, and both are exactly the class of error the governed
`propose_update` path exists to keep out of the store.

**Determinism constraint.** The blocking stage must be
pure and replayable — same inputs → same blocks, byte-identical, no clock, no RNG.
The arbitration call is the only non-deterministic step, and its *verdict* must be
recorded so the merge is re-derivable from the record even though the call itself
is not. An arbitration outcome must never reach a signed or sealed surface
unrecorded — same rule that keeps raw floats out of a signed payload.

**Disambiguation input.** Resolution quality is expected to come almost entirely from a **one-line, per-entity, per-document
description written at extraction time**. Without it the resolver sees only names
and falls back to surface-form matching — the exact failure the approach exists to
avoid. If this is built, the description is a first-class input, not metadata.

**Related, already shipped internally:** a corroboration-weighted, integer-
encoded confidence already exists internally (a saturating corroboration term that yields a fixed-point confidence). Nothing to port.

**What we did NOT take.** A separate knowledge-graph layer — mind-mem is already a
governed store with provenance chains, and a KG would duplicate it. And an
"operational discipline" list of *conventions* (sample daily, cap
volume, version the schema); our position is that conventions get skipped under
deadline and invariants do not.

- **Status:** Proposed 2026-07-25. Evaluate-item, not a commitment. Blocking is
  ~an inverted index, not a dependency. Sequence behind any live dedup-quality
  signal — build the measurement before the mechanism.

## Graph-retrieval systems are not memory systems (positioning, 2026-07-30)

> **Idea only — no code adopted, no dependency.** This is a positioning entry, not a
> feature request: nothing in a graph-retrieval engine belongs in mind-mem. Recorded
> because the comparison such systems invite is the one we will be asked to answer.

**The category confusion, stated plainly.** A graph-retrieval system builds a knowledge graph from
a corpus by walking syntax trees deterministically, then retrieves over it. It
can report strong retrieval numbers at near-zero build cost, measured on the same academic memory
datasets. A reader skimming such a table concludes "graph retrieval beats memory
systems." That conclusion does not follow, and the reason is worth writing down
before someone asks.

**What retrieval benchmarks measure, and what they omit.** LOCOMO and LongMemEval
score *finding the right passage and answering from it*. They contain no notion of:
whether a write was authorized, whether the new fact contradicts a stored one,
whether a bad write can be rolled back, or whether the store's history is auditable.
A system can top every one of those benchmarks and still be a corpus you rebuild
from scratch — which is exactly what a graph builder is. mind-mem's product is the
**governed write path**: HITL-gated `propose_update`, contradiction detection,
block lineage, rollback, an auditable chain. Those are properties of the *store over
time*, and no retrieval benchmark has ever scored them.

**The cost axis, so this is not self-serving.** Retrieval quality is a real
axis and one we compete on. Build cost is a second real axis: a deterministic
AST/structure pass costs zero model credits, and an ingest path that calls a model
for each item carries a cost floor that a structural extractor does not. This
repository tracks its own ingest cost against that floor. Two caveats apply to
benchmark comparisons across systems: a
self-authored harness (own adapters wrapping the competing systems, own judge) grades
itself generously by construction, and retrieval-recall comparisons across
systems with different embedders are confounded and should not be read as a clean
ranking.

**What we take from it.** Nothing structural. One discipline worth keeping: publish
judge validation, fairness rules, and a spend ledger alongside the numbers.
If mind-mem ever publishes a retrieval comparison, it publishes on those terms —
one shared model, disclosed budgets, a validated judge, and the harness open — or it
does not publish. A benchmark table without those is marketing.

**The framing to use when asked.** Retrieval quality and governed durability are
orthogonal axes, not competing scores on one. "Which retrieves better" is a fair
question with a measurable answer; "which is the memory system" is answered by which
one can tell you *why* a fact is in the store, *who* approved it, and *what it
replaced*. Same shape as the determinism-vs-accuracy distinction on the compiler
side: the benchmark the field runs is not the property we sell.

- **Status:** Positioning note, 2026-07-30. No work item. Revisit if a governed-write
  competitor appears — that would be a real one, and none of these are.

> Based on recent research (verify claims, revision and artifact rights before reproduction).

## Verified vs. attested: naming the runtime half of trust (2026-07-30)

> A trust-model distinction that we do not currently name.
> **Vocabulary and design constraint only — no format adopted, no conformance
> claimed, no code taken.**
> Based on recent research (verify claims, revision and artifact rights before reproduction).

**The distinction.** Trust in a stored fact separates into two things a consumer
needs to know, and both must exist independently:

- **Verified** — *the definition still matches policy.* Doc-level, slow, recorded
  durably in the store. Answers "has a human confirmed this content against its
  sources?"
- **Attested** — *this particular run produced its value the sanctioned way.*
  Per-call, runtime, **deliberately not stored**. Answers "was this number computed
  by the blessed path, or did the agent improvise?"

The load-bearing argument for keeping them apart: a *stale definition can still
attest cleanly*, and a *freshly-verified definition still requires attestation on
every run*. Collapsing them into one flag loses one of those two failure modes.

**Where mind-mem stands, measured not assumed.** We have the first half and named
it: `propose_update` → `approve_apply` is a durable, human-gated, stored
verification, with `block_lineage`, `contradiction_detector`, `audit_chain` /
`hash_chain_v2` behind it. We have real *pieces* of the second half that were built
for other reasons and are not organised under this concept:

- `apply_engine.write_receipt` / `update_receipt` emit an `APPLY_RECEIPT.md` per
  apply — but that is a receipt *of a governed write*, not of a *read/derivation*.
- `spec_binding.py` binds the active governance config to a content hash and requires
  explicit re-attestation on drift — genuinely attestation-shaped, but scoped to
  configuration, not to a recall result.
- `verify_cli.py` already reports `"no binding — not yet attested"`.

So the gap is specific and worth stating precisely: **nothing attests a recall
result.** When mind-mem answers a query, the caller gets ranked blocks with no
runtime evidence of *which retrieval path produced them*. The degraded-recall marker
shipped on 2026-07-30 (BM25-only fallback surfaced in the response envelope) is the
first true instance of this class — a runtime signal about how an answer was
produced — and it arrived without the vocabulary to place it. That is the argument
for adopting the naming now rather than after three more one-off flags.

**The design constraint we do not relax.** A trust tier derived from an
*actor-string prefix* — a producer writes `human:<id>` into a metadata field and the
"human-reviewed" tier is granted — is an advisory signal, not access control.
We do not do that. A tier that a producer can self-assert is a
claim, not evidence; ours is anchored to the approval gate and the hash chain. If an
attestation surface lands here, its verdict must be **derivable from a recorded
artifact** (which path ran, which config hash, which chain head) and never from a
self-declared field. Same discipline as the codegraph edge-provenance label: assigned
by which pass emitted it, never by a model and never by a threshold.

**What we would take, if this becomes a work item.** The vocabulary, and one
structural rule from it: the attestation verdict is a *runtime artifact and is not
written back into the store*. Storing it would turn a per-run fact into a durable
claim that goes stale exactly the way a credibility score does — the
same reason to record credibility *signals* and refuse to store a *score*,
a discipline already applied to edge provenance.

- **Status:** Vocabulary adopted for internal use, 2026-07-30. Not a schema change,
  not a conformance commitment. Format-level interop is a separate and larger
  question. Sequence any implementation behind a real caller that needs to
  distinguish "this answer came from the full stack" from "this answer came from a
  fallback" — the degraded marker is that caller's first, narrow instance.

## Selective re-injection: mind-mem as an active memory agent (2026-07-31)

> A failure mode of long-horizon agents that we have been designing around without a
> word for it, and an ablation design that bears directly on how mind-mem is consumed.
> **Concept and benchmark design only — no code taken, no numbers reproduced here.**
> Based on recent research (verify claims, revision and artifact rights before reproduction).

**The failure mode.** In a long trajectory, a constraint that is present, visible, and
still inside the context window stops influencing decisions. Not eviction, not
hallucination — the text is right there and the agent has simply stopped treating it
as relevant. That is a *retrieval-time relevance* problem, not a capacity problem, and
it is the reason "we stored it and the caller can recall it" is not the same as "the
caller acted on it."

**Why this is a mind-mem entry and not only a consumer's problem.** Our surface is
built on a pull model: a caller decides to `recall`, and everything else in the store
is inert until asked. There are four ways of exposing a memory
store to a working agent — no exposure, always-on injection, passive store with recall
available, and a *gated* policy that mostly stays silent and speaks only when the
current trajectory conflicts with something stored. The hypothesis is that the gated
arm wins and that **passive exposure is among the weakest**. Our default consumption
pattern is the passive arm. That is a question about *our product surface*, which is why it belongs here rather than
only in a consumer repo's roadmap.

**What already exists, and what is genuinely missing.** Most of the pipeline is
shipped and was built for other reasons:

- `intent_router.py` — 9-type classification with confidence, regex, no model call.
  Viable as a free pre-filter deciding whether to spend anything at all.
- `contradiction_detector.py` — BM25 + optional vector against the committed corpus,
  returning block id, similarity, and conflict type. This is already the
  "does the trajectory conflict with something stored" primitive.
- `agent_bridge.py` — per-agent injection *formatting* (CLAUDE.md / AGENTS.md /
  GEMINI.md / .cursorrules / .windsurfrules / aider conventions).
- The local 4B model is a plausible judge for a one-line yes/no verdict: resident,
  low temperature, already instructed to emit structured output without commentary.

The missing piece is narrow and specific: **`agent_bridge` can format an injection but
cannot deliver one mid-run.** Its own docstring records the filesystem watcher and
per-agent hook installer as deferred. Everything else in the chain exists.

**Delivery is a property of the consumer, and mind-mem should not pretend otherwise.**
A harness with lifecycle hooks (measured 2026-07-31: `SessionStart` and `Stop` are
installed and firing in at least one consuming harness) can carry a
mid-run tap today; a harness that owns its own scheduler can do it properly per step;
an opaque third-party process cannot receive one at all, and writing to its config
file reaches the *next* session, not the running one. mind-mem's job is to expose the
verdict and the formatted line; **claiming delivery it does not control would be the
dishonest part.** The library surface should therefore be delivery-agnostic and say so.

**The discipline that does not relax.** The hypothesis is that a *probabilistic*
judge outperforms *fixed* injection schedules. That cuts against this project's
posture, and the resolution is scope rather than reversal: a trigger verdict is
**advisory, never evidence**. It must not be written into the store, must not appear
in a hash chain, and must never be able to suppress the approval gate — the same rule
already applied to attestation verdicts in the entry above, and to edge provenance:
a runtime judgement stays a runtime artifact. Storing a "the model thought this was
relevant" flag would turn a per-run guess into a durable claim that goes stale.

**Required controls before any gain is claimed.** The load-bearing element is
the *comparison*, not the architecture. If a trigger policy is built here, it closes
only with a four-arm measurement on our own traffic: no injection, always-on, passive
recall-available, and gated. A result showing the gate is no better than passive on
our workload is a valid outcome and closes this entry as a negative finding. Adopting
the architecture without reproducing the comparison would be importing a
conclusion — the failure mode this project has already been burned by once.

- **Status:** Proposed 2026-07-31. Sequenced behind a real consumer that can deliver a
  mid-run injection; without one, this is formatting with nowhere to go. Retraining the
  local judge is explicitly deferred — a fine-tuned variant is weak evidence that
  training is where the gain lives, so a prompt-only baseline must be measured first. Delivery mechanisms
  belong to consumers; this entry covers the verdict surface only.

#### K.2 — Ontology-governed logical knowledge graph (2026-08-19)

Based on recent research (verify claims, revision and artifact rights before reproduction).
The bar for
"knowledge-graph memory" is (a) explicit ontological *and logical* modelling
and (b) genuine multi-hop traversal tooling — and auto-linked
Markdown/YAML traversed by grep is neither.

**Most of that bar we already clear, and this entry does not re-litigate it.**
`knowledge_graph.py` is a SQLite triple store with canonical entities, typed
predicates, aliases, per-edge confidence, source provenance, and validity
windows; `neighbors()` is real BFS N-hop traversal (predicate/direction
filtered, bounded) exposed as `graph_query`; writes route through the
`propose_edge` → `approve_edge` HITL gate. Description-grounded entity
resolution, blocking + LLM-arbitration, answer-with-edge-citations,
cross-source edge confidence, and schema versioning are already open items
in Group K above and are **not** duplicated here.

**What is genuinely absent, verified against the tree (2026-08-19):**

1. `src/mind_mem/ontology.py` exists (OWL-lite: entity types, parent/child
   hierarchy, inherited/required/optional properties, strict validation,
   versioning) — but `grep -c 'ontology' ` returns **0** in all three graph
   write paths: `graph_ingest.py`, `knowledge_graph.py`, and
   `mcp/tools/graph.py`. The ontology is reachable via `ontology_load` /
   `ontology_validate` and is used by `context_core.py` for core export.
   It is *not* consulted before an edge becomes authoritative.
2. `ontology.py` carries **no relation-level semantics** — no `domain`,
   `range`, `inverse`, `transitive`, `symmetric`, `functional`, or
   `disjoint` (grep returns nothing for all seven). Predicates are typed
   as an enum but carry no logical meaning.

Consequence: a triple whose predicate is enum-valid but ontologically
nonsensical (`Person --AUTHORED_BY--> Language`, where `AUTHORED_BY` should
be `domain: Artifact, range: Person`) is accepted today. And because
`PART_OF` has no transitivity declaration, `A PART_OF B` + `B PART_OF C`
cannot derive `A PART_OF C`.

**Two engines, not one (do not conflate).** Validation and derivation are
opposite semantics and must not be built from the same mechanism. OWL
`domain`/`range` are *inferential*: given `Person --AUTHORED_BY--> Language`,
an OWL reasoner concludes `Language is-a Person` rather than rejecting the
triple. An open-world entailment engine therefore **rejects nothing** and
cannot serve as a write gate. The split:

- **Write gate = closed-world shape validation** (SHACL-shaped): a triple
  violating a declared shape is *refused* and becomes a governance finding.
  Absent shape → refuse (fail-closed), never silently admit.
- **Read side = bounded derivation** (Datalog / OWL-RL-lite): derives
  additional views, never rejects and never writes.

Both consume the same relation schema; only the validator gates writes.
Implementers must not build the entailment engine and call it the gate.

**Wedge guardrail (load-bearing):** a reasoner may derive *views*; it must
never mutate source-of-truth memory. Derived facts are materialized views
carrying `rule_id`, `ontology_version`, and `source_edges[]`, and are
excluded from the sealed audit-hash preimage — same rule already applied to
edge confidence and attestation verdicts. Ontology validation is a
*structural* gate that runs **before** the existing HITL gate; it does not
replace or weaken it. Order: extraction → ontology validation → governance
approval → authoritative graph.

- [ ] **GATE — re-open K.2 only after the K.0 backfill produces a populated graph.**
  Collapsed from 14 committed checkboxes on 2026-08-31 after an architectural
  audit. The design itself is careful and was NOT the problem — the SHACL-vs-
  entailment split, fail-closed-independent-of-mode, and `SAME_AS`-never-rewrites-
  an-ID are all the right calls. The problem is that it specifies a deductive
  database for a typed graph holding **103 edges**, which by this roadmap's own
  verification has never been populated in a measured workspace.

  Built as specified it reproduces this codebase's measured disease at 50x the
  size: a tested, wired-to-nothing reasoner, a write gate gating a trickle, and
  temporal-closure logic with no queries to serve. The reachability gate
  (`scripts/check_reachable_modules.py`) already records `ontology.py` as
  imported by no write path — K.2 would add thirteen more of those.

  This roadmap already admitted K.0 is "the true blocker, not a sequencing
  preference" and then kept 14 boxes anyway. **Re-open when there is a populated
  graph AND a measured duplicate / unmatched-surface-form rate**, starting from
  the revised-first-slice order already written below, which is preserved
  verbatim as the design record.

  The same reasoning collapses Group K's resolution-at-scale pipeline: 52
  entities do not have a scale problem. The deterministic-scoring-first item
  (nickname dictionary + Fellegi-Sunter band) is the single survivor there.

<details><summary>The 14 collapsed items, preserved as the design record</summary>

- **Make the ontology executable on write paths** — call ontology
- **Relation schemas in `ontology.py`** — add `domain`, `range`,
- **Closed-world shape validator (the actual write gate)** — the
- **Persist the active ontology per workspace** — currently
- **Bounded deterministic reasoner (OWL-RL-lite / Datalog-style, not
- **Closure must respect time — it currently ignores it** — edges
- **Canonical derivation, so "same query → same answer" is
- **Graph pattern query planning** — extend `graph_query` beyond
- **`GraphEvidencePack` — edge-grounded context packing** — return the
- **`GraphBackend` protocol + reproducible graph benchmarks** — keep
- **Ontology drift as a continuous, per-ingest concern (not a
- **Resolution as reversible `SAME_AS` edges, never ID rewriting** —
- **Deterministic scoring first; the model only in the gray band** —
- **Decide merges on store-held state, never on model-supplied
- **Land the write gate in `dry-run` mode before it rejects** —
- **Close the `Predicate.register()` contradiction (open, contradicts

</details>
      validation inside `graph_ingest`, `propose_edge`, `approve_edge`,
      direct-admin `graph_add_edge`, and entity-observation writes. An
      invalid triple becomes an explicit governance finding; it never
      silently enters the authoritative graph. Bind every entity/edge to
      an ontology version + hash. Custom predicates must be declared in
      the workspace ontology before they are authoritative.
      `inverse`, `symmetric`, `transitive`, `functional`, disjoint entity
      types, and optional cardinality. Prerequisite for both the write
      gate above and any entailment below. Declaring a predicate both
      `symmetric` and `transitive` (e.g. a generic `related_to`) collapses
      its component of the graph into one equivalence class where
      everything reaches everything; such combinations are rejected at
      ontology-load time, not discovered at query time.
      rejecting half of the pair above. Per the write-avoidance ladder,
      evaluate `pyshacl` before hand-rolling; adopt only if it can be
      driven deterministically and offline (no network, no wall-clock),
      otherwise implement the narrow subset we need (domain, range,
      cardinality, disjointness) directly against SQLite. A hand-rolled
      validator is acceptable; a hand-rolled *entailment* engine is not
      when `owlrl` exists.
      process-local via `OntologyRegistry`; an ontology that governs
      authoritative writes cannot live only in process memory. Ontology
      migrations must be explicit, versioned, and replayable.
      full OWL)** — subclass inheritance, inverse/symmetric/transitive
      predicates, domain/range inference. Derived facts are views, never
      writes, and each carries its full derivation path. Type-disjointness
      and logical-incompatibility violations feed the existing
      contradiction/governance system. Over SQLite the transitive closure
      is a `WITH RECURSIVE` view, not a new subsystem — reach for a
      dependency only where recursion alone is insufficient.
      already carry `valid_from` / `valid_until` (`knowledge_graph.py`),
      but nothing in the entailment spec above consumes them. Composing
      `A PART_OF B` (valid 2024–2025) with `B PART_OF C` (valid from 2026)
      derives `A PART_OF C`, a fact that was true at no instant. Every
      derivation is evaluated **as-of** an instant (default: now), and a
      derived view carries the *intersection* of its source edges'
      validity intervals; an empty intersection means the rule does not
      fire. A closure that ignores time silently manufactures history.
      falsifiable** — recursive CTEs return rows in unspecified order and
      a fact reachable by several paths has several equally valid
      derivations. Without a rule, two runs can return the same answer
      with different explanations, and the acceptance gate below cannot
      fail. Required: a total order over derivation paths (shortest hop
      count, then lexicographic by `(rule_id, source_edge_id…)`), so the
      *explanation* is bit-identical run to run, not merely the conclusion
      — the same discipline the compiler's byte-identity gate applies to
      output.
      `entity + depth + predicate` into a bounded pattern API with typed
      variable constraints, traversing graph indexes only (never grepping
      Markdown/YAML). Score paths on edge confidence, provenance quality,
      temporal validity, contradiction state, and hop penalty, under hard
      bounds on hops/fan-out/budget.
      minimal supporting triples + citations rather than pulling whole
      source blocks into the recall set (today's `kg_fusion` path finds an
      edge, then hydrates the source block). Fetch full blocks only on
      explicit demand. This is the K.2 half of the Group L
      utility-per-context-token metric: measure **tokens consumed per
      correctly answered graph question**.
      SQLite as the zero-infrastructure backend; prove equivalent scale via
      a second backend (PostgreSQL recursive CTEs or a graph adapter).
      Benchmark 1-hop / 2-hop / 3–5-hop, high-fanout nodes, temporal edges,
      ontology violations, and contradictory paths. Track answer accuracy,
      path precision/recall, ontology-violation detection rate, latency,
      nodes visited, and context tokens. **The benchmark must distinguish
      lexical retrieval from genuine relational reasoning** — otherwise it
      measures the retriever, not the graph.
      design-time one)** — the items above treat schema conformance as a
      gate applied to a corpus; in practice every new ingest *re-opens*
      the resolution question. `EntityRegistry.resolve()` mints a fresh
      entity for any surface form absent from `aliases`, so duplicates
      accrete continuously rather than arriving all at once, and the
      divergence is discovered at query time rather than at write time.
      Required: (a) resolution runs on every ingest, not once at schema
      design; (b) an unmatched-surface-form rate tracked as a governance
      signal, so drift is observable before it is a graph-quality
      problem; (c) a periodic re-resolution pass over already-authoritative
      entities as the alias table and per-entity descriptions improve
      — proposing merges through `propose_edge`/HITL, never rewriting
      source-of-truth silently; (d) ontology-version pinning per entity
      so a schema migration makes affected entities explicitly stale
      rather than retroactively reinterpreting sealed history.
      Depends on the description-grounded resolver and blocking +
      LLM-arbitration items in Group K; this entry is the *when*, those
      are the *how*.
      the Group K resolver items imply an approved merge collapses two
      entities into one id. That is the one irreversible mutation in an
      otherwise append-only store: it destroys the distinction it acted
      on, so a wrong merge cannot be undone from the record, and any
      block already citing the losing id is silently re-pointed. Instead a
      merge asserts a `SAME_AS` edge (HITL-gated like any other), and
      "the entity" becomes a **union-find view** over the `SAME_AS`
      component. Un-merging is retracting one edge. This is exactly the
      derived-views-never-mutate rule the reasoner already obeys — the
      original entry simply failed to apply it to entity resolution,
      which is where it matters most.
      `_canonicalise()` is lowercase + whitespace-collapse only
      (`knowledge_graph.py`; its own docstring says "no fuzzy matching, no
      embeddings"), so `Dave` and `David Smith` mint two entities. Most of
      that gap closes with no model call: a nickname/diminutive dictionary
      and a transliteration table are deterministic, auditable, offline,
      and long-solved. Above that, a Fellegi–Sunter-style match-weight
      score (per-field agreement weights, summed into a log-odds) yields
      an explainable weight waterfall and a tunable threshold pair —
      auto-merge above, auto-reject below, **model arbitration only
      between**. This narrows the LLM's role from "resolve entities" to
      "adjudicate the ambiguous band," which is the only part needing
      judgment.
      labels** — a merge proposal must be evaluated against the canonical
      record the store holds for each entity id, not against the
      proposing model's *description* of what it is merging. A gate that
      reads the caller's own summary of its action validates the summary,
      not the action, and is decorative under an adversarial or merely
      sloppy proposer. Proposals reference opaque entity ids; the
      reviewer's rendering is resolved server-side at review time.
      every item above describes a validator that *refuses* a
      non-conforming write. There is no described way to turn it on. On a
      populated graph the first enforcing build rejects some fraction of
      existing callers, so the rule either ships broken or never ships;
      the predictable outcome is that the correct rule is written and
      left switched off. The gate therefore needs two modes from the
      start: **`dry-run`** (evaluate, record the decision and what it
      *would* have refused, forward the write) and **`enforce`** (refuse)
      — the same two names the orchestrator uses, deliberately, so a rule
      means the same thing in both stores. Both modes write the same
      decision row, distinguished by mode, so a `dry-run` trail is
      directly comparable to what enforcement would produce; that
      comparability is the entire value. A rule is authored, run against
      live ingest in `dry-run`, read out of the decision record, and only
      then promoted. The mode in force is itself part of the record —
      a validator whose mode is inferred rather than stated cannot be
      audited after the fact.
      **Fail-closed stays independent of mode**: `dry-run` governs what
      happens to the *write*, never what happens to a *broken rule* — an
      unparseable or absent shape still refuses. Cross-repo: this is the
      mind-mem half of the matching orchestrator item.
      the gate above)** — this entry states custom predicates "must be
      declared in the workspace ontology before they are authoritative."
      That is **false today**: `Predicate.register()`
      (`knowledge_graph.py:84`) mints a live predicate from an arbitrary
      string with no ontology consultation, and `from_str` then resolves
      it alongside the closed enum. Until registration routes through
      ontology declaration, the acceptance gate below is unmet by
      construction. Recorded as a known contradiction rather than left as
      an aspirational sentence.

**Acceptance gates.** No graph write path bypasses ontology validation; a
domain/range-invalid relationship cannot enter the authoritative graph;
same graph + same ontology + same query yields the same derivation **under
the declared canonical path order** (the conclusion *and* its explanation
are stable, not just the conclusion); no derived fact spans an empty
validity intersection; every approved merge is reversible by retracting a
single edge, with no source-of-truth id rewritten; every
inferred answer is explainable back to authoritative source edges/blocks; a
multi-hop query is answerable from a compact evidence pack without loading
source documents in full; an unmatched-surface-form rate is observable per
ingest, and a re-resolution pass proposes merges without mutating
source-of-truth. No enforcing validator is
promoted without a prior observe-mode run over live ingest whose recorded
would-refuse set was read; the mode in force is recorded with each
decision, never inferred; a malformed shape refuses in `dry-run` exactly
as it does in `enforce`.

- **Status:** Proposed 2026-08-19; revised 2026-08-21 after an
  architecture review. Sequenced **behind Group K.0** — graph population
  remains the bottleneck, and an ontology-governed write gate on a sparse
  graph gates almost nothing. Verified 2026-08-21: no populated `knowledge_graph.db`
  has been measured, so the graph has never been shown
  populated and no duplicate-rate measurement is possible yet — which
  makes K.0 the true blocker, not a sequencing preference.

  **Revised first slice.** The original entry named relation schemas as
  the honest first slice. That is the *cheapest* item, not the highest
  leverage: it gates nothing while the ontology is still process-local
  (`OntologyRegistry`), so schemas would be declared and then not
  enforced. Corrected order — (1) a duplicate-rate / unmatched-surface-form
  report over a populated graph, so the problem is measured before it is
  engineered; (2) persist the active ontology per workspace with a
  canonical hash, so a declared schema is durable enough to gate on;
  (3) the closed-world validator on the write paths; (4) relation
  semantics and the derivation engine last, once there is something to
  reason over. Item (1) is blocked on K.0 by construction.

  **Deliberately not adopted.** Embedding-similarity or GNN link
  prediction for resolution, and PageRank-style graph retrieval, are the
  current fashionable alternatives; both are rejected here because a
  non-explainable, non-deterministic scoring function cannot satisfy the
  derivation-path and bit-identity gates above. Determinism is the
  constraint, not an oversight.

  The reasoner is explicitly scoped *below* full OWL: unbounded entailment
  on a memory store is a latency and explainability hazard, not a feature.

### Group L — Recall utility per context token + prescriptive blocks (2026-08-06)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Raw interaction history should be transformed into structured, reusable knowledge
before retrieval, and — the part that matters here — memory should be evaluated on a
**utility-against-consumption** axis: how much decision-relevant information a
memory module contributes *relative to how much of the agent's context window it
consumes*. Stored knowledge also splits into **propositional** units (facts) and
**prescriptive** units (reusable skills/strategies), the cognitive-science
distinction between knowing facts and knowing how to perform a task.

**What is genuinely new to us is the metric, not the architecture.** The structured-
units-over-raw-logs position is already this project's design: `knowledge_graph.py`,
`category_distiller.py`, `causal_graph.py`, `graph_recall.py`, and `intent_router.py`
all predate this item. What we do *not* have is
a published number for **what a token of recall buys**. The machinery to *spend* a
budget exists — `pack_recall_budget(query, max_tokens=2000, limit=20)`
(`mcp/tools/recall.py:394`), `compressors.py`, `evidence_packer.py`,
`_recall_tokenization.py` — and every one of them takes a budget as input while
reporting nothing about yield. That asymmetry is the gap: the project can say how
much context it consumed and cannot say what the consumption was worth.

- [ ] **L1 — Recall utility per context token.** Define and publish a utility-against-
  consumption measure for `pack_recall_budget` and the recall path generally:
  decision-relevant content delivered per token of context spent. Requires a
  ground-truth set on our own corpus, not a borrowed benchmark — now specified in
  [`docs/design/eval-set-ground-truth.md`](docs/design/eval-set-ground-truth.md),
  shared with M7 and deliberately written before either consumer so it is not
  built to fit only one of them. **Close condition is
  one-sided and decision-shaped, matching the criterion-gate rule used elsewhere in
  the ecosystem:** a measured curve of utility against `max_tokens`, on our traffic,
  with the honest possibility that the current default (2000) is already at or past
  the knee. A result showing no headroom closes this as a negative finding and is a
  valid outcome — the point is to make the claim measurable, not to make it flattering.

- [ ] **L2 — Prescriptive blocks (EVALUATE, not committed).** Assess whether a
  procedural/prescriptive block kind — recall returns *a strategy*, not *a fact* —
  earns a place in the governed store. The corpus today is overwhelmingly
  propositional (decisions, entities, projects, references). Note that `skill_opt/`
  is **not** this: it optimizes skill *definitions* offline; a prescriptive block
  would be a retrievable unit inside the memory itself. Open question, and the
  reason this is EVALUATE rather than a commitment: a strategy is a claim about
  *what worked*, which is exactly the kind of assertion that goes stale silently and
  that the contradiction-detection surface was built to catch for facts. Adding a
  block kind whose staleness is harder to detect than a fact's would trade recall
  breadth for governance strength — the wrong direction for this project.

**The discipline that does not relax.** The product here is *governed*: HITL-gated
proposals, contradiction detection, audit chain, provenance. Governance and retrieval quality are different
claims and L1 must not blur them — a utility number is a **retrieval-quality**
statement and carries no governance weight. It must not be written into a block, must
not enter a hash chain, and must never influence the approval gate. The same rule
already applied to attestation verdicts and trigger verdicts in the entries above: a
measurement artifact stays a measurement artifact.

**Positioning note (not an implementation item).** L1 must not blur retrieval
quality with governance: state the distinction rather than argue it. Retrieval quality
and auditability are orthogonal properties, and this project competes on the second.

- **Status:** Proposed 2026-08-06. L1 is the sequenced item and is worth doing on its
  own merits — it converts an architectural claim into
  a measurable one. L2 is explicitly EVALUATE and should not be built until L1 has a
  number, since a second block kind changes what "utility" is being measured over.

---

### Group M — Silent-failure gates for the retrieval and write paths (2026-08-17)

Based on recent research (verify claims, revision and artifact rights before reproduction).
A three-tier agent memory (semantic /
episodic / procedural) over a vector-indexed key-value store is a common reference design. The *architecture*
is nothing new to this project — the tiering is a textbook Tulving taxonomy and
the governed store already carries those categories, with contradiction
detection, HITL proposals, and an audit chain. What is in scope is narrower and better: a set of **failure
modes that produce no error**, and the cheap empirical checks that expose them.
Every item below is a gate or a write-policy change, not an architecture change,
and none of them pulls in a new dependency.

The organizing observation: this project measures retrieval quality in aggregate
(`governance_bench.py`, `retrieval_trace.py`, `calibration.py`) and therefore
cannot distinguish "the corpus does not contain it" from "the corpus contains it
and retrieval structurally cannot reach it." Those have identical symptoms and
different fixes. M1–M3 separate them.

**Specs.** Design documents carry the implementable detail for the items
below:

| Item | Spec |
|---|---|
| M1 | [`docs/design/m1-embedded-field-vocabulary.md`](docs/design/m1-embedded-field-vocabulary.md) |
| M2, M3 | [`docs/design/m2-m3-namespace-retrieval-properties.md`](docs/design/m2-m3-namespace-retrieval-properties.md) |
| M4 | [`docs/design/m4-closed-set-slots.md`](docs/design/m4-closed-set-slots.md) |
| M5 | [`docs/design/m5-enforcement-in-code-audit.md`](docs/design/m5-enforcement-in-code-audit.md) |
| M6 | [`docs/design/m6-negative-results.md`](docs/design/m6-negative-results.md) |
| M7 (blocker) | [`docs/design/eval-set-ground-truth.md`](docs/design/eval-set-ground-truth.md) |

M7 itself stays unspecified on purpose: specifying a harness before its ground
truth exists would fix the wrong shape. What *is* specified is the blocker —
the ground-truth eval set, which gates **both** L1 and M7 and which neither
entry previously defined. That document is the highest-leverage unblocking item
in either group, and it is also the one most likely to be built badly, since a
mislabelled eval set still produces confident numbers.

- [x] **M1 — Embedded-field / query-vocabulary alignment — MEASURED 2026-08-31.**
  Closed with a number, which was the whole point. A/B in
  `benchmarks/embed_augmentation_ab.py`, pinned by
  `tests/test_embedding_augmentation_probe.py`, all-MiniLM-L6-v2:

  | corpus | | top1 | mean margin | inter-block spread |
  |---|---|---|---|---|
  | symptom query vs resolution text | raw | 80% | +0.0944 | 0.1083 |
  | | augmented | 80% | **+0.1156** | 0.1068 |
  | near-duplicate boilerplate | raw | 12% | −0.0067 | 0.0021 |
  | | augmented | 25% | −0.0056 | **0.0012** |

  **Finding 1 — the suspicion was wrong, and that is a result.** Augmentation
  does NOT cause the vocabulary-mismatch collapse. It is mildly POSITIVE on
  ordinary content: identical top1, margin better by +0.021. The negative
  finding stands with evidence instead of the previous state of no number.

  **Finding 2 — the real exposure is boilerplate, and it is worse than
  suspected.** 12.5% top1 over 8 blocks is EXACTLY random, the mean margin is
  NEGATIVE (the right block scores below the best distractor), and an
  inter-block cosine spread of 0.002 means the vectors are indistinguishable.
  The vector leg contributes nothing there and BM25 silently does all the work.
  Augmentation makes the spread WORSE (0.0021 → 0.0012) by adding still more
  shared text to records that were already near-identical. This is the shape
  a downstream consumer's memory module actually writes, so it is a live consumer, not a
  hypothetical.

  Both are pinned as tests, including the boilerplate case as a KNOWN
  LIMITATION — if a later change makes it rank properly the test fails and the
  claim must be updated, rather than the limitation quietly disappearing.

  **Follow-on, not done here:** the fix for finding 2 is an embed-vs-store
  split in the store's own API (embed a designated field, carry the rest as
  sibling keys that are stored and returned but never vectorised). That is a
  surface change and belongs behind its own review decision.
  A vector store retrieves on whatever field carries the vector. If the embedded
  text is phrased in the vocabulary of the *answer* while queries arrive phrased
  in the vocabulary of the *problem*, the vectors never meet: nothing errors, no
  score looks anomalous, and recall silently returns wrong-but-plausible blocks
  forever. The remedy is to embed only a designated
  symptom field and carry diagnosis/resolution in sibling keys that are stored
  and returned but never vectorized.
  **Our exposure is concrete and the opposite shape.**
  `VectorBackend._augment_for_embedding` (`recall_vector.py:312`) prepends
  category, speaker, date, and a 50-char tag slice into the *same* string that
  gets embedded — metadata and content share one vector, with no way to embed one
  field and merely store another. That was a deliberate disambiguation choice
  ("it cost $50" needs an anchor) and it may well be net-positive; the point is
  that **it has never been measured against the failure it can cause**, and the
  tag-slice truncation at 50 chars is an arbitrary boundary inside a vector.
  Deliverable: a probe test that queries a corpus in problem-phrasing against
  blocks written in resolution-phrasing and asserts the score separation does not
  collapse, plus an A/B of augmented vs. raw embedding on our own corpus. Honest
  possible outcome: augmentation wins and this closes as a negative finding with
  a number attached — which is still strictly better than the current state of
  having no number at all.
  **A live consumer instance, worse than the Python one (added 2026-08-17).**
  A downstream consumer's memory module writes fixed-format witness records, and every
  write it makes goes through one flat string that is *both* the
  stored record and the embedded text, and the records are queried back through the
  same flat format. Two properties make this the pathological case for
  a vector index: the embedded text is near-constant boilerplate differing only
  in an id and a hash, so inter-block cosine variance is close to zero and
  similarity ranking carries almost no signal; and the fields a caller would
  actually discriminate on (`spec_hash`, `timestamp`, failed-invariant names) are
  fused into that same string rather than available as sibling keys. The probe
  set must therefore include a **synthetic-boilerplate corpus**, not only a
  symptom-vs-resolution corpus — the near-duplicate case is what a real caller
  produces, and it is the one where a floor (M3) and a vector leg are both
  useless while BM25 silently does all the work. Note this is an exposure in the
  *store's own API shape*, not a consumer bug: nothing in the surface offers an
  embed-vs-store split for a caller to use.

- [~] **M2 — Namespace-property round-trip test.** The current candidate asserts *empirically*, per
  namespace, what is reachable by search versus only by direct get, with the
  retrieval scores printed. Workspace, shared, agent, and explicitly declared
  top-level custom roots have direct-get/search controls; the MCP selector
  binds admission to the requested namespace and caller identity. The candidate
  also covers encrypted custom files and refuses local Markdown fallback when
  configured PostgreSQL is empty or unavailable. The empty-result refusal has
  a real PostgreSQL control. These tests now assert reachability alongside ACLs;
  a complete hosted deployment matrix remains open.

- [~] **M3 — Per-namespace relevance floors.** The current candidate accepts and applies declared per-namespace floors, but numeric calibration remains open. A single similarity threshold
  across differently-shaped namespaces is wrong in both directions. An unbounded,
  mostly-irrelevant corpus needs a floor to suppress noise; a small bounded
  per-entity record needs *no* floor, because a floor drops the one durable fact
  on a query that never uses its vocabulary. Make the floor a per-namespace
  property with the evidence recorded — a floor is justified by a measured
  score gap (orders of magnitude between a correct hit and noise)
  rather than a vibe, and any floor we set should carry the same kind of
  measurement. Depends on M2 for the measurement surface.

- [x] **M4 — Enum-keyed upsert slots inside the governed path (best product
  value).** For *bounded* fact spaces, prevent contradiction structurally instead
  of detecting it after the fact. File each fact under a topic slug drawn from a
  **closed set**, so a second statement on the same topic collides by
  construction — an exact key collision, not a fuzzy similarity match that can
  miss. The closed set is the load-bearing part: an open-ended topic string lets
  an extractor file `plan` on Monday and `plan_tier` on Friday, and the two
  contradicting facts never collide at all.
  **This is genuinely orthogonal to what we have.** `contradiction_detector.py`,
  `conflict_resolver.py`, and `compiled_truth_contradictions` are all *detective*
  — they run after two conflicting facts coexist and depend on detection finding
  them. Enum-keyed slots make coexistence impossible for the bounded case, at
  zero detection cost and with no false negatives.
  **Where a plain upsert is wrong:** a silent-overwrite upsert has no
  proposal, no lineage, no rollback. Ours must route the supersession through
  `propose_update` → `approve_apply` so the replacement is a *recorded,
  reversible event*. That combination — exact slot collision plus an audit trail — is
  strictly better than either side alone, and it is the honest reason to build it
  rather than adopt an outside store's upsert.
  **Residual risk, stated plainly:** the model still chooses the slug. This moves
  the failure from "forgets what it wrote" to "picks the wrong enum member" —
  narrower and *validatable* (a closed enum rejects an invented member), but not
  eliminated. Say so rather than claiming contradiction is solved.
  Note also the escape hatch's cost: free-form facts with no natural identity have
  nothing to collide on and therefore accumulate. That trade is acceptable and
  should be stated; what should **not** be used is content-hash keying at
  demo width (32 bits is collision-prone as a durable identity scheme).
  **The precedent is internal and one layer up (re-sourced 2026-08-17).**
  An internal drift check applies closed-set discipline to *meaning* rather
  than to keys: it enumerates the mutation classes that corrupt
  a contract — obligation weakened to suggestion, default inverted, scope
  narrowed — and asserts against that fixed list. Same
  move as M4: enumerate the space so the violation is *structural* instead of
  detected. It is the house style, not a one-off, so M4 should cite that
  internal drift check as its precedent.

- [~] **M5 — Enforcement-in-code audit, closing with capability flags
  (rescoped 2026-08-17).** Sweep for every place a governance or privacy property
  in this project rests on an *instruction to a model* rather than on code that
  executes. The principle in one line: a summarizer is *told* not to include
  names, but a prompt is a request — a scrub function is what actually holds.
  This project already argues exactly that for `propose_update` versus "the model
  will remember"; the audit confirms we live by it everywhere else, particularly
  on any path where redaction, scoping, or exclusion is currently prompt-shaped.
  **Historical first-pass observation (2026-08-17):** `scrub`/`redact` vocabulary
  occurred in essentially one CLI file. That observation described the pre-gate
  tree; it is not a current claim that the write path, distillers, compaction,
  export, or graph-answer paths lack enforcement.
  **The close condition is a mechanism, not a document.** The original scope
  ended at "a ranked list with a code-enforced replacement for each", which
  leaves every finding in the same unenforced state it was found in. The
  ecosystem already has the right pattern: the policy engine ships **fail-closed
  capability flags** for its optional checks (its mutation scan and its signature
  verification). Each flag reports "unsupported" by default and is paired with a
  link-time dependency, so a missing backend fails at link time rather than
  silently returning a passing default. Its drift check reads the flag and
  reports "not equivalent" when the scan is unsupported, so an empty or undefined
  mutation list can never make a result equivalent (forgery by absence). mind-mem
  applies the same rule: a check whose backend is missing or unsupported reports
  failure, never a passing default.
  This is the structural pattern used by the current gates. The summary/chat
  output gates and graph-context binding (`1bbf8e5f`) are implemented in the current candidate;
  semantic entailment remains **not established**, and the full inventory of
  remote/vector model-output consumers is not exhaustive. Chat and graph answers
  now expose this status through a runtime-derived field and one unavailable
  capability predicate. `semantic_required` requests on the Python/MCP chat and
  graph API/CLI paths abstain before generation. Actual authenticated MCP and
  contradictory-but-cited prose controls distinguish that refusal from existing
  structural grounding. This closes the bounded semantic-capability finding,
  not the remaining consumer inventory or semantic verifier implementation.
  Keep the audit and the remediation separate passes regardless: bundling them
  guarantees the sweep stops at the first interesting finding.

- [x] **M6 — Negative results as a recorded outcome.** Record what was
  *attempted and did not work*, not only what resolved. A record carrying only
  the successful fix teaches nothing about what to skip, and skipping known dead
  ends is most of what accumulated experience actually buys.
  **Correction to this entry's original wording:** it said "field on *episodic
  blocks*", borrowing the tier name used in other memory systems. There is no episodic tier in
  this codebase — verified 2026-08-17, `episodic` appears nowhere in
  `src/mind_mem/`, and "semantic" exists only as a retrieval axis
  (`observation_axis.py:47`), not as a memory tier. The real taxonomies are
  topical and there are **two of them that disagree**: 13 labels in
  `CategoryDistiller.DEFAULT_CATEGORIES` (`category_distiller.py:103`) and 20 in
  `_recall_scoring.py:330`. So M6 is "make a negative outcome representable at
  all" on the kinds where a dead end can occur (`bugs`, `decisions`,
  `workflows`) — not a field on a tier we do not have. The taxonomy split is a
  separate finding, noted in the spec, and M6 must not be the change that
  silently picks a winner between the two lists.
  The precedent is local: the research loop's
  dead-end registry is append-only with a deterministic key, a
  closed outcome vocabulary, and a capped reward channel
  — independent evidence the pattern is right rather
  than borrowed novelty. It also has a **truncated junk row**, which is the
  direct argument for validating entries on append.
  Cross-repo: the research loop's roadmap carries the matching item.

- [ ] **M7 — Tier-ablation gate (blocked, sequenced last).** Measure what recall
  *loses* when one tier goes dark: a frozen config with one boolean per tier,
  five runs (all-on, minus-semantic, minus-episodic, minus-procedural, and a
  no-memory floor row), each tier's absence producing a specific diagnosable
  failure rather than a single aggregate score. This is the same discipline as
  the one-sided criterion gate used elsewhere in the ecosystem: isolate one
  variable so the delta is attributable. **Blocked on a ground-truth eval set on
  our own corpus, which does not exist yet** — the same blocker as L1, and the
  two should share it. Do not build the harness before the eval set; a scorecard
  over a corpus with no ground truth is a number that means nothing.

**Sequencing.** M1 and M5 structural gates are now implemented in the current
candidate; retain the M5 semantic-entailment and inventory review as open work.
M2 is next, since M3 depends on its measurement surface. M4 has a specification and implemented governed slot controls; its write
semantics remain subject to the release and cross-backend checks. M7 waits on the shared L1/M7 eval
set.

**The discipline that does not relax.** Everything here is a *retrieval-quality*
or *write-policy* mechanism. None of it carries governance weight: a floor, a
score, an ablation row, or an alignment probe result must never be written into
a block, never enter a hash chain, and never influence the approval gate. Same
rule already recorded for attestation verdicts, trigger verdicts, and Group L's
utility number — a measurement artifact stays a measurement artifact.

**Basis.** No outside code is adopted and no dependency is added. The items in this group are
*silent-failure* classes worth gating, and every mechanism below is internal
precedent: M4's closed-set discipline, M5's fail-closed capability flags, M6's
negative-results registry, and M1's worst instance (a downstream consumer's own
memory module). The patterns are already running here and were merely not yet
applied to the store.
Cross-repo: the research loop's roadmap carries the matching items (the
dead-end-registry symmetry for M6, and the ablation pattern applied to loop
components).

- **Status:** M1, M4, and M6 have implementation evidence; M5 has implementation evidence for output screening and graph-context binding but remains partial because semantic entailment and complete remote/vector inventory are unverified. M2 and M3 remain partial. M7 is explicitly blocked and must not be started before the eval set exists.

---

### Group N — Chunk boundary policy + chunk-provenance anchoring (2026-08-24)

Based on recent research (verify claims, revision and artifact rights before reproduction).
A document-partitioning library was reviewed and not adopted: its *parsing* layer is
redundant here, and its heavy dependency stack and default-on network telemetry from
inside the document path are disqualifying. For a store that ingests private and
partner documents, a default-on beacon in the ingest path is disqualifying on its own.
**No dependency is added by anything below.**

What is in scope is narrower: two ideas about *chunking*, which is
the part this project's own chunker does not fully cover. `smart_chunker.py`
(803 lines, zero external deps) already does semantic-boundary segmentation,
code-block preservation, header context tracking, small-chunk merging, and — the
better half of the idea — `start_char`/`end_char` offsets into the
source document (`Chunk`, `smart_chunker.py:92`). An offset span is strictly
better than retaining copies of the source
elements in chunk metadata: it is cheaper, and it is *anchorable*. That is the
seam N2 exploits.

**The 5.0.0 deletion blocker was reversed in 5.0.1.** `smart_chunker.py`
and its tests are present. `recall_smart_chunk.py` wires it into the BM25
chunk-scoring path behind `retrieval.smart_chunking.enabled`; the actual
flag-on score change and flag-off identity are covered by
`tests/test_smart_chunker_wiring.py`. This resolves the historical claim that
Group N had no implementation to extend. **N2 ingestion anchoring is now
implemented in `e8e2c809`** for the opt-in Markdown/agentmem path, using raw
source identity and existing PROPOSE/APPLY metadata; `b959afa6` is the separate
symlink hardening follow-up. No parallel chain or evidence enum member was added.

- [x] **N1 — Soft maximum as a distinct boundary control.** The chunker today has **SHIPPED — the checkbox contradicted the entry's own text, which already read "LANDED 2026-08-24".** `SmartChunkerConfig.soft_max_chunk_size` / `soft_max_boundary_score` (`src/mind_mem/smart_chunker.py`), consulted by `_merge_segments_into_chunks`, which also gave the previously-dead boundary scorer a caller.
  a hard ceiling (`max_chunk_size`, default 1500) and a merge floor
  (`min_chunk_size`, default 100), and nothing in between:
  `_merge_segments_into_chunks` (`smart_chunker.py:361`) closes a group *only*
  when the next segment would breach the hard ceiling. The consequence is that a
  strong semantic boundary arriving at 60% of the ceiling is ignored, and the
  chunk runs on until an arbitrary character budget — not the document's
  structure — decides where it ends. A better design separates these into a
  soft threshold ("close here if a boundary presents itself") and a hard one
  ("close here regardless"), which makes structure the primary signal and size
  the backstop rather than the other way round.
  **A second, sharper finding from the same inspection.** `_score_boundary`
  (`smart_chunker.py:289`) computes a boundary strength and **its return value is
  never consulted by the merge loop** — the loop's own comment at line 361 says
  "we might want to force-split the current segment instead" and then does not.
  Boundary scoring is already implemented and currently dead on this path. N1 is
  therefore not "add a feature": it is *wire the existing scorer to a soft
  threshold*, which is the cheapest item in this group and the one with the
  clearest before/after.
  Deliverable: `soft_max_chunk_size` on `SmartChunkerConfig`, consulted against
  `_score_boundary` in the merge loop; default set so current behaviour is
  preserved unless opted into. Gate: a chunk-stability test asserting that
  identical input yields identical spans, since chunk boundaries feed recall and
  a silent boundary shift is a silent recall change.
  **Measured, 2026-08-24 — the failure is reproducible in one line.** A synthetic
  document of six `## Section` headers, each followed by a short paragraph (1296
  chars total, 12 segments), chunks to **exactly one chunk spanning `(0, 1296)` and
  swallowing all six headers**. Six strong structural boundaries were available and
  none was taken, because the document never reached the 1500-char hard ceiling —
  the only condition the merge loop tests. This is the before-picture for N1 and it
  doubles as its acceptance test: after the change, the same input must split on
  those headers. Also confirmed in the same run: **chunking is deterministic**
  (identical spans across repeated runs on identical input), so the stability gate
  above is asserting a property that holds today rather than one that needs to be
  established first.
  **LANDED 2026-08-24.** `soft_max_chunk_size` (default `0` = disabled) +
  `soft_max_boundary_score` (default `0.5`) on `SmartChunkerConfig`; the merge loop
  now consults `_score_boundary` once a group reaches the soft ceiling, closing it
  early only on a boundary at or above that score. `_score_boundary` is no longer
  dead on this path. Default behaviour is byte-for-byte unchanged (opt-in, because
  boundaries feed recall). Validation rejects a negative soft max, a soft max above
  the hard max, and an out-of-range score at both public entry points. The measured
  acceptance case now splits 1 chunk → 3, each boundary landing exactly on a `##`
  header. Gates: 110 chunker tests pass, mypy clean, ruff check + format clean,
  bandit clean.
  **Pre-existing finding surfaced while gating N1 (not caused by it).**
  `max_chunk_size` bounds the chunk **span**, not the final `chunk.text`:
  `overlap_sentences` prepends a trailing sentence *after* the size decision is
  made, so returned text can exceed the "hard" ceiling. Measured against this file
  without N1 — **12 of 13 chunks overshot a 300-char ceiling, by up to 34
  characters**. The N1 tests therefore assert the true invariant (span ≤ ceiling)
  and a monotonicity guard (enabling the soft max may only close chunks *earlier*,
  never later). Worth deciding separately whether the ceiling should be documented
  as span-bounding or enforced on final text; N1 changes neither.

- [x] **N2 — Chunk-provenance anchoring: `(doc_hash, start_char, end_char)`.**
  **IMPLEMENTED in `e8e2c809` (2026-09-14), with source-file symlink
  refusal integrated by `38c3edb7`.** The opt-in importer path for Markdown and agentmem note trees
  chunks decoded UTF-8 source text and records raw-byte `DocumentHash`, validated
  `DocumentSource`, `DocumentStartChar`/`DocumentEndChar`, chunk index/total,
  chunker id/version, and deterministic configuration digest. The importer
  rejects ambiguous source identities, invalid bounds, stale hashes, wrong
  encoding, and chunk/config mismatches before a block can be staged.

  The existing evidence chain receives one canonical flat anchor-set digest and
  one domain-separated batch Merkle root per import plan in the existing
  proposal/apply metadata. No parallel ledger or new evidence action was added;
  `EvidenceChain` remains the authority and the anchor remains provenance rather
  than ranking or approval evidence. `tests/test_importers_quarantine.py` covers
  the nonempty chunked-import path, exact raw-byte/hash and offset checks, Merkle
  leaves/proofs, chain linkage, and mutation refusal. `b959afa6` adds the
  source-file and symlink boundary controls; it is not a PDF or arbitrary
  document-format claim.

  **Limits:** this is opt-in and currently scoped to Markdown and agentmem note
  trees. The importer does not claim PDF extraction coverage, portable external
  witnessing, or semantic truth of imported text. `DocumentStartChar` and
  `DocumentEndChar` index the pinned UTF-8 decoded source while `DocumentHash`
  covers the raw bytes; non-UTF-8 or unsupported source adapters are refused.
  Chunk anchoring does not influence recall ranking or governance admission.

  <details>
  <summary>Historical design review and architectural rails (2026-08-24)</summary>

  The observations below refer to the reviewed August tree, not the current
  implementation described above. The existing-chain and provenance-only
  architectural constraints remain applicable.

  **Architectural rails, non-negotiable:**
  1. **mic@3 + MAP is the evidence layer; JSON stays the interop boundary.**
     This item must not become a reason to treat mic@3 as a document-interchange
     format. The anchor is a hash triple sealed into the existing evidence
     surface — not a document envelope.
  2. **No new repo, no new cross-repo seam.** This lands inside mind-mem's
     existing evidence surface. The byte boundary remains the only cross-repo
     coupling.
  3. **The anchor is provenance, not governance.** Consistent with the rule
     already recorded for attestation verdicts, trigger verdicts, Group L's
     utility number, and Group M's floors: a provenance anchor records *where a
     chunk came from*. It must never be read as a quality signal, must never
     influence ranking, and must never gate approval.
  **Design points, confirmed by independent re-verification of the code (2026-08-24).**
  Approved in shape and re-sequenced, with four design points:
  1. **Anchor in the EXISTING `EvidenceChain` — never a second chain.** A separate
     provenance chain was rejected: it doubles the verify surface, splits the audit
     story, and violates rail 2 in spirit. But **not one evidence record per chunk**:
     `EvidenceChain` fsyncs every append, verifies every record at load, and hard-caps
     at 1M entries (`_integrity_compromised` beyond it). Per-chunk records would flood
     a chain built for low-volume human-gated decisions and brick verification with
     mechanical data. Correct shape: the triple lives in **block/chunk metadata in the
     store**, and is **sealed** into the chain via the `metadata` dict of the
     governance records that already fire (PROPOSE/APPLY). The v3 evidence preimage
     already hashes `metadata` (`evidence_objects.py:156-167`), so it becomes
     tamper-evident for free — the same precedent as the existing `spec_hash`.
     For bulk attestation, seal one **Merkle root** over a document's chunk anchors as
     a single record (`verify_merkle` already exists on the MCP surface).
  2. **`EvidenceAction` is closed and stays closed.** Seven-member `str` Enum;
     `from_dict` does a strict `EvidenceAction(...)` lookup, so an unknown member is a
     deserialization failure for every existing reader, and `_map_action` collapses
     unknowns to APPLY. No `ANCHOR`/`INGEST` member. Rail 3 settles it: a provenance
     record is not a governance *action*, so it rides in metadata of existing actions.
     This also keeps old chains readable by old code.
  3. **`doc_hash` binds RAW BYTES, not normalized text.** Same rule as mic@3
     (`trace_hash` anchors canonical bytes, never lossy text): hash exactly the bytes
     that entered the pipeline. Normalized-text hashing severs the tie to the on-disk
     artifact and lets normalization drift silently invalidate anchors. **Coherence
     requirement this creates:** `start_char`/`end_char` index into *decoded text* while
     `doc_hash` covers *bytes*, so the triple is only verifiable if the bytes→text
     derivation is pinned — UTF-8 explicitly, and any non-trivial extractor (PDF→text)
     records its id+version in the same slot as (4).
  4. **Record `(chunker_id, chunker_version, config_digest)`.** N1 does **not** invalidate existing anchors: an anchor
     is a claim about bytes, and `doc[start:end]` under `doc_hash` verifies identically
     regardless of which chunker produced it. What N1 changes is **re-derivability** —
     without algorithm identity you can no longer re-run the chunker and reproduce the
     same chunk set. That is the real reason to record it, and it upgrades the anchor
     from "this span existed in this doc" to "this span is what chunker X.Y under
     config C deterministically produces" — a property the N1 measurement already
     proved holds. **`config_digest` is mandatory, not optional**, since
     `soft_max_chunk_size`/`min`/`max` all move boundaries and version alone
     under-specifies.
  **Historical sequencing decision (2026-08-24; wiring and anchors are now implemented).** The design orders: N3 (done) → **N1** → **wire the
  chunker into the production ingest path** (its own reviewable change) → N2 as
  metadata-sealing per above. Two independent reasons, both confirmed against the
  code: (a) F1 — `smart_chunker` has **zero production importers** (only its two test
  files), and the live ingest path (`block_parser.py`, `ingestion_pipeline.py`) carries
  **no** offset, source-path, or doc-hash fields at all, so anchoring today would be
  evidence about a code path nobody runs; and (b) today's chunker emits one
  `(0, 1296)` chunk swallowing six headers, so sealing spans into an **append-only**
  chain *before* fixing boundary policy would permanently record the known-bad
  boundaries N1 is about to stop producing. **At that point N2 was gated on the wiring change
  landing, not merely on a decision; that wiring has now landed.**
  **Correction to this entry as first written.** It said the anchor should be "sealed
  into mic@3 + MAP". That named the wrong local artifact: `mic_map.py` is mind-mem's
  mic@2/mic-b codec for **MIND IR dataflow graphs** ("MIC/MAP is for graphs" per its
  own docstring), not a general evidence envelope. A chunk span is not a graph. Rail 1
  is directionally right — evidence layer is evidence, JSON stays interop — but the
  vehicle is `EvidenceChain` metadata sealing, per (1).

  </details>

- [x] **N3 — Quadratic-accumulation audit of every PDF/document loader (defensive,
  independent of the above). — AUDITED 2026-08-24, no exposure found.** A known
  denial-of-service class is a quadratic `bytes +=` accumulation reachable from a crafted PDF content-stream
  array: a small hostile input produces unbounded work, so it is a denial-of-service
  class, not a memory-safety one. The bug is not in any parser *design*; it is a
  loop shape that any document loader can have. The value here is independent of
  any outside project: audit our own ingest paths
  for accumulate-in-a-loop over attacker-influenced counts, and add a bounded-input
  regression for each. This is the highest-value item in the whole entry per unit
  of effort, because it is a real bug class we may already carry and it costs one
  grep plus a test.
  **Result — closed as a negative finding, with the evidence.** Swept every `+=`
  accumulation in `src/mind_mem/`. The document-ingest path (`block_parser.py`,
  `ingestion_pipeline.py`) is clean: it accumulates via `list.append` followed by
  `"".join(...)` throughout (`block_parser.py:423,490,514,673`), which is linear,
  not quadratic. That is the correct pattern and it was already in place — nothing
  to fix. Three `+=`-in-a-loop string sites exist
  (`query_expansion.py:440`, `transcript_capture.py:85,87`) and are the same *shape*
  as the CVE, but each iterates over API-response content blocks whose count is
  small and not attacker-chosen; they are noted here so a future change that widens
  their input is recognized as changing their risk class, not because they are
  exploitable today.
  The most hostile-input surface in the repo — the untrusted-pickle opcode scanner
  in `model_audit.py:190-240` — is also the best defended: bounds-checked before
  every read, declared lengths sanity-capped at `1 << 30`, and `short_strings`
  held to a ring buffer (`> 4096` → keep last 2048). It anticipates precisely this
  class.
  **Standing rule this establishes:** in any loop over an externally-influenced
  count, accumulate into a list and `join` once. Never `+=` a `str`/`bytes`. The
  cost of the rule is zero and it removes the bug class by construction.

**Scope.** No code adopted and no dependency added. Two framings —
soft-versus-hard chunk boundaries, and chunk-level provenance retention — plus one
transferable bug class. Every mechanism described above is either implemented here
(`_score_boundary` and the opt-in N2 importer), stronger than element retention
(offset spans versus element retention), or sourced to this ecosystem's own
evidence layer.

- **Status:** N1 and N2 have implementation evidence in the current candidate;
  N2 is scoped to the opt-in Markdown/agentmem importer and its existing-chain
  metadata. Source-file symlink refusal is integrated by `38c3edb7`. N3 is a closed negative finding.

---

### Group O — Cross-chain evidence anchor: mind-mem's leg (identity of a *belief over time*)

> Cross-repo ecosystem milestone. A composite design is tracked in the compiler
> roadmap; this section records only mind-mem's member contribution.
>
> **Status:** gap identified 2026-08-26 — not scoped, not scheduled.

Six layers of the ecosystem each anchor a different "what survives
transformation": `trace_hash` (artifact), routing lineage (decision),
**the provenance chain (belief over time, here)**, I1–I9 and E1–E6 + `spec_hash`
(constraint), the governed route table (intent→capability),
and the session evidence log (structural health). Six roots, zero
cross-links — nothing can prove the conjunction *"this binary, produced by this
decision, under these constraints, **consistent with these beliefs**, routed by
this rule, at this structural health."*

**mind-mem's member is the belief-state digest** — which governed blocks were in
force, at which applied-edit generation, when the artifact was produced. This is
the member that answers *what did the system believe when it did that*, and no
other layer can supply it.

- **O1 — Canonical belief-state preimage.** A stable digest over the applied-edit
  chain at a point in time. The `v4/block_versioning.py` work (`block_history`,
  `content_as_of`, `recall(..., as_of=date)`) already gives the point-in-time
  projection this needs; the open work is a canonical *serialization* of that
  projection, not new versioning machinery.
  - No clock, no randomness, no dict-iteration order — the governance
    layer's evidence-preimage discipline applies verbatim and is the standard the other
    five members should be held to.
  - Digest scope is the open design question: the whole workspace is stable but
    coarse (any unrelated write moves it); the recalled subset is precise but
    means the anchor depends on a query. **Answer this before implementing** —
    it determines whether the member is reproducible at verify time.
- **O2 — Absent encoding.** A compile with no memory context above it must still
  produce a valid anchor with this member explicitly recorded as absent — never
  omitted, never zero-filled.
- **O3 — Re-derivation.** The verifier must recompute the member from the
  provenance chain rather than accept a supplied hash. A member taken on faith
  reduces the whole anchor to a manifest.

**Interaction with Group M (silent-failure gates).** A belief-state member that
silently degrades — recall path returns fewer blocks, digest still validates — is
exactly the failure class Group M exists to catch. The member must fail closed on
a degraded read, not produce a well-formed hash over an incomplete projection.

**Interaction with a governing runtime.** The digest must be computed over the store's
canonical record, never over a caller's account of what it recalled. Same rule,
same reason: a governing layer that decides on the governed party's summary is
theatre.

**Firewall (E4).** The anchor is an evidence artifact,
never a score. Belief coverage confers no authority — a well-anchored artifact is
not thereby more trustworthy, and anchor breadth must never be optimized against
or used to relax a gate. This is also why the composite anchor must stay separate
from the **Calibrated Recall Confidence** sidecar above: confidence is a quality
signal, the anchor is a provenance fact, and merging them would convert evidence
into a metric.

---

### Group P — SCAR: the confidently-wrong ledger (2026-08-26)

> **Status:** proposed 2026-08-26, not scheduled. Ships as a **GitHub-runtime**
> surface — the ledger is written by an automated harness (audits,
> verifier gates, CI) and read back at recall time, so the store must be
> reachable from a runner, not just from an interactive session.

**The gap.** mind-mem records what is *true* (blocks), what was *decided*
(decisions), and what *conflicts* (`contradiction_detector.py`,
`list_contradictions`). It records nothing about **who asserted something
confidently and was later proven wrong.** Confidence is therefore re-asserted
fresh every turn, with no track record behind it — an agent that has been wrong
about a class of claim four times sounds exactly like one that has never been
wrong at all.

The motivating case is not hypothetical: confident claims that are later refuted get rediscovered each time with no accumulated record — a documented fix reported before it was applied, a failure attributed to the wrong cause, a rule over-generalized from two same-signed data points, timings reported from a probe that bypassed the component under test. Every one was caught — but
caught **independently, from scratch, each time.** Nothing accumulated. A ledger
turns repeated rediscoveries into one named pattern.

**What a scar is.** A record that a *specific asserter* made a *specific claim*
with confidence, and that a *specific refutation* later falsified it:

    {claim, asserter, confidence, refutation, refuted_by, refuted_at, scope}

The load-bearing field is `refuted_by` — the artifact that did the refuting (a
gate run, a verifier verdict, a diff, a solver result). A scar whose refutation
is another assertion is not evidence; it is a second opinion.

- **P1 — `scar` block type + write path.** Additive block type alongside
  `decision`/`task`. Written through the existing HITL-gated `propose_update`
  path, not a side channel — a scar is a governed claim about an agent and must
  be as auditable as any other block. Per the versioning rule this is a **PATCH**
  bump (additive, opt-in, default-off), not a minor.
- **P2 — Recall-time surfacing.** When recall returns blocks in a scope with
  live scars against the asserting agent, surface them alongside. Off by default;
  a `scars=True` recall flag. The value is that the *next* agent working the same
  ground sees the prior confident error without having to rediscover it.
- **P3 — Wire the profiler that already exists.** `llm_noise_profile.py`
  implements per-provider, per-domain EMA reliability with `record_outcome` —
  and **has no production caller** (only `tests/test_llm_noise_profile.py`
  imports it). A refuted scar is precisely a `was_correct=False` observation.
  This is the cheapest item in the group: connect an existing tested scorer to a
  real event source rather than build a new one. **Done in 5.0.1 slice 5** —
  wired to `outcome_store.record_outcome` behind `v4.llm_noise_profile`
  (default off), persisted to `intelligence/llm_profiles.json`, surfaced as
  `llm_reliability` in `calibration_stats`. The firewall below is why it stops
  there: nothing on the scored path reads the profile, and it ranks no agent
  into a routing decision.
- **P4 — GitHub-runtime emission.** Automated audits and
  verifier gates write a scar whenever a confident claim is
  refuted. This is the leg that makes the ledger accumulate without anyone
  remembering to file one — a ledger that depends on the wrong party
  volunteering the entry stays empty.

**Firewall — a scar is evidence, never a score.** Same rule Group O inherits
from the governance layer (E4). A scar count must never be optimized against, never relax
or tighten a gate automatically, and never be surfaced as an agent ranking. The
moment "fewest scars" becomes a target, the incentive is to assert less
specifically rather than to be right more often — and vague claims are the
failure mode the ledger exists to make visible. Scars inform a human reading the
record; they do not govern routing.

**Second idea — agreement as a signal to escalate.** Consensus surfaces
(a multi-perspective fan-out) implicitly treat
convergence as confirmation. But models sharing a training-set blind spot
produce unanimity that is indistinguishable from competence. The sharper
form treats a *narrow spread* as a trigger to escalate rather than to ship.
Cheap to add, and it belongs to the skill layer rather than to mind-mem — noted
here because it arrived with P and should not be lost.

**Basis.** Based on recent research (verify claims, revision and artifact rights before reproduction).
No code adopted, no dependency added. Of the four nodes described, three (worker /
challenger / gate) already exist here in stronger form as an explicit status contract
for work reports, independent verification and the byte-identity gates; only the
wrongness ledger is genuinely absent. The "confidence as a spendable balance" framing
was evaluated and **rejected** — it requires calibrated confidences, which LLM
self-reports are not.

---

## Group Q — block type as a queryable field (Postgres JSONB projection)

**Status:** planned. Additive, opt-in, default-off → PATCH bump.

**What is already correct, so nobody re-proposes it.** The Postgres store
already does the JSONB half properly. `blocks.metadata` is
`JSONB NOT NULL DEFAULT '{}'` (`block_store_postgres.py:200`) — every non-primary
field lives there, so a new block type gaining fields costs zero DDL. There is
already a **GIN index** at line 215, and its comment records the trap that makes
GIN indexes dangerous rather than merely useful:

> GIN index over the SAME tsvector expression that `search()` and
> `hybrid_search()` use in their WHERE clauses. Without character-for-character
> match the planner falls back to a sequential scan with per-row tsvector
> recomputation. v3.8.13 had a `to_tsvector('english', content)` index that
> never matched.

An expression index that does not textually match the query expression is
*invisible* — no error, no warning, just the sequential scan you believed you
had eliminated. That lesson is banked here and applies to every index below.

**The actual gap.** `get_block_type()` (`_recall_detection.py:640`) infers block
type by **parsing the ID string prefix** — `D-` → decision, `SIG-` → signal,
`P-` → proposal, eleven entries in a module-level dict. Type is therefore a
parsing convention over a TEXT primary key, not a field. Three consequences:

1. You cannot ask Postgres for "all blocks of type X" — you fetch and filter in
   Python.
2. A mistyped prefix produces a silently mistyped block; there is no constraint
   that can catch it.
3. Adding a type requires a code change to a dict rather than a data write.

This binds directly to **Group P**: a scar ledger's entire value is the query
*"what did this asserter get confidently wrong before?"* — an asserter+type
filter. Under prefix-parsing that is a full scan plus string matching in Python.

- **Q1 — mirror type into `metadata->>'type'` at write time.** Derived from the
  existing prefix table, never re-entered by hand. The ID prefix stays
  authoritative; the metadata field is a *projection* of it, so the two cannot
  disagree by construction. Backfill is a one-pass migration over existing rows.
- **Q2 — `btree` index on the `metadata->>'type'` expression.** Explicitly **not
  GIN**. GIN is for containment and multi-key search; a single extracted scalar
  wants btree. Per the trap above, the index expression must match the query
  expression character-for-character or it will never be used.
- **Q3 — deferred with a threshold, not a vague "later."** Revisit a
  `jsonb_path_ops` GIN over `metadata` only if (a) JSONB **containment** queries
  actually appear in the codebase, and (b) the corpus passes ~100k blocks.

**Measured, so Q3 is a decision rather than an oversight.** Grepped the whole
store for JSONB containment operators (`@>`, `?`, `#>`): **zero uses.** Only
`->>` extraction. You cannot index queries you do not make. And the live corpus
is **2,427 blocks**, not a 500k-row table — at that scale
a sequential scan is sub-millisecond and an added GIN index is measurable only
as write overhead. Both numbers are recorded here specifically so a future
reader does not reopen Q3 on intuition.

**Note.** A JSONB + GIN containment technique does **not** apply here for
the two measured reasons above; what the question surfaced instead was the unrelated
prefix-parsing gap. No code adopted, no dependency added.

## Group R — edge evidence: `no shared source, no edge` (2026-08-27)

**Status:** planned. Additive validation on a write path + one new field →
PATCH bump, but see R4: the strict gate is a **breaking** tightening and is
sequenced behind a default-off flag.

**What is already correct, so nobody re-proposes it.** The HITL discipline is
sound and does not need revisiting. `propose_edge` is the only user-reachable
typed-edge write path; nothing touches the source-of-truth `edges` table until
an explicit operator `approve_edge` (`knowledge_graph.py:826`). Direct writes
are admin-scoped and stamped `metadata.origin = "direct_admin"`, HITL commits
stamp `"hitl_approved"`, so the two are distinguishable in an audit rather than
byte-identical. Proposal ids are deterministic, so restaging is idempotent.
`source_block_id` is **already mandatory** and validated at three layers — the
MCP tool, `add_edge` (line 630), and `propose_edge` (line 717). Every edge
carries a confidence in `[0,1]`, optional validity interval, and JSON metadata.
None of that is the gap.

**The actual gap: provenance is asserted, never corroborated.** The mandatory
`source_block_id` proves an edge *names* a block. It does not prove the block
exists, and it does not prove the block has anything to do with either endpoint.
Grepped `knowledge_graph.py` for any block lookup (`get_block`, `block_exists`,
`resolve_block`): **zero hits.** The knowledge graph never consults the block
store.

Verified empirically rather than inferred from absent code — a fabricated id
stages *and commits* clean:

```
propose_edge('Company A','depends_on','Company B',
             source_block_id='blk_TOTALLY_FABRICATED_NEVER_EXISTED')
  → staged   : EP-b68fa79f17695903
  → approve  → COMMITTED: company a depends_on company b
```

So the field is a **format** requirement, not an **evidence** requirement. It
constrains the shape of a claim, not its truth. Three consequences:

1. A hallucinated edge is byte-indistinguishable from a filing-derived one at
   read time. Both carry a plausible id; only one is real.
2. `list_contradictions` degrades. Two edges on the same pair with *different*
   evidence is a genuine signal worth adjudicating; two edges with *unverifiable*
   evidence is noise that cannot be adjudicated at all.
3. The reviewer is asked to approve on vibes. HITL is only a real gate if the
   operator is shown something checkable — otherwise approval launders an
   assertion into a fact with an audit trail attached.

This is the same failure class the codebase already names elsewhere: an
expression index that never matches is invisible (Group Q), an evidence field
that is never checked is decorative. **The single load-bearing rule: no shared
source, no edge — and an empty edge list is a valid answer.** A model asked to
find connections will always find connections; removing the pressure to produce
something is half the fix.

- **R1 — resolve `source_block_id` against the block store at propose time.**
  The id must name a block that exists. Cheapest possible check, kills the
  fabricated-id case outright, and is a strictly better error at staging time
  than a dangling reference discovered during a later traversal.
- **R2 — corroboration: the cited block must mention both endpoints.** The
  substantive half. An edge asserts a relation *between two things*; the
  evidence must be about both, or it is evidence for something else. Entity
  resolution already exists (`entities.resolve`), so the check reuses the
  registry rather than string-matching raw names. Where the corpus supports it,
  prefer **two independent blocks** naming the same relation over one — the
  "shared supplier named in both FY25 filings" shape, not "a document exists."
- **R3 — carry the reason, not just the pointer.** Add an `evidence` field
  alongside `source_block_id`: a short human-checkable statement of *what is
  shared*. The pointer answers "where"; the reason answers "why", and an edge
  whose reason cannot be stated is an edge that cannot be reviewed. Surfaced in
  `list_edge_proposals` so the operator approves against a claim rather than an
  id.
- **R4 — sequence the tightening, do not ship it as a surprise.** R1–R3 land
  behind a default-off `strict_edge_evidence` flag; existing edges predate the
  gate and must not retroactively fail. Enable-by-default is a MINOR bump with
  the migration note, after a scan reports how many live edges would fail. Order
  matters: **measure first, then tighten** — a gate that silently invalidates a
  corpus is worse than the gap it closes.

**Why this fits the evidence posture.** The derived-vs-asserted
distinction is the same one the whole evidence posture rests on. An edge that a
model asserted requires trusting that model. An edge *derived* from a shared
source recorded in two blocks is recomputable: a third party runs the same
reduce over the same corpus and gets the same edge set. That inherits the
existing verifiability rather than adding a parallel trust surface. It also
composes with the ordering discipline already in place — edge construction is a
reduce over a completed node set, order-independent by construction, so the
"populate all nodes before connecting anything" requirement is satisfied by an
existing barrier rather than a new one.

**Deliberately not pursued.** Wide agent fan-out as a means to more edges: fan-out
is the commoditized half, and pairing a very wide fan-out with a short
orchestrator *forces* the merge to be a compression pass — and compression is
precisely the operation that preserves facts while discarding the relations
between them. The gap is in the merge, not the width. Also out of scope: a graph
query engine, a traversal DSL, or a vector store for edges — `traverse_graph`
and `graph_query` already cover the read side, and the open problem here is
write-side admission, not retrieval.

**Basis.** Based on recent research (verify claims, revision and artifact rights before reproduction).
The structural half (nodes + edges as a named deliverable) mind-mem already has;
what surfaced was the unchecked-evidence admission gap above, which is ours and
pre-existing. Idea only — no code adopted, no dependency added.

---

## Group S — cross-project corroboration as a maturity component (2026-08-29)

**Status:** Landed (opt-in), 2026-08-30. Additive and default-unchanged — a
PATCH bump under the mind-mem versioning rule.

*What shipped.* The blocking prerequisite below was resolved first and the
answer was no: incoming edges carried no originating-project field, so the
provenance had to be built. `co_retrieval` gained an `origin_project` column
(`ALTER TABLE ... ADD COLUMN ... DEFAULT ''` inside `ensure_lineage_schema`,
same shape as the `kind` migration); `add_block_edge` records it, defaulting
to a key resolved from the working directory. `project_key.resolve_project_key`
keys on the **git common directory**, so a work tree and its parent collapse to
one project — the work-tree root would have manufactured independence that is
not there. Non-repository paths fall back to a per-directory key rather than a
shared bucket; only genuinely unresolvable paths share the `unknown` bucket,
which under-counts breadth (the safe direction). `maturity_score` gained
`distinct_project_count: int | None = None` and `MATURITY_PROJECT_SATURATION = 3`.
`block_maturity` still imports nothing from `block_lineage`, enforced by test.

*What did not ship: a moved default.* The rebalance exists but is selected per
call — a caller that supplies breadth is scored `edge 0.35 / breadth 0.15`, a
caller that does not keeps `edge 0.5`. Both rows sum to exactly 1.0, so the
clamp stays inert either way, and every pre-breadth call site (the consolidation
gate is the only one) is bit-identical: 12,030 input combinations compared
against the pre-change implementation, zero mismatches. Flipping the default
unconditionally is a MINOR-level decision that wants the scan's evidence first
— `mind-mem-breadth-scan` (`maturity_breadth_scan.scan_maturity_breadth`)
reports the delta read-only. On the live store today it reports 2427 blocks and
**zero lineage edges**, so the rebalance would currently change nothing there;
the argument it supports is backfilling provenance, not moving the weight.

**The gap.** `block_maturity.maturity_score` (`src/mind_mem/block_maturity.py`)
composes three weighted components: status (0.3), lifecycle (0.2), and
incoming-edge corroboration (0.5, saturating at
`MATURITY_EDGE_SATURATION = 5`). The edge component counts *how many* incoming
`supports`/`cites` edges a block has. It does not ask *where those edges came
from*. Five edges asserted from inside a single repo during one campaign score
exactly the same as five edges arriving from five independent repos.

For a single-project store that is the right simplification. For multi-repository
deployments it is not: sessions write to several repositories on the same day, and a fact
independently corroborated in three of those is qualitatively stronger evidence
than the same count accumulated inside one. Repeated corroboration from one
context is closer to one observation restated than to three observations.

**The proposal.** Add a fourth, optional component — *corroboration breadth* —
keyed on the number of **distinct** originating projects among a block's
incoming edges, not the raw edge count:

- New optional keyword on `maturity_score`, symmetric with the existing
  `incoming_edge_count`: `distinct_project_count: int | None = None`. `None`
  means the caller did not supply provenance breadth, and the component
  contributes `0.0` — the same conservative default the edge component already
  uses. No existing call site changes behaviour.
- Saturation is deliberately low (`MATURITY_PROJECT_SATURATION`, proposed
  default 3). The signal is *independence*, and it saturates fast: the step from
  one project to two is the whole finding; the step from four to five is noise.
- Weights must be **rebalanced, not appended.** The four components already sum
  to 1.0 with the clamp doing no work in the common case; adding a fifth weight
  on top would make the clamp load-bearing and quietly compress the existing
  components. Proposed split: take the new weight out of the edge component's
  0.5 (edge 0.35 / breadth 0.15), since breadth is a refinement of the same
  underlying corroboration signal rather than an independent axis. Any
  rebalance ships with a scan reporting the score delta across the live corpus
  before the default changes.

**What has to be true first (the blocking prerequisite).** The scoring change is
small; the data it needs may not exist. `maturity_score` is documented as
*stateless per block* — derived only from fields already in the block dict, with
no extra DB round-trip. Corroboration breadth is a property of the lineage
graph, not of the block, so before any of this is written:

1. Establish whether incoming edges carry a resolvable originating-project
   field at all. If they do not, that is the real work item and this entry is
   blocked on it.
2. Decide where "project" is defined. Repo root is the obvious key and is
   probably wrong at the margins — a worktree and its parent are
   not independent observers, and writes from an agent working directory originate from whichever repo
   the session was working in. A naive repo-path key would manufacture
   independence that is not there, which is worse than not scoring breadth at
   all.
3. Preserve statelessness. If breadth cannot be derived without a lineage query,
   it stays a caller-supplied argument exactly as `incoming_edge_count` is —
   `block_maturity` must not grow a dependency on `block_lineage`.

**Explicitly out of scope.** `apply_min_maturity_filter` stays breadth-blind.
It is a post-rank filter running after a pipeline that carries no lineage data,
and the existing docstring already tells operators to inject a precomputed value
into the `Maturity` field when they need edge-aware filtering. The same escape
hatch covers breadth. Widening the filter to fetch lineage would turn a
post-rank filter into a second query path.

**Deliberately not pursued.** Automatic minting of memory blocks from observed
tool calls. A common pattern pairs a corroboration signal with a background
pipeline that observes agent behaviour, mints candidate behavioural rules, and
auto-promotes them to global scope once seen in two or more projects — with the
same cross-project count used as the promotion trigger. The *scoring* idea
survives; the *auto-write* does not. A confidence-weighted artifact minted
without review, admitted into a store that gates decisions, is the failure the
governed-write path exists to prevent — and such pipelines are themselves described
as treating persistent memory as a surface where a payload can plant
fragments and assemble them later. Cross-project breadth here is an input to a
score a human still reviews, never a trigger that writes.

**Basis.** Based on recent research (verify claims, revision and artifact rights before reproduction).
Configurations that pin trust to a single value (`unreviewed`) and push governed
truth into an artifact outside the store have the breadth signal only because they
have no governance layer to put it in. We have the governance layer and lacked the
signal. Idea only — no code adopted, no dependency added.

---

## Five release criteria for 5.0.0 — "everything already claimed is demonstrably true"

Decision 2026-09-01: the correct 5.0.0 is **not the release with more** — after
deleting 15% of `src` for being unwired, it is the release where every existing
claim becomes a proven property. Five items, each converting a claim into
evidence.

- [x] **1a. Vector-leg inertness gauge — "refuse to fake a hybrid".** M1 measured
  a near-duplicate corpus ranking at CHANCE (12.5% top1 over 8 blocks, negative
  mean margin, inter-block cosine spread 0.002 against 0.108 for prose) while RRF
  fused that noise at full weight and kept the "hybrid" label. `vector_inertness`
  samples cached vectors straight from the index — plain sqlite3, no model load —
  and below a 0.02 spread floor drops the leg's fusion weight to zero, naming the
  measured spread, the floor and the sample size in the degraded marker and in
  `retrieval_diagnostics`. Abstains below 8 vectors, because silently disabling a
  working leg is the worse failure. 22 tests.

- [x] **2. Quarantine red-team proof suite.** The claim the product rests on,
  attacked rather than asserted: each untrusted door (inbox drop, peer-agent
  message) plants a canary, and every case pairs a POSITIVE CONTROL (the block
  really is on disk) with the withholding assertion — otherwise "not found"
  passes when the write silently failed. **Mutation-verified:** stubbing
  `is_admissible_status` to always-True turns 5 of 6 cases red. The read surfaces
  are enumerated from the tool registry, so a new recall-shaped tool that forgets
  the admissibility funnel trips the tripwire.

- [ ] **1b. Store/embed/slot split** — the actual fix behind the gauge. Keep the
  canonical `statement` untouched (evidence chain and MIC preimages must not
  move); add versioned `slots` (typed key→value, extracted at propose time so a
  human approves them) and `gist` (statement minus slot values and template
  boilerplate). **The gist is embedded; the slots are exact-match filters.** A
  proposal whose gist matches an existing block's offers a slot-delta instead of
  a new block — the governed answer to a caller that writes one flat string per
  record. Absorbs Group M's enum-keyed upsert slots: building those without the
  embed split wires slots into writes while leaving reads broken.

- [x] **3. Lifecycle deaths in the evidence chain** — the opt-in
  `lifecycle_evidence.py` consumer records DEMOTE / ARCHIVE / FORGET on real
  tier and compaction transitions using the existing ROLLBACK action plus
  additive lifecycle metadata. `tests/test_lifecycle_evidence.py` verifies
  the transition, both ledger links and default-off behavior. Retention-class
  and alias-merge work remains separately tracked under RA.4.

- [ ] **4. Enforcement-in-code audit** — every claim in the README and contributor guide mapped to
  a test that enforces it, plus the same reachability pass applied to the 98-tool
  MCP surface. The tool list is the most public instance of
  shipping surface before consumers, and a major version is the one licence to
  cut it. This is the institutional fix for the over-building lesson, not another
  one-time sweep.

- [x] **5. Chunk provenance** — duplicate of Group N / N2, shipped in
  5.0.3. Opt-in Markdown/agentmem imports validate raw UTF-8 document
  hashes, spans and chunk/configuration identity before staging, then bind
  the anchor set through existing proposal/apply metadata and a batch Merkle
  root. Source symlinks are refused. This is provenance, not approval or ranking
  evidence; count the work once under N2.

## Reachability sweep — 5.0.0 (2026-08-31)

- [ ] **REVERSED — the "no caller, no tick" gate did NOT pay out: 47 modules
  deleted (14,711 LOC) plus 43 test files (11,911 LOC), all restored in
  5.0.1.** The counts first recorded here ("44 modules, 13,594 LOC") were
  also wrong. The gate measured REACHABILITY and the result was read as
  WORTH; those are different claims, and only the cheap one was verified.
  Two of the modules were not even unreachable — the scan cannot see shell
  dispatch. Kept unchecked, and kept visible, because a gate that produced
  this outcome should not read as a success in its own roadmap.
  The audit found 49 modules under `src/mind_mem` (~15% of the package) that no
  product code imported — not from another module, not from `__init__.py`, not
  from any of the 17 `console_scripts`, not via any dynamic-import path. All 49
  had tests, 1–29 files each. Resolution: 42 deleted, 5 more deleted in the
  cascade wave they orphaned, 2 relocated to `benchmarks/` (out of the wheel),
  1 wired (`ledger_anchor` → `anchor_root` / `anchor_history` on the audit tool
  family), 4 kept because `benchmarks/locomo_judge.py` — the documented
  reproduce path for the published 73.8% — imports them.
  The sweep's "zero" reading is not the file on this tree.
  `scripts/reachability_baseline.txt` lists six modules, each with a waiting
  trigger: `api.grpc_server`, `governance_raft`, `memory_mesh`,
  `storage.sharded_pg`, `tenant_audit`, and `turbo_quant`. Those are the
  six deliberately unwired modules named in the 5.0.0 / 5.0.1 note at the
  top of this file.

  Three deletions were WRONG and were restored after CI caught them --
  `self_update`, `usage_meter`, `check_version`. Two more scan holes, found the
  expensive way: `from mind_mem import X` (module exactly the package root) was
  never matched, and a workflow that runs a module BY PATH is in no import
  graph. Both closed. Re-running the fixed gate against the pre-sweep tree
  confirms exactly those three and no others.

- [x] **Gate hardened against its own blind spots, twice, both earned.** The
  scan walked only `src/` for referencers, so any module whose sole caller lived
  in `benchmarks/`, `train/` or `examples/` read as dead — that defect nearly
  deleted four modules on the canonical LoCoMo path. Those trees are now parsed
  as referencer trees. Separately, the gate is AST-only and therefore blind to
  string dispatch: `entity_ingest` (wave 1) and `transcript_capture` (wave 2)
  are live daemon jobs reached by name through `cron_runner.JOB_DEFS` as
  `python -m mind_mem.<mod>`, with no importer by design. Both are allowlisted
  with `JOB_DEFS` named as the caller. Two runtime-breaking false positives in
  two waves, same root cause.

- [x] **Standing policy: iterate to a fixed point, one ruled wave per commit,
  and never delete a wave the tool computed without a manual dynamic-surface
  pass over it** — checking each wave against the known blind-spot classes
  (`JOB_DEFS` / `python -m` subprocess dispatch, string-built `__import__`, MCP
  tool registration, `console_scripts`, `init_workspace` scaffold lists).
  One-wave-and-stop is the dishonest option once you know the rest is dead;
  raw fixed-point iteration is the unsafe one.

- [ ] **Regenerate the `mind-mem-4b` training corpus.** `train/build_corpus.py`
  and `train/eval_harness.py` carry extensive Q&A probes *about* the deleted v4
  surfaces (`KernelKind`, health probes, `FallbackPolicy`). They are strings,
  not imports, so this is not a reachability defect — but the shipped model is
  now trained to describe phantom modules and does not know `anchor_root` /
  `anchor_history`. Folded into the retrain, not into the sweep.
  `docs/mind-mem-4b-setup.md` documents the drift in the meantime.

## Deliberately not pursued (architectural audit, 2026-08-31)

A scope review of all 122 open items found that roughly a quarter of
them had **no user, no deployment and no threat model**, and that each
open checkbox is a standing claim that we intend to build it. They are captured
here with the reasoning, in the same spirit as the "Don't bother" list above, so
they are not re-litigated.

The common test applied: *is there a user, a deployment, or a threat model for
this?* For everything below the answer was no.

- ~~**mTLS for service-to-service** — mutual auth between mind-mem nodes not implemented; today's threat model is single-operator shared-secret. Tracked.~~
  **Why not:** The 'Don't bother' section already rejected mTLS-on-stdio with the right reasoning. The federation is single-operator behind a bearer token plus the shipped peer allowlist.
- ~~**Public / private workspaces** — `workspace.mode = public | private | mixed` configuration not surfaced. Tracked.~~
  **Why not:** Multi-tenant-shaped config with no second tenant.
- ~~**ActivityPub federation interop** — optional bridge dep not built. Tracked (low priority).~~
  **Why not:** A memory store is not a fediverse server. The roadmap itself said 'low priority'; it should say nothing.
- ~~**Row-level encryption on top of tenant KMS** — per-tenant KMS envelope keys **ship** (`tenant_kms.py`, real AESGCM); the open half is wiring row-level encryption over those keys~~
  **Why not:** tenant_kms.py already shipped real AESGCM envelope keys for tenants that do not exist. Do not build the second storey of an empty building.
- ~~**C2PA content provenance** — C2PA-signed manifests on chat-layer synthesis blocks not implemented. Tracked (depends on chat layer above).~~
  **Why not:** A media-industry manifest standard bolted onto markdown blocks. The native hash chain plus evidence objects is STRONGER provenance than C2PA would add.
- ~~**Browser-native WebAssembly bundle** — WASM read-only client not built. Tracked.~~
  **Why not:** Every consumer is a CLI agent over MCP. No browser client exists or is planned.
- ~~**Go SDK publish + Rust / Java / Ruby SDK stubs** — Go client **exists in-tree** (`sdk/go/`, with tests); open work is module publishing; Rust/Java/Ruby not started~~
  **Why not:** Stubs are inventory, not product. MCP IS the SDK: 96 tools reachable from 15+ clients today. The two real in-tree clients (JS, Go) plus the OpenAPI spec are the honest surface.
  **Kept from this item:** publishing the two REAL in-tree clients survives as its own
  entry below -- only the stub fan-out is cut.

- ~~**SLSA build provenance level 3** — partial via Sigstore; isolated-builder attestations not yet wired. Tracked.~~
  **Why not:** L3 specifically requires hosted isolated builders. Sigstore signing (shipped) already covers the honest claim for a PyPI package.
- ~~**Plugin SDK** — stable plug-in API for custom rules / block kinds / decay schedules / redaction detectors not formalised. Tracked.~~
  **Why not:** Stabilising a public extension API is the opposite of what this codebase needs -- unbounded surface growth is already its measured disease. No third-party plugin author exists.
- ~~**Chaos testing harness** — automated fault injection for federated deployments not built. Tracked.~~
  **Why not:** Scoped to federated deployments, which do not exist.
- ~~**mTLS + cert pinning on `FederationClient`**~~
  **Why not:** Same reasoning as mTLS service-to-service. Keep only the one-line TLS 1.3 floor, and keep per-peer identity, which is an ATTRIBUTION feature and stays.
- ~~**Kubernetes operator + Helm chart** — `operator/` + `deploy/helm/` not shipped. Tracked.~~
  **Why not:** No cluster, no second deployment, and the product's ethos is zero-dependency localhost. A hosted customer would re-justify it; a roadmap slot does not.
- ~~**Byzantine-safe consensus (PBFT)** — opt-in, long-horizon~~
  **Why not:** The threat model is a single operator with a shared secret. PBFT needs 3f+1 mutually-distrusting nodes; here the HITL human IS the consensus mechanism.
- ~~**Edge deployment mode** — `mind-mem-edge` PyOxidizer binary not built. Tracked.~~
  **Why not:** The 'edge deployment' of a localhost tool is localhost, and the Pure-MIND port is already the chosen single-binary endgame. This duplicates it, worse.
- ~~**Managed-service console** — `web/console/` multi-tenant dashboard not built. Tracked.~~
  **Why not:** A business-model claim, not a feature. There is no hosted service and no second tenant.
- ~~**Kafka / NATS event fan-out** — governance events as streams not exposed. Tracked.~~
  **Why not:** Governance-event volume for one operator is a webhook, and alerting.py already ships webhooks. A broker is an ops dependency that contradicts the product.
- ~~**`[CAUSAL]` block type** — world-model storage for learned state transitions (observation → action → next-observation); consumed by the host agent's planner during multi-step lookahead~~
  **Why not:** Out of scope for the memory layer: benchmark-harness specific; belongs in the consumer.
- ~~**`[SKILL]` block type** — named strategy captures with preconditions, effects, and success-rate metadata; retrievable by skill-name or by applicable-context similarity~~
  **Why not:** Duplicates Group L2, which already holds the idea at EVALUATE with the sharper observation that a strategy's staleness is harder to detect than a fact's.
- ~~**Cross-domain recall adapter** — given a novel environment, surface the most similar `[TRAJECTORY]` / `[SKILL]` blocks from unrelated environments by feature-embedding similarity rather than exact environment-id match~~
  **Why not:** Same harness bleed-through as the block types above.
- ~~**`[VISUAL]` block type** — grid-state / image-state embeddings for perception-grounded memory; enables "I've seen this state before" recall across environments~~
  **Why not:** Grid-state embeddings in a governed store for CODING agents answer no question any consumer asks.
- ~~**Evidence-chain submission format** — tamper-evident export of an agent's full decision history per episode, ready for third-party scorecard verification~~
  **Why not:** Per-episode export is specific to a benchmark harness, not to this product.
- ~~**T-008: SQLCipher coverage for FTS5 + sqlite-vec indices.**~~
  **Why not:** Deferred 'until a multi-tenant deploy target', and a Postgres deployment does not use it.
- ~~**WORM audit chain.** Beyond append-only flag — separate~~
  **Why not:** Its own text says 'only relevant for compliance customers'. Note the irony: its honest sibling append_only shipped and is inert.
- ~~**Graph + timeline visualization** — `web/` Next.js app; D3 / react-flow graph view (nodes = blocks, edges = relationships), timeline view, drift heatmap; reads from REST API shipped in v3.2.0. v3.2.0 already emits `[[wikilinks]]` on `vault_sync` so an Obsidian-mounted vault gets a graph view for free; this web UI is the non-Obsidian alternative. **Frontend work — separate from the retrieval shipments above.**~~
  **Why not:** Three viewer items exist (this Next.js app, `mm view`, and RA.5's dashboard). One local stdlib viewer serves a single operator; render RA.5 inside `mm view`.

## Group T — the control plane is unmeasured (2026-09-15)

Every retrieval metric this project reports — `recall_any@5`, `recall_all@5`,
MRR, the LongMemEval-S scorecards, `retrieval_diagnostics` — measures the **read
plane**: given a query, did the right block come back. Not one of them measures
the **control plane**: after a supersede, a retraction, or a staleness
propagation, does the *superseded* block stop coming back.

Those are different failure modes and only one of them is instrumented. A store
can score 0.88 strict recall@5 and still hand an agent a rotated credential,
because surfacing the old block is not a recall miss — the old block is, by the
lexical metric, a correct hit.

### T0 — the measurement, reproduced (EVIDENCE, 2026-09-15)

Not a hypothetical. Two active blocks, one superseding the other:

```
[SUP-001] Statement: The API key rotation interval is 90 days   Status: Superseded
[SUP-002] Statement: The API key rotation interval is 30 days   Status: Active   Supersedes: SUP-001
```

`recall(ws, "API key rotation interval", limit=10)` returns **both**, ranked,
with `Superseded` present in the result set. The supersession pointer is
recorded, the lifecycle machinery ran, and the consumer still receives the
retracted fact next to the live one with nothing but a status string to
distinguish them. The write path refuses (`admission.py` `require_admission`);
the read path does not filter.

The forgetting engine is NOT the gap — `cognitive_forget.py`
(ACTIVE→MARKED→MERGED→ARCHIVED→FORGOTTEN), `conflict_resolver.py`,
`auto_resolver.py`, `staleness.py`/`lineage_staleness.py`/`world_staleness.py`
all ship and are imported from live MCP tool paths. The gap is that **nothing
asserts the engine's effect is visible at the recall seam**, so the two halves
were free to drift apart without a single test going red.

### T1 — `test_recall_supersedes.py` is vacuous (CONFIRMED defect)

The test that should have caught T0 exists, builds exactly the fixture above,
and then asserts:

```python
assert isinstance(results, list)
```

It passes when recall returns the superseded block. It passes when recall
returns nothing. It passes when recall returns the phone book. It is a
type-check wearing a behavioural test's filename — the classic
failure of asserting that something is absent without a positive control (prove
the thing exists, or break the gate and watch the test go red), in its purest form.

A sweep found the pattern in **36 test files**, concentrated on the recall path
(`test_recall_status_boost.py`, `test_recall_priority.py`,
`test_contradiction_detector.py`, `test_hybrid_search.py`, …). Not all 36 are
vacuous — some assert type *in addition to* behaviour — but every one needs
reading, because the filename is currently doing the work of the assertion.

**Fix shape:** every recall-path test asserts on *identity and ordering* of the
returned blocks, never on their container type. Prove the gate works by
disabling it and watching the test go red (mutation), per §6.

### T2 — five control-plane tests (BUILD FIRST)

Cheap, falsifiable, no new dependency, no benchmark adapter. Each must fail
today or it is not measuring anything:

1. **Amnesia** — fact written in session 1 is recallable in session 2.
   (Expected: passes. The read plane works; this is the control.)
2. **Contradiction** — two live conflicting facts → recall surfaces the
   conflict rather than confidently returning one. Today `list_contradictions`
   *reports*; recall does not *abstain*.
3. **Staleness** — a block past its validity horizon is not returned as current.
4. **Supersession** — T0 above, as a red test: the superseded block MUST NOT
   appear in a default recall.
5. **Load** — control-plane cost at 10k blocks; supersession filtering must not
   become the thing that makes recall slow.

Sequencing matters: **write these five
before wrapping any external benchmark.** A benchmark whose result you cannot
interpret is worse than five tests whose failure you can read directly.

### T3 — supersession-as-admission, not deletion (DESIGN)

The obvious fix — delete the superseded block — is unavailable and should stay
unavailable. This is an append-only hash-chained store; a row cannot be removed
without breaking the chain, and that property is load-bearing.

So the correct form is **not deletion**. It is a supersession edge plus an
admission filter at the *read* seam mirroring the one already at the *write*
seam: the block stays in the chain (evidence intact, `verify_chain` still
passes), and `admit_corpus` stops surfacing it by default. Withheld by
construction, not filtered by whoever remembered — a read-side filter that mirrors
the write-side admission filter, applied to the half that currently has no filter.

Two constraints this must respect:
- **Recoverable.** `cognitive_forget`'s reversible grace window is the right
  precedent; a supersede that cannot be undone is a deletion with extra steps.
- **Inert when off.** The filter sits on the recall hot path. Per §10, the OFF
  path adds no syscall, no parse, no per-item work — probe once at the outermost
  point, and *measure* the off path rather than arguing it.

### T4 — corroborating vocabulary (REFERENCE, do not vendor)

Based on recent research (verify claims, revision and artifact rights before reproduction). Recent research names this exact plane. It is recorded here for vocabulary and evaluation shape, not as a dependency:

- **Forgetting versus recall — evaluation shape.** The thesis: production memory failures are forgetting failures, not recall failures, while existing memory benchmarks measure only recall. Forgetting decomposes into primitive families and adversarial categories. At least four map onto live defects in our own note
  corpus: recursive supersession (a chain of superseded status notes), temporal qualifier (every date-suffixed block), compound fact (the hub blocks), identifier obfuscation (one directory referred to by an old and a new path). Scoring should be
  deterministic substring match — **no LLM judge**, so it is reproducible across
  model versions the way our gates require.
  **Caveat:** an adapter protocol that scores N/A for missing primitives would understate the gap, since we
  have no `purge` and no partial-`supersede`. The per-category profile is the output worth having, not the headline.
- **Governed-memory vocabulary.** Bitemporal state transitions, source-bound admission, non-revival
  after retraction, fail-closed structured release. Governed memory is a real category.
  Take the vocabulary; the design is already ours.

### Explicitly NOT adopted

Recorded here so a later pass does not re-import these framings:

- ~~**The five-layer architecture** (working / episodic / semantic / procedural / forgetting)~~
  **Why not:** We have all five. Governed blocks, session transcripts, the skills
  hub, the recall budget packer, and `cognitive_forget`. Adopting the framing
  would be renaming, not building.
- ~~**Headline token-reduction, latency and accuracy figures**~~
  **Why not:** Figures on vendor-chosen benchmarks, cited to a marketing
  site rather than a paper. Unciteable. Any token-reduction number we publish is
  measured on our corpus or it is not published.
- ~~**"last-write-wins" / "single-writer-per-entity"** concurrency for conflicting facts~~
  **Why not:** Actively wrong for this store. Both assume mutable rows. In an
  append-only chain you cannot overwrite; T3 is the correct form, and last-write-wins
  never considers it because it assumes you can delete.
- ~~**A fixed-length build path with bundled "implementation code and templates"**~~
  **Why not:** It is a sales funnel, not a design.

**Kept:** one thing — the five test *shapes* in T2. That is the whole
harvest, and it is worth having.

### Sequencing

T2 (write the five tests) → T1 (fix what they expose in the 36 files) → T0
re-run as a red test → T3 (design the read-seam filter) → only then decide
whether T4's adapter is worth the work. Do not start at T4.

---

## Group U — Memory contract v1 (2026-10-24, Proposed)

### Deliverable

One memory contract (record, graph edge, vector, ordering) and one shared parity corpus. With them, a memory block, a graph result and a vector result set can be checked against one another, and a backend is swapped only behind parity.

Section owners:
- Record: this repository (block schema and served-ledger row: `src/mind_mem/served_ledger.py`, `docs/specs/retrieval-receipt-contract.md`).
- Graph: the MIND graph engine (`Predicate` / `Entity` / `Edge`).
- Vector and Ordering: the MIND vector engine (input admission; canonical Top-K comparator: descending score, ascending stable id on ties, filter before admission).
- Evidence: the ecosystem evidence profile, which Group RE consumes and this group does not redefine.

- [ ] **U.1 Shared parity corpus** — one checked-in fixture (blocks, typed edges with provenance, f32 vectors with stable `u64` ids, and a filter set) with golden digests for the block content, the lex-sorted adjacency state hash and the Top-K ids per query. An independent double-precision reference produces the goldens once; they are then frozen.
- [ ] **U.2 This repository reproduces the goldens** — `mm` recall, graph query and the vector backend over the corpus match U.1 byte for byte, wired as a CI gate here.
- [ ] **U.3 Consumer gates** — the MIND graph and vector engines run the same corpus against the same goldens in their own CI.
- [ ] **U.4 Migration behind parity** — no backend swap (Python graph or vector leg -> MIND engine) and no Pure-MIND port increment of a scoring or graph unit ships unless U.2 holds before and after.

### Measurement

Per implementation and per architecture (x86-64, ARM64): golden matches for block digests, the adjacency hash and Top-K per query.

### Acceptance gate

- Positive control: the reference implementation and this repository's Python path both match every golden.
- Mutation controls: inverting the tie-break in any one implementation turns that repository's gate red. Changing one edge's provenance changes the adjacency hash and turns U.2 red.
- A run in which an implementation crashed or matched zero queries reports 'unverified', never a pass.
- The contract fixes identities and orderings, never scores or confidence. Matching the goldens proves parity, not quality.

### Falsification

Dropped if the reference implementation itself cannot reproduce the goldens bit-exactly on x86-64 and ARM64.

### Status

Proposed. Nothing built. U.1 and U.2 can land now. U.3 is ordered after a MIND program can read a file under `mindc test` and `mindc run` (a tracked compiler capability). An architecture audit verdict is required before implementation.

---

## Group V — Associative refinement of the vector query, and a basin audit of the store (2026-11-01, Proposed)

**Status:** proposed and audited 2026-11-01 (verdicts inline). Not scheduled. Default-off flag, PATCH bump
when built. Both items share one small update function. Neither adds a stored artifact; V.2 adds one admin
report.

**The idea, stated as math so it can be checked.** Take a query vector `q` and the stored embeddings `K` of a
candidate set (one L2-normalised row per block) and iterate

```
p_t     = softmax(β · K q_t)
q_{t+1} = Kᵀ p_t
```

With the candidate set frozen across the `T` steps, no step raises the scalar energy
`E(q) = ½‖q‖² − (1/β) · log Σ_i exp(β · k_iᵀ q)`: each step is a gradient step of size one on `E`, whose
curvature is at most one. Re-selecting candidates between steps would change `E` and void this argument; in
Q16.16 or f32 the descent holds within a stated rounding tolerance. `β` sets blend versus arbitration: at low
`β` the query settles near a uniform average of the whole candidate set, at high `β` on one candidate. This is the attention update applied to a query against a fixed set of stored
vectors, so nothing here is new mathematics. The claim to test is narrow: one to four such steps make the
vector leg better at finding the right block from an incomplete cue.

**What already exists, so nobody re-proposes it.**
- Lexical pseudo-relevance feedback already expands the BM25 query from first-pass hits, with its own weight
  for multi-hop questions (`_recall_core.py`). The vector leg has no equivalent today; V.1 is that equivalent.
- "Recover the whole episode, not an isolated chunk" is already owned: `evidence_bundle.py` returns facts,
  relations and a timeline, and `graph_recall.py` expands cross-reference neighbours on multi-hop queries
  (`retrieval.multi_hop`). This group touches neither.
- Superseded and revoked blocks are already demoted on every recall leg before that leg's own limit cut (fixed
  2026-10-08, see Correctness above). Demotion, not exclusion: superseded history stays recallable. V.1
  keeps that demotion on the leg's results.
- Recall-time near-duplicate removal already exists (`dedup.py` layer 2, pairwise cosine above 0.85 on the
  result list). V.2 audits the store; it is not a recall-time filter.
- Contradiction detection already exists (`contradiction_detector.py`, `ConstraintSignatures`). Nothing in
  this group resolves a conflict.

**The hazard the audit found.** When two candidates are near-identical, for example a decision and the
decision that superseded it, the iteration settles on a blend of the two rather than on either one. That is
the worst case for this method, and it is exactly the case a "recover the decision from a fragment" pitch
uses. Hence the ordering rule in V.1 (admission and supersession first) and the blend flag in its receipt.

### Deliverable

- [ ] **V.1 Associative refinement of the vector query (flag `retrieval.vector_refine`, default off).** Audit
  verdict 2026-11-01: **CHANGE**, narrowed from "reconstruct memories from fragments" to query refinement only.
  - *Where:* the vector leg of hybrid recall, after admission (`admit_corpus`), before RRF fusion. The leg's
    result list keeps today's superseded/revoked demotion (`_rank_replaced_below_live`).
  - *Candidates:* the first-pass vector top `N = 64` under the canonical Top-K comparator (score descending,
    stable id ascending; Group U), using the embeddings already stored for those blocks. No re-encoding.
    Superseded and revoked blocks are left out of this candidate set only, so the update cannot blend a
    decision with its replacement; they still appear in the leg's results, demoted as today. The set is
    frozen for all `T` steps.
  - *Update:* `T` steps of the update above. `T ∈ {1, 2, 3, 4}` and `β` are chosen once on the dev split and
    stored as versioned config, never tuned at runtime.
  - *Second pass:* the refined `q_T` replaces the original query for one more vector search over the full
    admitted index. That result list enters RRF exactly where the vector list enters today. Lexical legs,
    graph expansion and fusion weights do not change.
  - *Output:* real block ids only. `q_T` is never stored, returned or written.
  - *Receipt (flag on):* `T`, `β`, the energy after each step, the final largest weight `p_max`, a blend flag
    (`p_max < 0.5`) and a digest of the candidate set.
  - *Flag off:* byte-identical to today. The flag is read once at config load, so the off path adds no read,
    parse or per-query work.
- [ ] **V.2 Basin audit of the store (admin report, offline; depends on V.1).** Audit verdict 2026-11-01:
  **IMPLEMENT as a diagnostic**, lower priority than V.1.
  - For each admitted, non-superseded block, run the V.1 update from the block's own embedding over its
    `N = 32` nearest neighbours. The block is *shadowed* if the iteration does not settle on it: another block
    wins, or its final weight is below a versioned threshold.
  - Output: a read-only report of shadowed clusters. A cluster can be filed as a consolidation **proposal**
    through the existing propose → review → approve path. Nothing is merged, rewritten or deleted
    automatically.
  - Runs in maintenance, never on the recall path.

### Preregistered acceptance

V.1 becomes a default only if every condition holds. The fairness rules apply (frozen held-out split, tuning
and miss-reading on the dev split only, official key as the headline, no benchmark-specific code), and so does
the plain-retrieval default-gate rule.

1. **Partial cues (the claim under test).** Truncate every held-out question to the first half of its tokens,
   one fixed generic rule. On LoCoMo and LongMemEval-S, coverage (gold evidence inside the answerer's context)
   improves over the current pipeline on the primary benchmark, named in the preregistration before any
   held-out run (the other benchmark is confirmatory), paired per question, one-sided exact binomial test at
   p < 0.05, with no significant drop on the other.
2. **Full questions.** No significant drop in coverage or official accuracy on either benchmark, same test.
3. **Default gate.** The flag-on pipeline beats the plain-retrieval baseline on the held-out split under that
   entry's rule.
4. **Not more confidently wrong.** The rate of superseded or revoked blocks at rank 1 does not rise, and the
   abstention classifier's rate of answering when it should abstain does not rise.
5. **Latency.** p95 recall latency rises by no more than 10% on the standard workspace.
6. **Determinism.** Three reruns with pinned inputs give byte-identical result lists and receipts, the
   flag-off parity test is green, and disabling the update inside the flag-on path turns the acceptance test
   red, so the test is shown to be able to fail.

V.2 stays only if, on a hand-reviewed sample of 50 flagged clusters, at least 80% are real shadowing and at
least 20% of those are clusters the recall-time cosine rule (`dedup.py` layer 2) would not catch. Otherwise it
adds nothing over existing dedup and is dropped.

**Kill rule.** If any V.1 condition fails, the flag stays off and this group closes with a dated note and the
numbers. V.2 closes with it.

**Ruled out in the same audit.** Letting a settled state stand in for a stored memory; any automatic merge or
rewrite driven by low energy; learning or self-tuning `β` or `T` at runtime; a separate named "engine"
component. A low-energy state is not a true or authorised state, and propose → review → approve stays the
only way into the governed store.

**Port.** Python first. The update is a fixed-order matrix-vector product plus a softmax, so its MIND kernel
joins the Pure-MIND Core Port behind Group U parity like every other scoring unit.

## Replay-as-corpus: the recorded discovery tree as a first-class memory object (2026-09-18, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Idea only; no code taken. This entry states only the mind-mem part.

### The connection to `similar_trajectories`

We already expose `similar_trajectories` and already record trajectory-shaped
data. The transferable idea is that a completed discovery history is not just a
*corpus to search* — it is a **replayable object**: a tree of decisions where
every node's realized outcome is stored, so an alternative decision policy can
be walked over it and scored by reading stored outcomes, at zero model cost.

The asymmetry that makes this land here is the same one the one-class-learning
entry above identifies: **we have abundant recorded good outcomes and almost no
labelled bad ones.** Measured on our own campaign data (2026-09-18):
`rejected` rows outnumber `keep` rows 579 to 1.
A replayable tree turns that lopsided pile into something you can ask
counterfactual questions of, instead of only nearest-neighbour ones.

### What this would actually mean for mind-mem

Nothing, until a question exists that needs it. The candidate is narrow and
should be stated narrowly: **should a completed discovery tree be a governed
block kind**, so that "what did campaign X explore, and what else could it have
explored" is answerable through recall rather than by hand-parsing
the lineage file in another repository?

Arguments against, recorded honestly:

- The tree's source of truth is an append-only TSV in another repo that already
  has deterministic resume. Copying it into mind-mem creates a second copy of a
  hash-chained artifact — a contradiction surface, which is the one thing this
  product exists to avoid.
- A pointer (campaign id → path + anchor hash) carries most of the value at a
  fraction of the risk.

**Provisional position: pointer, not copy.** Ingesting the full lineage as
blocks would be storing derived data we do not own the chain for.

### Precondition before any work

The research loop's replay bench must run first and show the replay signal is real. If
alternative policies do not separate on recorded trees, there is no
counterfactual worth remembering and this entry closes with a dated note.

### Falsification

Close this if the replay bench produces no ranking signal, or if a pointer-only
representation answers every question we actually ask of campaign history —
in which case the correct outcome is a `reference` block convention, not a new
block kind.

## Layer-attributed failure: giving outcome attribution a *where*, not just a *how badly* (2026-09-20, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Idea only — no code, no dependency. Sibling entry: the gate (owned outside this repository).

### Status of outside evidence

There is no layer-attribution implementation to port. This does **not** make the idea
worthless — the discipline is sound — but it means we would be building it, not adapting
it, and there is no outside evidence that it survives contact with a real system.

### What our attribution does today, and what it cannot say

`src/mind_mem/outcome_attribution.py` (466 lines) already answers the question
every other quality signal misses: not *"was this block a good match?"* but
*"did acting on it succeed?"*. Outcomes land in `recall_outcome` and project
into `calibration_feedback` (success → accepted, failure → rejected) so the
existing weight loop picks utility up for free. Its own docstring states the
constraint that governs any extension here: **"No parallel subsystem."**

What it cannot currently express is *where* a failure lives. Every failure
arrives as one undifferentiated signal against a block id. But a recall failure
has at least three distinguishable causes:

- **content** — the block said something wrong or stale
- **exposure** — the block was right but recall surfaced the wrong set, or
  ranked it wrongly
- **schema** — the block *could not* represent the thing that was needed

These call for opposite remedies. Content failure means revise the block;
exposure failure means the block is fine and the retrieval path is not; schema
failure means no edit to any block fixes it. Collapsing all three into one
score means the calibration loop down-weights good blocks for retrieval bugs,
which is an actively wrong correction.

### The discipline worth taking

The transferable rule is not the taxonomy — ours would differ — it is the
constraint attached to it: **attribute each recurring failure signature to
exactly one layer, and allow the remedy to modify only that layer.** One
variable at a time. The rationale is that the single-level
restriction isolates the hypothesis under test and limits regressions on the
validation set.

That is what would make `memory_evolution` auditable rather than a black box:
a proposal that claims to fix a content failure and also touches the retrieval
path has not isolated anything, and its accept/reject signal is uninterpretable.

### Precondition before any work

Measure the distribution first. Sample existing `recall_outcome` failures and
hand-classify them into the three layers. **If failures do not separate — if
most are genuinely ambiguous between content and exposure — this entry closes
with a dated note**, because a taxonomy nobody can apply consistently is worse
than one undifferentiated score.

### Falsification

Close this if hand-classification shows no stable separation, or if the
distribution is so lopsided (e.g. >90% content) that a layer dimension buys
nothing the existing signal does not already carry.

## Computed abstention: making "no record found" a measurement, not a convention (2026-09-20, shipped in 5.0.4)

**Status: shipped in 5.0.4, off by default** (`mind_mem.recall_abstention`,
`mind_mem.abstention_store`, `mm abstention-eval`). The shipped thresholds are
provisional. The text below is the entry as it was proposed; the audit box at the
bottom holds the measurement.

The convention for every caller that consumes this memory is: *recall first;
if nothing comes back, say "no record found" — never guess.* That rule is enforced by
prose. `recall` returns its ranked results and the caller decides, by convention, whether
the answer was good enough. A caller that skips the judgement gets no warning, and the
hallucination guardrail the rule exists to provide is exactly as strong as the discipline
of whoever wrote the calling code.

Based on recent research (verify claims, revision and artifact rights before reproduction).
A mechanical form exists. The *shape* of the probability distribution over candidates is the
uncertainty signal — concentrated on one outcome means a confident answer, spread out
means an uncertain one — and a flat distribution specifically means *none of the
candidates is a clear winner*. That shape can be collapsed into a single 0–1 statistic so
callers can threshold without recomputing it, and a system unable to express honest
uncertainty cannot be trusted.

We already produce the input this needs. Recall returns scored candidates; the
distribution across those scores is right there and is currently discarded in favour of
the ranked list.

### The change

- [x] **Derive an abstention statistic from the score distribution across recalled
      blocks,** returned alongside results. Not a new score on each block — a single
      property of the *set*, describing how separated the top candidate is from the
      rest.
- [x] **Return abstention as a first-class field,** so "five blocks came back and none
      of them is a clear match" is distinguishable in the response from "five blocks
      came back and the first one is clearly right." Today both are a list of five.
- [x] **Three bands, not one threshold.** A common pattern — act / proceed with
      caution / do not act — and the point that the boundary is not one
      number: the threshold for acting without confirmation should scale with what the
      caller intends to do with the answer. A recall feeding a governed write deserves
      a stricter band than one feeding a summary.
- [x] **Wire it to the existing calibration loop** rather than standing up a parallel
      one. `outcome_attribution` already projects success and failure back into
      calibration; abstention is a prediction that loop can score, which makes it
      falsifiable rather than decorative.

Tests, in the order of the rows: `tests/test_recall_abstention.py` (the statistic
and the bands), `tests/test_abstention_doors.py` (the field on each door), and
`tests/test_abstention_store.py` (the calibration loop).

### Relationship to work already on this roadmap

This is the same seam the conformal-calibration note reaches for from a different
direction, and it composes with the layer-attributed failure entry above: that entry
asks *which layer was responsible when recall went wrong*, this one asks *did recall
know at the time that it was on thin ice*. An abstention that fires and a failure that
is then attributed to content are consistent; an abstention that never fires while
content failures accumulate is a calibration bug this pairing would expose.

It does **not** introduce a second memory subsystem. No new store, no semantic graph, no
parallel index — a derived statistic over scores recall already computes.

### What is NOT taken

A hosted model. It is a closed-weight network call, and a remote probabilistic oracle
inside the recall path is incompatible with offline operation and with reproducible
recall. The statistic here must be computed locally and deterministically from scores we
already have.

### AUDIT STATUS


**Our side: measured on the shipped labelled fixture only.** On the FTS-indexed path the
statistic separates the queries with an answer from the queries without one (AUC 0.92).
On the unindexed full-scan fallback it does not (AUC 0.48). The fixture is no evidence
about a real workspace: `mm abstention-eval --labelled FILE` measures one
(`tests/test_abstention_separation.py`). If top-1 and top-2 scores of a workspace are
within noise of each other, the statistic is not informative there.

**Falsification condition.** Run recall over a labelled set where the right answer is
known to be absent. If the derived statistic does not separate those queries from ones
where the answer is present, there is no signal here and no amount of threshold tuning
will create one.

## The client surface is a memory boundary: one memory, N agent CLIs, no per-client trust tier (2026-09-20, Proposed)

### What prompted this

The number of distinct clients that can sit in front of one memory is growing
(agent CLIs, chat front ends, note-taking tools), and **every one of them is a
different trust context.** mind-mem is already used behind at least five MCP-wired
CLIs. The count is not the problem; the *undifferentiated* count is.

### The gap

mind-mem's admission filter (`admit_corpus`) governs **what content** is
resolvable. It does not model **who is asking**. Every MCP client that
completes the handshake gets the same corpus, because the server has no notion
of client identity beyond the transport.

That was correct when the clients were all ours and all local. It stops being
obviously correct when:

- a client reaches the model through a **resale router** — an extra party in
  the path that is not the model vendor (see the matching orchestrator item);
- a client is a **third-party agent CLI** we did not write and do not gate;
- the same corpus backs both a governed path and a public/benchmark path.

The rule we already apply by hand — *never route internal content through
an unknown intermediary* — is enforced today by **convention at the
prompt**, not by the memory layer. Discipline is not a mechanism. A prose rule
that is never mechanically enforced is a rule that drifts, which this repo has
already learned in the admission-filter context: the shared filter exists
precisely so withheld content is *unresolvable by construction* rather than
"filtered by whoever remembered".

### The shape of the fix

Give recall a **caller context** alongside its query, and let the admission
filter read it:

1. **Client identity at the boundary.** The MCP server records which client
   opened the session (it already knows the transport; what it lacks is a
   stable, declared identity it can attach to the call).
2. **A trust-path tag per client**, declared in config, not inferred: `governed`
   (own keys, own path, full corpus) vs `open` (router-reachable, third-party
   client, restricted corpus).
3. **`admit_corpus` takes the trust-path tag as an input.** Internal blocks become
   unresolvable on an `open` path *by construction* — the same guarantee the
   status filter already provides, extended along a second axis.

The invariant to preserve: a client that cannot prove its path gets the **most
restrictive** one. Undeclared defaults to `open`, never to `governed` — the
fail-closed direction, matching the "undeclared gates default to fail-closed"
rule used throughout.

### Why this is not just "add auth"

Authentication answers *who*. This needs *through what path* — a governed route
and a resold route can reach the **same model, with the same operator and the same credentials**,
and still differ in whether a third party sees the prompt. Path integrity is a
property of the route, not of the caller's identity, so an auth token alone
cannot express it. That is the same distinction the orchestrator draws in refusing
to treat a resold model route as a substitute for a first-party approval route.

### NOT AUDITED

No one has measured this. Specifically unknown:

- whether the MCP layer can even observe a stable client identity today, or
  whether every client is indistinguishable at the transport;
- how many blocks in the current corpus would actually be withheld on an `open`
  path — if the answer is "almost none", the mechanism buys little and should be
  closed as declined;
- whether trust-path tagging can be expressed in the existing config surface without a
  schema change.

The first step is the measurement, not the implementation.

### Falsification condition

Partition the corpus by the path each block *should* be visible on, then count.
If the `open` path would see essentially the whole corpus — i.e. we hold almost
nothing that a third-party path should not see — then this entry is solving a
problem we do not have, and a convention at the prompt is the
proportionate control. Conversely, if a meaningful fraction is internal-only,
then the current design is one careless client away from leaking it, and the
mechanism is overdue.

---

## Prefix-stability as a recall property: what KV-cache practice implies for how we order injected context (2026-09-20, Observed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> **Ideas only — no code, no dependency.**

### The mechanism, stated exactly

Production inference engines re-use the KV cache across requests, not only
within one. The re-use is **prefix-only**, and the reason is structural rather
than an implementation limit: LLMs are autoregressive, so every token
conditions every later token. A single differing token changes the model's
internal representation of everything after it, even where the remaining text
is character-identical.

The consequence is sharp. **A shared prefix ends at the first differing token**,
and everything past that point is recomputed. Two prompts that differ only in
their opening token share *nothing*, however identical the rest. The
optimization rule that follows is one line: **novel tokens belong as late in the
context as possible.**

This is also what pay-per-token APIs are pricing when they bill cache-hit input
tokens below cache-miss ones.

### Why this lands on mind-mem specifically

mind-mem's job is to inject recalled context into an agent's prompt. That makes
the **ordering of what we inject a performance property of the whole system**,
not a cosmetic choice — and it is one we have never treated as such.

The failure mode is concrete and plausible. If injected memory carries anything
that varies per call near the front — a timestamp, a recall-score line, a
session id, a per-query relevance header, a reordered block list — then every
call is a cache miss on the entire downstream prompt, including the large static
system prompt sitting behind it. The content would be *substantively* identical
and the cache would still be defeated, because prefix matching is by token, not
by meaning.

That is the whole finding: a single volatile token at the front of an injection
can invalidate the cached prefill of everything after it, on every call, and it
would be invisible in every functional test we run.

### What this licenses

1. **Stable-first ordering for injected context.** Anything invariant across
   calls — the system prompt, durable project facts, long-lived governed blocks
   — goes first. Anything that varies per call — query-specific hits, scores,
   timestamps, session state — goes last. This is free to adopt and cannot hurt
   correctness.
2. **Determinism of block ordering becomes a performance requirement, not only
   a hygiene one.** If two recalls returning the same block set can emit them in
   different orders, we defeat prefix caching for no benefit. Ordering must be a
   deterministic function of the block set.
3. **Keep volatile metadata out of the prefix entirely where it is not load-
   bearing.** A recall score printed ahead of the content is a per-call token.
   If a consumer does not need it, it should not be in the injected text at all.

### What it does NOT license

- **Any claim about our current cost or latency.** Nobody has measured whether
  our injections actually defeat prefix caching today. The mechanism is
  certain; our exposure to it is unmeasured. Stating otherwise would be the
  "artifact that looks like a status is not the status" error.
- **A change to what is admitted.** This is purely about the *order* of already-
  admitted content. `admit_corpus` governs what is resolvable; nothing here
  touches that, and ordering must never be allowed to become a second, informal
  admission path.
- **Anything about the local stack.** Our own embedding and BM25 path has no KV
  cache. This applies only where recalled context is injected into a hosted
  model's prompt.

### The adjacent idea worth noting, not adopting

A four-level KV storage hierarchy is common practice — GPU VRAM, host
RAM, local SSD, networked SSD — in descending bandwidth, with hot blocks kept
high and cold blocks demoted. That is a recognizable description of what a
tiered recall cache would look like, and the parallel is tempting. It is
recorded here and explicitly **not** proposed: our retrieval bottleneck has
never been measured to be storage bandwidth, and building a tier hierarchy
against an unmeasured bottleneck is the mistake this file exists to prevent.

### Falsification condition

Measurable directly, and cheap. Issue the same recall twice against a hosted
model that reports cache-hit token counts, and inspect the injected prefix for
per-call variation. If injections are already prefix-stable and cache-hit
counts are high, this entry is closed as a non-issue. If the first differing
token sits near the front of the injection, the reordering is worth doing and
the cost of not doing it is quantified by the same measurement.

- **Status:** Observed. Measurement first; no implementation authorized.

## Structure-first recall: route to the heading, then search inside it (2026-09-24, Proposed)

**Status: PROPOSED. Not audited on our side. Do not implement before the falsification
gate below has a measured baseline.**

Recall today scores every chunk in the corpus against the query, flat. The document's own
outline (its headings, and the path from the file root to each section) is thrown away
at scoring time, even though `smart_chunker.py` already splits on headers when
`retrieval.smart_chunking` is enabled. A chunk three levels under
`## Group T > ### T3 — supersession-as-admission` competes on equal terms with a
same-worded chunk from an unrelated file.

Based on recent research (verify claims, revision and artifact rights before reproduction).
Routing a query to the most specific section heading first, then answering from inside
that section, is expected to beat flat chunk retrieval on long structured documents. The
hypothesis worth testing is that the gain comes from the outline itself. A fine-tuned-model
form is not needed to test it
(see "What is NOT taken").

### The change

- [ ] **Heading tree per file.** At index time, record for every chunk the full heading
  path it sits under (`file > ## A > ### B`). Derived data only, rebuilt with the index.
- [ ] **Heading-first scoring leg.** Score the query against heading paths with plain
  BM25 (no model), keep the top-k sections, then either restrict or boost chunk scoring
  to those sections. Both variants measured, one kept.
- [ ] **Flag, off by default.** `retrieval.structure_first.enabled = false`. With the
  flag off, recall output must be byte-identical to today, and the off path must add no
  parse or per-query work (the off path is silent and free). Same resolution pattern as
  `resolve_smart_chunking_config`.
- [x] **Scope chat citations to the retrieved set** (by default;
  `require_in_evidence=False` turns it off). `chat_citations` already rejects a
  citation that does not resolve to a real workspace block. Tighten the resolver
  `chat_with_memory` passes so a citation must also be a block *this answer retrieved*.
  An answer can then only cite what it was actually shown, by construction rather than
  by a post-hoc corpus lookup (`tests/test_chat_with_memory.py`).

### What is NOT taken

- **Corpus-in-weights retrieval** (training the corpus into a model that emits document
  ids). It needs retraining whenever the corpus changes; a governed store that changes on
  every approved proposal cannot use it.
- **The whole outline in the prompt.** A multi-thousand-token table of contents per query
  is the cost this entry exists to avoid.
- **Fine-tuning anything.** If BM25 over headings does not capture the gain, the entry is
  declined, not escalated to a trained router.

### Falsification

Run the current recall benchmark set with the flag off and on. The flag earns a place
only if recall@1 improves measurably on structured files (roadmaps, specs, long
decision logs) *and* does not regress on flat short blocks. If headings in our corpus are
too generic to separate sections (many `### Status`, `### Falsification`), the heading leg
carries no signal and this entry closes as declined.

## Rule ledgers and violation history as governed memory (2026-09-26, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> **Ideas only — no code, no dependency.**

### The idea

Agents work under written rules. mind-mem already stores decisions and guardrails
(`check_guardrails`, `recall_with_guardrails`). What it does not store is **which rules
exist, how each is enforced, and how often each is broken.**

- **Rule ledger block type.** One block per rule: text, source file and line, source
  content hash (staleness), enforceability class (`lint | deferred | model |
  unenforceable`), and scope (per action / per turn). Ledger updates go through
  `propose_update` like any other governed change.
- **Violation history from transcript replay.** Past agent sessions are reconstructed
  action by action and checked against the ledger. The result — violation counts per
  rule, per agent, over time — lands as evidence attached to the rule block, so
  `recall` can answer "is this rule actually followed?" with a number, not a belief.
- **Calibration record.** For judge-checked rules, the score distribution over ~20
  historical changes is stored with the rule. A rule that never crosses its threshold
  (weak) or fires on most changes (noisy) is flagged by `scan` as a contradiction
  between the rule and its own enforcement.

### What it does NOT license

No judge model runs inside mind-mem, and no rule verdict ever writes to the source of
truth directly. The ledger is memory about enforcement, not an enforcement engine.

### Falsification condition

Replay one month of saved transcripts against the ten most-cited operational rules.
If measured violation rates are near zero for all of them, the history leg is not worth
storing and this entry closes as a non-issue.

- **Status:** Proposed. No implementation authorized.

## Write-time relation, intake dedup, and memory-gated screening (2026-09-28, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Ideas only — no code, no dependency.

### Why

Three things a research-intake pipeline needs from memory are partly present in
mind-mem today but are only reachable *after the fact* (via `scan`) or by
convention (an agent remembering to search first). Each becomes a step instead.

### 1. Relation tag at write time

`propose_update` gains an optional `relation` field whose values reuse the
existing `block_lineage` edge vocabulary (`refines`, `supersedes`,
`contradicts`, `supports`, plus `new` for "no related block"). When set, the
apply path records the matching lineage edge in the same governed write.
When the proposer claims `new` but `find_similar` returns a close match, the
proposal is flagged for review instead of applied.

Effect: a stale fact is caught when its replacement is written, not weeks later
by a contradiction scan. `scan` stays as the backstop.

### 2. "New or known?" as a callable step

A single tool (or a documented `find_similar` + `recall` recipe) that takes an
incoming item (URL, repo, paper id, free text) and returns
`known: [block ids] / new: [aspects not covered]`. Intake surfaces (a chat
adapter, a research tool) call it before any analysis starts.

### 3. Memory gates the screen

`check_dead_ends` + refuted-claim blocks become an input to intake screening:
an item that matches a recorded dead end or refuted claim is down-ranked or
skipped, with the matching block id attached so the skip is auditable.

### Status

Proposed. Order: §1, then §2 and §3. Consumers are research-intake tools
and the chat adapter's link intake.

## Model training: tokenizer-independent metrics and attested vocabulary trimming (2026-10-03, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Ideas only — no code, no dependency.

### 1. Bits per byte for any comparison across tokenizers

Perplexity and loss are measured per token, so two models with different
tokenizers cannot be ranked by them: the one that splits text into more tokens
looks better or worse for reasons unrelated to quality. The shipped 4B and the
planned 2B use different tokenizers. Any quality comparison between them, or
against an external baseline, reports bits per byte on the same raw text,
computed in fixed point so the number reproduces on every machine. The release
gate stays the un-softened 95/95 eval harness (`train/V4_RETRAIN_TODO.md`);
bits per byte is a reported side metric, never a substitute for it.

### 2. Vocabulary trimming for the 2B model, as an attested step

In a small model the embedding and output tables can hold a majority of the
parameters. mind-mem's corpus is English and code heavy, so most of a large
multilingual vocabulary is never used. Trimming unused entries frees that
budget. The trim is a deterministic step that emits a signed old-ID → new-ID
map alongside the weights, so every token of the trimmed model traces back to
the original vocabulary, and a rebuild from the same inputs produces the same
map byte for byte.

### Falsification condition

§1 is wrong if bits per byte and the 95/95 harness disagree on the ranking
of two models and the harness ranking holds on blind review (then the side
metric adds noise, not signal). §2 is not worth doing if the trimmed 2B scores
below the untrimmed 2B on the harness.

### Status

Proposed. §1 applies to the next cross-model comparison; §2 waits on the 2B
training track.

## Checking incoming material against our own claims, and learning from user edits (2026-10-03, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Ideas only — no code, no dependency.

### 1. Claim conflict check for incoming material

Contradiction detection today runs inside memory (block against block). The
same check is pointed outward: a new paper, post, benchmark or competitor
release is compared against the claims we have published or committed to
(roadmaps, READMEs, site copy, recorded benchmark numbers). A conflict, such as
a result that undercuts a number we state, or a method that contradicts a
stated assumption, becomes a proposal through `propose_update` with both
sources attached, never a direct edit. Our public claims are indexed as their
own block kind so the comparison has a fixed target.

Builds on the 2026-09-28 entry: the "new or known?" step decides whether an
item is new; this step decides whether it conflicts with what we say.

### 2. Learning from user edits

When a user edits a draft before sending it (a post, a reply, a
message), the before-and-after pair is recorded as a style signal. Two uses:

- **A measured edit distance per draft type**, tracked over time, so "drafts
  need fewer edits" is a number rather than an impression. This feeds the
  existing `calibration_feedback` / `calibration_stats` surface.
- **Retrieved examples for the next draft**: the most similar recent edited
  pairs are offered to the drafting agent as examples. Nothing is trained on
  them without a separate decision.

Edit pairs are private user data: stored locally, excluded from any export
by default, and never sent to an external model.

### Falsification condition

§1 is not worth keeping if, over a month of intake, it raises no conflict the
operator acts on. §2 is not worth keeping if the edit distance does not fall
after examples are offered, measured against drafts produced without them.

### Status

Proposed. Consumer: an approval queue,
where both kinds of output arrive as items to approve.

## Recorded changes of mind, per-source intake, and a guide-first launch surface (2026-10-05, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Ideas only — no code, no dependency.

### 1. "Changed my mind" as a first-class proposal

Today a reversed decision lands through `supersede_decision` or a contradiction
resolution, and the reason for the reversal lives, at best, in free text. The
change is to make the reversal itself a recorded event: a proposal type that
carries the old claim, the new claim, the evidence that moved it, and the date,
and that still goes through `propose_update` and the HITL gate like any other
write. The old block is kept and marked superseded, never rewritten.

What this buys: `memory_evolution` and `block_lineage` can answer "when and why
did we stop believing X?" from structured fields instead of prose, and recall
can surface the reversal alongside the current claim, so an agent does not
re-propose an idea that was tried and dropped. This is the same discipline as
the dead-end registry, applied to beliefs instead of experiments.

### 2. Intake adapters per source type

`importers/` covers filesystems, OKF, Qdrant and note formats, and
`transcript_capture` covers agent sessions. What people actually feed a memory
system is wider: web pages, PDFs and papers, video transcripts, newsletters,
reading highlights, voice notes and exported chats from other assistants. Each
gets a thin adapter that produces blocks with an `external-ingest` provenance
class, runs the existing ingest codepoint sanitization, and passes the
2026-09-28 "new or known?" check before anything is proposed. Adapters never
write directly; they produce proposals.

Order of work: chat export and PDF first (most frequent inputs here), then
transcripts and voice (the local `transcribe` path already exists), then the rest.

### 3. A guide-first launch surface

Based on recent research (verify claims, revision and artifact rights before reproduction).
Packaging, not technology, often decides adoption: a structured guide, a starter
workspace to clone, and an annotated map of every component, each item linking to its
source. For the mind-mem launch, the docs should be shaped that way: a short concepts track (why
governed memory, why proposals instead of edits, why contradictions are
surfaced), a starter workspace that runs in minutes, and a generated component
map. A quiz over one's own memory is a good live demo of recall.

### Falsification condition

§1 is not worth keeping if, after a month, no recall answer or agent decision
uses the recorded reversal fields. §2 is not worth keeping for a given source
type if it produces no proposal the operator approves in that month.

### Status

Proposed. §3 is tied to the mind-mem 4B release docs work.

## Hash-addressed bodies and compaction on a live store (2026-10-07, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Ideas only, no code, no dependency.

### 1. Store large block fields once, by content hash

Large fields (evidence payloads, attached tool output, long statements) are stored
under their content hash and referenced from blocks. Identical bodies are written
once. The hash the evidence chain already computes is the dedup key, so there is no
second index to keep in sync. A storage-format change applies only to writes that
start after the change; an in-flight proposal keeps the format it was created with.

### 2. `mind-mem compact` against the running store

- Runs on the live instance, not on a copy: waits for in-flight writes and pending
  apply operations to finish, takes a backup, compacts, and prints size before and
  after.
- Batch mode stops at the first failure and does not retry; the backup is the
  recovery path, and the failure is reported with the block it stopped on.
- Compaction never changes recall results: a fixed query set must return identical
  ranked IDs before and after, and the evidence chain must still verify.

### Falsification condition

§1 is not worth keeping if dedup saves under 10% of store size on the real
workspace. §2 is not worth keeping if the before/after recall check ever differs on
the fixed query set; in that case compaction is a correctness risk, not a cleanup.

### Status

Proposed.

## Forward-only training trial for the ternary 2B model (2026-10-07, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
A zeroth-order method adds Gaussian noise to each linear layer's output, independently at
every token, and rewards each token's noise by the change in loss at that token. It needs
only forward passes, and the model does not have to be differentiable. Whether it matches
backprop is what the trial below measures.

The planned 2B model has ternary weights ({-1, 0, +1}). Backprop cannot differentiate
through those, so ternary training normally keeps a float shadow copy of every weight and
passes gradients straight through the rounding step. A forward-only method could train
the ternary weights directly.

### Trial

- Small first: a ternary model of at most ~100M params on local 8 GB GPUs, trained both
  ways (straight-through backprop vs forward-only) on the same data and token budget.
- Compare on the existing harness gates, not on training loss alone.
- If the noise is generated by a seeded counter-based generator (see the compiler
  roadmap's counter-based generator phase), the training run is reproducible step by step, and the evidence
  chain can anchor the trajectory, not just the final weights.

### Falsification condition

Not worth pursuing for the 2B model if, at matched compute, the forward-only model scores
below the straight-through model on the harness gates. The method costs more compute than
backprop at matched quality, so it earns a place only by training something backprop
trains badly.

### Status

Proposed. Does not block the 4B model or the backprop-trained 2B plan; it runs after the
4B model reaches its gates.

## Agent-facing ergonomics: tool hints, safe retries, sighting counts, addressable memory (2026-10-08, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Ideas only, no code, no dependency. None of the items below
relaxes propose → review → apply. Already covered elsewhere in this roadmap and not
repeated here: Obsidian vault sync with wikilinks, the 16-client hook installer, the
cross-encoder reranker, fact slots, and the single-binary endgame (Pure-MIND port).

### 1. Behavior hints on every MCP tool

Annotate each tool with the MCP hints `readOnlyHint`, `destructiveHint`,
`idempotentHint` and `openWorldHint`. Agents currently learn which of our tools
change state by trial and error. Hints are derived from the existing
`ADMIN_TOOLS` / `USER_TOOLS` classification, so the two cannot disagree; a CI test
fails if a tool has no hint or if a hint contradicts its ACL class.

### 2. Retry-safe proposals (`operation_id`)

`propose_update` and the other write-path tools accept an optional `operation_id`.
An exact replay returns the original proposal id without creating a second one; the
same id with a different payload is refused with a conflict error; an id whose
proposal was rejected or rolled back returns that outcome. Agents retry on timeouts,
and today a retry can stage a duplicate proposal for a reviewer to clean up.

### 3. Sighting counts instead of duplicate proposals

When an incoming write normalizes to the same content hash as an existing active
block, record the sighting (`seen_count`, `last_seen_at`, observing agent) on that
block and stage nothing. Sightings are evidence, not edits: they never change the
block body and they are appended to the evidence chain. They feed the existing
importance and decay signals ("five agents independently re-observed this").

### 4. Review-after dates

A block may carry `review_after`. When the date passes, the block is surfaced in the
review queue as "re-verify", with its recall rank unchanged. This is the explicit,
operator-visible counterpart to decay by fact type: decay lowers rank silently,
review-after asks a person. Status-type facts get a default; decisions get none.

### 5. Addressable memory URIs and a context-build tool

Stable URIs — `memory://block/<id>`, `memory://entity/<name>`,
`memory://topic/<slot>` — usable in block bodies, recall results and citations. A
`build_context(uri, depth)` tool walks from a URI along governed edges and returns a
bounded, cited bundle. It reuses `traverse_graph`; every leg reads through
`admit_corpus`, so withheld blocks stay unresolvable by URI.

### 6. Inline observation and relation syntax

Parse `- [category] text #tag` and `- relation_type [[Target]]` lines in block
bodies and vault files. Relations become **edge proposals** (`propose_edge`), never
direct edges, so this closes part of the open "automatic edge extraction on write"
item without bypassing review. Same syntax in the Obsidian vault export, so a person
editing a note in Obsidian adds governed edges the same way an agent does.

### 7. Read-only terminal browser (`mm tui`)

Browse blocks, the proposal queue, contradictions and the evidence chain from the
terminal. Phase 1 is strictly read-only. Approve/reject from the TUI is a later
phase and goes through the same `approve_apply` path with an explicit confirmation;
the TUI never writes the store directly.

### 8. Git-portable team sync

Export the governed store as append-only, content-addressed chunk files under
`.mind-mem/sync/` so a team shares memory through an ordinary git repo. Deletes
travel as lifecycle records (RA.3), not by removing files. Imported chunks arrive as
proposals in the receiving workspace and are applied only after review there. This
is the cheap path to multi-machine memory; real multi-node replication stays its own
item.

### 9. Read-only Markdown view of the governed store (`mm export --markdown`)

Render the whole active, admitted corpus as a folder of Markdown notes, one per
block, with front matter (id, type, status, maturity, supersession, evidence hash)
and `[[wikilinks]]` for governed edges, so the store opens directly as an Obsidian
vault or any Markdown tool. Today `vault_sync` writes one caller-supplied note at a
time; nothing renders the governed store itself. The export reads only through
`admit_corpus`, so quarantined and pending content never reaches disk, and it is
**read-only by construction**: edits made in the view are never read back. Changes
go through §6 (inline syntax → proposals) or `propose_update`. Output is
deterministic (same store → byte-identical folder), so it diffs cleanly in git and
doubles as a human-readable audit snapshot.

### 10. Single-binary install and TUI on the Pure-MIND port

When the Pure-MIND port lands, ship `mm` as one self-contained binary (no Python, no
runtime dependencies) that includes the §7 terminal browser. Until then the Python
package stays the only supported install; no interim bundler is built (see the
rejected PyOxidizer item).

### What is NOT taken

- Direct agent writes to the store, in any form.
- A hosted subscription service; MIND-Mem stays local-first.
- Code from outside tools (some are copyleft-licensed); no outside code is a dependency.

### Falsification condition

§1 is not worth keeping if agents' wrong-tool calls on a fixed task set do not drop.
§2 if no duplicate proposals from retries appear in a week of real agent logs. §9 if a
re-export of an unchanged store is ever not byte-identical, or if any withheld block
appears in the export. §3 if
sighting counts do not change ranking on any LoCoMo or LongMemEval question. §5–§6
if they add no recall gain over `traverse_graph` alone on the multi-hop subsets. §8
if a two-machine round trip ever applies a chunk without a review step.

### Status

Proposed. §1–§3 are small and do not change the model-facing surface beyond adding
optional fields; §5–§6 change tool schemas and must be settled before the 4B
model's final training round, not after.

## Training data: answer-only loss, per-fact weighting, and small decision gates (2026-10-14, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
One point applies to our model training directly: only the text the model itself writes should
carry loss. Our current scripts do not do that.

### 1. Answer-only loss (fix before the next 4B training run)

Both training scripts compute loss over the whole sequence. `train/qlora_local_3080.py`
flattens each chat into one `text` field, and `train/train_qlora.py` passes chats to the
trainer without assistant-only loss. Every row therefore spends loss on the system prompt
and the user question, not just the answer.

- Mask everything except assistant tokens. Use the trainer's assistant-only loss if the
  base model's chat template marks the assistant spans; otherwise mask in our own collator.
- Gate: print one batch and check that the number of trainable tokens equals the number of
  assistant tokens. Positive control: a known system-prompt token must carry label `-100`.

### 2. Weight per source fact, not per row

Each tool appears in about five reworded variants, and the addendum is deliberately copied
several times. Weight each row by `1 / (variants of its source fact)`, so heavily reworded
tools do not dominate by accident. Deliberate upweighting stays, but as an explicit weight
recorded in the corpus manifest, not as duplicated rows.

### 3. Branching sessions, trained once (when multi-turn traces enter the corpus)

The corpus today is short single questions, so this does not apply yet. When agent traces
with retries or context compaction are added: merge each session into a prefix tree, train
a shared prefix once, keep at most about five paths per session, and give each session equal
weight however much it branched.

### 4. "Could not assess" is not "scored zero"

For incomplete or timed-out evaluation items, record an unassessable result separately from
a real zero. Unassessable items are excluded from both training targets and scores, never
silently counted as failures.

### 5. Small decision gates as small tabular models

Gates such as recall abstention ("should recall hold back on this answer?") work on a
handful of numeric features. Try a tuned gradient-boosted tree first and a pretrained
tabular model second, both behind the existing calibration item. The fitted gate carries
an evidence record: hash of the training table, hash of the fitted weights, and the
harness score at fit time.

### Falsification condition

§1 is wrong if the answer-only model scores below the full-sequence model on the strict
95/95 harness at the same data and steps. §2 is wrong if per-fact weighting lowers any
per-tool score on the harness. §5 is not worth keeping if the fitted gate does not beat the
current fixed threshold on held-out abstention cases.

### Status

Proposed. §1 lands before the 4B model's next training run, and that run must pass the
strict 95/95 harness again before it counts. §2 goes with §1. §3–§5 wait for the data they
need.

## Sub-1-bit low-rank sign factorization vs ternary for the 2B model (2026-10-14, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
A sign-factorization format stores each weight matrix as two low-rank factors with +1/-1
entries plus short scale vectors and a binary residual pass, at about 0.1 to
1 bit per weight. It is a direct competitor to the ternary ({-1, 0, +1})
format planned for the 2B model, and the choice should be made on our gates,
not on published results.

### Trial

- Train both formats from the same teacher, data and token budget, at matched
  storage (~1-1.6 bits per weight). Quantization-aware training with
  distillation in both cases.
- Score on the existing harness gates (95/95 strict), not on perplexity.
- Inference runs on a sign-matrix kernel, so the
  comparison also checks cross-substrate byte-identity of the outputs.

### Falsification condition

Ternary stays the 2B format if the sign-factorized model scores below it on
any harness gate at matched storage. Newer base models are expected to
lose far more quality at 1 bit than older ones, so this is a real risk.

### Out of scope

The 4B model keeps its current plan. Its strict gates leave no room for the
quality loss this format brings at or below 1 bit.

A measurement of these formats on the 4B weights (added 2026-12-11; see the training
recipe entry of 2026-11-11) is research only. It changes nothing in this paragraph: the
release 4B does not take this format.

### Status

Proposed. Runs after the 4B model reaches its gates; needs a GPU training
budget, which is a separate go decision.

## Looped mixture-of-experts as a third 2B option (2026-10-14, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Looped models run the same
layers several times instead of stacking new ones. With plain dense layers
the extra loops stop helping quickly. With a mixture of experts, each loop can
send a token to different experts, so repeated passes keep adding something.
Any gain is expected on reasoning tasks and barely at all on
knowledge tests.

### Why it fits a memory model

The knowledge caveat works in our favour. A memory model does not need to
store facts in its weights: they sit in the governed store and come back
through retrieval. Its parameters only have to reason over what retrieval
hands it, which is the case where looping helps. A small looped model trades
extra compute for fewer parameters, which suits the RTX 3080-class and
on-device targets.

### Trial

- Add a looped MoE arm to the 2B comparison, next to ternary and the sub-1-bit
  sign factorization above. Same teacher, data and token budget for all arms.
- Match on stored size, and report compute per token separately: a 5-loop
  model still does about 5 passes of work per token, so it saves memory, not
  serving cost.
- Score on the existing harness gates (95/95 strict), with the retrieval-heavy
  and multi-hop slices reported on their own.
- Expert routing is pinned and deterministic, so outputs stay byte-identical across substrates.

### Falsification condition

Dropped if it does not beat the dense 2B arm at matched stored size on the
harness gates, or if its gain is confined to slices the 2B model does not
serve.

### Out of scope

The 4B model keeps its current plan.

### Status

Proposed. No result is reproduced here. Runs
with the rest of the 2B comparison after the 4B model reaches its gates; the
GPU training budget is a separate go decision.

## Benchmark: inherited memory across agent generations (2026-10-16, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
One long agent run tends to
fixate on its first approach, and restarting with a fresh agent that inherits
the workspace plus a short note of what was tried and what failed is expected to recover much of
that loss. That inherited note is memory, and it is exactly the kind of memory that
goes wrong quietly: a stale "this failed" entry steers every later generation away
from the right fix, and two generations can record contradicting conclusions.

This benchmark measures whether mind-mem makes that inheritance better than a plain
note, and publishes only measured numbers.

### Setup

- A fixed suite of long tasks. Each task is run by successive fresh agents
  (generation 1, 2, 3, ...), each with a clean context and a fixed per-generation
  budget. The workspace carries over between generations in every arm.
- **Arm A (no memory):** each generation starts from the workspace alone.
- **Arm B (plain note):** each generation also inherits a plain-text note written
  by the previous one, with no governance.
- **Arm C (mind-mem):** each generation writes its tried / failed / hypothesis /
  next-idea findings through `propose_update`, and the next generation reads them
  back through recall. Failed attempts carry their evidence, and contradictions
  between generations go through the normal contradiction handling.
- Same model, same tasks, same per-generation budget and same number of
  generations in every arm.

### What is reported

- **Success rate per generation**: the fraction of tasks solved by generation N,
  per arm, so the curve shows whether inherited memory compounds or saturates.
- **Cost**: tokens and wall-clock per solved task, including the cost of writing
  and reading memory in Arm C.
- **Contradiction handling**: how many contradictions between generations were
  detected, how many were resolved, and how many stale "failed" entries were
  correctly superseded when a later generation found the fix. Planted
  contradictions give a known-answer check.
- **Repeated dead ends**: how often a generation re-tries an approach that an
  earlier generation already recorded as failed.

### Gates

- Only measured numbers are published. Every reported figure links to the run
  manifest (task set, budgets, seeds, version) so it can be reproduced.
- Arm C is claimed as an improvement only if it beats both Arm A and Arm B on
  success rate at equal total budget, with the memory overhead counted in that
  budget.
- Planted contradictions must be detected; a run that misses one is reported as
  a failure of the contradiction gate, not averaged away.

### Falsification condition

Dropped as a claim if Arm C does not beat the plain-note arm at equal budget, or
if governed notes reduce repeated dead ends without improving the success rate.

### Status

Proposed. Nothing run yet. Needs the long-task suite and the multi-generation
harness first; no numbers will be stated until a full run exists.

## Benchmark: memory on a codebase that inherits its own past (2026-10-19, Proposed)

A companion to "Benchmark: inherited memory across agent generations" (2026-10-16).
That entry hands work from one fresh agent to the next. This one keeps one agent on
one codebase while each task depends on the agent's own earlier work, which is how
memory is used in long coding sessions.

Based on recent research (verify claims, revision and artifact rights before reproduction).
An external benchmark of this shape exists: real open-source
repositories turned into streams of dependent milestones, each built on the agent's
own earlier code rather than on a correct copy. Agents are expected to score far lower
when they inherit their own work than when every milestone starts from a correct base.
New features keep landing at a steady rate. What levels
off is keeping old behaviour working: regressions pile up and later milestones run
on a damaged codebase. Reading and searching also surge after every context
compaction, as the agent rebuilds what it already knew.

Both failure points are memory problems: what the agent knew before a compaction,
and which earlier change broke which test. MIND-Mem claims to help with exactly
these, so this is where the claim should be measured.

### 1. A paired run on the external benchmark

- One repository first; the full set only if the first shows a signal.
- **Arm A:** the agent as shipped. **Arm B:** the same agent with the MIND-Mem MCP
  server attached and the standard instructions (recall before acting,
  `propose_update` after learning). Same model, same budget, at least 3 seeds per
  arm.
- Report the benchmark's two halves separately: features completed, and existing
  tests kept passing. Memory should mostly move the second. A gain only in the first
  is a different claim and is reported as such.
- Cost: one full evaluation with a frontier model is expensive, and paired,
  seeded runs multiply that, so the pilot needs a stated compute budget.

### 2. Re-orientation cost after compaction

Count the read and search calls in a fixed window after each compaction, per arm. If
memory works, that surge shrinks. `resume_brief` and `prefetch` are the surfaces
under test. The metric comes from the same transcripts as §1, so it costs nothing
extra.

### 3. Carried beliefs must stay checkable

The same line of work shows the other side of carrying things forward: one early wrong
change keeps breaking later work. A memory that carries a wrong belief forward does
the same. In these runs, log every recalled block with its run step, and count
recalled blocks that describe a file the agent has since changed, and how often they
were still served afterwards. The target is that the existing staleness and
contradiction paths stop serving such a block before the agent acts on it again.

### What is NOT taken

- No code from the benchmark or its pipeline. It runs as an external harness,
  unmodified, and its licence is checked before use.
- No competitor numbers. Other memory products already report results on this
  benchmark; those are self-reported and are not quoted.
- No training data. The benchmark data stays out of the 4B model's training set,
  otherwise the run measures memorisation.

### Falsification condition

Dropped as a claim if, beyond seed spread, the MIND-Mem arm does not keep more
existing tests passing than Arm A, or if the read-and-search surge after compaction
does not shrink.

### Status

Proposed. Nothing run yet. Needs the benchmark harness with an MCP attach point, and
a stated compute budget for the paired, seeded runs.

## Verdict-labelled lessons and a benchmark leak scan (2026-10-19, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Agents that improve their own setup on unseen, ungraded tasks can keep a
shared library of lessons across tasks. What keeps that library honest is a format, and the format fits MIND-Mem
directly. A run that fetches its own task's grading rubric unprompted
is the failure a memory benchmark must rule out. Ideas only; no code adopted.

### 1. Every lesson carries a verdict

A lesson is stored only with one verdict on the change it describes:

- **helped**, **hurt**, **no observed effect**, or **confounded**.
- **Confounded** is required whenever more than one thing changed at once, or a single
  run is the only support. An invented attribution misleads every later reader; a
  confounded row is still a useful record.

### 2. At most one lesson per task, in a fixed shape

The reflection after a task writes at most one lesson, as **situation / lesson /
evidence / confidence**, or writes nothing. The evidence field names the run step or
block that supports it. Writes still go through `propose_update`, so the existing
review and contradiction checks apply unchanged.

### 3. Lessons are re-checked on use

A task reads only lessons from earlier tasks, and a fact taken from a lesson is
re-checked against the current state before the agent acts on it. A lesson the current
state contradicts is marked stale through the existing staleness path and is not served
again until reviewed. This is the same rule as §3 of "Benchmark: memory on a codebase
that inherits its own past": carried beliefs must stay checkable.

### 4. Leak scan before every benchmark run

Before a benchmark run starts, scan everything the system under test can read (the
memory store, the workspace, the assembled context) for gold answers, answer-key and
grader paths. On a hit the run refuses to start; the scan is never loosened to let it
proceed. The scan result, with a hash of what was scanned, is stored with the run, so a
published score carries proof that no answer key was reachable.

### Falsification condition

§1 to §3 are dropped if, on the paired runs of the two benchmark entries above,
verdict-labelled lessons do not beat free-form lessons beyond seed spread. §4 costs one
scan per run and stays unless it raises false alarms on clean benchmark data.

### Status

Proposed. Nothing built. §4 is a precondition for publishing any further benchmark
number.

## Transcript capture beyond one agent CLI (2026-10-21, Proposed)

### Deliverable

The write side reaches 69 clients (41 MCP-aware) through `mm inject` and the hook installer. The read side, `transcript_capture --scan-recent`, reads one client's history directory. Add one reader per client that maps its local history (JSONL files or SQLite tables) to one event shape. Required fields: `id`, `kind`, `raw` (the original record). Optional fields: `timestamp`, `role`, `text`, tool name, input, output, `model`. `kind` is one of `user`, `assistant`, `tool_call`, `tool_result`, `error`, `meta`. `scan_transcript` runs on the event shape, so a new client adds a reader and never touches extraction. A reader opens only history paths, never credential files that share a directory or database with the history. A field the client does not record is stored absent, never inferred. Captured text passes the existing pre-write redaction, and every signal enters memory only through `propose_update`. Ideas only; no outside code adopted.

### Measurement

Per reader over 30 days: records read, events by kind, unknown records counted as `meta`, signals proposed and accepted.

### Acceptance gate

- Each reader ships a redacted fixture and a fingerprint of the record types and keys it knows. Its drift check exits 0 (current sessions match), 1 (a new type or key; prints the difference) or 2 (cannot check: client missing, no recent session, too few records). Too few records is 2, never 0.
- Positive control: the committed fixture exits 0 and yields the expected event counts.
- Mutation controls: a fixture with one injected unknown key exits 1. A reader patched to drop unknown records turns its count test red. A planted token in a fixture is absent from the resulting proposal; removing the redaction call turns that test red.
- A path allow-list test fails if a reader opens any file outside the client's history paths.

### Falsification

A client's reader is dropped if its sessions produce no accepted proposal over 30 days of capture.

### Status

Proposed. Nothing built. Order: the clients in `docs/client-integrations.md` that keep local history files, most-installed first. An architecture audit verdict is required before implementation.

---

## Dreaming over agent sessions: a nightly pass that learns across sessions (2026-10-23, Proposed)

### Deliverable

A sixth `dream_cycle` pass over the last N days of captured session events. It reuses the event shape and redaction from "Transcript capture beyond one agent CLI" and reads no new paths. It proposes only cross-session patterns: the same failure in three or more sessions, a step sequence several sessions converged on for one kind of task, and a correction the user made more than once. Each candidate names the sessions it rests on and carries a verdict label from "Verdict-labelled lessons"; a single-session pattern is `confounded`. The pass never edits a session file or an existing block. It writes a staged set of proposals that enter memory only through `propose_update`, and `auto_repair` does not apply to it. Ideas only; no outside code adopted.

### Measurement

Over 30 nightly runs: candidates proposed, candidates accepted, and accepted candidates that per-session capture had already produced.

### Acceptance gate

- Positive control: a fixture of five sessions with the same failure in three of them proposes exactly one pattern, naming those three sessions.
- Mutation controls: lowering the session threshold to one turns the 'single-session fact is not proposed' test red. A pass that writes a block directly is refused, and its test goes red.
- The workspace hash is unchanged after the pass until `approve_apply`.

### Falsification

Dropped if, over 30 days of nightly runs, it produces no accepted proposal that per-session capture had not already produced.

### Status

Proposed. Nothing built. Depends on "Transcript capture beyond one agent CLI". An architecture audit verdict is required before implementation.

---

## Capture from the agent's own report, checkable verification, and a brief that tires (2026-10-24, Proposed)

### Deliverable

0. **Prerequisite, its own fix, lands first:** auto-capture must not reuse ids on a Postgres-backed store. Today it takes its dedup set and next `SIG-` number from `intelligence/SIGNALS.md`, which a Postgres store never writes. Measured since 2026-09-06: 1,834 writes for 40 signals, and on two days a different signal overwrote an earlier one under the same id. The fix allocates ids and dedups from the active store.
1. The session-end hook reads labelled fields from the agent's final report: a status; done, concerns, deviations, findings; and `Verification:`, `Decision:`, `Commit:`. It parses them deterministically, with no model call, and proposes one signal per non-empty field through `propose_update`. A markdown-bold label still ends the previous field. Chatter produces nothing.
2. A captured fix counts as verified only if its verification names something re-runnable: a command, a test id or a commit. This sets the existing provenance class and adds no new trust level.
3. Brief fatigue: a block served in many briefs and never cited gets a penalty at brief-build time. The penalty is computed from the served-set ledger (RA.1), never stored as a score, and capped below the verified-block bonus.
4. The brief drops a block that names another known project (from the project profiles) and never the current one.
Ideas only; no outside code adopted.

### Measurement

30 days on our own sessions against the current brief: the acceptance rate of item-1 proposals, the verified share of accepted fixes, and the share of served blocks later cited.

### Acceptance gate

- Prerequisite: two capture runs on a Postgres-backed fixture issue distinct ids. Mutation control: reading the counter from the file again turns the test red.
- Item 1: a report with four labelled fields yields four proposals (positive control). A report where `**Verification:**` follows `Concerns:` yields two separate fields; a parser that ignores bold labels turns this red. A chatter-only report yields none.
- Item 2: 'tested, works' stays unverified, while a named test id is verified.
- Item 3: a never-cited block served in 20 briefs ranks below an identical fresh block. A verified block at maximum fatigue still outranks an unverified one; removing the cap turns that test red. The store hash is unchanged after brief build.
- Item 4: a block naming only another project is dropped, and one naming both projects is kept.

### Falsification

Item 1 is dropped if fewer than half of its proposals are accepted. Item 2 is dropped if the verified share of accepted fixes does not rise. Items 3 and 4 are dropped if the share of served blocks later cited does not rise.

### Status

Proposed. Nothing built. The prerequisite lands first. Item 1 also needs the session-end hook installed where agent sessions run. An architecture audit verdict is required before implementation.

---

## Byte-level distillation research track (2026-10-23, Proposed)

### Deliverable

A research comparison of a token-based and a raw-byte student model on `mind-mem:4b`'s jobs: tool selection, schema-valid calls, governed recall, abstention and privacy compliance. A token teacher supplies byte-level supervision, through approximate marginalisation over token boundaries and an exact end-of-token probability. Training data is first regenerated against the live MCP tool definitions. Retrieval (BM25F and vector), governed writes, public APIs and determinism contracts are unchanged, and everything sits behind a feature flag. Raw bytes are not byte-level BPE. Based on recent research (verify claims, revision and artifact rights before reproduction). No outside code adopted, and published scaling estimates are not our results.

### Measurement

With matched data, compute and capability for both students: tool-selection accuracy, schema-valid rate, governed-recall accuracy, hallucination rate, bits per byte, p50/p95 latency per output character, peak memory, serving cost, and run-to-run reproducibility.

### Acceptance gate

- Positive control: byte-prefix probabilities from the full teacher vocabulary match an exhaustive small-vocabulary oracle, including end-of-token mass, multibyte UTF-8, shared prefixes and token endings.
- Mutation control: truncating the teacher vocabulary to top-k turns the exactness test red. A top-k result is never labelled exact.
- The byte student is adopted only if it beats the token student on the held-out split without lowering any other gate.

### Falsification

Dropped if the byte student does not beat the matched token student on tool selection and schema validity at equal or lower serving cost.

### Status

Proposed. Nothing built. Deferred until the in-flight `mind-mem:4b` retrain ships and passes its acceptance rule. An architecture audit verdict is required before implementation.

---

## Adaptive speculative decoding (2026-10-23, Proposed)

### Deliverable

Opt-in decode acceleration for the generative calls only (compression, relation extraction, graph ingest, chat). It is feature-flagged with plain decoding as the fallback, and retrieval, MCP, governance and tool validity are unchanged. Order: (1) context-lookup (n-gram) drafting for copy-heavy calls, which needs no draft model and no model change, through the `vllm` and `openai-compatible` extractor backends and a lookup-capable server for the local compressor backend; (2) a single drafter that adapts to batch size and hardware; (3) multi-token-prediction heads as a training-time option for a future model build, measured against lookup on the same gate. Prior reports (not reproduced) say lookup drafting is strongest when the output quotes the input and weak in chat, and that most speculative requests did not reproduce plain greedy output byte for byte; hence the preimage gate below. Implementation of (2) is independent and follows a licence and patent review: no outside source, tests, weights or assets are copied. Byte-model distillation is a separate experiment.

### Measurement

Against plain decoding and current speculative decoding, with matched model, hardware, workload and sampling, at concurrency 1, 8, 32 and 64 where supported: accepted tokens per verification, target-call cost, drafter overhead, throughput, time to first token, p50/p95 latency, peak memory and cost per token. Copy-heavy calls and chat are reported separately.

### Acceptance gate

- Compressor output (temperature 0, fixed seed) is an evidence-chain preimage, so it must be byte-identical with drafting on and off, per backend, on a fixed corpus. Drafting stays off on every path whose output is hashed until this passes for that backend.
- Positive control: the plain-decoding run reproduces its own committed digest.
- Mutation control: a drafter patched to accept one rejected token turns the byte-identity test red.
- Extraction (temperature 0.1) passes an output-distribution check under temperature, top-k and top-p, including boundary cases.
- A drafter slower than no drafting on either call class stays off for that class.

### Falsification

Dropped for a call class if no drafter beats plain decoding on that class at concurrency 1 and 8 while passing the gates above.

### Status

Proposed. Nothing built. An independent architecture audit verdict is required before any build.

---

## Governed engineering decision memory (2026-10-23, Proposed)

### Deliverable

Decision memory for engineering work: a requirement block, the decisions taken under it, and typed links from each decision to the code symbols, commit, independently executed test evidence and release decision that carry it out. Links are evidence objects, so a missing link is visible. Contradiction and staleness detection apply to decisions as to any block: a decision whose linked test was deleted, or whose symbol moved, is flagged stale. Writes go through `propose_update`. Nothing rewrites a policy or a decision automatically, and the implementer of a change cannot approve its own decision record. Ideas from recent engineering-delivery practice only; no outside code or assets.

### Measurement

On held-out changes from our own history: trace precision and recall (requirement -> commit -> test), the share of decisions flagged stale that were in fact stale, and missing-evidence rejections.

### Acceptance gate

- Positive control: a fixture requirement with one decision, one commit and one passing test resolves the full chain and is reported complete.
- Mutation controls: deleting the test evidence makes the chain report 'missing evidence' and blocks a release-decision proposal. A decision approved by its own implementer is refused. Renaming the linked symbol flags the decision stale.

### Falsification

Dropped if trace recall on held-out changes is no better than a plain search over commit messages.

### Status

Proposed. Nothing built. An architecture audit verdict is required before implementation.

---

## Security evidence a reader can re-check: a repo scorecard and a published agent-security audit (2026-10-24, Proposed)

### Deliverable

Rule: a security badge links to a result for this repository, or it is not added.
1. Public supply-chain scorecard: the OpenSSF Scorecard workflow runs on push to `main` and weekly, publishes results to the public Scorecard API, and uploads SARIF to code scanning. Actions are pinned by commit SHA, and the job gets only `security-events: write` and `id-token: write`. The README badge is added only after the first published run, and it links to the per-check result. Each check below 10 gets either a fix commit or a written reason in `docs/security/`. No check is skipped or worked around.
2. A published agent-security audit: an open-source (MIT) multi-phase security-audit skill for coding agents, run in full-audit mode against a fixed `main` commit, with output outside the repository. Scope: the MCP tool surface; the governance gate; recall paths that hand stored text back to a model (indirect prompt injection through memory); tool arguments that reach paths, SQL or subprocesses; the encrypted backend's key handling; release and supply chain; resource exhaustion. Publish `docs/security/audits/<date>/` (the report, the full `findings.json` including rejected candidates, the audited commit and the exact invocation) only after every confirmed finding's fix has shipped.

### Measurement

Scorecard: the per-check score and the number of checks below 10 that have a fix or a written reason. Audit: candidates, confirmed, needs_validation and rejected, plus the confirmed findings that CodeQL, pip-audit or the red-team workflow already knew.

### Acceptance gate

- Positive control: the Scorecard API returns a result for `star-ga/mind-mem` (it returned 404 on 2026-10-24), and the badge URL resolves to it.
- Mutation control: a CI link check goes red if the badge points at another repository's result.
- Every confirmed finding has a fix commit and a regression test that fails on the parent commit and passes on the fix.
- The published `findings.json` passes the skill's schema and validators. Mutation control: a record with no terminal verdict fails validation.

### Falsification

If the audit finds nothing that CodeQL, pip-audit and the red-team workflow had not already found, it stays a one-off and is not added to release gating.

### Status

Proposed. Nothing built. An architecture audit verdict is required before implementation.

## A learned evidence harness for `mind-mem:4b`: revise the program, not the weights (2026-10-27, Proposed)

### Deliverable

A proposer that revises the opt-in computed-evidence harness of `chat_with_memory` while the served `mind-mem:4b` stays frozen. The harness is `src/mind_mem/answer_facts.py`, on `main` since the 5.0.4 integration merge of 2026-10-27.
- Phase 1, a prompted proposer with no training: each round it gets the current harness and its execution report on the development split, and returns one revision. At most 5 rounds. A revision is kept only if the development main gate improves and no other development suite drops. The final harness is chosen on a fresh development slice that produced no reward.
- Phase 2, a trained proposer: supervised on the recorded revisions, then reinforcement learning rewarded by the development score. It is kept as a separate small model or adapter and never merged into the served weights.
- Phase 3: treat the tools added since the published 4B was trained as unseen families. Test whether a harness revision that supplies the current MCP contract inventory (`train/source-corpus.md`) recovers dispatch without a retrain.
Every kept revision is a content-addressed proposal. It needs human approval, its digest is recorded in each answer's receipt, and it can be rolled back to the previous harness. Based on recent research (verify claims, revision and artifact rights before reproduction). No code was released or adopted.

### Measurement

Per round: the development main gate and every other development suite. At acceptance only: the frozen held-out split as an aggregate, reported three ways (full, dev, held-out) on the official answer key.

### Acceptance gate

- Phase 1: the proposed harness beats the hand-tuned harness on the development main gate and loses nothing on any other development suite or gate. Positive control: a deliberately broken revision scored in the same run scores lower, or the run is void.
- Fairness: the proposer and its reward see only the development split. The held-out split and the sealed sets are never a reward and never a per-revision selection signal. They are scored once, on the final harness, at acceptance, under the unchanged 4B acceptance rule. If the final harness lowers the held-out aggregate or any other gate relative to the hand-tuned harness, it is rejected as a whole and the hand-tuned harness stays.
- Every revision passes the benchmark-name, id and speaker-name grep and carries a unit test on non-benchmark data. Mutation control: a revision containing a benchmark speaker name is rejected before it runs.
- Purity: a static check rejects any revision that adds a clock read, I/O or logging. Mutation control: a revision that calls the clock is rejected.
- Phase 2: at a matched proposal budget, the trained proposer beats the prompted one on question classes held out from its training, and the untrained copy of the same base scores lower.

### Falsification

Dropped if phase 1 cannot beat the hand-tuned harness within 5 rounds, or if the final harness's development gains do not appear on the held-out split at acceptance. Phase 3 is dropped if the frozen 4B does not recover dispatch on the newer tools.

### Status

Proposed. Nothing built. Does not block or change the in-flight 4B retrain. An architecture audit verdict is required before implementation.

## A plan-ready trust label on every recall hit (2026-10-27, Proposed)

### Deliverable

One field on every recall hit: `trust`, one of `verified`, `unverified`, `stale` or `missing`.
- `verified`: approved through `approve_apply`, with no staleness flag from `lineage_staleness.py` or `world_staleness.py`.
- `stale`: either module's stored flag is set.
- `missing`: a cited block id that no longer resolves.
- `unverified`: everything else.
The validity score (`validity_gate.py`) and maturity (`block_maturity.py`) stay visible beside the label and never upgrade it. The label is a pure function of stored state: status, approval history, and the staleness flags as the staleness modules last recorded them. It uses no clock beyond stored timestamps, no I/O and no model call, so replayable memory still holds. Consumer: any agent planner that refuses an irreversible step (a push, a deploy, a sent message) unless every block it rests on is `verified`. Behind a flag, off by default.

### Measurement

On our own workspace: the share of hits per label, and the planner refusals that a reviewer confirms were correct.

### Acceptance gate

- A table test covers every combination of input signals, including a high validity score that must not yield `verified`.
- A block whose cited file is deleted is `verified` before and `stale` after the next world-staleness scan, with no I/O on the recall path itself.
- Mutation controls: dropping the world-staleness input turns the deleted-file row red, and letting the validity score upgrade the label turns the high-score row red.
- With the flag off, recall output is byte-identical to today's on a fixed workspace.

### Falsification

Dropped if, on our own sessions, refusals based on the label are not confirmed correct more often than refusals based on `status` alone.

### Status

Proposed. Nothing built. An architecture audit verdict is required before implementation.

## Write-time memory for agents that write MIND: verified examples and compile-error fixes (2026-10-28, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Ideas only, no code or dependency adopted.

### Why

An agent writing MIND starts from almost no training signal, and many first-attempt failures
are compile errors (a missing import, a wrong signature, a wrong type). Memory can close part
of that gap without retraining: a store of programs that compiled and passed their tests, and
of the diagnostic a past attempt hit together with the edit that cleared it, lets the agent
meet the fix before its first compile. A grep of `src/` and `docs/` finds no store of compiler
verdicts and no recall path keyed on a compile error, so this is not built.

### 1. Store only compiler-verified material

- A MIND example enters the store only when the exact file compiles with the pinned `mindc`
  and its tests pass. The entry records the compiler version, the source hash and the test result.
- A compile-error lesson is stored only as a triple: the diagnostic code and message, the minimal
  edit that made the same file compile, and a re-check that the edited file compiles. A lesson
  whose edit does not compile is refused, not stored as a note.
- Writes go through `propose_update` like every other block. Each lesson carries one verdict
  label from the verdict-labelled lessons entry above (helped, hurt, no observed effect, confounded).

### 2. Recall at write time

- Before an agent's first compile of a MIND file, recall returns up to k matching examples and
  error-to-fix lessons, matched on the modules the file imports and the diagnostic codes seen
  for similar tasks.
- Each returned item shows its compile record, so the agent can tell a verified example from
  an unverified note.

### 3. Measured effect on first-compile success

Done when all of the following hold:

- On a held-out set of at least 100 MIND tasks that the store has never seen (the leak scan of
  the verdict-labelled lessons entry runs before each run), the first-compile pass rate with
  recall is higher than without it. Same model, same prompts, same seeds, paired by task.
- The gain is larger than seed spread across at least three seeds.
- A distractor control (the same number of unverified snippets injected in the same slots)
  does not reproduce the gain.
- The compile-error rate per task is reported alongside pass rate, so a gain cannot hide a rise
  in one error class.

### Falsification condition

Dropped if the paired gain does not exceed seed spread, or if the distractor control matches it.

### Status

Proposed. Nothing built. Needs an architecture audit before implementation. Depends on the
compiler's machine-readable diagnostics, to be confirmed against the pinned compiler version.

## Independently reproduced release artifacts (2026-10-28, Proposed)

### Deliverable

Release artifacts are already signed: the wheel and sdist carry Sigstore keyless signatures, PyPI uploads carry PEP 740 attestations, and a CycloneDX SBOM is bound to the wheel (`.github/workflows/release.yml`, `docs/supply-chain-security.md`). A signature shows who built the bytes, not that the bytes come from the tagged source. This item adds that check. It does not reopen the "SLSA build provenance level 3" decision under "Deliberately not pursued": it needs no isolated hosted builder, only a deterministic build and a second rebuilder.
1. Pin the build: set `SOURCE_DATE_EPOCH` from the tag's commit time, keep the build backend version fixed by the existing `build-system` floor, write archive members in sorted order and strip build-host paths. Document the single command that builds the wheel and sdist from a tag.
2. Rebuild on a second runner: a release job rebuilds each tag from source on an independent runner and compares the SHA-256 of the wheel and sdist with the published files.
3. Gate the publish: the PyPI publish job waits for the rebuild job. A mismatch stops the publish and names the differing members.
4. Publish a reproduction record under `docs/` for each release: both hashes, both builders' toolchain versions and the build command.
Based on recent research (verify claims, revision and artifact rights before reproduction). No code or dependency adopted.

### Measurement

Per release: the archive members that match and that differ between the two builders, with each builder's toolchain versions.

### Acceptance gate

- Positive control: for the next two tagged releases, the second builder produces a byte-identical wheel and sdist.
- Mutation control: deliberately altering one build input (an extra file or a changed timestamp) turns the rebuild gate red.
- The publish job cannot run without a passing rebuild. A CI check over the release workflow fails if that dependency is removed.

### Falsification

If bit-identity is not reached within two release cycles after step 1, the reproduction record lists every differing member, and each gets its own fix item while the rebuild gate stays in place. The item is dropped only if a member cannot be made deterministic with the pinned toolchain. That member is then named in the record and in the release notes.

### Status

Proposed. Nothing built. An architecture audit verdict on the release workflow's gate ordering is required before implementation.

## Secret detectors for token shapes the registry misses, and a redact-rescan-drop write rule (2026-10-28, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Ideas only, no code or dependency adopted.

### Why

Agent transcripts and tool output are ingested into durable, recallable memory, and the
package ships publicly. The eight built-in detectors in `src/mind_mem/compliance/detectors.py`
cover AWS keys, `gh[pousr]_` tokens, Slack, Google API keys, `sk-`/`pypi-` prefixes, PEM
private-key blocks and credit cards. They do not cover JWTs, `Authorization: Bearer` values,
credentialed URLs or `github_pat_` tokens. The hook privacy filter (`_SECRET_PATTERNS` in
`src/mind_mem/hook_installer.py`) misses the same shapes and applies its substitutions once,
with no re-scan. The DSN redactor (`operator_text.redact_dsn`) covers the text shown to an operator
and the log of the connection pool only, not the write path.

### What to build

1. Add detectors to the compliance registry, one `RegexDetector` subclass each: JWTs (three
   base64url segments, first segment beginning `eyJ`); the credential value of an
   `Authorization: Bearer` header (the token, not the word); credentialed URLs of the form
   `scheme://user:pass@host` for postgres, postgresql, mysql, mongodb, mongodb+srv and redis;
   and `github_pat_` tokens.
2. Redact, re-scan, drop. After redaction the text is scanned again with the same detector set.
   A record that still matches is dropped, not stored, and the drop is counted on the existing
   metrics surface. No record is stored in a partly redacted state.
3. Route the hook privacy filter through the same registry and the same re-scan, so the two
   pattern sets agree. This is the upgrade path already noted in `detectors.py`.

### Done criterion

- One positive fixture per new detector is redacted; the test asserts the secret string is
  absent from the output.
- Negative controls are left unchanged: a 40-hex git SHA, a file path, a credential-free
  `https://` URL, and the word "Bearer" in prose with no token.
- A fixture whose redaction still leaves a match (one crafted so a replacement re-creates a
  match) is dropped, and the drop counter increments. This case has its own test.
- Removing any one new detector turns its positive test red. Checked by mutation, once per
  detector.
- The full mind-mem test suite stays green.
- Ingest of secret-free input is byte-identical to today's output. A fixed corpus is hashed
  before and after the change.

### Falsification condition

Dropped if any new detector fires on a negative control in the corpus, or if the byte-identity
check on secret-free input fails.

### Status

Proposed. Nothing built. Needs an architecture audit before implementation: the hook filter and
the compliance registry are separate pattern sets today, and reconciling them changes hook output
bytes, so the byte-identity criterion has to be checked on both paths.

## Non-destructive consolidation validator for merged blocks (2026-10-28, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction).
> Ideas only, no code or dependency adopted.

### Deliverable

The destructive merge is deferred (the `# deferred:` marker in
`src/mind_mem/consolidation_maturity_gate.py`). A weaker merge path is already live:
`src/mind_mem/recompaction.py` proposes a rewrite with `supersedes=source_ids` and checks only a
retention floor (25% of the largest source). It checks no rationale and no citation. A validator
in front of every merged-block proposal closes that gap before the destructive step lands.

A pure function `validate_merge(proposal, sources, workspace)` that accepts a merged block only
when all of the following hold:

1. It has a rationale of at least eight non-whitespace characters, the same floor the RA.4
   proposal rule uses.
2. It cites at least one source block, and no citation points to a block that does not exist in
   the workspace. One dangling citation rejects the merge.
3. Its length is strictly less than the combined length of its cited sources.
4. Every source it cites is still in place after the proposal. The validator does not remove or
   rewrite a source.

An accepted merge is emitted only as a `propose_update` proposal. Only `approve_apply` writes it.
The validator sits behind a feature flag in `src/mind_mem/v4/flag_registry.py`, off by default.

### Measurement

On the merge proposals produced by recompaction and `plan_consolidation` over a fixed workspace: proposals accepted and rejected per reason, and accepted merges later rolled back.

### Acceptance gate

- Positive control: the accepted case passes, and a table test with one case per rejection reason: no rationale, no citation, citation to a deleted block, not shorter than the combined sources, and a source removed by the proposal. It also has one accepted case, so the rejections are shown not to be vacuous.
- An accepted merge changes no block until `approve_apply`. A test asserts the workspace hash is unchanged after `propose_update`.
- With the flag off, `plan_consolidation` and `dream_cycle` output is byte-identical to today's, hashed over a fixed workspace.
- Mutation control: disabling any one of the four checks turns its table case red. Checked by mutation.

### Falsification

Dropped if the validator accepts any case the table marks as rejected, or if flag-off output differs from today's.

### Status

Proposed. Nothing built. Open question for the audit: `recompaction.py` already passes `supersedes=source_ids`, while this item requires sources to stay in place. The audit decides whether recompaction's supersession is routed through this validator or is a separate, later step; until then the validator gates only new merge proposals. An architecture audit verdict is required before implementation.

## Custody of compacted agent context (2026-10-28, Proposed, P1)

### Deliverable

The storage half of reversible context compaction, for agent sessions that have no vault of their own. A session that restores from its own vault does not use this store, so no span is held twice. A **fold** is one compaction event; a **generation** is its record. The item adds no proxy and no compaction path of its own. Tool outputs keep their Group J custody (`mind_mem.tool_output`) and appear in a span only by handle; memory blocks stay with Group H recompaction.
- Originals: the exact bytes of each replaced span are kept under a per-tenant keyed hash over the content hash. They are scoped to tenant, lane and session, written by one writer per session, and never rewritten. Dedup never crosses a tenant.
- Each generation records source span ids and hash, summary bytes and hash, the model, prompt version and parameters, the budget decision that triggered it, order, and tenant, lane and session. Replay reads the recorded summary and never regenerates it.
- Restore is a bounded read checked against the caller's current grant, after the same redaction a live tool result gets. A denied restore and a missing span return the same error. Each restore is logged with its grant and whether its output reached a model.
- A generation never supersedes a canonical block. Promoting a summary into a block goes through propose -> review -> `approve_apply`.
- Deleting or redacting a span tombstones every generation derived from it, by the rule block erases already follow: the same `derived_from` relation, the same closure walk (`mind_mem.derivation_closure`) and the same admission check. Restore, search and indexes never serve a tombstoned span.

### Measurement

Task quality and cost on long sessions with and without restore, restore latency, and bytes stored per session.

### Acceptance gate

- Positive control: an exact-byte restore of a span whose hash equals the recorded span hash.
- Partial failure, interrupted and restarted sessions, and concurrent writers lose no span.
- A hash probe from another tenant learns nothing. Mutation control: replacing the keyed hash with a plain content hash turns that test red.
- A restore under a revoked grant fails with the same error as a missing span. Mutation control: checking the write-time grant instead turns that test red.
- Instructions planted in a summary are not executed on restore.
- No index serves a deleted or redacted span. Mutation control: removing the tombstone check turns that test red.
- Replay of recorded summaries is byte-identical.

### Falsification

Dropped, keeping the existing stores, if there is no measured task-quality or cost gain over today's stores, or if any test above cannot be held.

### Status

Proposed. Nothing built. An architecture audit verdict is required before implementation.

## Research continuity for long-running scientific computation (2026-10-26, Proposed)

### Deliverable

Memory for multi-session research work:
- derivation-graph edges between result blocks (`derived-from`, `refutes`, `checkpoint-of`);
- a failed-hypothesis record (hypothesis, test, evidence, verdict) that recall surfaces before the same hypothesis is retried;
- checkpoint indices with exact source, compiler and dependency identities;
- provenance deduplication;
- replay of a derivation from its recorded inputs.
Results enter through the governed path (see "Offline research receipts"). A result is marked verified only by an independent verifier, never by agent consensus.

### Measurement

On small published symbolic tasks frozen before implementation: retries of a recorded failed hypothesis with and without recall, the replay success rate, and time, memory and cost recorded per derivation.

### Acceptance gate

- Positive control: recall returns a recorded failed hypothesis when a new session proposes the same hypothesis.
- Mutation controls: a false-result mutant marked verified without an independent check is refused. Changing one recorded dependency identity makes replay report a mismatch.
- An interrupted and restarted derivation replays to the same result hash.
- A derivation that exceeds its declared resource budget stops and is recorded as such.
- Baselines are reproducible, and no unmeasured state-of-the-art claim is made.

### Falsification

Dropped if recall of failed hypotheses does not reduce repeated attempts on the frozen task set.

### Status

Proposed. Nothing built. Existing release blockers and compiler pins are unaffected. An architecture audit verdict is required before implementation.

## A plain-retrieval baseline beside every memory number, and a rule that gates defaults on it (2026-10-28, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
A plain retrieval pipeline over the raw history (dense retrieval, a reranker, no
extraction, summarising, graph building or rewriting) is a strong baseline for agentic memory systems on
long-conversation benchmarks, mainly because it puts the needed evidence in front of the reader more often.
Our published numbers have no such control. Live state, checked 2026-10-28 on origin/main `cb8675a3`: the
LoCoMo number (1986 questions, external answerer and judge, Acc>=50) and the LongMemEval-S table (470 eligible
questions, BM25F with the vector leg off, `recall_any@5`, `recall_all@5`, MRR) report mind-mem against other
memory systems and against a BM25 baseline, and nowhere against dense retrieval plus a reranker over the
unprocessed text. A reader cannot tell what our extraction, tiers and fusion add over that control. This entry
adds the control and a rule that uses it. It does not change any published number.

### Deliverable

A Python harness under `benchmarks/` in this release. The selection step is ported to `.mind` under the Pure-MIND Core Port once a MIND program can read a file under `mindc test` and `mindc run`, `mindc test` runs on the native backend and the standard library has a deterministic stable sort (three tracked compiler capabilities), with byte-identical output on x86-64 and ARM64.

1. **The baseline, fixed before any run.** Serialize each conversation with its timestamps, split it into
   256-token windows with a 32-token overlap, embed the windows with one pinned embedding model, take the 128
   windows nearest the question by cosine similarity, rerank them with one pinned cross-encoder and keep the
   top 15. The answerer sees the question and those windows only. Every parameter lives in one config file whose
   hash goes into the result row. Windowing, nearest-neighbour selection with a total tie-break order (score
   descending, window index ascending), reranked ordering and the top-k cut use integer arithmetic only, reusing the existing fusion and cross-encoder modules where they fit. Embedding and reranker scores
   are input artifacts pinned by hash, so the selection step is byte-identical on every substrate.
2. **Scored on exactly what we report, under the fairness rules.** LoCoMo: all 1,986 questions with category 5 reported separately, and the same answerer, judge and repetitions as the canonical number. LongMemEval-S: the same 470 eligible questions, `recall_any@5`, `recall_all@5` and MRR, plus answer accuracy wherever we report it. Every number is given three ways (full set, dev, held-out per the frozen split), with the official answer key as the headline and any corrected-key number beside it. No benchmark label of any kind reaches either system at runtime. The baseline uses the same context-token budget as the system it sits beside; a baseline given a larger budget does not count.
3. **Published next to every memory number.** Each table in `README.md`, `docs/benchmarks.md` and each scorecard
   that lists a mind-mem result carries a Raw-RAG row from the same run, with its config hash. Latency and tokens
   per question are reported next to accuracy.
4. **Coverage and utilization reported apart.** Coverage is the share of questions whose gold evidence is inside
   the context the answerer received (a deterministic check against the evidence ids the benchmarks ship).
   Utilization is accuracy among those covered questions. Two oracle rows sit beside them: gold evidence only,
   and the full history where it fits. These separate "did not find it" from "found it, answered wrong".
5. **Default-gate rule.** No new memory layer, model or retrieval mode becomes a default unless it beats the
    baseline on the held-out split, on the same questions, answerer, judge and budget as the run that justifies the default.
   - Decision rule: paired per question. Count questions the candidate answers correctly and the baseline does
     not (b) and the reverse (c). The candidate beats the baseline only if the one-sided exact binomial
     probability of at least b successes among b + c discordant pairs at p = 1/2 is below 0.05, computed in
     integer arithmetic. Ties and discordant counts are published. No post-hoc subset, and no second
     attempt on the same questions after a loss.
   - A change that cannot alter what is retrieved (the governed write path, audit chain, rollback, trust
     labels) is judged on non-regression instead: the candidate must not lose to the baseline's paired result by
     a margin declared before the run. Governance properties are not scored by these benchmarks.
   - Failing the rule leaves the feature available and off by default, with the measurement recorded.

### Measurement

Per benchmark and configuration: accuracy, `recall_any@5`, `recall_all@5`, MRR, coverage and utilization, and latency and tokens per question, each reported three ways (full, dev, held-out).

### Acceptance gate

- Unit tests cover window boundaries (first, last, shorter-than-window input, overlap), tie-break order,
  top-k selection and a fixed fixture whose selected window ids match a committed golden table.
- The selection step gives byte-identical output on x86 and ARM for the fixture.
- Mutation controls, each of which must turn a test red: remove the reranker; set the overlap to zero; swap
  the tie-break to window index descending; swap b and c in the decision rule.
- Positive control for the gate: a candidate that is the baseline with its context cut to a third must fail the
  rule on a fixture; the baseline compared with itself must report no win.
- A test in `tests/` over the benchmark tables fails when a table lists a mind-mem result with no Raw-RAG row from
  the same run.

### Falsification

If the baseline beats the current default on the full LoCoMo set or the LongMemEval-S eligible set, the result is published as measured beside our number. A retrieval fix item is opened against the coverage or utilization gap the measurement names, and the default changes only through the rule above. The claim is not edited down; the code is raised until the default beats the baseline on the held-out split.

### Status

Proposed. Nothing built. Extends the standing LoCoMo and LongMemEval evals and the continuous benchmark regression item. The Python harness lands first. The `.mind` port of the selection step is ordered after the three compiler capabilities above. An architecture audit verdict is required before implementation.

## Stage-by-stage trace parity for the pure-MIND port (2026-10-28, Proposed)

### Deliverable

`recall --trace` on the reference (Python) path and on the MIND path writes one hash per recall stage of that stage's ordered output (query normalisation, candidate retrieval, score fusion, rerank, admission filter) for a fixed query set. `trace-diff` compares two trace files and prints the first stage that differs and its first differing item. A CI job runs the set on x86-64 and ARM64 and fails on the first difference. The admission filter is a traced stage, so a MIND stage that leaks an item the reference withholds is the reported difference.

### Measurement

Per port increment and architecture: stages compared, the first differing stage, and the number of queries compared.

### Acceptance gate

- Positive control: an unperturbed port produces an empty diff, and the final result lists match.
- Mutation control: a perturbed fusion weight in the MIND path is reported as a fusion-stage difference and nothing earlier, and the final result list also differs.
- Mutation control: removing the admission call from the MIND path is reported at the admission stage.
- A run in which either path crashed, or that compared zero queries, reports 'unverified', never an empty diff.

### Falsification

Dropped if per-stage hashes cannot be made deterministic on the reference path itself across x86-64 and ARM64.

### Status

Proposed. Nothing built. The Python half can land first. The MIND half is ordered after the compiler can read a file from a MIND program under `mindc test` and `mindc run` and can run tests on the native backend (two tracked compiler capabilities). An independent architecture audit verdict is required before implementation.

## Session lineage: forks, cuts and deleted parents as governed records, and scoped search over captured sessions (2026-10-28, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Agent sessions can be forked at any message, forked into a new worktree, continued
as a new session or cut short, and past sessions can then be searched locally. Ideas only; no code adopted.
Already owned and not repeated here: the event shape
and per-client readers ("Transcript capture beyond one agent CLI"), the cross-client search index
(owned outside this repository) and lifecycle deaths in the evidence chain (RA.3). This item adds the lineage between
sessions and the rules every search over them must obey. The worktree side of a fork is owned outside this repository.

Deliverables land in this release as Python modules, deterministic and byte-identical on x86-64 and ARM64. The `.mind` port follows under the Pure-MIND Core Port with stage-trace parity.

### 1. Lineage edges between sessions

- Four fork kinds: `fork_at` (the conversation is copied through message N), `fork_to_worktree` (the
  same, anchored at the last commit the agent had made by message N), `continue_as_new` and `cut_at`.
- Each fork writes one edge: child session id, parent session id, kind, fork point (the message index
  and the hash of the parent's event prefix through that message) and, for a worktree fork, the anchor
  commit sha.
- Edges are evidence objects, hash-anchored like blocks. A child's edge verifies against its parent's
  prefix hash, so a parent rewritten after the fork is detected.
- Proposals staged in the parent before the fork stay owned by the parent. The child can read them but
  cannot apply them, so a proposal is never applied twice through two branches.

### 2. A deleted parent leaves a tombstone, not a hole

- Deleting a session uses the RA.3 lifecycle verbs. `ARCHIVE` comes first and is reversible. `FORGET`
  removes the content and keeps a tombstone: the session id, the prefix hashes its children cite, and
  the deletion record.
- A child of a forgotten parent still verifies its edge and is shown as forked from a deleted session.
  Content is never restored from a tombstone.
- Retention by age stages `ARCHIVE` proposals through `propose_update`. Nothing is forgotten outside the
  governed path.

### 3. Search scope and semantics

- The default scope is session titles, user messages and assistant replies. Tool calls, tool results
  and model reasoning are left out unless the caller names that scope, and they pass the pre-write
  redaction like every other captured text.
- A query is case-folded words, all required, with quoted phrases. There are no regular expressions or
  wildcards, so a query cannot be expensive or ambiguous.
- Filters: file touched, date range, model, and relationship in the fork tree (ancestors, descendants
  or siblings of a given session).
- Every hit passes the shared admission filter (`admit_corpus`), so quarantined, pending and tombstoned
  content cannot be returned.
- Results are ordered newest first, then by session id, then by event index. Any index may produce the
  candidates, but one deterministic matcher is the final filter and order, so the same store and query give the
  same bytes on every machine.

### Deliverable

`src/mind_mem/session_lineage.py` (edges, prefix hashes, tombstone verification) and `src/mind_mem/session_search.py` (query parser, scope split, filters, admission, order), with tests and a CI job that runs the fixture on x86-64 and ARM64. The `.mind` modules (`session_lineage.mind`, `session_search.mind`) follow after two tracked compiler capabilities (a MIND program reads a file, and `mindc test --backend native`), and must match the Python trace stage by stage.

### Measurement

A fixed set of 30 questions of the form "which session decided X, and what did it fork from", answered
from the store. Report the hits at rank 1 and the share that needed a lineage filter.

### Acceptance gate

- On a fixture of five sessions (a fork at message 12, a worktree fork, one parent forgotten), every
  edge verifies. The child of the forgotten parent shows as forked from a deleted session. Rewriting one
  parent message after the fork fails verification.
- A quoted phrase returns only sessions containing it. A word that appears only in a tool result is not
  found under the default scope and is found under the tool scope (positive control).
- A quarantined session's text is never returned, while an admin listing shows that it exists (positive
  control). Removing the admission call turns that test red, and removing the scope split turns the
  tool-result test red (mutation controls).
- Result bytes are identical on x86-64 and ARM64. A run in which either leg crashed reports
  "unverified", never a pass.
- Interoperability cases (2026-12-12, from the intake "Session and execution interoperability qualification"): an interrupted write leaves the whole edge or no edge; a duplicate capture event is stored once; an acknowledgement is a record, and a replay of it returns the recorded result; a revoked grant hides the session at the next read; stale context is reported as stale. A shared session with turns from an admitted and a denied namespace returns no denied turn to the denied caller (negative control) and every admitted turn to the admitted caller (positive control). An agent's own report of an outcome stays apart from admitted evidence. No second memory engine, no new policy authority and no unrestricted transcript export.

### Falsification

Dropped if the 30-question set is answered no better than plain recall over blocks.

### Status

Proposed. Nothing built. Depends on "Transcript capture beyond one agent CLI" for the event store. The `.mind` port is ordered after two tracked compiler capabilities (a MIND program reads a file, and `mindc test` on the native backend). An architecture audit verdict is required before implementation.

## Offline retrieval-weight calibration (2026-10-31, Proposed)

### Deliverable

An optional, offline procedure that chooses retrieval weights from a private holdout corpus of privacy-safe, non-benchmark queries. It does not change governed memory writes and does not learn from live traffic. Each run writes a parameter receipt: corpus hash, search method, seed and the chosen weights.

### Measurement

Recall, precision and latency by stratum on the frozen calibration holdout. The first measurement uses a grid, random or coordinate search; a smoother solver is measured only against that baseline.

### Acceptance gate

- A grep gate over the calibration corpus finds no benchmark data: no benchmark split, ids, speaker names or phrasing templates. Mutation control: planting one benchmark speaker name turns it red.
- Positive control: on a synthetic corpus with planted optimal weights, the search baseline recovers them within its grid step.
- Benchmarks are measured only after calibration, on their official splits with the official judge, and reported three ways (full, dev, held-out).
- A weight change that lowers the held-out score or any other gate is rejected, even if it raises one benchmark.
- A smooth solver is adopted only if it beats the search baseline on the held-out calibration objective.
- Mutation control: perturbing one weight after a run turns the receipt check red.

### Falsification

Dropped if the calibrated weights do not beat the shipped weights on the held-out calibration objective, or if a weight change that helps one benchmark lowers another gate. The smooth solver alone is dropped if it does not beat the search baseline.

### Status

Proposed. Nothing built. An architecture audit verdict is required before implementation.

## Offline research receipts (2026-10-31, Proposed)

### Deliverable

An opt-in store for reviewed experiment receipts from an offline research service. Each receipt is a block written only through `propose_update` -> review -> `approve_apply`. It carries its source revision and its verdict (verified, speculative, retracted). A retraction links to the receipt it retracts. Speculative scores never enter approved memory. The memory product stays the governed store of record.

### Measurement

A fixed fixture of four receipts: a verified result, a speculative lead, a retraction of an earlier verified result, and a conflicting pair. For each, report whether it is stored, held pending or refused, and whether any approved block changed.

### Acceptance gate

- Positive control: the verified receipt is stored through the approve path, and recall returns it with its source revision.
- The speculative lead stays pending and default recall never returns it. Mutation control: removing the speculative/approved separation turns this test red.
- A retraction writes a new receipt that supersedes the earlier one, and the earlier one stays readable as history. Mutation control: an in-place overwrite turns this test red.
- `propose_update` reports the conflicting pair as a contradiction.
- Perturbing the recorded source revision of an accepted receipt turns the receipt check red.
- Research scores are never written as benchmark results.

### Falsification

Dropped if an external score can change approved memory without the review path, or if the store cannot represent a retraction.

### Status

Proposed. Nothing built. An architecture audit verdict is required before implementation.

## Group W — Recall under a cold model and a misdirected start (2026-11-08, Proposed)

### Problem

When the embedding model is not in memory, recall gets slow, falls back to lexical search, and does not recover by itself. Three surfaces also report less than happened. Measured on 5.0.3 on one local machine. Each code path below was re-read at 5.0.4.

- **W.1 Cold start never finishes.** Loading the model takes about 18 s. One embedding request is allowed 8 s (`embed_timeout_seconds`). The embedding server cancels a load when its caller disconnects, so each recall restarts the load and none completes. Nothing in the package loads the embedding model ahead of a recall.
- **W.2 Last resort costs time it cannot repay.** When the configured provider declines, the fallback chain imports sentence-transformers (7 to 12 s) before it finds that a provider tag cannot be in that library's cache.
- **W.3 The vector leg is attested by absence.** `derive_legs` records the vector leg as run when it was requested, the backend reports available, and no failure marker exists. On 5.0.3 an MCP recall returned hits with no embedding request reaching the server, and its record named the vector leg as run with nothing degraded. The cause of that run is not traced yet. The rule that allowed the record is unchanged at 5.0.4.
- **W.4 Signal hits have no text.** `get_excerpt` does not read the `Excerpt` field, so a signal block shows only its id.
- **W.5 The wrong directory looks like an empty memory.** `mm recall` in a directory with no workspace exits 0, prints `[]`, and creates `.mind-mem` and `.mind-mem-index` there.

### Deliverable

1. A warm-up that loads the configured embedding model once, off the recall path, at MCP server start and as a CLI command.
2. When a recall times out on a cold model, one background request per process holds the load open until it ends, so a later recall finds the model loaded. The recall itself still returns inside its budget.
3. The last resort checks its cache for the model before importing the library, and is skipped when the model is not there.
4. The vector leg counts as run only on a positive signal recorded by the leg itself: the query was embedded, or a named cached embedding was used, and the index was searched. Anything else is degraded. If this changes what an existing record means, the record version goes up and old records stay verifiable.
5. `get_excerpt` reads `Excerpt` after the fields it already reads. The id is used only when a block has no text field.
6. `mm recall` outside a workspace exits nonzero, names the fix, and writes nothing.

### Measurement

An embedding-server stub with a settable load time and a call counter. Report time to the first vector-served recall over ten sequential recalls on a cold model, with the warm-up and hold-open against a raised `embed_timeout_seconds` alone. Report added wall time on the provider-down path before and after item 3. Report the added cost of items 1 to 4 on a recall against a loaded model.

### Acceptance gate

- Positive control: with the model loaded, the stub counts at least one call and `legs_ran` names `vector`.
- With the vector leg short-circuited and no call made, `legs_ran` omits `vector` and `legs_degraded` names it. Mutation control: restoring the absence-of-marker rule turns this test red.
- With a load longer than the budget, the first recall returns lexical hits inside the budget and names `vector` as degraded, the load finishes, and a later recall is vector-served. Mutation control: removing the hold-open turns this test red. Twenty concurrent recalls produce one held request.
- With the vector leg off, the warm-up makes no network call and recall is byte-identical to a build without it.
- Provider down and no cached model: `sentence_transformers` is not imported. Positive control: with the model cached, the last resort still runs.
- A block with only `Excerpt` returns that text, a block with `Statement` still returns `Statement`, and a block with no text field returns its id.
- Outside a workspace the exit code is nonzero and the directory stays empty. Positive control: inside a workspace the same query exits 0 with hits.
- No recall benchmark or retrieval gate drops.

### Falsification

Items 1 and 2 are dropped if raising `embed_timeout_seconds` alone reaches the first vector-served recall as soon, with no worse recall latency on a cold model. Item 4 is changed if the leg cannot record the signal without added cost on a loaded model that the measurement can detect.

### Status

Proposed. Nothing built. An architecture audit verdict is required before implementation.

## Training recipe for the sub-2-bit mind-mem model (2026-11-11, Proposed)

The deferred 2B ternary model needs a training path: today's QLoRA script does
not train ternary or sign-only weights. Based on recent research (verify claims, revision and artifact rights before reproduction).
A recipe for sign-factor low-rank weights (W ~ diag(h) U diag(l) V^T diag(g), U and V in {+1, -1})
fills this gap.

### Plan

- Knowledge distillation from the current full-precision model: KL loss on
  the output distribution plus 10 x MSE loss on the hidden states.
- A straight-through sign: sign() in the forward pass, the derivative of
  tanh(100x) in the backward pass.
- 5 epochs, cosine learning rate, 2% warm-up.
- Initialization: SVD of each layer for the signs and scales, then an
  orthogonal rotation (iterative quantization) before training.
- Inference: the sign-factor matrix-vector path proposed for the inference product
  and the linear-algebra library (integer adds only, bit-identical on every substrate).

### What to watch

- Published quality below 1 bit per weight is weak; the strict 95/95 gate
  will likely refuse sub-1-bit settings. Start at about 1 bit per weight.
- Fair-bench rule: compare against baselines with the same training budget.
- Clean-room implementation from the equations only; check patents before
  any commercial ship.

### Acceptance

- Every mind-mem gate and memory bench at or above the 4B model's scores,
  with no gate regressing (the same bar as every model round).
- That line is the floor. The objective and the release rule stay 100% on every
  applicable benchmark, category and gate. A candidate that equals a 4B result below
  100% has met the floor and not the release rule.

### Calibration-only arm and measurement scope (added 2026-12-11)

- A conversion with calibration data only (no training run; about 0.26 to 2.10 million
  calibration tokens in the published reports; gradient steps for each block and for the
  scales) is one more arm beside the distillation recipe above. Both arms give the same
  sign-factor layout and use the same inference path.
- Scope. The 4B release plan does not change. The 4B is the first measurement subject
  for the uniform 8-bit and 4-bit arms and for the mixed assignment, because its
  reference weights, its rights record and its gates exist. The calibration-only arm does
  not start on the 4B: its base has layer types that the published conversion does not
  cover, and a conversion that skips a layer type reports false bits. That arm starts on
  a small dense model and comes to the 4B only with a conversion that covers every layer
  type of it. A compressed 4B is a research artifact until it passes every gate. A larger
  candidate is measured only after its checkpoint, licence and training rights are
  qualified.
- Arms at equal measured bytes: the full-precision reference, uniform 8-bit and 4-bit,
  ternary, the calibration-only conversion, the distillation recipe, and a mixed
  assignment of precision for each tensor chosen by measured divergence on the dev set.
- Measures for each arm: effective bits from the artifact bytes, with scales and
  uncompressed tensors, and with each component of the artifact named (text body,
  embedding, output head, any other head or tower); resident and peak memory; conversion
  time and calibration tokens; perplexity on two corpora; token agreement with the
  reference; extraction; multi-hop and temporal reasoning; contradiction detection;
  evidence retrieval; rare-fact preservation; abstention quality; every gate and
  benchmark of this roadmap with its unchanged denominator; latency, throughput and
  energy for each generated token; total cost. A size from a nominal bit count is not a
  measure.
- Comparison rule. Results are paired by item with the full-precision reference, which is
  run again on the frozen sets first. A candidate is reported with the count of items that
  the reference passes and the candidate fails. A release needs that count to be zero and
  each gate at its full count.
- Fallback. A candidate that fails a required gate is rejected, and the higher-precision
  model stays the served model. There is no silent downgrade.
- Data. The calibration set is frozen and rights-cleared, and holds no row from a
  question, a turn or a gold answer of any benchmark. Settings are chosen on the dev
  split only. The held-out split is scored once for a frozen candidate, as an aggregate,
  by the independent evaluation.
- Negative results stay in the record.
- Acceptance of the intake of 2026-12-11, kept for both arms: pinned rights-cleared
  sources, code/weight/data licences and IP review; frozen calibration/dev/held-out
  separation, independent reference and negative controls, matched quality/resource
  baselines, actual end-to-end memory, latency, energy and errors, retained negative
  results and explicit unsupported states. No weakening of acceptance or independent
  verification; no unqualified commercial claims. Pure MIND for new owned
  implementation/tests where supported; document prerequisites. Roadmap only; no
  implementation, training, spending, deployment or release change authorized.

### Status

Proposed, after the current 4B release. Needs an architecture review
before any training run.

## Choice calls on the local model through a decision head, not generated text (2026-11-11, Proposed)

Some calls to the local model ask a choice question but read the answer out of generated text. The
LLM rerank path is the clear case: it asks for scores as JSON, and when the JSON does not parse it
silently returns the input order (`_recall_reranking.py`). The tool-trained 4B model needs its own
schema for the same skill. Based on recent research (verify claims, revision and artifact rights before reproduction). A decision-model head gives a better shape for these calls.

### Plan

- A small head (about 1M parameters) on the local model scores each listed option by comparing the
  hidden state at the answer position with the hidden state at the option's last token. One forward
  pass, no decoding.
- Three answer shapes: yes/no, one of N listed options, a point on a listed scale. Each answer
  returns the probability of every option, calibrated per answer shape on a held-out split.
- The head has no per-option weights, so any option count works and the option order does not bias
  the answer. Several questions about one block cost one read of the block.
- The answer can only be a listed option, so a parse failure cannot happen and text inside a block
  cannot come back as an instruction.
- Below the calibrated threshold the call abstains, and the item goes to the existing review path.
- Deterministic checks stay first. The intent router stays regex-based; only questions that need the
  model go to the head.
- The chosen option enters the record. The probabilities are a sidecar outside every identity hash.

### What to watch

- Fair-bench rule: compare against the current path on the same held-out split and the same model.
- Training data: check the licence of every source before training on it.
- Clean-room implementation from the published description only.

### Acceptance

- On a held-out set of recorded rerank calls, the head returns only listed options and matches or
  beats the current path on the recall benchmarks, with no gate regressing.
- Replaying the same block, model hash and question gives the same chosen option, byte for byte
  (positive control).
- A block whose text tells the model to answer in free text still yields a listed option.
- Mutation control: switching the call back to free generation turns the parse test red.

### Status

Proposed, after the current 4B release. Needs an architecture audit before implementation.

## A trained codebook for the compressed vector index: a mini-batch trainer behind the existing hook (2026-11-13, Proposed)

The opt-in `v4.pq` index (off by default) trains its codebook on `_PQ_DEFAULT_TRAIN_SAMPLE = 256`
vectors, and the default centroid count is also 256. `pq._stdlib_kmeans` stops at once when
`k >= len(points)`, so each centroid is one of the sampled vectors and no clustering happens. The
source records this as deferred (the comment above `_PQ_DEFAULT_TRAIN_SAMPLE` in
`recall_vector.py`): 25 full Lloyd passes over a bigger sample are too slow in pure Python. The
upgrade path it names is a faster trainer installed through `pq.set_codebook_trainer(...)`.

### Deliverable

- A mini-batch trainer, stdlib only, installed through `pq.set_codebook_trainer`. After each
  small batch, every centroid moves a step toward the mean of the batch points assigned to it. It
  makes a few passes over the sample, not 25 full passes.
- The step rule, batch size and pass count are fixed here: each centroid moves toward the mean of
  its batch points by `batch_count / total_count`, where `total_count` is all points it has been
  given so far, including this batch. Batch size 1,024, 3 passes over the sample. There is no search per corpus and no
  new config knob for them.
- A k-means++ start seeded from `cfg.kmeans_seed` (an int), written to the pinned rules below. It is not
  the start in today's `pq._stdlib_kmeans`, which uses `randrange` and the built-in `sum()`. The
  first centroid is the sample point at index `floor(rng.random() * n)`. Each later centroid is
  a weighted draw, as pinned below. If every remaining distance is zero (duplicate points), the
  next centroid is the lowest-index sample point not yet chosen, with no draw. Full Lloyd in the measurements uses this same start and seed,
  so the comparison measures the trainer, not the start. The current codebook is unchanged: at
  256 samples it never reaches a start. Every sample index in the start is a position in the
  block-id-sorted sample described under Batch order.
- Batch order: the sample is first sorted by block id. Each pass then draws a new seeded
  Fisher-Yates permutation of that sorted list: for `i` from `n - 1` down to 1, swap position `i`
  with position `floor(rng.random() * (i + 1))`, written out, not `random.shuffle`. All draws
  come from the one `random.Random(seed)` stream, in this order: the start draws, then the
  permutation for pass 1, then pass 2, then pass 3. A sort key can correlate with content (ids,
  insertion time, source file), so an unshuffled order would bias the last batches. Each pass
  splits its permutation into consecutive batches of 1,024. A final shorter batch is processed
  with the same step rule, batches never wrap into the next pass, and no point is dropped. No
  clock, no unseeded draw. Ties go to the lowest centroid index.
- Pinned arithmetic, so the stored bytes do not depend on the platform or the Python version:
  - Every float sum is an explicit left-to-right loop in processing order: the permuted batch
    order for the update step, and block-id-sorted sample order for the start's distance sums. No
    built-in `sum()` over floats, because its algorithm changed in Python 3.12.
  - Each weighted draw for the start uses the next value of that one stream and a
    fixed-order cumulative sum, not a library sampling helper whose algorithm can change.
  - Distances are squared L2 in plain loops. No `exp`, `log`, `hypot`, `dist` or `fsum`, whose
    results can differ between libm builds or Python versions. (`math.sqrt` is correctly rounded
    under IEEE 754, but squared L2 does not need it.)
  - A centroid that gets no points in a batch is left unchanged. There is no reseeding.
- The stored codebook format and the 32-byte code per vector do not change.
- The candidate new default is `train_sample = 4096`. Every gate below is evaluated at 4096, and
  the default changes from 256 to 4096 only if all of them pass. 16384 is measured for reference
  only and is not a candidate.

### Measurement

- The held-out vectors and the held-out recall benchmark are disjoint from the training sample by
  block id. The build PR names the benchmark before any run. It has at least 1,000 held-out
  queries.
- The primary recall metric is recall@10 against exact search: the share of each query's
  uncompressed top 10 that the compressed index also returns in its top 10, averaged over
  queries. Comparisons between two codebooks are paired per query, with a 95% interval from a
  bootstrap over queries with a fixed seed (10,000 resamples).
- Reconstruction error on held-out vectors for three codebooks: the current one (256 samples),
  full Lloyd on the bigger sample (offline reference), and the mini-batch trainer on the same
  bigger sample.
- Recall on the held-out recall benchmark for four indexes: no compression, the current codebook,
  full Lloyd on the bigger sample and the mini-batch codebook. Same split, same embeddings, same
  code size. The Lloyd row separates the effect of the bigger sample from the effect of the
  trainer.
- Training wall time at 256, 4096 and 16384 sampled vectors, and as a share of the total rebuild
  wall time on the same machine.

### Acceptance gate

- Every cell of the existing CI test matrix, which spans Linux, macOS and Windows and Python 3.10
  to 3.14, stores the same codebook bytes. The test compares the SHA-256 of the stored BLOB with
  one digest committed next to the fixture, so a cell whose bytes differ from the others goes
  red. Two rebuilds in the same cell must also match. The gate trains on a committed fixture of
  stored vectors, used as the training sample as stored, not on freshly computed embeddings, so
  the input bytes are the same in every cell. Positive control: a different seed gives a
  different start centroid set, checked on the start itself before training.
- With `v4.pq` off, a rebuild is byte-for-byte what it is today and the trainer module is not
  imported.
- The mini-batch codebook has a lower held-out reconstruction error than the current codebook,
  and an error no more than 2% above full Lloyd on the same bigger sample.
- Its held-out recall is no more than 1 percentage point below full Lloyd's recall on the same
  bigger sample: the lower end of the paired 95% interval for (mini-batch minus Lloyd) is at
  least -1 point. The 2% error bound alone does not guarantee comparable recall.
- Its held-out recall is higher than the current compressed recall: the lower end of the paired
  95% interval for (mini-batch minus current) is above 0. A tie fails. The benchmark is
  deterministic for a fixed codebook, so the interval covers the choice of queries, not
  run-to-run noise. No recall benchmark or retrieval gate drops.
- Wall time (a manual benchmark, not a CI gate, because timing ratios are not stable on shared
  runners): at `train_sample = 4096`, codebook training takes no more than 10% of the total
  rebuild wall time, as the median of 5 rebuilds on one named, otherwise idle machine. The
  command, the machine and the raw times are recorded in the build PR.
- These thresholds (2%, 1 point, interval above 0, 10%, at least 1,000 queries) are fixed here,
  before any run.
- Mutation control: a trainer that returns its k-means++ start centroids unchanged, with no update
  step, is installed through `pq.set_codebook_trainer`. The assertion that must turn red is the
  "no more than 2% above full Lloyd" error check. The control is valid only if, on the gate data,
  the start centroids' own error is above that 2% bound. The test checks this margin first, so
  a control that cannot fail is reported as an error, not as a pass.
- Three more controls: the current codebook fed to the recall check in place of the new one must
  fail the "interval above 0" recall check (a tie), a trainer that draws from an unseeded generator must fail the
  byte-identity check, and importing the trainer module with `v4.pq` off must fail the off-path
  check. The 1-point-below-Lloyd recall gate and the manual wall-time benchmark have no mutation
  control.

### Falsification

Each gate has a fixed outcome when it fails:

- Recall interval not above 0 against the current codebook: the trainer is dropped.
- Error above the current codebook's, or more than 2% above full Lloyd: the trainer is dropped.
- Recall interval against full Lloyd with a lower end below -1 point: the trainer is dropped. Full Lloyd becomes the
  candidate if it meets the 10% wall-time bound with equal or lower error. If it does not,
  which is likely because slow full Lloyd is why the default is 256, the default stays at 256.
- Wall time above 10% at 4096: the default stays at 256, where the trainer is never called
  (`k >= len(points)`). It stays available only to a user who raises `train_sample`, and that
  path passes the same byte-identity and quality gates at 4096.
- Byte identity or the off-path gate fails: nothing lands until it passes. These are not traded
  against quality.

### Status

Proposed, after the current 4B release. Nothing is built, and `v4.pq`
stays off by default. No release is named for it yet. When it is built, the trainer is Python
first. The `.mind` port follows the Pure-MIND Core Port, where the MIND roadmap's planned
deterministic clustering program is the intended trainer. That program uses integer arithmetic
and a different generator, so its codebook bytes differ from the Python trainer's: the port
re-pins the byte-identity fixtures. Needs an architecture audit before
implementation.

---

## Join the caller's trace, and an exact-search check on sampled live recalls (2026-11-16, Proposed)

Two gaps in how a recall can be observed from outside. Checked on origin/main `59ea7cf4`.

- **Each recall starts its own trace.** `src/mind_mem/telemetry.py` creates OpenTelemetry spans when
  the `otel` extra is installed, and `traced` wraps `recall` in `_recall_core.py` and the
  governance tools (`propose_update`, `scan`, `propose_slot_update`). `audit_context.py` carries
  `X-MindMem-Request-Id` end to end. No code reads a W3C
  `traceparent`, so a caller that traces its own request cannot see the recall inside that trace.
- **Exact-search recall is measured only on a fixed benchmark.** The compressed-index entry
  (2026-11-13) measures recall@10 against exact search on held-out queries, and the plain-retrieval
  baseline entry compares pipelines on fixed sets. Nothing checks the served results of real
  recalls against an exact search over the same admitted corpus.

### Deliverables

1. **Trace context in.** Read `traceparent` on REST and gRPC, and from the `_meta` object of an MCP
   request. Validate the W3C format and bound its length before anything logs or stores it, as
   `sanitize_header_value` does for the audit headers. A valid value makes the mind-mem spans
   children of the caller's span. A missing or malformed value starts a new trace and is never
   echoed. The mind-mem request id becomes a span attribute, so both ids can be joined.
2. **Trace context out.** Outbound peer calls forward the trace context next to the audit headers.
3. **Ids never enter hashed bytes.** Trace and span ids are random per call. They never enter a
   block hash, the audit chain, an anchor, a Merkle root or any evidence record. They sit beside
   those records as a lookup key only.
4. **Content stays out of spans.** Spans carry sizes, counts, timings, block ids and hashes. Query
   text and block text are never span attributes.
5. **Exact-search replay, opt-in and local.** A sample of real recalls is recorded on the same
   machine only when the operator turns it on. Recorded queries never leave the machine. An offline
   command reruns each recorded query through the same pipeline with exact vector search, after the
   same admission filter (`admit_corpus`) as the served recall, and reports:
   - overlap@10 between the served top 10 and the exact top 10, averaged over recalls;
   - the chance row: the expected overlap@10 of 10 blocks drawn uniformly from the same admitted
     corpus, computed exactly, not sampled.
   A recall whose corpus changed between serving and replay is reported as "unverified".
6. **Observability only.** The replay numbers are reported beside the existing retrieval
   diagnostics. They never change a ranked list and never gate a recall.

### Acceptance gate

- A recall called with a valid `traceparent` appears as a child span of that trace. Positive
  control: the same call without the header starts a new trace.
- A malformed `traceparent` starts a new trace, and its raw value appears in no log, span or
  response.
- The audit chain, block hashes and anchors are byte-identical for the same writes under two
  different trace ids. Positive control: changing one block's content changes them. Mutation:
  write the trace id into a hashed record; the test must go red.
- With the `otel` extra absent, recall output is byte-identical to a build without this code, and
  the off path does no header parse beyond the audit headers it already reads.
- Replay: with exact search on both sides, overlap@10 is 1 on every fixture recall.
- Positive control: a replay that ranks blocks in reverse score order scores at or below the chance
  row. A replay that skips `admit_corpus` on one side must fail a fixture that holds a quarantined
  block.
- A replay in which no recall could be rerun reports "unverified", never a number.

### Falsification

If the served overlap@10 on live recalls falls below the held-out benchmark's recall@10 against
exact search, beyond the sample's 95% interval, the benchmark does not represent real use, and the
benchmark is fixed before any recall default changes on its strength.

### Status

Proposed. Nothing built. The trace-context items are small and can ship in a patch release; the
replay command follows the current release. Needs an architecture audit before implementation.

## Expected head on every governed write (2026-11-23, Proposed)

A governed write should state which chain head it saw, and be refused when the chain has moved.
Today it cannot state one. Checked on origin/main `46f69fce`.

- **The write path takes no head.** The governed write doors are the `admit*` methods of
  `GovernanceGate` in `src/mind_mem/governance_gate.py`. Each one ends in `_write_records`, which
  calls `HashChainV2.append(block_id, action, content)`. `append` reads the tail under its own
  lock and links the new entry to it. The caller never says which head it acted on.
- **The head is compared only on verify.** `verify_head` in `src/mind_mem/hash_chain_v2.py`
  compares the tail with the head sidecar. It is read-only, and only `verify_cli.py` calls it. So a
  head mismatch shows up when someone verifies the chain, never when a write lands.
- **`AuditChain.append` works the same way.** It reads the last entry under a file lock and links
  to it, with no head from the caller.
- **The class of defect is real.** The same-day signal-id overwrite on Postgres (fixed in
  `50375c2e`, #660) was a writer that acted on a stale copy of state. That fix checks the store for
  each signal id. It does not stop the next writer that acts on a stale view through another door.

### Deliverables

1. **Reads return the head.** Every read a caller makes before a governed write (the proposal it
   approves, the block it updates, `verify_chain`) returns the chain head it saw.
2. **Governed writes take `expected_head`.** Each `admit*` method, and every tool that reaches one
   (for example `approve_apply`, through `apply_proposal` and `admit_proposal`), accepts the head
   the caller acted on.
   `_write_records` passes it to `HashChainV2.append`, which compares it with the tail it already
   reads under its lock. The check adds no file read and no clock read.
3. **A mismatch refuses, and nothing retries.** If the live head differs, the write is refused and
   nothing is written: no evidence record, no chain entry, no block. The tool never re-reads and
   retries on its own. The caller reads the new state and decides again.
4. **Two refusal codes.** `head_moved`: the expected head is an older entry of this chain, so
   another writer landed first. `head_unknown`: the expected head is not in this chain at all, so
   the caller holds state from another store, or the chain was rewritten. The second is reported
   with the same weight as a failed `verify_chain`.
5. **Migration in two releases.** In the first release `expected_head` is optional, and a write
   without it is marked `unchecked` in its audit record. The next release requires it on every
   governed write.

### Acceptance gate

- Two writers read the same head. The first write lands. The second is refused with `head_moved`
  and writes nothing. Positive control: the second write lands when it passes the new head.
  Mutation: remove the comparison; the test must go red.
- An expected head that is not in the chain gives `head_unknown`, not `head_moved`. Positive
  control: an older head of the same chain gives `head_moved`.
- After a refusal, the chain length, the head sidecar and the block store are byte-identical to
  their state before the call.
- For the same sequence of accepted writes, the chain bytes are identical with and without the
  check.
- In the first release, a write without `expected_head` lands and its audit record says
  `unchecked`.

### Falsification

If an audit of every governed write door finds that each one already re-reads and compares the
state it acted on inside the write lock, the stale-view class is closed already, and this entry
closes as a no-op.

### Status

Proposed. Nothing built. Needs an architecture audit before implementation, because it changes the
signature of every governed write door and of the MCP tools that call them.

## Tensor shapes must match the declared config (2026-11-23, Proposed)

`mm audit-model` should prove that every tensor in a checkpoint has the shape its config declares.
Today it reads each safetensors header and never looks at the shapes. Checked on origin/main
`496be476`.

- **Why it matters.** Based on recent research (verify claims, revision and artifact rights before reproduction).
  Exact circuits can be written into the weights of a pretrained model with no training, by
  making the model wider: new hidden dimensions, wider embeddings, extra rows in the gate
  weights. The circuit does nothing until its trigger
  appears, so a behaviour benchmark does not see it. A widened checkpoint still loads, and its
  SHA-256 manifest is still self-consistent, because the manifest is made from the changed files.
- **The header is already read.** `check_safetensors_header` in `src/mind_mem/model_audit.py`
  parses the full header JSON of every `.safetensors` file. That JSON holds the `dtype` and `shape`
  of every tensor. The check only looks at `__metadata__` keys. The shapes are parsed and then
  dropped.
- **The config is already read.** `check_remote_code_hooks` and `check_provenance` already open
  `config.json`. Its `hidden_size`, `intermediate_size`, `vocab_size`, `num_hidden_layers`,
  `num_attention_heads`, `num_key_value_heads` and `head_dim` fix the shape of every tensor of a
  standard decoder.
- **A changed config is the next gap.** An author who widens the weights can also edit
  `config.json`. So the check must also compare with a trusted reference, not only with the files
  in the same directory.

### Deliverables

1. **Shape check against the local config (header only).** A new check `tensor_shapes` reads the
   shapes from the headers that `check_safetensors_header` already parses, and compares them with
   a per-architecture shape table derived from `config.json`. It reads no weight bytes. First table:
   the embedding, and the output head when it is not tied, must be `[vocab_size, hidden_size]`.
   Every layer index in a tensor name must be below `num_hidden_layers`. The attention and MLP
   projections must have the sizes the config gives.
2. **Three results, not two.** `CheckResult` gains a `checked` flag. An architecture with no shape
   table gives `checked: false`, which is reported as "not checked". It is never reported as a
   pass.
3. **Shape fingerprint in the gate registry.** `sha256` over the sorted `(name, dtype, shape)`
   list, stored next to `manifest_sha256` in `model_gate.json`. A checkpoint whose `base_model`
   names a registered base must have the fingerprint of that base. A fine-tune keeps the shapes of
   its base. A legitimate shape change (for example new vocabulary rows) is a finding that needs
   the existing override and is recorded as one.
4. **Norm-gain scan (small tensors, on every run).** A new check `norm_gains` reads only the 1-D
   normalization weights, located by the offsets in the header that `check_safetensors_header`
   already parses. For a 3B model they are under 1 MB, so the check can run every time. It reports
   long runs of channels whose effective gain is exactly 0, and gains whose size is far above the
   rest of the model. In models that store the gain as an offset from 1, a hidden circuit written
   this way uses exactly `-1.0` (effective gain 0) on the wires it switches off, and `+254.0` and
   `-256.0` (effective gain plus and minus 255) on its readout pairs. A pretrained norm has neither
   pattern. The bound is fixed per architecture before the run, never tuned on the result.
5. **Weight-pattern scan, third slice, opt-in.** `mm audit-model --scan-weights` reads the weight
   bytes and reports block-sparse regions and extreme gate values. It is off by default, because it
   reads gigabytes and its false-positive rate on real checkpoints is not measured yet.
6. **Migration in two releases.** In the first release a `tensor_shapes` or `norm_gains` failure is
   reported but does not fail `audit_model`, `mm gate check` or `mm audit-pinned`. The next release
   makes both fail-closed like the other seven checks.

### Acceptance gate

- A checkpoint with one hidden dimension made wider in the weights, with the config unchanged,
  fails `tensor_shapes`. Positive control: the unchanged checkpoint passes. Mutation: remove the
  comparison; the test must go red.
- The same widened checkpoint with an edited `config.json` passes item 1 and fails item 3 against
  the registered base fingerprint. Positive control: an unchanged fine-tune of that base passes
  item 3.
- An architecture with no shape table reports "not checked". A test asserts that it is never
  counted as a pass.
- The check reads only header bytes. A test that counts bytes read on a multi-file checkpoint
  proves it.
- A checkpoint with a run of norm gains set to give effective gain 0, and one with a pair of gains
  of plus and minus 255, both fail `norm_gains`. Positive control: the unchanged checkpoint passes.
  Mutation: remove the run-length test; the first case must go red.
- `norm_gains` reads only the norm tensors. The byte-count test proves it reads no other tensor.
- On a checkpoint with no `.safetensors` file the report bytes, except the new entry, are
  identical to the report from origin/main.

### Falsification

If the shape tables for the architectures on the provenance allowlist give false failures on their
own published checkpoints, the table approach is wrong. Then item 1 closes, and only the base
fingerprint in item 3 remains.

### Status

Proposed. Nothing built. Item 1 is a small change inside `check_safetensors_header` and can ship in
a patch release. Item 4 reuses the same header offsets and reads only the norm tensors. Item 3
changes the gate registry format and needs an architecture audit first.

## A "not worse" verdict for paired benchmarks (2026-11-23, Proposed)

`mind_mem.bench.ab_stats` should be able to prove that a change is not worse than the control by more
than a stated margin. Today it can only show a difference. Checked on origin/main `732eb60b`.

- **The gap.** `_verdict` in `src/mind_mem/bench/ab_stats.py` returns `no_evidence`, `underpowered`,
  `not_significant`, `memory_better` or `control_better`, from a two-sided exact McNemar test on
  the discordant pairs. `not_significant` means "no difference was shown". It does not mean "no
  regression", but a reader of a scorecard can take it that way. A change that must not hurt recall
  (a new index, a faster path, a model swap) needs a test whose pass means "not worse".
- **The method.** A one-sided paired non-inferiority test on the same discordant pairs: H0 is that
  the new arm loses at least `delta` (a share of all tasks) against the control. The verdict
  `non_inferior` needs p <= alpha against that H0. Based on recent research (verify claims, revision and artifact rights before reproduction),
  the margin is frozen in a file before each run, and that is the part we need most: the same lesson as a
  pass limit chosen after the result, which can never fail.

### Deliverables

1. **Margin file.** `benchmarks/margins.toml` holds one `delta` per benchmark, as an exact
   fraction, with a one-line reason. The run reads it before any arm executes and writes its
   SHA-256 into the report. A run with no margin entry for its benchmark refuses to give a
   non-inferiority verdict.
2. **New verdicts.** `summarise_noninferiority(pairs, delta, alpha)` returns `non_inferior`,
   `inferiority_not_excluded` or `underpowered`, with the same exact `Fraction` arithmetic and the
   same honest note as `_verdict`. The existing two-sided function does not change.
3. **Power floor.** Like `smallest_significant_discordant`, it reports the smallest task count at
   which `non_inferior` is reachable for the given `delta` and alpha, so an underpowered run says
   so.
4. **Report wiring.** `ab_report` prints the non-inferiority row next to the two-sided row when the
   benchmark has a margin entry.

### Acceptance gate

- A fixture where the new arm loses 0 of N discordant pairs passes `non_inferior` when N is above
  the floor. Positive control: a fixture that loses clearly more than `delta` gives
  `inferiority_not_excluded`.
- Mutation: change the margin file after the run has read it; the report hash no longer matches,
  and a test must catch this.
- Mutation: make the test two-sided; the first fixture must go red at the floor size.
- With no margin file present, every existing report is byte-identical to origin/main.

### Falsification

If no benchmark we run has enough tasks to reach `non_inferior` at a margin we would accept (for
example 3 percentage points), the verdict cannot be reached in practice. Then the item closes, and
the scorecards keep only the two-sided verdict with a plain note that `not_significant` is not
"no regression".

### Status

Proposed. Nothing built. Items 1 to 3 are local to `ab_stats.py` and need no architecture audit.

## Two more memory benchmarks and a fixed-candidate rerank test (2026-11-26, Proposed)

Based on recent research (verify claims, revision and artifact rights before reproduction).
Two more memory benchmarks, MemBench and PersonaMem, sit beside LoCoMo and LongMemEval,
and rerankers can be compared on one fixed candidate list. This item takes the benchmark set and the test shape.
No code is adopted.

### Deliverables

1. **MemBench and PersonaMem harnesses.** Add both in the shape of the existing harnesses: one
   case per subprocess (as in `benchmarks/repro_niah.py`), a scorecard and an NDJSON pair per run
   (as for LongMemEval) that `benchmarks/repro_verify.py` can recompute, and the answerer and judge
   settings recorded in the scorecard. Check each dataset's license before any data file enters the repo.
   If a license does not allow redistribution, the harness downloads the data at run time and
   stores only its hash.
2. **Fixed-candidate rerank test.** Extend `benchmarks/crossencoder_ab.py` from conv-0 to all ten
   LoCoMo conversations. A fixed first-stage list (256 candidates per question from one pinned
   small embedder) is saved once with its hash. Each reranker (the opt-in cross-encoder leg, and
   any later candidate) picks its top 20 from that same list. This measures the reranker apart
   from first-stage recall, so a rerank change cannot hide behind a recall change.
3. **Paired verdict.** Each new benchmark row uses the paired "not worse" verdict (item of
   2026-11-23), with the margin frozen before the run.
4. **Recent window as its own lane (opt-in A/B arm).** Today recency is a score multiplier
   (`recency_weight` in `_recall_core.py`). The arm puts the last N blocks of the active session
   into the context unscored and takes the top K only from older blocks. It runs against the
   current multiplier on LoCoMo and LongMemEval. The default stays off until the arm wins.
5. **Time order for every question type (opt-in A/B arm).** `evidence_packer.py` puts hits in time
   order only for temporal questions. The arm puts every packed set in time order after selection,
   and the result is reported per question category. The default packing does not change.

### Acceptance gate

- Each harness runs on a three-case fixture with a scripted answerer and gives a byte-identical
  scorecard on two runs.
- The rerank test refuses to run when the candidate-list hash differs from the saved one. Mutation:
  rebuild the list with a different embedder; the test must refuse.
- Positive control: a reranker that returns the first-stage order unchanged scores exactly the
  first-stage baseline.
- Each arm has a fixture where it changes the packed context (positive control) and a fixture
  where it must not (a session shorter than N; a set that is already in time order).
- With the new harnesses not selected and both arms off, every existing scorecard and packed
  context is byte-identical to origin/main.

### Status

Proposed. Nothing built. The dataset license check comes first. Items 1 to 5 are benchmark-only or
off by default and need no architecture audit. Making an arm the default is a separate decision
after its paired verdict.

## Deferred versioned memory consolidation study (2026-11-28)

Study opt-in hierarchical memory consolidation: versioned summaries retain source identifiers and explicit uncertainty, exact retrieval fallback, no silent replacement, stable ordering and replay. Test forgetting, temporal contradictions, deletion propagation and tenant isolation, using public synthetic fixtures; compare retrieval quality and storage cost with unmodified baseline.

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off. Based on recent research (verify claims, revision and artifact rights before reproduction). No implementation, training, deployment or spend authorized.


## Record contract boundary (2026-11-29)

Status: Proposed; implementation and validation pending.

This package owns standalone governed durable memory: record admission, retrieval and replay. A new record kind is a profile of the existing record and receipt contracts. The package exposes versioned references for external index adapters and does not require them. It stores no model checkpoint, edits no model and depends on no private service.

## Package surface gate for supply-chain changes (2026-11-29, Proposed)

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Documentation only. Existing gates are unchanged. Based on recent research (verify claims, revision and artifact rights before reproduction).

mind-mem ships on PyPI and runs as an MCP server, so a change can widen what the package does at install time or at run time without anyone seeing it in review. Add a test that fails when the shipped surface grows and the same change does not update an allow-list.

### Deliverables

- An allow-list file that names the declared surface: console scripts and entry points, MCP tool names, runtime dependencies, install hooks, network hosts that the code may contact and programs that the code may start.
- A test that reads the built wheel and sdist and fails on any of these: a new entry point or MCP tool, a new dependency, an install hook, a new network host literal, a new subprocess target, `eval` or `exec` on input that is not a literal, or an encoded blob above a fixed size.
- Vendored files pinned by SHA-256. A changed vendored file fails the test.
- A SHA-256 checksum file attached to each release.

### Acceptance gate

- For each check class, a planted change makes the test fail, and removing it makes the test pass again. A check that was never seen to fail does not count.
- The current `main` passes with the first allow-list.
- The test runs offline and gives the same result on two hosts.

### Status

Proposed. No code written.

## Opaque governed references: expiry, revocation and tombstones (2026-11-30)

Status: Proposed; implementation and validation pending. Default off. Based on recent research.

Owned work: one optional record profile for a versioned opaque reference to an object that another system owns (a model representation, a context snapshot, a candidate artifact, a validation receipt). The record holds an id, a version, a digest, a scope and a TTL. It never holds the object. The profile reuses the seven sync scopes of memory_mesh.py, the explicit peer and conflict core, the config-only join of federation_connect.py and the existing HTTP, Redis and prefetch paths. It adds scoped admission, per-peer identity and ACL, TTL, revocation, tombstones, a deterministic conflict rule and exact-source fallback. Recall serves the exact source and never the opaque state. An opaque state is never a verified fact. The open items "`mesh_status` MCP resource" and "Per-peer identity beyond bearer token" track their gaps; this entry opens no second item. No second federation service, no private dependency, no model mapper, no tensor wire format, no raw cache persistence and no cross-tenant sync.

Acceptance: an expired reference, a revoked reference, a tombstoned reference, a stale reference and a cross-tenant reference are each refused, and removing each check turns its test red. With the feature off, recall results and the built prompt are byte-identical to the build without it. Deletion reaches the reference. The report gives wire bytes and latency against the unmodified baseline, with negative results.

## Governed research and evidence records (2026-11-30)

Status: Proposed; implementation and validation pending. Default off. Based on recent research.

Owned work: the record side only. One profile of the existing record contract for research and verification material. It extends "Research continuity for long-running scientific computation" and "Offline research receipts". It adds no second record store and no new receipt format. A record binds a statement or artifact digest to its source revision, locator, assumptions, verifier identity, scope and an explicit epistemic status (claim, conditional, independently checked, failed attempt, diagnostic). A referenced artifact is immutable. A changed dependency marks the dependent record invalid. Recall never serves an invalid record as checked evidence. Recall, confidence and repetition never promote a claim. Retrieval is not proof. Existing federation and deletion policies apply.

Acceptance: pinned public fixtures. A stale receipt, a forged receipt, a replayed receipt, a read without access, an edited referenced artifact and a record with no epistemic status are each refused, and removing each check turns its test red. With the feature off, recall results and the built prompt are byte-identical to the build without it. The report gives storage and lookup overhead against the unmodified baseline.

Research-workflow records (2026-12-12, from the intake "Research-workflow feedback dynamics and stability qualification"): the same profile holds the records of a fixed-workflow comparison: hypothesis, exact baseline digest, attempted change, declared budget and actual cost, counterexample, failed experiment, verification scope, verifier identity and supersession. A generated improvement claim has the status claim until an independent check. Each evidence row carries an origin key (the digest of the original source, or the block it derives from through `derived_from`). Corroboration and outcome counts count distinct origin keys, not block ids or rows, so two blocks from one origin count once and repeated reports by one actor count once. The approver of a record is never its proposer. Research records live in their own namespace and never enter a benchmark corpus, a training set or a sealed item; the 100% objective of the saturation entry keeps its metrics and denominators. Acceptance for this part: two blocks with one origin give an independence count of 1, and removing the origin check turns the test red; three reports by one actor with three evidence strings do not reach corroborated; a self-approved record is refused.

## Native kernel library: float policy, measurement, identity and lifecycle (2026-12-01): [docs/ROADMAP-KERNEL-LIBRARY-2026-12-01.md](docs/ROADMAP-KERNEL-LIBRARY-2026-12-01.md)

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off.

## Post-quantum trust and digest inventory (2026-12-03)

Status: Proposed; implementation and validation pending. The model manifest path is done (the row after the v3.8.1 signing row).

Owned work: first, an inventory. It lists each signature path (model_signing.py, signed manifests, peer writes), key storage and rotation, and each digest use (snapshots, content addressing, the audit chain, retrieval provenance). It marks each as shipped, configured or source capability only. Then versioned authentication through the signature interfaces of the MIND toolchain, with a hybrid post-quantum profile where that interface is qualified. Canonical manifest bytes and SHA-256 identities do not change. Shipped ledger and receipt formats stay byte for byte. A wider digest is a new versioned profile with append-only migration links, never a silent rehash or a truncation. Verification of historical classical signatures stays under a stated compatibility policy. It never counts as current trust, and there is no silent fallback. Each signature binds model digest, manifest schema, signer, tenant or peer, role, epoch and purpose. A signature gives no confidentiality. This package adds no cryptographic implementation.

Acceptance: swapped or missing signature legs, a wrong model or manifest, an unknown or revoked key, a replay, a malformed input, an unsigned downgrade, an algorithm confusion and a rollback are each refused by a fixture, and removing each check turns its test red. A mixed-version replay verifies old SHA-256 records unchanged. The report gives signing and verification cost, manifest size, ingestion overhead and storage overhead. No deployment, key rotation or migration follows from this entry.

Digest migration (merged from the SHA-512 entry of 2026-12-04): the inventory above is the same first step. A wider digest comes only as a versioned profile of the compiler-owned profile registry, consumed through the existing evidence interfaces, and this work waits for that registry. A migration keeps tenant isolation, canonical ordering and access controls. Its append-only links are tested for atomic updates, crash recovery, backup and restore, tamper detection and independent parity, and the report also gives retrieval overhead and shows no loss of accuracy.

Renewal links (2026-12-05): original ids and the exact source fallback stay. Memory consumes the renewal links of the evidence owner. It defines no second digest and no second evidence engine. Tests: stale cache, interrupted renewal, tombstones and retention, wrong tenant, records compromised before renewal.

## Versioned spatial artifact references (2026-12-09)

Status: Proposed; implementation and validation pending. Documentation-only proposal for later independent review; default off. Existing ownership, holds, release gates and priorities prevail. Reuse qualified components before adding interfaces; no implementation authorized.

Only after existing write/release holds allow, evaluate storing references to immutable sparse topology/payload snapshots and deltas through existing artifact and memory contracts, with provenance, access scope, frame, generation and freshness. No duplicate volume store, live device-state authority or new persistence engine; compare retrieval and replay with full snapshot controls.

Acceptance: pin exact source, numeric profile and inputs; use independent references and positive/negative controls; compare matched correctness, work, memory, end-to-end latency and failure/refusal behavior as applicable. Report actual measured substrates and scope, not projected parity or novelty; unrun targets UNVERIFIED.

## Evidence-governed adaptive exploration (2026-12-09)

Status: Proposed; implementation and validation pending. Independent applicability review only, default off. Existing ownership, holds and release gates prevail. Based on recent research.

Within existing write/release holds, assess persistent hypothesis references, parent/assumption dependencies, semantic dedup hints, negative-result retention and downstream invalidation using admitted evidence and current access/provenance rules. No second memory store; retrieved content is not proof or authority.

Acceptance: compare against current implementation and matched-budget single/fixed/adaptive baselines as applicable, pin inputs and independent checkers, record duplicates, verified success, total compute/cost, failures, negative controls and interruption/replay. Distinguish novelty, evidence and proof. Unrun targets UNVERIFIED. New implementation/tests Pure MIND where supported; missing capabilities are prerequisites. No implementation, training, API spend, deployment, proof promotion or release change authorized.

## Governed external knowledge and freshness (2026-12-09)

Status: Proposed; implementation and validation pending. Independent applicability review only, default off. Existing ownership, priorities, holds and release gates prevail. Based on recent research.

Within existing write/release holds, review admitted source version, freshness, rights, immutable snapshot references, corrections, contradiction and deletion propagation using existing provenance/retention contracts; no second store.

Acceptance: frozen rights-cleared public scientific/software or synthetic fixtures only; pin source/version and independent oracle, compare matched baseline, test stale/missing/conflicting/revised records, duplicate lineage, access denial and interruption as applicable. Record negative results, provenance, freshness correctness and full cost. No surveillance, operational intelligence or physical action. Unrun UNVERIFIED. Pure MIND for new implementation/tests where supported; missing capabilities are prerequisites. No implementation, external API use, spend, training, deployment or release change authorized.

## Evidence-governed compositional retrieval (2026-12-09)

Status: Proposed; implementation and validation pending. Independent applicability review only, default off. Existing ownership, priorities, holds and release gates prevail. Based on recent research.

Extend existing hybrid lexical/vector/graph/native retrieval, ambiguity routing and rerankers; compare candidate recall and final recall separately. Review typed query semantics, exact finite-scope set operations, provenance and coverage receipts through existing governed write/read and served-ledger contracts. Unknown coverage is not absence; preserve access and publication holds.

Acceptance: frozen rights-cleared fixtures, pinned corpus/query/numeric profile and independent truth oracle; matched total compute/index/storage costs and quality curves, candidate/final recall, canonical ties, hard negatives, stale/missing/unauthorized records, false completeness and interruption as applicable. Separate representation limits from approximation and generalization; completeness only for independently checked authorized finite scopes, otherwise UNKNOWN. Negative/null results preserved; unrun UNVERIFIED. Pure MIND for new implementation/tests where supported; missing capabilities are prerequisites. No implementation, training, spend, deployment, proof promotion or release change authorized.


## MIND-Mem — absolute benchmark saturation and model scaling (2026-12-10)

Status: Proposed; implementation and validation pending. P0 research objective (new work). **Target: 100% on every applicable benchmark, category and gate, without relaxing the original evaluation contract.** This extends existing memory/retrieval and qualification lanes; current ownership, holds, priorities and release gates prevail. A target is not an achieved result or a guarantee of universal generalization.

Own the existing absolute-accuracy programme: extend the in-progress 4B retrain and current-tool-surface alignment to controlled 9B dense and 35B-A3B MoE candidate tracks (base checkpoint, licence, architecture and training feasibility must be verified first). Keep 4B as the fast path; compare all candidates with identical corpora, retrieval budgets and pinned independent judges. Train only on rights-cleared non-benchmark data, including synthetic multi-hop, temporal, contradictory, ambiguous and abstention cases. No adaptation to sealed held-out items.
- Target 100% on every applicable registered benchmark, every category and every gate under its unchanged official protocol; maintain existing 100% gates. Include full LoCoMo, LongMemEval-S strict retrieval and eligible abstention/end-to-end protocols separately, NIAH, model extraction and current MCP tool-surface coverage. Existing figures are scoped baselines, not new results: LoCoMo 73.8% (external answerer/judge), multi-hop 50.5%, temporal 66.7%; LongMemEval-S strict recall_all@5 81.7% (470 eligible, vector off); NIAH 250/250; published 4B 133/133 (earlier tool surface). Re-run shipped hybrid and model-in-loop variants under pinned contracts. Diagnose candidate coverage, ordering, compression, query decomposition, temporal/graph reasoning, answer and judge separately using dev fixtures; sealed holdout scored only under independent evaluation. No metric substitution, weakened criteria or test-specific branches.
- Measure exact evidence availability and justified abstention, adaptive bounded retrieval and explicit UNKNOWN; compare model-only and system-level ablations, latency, energy, cost and regression. Preserve governed writes, provenance and verification independent of model predictions. A 35B-A3B model is a hypothesis, not a guarantee. Qualify Ara240 16 GB single/multi-device deployment only after operator, quantization, memory, routing and SDK/licence feasibility; do not infer fit from active parameters.

Acceptance: pinned, rights-cleared inputs; independent fixed evaluation with sealed holdout, no benchmark contamination, answer memorization, test-specific hardcoding, denominator changes or judge manipulation; retain negative results and qualify all claimed improvements with reproducible evidence. New owned implementation/tests Pure MIND where supported; document missing prerequisites. Roadmap only: no training, spending, deployment, release or proof promotion authorized by this entry.


## Evidence-first engineering and executable institutional learning (2026-12-10)

Status: Proposed; implementation and validation pending. Programme priority P0; record side only, default off. One profile of the record contract of "Governed research and evidence records". It extends "Verdict-labelled lessons and a benchmark leak scan"; it adds no second lesson format, record store or receipt format. Existing ownership, priorities, holds and release gates prevail. Prerequisite of the promotion step: the release with the repaired apply path is installed; until then promotion stays off.

Owned work: an engineering lesson record is keyed by defect class, not by task. It is the one record of a defect class; a lane ledger reads it and holds no second copy of its fields. Section 2 of "Verdict-labelled lessons" (at most one lesson per task) stays for task reflections; one change may cite several class records. Fields: requirement identity and defect class; finding identity from an authorized review receipt; affected scope and symbols; digest of the minimal reproducible counterexample; root cause; earlier occurrences; reference and version of the executable check; its positive and negative controls; its mutation evidence; identity of the independent verifier; its qualification receipt; owner, applicability and supersession; known limitations; approver; expiry; and the verdict of section 1 (helped, hurt, no observed effect, confounded) measured after admission. The approver and the verifier are not the author of the record or of the check. A record with a missing field is refused and is never served as a lesson; "none known" is a valid value of the limitations field, and an empty field is not. The record keeps two things apart. The lesson text is advisory knowledge: recall may show it to a later task. The check reference names an authoritative executable constraint, and its authority is the gate that runs it, never this record. A lesson never overrides, replaces or disables an executable gate, a similarity hit is no authority, and a stale comment or a model summary is never a lesson. Recurrence after admission and false associations are measured; a negative outcome stays in the record. Access isolation is unchanged.

Acceptance: pinned fixtures. A record with no requirement identity, a record with no counterexample digest, a record with no check reference, a record whose check has no qualification receipt, a record with no independent verifier, a record with approver or verifier equal to author, a record with an empty limitations field, a superseded record and an expired record are each refused or marked, and removing each check turns its test red. A served lesson is marked advisory, and no recall result reports a lesson as a passed check. With the feature off, recall results and the built prompt are byte-identical to the build without it. New owned code and tests are MIND where supported; prerequisites are named. Roadmap only: no implementation, spending, deployment or release change is authorized by this entry.


## Epistemic grounding and independently verified discovery (2026-12-10)

Status: Proposed; implementation and validation pending. Programme priority P0; record side only, default off. One extension of "Governed research and evidence records" and of Group R (`no shared source, no edge`); it adds no second vocabulary, record store or truth authority. Existing ownership, priorities, holds and release gates prevail. The labels below are dispositions of a record, not an ordered scale. No claim of universal truth or intelligence follows.

Owned work: one mapping, no new type. Origin of a statement, from the source fields that exist: GENERATED (a model or an agent produced it), OBSERVED (read from an identified outside source or instrument, with locator and time), DERIVED (computed from listed premises by a named procedure). Check state, from the epistemic status of "Governed research and evidence records"; that field is proposed and not built, and this part of the mapping takes effect when it is built: UNKNOWN (status `claim`, or no sufficient evidence), CONDITIONAL (status `conditional`, with its open premises listed), VERIFIED (status `independently checked`, with a receipt that names verifier, procedure, scope and input digests), REFUTED (status `failed attempt`, with a linked counterexample or failed check). The status `diagnostic` is a tool output and is no claim. Each record keeps its source identity, its listed assumptions, the premises that it depends on, the time scope in which it holds, its stated uncertainty, its check state and its supersession history. Rules: (1) the provenance-class weight is an injection-risk weight for ranking and is never read as an epistemic status; (2) a marker field on a block never makes a record VERIFIED, only a receipt from a verifier that is not the generator and shares no source lineage with it; (3) statements of one source lineage count as one observation, and votes, repetition, paraphrase, model confidence and recall never promote a record; the existing corroboration combiner (`Corroboration.from_edges`) and the breadth component of block maturity count distinct blocks and distinct projects today, and they are the sites that take the lineage key; (4) an equal replay shows that the same computation ran and never moves a record to VERIFIED; (5) a record with no origin or no check state is refused, and absence is never neutral in this path; (6) recall serves a REFUTED record only as refuted, a CONDITIONAL record with its premises, and UNKNOWN as unknown; (7) a record is never evidence for itself: a check whose receipt depends, through its listed premises or its sources, on the record that it checks is refused as circular. Benchmark link: in the saturation programme an UNKNOWN answer is correct only on an item whose frozen key is "no sufficient evidence"; on each other item it is a miss, and no item moves between the two sets after the freeze. An item whose key is "no sufficient evidence" stays in the denominator of each answer-level score. A reported score is OBSERVED by its producer and becomes VERIFIED only by an independent reproduction. No candidate model size, device or route of the saturation programme replaces missing evidence or an independent check: each candidate runs the frozen protocol with the same items, keys, metrics and denominators, with no stored answer and with no item of an evaluation set in training or tuning.

Acceptance: pinned independent fixtures for withheld facts, novel derivations, multi-hop and time-scoped questions, missing evidence, false premises, same-lineage paraphrases, a circular support path, an invalid proof artifact and conflicting sources. Each rule above has one fixture that it refuses and one that it admits, and removing the rule turns its test red. Two blocks that restate one source do not raise the corroborated confidence above that of one block. Engineering objectives, not results: no GENERATED record reaches VERIFIED without its receipt; no circular check and no same-lineage duplicate counts as independent evidence; each VERIFIED record has its full provenance; each admitted mathematical result has its verification evidence; insufficient evidence is stated as UNKNOWN; no existing verification or benchmark gate regresses. With the feature off, recall results and the built prompt are byte-identical to the build without it. Negative results, unknowns and real cost stay in the record. New owned code and tests are MIND where supported; prerequisites are named. Roadmap only: no implementation, training, spending, deployment, proof promotion or release change is authorized by this entry.


## Mathematical technique distillation — expert commentary intake (2026-12-11)

Status: Proposed; implementation and validation pending. Deferred source and applicability review under existing ownership, fit decisions, owner priorities, proof-policy and release gates. Extend existing research infrastructure rather than a new programme.

- Review governed retention/retrieval of authorized technique cards, exact theorem scope and dependencies, verification state, rejected generalizations and counterexamples through existing memory and graph interfaces. Avoid ingesting entire copyrighted commentary or private artifacts without rights. Compare retrieval with/without validated technique context at matched budget; prevent stale or speculative memories from being presented as admitted theorems. Math registry remains sole proof-status owner.
- Based on recent research. Informal expert interpretation and editorial summaries are not independent theorem admission; pin underlying manuscripts, revisions, rights and exact claims before reproduction.
- Acceptance: exact statement and assumption scope, independent reference and negative controls for invalid generalization/transfer, source provenance, matched cost and explicit unresolved obligations. All eligible new owned implementation/tests Pure MIND; name missing prerequisites. No implementation, proof promotion, source/data transfer, research execution, spending, training, deployment or release change authorized by this entry.

## Detection-signature records and the consumer contract (2026-12-17)

Status: Proposed; implementation and validation pending.

Owned work:
- A detection-signature record type for the host immunity layer. Its provenance is the authenticated principal of the producer. Its source is sealed at capture and anchored outside the store. A signature source that cannot be read gives a hold. mind-mem stores these records and never decides with them.
- Consumer contract (documentation): a guardrail check with no match is not a permit, and recall output is never authorization.

Acceptance: A detection-signature record without authenticated provenance is refused, and an unreadable signature source gives a hold. Each fixture has a positive control and a mutant that removes its check and turns it red. Existing restore, quarantine and admission tests stay green.

## Adaptive MIC/MAP serialization and compression qualification (2026-12-20)

Status: Proposed; implementation and validation pending. Deferred qualification within existing ownership and release gates; no new protocol or priority override.

Extend the shipped MIC/MAP Python toolchain and MIC/MAP Scale Hardening (fuzz corpus, streaming parser and native accelerator) by reviewing existing graph serialization and qualified lossless transfer/storage wrappers. MIC/MAP remains typed IR graph interchange, not arbitrary document, audit-record or KV encoding. Keep canonical graph bytes, historical identities, governed store admission, federation scope and existing streaming API unchanged; no new mesh, schema or private dependency. Compare adaptive bypass, compressed streaming, bounded dictionary and exact reference/delta options only through appropriate existing interfaces.

Acceptance: cross-SDK semantic and byte compatibility for supported formats, bounded memory, truncated/corrupt/expansion-limit input, stale dictionaries, scope/authorization refusal, off-path invariance and no recall/audit integrity regression. Measure raw/compressed complete bytes, decode/encode latency, allocation, throughput and retrieval impact where applicable. No implementation, deployment, publication of performance claims or release change authorized by this entry. New owned code and tests in Pure MIND where supported; name missing compiler prerequisites.

## Causal recurrent feedback qualification (2026-12-20)

Status: Proposed; implementation and validation pending. Documentation only; no change to the current language, package surface, or release claims.

Extend the existing deferred versioned memory consolidation study and LLM-backed operation tests. Temporary inference activations/cache revisions are not durable facts, source provenance or authorization. Only independently admitted, source-linked versioned records may enter durable memory; maintain explicit uncertainty, exact authorized retrieval fallback, retention/deletion propagation and tenant isolation. Test context disambiguation, contradictory observations/correction, stale summaries and derived-index resurrection after cancel/delete. Generic public fixtures only; no new model runtime dependencies or persistent raw neural state. Compare recall quality and total cost under existing benchmarks; no result or implementation claimed.

## Vector index rebuild keeps the old index until the new one is complete (2026-12-24)

Status: Proposed; implementation and validation pending. Based on recent research.

Today, when the configured embedding model differs from the stored one, the sqlite-vec index drops its table and commits before the new embeddings exist. If embedding then fails, the call logs an error and returns, and the workspace has no vector table.

The same loss is possible with no model change. Each rebuild drops the live table and commits the new empty table before it inserts the first row. A process that stops between that commit and the last one leaves an empty table, while the metadata still describes the earlier complete build.

Owned work:
- Build the new vectors beside the live table and switch in one transaction after each block has a vector. A failed or partial build leaves the live table and its metadata unchanged.
- A rebuild with fewer covered blocks, or with a fallback model in place of the configured one, is refused with the reason. An explicit option allows it, and the index metadata records that choice.
- A query against an index of another model never compares vectors of the two models. It reports the vector leg as degraded, under the rule of Group W.
- The index records the provider and the model that made the vectors, not only the configured name. The block metadata file switches with the table, or carries the same generation id, so a reader never joins two generations.
- A kept index never serves a deleted, withdrawn or quarantined block. Each hit passes the shared admission filter against the current workspace.

Acceptance:
- With an embedding provider that fails after the model change, the table and its metadata are equal before and after the call, and the call reports the failure to its caller. Mutation control: the drop before the build turns this test red.
- A provider that returns vectors for only a part of the blocks gives the same result.
- With no model change, a process that is killed after the first insert and before the switch leaves the earlier table, its rows and its metadata unchanged, and a query still gives vector hits. Mutation control: a commit between the drop and the inserts turns this test red.
- Positive control: a complete rebuild with the new model switches the table and serves vector hits.
- Blocks that were deleted from the workspace do not count as lost coverage.
- A block is deleted and the rebuild is then refused: the block is not in any result.
- A stop between the table switch and the metadata write leaves one consistent generation.

## Agent messages with a verified sender and quoted orders (2026-12-24)

Status: Proposed; implementation and validation pending. Based on recent research.

Today `mm send --from NAME` stores the name that the caller typed, and the governance record takes its actor from the same text. A message that claims an order of the operator is stored like any other message. A reader cannot separate a verified sender from a typed one, or an exact quote from a summary.

Owned work:
- The sender comes from the principal that the transport bound to the call, by the same rule as the proposer stamp. The typed name stays as a separate declared name. A bound caller that declares another name is refused. A call with no bound principal is stored as unverified and shown as unverified.
- Optional origin fields for a relayed order: origin class, exact words, time, and a reference to the source record. A message that sets the class "operator order" without all three others is refused with the reason.
- A resolver interface checks the exact words against a source record that the deployment supplies. The result is verified, mismatch or not checked. With no resolver the result is "not checked", never "verified".
- Add authenticated send and inbox operations to MCP and REST. Today only the local CLI has them, and it binds no principal. Verified means a checked credential: agents that share one credential are one sender. A state that these operations did not write is shown as unverified. `mm inbox` and the new operations show the sender state and the origin state beside each message. A message without the class whose text appears to claim an order gets a warning. The warning never blocks delivery.
- Old messages stay readable and are shown as unverified. No stored message is rewritten.
- A message is a pointer to an order, never an authorization. It stays quarantined for recall as today.

Acceptance:
- Two bound principals: a message from the first that declares the name of the second is refused. Mutation control: reading the typed name turns this test red.
- A local call without a bound principal is stored and shown as unverified on each surface.
- An operator order without words, time or reference is refused, one fixture for each field. Positive control: a complete one is stored.
- With a resolver, one changed character in the quote gives mismatch. A resolver that fails or times out gives not checked.
- A multi-line quote is read back with equal bytes from each store.
- `mismatch` and `not checked` are never reported as proof of an order. Mutation control: mapping either one to verified turns this test red.
- A message from an earlier version is listed with its bytes unchanged.
- The recall quarantine tests for agent messages stay green.

## Position is not identity in a rendered context (2026-12-21)

Status: Proposed; implementation and validation pending.

A context that is packed for a model numbers its parts. Such a number belongs to one prompt. It is no stable id of a record, no proof of time and no source.

Owned work:
- A rendered context keeps for each part the document, its version, the span, the order in the source and a mark where text was cut.
- An answer names records by their stored id. A number of the prompt is mapped back before it leaves the process.
- A part whose record was deleted, withdrawn or closed to the caller after the packing is not used, also when its number is still in the prompt.

Acceptance:
- Reordered and overlapping parts give the same citations. Mutation control: a citation by prompt number turns this test red.
- A changed tokenizer revision changes the packing and no citation.
- A summary of an older version of a record is shown as old, never as the record.
- A caller of one tenant never gets a part of another, and a deleted record is in no answer.

## Approved lessons about algorithms (2026-12-21)

Status: Proposed; implementation and validation pending.

A lesson about a reusable algorithm helps only when a reader can see where it holds. It lives in the present governed memory, with no new index and no new store.

Owned work:
- A lesson names its source, the contract it was checked against, the target, its status and its version.
- Recall shows a lesson that was not checked independently as a suggestion.
- A lesson is not given for another contract or target, or after it was withdrawn.
- Raw task texts of a held-out set, unpublished solutions and claims of general speed are refused when a lesson is proposed.

Acceptance:
- A lesson for another target or an older contract is not in the result. Mutation control: a match by title only turns this test red.
- A withdrawn lesson and a lesson closed to the caller are in no result.
- A planted overlap with a held-out set is found and the proposal is refused.

## Retrieval state on hosts with little memory (2026-12-21)

Status: Proposed; implementation and validation pending.

An optional local model provider shares the memory of the host with recall. Its caches are working state and never a source.

Owned work:
- The provider reports its memory through the present telemetry. The default install gets no accelerator, model or remote dependency.
- When the host refuses memory, recall falls back to the retrieval that the caller may use, or it refuses with the reason. A partial cache is never served as complete.
- A deletion or a withdrawal reaches the derived state of the provider as it reaches the index.

Acceptance:
- With the provider off, each result and each file is equal to a run without the feature.
- Under a fixed memory limit the run ends inside of it, and the result says which leg was left out.
- A stale or damaged cache is found and not used. Mutation control: a cache read without its check turns this test red.
- A deleted record is in no result after a restart of the provider.

## Policy check between filter and read during recall (2026-12-27, Proposed)

Status: Proposed; implementation and validation pending. Based on recent research.

**Owned work:** recall filters on metadata first (visibility, end of life, score) and reads the text later. Between the two steps a block can be deleted, compacted or lose its release. Before a text leaves recall, its policy is checked again on the same snapshot rule, and a handle that is no longer valid gives no text. After that, compare rows, columns and blocks for the metadata scan.

**Acceptance:**
- A test deletes, compacts and withdraws a block between filter and read. Its text is not returned. With the second check off, this test is red.
- Authorized results, ranking and the order of ties do not change, and the quarantine tests stay green.
- Bytes read, rebuild cost and p95 recall latency are reported for five selectivities.


## Retrieve proof references with revision and access checks (2026-12-29)

Status: Proposed; implementation and validation pending.

Priority P1. Existing priorities, holds and approval requirements remain in force.

Owned work: Extend existing retrieval and authorization checks for versioned references. Key a declaration by corpus, revision, namespace and statement identity. Return the cited source, assumptions and freshness with each authorized match. Keep retrieval separate from verification.

Acceptance: Test equal names at two revisions and a withdrawn dependency between ranking and read. Require the correct revision, no disclosure after withdrawal and explicit incomplete coverage if a requested reference is missing. Measure recall and p95 latency against existing retrieval.


## Keep failure retrieval separate from fresh training samples (2026-12-29)

Status: Proposed; implementation and validation pending. Based on recent research.

Priority P1. Existing priorities, holds and approval requirements remain in force. This proposed extension requires independent evaluation.

Owned work: Review existing access and withdrawal checks for versioned exercise records. Retain permitted training failures with task family, policy revision, checker identity and expiry. Exclude sealed evaluations, hidden test contents and withdrawn records from retrieval. Recheck permission on read.

Acceptance: Compare retrieval disabled with replay of eligible training summaries under equal budgets. Require zero cross-split returns in seeded controls. An old sample may inform task selection but cannot be relabeled as a fresh on-policy rollout. Measure stale hits and retrieval cost.


## Graph view in rings in `mm view`, and a graph answer that says when it is cut (2026-12-31)

Status: Proposed; implementation and validation pending.

Priority P2. Existing priorities, holds and approval requirements remain in force.

**Gap:** `mm view` prints a graph neighborhood as raw JSON, although each neighbor already carries its distance (`hop`). `GET /api/graph` returns at most 50 neighbors and does not say when there are more. An entity with 107 different direct neighbors shows 50 of them, so a picture of that answer would be wrong.

**Owned work, in this order:**

1. The graph answer gets a `truncated` field, as `GET /api/blocks` has, and names the limit that it used. The server asks for one neighbor more than the limit to find the cut. A request can name a higher limit, up to a fixed maximum.
2. `mm doctor` counts the edges whose source block is not served, grouped by source id (read only, for the operator). An importer that writes such edges becomes visible. The filter that hides these edges does not change, and the reply for a hidden entity stays equal to the reply for an unknown one.
3. The page draws the answer. The chosen entity is in the middle, and each ring is one step further away. A click on another entity makes it the middle; the nodes move along their circle and keep their order. The first two rings are open, and each outer ring shows its count until it is opened. When the answer was cut, a count reads "at least". The same content is available as a list by ring for keyboard and screen reader, and the movement is off when the system asks for less motion. The page uses packaged JavaScript only, with no new dependency.

**Acceptance:**

- An entity with 51 different direct neighbors returns 50 and `truncated: true`; one with 50 returns 50 and `truncated: false`. Mutation control: a server that asks for exactly 50 turns the first case red.
- On a fixture with a cycle and with two paths of different length, the ring of each node equals the shortest distance from an independent search.
- A cut answer is marked as cut on the page, in words, and no count in it is shown as complete. A limit above the maximum is refused.
- After the source block of an edge is deleted, the edge is in no ring and in no count of the page. With the filter off, this test is red.
- `mm doctor` reports three planted edges of a source that is not served, with their source id, and reports none on a clean graph. The graph file is unchanged byte for byte.
- The page passes under the present Content Security Policy and sends no request to another host.


## Repeated answers of the local model on doubtful items (2026-12-31)

Status: Proposed; implementation and validation pending.

Priority P2. It starts after the retrained `mind-mem-4b` passes its own acceptance. Existing priorities, holds and approval requirements remain in force.

**Owned work:** an optional mode, off by default, for the jobs in which the local model picks from a fixed set of answers. A doubtful item is asked several times with recorded seeds. A clear majority gives the answer. A split vote gives "not sure", and the item goes to review. The rule that calls an item doubtful, the number of votes and the majority are fixed before the test. Stored text never changes the weights of the model.

**Acceptance:**

- A sealed, labelled set compares one answer, votes on each item and votes on doubtful items only. The report gives the error rate of the given answers, the share of "not sure", the number of model calls and the p95 latency.
- The mode is kept only if the error rate falls by a margin that is fixed before the run, and the share of "not sure" stays under a limit that is fixed before the run.
- Each vote is stored with its seed and the hash of the model file, so a reviewer can see why an item was called "not sure".
- With the mode off, there is no extra model call and each result is unchanged.

## Measure whether short token patterns improve exact recall (2027-01-01)

Proposed research · P0 · NOT_RUN

Compare the existing model with a gated table learned from approved public training text using token pairs, triples and quadruples. Include no-table and shuffled-table controls. Test unseen API identifiers, near matches, collisions and contradictory recalled facts. Keep user records out of learned tables. Require the existing access, deletion and provenance checks to hold with the table enabled and disabled.

Retain the existing 95/95 evaluation as the decision criterion. Report bits per byte separately alongside table size, host bytes transferred and p95 latency. Reject any variant that exposes deleted or unauthorized content or only improves the auxiliary metric.
