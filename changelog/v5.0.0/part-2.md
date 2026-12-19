### Changed

* **Nothing on the default scoring path.** The breadth weight is taken out of
  the edge component's rather than added on top (`edge 0.35 / breadth 0.15`
  against `edge 0.5`), so the components still sum to exactly 1.0 and the final
  clamp stays inert; a fifth weight stacked on four would have made the clamp
  load-bearing and quietly compressed the existing components. Which profile
  applies is decided per call by whether the caller supplies breadth, so every
  existing call site scores exactly as before — verified across 12,030 input
  combinations against the pre-change implementation, compared on the float's
  bits, zero mismatches.

* `apply_min_maturity_filter` stays breadth-blind by design. It is a post-rank
  filter running after a pipeline that carries no lineage data; widening it to
  fetch provenance would turn it into a second query path. Operators who need
  corroboration-aware filtering inject a precomputed value into the `Maturity`
  field, the same escape hatch that already covers edge-aware filtering.

### Fixed

* **`validate.sh` now resolves an interpreter that can actually import
  `mind_mem`.** It forwarded to a bare `python3`, which is only correct when the
  first `python3` on PATH happens to be the interpreter the package is installed
  into. Where it is not, a workspace written by `init()` produced a `validate.sh`
  that could not run at all, exiting 1 with a bare `ModuleNotFoundError` on
  stderr — so a caller printing only stdout reported an empty reason. Resolution
  is now: `$MIND_MEM_PYTHON`, then the interpreter baked into the workspace copy
  at init time, then any `python3`/`python` on PATH that can import `mind_mem`,
  then the in-repo copy's sibling package via `PYTHONPATH`; failing all four it
  exits 127 naming `MIND_MEM_PYTHON` instead of failing obscurely. Running the
  workspace's `validate_py.py` directly is not an option — it uses
  package-relative imports.

### Added

* **`mind-mem-bench-ab report`** pools several `run` artifacts into one paired
  result, with per-tier and per-size-bucket breakdowns. Runs whose comparability
  signature differs are refused rather than averaged together, and the report
  carries its exclusions, pooled spend, and agent-inert tasks — a pooled delta
  without its exclusions overstates itself.

* **A pre-push identity guard** (`scripts/pre-push-hook.sh`). The pre-commit hook
  can only see the identity `git config` and the environment would supply; it is
  blind to `git commit --author="..."`. Push is where an identity becomes public
  and where the real commit objects exist, so that is where the *committed*
  identity is checked. It fails closed and only ever refuses — it never rewrites
  history.


### Removed — BREAKING (RA.0: one tier axis)

* **Three block-lifecycle tier ladders collapsed to one; the other two are
  deleted, not abstracted over.** `memory_tiers.MemoryTier` (WORKING → SHARED →
  LONG_TERM → VERIFIED) survives — it is the only ladder reachable from a real
  entry point, through `compaction.run_promotion_cycle`. Gone:
  `tiered_memory.py` (`Tier`, `decay`, `promote_candidates`, `tier_boost`),
  `tier_recall.py` (`apply_tier_boosts`, `resolve_tier_weights`, `_TIER_BOOST` —
  a hard copy of `MemoryTier`'s ordinals kept in lockstep by comment), and
  `v4/tier_memory.py` (`RecallTier` HOT/WARM/COLD, `block_recall_tier`). All
  three had zero importers in `src/` outside their own tests.

* **Consumers of the deleted `block_recall_tier` table go with it** rather than
  becoming permanently-degraded branches that read like features:
  `v4/eviction.py` (every policy was a query against it), `v4/consolidation_worker.py`
  (whose `plan_consolidation` was a dead duplicate of the `cognitive_forget` one
  that actually backs the MCP tool), `kernels.recent_first_kernel`, the
  `tier_memory` / `eviction` health probes, and the `tier_memory` /
  `eviction` / `consolidation_worker` feature flags. `KernelKind.RECENT_FIRST`
  remains as a routing name with no built-in strategy.

* **`retrieval.tier_boost` and `retrieval.tier_boost_weights` are gone.** Both
  are ignored if still present in `mind-mem.json`. Nothing to migrate: the boost
  had no importer, so it never reached a ranking. The multipliers were deleted
  rather than relocated — a tier that moves a recall score is a state transition
  acting on the ranking, and the RA.1 ruling routes tier promotion through a
  proposal that `approve_apply` executes.

### Added — the served-set ledger (RA.1), default OFF

* **`mind_mem.served_ledger`** — an append-only record of *what was served*, so
  an outcome can later be credited to a **run** rather than correlated against a
  query string. Opt in with `{"served_ledger": {"enabled": true}}`; absent is
  off, and only a literal `true` turns it on.

* **`run_id = sha256("MM_RUN_v1\0" ‖ query_hash ‖ served_digest ‖
  pipeline_hash)`** — no clock, no randomness, reusing
  `recall_digests.served_set_digest` rather than minting a second encoding of
  "the served set". Two amendments to the roadmap wording: the key is the
  **ordered** digest (an unordered set holds two answers under one key, which
  append-only cannot be consistent with), and it excludes **both** the scoring
  instant and the index anchor, so a `run_id` names THE ANSWER stably across
  days. A repeated `run_id` is legitimate; `seq` is the unique key.

* **Rows carry exactly nine fields** — `seq`, `prev_row_hash`, `run_id`,
  `query_hash`, `served_digest`, `ids`, `pipeline_hash`, `index_anchor`,
  `scoring_instant` — and no attestation, `degraded` marker, leg list, verdict
  or per-item score. The row hash is *derived*, never stored, so it cannot be
  rewritten alongside the row it covers; a head sidecar seals the final row,
  which no successor binds. `verify_served_chain` reads no clock and names the
  first row that cannot be trusted, telling a rewritten `prev_row_hash` apart
  from an edit to the row before it.

* **Written by `mcp/tools/recall._record_served_run`, strictly last** — after
  `recall()` has returned and the envelope is serialised. Every field is taken
  from the attestation the run already published, never re-resolved, so the two
  records join exactly. No block is written, so the store's admission gate is
  untouched.

* **The rail: nothing on the scoring path may read the ledger.** Serve counts
  are derivable from any served-set ledger; that is safe only while they cannot
  flow back into a ranking. Enforced four ways rather than by convention — a
  static import-closure walk, a fresh-interpreter `sys.modules` check, a ratchet
  pinning the ledger surface `_recall_core` already names, and a code-token scan
  that closes `importlib` and dotted attribute access. The ratchet normalises
  **every spelling** of an import (`import mind_mem.x`, `from mind_mem.x import
  y`, `from mind_mem import x`, `from .x import y`, `from . import x`,
  `from ..x import y`) at both laziness levels, because a rail that recognises
  five forms out of six is a signpost telling the sixth author where to walk. A
  meta-test feeds the walker source that *does* reach the ledger, in each form,
  and requires it to say so — every other check on this rail asserts an absence,
  and an absence is what a broken walker reports for free.

* **The row chain seals every field in the schema, derived from the schema.**
  The hashed fields were previously a hand-written list, and nothing asserted
  that the list equalled the declaration — so a tenth field could be declared,
  written to disk and read back while contributing to no hash. `to_row` and
  `from_row` are derived the same way: a hand-written argument list silently
  drops a field the author forgot to thread, leaving the value on disk and
  absent from every check that reads the object. `ids` is the one field the row
  hash does not name directly, and it is not an exception — `served_digest`
  commits to it, that digest is re-derived from the ids on every verification,
  and the digest is in the hash. A test parametrised over
  `dataclasses.fields(ServedRun)` edits each field on disk and requires the
  chain to break, so a field added without sealing it fails in the same commit
  that adds it.

* **What the chain proves, stated narrowly.** No row was altered or removed
  after it was written: a truncated tail fails against the head sidecar, an
  edited row against its successor's link. It does **not** prove completeness —
  an append that never happened leaves no gap to detect, so a run whose write
  failed is absent rather than visibly missing (the call site logs
  `served_ledger_append_failed` and returns the answer regardless, because an
  auxiliary record must not break recall). "Proof of what was served" is a claim
  about every row present, not a claim that every run has one.

* **Ruling recorded, and enforced:** `served` / `credited` do **not** buy tiers.
  `credited` writes `block_tier_meta.confirmations` only through a proposal, or
  the promotion is a `plan_consolidation` output that `approve_apply` executes —
  never a direct write, never automatic. Absence of credit must never demote. A
  test asserts the ledger cannot even name the ladder.

### Changed — BREAKING (attestation hashes)

* **The preimage tag is now `RECALL_ATTEST_v2`, and it binds the run's
  `scoring_instant` AND a rank-ordered `results_digest` of the served set.**
  The tag bump is itself breaking: `from_dict` rejects any other tag, so a
  record written under `RECALL_ATTEST_v1` does not load.
  Every previously-emitted `attestation_hash` changes, and
  `RecallAttestation.from_dict` **rejects** a dict that predates the field rather
  than reviving it into a record that would silently report itself internally
  inconsistent. Blast radius is small by construction: rail 2 means the
  attestation is never persisted — no block, index or audit-chain row holds an
  old hash — and no in-tree consumer gates on the value. Only a hash recorded
  out-of-band before this change is affected.

* **`HybridBackend.search` / `VectorBackend.search` / `query_index` /
  `apply_validity_gate` / `apply_trust_scores` / `load_calibration_weights` take
  a new keyword argument.** Duck-typed stand-ins for these that pin an exact
  signature need `**kwargs`. The documented `RecallBackend` plug-in ABC is
  **unchanged**.

### Fixed — recall determinism is now a claim we can defend

* **Recall is deterministic given `(corpus, config, scoring_instant)`** — the
  precise form of a claim that was previously stated unqualified and was false.
  Three clock reads sat on the scored path, none of them injected:

  - `date_score`'s recency ramp, called bare from the scan, FTS5 and vector legs;
  - `CalibrationManager._cutoff_date`'s rolling 30-day window, multiplied into
    every score whenever a calibration manager existed;
  - `resolve_time_reference`, which fell back to **naive local** `date.today()`
    behind the temporal *hard filter*. That one dropped blocks, so two hosts
    either side of local midnight served **different sets** from an identical
    corpus — measured at UTC-11 vs UTC vs UTC+14.

  Two more were found while fixing those: the validity gate — named in the spec
  as part of the clock-free core — reached the same rolling window through
  `provenance_class`, and both of `query_index`'s fallbacks dropped the instant
  on the way to `recall()`.

* **New `mind_mem.scoring_instant`** — one UTC **date**, resolved once at the
  boundary and threaded into every recency term. A date, not a timestamp,
  because the underlying math is already day-granular: stable for a whole day,
  cheap to record, replayable by hand, and it cannot churn the attestation hash
  the way second resolution would. `recall(..., scoring_instant=None)` still
  means today-in-UTC — never local time.

* **Recency is preserved, not removed.** The fix is a seam. Recency ranking is
  load-bearing for a coding agent; what changed is that it is now a *named
  input* instead of a hidden clock read.

* **The recall attestation can now tell two different answers apart.** Its rail
  3 promised "no wall-clock in the preimage" — true of the record, false of the
  run it attested. Two runs of the same corpus and query that ranked
  differently, or served *entirely different blocks*, produced one identical
  hash, because the preimage described the result set only by its
  `result_count`. Binding the resolved instant closes that, and makes an
  attested run replayable by passing its date back to `recall()`. Known limit,
  now closed rather than merely documented: cardinality was once the only
  set-shaped field, and the structural fix — a served-ids-in-rank-order digest
  (roadmap RA.1) — is what `results_digest` now is. `from_dict` requires
  `scoring_instant`, `results_digest` and `query_hash` together, so a record
  missing any of them is refused rather than revived into one that would report
  itself internally consistent while describing a different result set.

* **`scoring_instant` is part of the recall cache key**, so two instants are
  two different answers rather than one served under the other's attestation.

### Added

* `recall(..., scoring_instant=)` on the Python API, the MCP `recall` tool
  (ISO-8601 `YYYY-MM-DD`), and the recall envelope, which now surfaces the
  resolved instant for replay.
* `tests/test_recall_determinism.py` and
  `tests/test_recall_attestation_completeness.py` — the structural guards: the
  core completes with every scoring clock raising; rankings are byte-identical
  across UTC-11/UTC/UTC+14 and across a six-month wall-clock move; two
  differently-ordered runs hash differently; an attested instant replays.

### Docs

* Corrected the false-green determinism note in `ROADMAP.md` (Group RA). It had
  declared the question closed on the strength of "`date_score` is already
  UTC-normalised and injectable" — true, but injectable is not injected — while
  pointing at a maintenance module that is not on the recall path and never
  naming the one genuinely naive-local read that was.
* `README.md`, the `recall` facade, and `calibration`'s reproducibility note now
  state the claim in its precise form.

### Added — task frames + the dead-end registry (additive, opt-in, default-off)

* **`[TF-...]` TASK-FRAME blocks + `resume_brief()`.** A frame records what a
  multi-session task *is*, what has been tried, what is currently believed and
  what remains, so session N+1 opens with a brief instead of re-deriving
  context. `resume_brief(workspace)` returns that brief for the active frame —
  the live frame with the highest block ID, read off the ID and never off a
  clock. Surfaced as a Python API, the MCP tool `resume_brief`, and `mm resume`.

* **`[DE-...]` DEAD-END blocks + a deterministic overlap warning.** Negative
  action-space memory: an approach that was tried, why it failed, and an
  evidence handle. A dead end declares `Trigger*` fields parsed by *exactly* the
  code a `[GR-...]` guardrail uses (`guardrail_patterns`), and a frame declares
  the matching `Approach*` fields; `dead_ends.match_dead_ends(frame, dead_ends)`
  is a pure function of those two arguments — no clock, no model, no learned
  score, no ranking signal. AND across declared dimensions, OR within one,
  fail-closed on an empty trigger or an empty surface. Same inputs render
  byte-identical output across processes, hash seeds, timezones and locales.

* **A dead end warns; it never blocks.** Firing attaches a warning carrying the
  reason, the evidence handle and which declared dimensions matched. Nothing
  refuses an action, filters a plan or changes an exit code — `mm resume` exits
  `0` with warnings present. Stated in the docstrings and covered by tests.

* **New MCP tools (95 → 97), both `USER_TOOLS` and read-only:** `resume_brief`
  and `check_dead_ends` (the about-to-act check, mirroring `check_guardrails`).

* **New CLI subcommands:** `mm resume [--frame TF-...] [--json]` and
  `mm dead-ends [--tool/--command/--intent/--path]`.

* **Configuration** under `recall.frames` — `enabled` (kill switch for the
  warning channel only), `max_warnings` (hard cap 20), `frame_sources`,
  `dead_end_sources`. Absent config means default sources; a workspace with no
  `frames/` directory behaves exactly as before.

* **Provenance-restricted.** A frame steers an agent's next session and a dead
  end steers it away from an action, so both are injection primitives: a block
  carrying external-ingest / imported provenance may never mint either. The
  refusal is `guardrails.guardrail_provenance_refusal`, shared verbatim, so the
  two threat models cannot drift.

* **Read-only, no new write path.** Nothing in `frame_fields.py`,
  `task_frames.py`, `dead_ends.py`, `resume_brief.py` or
  `mcp/tools/frames.py` writes. Authoring
  is the existing `propose_update` → `approve_apply` route. **Known gap:**
  `approve_apply`'s `append_block` resolves a block's canonical file through
  `_BLOCK_PREFIX_MAP` in `block_store.py`, which has no `TF` / `DE` entry, so
  the governed route refuses these prefixes today — the same position `[GR-...]`
  guardrails ship in. Adding the two entries lights it up with no change to any
  module here. Documented in `docs/task-frames.md` §Governance.

* Docs: `docs/task-frames.md`.

### Added — `mm review`, batch approval for the HITL queue (MINOR)

* **`mm review`** — the proposal queue with its **pre-apply diff**, provenance,
  governance-chain status and staleness flags **inline**, plus batch
  approve/reject. `mm review` (list) · `--show ID` (detail) · `-i` (keyboard
  session) · `--approve IDS` / `--reject IDS --reason TEXT`. `--json` on all of
  them. Full guide: `docs/review.md`; flags in `docs/cli-reference.md`.

* **The friction it removes.** There was no verb that listed pending proposals
  at all — `scan()` counts SIGNALS, `approve_apply` needs an id nothing hands
  you — and no way to see a proposal's diff before applying it: the apply engine
  generates one, but only *after* a successful apply, into the receipt.
  Measured, one approval cost ~316 keystrokes across five commands. Reviewing
  and approving 30 proposals now measures **17.3 s end to end**, of which the
  review surface itself is 1.7 s and the apply engine is the rest.

* **Front end, never a second write path.** Approvals leave through
  `approve_apply`, rejections through `reject_proposal` — same contradiction
  check, snapshot, receipt, cache invalidation and rate limit. An AST guard
  (`tests/test_review_no_autoapprove.py`) fails the build if a governed call
  appears outside its single choke point.

* **No auto-approve path at any risk level.** Not for `Risk: low`, not for a
  trusted source, not unattended. A `ReviewDecision` cannot be constructed
  without an `origin` in `{keypress, cli-flag, stdin}`, and the review modules
  never branch on risk at all — both enforced by AST scan, plus a behavioural
  test that an undecided proposal is left staged.

* **Atomicity is per proposal.** If 7 of 30 fails, 1-6 stay applied, 8-30 still
  run, and 7 is reported with its reason.

* **The metric is published**: median proposal age at approval (with its
  `coverage` — an unknown age renders `?`, never `0s`) and proposals/minute.

* **The pre-apply diff is computed by the production op executors** replayed
  against a temporary sandbox copy, under an admission opened on the *sandbox's*
  gate — never the workspace's, so previewing adds no governance-chain entry.

* **Known ceiling, reported not bypassed:** `apply_engine.check_no_touch_window`
  is a hard-coded 10-minute rate limit since the last successful apply, so 30
  serial approvals means 29 x 10 min of enforced waiting. `mm review` surfaces
  it as a per-proposal `No-touch window: …` failure and as a listing blocker.
  Approving is also admin-scope (`MIND_MEM_SCOPE=admin`); `mm review` reports
  the scope and never elevates it.

* No new MCP tools — the tool count is unchanged.

### Fixed — adversarial pass over both surfaces

Six defects found by driving the two features against real workspaces rather
than by re-reading them. Each was reproduced first, then fixed.

* **A failed preview no longer ends a review session.** `preview_diff`
  documented "never raises" but contained `OSError` / `ValueError` only, and the
  governance gate raises `GovernanceBypassError` — a bare `Exception` subclass —
  on spec drift and on an admission that will not resolve in the hash chain. One
  such proposal propagated out of `mm review -i` and discarded every decision
  staged before it. Containment is now by kind of failure; the proposal is
  marked `(unavailable: <type>: <reason>)` and the session continues.

* **Governance blockers are reported before the operator spends decisions.**
  `queue_health` was computed on every run and rendered only in the listing, so
  an operator in `-i` pressed thirty keys and only then learned that
  twenty-nine applies were rate-limited or scope-denied. The banner now precedes
  the keyboard session and a `--approve` / `--reject` batch. `mm review` still
  works around none of these gates.

* **The published `proposals/minute` now covers the operator's session.** It
  measured the governed applies alone — the apply engine's throughput reported
  as approval throughput. The denominator runs from the top of the invocation
  through the last apply, and both spans are printed (`over Xs of operator
  session, Ys applying`) so the number cannot be quoted out of context.
  `run_batch(..., session_started=)` is optional; omitted, behaviour is
  unchanged.

* **A proposal-supplied path can no longer escape the workspace into the review
  panel.** `FilesTouched` is attacker-influenced and the preview *reads* every
  path it names; containment split on `/` alone, so `..\..\etc` passed. It is
  now checked on both separators.

* **A refused frame or dead end is named instead of vanishing.** A malformed
  block was skipped with a `stderr` log line while `mm resume` printed `No
  active task frame.` on stdout and `--json` emitted `{"frame_id": ""}` — so an
  agent reading stdout concluded the workspace held no continuity and re-derived
  its context, which is the exact cost the feature exists to remove. One
  mistyped step status did it. `resume_brief`, `check_dead_ends`, `mm resume`
  and `mm dead-ends` now all carry `rejected` (block id, source file, reason).

* **Truncated dead-end warnings are counted.** `max_warnings` trimmed the list
  and published the count *after* trimming, so six firing dead ends and five
  rendered identically — negative memory disappearing quietly, which leaves the
  reader with positive evidence of absence. Briefs now carry `dead_end_total` /
  `dead_ends_elided` and the MCP/CLI payloads carry `total_matched` / `elided`.
  `enabled: false` still silences the channel but still reports what fired.

* Determinism re-verified after the change: identical digests across five
  processes, five `PYTHONHASHSEED` values, three timezones spanning 25 hours and
  two locales, on both a clean corpus and one carrying a refused block.

* Corrected in `docs/task-frames.md`: opening the governed write route for `TF`
  / `DE` needs an entry in `block_store._BLOCK_PREFIX_MAP` **and** one in
  `corpus_registry.SNAPSHOT_DIRS` — `frames/` is outside the rollback snapshot
  scope, so the prefix map alone would produce applied, receipted frame writes
  that `rollback_proposal` cannot restore.

