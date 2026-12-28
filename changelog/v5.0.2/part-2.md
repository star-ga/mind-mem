### Known limitations — named here, scheduled for 5.1

Three residuals this release does not close. They are disclosed in the release
that creates or widens them rather than in the one that fixes them, because a
product whose thesis is receipted truth cannot let a receipt get less accurate
quietly.

**No config value is in the recall cache key.** `recall_cache.make_cache_key`
digests the query, namespace, limit, backend, `active_only`, the scoring
instant and the governed-ledger anchor — and nothing from `mind-mem.json`. So
editing `recall.rerank_depth` (or `cross_encoder.enabled`, or the fusion
weights) inside the cache TTL can be answered from an entry the *old* pipeline
produced, and the change appears to do nothing until the entry expires. The
corpus coordinate is handled: a governed write moves the anchor and the key
stops matching. The config coordinate is not. Until it is, clear the cache or
wait out the TTL when measuring a config change.

**`legs_ran` always includes `bm25`.** `recall_attestation.derive_legs` seeds
`ran` with the lexical leg unconditionally, on the reasoning that every recall
path resolves lexical matches. On a workspace configured with
`recall.backend: "vector"` — a pure dense `VectorBackend`, where no lexical leg
executes — that is an over-claim. Correcting it needs per-hit
`_retrieval_source` provenance that `VectorBackend` does not stamp today. The
Postgres recall backend is unaffected: it runs server-side BM25 alongside
pgvector, so the fused claim is accurate there.

**And that over-claim is now reachable more often than before.** The
attestation fix in this release stops the served surfaces attesting a leg that
did not run and stops the library entry under-claiming on dense paths; on a
vector workspace the receipt used to read `legs_ran=['bm25']` and now reads
`['bm25', 'hybrid', 'vector']`. Two doors that disagreed now agree, which is
the intended trade — but the residual `bm25` is named in more receipts than it
used to be, and saying so is what keeps the trade honest.

### Added — a paired scorecard, so a ranking change is measured rather than argued

Every retrieval fix can move ranking, and this project has shipped a silent
recall regression once. Two headline percentages cannot tell 4-vs-18 from
11-vs-11, so ranking work now has a gate to pass through first.

`benchmarks/compare_runs.py` gains a `paired` mode over two per-question
NDJSON runs: exact McNemar on `recall_any@k` and `recall_all@k`, a paired
sign test on MRR, and a bootstrap 95% CI on each mean difference, seeded from
a committed constant (`20260903`) that travels in the output — an interval
whose seed is not recorded is not reproducible. Both discordant directions
are reported always; there is no net. The statistics reuse
`mind_mem.bench.ab_stats.mcnemar_exact` rather than adding a second
implementation of the same exact binomial. The default baseline is the
committed `docs/benchmarks/2026-09-03-longmemeval-s-full-mind_mem-rep1.ndjson`,
so "did this move ranking?" has one fixed thing to be measured against, and
its numbers are pinned in the tests against an independent hand-computation.

`--require-identical` is the no-diff assertion at run-artifact level: exit 1
unless zero questions moved, in both directions, on every metric. Its scope
is the tested metrics at the tested `k`, so `benchmarks/ranking_identity.py`
adds the finer form the 5.0.2 hot-path work had to do by hand — the served
`(id, score)` list, in rank order, scores as `float.hex()` so a one-ULP drift
is a difference. Three ways such a check silently passes are closed by
construction: an empty-vs-empty comparison, a battery whose queries changed,
and a renamed field defaulting every row to the same value all raise instead
of reporting "identical".

Each new assertion was shown to go red under a mutation of the thing it
guards (12 of them), because a gate whose green cannot be turned red is not a
gate.

### Fixed — an out-of-band corpus write was served, and verify stayed green

The corpus is human-editable Markdown. A decision appended to
`decisions/DECISIONS.md` by hand — no receipt, no scope, `Status: active` —
was indexed, **served by recall**, and verified 7/7 green against a hash chain
of 0 rows and an evidence chain of 0 rows. `admissibility.is_admissible_status`
and `RECOGNISED_STATUSES` judge the status *string*, which was fine; nothing
asked whether the id had ever been admitted.

`mind-mem-verify` gains an `unanchored_blocks` row: every corpus id (the one
`corpus_registry.discover_corpus_files` walk) minus every id a write scope's
close record reports landing (`metadata["landed"]` — the existing ledger, not a
new field). Reported **always**, fatal under `--strict` (exit 10), because a
workspace written before close records existed carries a corpus that is
legitimately unanchored and must not be condemned by an upgrade.

`mm anchor` is the repair: one `admit_batch` scope on `IngestTier.RESTAMP`, a
*carrying* tier that mints no status, so anchoring preserves `active` and
cannot escalate anything. Reports by default; writes only with `--apply`. An
empty candidate set opens no scope — a receipt covering nothing authorises
nothing.

Two limits are named rather than left to be discovered: a close record caps its
inline id list, so a >256-block batch makes the answer an upper bound
(`truncated_scopes` says so); and the Markdown walk is blind on the `postgres`
and `encrypted` backends, where the row is recorded *absent* naming the backend
instead of reporting a corpus it never read as "all anchored". Withholding an
unanchored block at serve time is **not** in this release, and a test pins that.

### Fixed — chain truncation was invisible, and three ledgers never met

Deleting the two tail rows of `memory/hash_chain_v2.db` left
`verify_workspace` green: `hash_chain: 2 entries verified` where there had been
four, `evidence_chain: 4 entries verified`, `served_ledger: 2 rows verified`.
Emptying the table outright reported `hash_chain: 0 entries verified` — still
green. The link walk proves the rows that are *present* link correctly; the
last entry has no successor to bind it, and the database held nothing outside
itself to be compared against.

Two additions, using keys that already existed:

* **A head sidecar**, `memory/hash_chain_v2.head`, written on every
  `HashChainV2.append` and `import_jsonl` — the pattern `served_ledger`
  already shipped, including that an *absent* seal and a *blank* one are
  different facts. The comparison is unconditional: a seal with no rows left to
  name, and a seal that outlived its deleted database, are both convicted. A
  seal lagging the tail by exactly one row is admitted (the commit-then-seal
  crash window) and no removal can forge that state. Chains written before this
  release have no seal; they are reported absent (strict-fail) and sealed by
  their next admission rather than turned red on upgrade. The seal is written
  under the same `BEGIN IMMEDIATE` lock that orders commits, so concurrent
  processes cannot commit in one order and seal in another.
* **A `cross_ledger` row** reconciling the three: every close record's
  `admission_entry_id` resolves in the chain; the chain is never shorter than
  the admission rows it recorded (tolerating exactly one, the documented
  evidence-then-chain crash window, which the seal convicts instead); every
  served row's `index_anchor` resolves to a chain entry that still exists.
  Exit 11, distinct from a chain-integrity failure: every walk passed and the
  finding is only visible by joining them.

`memory/hash_chain_v2.head` joins `corpus_registry.LEDGER_FILES`, so a snapshot
cannot capture it and a restore cannot put it back — a rewound seal that agrees
with a rewound chain is worse than a rewound chain alone.

Both checks report their counts typed in `details` and distinguish "nothing
disagreed" from "nothing was compared": `searched`, `checked` and `sealed` are
separate from `ok`, because "0 entries verified" reported as green is the exact
failure shape being fixed. Each guard is proved by mutation — disable it, watch
the test go red, restore.

### Corrections to this changelog's own record

Commit `6a8854f`, whose message describes closing the governance enter and
leave halves, ALSO contains a 622-line rewrite of the file-lock primitive
(`mind_filelock.py` and its tests) that the message does not mention. Two changes
landed in the same window and the lock work was swept in. The code is correct
and was verified byte-identical to what its author signed off, but a reader of
that message would not know the concurrency primitive changed under it, so it
is named here rather than left for someone to discover from a diff.

### Fixed — stale-lock recovery on Windows

Breaking an abandoned lock unlinked the file while holding it open. POSIX
permits that; Windows does not, so a crashed holder's lock could never be
broken there and every waiter spun to its timeout. The unlink was not
incidental — it was arbitrated by the OS lock, and the alternative had been
measured at four overlaps in 4320 acquisitions — so the fix could not simply
reorder the close.

The winner of that arbitration now ADOPTS the file instead of removing it: it
truncates, writes its own pid, keeps the descriptor and the lock, and reports
the lock acquired rather than re-entering the create race. Losers see a live
pid on their next poll. This is stronger than what it replaces, not merely
portable, because the break winner no longer competes with every ordinary
waiter after breaking.

A companion change makes all three lock calls seek to one fixed offset first.
Windows locks byte ranges from the current file position, so a holder that had
written its pid was locking a different region than a breaker starting at zero,
and the two never contended. The guarantee the docstring claimed was therefore
already vacuous on Windows against a live holder, before any of this. That is a
pre-existing defect, and the docstrings now state per-platform only what has
been measured.

### Fixed — the Windows release wedge, measured and closed

The note that stood here said five of the six Windows failures in this area
were unexplained. CI run 33707752303 explained them: on every Windows row
`test_chain_concurrency` (five tests) and `test_served_ledger_concurrency` fail
with `LockTimeout (10.0s)` raised from `mind_filelock._acquire_file_lock` while
the holder is alive, after a handful of successful rounds, `exit_codes=(1, 1,
1)`. That is the release gap the module docstring had inferred from documented
Windows semantics and could not measure in-process: a waiter reading the
lockfile inside `_stale_identity` makes the holder's post-close unlink fail
with `ERROR_SHARING_VIOLATION`, the refusal was swallowed, and a lockfile
naming a live pid stayed on disk with nothing entitled to break it.

Closed by construction rather than by retrying the unlink: the holder now
overwrites its pid with a `released` sentinel while it still holds the OS lock
(so no breaker can be mid-adoption), then unlocks, closes and unlinks as
before. A refused unlink leaves a file every waiter reads as confirmed free,
and the existing break arbitration — the OS lock, taken by exactly one — adopts
it in place. Windows-only at runtime through one module constant; the POSIX
release path is byte-identical to 5.0.1. Proved on Linux by simulation in
`tests/test_filelock.py`: `os.unlink` refused for the lockfile the way Windows
refuses it, the wedge reproduced with the sentinel off (the positive control
and the mutation proof in one), the adoption with it on. "No wedge on Windows"
is still not written anywhere: a green Windows CI row is the measurement, and
this entry is only the mechanism.

### Fixed — CI red on the rows the local machine is not

* **The test-count authority was a property of the machine.** It ran
  `pytest --collect-only` with the CI selector, and collection drops any
  module whose module-level `importorskip` misses its extra: the local machine
  with every extra collected 11,726 on a commit the CI rows (which install
  `[test]` alone) collected 11,662 on, and `--fix` wrote the wrong number
  twice. The authority is now `scripts/alignment_authorities.static_test_count`
  — `def test_*` functions counted from source under pytest's own
  `python_files` / `python_classes` / `python_functions`, never importing a
  test module — so it is the same number everywhere; proven by hiding
  `psycopg` and `sqlite_vec` from the import system and requiring equality.
  Because that is a different quantity from a runner's count, every surface
  now says **test functions**, and `check_docs_alignment` refuses the retired
  "N tests" spelling at suite scale instead of renumbering it. The checker
  takes no injected count any more (no `--tests-collected`, no
  `tests_collected=`), which was the seam through which the badge once fed
  itself. Wired into `version-check` in `ci.yml` and gate (f) of the release
  workflow, with `fetch-depth: 0` so the two git-history authorities resolve.
* **`mind-mem-openapi` was never repointed** when the generator moved into the
  package (`src/mind_mem/spec/export_openapi.py`) to stop a cross-package
  import; the console script now targets it, the artifact stays at
  `sdk/spec/openapi.json`, and the reachability gate sees the module through
  the entry point. `mind-mem-connect` gained its entry point the same way.
* **Four Postgres restore tests predated the RESTORE seam** and called
  `store.restore()` under a proposal-scoped receipt — ambient authority the
  seam rightly refuses. They open the batch RESTORE scope
  `apply_engine.restore_snapshot` opens (one shared helper,
  `tests/_restore_scope.py`), keep every assertion, and each file gained a
  positive control that an ungated restore still raises and reverts nothing.
* **`tests/test_postgres_active_admission.py` failed instead of skipping**
  on rows without `psycopg` (fourteen `ModuleNotFoundError`s): the classes
  that render `psycopg.sql` now `importorskip` it through one fixture, and
  the `postgres backend` job runs them for real.
* **`auto_recall` was read by nothing** — the commit that claimed the wiring
  left `hooks/session-start.sh` uncommitted. The hook honours it now, and the
  gate executes the hook rather than grepping for the key.
* **The audit-ledger mutation twin was scheduler-dependent.** Its defeat
  mode only nulled the lock, so whether three unlocked writers forked the
  ledger depended on whether the OS interleaved "read tail, append" — one
  full-suite run produced 60 cleanly linking rows and a red twin. The
  control now forces every writer to resolve its tail before any writer
  appends (a barrier inside the unlocked section, defeat mode only), which
  is the property the evidence twin already had by construction.
* **A flag-off probe test was vacuous on one machine and wrong on another**:
  it asserted `caplog.records == []` against loggers that never propagate to
  root. It captures at `logging.Logger.handle` now, with a positive control.
* **`mind-mem-connect` could not write a config on Windows below 3.13**
  (`os.fchmod` does not exist there); **`apply_engine.restore_snapshot` raised
  `ValueError`** for a snapshot on another drive than the workspace; and one
  corpus test compared text to bytes across the platform's newline
  translation. All three fixed; the unexplained `DELETE /memories/<missing>`
  500 on Windows now logs its traceback so the next run names its cause.

### Fixed

* **The published model card claimed a tool count no revision ever had.** The
  card on the hub said the v4 weights know **84** MCP tools; `train/HF_MODEL_CARD_v4.md`
  said **96**. Two numbers for one fact, and both wrong. Applying the live
  counter's AST rule to the trained revision (`v4.1.1`) gives **83** distinct
  tools. The 84 was that revision's *registration* total — `recall` is
  registered in both `public.py` and `recall.py` and exposed once — and the
  same off-by-one produced v3.9's "81" and the "81 + 3 = 84" arithmetic the
  card then rounded to 96. The surface actually went 80 → 83 → 89 → 94 → 98 →
  102. Corrected in `train/HF_MODEL_CARD_v4.md`, `docs/mind-mem-4b-setup.md`
  and the `MM_TRAINED_ON_TOOLS` default in `train/build_model_card.py`.
  **The live hub card still says 84** and must be re-uploaded.
* **The README tests badge rendered green while stating a false number**
  (`9,366`; the CI selector collected 9,701 when this was found). A badge whose
  claim is false is a defect, not cosmetics. `docs/governance.md` advertised
  "7,500+ tests"; CLAUDE.md said "4000+" in two places. All four now come from
  one authority and are refreshed with
  `python3 scripts/check_docs_alignment.py --fix`.
* **Three docs undercounted the MCP-aware client surface** (8, actually 11):
  `copilot-cli`, `grok-build` and `vibe` gained MCP writers without
  `docs/api-reference.md`, `docs/setup.md` or `docs/client-integrations.md`
  noticing. The per-client format table gained the three missing rows.
* **Two live docs claimed an "89-tool surface"** in the hyphenated spelling
  that `scripts/count_mcp_tools.py --check-docs` cannot match, so that gate
  reported green over them for three releases. `docs/client-integrations.md`
  also said "16 AI coding clients" against a registry of 19.
* `docs/hf-mind-mem-4b-v2-README.md` now opens with a HISTORICAL banner; it
  documents the v2 weights against the v3.3.0 surface and read as current.
* **Four live docs described a CI matrix that is not the one CI runs.**
  `docs/faq.md`, `docs/development.md`, `docs/testing-guide.md` and
  `docs/ci-workflows.md` all enumerated Python "3.10, 3.12, 3.13, 3.14" —
  missing 3.11 since that row was added — and `docs/testing-guide.md` then
  derived "12 CI jobs" from its own short list. The `test` matrix is a full
  cross-product of 3 operating systems and 5 interpreters: **15** jobs, every
  version on every OS. `docs/ci-workflows.md` drew the grid with macOS and
  Windows running two of the four versions it listed, which was never true.
* **`docs/troubleshooting.md` told readers to look for a carve-out that was
  deliberately removed.** Its fix for a failing 3.14 row was "check the CI
  matrix for `allow-failure`"; no row is advisory any more, because a job that
  runs red while its run concludes `success` is a red row reading as a pass.
  It also still called 3.14 a pre-release.
* **`docs/ci-workflows.md` enumerated the workflow directory and got it wrong
  three ways**: it named a "Security Review" workflow that does not exist (the
  file is `security.yml`, "Supply-Chain Security"), gave Benchmark a push/PR
  trigger it lost when it went manual-only, and omitted `audit-pinned.yml` and
  `red-team.yml` entirely.
* **The model card advertised a "35-flag inventory" that matches no revision.**
  `ALL_V4_FLAGS` held **38** entries at the trained revision `v4.1.1` and holds
  **52** today. This is the 84-vs-96 tool count again in a different number: a
  figure asserted rather than measured, carried through four releases.
  Corrected in `train/HF_MODEL_CARD_v4.md`, `docs/mind-mem-4b-setup.md` and
  `CLAUDE.md` (which stated the live count, so it becomes 52, not 38).
* **`docs/mind-mem-4b-setup.md` quoted the wrong checkpoint's eval score.** It
  advertised **109/109** — the `v4.0.0-base` archive, two revisions back — for
  the weights `main` points at today, which score **133/133** (111 main probes
  plus 22 held out). The per-category table in the model card was already
  right; only the headline had drifted.
* **`docs/recompaction.md` advertised a module three lines longer than it is**
  (268 vs 265). The test count and the coverage figure beside it were both
  right, which is how the wrong one survived: nobody recomputes a number that
  sits next to two correct ones.
* **The README storage badge undersold the product.** It read "markdown |
  postgres" while `init_workspace.SUPPORTED_BACKENDS` has offered `encrypted`
  as a third `--backend` choice, with its own row in `docs/storage-backends.md`,
  since v3.0.0. A badge that understates is the same defect as one that
  overstates: it is a claim nothing checked.
* Three historical v4 entries credited an internal review tool by name. Design
  provenance does not belong in a public changelog; the entries now say the
  change was architecture-reviewed before landing, which is the fact a reader
  needs. No claim about any release changed.
* **`docs/status.md` filed a shipped capability as "not yet shipped".** Model
  provenance sat under "Experimental (in-tree, behind feature flags) — active
  development on local main" while `audit_model_tool`, `sign_model_tool` and
  `verify_model_tool` were registered unconditionally, counted in the 102 the
  README badge advertises, covered by 28 tests, and gated by their own
  `Audit Pinned Models` workflow. Moved to the implemented table.

### Added

* `scripts/check_docs_alignment.py` — recomputes every counted doc claim from
  its authority (pytest collection with CI's selector; the MCP tool registry
  live and at the trained revision; `hook_installer.AGENT_REGISTRY`;
  `mcp.resource(...)` registrations; `__version__`; `[project] dependencies`)
  and fails on any surface that disagrees, naming file, line, claimed value
  and true value. `--fix` rewrites the stale numbers. An authority that cannot
  be computed exits 2 rather than reporting an empty finding list, because a
  verifier that died is not a verifier that passed.
* Four more authorities behind that gate, each added after the surface it
  governs was found stale: the `test` job's `strategy.matrix` in
  `.github/workflows/ci.yml` (Python versions, operating systems, and the job
  count derived from their cross-product); the workflow directory itself, so
  the table in `docs/ci-workflows.md` cannot name a workflow that does not
  exist or omit one that does; `ALL_V4_FLAGS`, live and at the trained
  revision, by the same one-rule-two-revisions method the tool count uses; and
  the probe lists `train/eval_harness.py` and `train/eval_holdout.py` actually
  bench, so a published eval score cannot outrun its harness.
* The OS × Python grid in `docs/ci-workflows.md` is checked as a grid, not as
  prose: its header cells must be the matrix's Python versions, its rows must
  be the matrix's operating systems, and every row must be full — a partial
  cross-product is a finding. Two of these legs exist because mutating the doc
  back and watching the gate stay green showed the earlier line-oriented scan
  could not see either one.
* A module doc header of the form **Module:** *path* (N lines, M tests, ...) is now checked against
  the module and its test file, so a per-module fact cannot drift silently on
  the next edit.
* "Python 3.10+" — the single most-repeated claim in the docs, on nine live
  surfaces — is now held to `requires-python`, and "Python 3.10–3.14 supported"
  to the `Programming Language :: Python ::` classifiers. Both were correct and
  neither was checked; nine copies of a wrong minimum is nine users installing
  something that cannot run.
* The storage badge is held to `init_workspace.SUPPORTED_BACKENDS`, so the set
  of backends it advertises is the set `mind-mem-init --backend` accepts.
* A capability claim gets the same treatment as a count: nothing under an
  "Experimental" / "not yet shipped" heading in `docs/status.md` may name an
  MCP tool module whose tools are in the registry the tool badge counts.

