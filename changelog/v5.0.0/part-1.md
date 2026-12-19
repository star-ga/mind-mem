## [5.0.0] - 2026-09-01

### Removed

* **BREAKING: 47 modules deleted (14,711 LOC, plus 43 test files /
  11,911 LOC).** This entry originally said "44 modules, 13,594 LOC";
  both numbers were wrong and are corrected here rather than left to
  stand. Every one of them was restored in 5.0.1. A reachability
  audit found 49 modules under `src/mind_mem` -- roughly 15% of the package --
  that no product code imported: not from any other module, not from
  `__init__.py`, not from any of the 17 `console_scripts`, and not through any
  dynamic-import path. They could not execute in a running mind-mem.

  Those 49 resolved as 42 deleted, 2 relocated to `benchmarks/`, 1 wired
  (`ledger_anchor`, below), and 4 kept because a live benchmark consumer does
  import them. Deleting the 42 then orphaned 5 more whose only importers had
  just gone -- the sweep cascades -- and those 5 went in a second wave.

  Three of the 42 were then RESTORED: `self_update`, `usage_meter` and
  `check_version` were reachable all along, through two forms the scan could
  not see. `mm_cli` reaches the first two with `from mind_mem import X`, where
  the module is exactly the package root -- a form the scan's
  `startswith("mind_mem.")` test never matched -- and `ci.yml` runs
  `python src/mind_mem/check_version.py` by path, which no import graph
  contains. Both holes are closed in the gate. 44 removed in total.

  **Every one of them had tests** -- between 1 and 29 test files each,
  `v4/health.py` alone had 29. The suite was green and coverage looked healthy
  the entire time. That is the lesson worth carrying out of this release: test
  count says nothing about whether code is reachable, and a tested, wired-to-
  nothing subsystem is more expensive than no subsystem, because it looks
  maintained. The gate that now enforces this is
  `scripts/check_reachable_modules.py` ("no caller, no tick"), and this sweep
  is its first payout.

  Removed:

  `api.grpc_server`, `bootstrap_corpus`, `consensus_vote`, `core_export`,
  `error_codes`, `event_fanout`, `feature_gate`, `governance_raft`,
  `granularity_align`, `ingestion_pipeline`, `lint`, `lint_autofix`,
  `llm_noise_profile`, `maintenance_migrate`, `memory_mesh`, `mind_kernels`,
  `mrs`, `multi_modal`, `online_trainer`, `retrieval_trace`,
  `session_summarizer`, `smart_chunker`, `storage.sharded_pg`, `streaming`,
  `tenant_audit`, `tenant_kms`, `tracking`, `trajectory`,
  `turbo_quant`, `uncertainty_propagation`, `v4.backpressure`, `v4.block_kinds`,
  `v4.block_metadata`, `v4.cognitive_kernel`, `v4.embedding_pipeline`, `v4.health`,
  `v4.hnsw_kind_index`, `v4.kernels`, `v4.kind_summaries`, `v4.logging_context`,
  `v4.observability`, `v4.pq`, `v4.surprise_retrieval`, `v4.vocabulary`,

  Kept, and why, since "unreachable" was wrong for six of them:
  `bench.locomo_suite` and `bench.recompaction_bench` moved to `benchmarks/`
  (outside the wheel) rather than dying -- they are benchmark entry-point
  scripts, not product code, and they reproduce published numbers.
  `evidence_packer`, `iterative_recall`, `observation_compress` and
  `temporal_metadata` stay in `src/`: `benchmarks/locomo_judge.py`, the
  documented reproduce path for the published 73.8% LoCoMo figure, calls all
  four, so deleting them would have made a published number unreproducible.
  They now carry a `bench-support:` header saying so. And `entity_ingest`
  survived a near miss -- see Fixed.

  If you imported any module above directly, it is gone in 5.0.0 and there is
  no shim. `git revert` of the sweep commit restores the whole set.

### Added

* **External-ledger anchoring is reachable for the first time (`anchor_root`,
  `anchor_history`).** `ledger_anchor` shipped in v2.0.0rc1 and its docstring
  claimed an `anchor_history` MCP tool was "registered in mcp_server". It was
  not. Nothing imported the module, so the capability sat unreachable for three
  minor versions while its own tests passed -- the same defect class as the
  sweep above, in the one module that was worth wiring instead of deleting.

  Both tools now hang off the audit family beside `verify_merkle` /
  `verify_chain` / `list_evidence`, and are ACL-classified (`anchor_root` is
  admin: it appends to the trail; `anchor_history` is read-only). Registering
  without classifying would have left them unreachable a second way --
  `mcp_tool_observe` rejects any tool in neither `ADMIN_TOOLS` nor `USER_TOOLS`.

  `anchor_root` computes the Merkle root from the live index rather than
  accepting one from the caller: anchoring a caller-supplied root would anchor
  the caller's claim about the store, not the store's state, which is worth
  nothing against the adversary an anchor exists to catch. With no external
  poster wired the entry records `status="pending"`; an integrator wraps their
  poster around it and supplies `tx_hash` when it clears. MCP tool count:
  96 -> 98.

### Added

* **Content-provenance tags on block writes (T-001) — `ContentSource`
  ∈ `{agent, user, external}`.** Group E already records *who* wrote a
  block (`ActorId` / `ActorRole` / `SessionId` / `ToolId` / `Purpose`).
  This is the orthogonal axis: what class of source the *content itself*
  came from. The two can disagree, and the disagreement is the point — an
  agent faithfully recording a scraped page is `ActorRole: planner` **and**
  `ContentSource: external`, and only the second field says the text is
  untrusted.

  It is one more entry in the existing `PROVENANCE_FIELDS` map rather
  than a parallel mechanism, so every consumer of that map picks it up
  at once: `block_store` canonical field order, the `block_meta` sidecar
  (additive nullable column, idempotent `ALTER TABLE` for pre-existing
  DBs), `capture` / `propose_update` writes into `SIGNALS.md`, and
  surfacing through both the BM25 and FTS5 recall paths.

  Three rules follow from it being read as a trust signal, not a label:

  - **No default.** An omitted tag stays absent. Defaulting to `agent`
    would mint a trusted-looking claim on behalf of every legacy and
    lazy caller; absence is already the corpus's neutral, never-promoting
    state, so absent-and-explicit beats silently-assumed.
  - **Loud rejection.** `normalize_content_source` raises on any value
    outside the vocabulary instead of coercing to the nearest legal
    token, and there is no fuzzy matching — coercion in a trust field
    turns a typo into a trust decision. `propose_update` converts that
    into an error envelope and writes nothing; `capture` validates the
    whole batch *before* opening `SIGNALS.md`, so a refused tag cannot
    leave a truncated block behind.
  - **Fail-closed read.** `read_content_source` never raises: the corpus
    is hand-editable Markdown, so an out-of-vocabulary value reads back
    as `None` (unknown, therefore untrusted), never as a recognised
    class. Someone who can write the field can reach "unknown" or a real
    token, and nothing else.

  The tag **demotes only**. `ContentSource: external` joins the
  external-ingest rule in `provenance_class` (debiting the validity
  component) **when no operator role is present** — rule 1 matches
  `ActorRole: operator` first, so a block carrying both still scores
  `operator`. The guardrail path is ordered ahead of that rule, so the
  refusal is unconditional even though the score is not.
  ahead of the operator rule, so a crafted `ActorRole: operator` cannot
  launder a self-declared external payload into a trigger-bearing
  guardrail. `agent` and `user` deliberately change no classification:
  reading `user` as `operator` would hand a free trust promotion to
  whoever wrote the bytes, and the actor fields already answer "who".

  Named `ContentSource`, not `Source`: that field is already the
  importer's origin token (`Source: imported:slack`), matched by prefix
  in two modules that would silently change behaviour if it meant two
  things. Fully backward compatible — untagged blocks parse, render and
  recall byte-identically. (`tests/test_content_source_provenance.py`,
  47 tests.)

* **Novel-term gate (`mind_mem.novel_term_gate`) — the local-vs-source
  confidence signal for the client-side anticipation cache (Group J).**
  Serving a query out of a local bundle instead of the governed store is
  only safe while the local corpus can plausibly answer it. The gate is
  that check and nothing else: it returns a verdict on whether a
  local-cache hit may be served, or whether the caller must fall through.

  The rule is the one the roadmap specifies. Compute the novel-stem ratio
  — the fraction of the query's *distinct* stems absent from the cached
  corpus — and suppress the local hit when that ratio **exceeds** the
  configured threshold (default 0.45). "Exceeds" is strict, so a ratio
  sitting exactly on the threshold is served; that boundary is pinned by
  a test rather than left to a reader's guess. The ratio is only trusted
  once the corpus holds at least `min_corpus_stems` distinct stems
  (default 200), because below that floor it measures the accidents of a
  cold cache rather than the query.

  Both degenerate inputs resolve toward the store, never toward a blind
  hit: a corpus under the floor, and a query with no usable stems.
  Suppressing a good local hit costs one round-trip; serving a bad one
  puts wrong context in the window, so the asymmetry decides the default.

  Two details that the obvious implementation gets wrong. Stems come from
  the existing recall tokenizer (`_recall_tokenization.tokenize`) rather
  than a second tokenizer of its own — a gate that judged novelty in a
  different vocabulary than the cache is indexed under would be reasoning
  about stems the cache does not have. And text is NFC-normalised before
  tokenizing, so a decomposed and a precomposed spelling of the same word
  do not stem apart and read as novel purely because of how they were
  encoded. That the shared tokenizer drops non-Latin script entirely is
  marked in the source with its upgrade path: such a query yields no
  stems and therefore falls through to the store, which is the safe
  outcome, but the fix belongs in the tokenizer for the recall index and
  the gate together, not in the gate alone.

  Determinism is load-bearing here, so the module is a pure function of
  `(query, cached-context)`: no clock, no randomness, no I/O, no model
  call, stdlib only. Thresholds arrive as a frozen config validated at
  construction — the gate never reweights itself — which makes every
  verdict recomputable from what the retrieval log records.

  Nothing imports it yet. The anticipation-cache consumer is still open,
  and the gate ships ahead of it precisely because that consumer needs it
  to be safe; no existing recall path changes behaviour.
  (`tests/test_novel_term_gate.py`, 23 tests.)

### Security

* **Alert destinations are constrained (T-004).** `alerting.py` POSTs
  governance signals — contradiction payloads, block IDs, the absolute
  workspace path — to URLs read from `mind-mem.json`. That config is not
  reliably operator-authored: workspaces get cloned, shared, and
  committed. Any URL in it previously became an outbound request from
  the mind-mem host, which is both an exfiltration channel and an SSRF
  primitive against endpoints reachable only from that host.

  New `mind_mem.alert_urls` applies two layers. With no configuration at
  all, SSRF-shaped destinations are refused: loopback, link-local
  (169.254.0.0/16 — the cloud-metadata range), RFC1918, CGNAT,
  multicast, reserved and unspecified addresses, plus non-HTTP schemes
  and URLs embedding credentials. No legitimate SaaS webhook resolves
  there, so a correctly configured operator notices nothing. Setting
  `MIND_MEM_ALERT_URL_ALLOWLIST` additionally pins delivery to named
  hosts, and is authoritative when set — a publicly routable host that
  is not listed is refused. `MIND_MEM_ALERT_ALLOW_ANY=true` restores the
  previous behaviour for the genuine case of a self-hosted receiver on a
  private network.

  Destinations are checked at sink construction *and* immediately before
  every send: a name that resolved publicly when the sink was built can
  resolve into an internal range later. A resolve-then-connect gap
  remains — urllib resolves the name again — and is marked in the source
  with its upgrade path rather than left implicit.

  Two details worth naming because the obvious implementation gets them
  wrong: allowlist matching is label-wise, so `notexample.com` does not
  match an `example.com` entry the way `str.endswith` would allow; and
  CGNAT (100.64.0.0/10) is *not* `is_private` on every supported
  CPython, so it carries its own check instead of riding on that flag.

  Fixed alongside: the Slack branch of `get_alert_router` was not
  wrapped in `try`, so a single malformed `slack_webhook_url` raised out
  of router construction and denied every caller its LogSink too.

* **Rate-limit bucket keys no longer carry token material (N-12).** The
  sliding-window bucket was `token[-16:]`, putting a suffix of a live
  credential into the limiter's dict keys and from there into every log
  line, metric label and 429 diagnostic that echoes a bucket — and for a
  token shorter than 16 characters it returned the whole secret
  verbatim. The key is now `sha256(token)[:16]`, which identifies a
  client exactly as well and carries none of it.

* **OpenAPI schema is gated on a routable bind (N-13).** `/docs`,
  `/redoc` and `/openapi.json` were served unconditionally, handing an
  unauthenticated scanner a complete map of the admin surface. They now
  switch off once the server is authenticated *and* bound somewhere
  reachable. A loopback bind keeps them, `MIND_MEM_API_DOCS=on|off`
  overrides in either direction, and an unknown bind (`create_app`
  called directly by a test or an ASGI factory) keeps them, since
  silently losing the schema is the worse surprise.

* **The gRPC transport fails closed on a routable bind.** Closing the
  roadmap's "gRPC surface audit", which was gated on the REST changes
  settling. REST refuses to open a network port without authentication;
  this surface — which has *no* authentication to configure, no TLS, and
  reaches `approve`/`rollback` through `**kwargs` — would bind `0.0.0.0`
  for anyone who set `MIND_MEM_GRPC_HOST`, with only a source comment
  saying an operator "should" front it with TLS. The same mistake as
  REST, failing the opposite way. `_enforce_grpc_bind()` now refuses a
  non-loopback bind unless `MIND_MEM_GRPC_ALLOW_INSECURE_BIND=true`, and
  runs before `grpc` is imported so a refusal cannot leave a socket
  listening for the lifetime of the traceback.

  The other two REST items have no analogue here, checked rather than
  assumed: no rate-limit bucket and no token to leak into it, and no
  schema endpoint to gate.

* **Audit logs can be made append-only by the kernel, and say so
  honestly when they cannot (T-007).** The hash-chained ledger and the
  two forensic JSONL trails made tampering *detectable*; the OS-level
  append-only flag makes an in-place rewrite *refused by the kernel*. It
  raises the bar; it does not make tampering impossible, and must not be
  described as if it did: on Linux `CAP_LINUX_IMMUTABLE` clears the flag
  with `chattr -a`, and the `chflags` path sets `UF_APPEND`, a *user*
  flag the file's owner can clear unprivileged. The hash chain remains
  the guarantee; this is a second, weaker layer. Until now it was only
  an operator runbook (`docs/append-only-audit-logs.md`) with no code
  behind it. New `mind_mem.append_only` applies it —
  `chattr +a` on Linux, `chflags uappnd` on macOS/BSD.

  Setting it usually fails: it needs `CAP_LINUX_IMMUTABLE` (root) and a
  filesystem that implements it, which tmpfs, NFS and SMB do not, and
  Windows has no equivalent at all. So the entire contract is about the
  refusal. `ensure_append_only` reports `enforced=True` only after
  reading the file back and confirming it now refuses an in-place
  write; every other outcome returns a status that says
  `NOT append-only` and names the reason — prefixed `WARNING:` when an
  attempt was made and refused, unprefixed when the operator asked for
  `off`. A tool's exit code
  is explicitly not evidence — a shim called `chattr` on PATH, or an
  overlay that accepts the ioctl and drops it, both exit 0 — which is
  the same defect as the private key that printed `(private, 0600)`
  after a chmod the filesystem had refused, and is pinned by its own
  test. Windows is a clean no-op, not a crash.

  `MIND_MEM_AUDIT_APPEND_ONLY` selects `try` (default: attempt, report,
  never raise), `require` (fail closed — an unverifiable flag raises
  `AppendOnlyUnavailable`, so a deployment that must not run unhardened
  does not) or `off` (do not touch the file, and still report it as
  unprotected). A typo in that variable is refused rather than
  silently read as `off`.

  Capability is detected by probing — is `os.chflags` bound, is
  `chattr` on PATH — never by the platform name, because a FAT volume
  under Linux and an NFS mount under macOS both break that shortcut.
  The tests exercise the no-mechanism, refused and already-flagged
  paths on any runner as a non-root user, which is the case that
  *cannot* set the flag.

  Not called from the write paths, deliberately: an unprivileged
  service cannot set the flag, so a per-append call would only produce
  warnings. This is a privileged setup call for an installer or
  operator, and log rotation still follows the runbook. Its optional
  `create=` path opens `O_NOFOLLOW`: a dangling symlink at an audit
  path would otherwise be followed, and the caller would go on to
  harden and trust a file of someone else's choosing.

### Fixed

* **Apply-engine text-range ops could truncate a corpus file.**
  `insert_after_block` and `replace_range` were the last two `_op_*`
  handlers still committing with a raw `open(filepath, "w")` +
  `writelines`. That call truncates the destination the instant it
  opens it, so every failure between the truncate and the final flush
  — an unencodable byte in the patch, ENOSPC, a killed process — left
  the corpus file short or empty, and the pre-apply snapshot is the
  only thing that could have brought it back. Both now take
  `FileLock` over the whole read-modify-write and commit through
  `block_store._atomic_write` (temp file + `os.replace`), which is the
  same primitive `BlockStore.write_block` uses, so the destination is
  not opened for writing until a complete replacement file exists on
  the same filesystem. Reads in both handlers also pin
  `encoding="utf-8"` rather than inheriting the host locale.

  The regression test injects a real fault rather than a mock: a lone
  surrogate in the patch text is unencodable by every strict codec, so
  the encode raises partway through emitting the new content. Against
  the old implementation the file came back with the tail of the block
  gone; it now comes back byte-identical. `_safe_resolve` was already
  applied to both ops at the single `execute_op` entry point — the
  suite now pins that too, for `../` and for an in-workspace symlink
  pointing out.

* **Two tests asserted the runner rather than the product.**
  `test_unreadable_note_is_reported` intercepted `open()` by comparing
  path *strings*, but `VaultBridge.scan` realpaths its root — so on
  macOS, where the temp dir is `/var/...` and its realpath is
  `/private/var/...`, the interception never matched, the
  PermissionError was never raised, and the test failed on every macOS
  and Windows runner. It now compares `normcase(realpath(...))`.
  Verified by reproducing the same condition on Linux with a symlinked
  vault root, not by re-running the platform that already passed.

* **`tomllib` is 3.11+, but `requires-python` is `>=3.10`.** Two tests
  imported it bare and turned the 3.10 job red. New `tests/_toml_compat`
  resolves `tomllib` → `tomli` → `None`, `tomli` is installed on 3.10
  via the `test` extra so the assertions genuinely run there, and a
  vacuous `if pyproject.is_file():` guard — under which the assertions
  simply never executed and the test passed having checked nothing — now
  skips loudly instead.

### Added

* **Corroboration breadth as a maturity component (opt-in).**
  `maturity_score` counted *how many* incoming lineage edges a block had and
  never asked *where they came from*, so five edges asserted inside one
  repository during one campaign scored exactly like five arriving from five
  independent ones — closer to one observation restated than to five
  observations. Edges now carry provenance: `co_retrieval` gained an
  `origin_project` column (additive, idempotent, defaulted, so pre-existing
  rows stay legal and simply carry no provenance), `add_block_edge` records it,
  and `block_lineage.distinct_project_counts` counts the distinct projects
  among a block's incoming edges. `maturity_score` takes an optional
  `distinct_project_count`, saturating at `MATURITY_PROJECT_SATURATION = 3`
  because the signal is independence and independence saturates fast.
  `block_maturity` still imports nothing from `block_lineage` — breadth is
  caller-supplied, exactly as the edge count is, and the score stays stateless
  per block.

  A project is keyed on the **git common directory**, not the work-tree root:
  a linked work tree and its parent share an object store and are not
  independent observers, so keying on the root would have manufactured breadth
  that does not exist. Where the `git` binary is unavailable the same common
  directory is recovered by walking the filesystem, so one repository written
  from a git-having and a git-less host is not counted as two projects.
  Directories outside any repository key on the nearest ancestor holding a
  project marker (`pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`, …)
  rather than on the leaf, which would mint a project per subdirectory and per
  fresh scratch cwd; genuinely unresolvable paths share the `unknown` bucket,
  which under-counts. Under-counting is the direction preferred throughout, and
  every rung but one fails that way: an unmarked non-repository tree can still
  read two sibling directories as two projects. That residue is documented in
  `project_key` rather than claimed away — a signal asserting one-sidedness it
  does not have is worse than one that names its edge. Resolution is memoised
  and cannot raise into the write path.

* **`mind-mem-breadth-scan`** (`maturity_breadth_scan.scan_maturity_breadth`)
  reports what the breadth rebalance *would* do to a corpus — per-block and
  aggregate score deltas — strictly read-only, opening the index `mode=ro` and
  changing no default.

