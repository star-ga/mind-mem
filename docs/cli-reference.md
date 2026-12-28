# CLI Reference

The `mm` command is the unified MIND-Mem CLI for non-MCP agents.

## Command index

Every verb `mm` accepts, with the parser's own help text. **Generated** from
`mind_mem.mm_cli.build_parser()` — `tests/test_docs_alignment.py::TestGeneratedCliVerbIndex`
fails the build if this table and the parser disagree, so a new verb documents
itself or does not land. Hand-maintenance is what let 32 of 51 verbs go
unlisted, `mm bind` among them — the command the governance gate names in
every drift refusal.

The sections below this index cover the frequently-used verbs in depth.

<!-- BEGIN GENERATED: cli-verb-index — regenerate with tests/test_docs_alignment.py -->
| Command | What it does |
| --- | --- |
| `mm recall` | Search memory and print JSON results. |
| `mm abstention-eval` | Measure whether computed abstention separates present from absent answers on this workspace. |
| `mm context` | Recall + token-budget pack into a context snippet (JSON). |
| `mm inject` | Render a context snippet in the format a specific agent expects. |
| `mm resume` | Print the resume brief for the active task frame, with dead-end warnings. |
| `mm resume-on-start` | Print the active task frame's resume brief, data-framed, for a SessionStart hook. Takes no query and exits 0, but for a store that cannot start. |
| `mm dead-ends` | List recorded dead ends (JSON), optionally filtered by an about-to-happen action. |
| `mm review` | Batch-review the HITL proposal queue: diff, evidence, approve/reject. |
| `mm seal` | Check the sealed files of a workspace against their list, or accept them as they are. |
| `mm record-integrity` | Read-only survey of days and ids where a stored record shows signs of having been replaced. |
| `mm wal-replay` | Settle pending WAL entries and undo journals (under the apply locks) |
| `mm wal-status` | Show pending entries |
| `mm wal-resolve` | Settle one refused WAL entry |
| `mm apply-undo` | Retry the pending undo of a failed apply |
| `mm status` | Print workspace status as JSON. |
| `mm trust` | Take a folder as a workspace of yours, so that mm serves it as the current folder. |
| `mm index` | Regenerate index.md (hierarchical, by category/kind) + log.md (chronological) from the block corpus. |
| `mm usage` | Model-call token counts per day (local ledger; no egress). |
| `mm tool-run` | Run a command; keep its large output out of context, print a summary+handle. Keys and passwords of a known shape are masked. |
| `mm tool-recall` | Print the full stored output for a tool-run handle. |
| `mm migrate-store` | Migrate the workspace block corpus between storage backends. |
| `mm migrate` | Run a workspace layout migration. |
| `mm lint` | Report deterministic corpus defects; --fix stages one repair proposal. |
| `mm detect` | Auto-detect installed AI coding clients for this workspace. |
| `mm install` | Configure mind-mem for one named AI coding client. |
| `mm install-all` | Auto-detect + configure every installed AI coding client. |
| `mm uninstall-all` | Remove the mind-mem MCP entry, hooks and instructions from every detected (or named) AI client; the rest is kept. |
| `mm install-model` | Download `mind-mem-4b` GGUF (~2.7 GB) from HuggingFace and import into Ollama as `mind-mem:4b`. Idempotent. |
| `mm doctor` | Diagnose workspace state (block-store parity, recall-log schema drift) and close store files that other accounts can open. Add --rebuild-cache or --migrate-recall-log to repair the rest. |
| `mm token` | Federation/HTTP transport token management (rotation primitive). |
| `mm import` | Import memory from another system into the corpus (local dumps and note directories). |
| `mm kinds` | v4 block-kind taxonomy (requires v4.block_kinds in mind-mem.json). |
| `mm vault` | Vault sync subcommands. |
| `mm lineage` | Block-lineage subcommands (v3.11.0 typed edges + v3.12 staleness). |
| `mm skill` | Agent skills: install the bundled CLI user-manual skill, and self-improving skill optimization. |
| `mm serve` | Launch the mind-mem REST API server (requires mind-mem[api]). |
| `mm http-serve` | Launch the v3.9 stdlib HTTP transport (zero dependencies; minimal endpoint surface). |
| `mm view` | Launch a read-only local viewer for admitted memory and graph data. |
| `mm daemon` | Launch the v3.9 background daemon — runs configured jobs on internal intervals. |
| `mm inbox-watch` | Watch an inbox directory; route files by extension into the workspace. |
| `mm ingest-serve` | Serve POST /ingest and drain accepted events into QUARANTINED blocks. Requires v4.ingest_serve in mind-mem.json; off by default. |
| `mm send` | Send a message to another agent (writes an MSG- block to shared memory). |
| `mm inbox` | Read agent messages addressed to you (recall over MSG- blocks). |
| `mm graph-backfill` | Extract typed relations from a corpus slice into staged SIGNALS.md proposals. Dry-run by default: prints edges-per-block + predicate histogram (the yield measurement). |
| `mm graph-answer` | Answer about an entity using ONLY the k-hop subgraph of governed edges: every claim cites its edge and provenance block, and what the graph does not contain is listed explicitly. |
| `mm pipeline-status` | Show current extractor pipeline hash + count of dirty (re-extract) blocks. |
| `mm accountability` | RA.2 retrieval accountability: precision (credited/served per intent) and waste (admitted blocks with no serve evidence). Derived views, recomputed on every call and never stored. |
| `mm dashboard` | RA.5 lifecycle-tier dashboard: the one MemoryTier ladder crossed with retention class, the served-set ledger's chain verdict, and RA.2's precision / waste / serve counts. Read-only; exits 1 on a broken chain. |
| `mm replay-check` | Check a recall attestation against the served-set ledger: same run id, and the recorded id count agrees with the attested result_count. Exits 1 unless the ledger corroborates it. |
| `mm audit-model` | Static security scan of a local model checkpoint. Flags remote-code hooks, unsafe pickle, tokenizer injection. Outputs SHA-256 manifest. |
| `mm sign-model` | Sign every file in a local model checkpoint with ML-DSA-87 and SLH-DSA-SHAKE-256s. Writes MODEL_MANIFEST.txt, MODEL_SIGNATURE.json and MODEL_PUBKEY.json. |
| `mm verify-model` | Verify a signed checkpoint: the files, the manifest and both signatures (ML-DSA-87 and SLH-DSA-SHAKE-256s). Returns nonzero unless both are valid. An Ed25519 signature is retired, never a pass. |
| `mm gate` | Load-gate registry that tracks which local checkpoints have been audited. Three sub-commands: check, list, remove. |
| `mm bind` | Attest the current mind-mem.json by writing .spec_binding.json. Until this runs, GovernanceGate's spec-hash check is inert and config tampering is not detected. Exits 3 on drift unless --rebind. |
| `mm config` | Read/write mind-mem.json. `config set` writes the key and re-attests .spec_binding.json in one step, so a setting change is not read back by GovernanceGate as config tampering. |
| `mm audit-pinned` | Run the seven-check audit (and optional two-signature verify) on every entry in audit_pinned_models of mind-mem.json. Designed for release CI — non-zero exit on any HIGH finding or verify failure. |
| `mm anchor` | Report corpus blocks that no write scope ever landed, and (with --apply) admit them under a restamp batch. The repair for the unanchored_blocks row of `mind-mem-verify`; content is rewritten unchanged and no status is minted, so anchoring cannot escalate a block. It also lists, and with --removals writes, the row of a delete that ended before it was recorded. |
| `mm chain` | Evidence-chain damage census and re-anchor recovery. A store whose links are broken loads zero records, so `mind-mem-verify` can only say 'compromised'; `survey` says how much and where, and `recover` seals the damaged history and starts a new segment anchored to its sha256. No stored hash is ever rewritten. Subcommands: survey, verify-archive, witness, recover. |
| `mm mic` | MIND IR graph serialization (mic@2 text + mic-b binary). Subcommands: convert, inspect. |
| `mm inspect` | Print full block fields and provenance tree for a block ID. |
| `mm explain` | Show per-stage retrieval scores (BM25 → vector → RRF → rerank) for a query. |
| `mm trace` | Display recent MCP tool calls parsed from structured JSON logs. |
| `mm export` | Deterministic compliance bundle over the admitted corpus. Two runs over an unchanged corpus produce byte-identical output. |
| `mm receipt` | Capture and verify bounded local served-ledger evidence. |
| `mm recompact` | Build a bounded similarity-cluster recompaction proposal (dry-run by default). |
| `mm compliance` | Redaction detectors, the pre-write screening door, and the provenance policy. |
| `mm self-update` | Check PyPI for a newer mind-mem and upgrade this install. |
<!-- END GENERATED: cli-verb-index -->

## Global options

```
mm --help
```

All commands read the workspace from the `MIND_MEM_WORKSPACE` environment variable
(an absolute path), else from the current working directory. A current folder that holds
a workspace is served only when you took it as yours: `mind-mem-init` does that for the
folder that it creates, and `mm trust` for one that is there already, for example a folder
that came with a repository. Otherwise the command names the folder, reads nothing of it
and exits 1. The list is in `~/.mind-mem/workspaces/`; `mm trust --remove <folder>` takes a
folder off it.

### Qdrant migration import

The Qdrant adapter is the only endpoint-backed migration path currently
implemented. It is explicitly invoked with an endpoint and collection; the
endpoint must be `http` or `https`, and an API key is read only from the named
environment variable. Points are read with bounded, read-only scroll pages,
the declared payload text field is mapped to quarantined `IMP-` blocks, and
the normal release approval remains required:

```bash
mm import --from qdrant --endpoint https://qdrant.example \
  --collection agent_memory --api-key-env QDRANT_API_KEY
```

Use `--text-field` when the collection stores text under a different payload
key. `--page-size`, `--max-pages`, `--max-records`,
`--max-response-bytes`, and `--max-total-response-bytes` bound the export;
`--timeout` bounds each HTTP request. Pinecone and
Weaviate endpoint importers remain open and are refused as deferred systems.

## Local retrieval receipts

Capture the current nonempty served ledger and its head to a new file:

```bash
mm receipt export --out served-receipt.json
mm receipt verify --input served-receipt.json
```

Export refuses an existing destination or symlink. Defaults bound the source
to 8 MiB and 100,000 rows; verification reads at most 12 MiB. The verifier also
accepts `--stdin` instead of `--input`. Use
`--expected-manifest-sha256 <retained-digest>` when checking against a manifest
digest retained independently of the package.

A successful verification establishes internal consistency of this local
snapshot, including supported V1/V2 row hashes. It does not establish issuer
trust, portable occurrence identity, an external anchor or an independent
witness. The package contains recorded IDs and hashes, so handle it according
to the workspace's disclosure policy. See the
[receipt contract](specs/retrieval-receipt-contract.md) for the exact scope.

---

## Core commands

### `mm recall <query>`

Search memory using BM25 and return ranked JSON results.

```
mm recall "authentication strategy" --limit 5 --active-only
```

| Flag | Default | Description |
|------|---------|-------------|
| `--limit N` | 10 | Maximum results |
| `--active-only` | off | Restrict to active blocks |
| `--kernel NAME` | off | Route through a v4 cognitive-kernel strategy instead of plain recall (5.0.1) |
| `--intended-use USE` | off | Print the hits plus an `abstention` verdict (`act` / `proceed_with_caution` / `do_not_act`) for `summary`, `answer` or `governed_write`; see [computed abstention](computed-abstention.md) |

`--kernel` takes one of `default`, `surprise_weighted`, `lineage_first`,
`contradicts_first`, `graph_walk` and requires
`"v4": {"cognitive_kernel": {"enabled": true}}` in `mind-mem.json`. Omit it and
recall behaves exactly as before — no feature flag is even read. Kernel hits
pass the same admission gate as recall, so a quarantined block reached through
the lineage graph is withheld and counted under `withheld`.

Add `--receipt-envelope` when a machine consumer needs the existing serving
receipt on stdout:

```bash
mm recall "authentication strategy" --receipt-envelope
```

The opt-in JSON object has `result`, `ranked_recall_evidence`, and
`projection`. The evidence field carries the receipt already attached by the
serving path; it is `unproven` when that receipt is missing, degraded, or could
not be recorded. The projection reports `final_included_ids` and any dropped
IDs. It does not seal packed context or rendered agent text, and it makes no
additional claim for custom or vector execution. Without the flag, `mm recall`
continues to print its existing JSON list.

With `--intended-use USE` the output becomes an object — `query`, `count`,
`results`, `abstention`, `attestation` — instead of the bare list, and the verdict
is recorded against the run so `report_outcome` can score it. The default output is
unchanged, and the workspace-wide `recall.abstention.enabled` switch deliberately
does not apply here (a script parsing the list must never see its shape change by
configuration). The flag is exclusive with `--receipt-envelope` and `--kernel`.

```bash
mm recall "authentication strategy" --intended-use governed_write
```

### `mm abstention-eval --labelled FILE`

Run the falsification experiment for [computed abstention](computed-abstention.md)
on this workspace: serve labelled present/absent queries through `mm recall`'s door
and report whether the separation statistic tells them apart.

```bash
mm abstention-eval --labelled queries.jsonl --intended-use answer
```

`queries.jsonl` holds one `{"query": "...", "present": true|false}` object per line.
The report carries the AUC, the per-class distribution, the rate at which the bands
would `act` on an absent answer, and a `verdict`: `separates`, `weak`, `no_signal`
or `insufficient`. Exit status is `0` normally, `3` for `no_signal` (so a script can
gate on it) and `2` for unreadable input. Flags: `--limit N` (10), `--intended-use
USE`, `--scoring-instant YYYY-MM-DD` (pin the recency layer for a reproducible run).
The run writes nothing to the served-set ledger.

### `mm context <query>`

Recall + token-budget-pack results into a context snippet (JSON).

```
mm context "deadline" --max-tokens 2000
```

`--receipt-envelope` preserves the existing packed JSON under `result` and
adds the ranked receipt plus the pack's included/dropped IDs. The ranked
receipt describes the recall set before token packing; the rendered context
projection remains explicitly unsealed.

### `mm inject <query>`

Render a context snippet in the format expected by a specific agent.

```
mm inject "auth decisions" --agent claude-code
```

`--receipt-envelope` emits the rendered text under `result.rendered_text` and
adds the ranked receipt and injection IDs. The rendered text is data for the
caller and is never presented as receipt-sealed. The default command remains
the existing agent-formatted text stream.

### `mm resume`

Print the resume brief for the active task frame: the goal, the plan steps, what
was tried, what is believed, what remains, and the recorded dead ends that
overlap this task.

```
mm resume                          # the active frame (highest live TF- id)
mm resume --frame TF-20260829-001  # a specific frame
mm resume --json
```

| Flag | Default | Description |
|------|---------|-------------|
| `--frame ID` | active | A specific `TF-...` frame id |
| `--json` | off | Emit the brief as JSON |

Exit code is `0` even when dead ends fire — a dead end is evidence, never a
prohibition, so it must not read as a failed command. A frame the parser refused
is **named**, not hidden behind `No active task frame.` Full guide:
[task-frames.md](./task-frames.md).

### `mm dead-ends`

List the dead-end registry as JSON. With no filter this is the whole registry in
block-id order; with any filter it is the deterministic overlap against that one
about-to-happen action, most conclusive first.

```
mm dead-ends
mm dead-ends --tool Bash --intent prove_floor
mm dead-ends --path "tools/**/*.py" --path "docs/floors.json"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--tool T` | — | Tool the action would invoke |
| `--command C` | — | Command line the tool would run |
| `--intent I` | — | Intent class for the action |
| `--path P` | — | File the action would touch (repeatable) |

The payload always carries `total_matched` / `elided` and `rejected`, so a list
trimmed by `max_warnings` or shortened by a refused block says so.

### `mm review`

Batch-review the HITL proposal queue: pending proposals with their pre-apply
diff, provenance, governance-chain status and staleness flags inline, then
approve or reject many at once.

```
mm review                        # list the queue with health and blockers
mm review --show P-20260829-001  # full detail for one proposal
mm review -i                     # keyboard session: one keystroke per proposal
mm review --approve P-20260829-001,P-20260829-002
mm review --reject P-20260829-003 --reason "superseded upstream"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--json` | off | Machine-readable output |
| `--limit N` | all | Show at most N proposals |
| `--show ID` | — | Full detail for one proposal |
| `-i`, `--interactive` | off | Keyboard session, then commit |
| `--approve IDS` | — | Comma-separated ids to approve |
| `--reject IDS` | — | Comma-separated ids to reject |
| `--reason TEXT` | — | Rationale for `--reject` (required, ≥ 8 chars) |

Exit codes: `0` all decisions succeeded, `1` at least one proposal failed,
`2` usage error.

Every approval routes through the governed `approve_apply` path and every
rejection through `reject_proposal`. Approving is admin-scope — export
`MIND_MEM_SCOPE=admin`; `mm review` reports the scope but never sets it.
Atomicity is per proposal: if one of thirty fails, the rest still run and the
failure is reported. **There is no auto-approve path at any risk level.**

Governance blockers (scope, `governance_mode`, backlog limit, apply rate limit)
are printed **before** the operator spends any decisions — ahead of the keyboard
session and ahead of a `--approve` batch, not only in the listing. The published
`proposals/minute` covers the whole invocation, deciding included, and prints
both spans (`over Xs of operator session, Ys applying`).

Full guide: [review.md](./review.md).

### `mm record-integrity`

Read-only survey of past record loss. It compares the audit trail (a write
scope that landed one id more than once) and, on backends that keep them, each
block's stored created and updated times, and lists the days and ids where a
record shows signs of having been replaced. It changes nothing.

```
mm record-integrity                  # survey the workspace in the current directory
mm record-integrity /path/to/ws --json
```

Exit codes: `0` nothing found, `1` candidates found, `2` the workspace or store
could not be read. A candidate is evidence, not proof: an approved status
change also rewrites a block.

### `mm status`

Print workspace status JSON (directory existence, config file, subdirectory checks).

### `mm usage`

Per-day token counts for the only mind-mem work that costs money: a call out
to a model (today the injected compressor behind recompaction, and the
optional extraction backend). Retrieval, indexing and the governance gate run
on your own machine and are not metered — there is no currency, no rate card
and no spending alerts, by design.

```
mm usage
mm usage --json
mm usage --daily-cap 200000   # exit 3 + a DAILY TOKEN CAP line on stderr once reached
mm usage --reset              # clear the workspace token ledger
```

| Flag | Default | Description |
|------|---------|-------------|
| `--daily-cap TOKENS` | config, else off | Report + exit `3` once today's counted tokens reach the ceiling |
| `--json` | off | Emit the report as JSON instead of a table |
| `--reset` | off | Clear the ledger |

**Nothing leaves the host.** The report reads a local JSON ledger
(`<workspace>/.mind-mem-index/usage.json`, pruned to the last 90 days); there
is no exporter, no socket, and no network egress on any path.

Counting is **opt-in by construction**: nothing meters itself. Wrap the
model callable you inject and the tokens land in the ledger — an unwrapped
call writes nothing and is byte-for-byte unchanged.

```python
from mind_mem import usage_meter
from mind_mem.recompaction import recompact_cluster

compressor = usage_meter.metered_compressor(my_compressor, workspace)
recompact_cluster(blocks, compressor=compressor)
```

The cap can also live in the workspace config, where the metered call itself
enforces it (raising `DailyTokenCapExceeded` *before* the model is called):

```json
{ "usage": { "daily_token_cap": 200000 } }
```

### `mm recompact BLOCK_ID`

Build a bounded, proposal-only recompaction over the selected block's active
similarity cluster. The cluster holds only blocks of the scope and the namespace of
that block. The default `echo` compressor is local and deterministic;
`--compressor ollama --model MODEL` is an explicit local-model opt-in. `--stage`
routes the result through `propose_update` but never approves or applies it.
Before staging, the command verifies the source IDs, source-file digests,
cluster digest, output digest, limits, and text controls. A changed or forged
payload is refused. Staged writes use only caller-supplied provenance flags
(`--actor-id`, `--actor-role`, `--session-id`, `--tool-id`, `--purpose`), and a
required workspace policy refuses when those fields are absent. Results carry
`semantic_verification: not_established`.

### `mm detect`

Auto-detect installed AI coding clients and print JSON.

### `mm install <agent>`

Configure MIND-Mem for a single named client.

### `mm install-all`

Auto-detect and configure every installed AI coding client.

### `mm self-update`

Check PyPI for a newer `mind-mem` release and upgrade the current install in
place, using the `pip` that owns the running interpreter. Stdlib-only, zero
coupling to recall/evidence/scoring code. All human-facing output goes to
**stderr**, prefixed `[self-update]`, so it never corrupts JSON/text a normal
`mm` command prints to stdout. Refuses to upgrade over an editable/dev
install (git checkout) — prints the `git pull + pip install -e .` path
instead.

```
mm self-update              # check + prompt before upgrading
mm self-update --yes        # upgrade without prompting
mm self-update --check      # report only, no upgrade; exit 10 if newer available
mm self-update --pre        # include pre-releases when checking/upgrading
```

| Flag | Default | Description |
|------|---------|-------------|
| `--check` | off | Report only; exit code `10` if an update is available, `0` if up to date |
| `--yes`, `-y` | off | Upgrade without prompting |
| `--pre` | off | Include pre-releases |

Disabled by default. Setting `auto_update.enabled: true` in `mind-mem.json`
turns on a lightweight, best-effort, interval-gated check (default 24h) that
runs on other `mm` invocations without blocking them.

---

## Model checkpoint signing

`mm sign-model` signs the manifest with ML-DSA-87 and SLH-DSA-SHAKE-256s (opt-in). Signing is never automatic.

```bash
mm sign-model ./ckpt --generate-key ~/keys/release   # writes release.key.json (0600) and release.pub.json
mm sign-model ./ckpt --key-file ~/keys/release.key.json
mm verify-model ./ckpt --pubkey ~/keys/release.pub.json
```

Beside the files, the checkpoint gets `MODEL_MANIFEST.txt` (one `sha256sum -c` line per file),
`MODEL_SIGNATURE.json` and `MODEL_PUBKEY.json`. Both signatures are over the manifest bytes, in pure
mode with the context `mind-mem/model-manifest/v2`, and are stored as the raw FIPS 204 and FIPS 205
bytes in base64, so other tools can check them. Both files name the signature profile
`pqc-hybrid-ml-dsa-87-slh-dsa-256s`; a file with another profile is `bad_format`.

A checkpoint is valid only when both signatures verify. `mm verify-model` checks the files' format,
then the manifest against the files, then both signatures, and names the result of each. Its error
kinds are `missing_file`, `bad_format`, `unsigned`, `retired_algorithm`, `unsupported_entry`,
`unreadable_entry`, `manifest_mismatch` and `bad_signature`. Without `--pubkey` it uses the folder's
own `MODEL_PUBKEY.json`, which proves the folder is consistent, not who signed it; pass the signer's
public key file to check that. With `--pubkey`, a folder key that holds other keys is noted.

Keep the private key outside the checkpoint: `--generate-key` and `--key-file` refuse a path inside the
folder (`key_in_checkpoint`), and a folder that holds a private key file is not signed
(`private_key_in_checkpoint`). `mm audit-pinned` verifies an entry of `audit_pinned_models` against its
`pubkey`, which must also lie outside the checkpoint:

```json
{"audit_pinned_models": [{"path": "models/ckpt", "verify": true, "pubkey": "keys/release.pub.json"}]}
```

The manifest names files and their content. It does not record an empty folder, or whether a file is a
link to a file with the same content. A file that changes after the check is not seen: verify the copy
that you load.

Every entry under the folder must be a regular file, a link to one, or a folder. A link to a folder,
a dangling link, a pipe, a socket, a name with a control character or a name that is not UTF-8 is
`unsupported_entry`, and so is anything but a regular file at the three names above.

Ed25519 is retired. A folder signed with the old `MODEL_MANIFEST.txt.sig` and `MODEL_PUBKEY.pub`, or
a 32-byte Ed25519 key, fails with `retired_algorithm`. Sign the folder again with a new key; the old
files stay, and the new manifest lists them as ordinary files.

Cost, measured on one core of a 4-core x86-64 machine with CPython 3.13: generating a key pair takes
about 0.3 s, one SLH-DSA-SHAKE-256s signature about 4 s, and one verification of a small checkpoint
(both signatures) about 5 ms. ML-DSA-87 comes from the `cryptography` package and takes about a
millisecond. The SLH-DSA code is plain Python written from FIPS 205 and checked against the NIST
ACVP vectors. Sign on a machine that you control, and keep the private key file there.

## Debug visualization commands (v3.2.0)

### `mm inspect <block_id>`

Print the full contents and provenance tree for a single block.

```
mm inspect D-042
mm inspect D-042 --format json
```

**Output (text, default):**

```
Block: D-042
────────────────────────────────────────────────────────────
  _id:    D-042
  Statement: Use BM25 for recall
  Status: active
  Date:   2026-01-15
  Tags:   recall bm25
  Rationale: Best bang-for-buck without external deps

Provenance
────────────────────────────────────────────────────────────
  Direct dependencies:
  → D-001  [depends_on]  weight=1.00
  Causal chains (depth ≤ 3):
    D-042 → D-001
```

**Output (JSON):**

```json
{
  "block": { "_id": "D-042", "Statement": "...", ... },
  "provenance": {
    "block_id": "D-042",
    "dependencies": [ { "source_id": "D-042", "target_id": "D-001", "edge_type": "depends_on", "weight": 1.0, ... } ],
    "causal_chains": [ ["D-042", "D-001"] ],
    "contradictions": []
  }
}
```

| Flag | Default | Description |
|------|---------|-------------|
| `--format text\|json` | `text` | Output format |

Exits with code 1 and a JSON error message to stderr if the block is not found.

---

### `mm explain <query>`

Show per-stage retrieval scores for a query: BM25 → vector → RRF → rerank.

```
mm explain "authentication strategy"
mm explain "auth" --limit 5 --backend hybrid --format json
```

**Output (text, default):**

```
Retrieval trace: 'authentication strategy'
──────────────────────────────────────────────────────────────────────
     #  BLOCK                    BM25     VEC     RRF  RERANK  STAGES
──────────────────────────────────────────────────────────────────────
     1  D-042                  0.8420       -       -       -  [x][ ][ ][ ]
     2  D-010                  0.7310       -       -       -  [x][ ][ ][ ]

Diagnostics summary
  Intent: WHAT (12 recent queries)
  bm25: 0.0% rejected
```

**Output (JSON):**

```json
{
  "query": "authentication strategy",
  "results": [
    {
      "rank": 1,
      "block_id": "D-042",
      "bm25": 0.842,
      "vector": null,
      "rrf": null,
      "rerank": null,
      "stages_hit": [true, false, false, false]
    }
  ],
  "diagnostics": { "intent_distribution": {...}, "stage_rejection_rates": {...} }
}
```

`stages_hit` is a four-element boolean array: `[bm25_stage, vector_stage, rrf_stage, rerank_stage]`.

| Flag | Default | Description |
|------|---------|-------------|
| `--limit N` | 10 | Number of results to trace |
| `--backend auto\|bm25\|hybrid` | `auto` | Retrieval backend |
| `--format text\|json` | `text` | Output format |

---

### `mm trace`

Display recent MCP tool calls parsed from structured JSON logs.

```
mm trace --last 20
mm trace --last 50 --tool recall
mm trace --live
```

**Output:**

```
TIME              TOOL                           DURATION  STATUS  SIZE
──────────────────────────────────────────────────────────────────────
2026-01-15T10:00  recall                          42ms  OK     5
2026-01-15T10:01  propose_update                  88ms  OK     1
2026-01-15T10:02  scan                           150ms  ERROR  -
```

**Live mode** (`--live`): if `MIND_MEM_LOG_FILE` is set to an existing file, tails
that file for new events. Otherwise reads from stdin line by line (useful for
piping log output from the MCP server process).

Log lines must be structured JSON with `event: "mcp_tool_call"` and a `data` object
containing `tool`, `duration_ms`, `success`, and optionally `result_size`.

| Flag | Default | Description |
|------|---------|-------------|
| `--live` | off | Stream new events in real time |
| `--last N` | 20 | Show last N calls (non-live mode) |
| `--tool NAME` | (all) | Filter to a single tool name |

---

## Evidence-chain subcommands (5.0.2)

`memory/evidence_chain.jsonl` is append-only and hash-linked. When its links
break, `EvidenceChain` loads **zero** records — the loader stops at the first
record it cannot trust rather than pass a verified prefix off as the history —
and every governed write is then refused, because appending to a chain with no
trustworthy tail would root a second chain at the genesis hash behind the
untrusted one. `mind-mem-verify` can only report "compromised". The command
has four subcommands: `survey`, `verify-archive`, `witness`, and `recover`.

Recovery **never repairs**. No stored hash is rewritten, no record is dropped
or reordered. The damaged file is archived intact and a new chain is started
whose first record anchors the archive's digest, so the break stays visible
and citable forever.

### `mm chain survey [workspace] [--store PATH] [--limit N] [--json]`

Read the store end to end and report every linkage break, classified:

| Kind | Meaning |
|------|---------|
| `genesis_restart` | A record claims the genesis hash as its parent while records precede it — a writer that loaded nothing and started over |
| `fork_from_stale_head` | A record links to a real but earlier hash — two writers each believed they owned the tail |
| `unknown_parent` | The named parent appears nowhere at or before the record |
| `non_genesis_root` | The first record does not start at the genesis hash |
| `self_hash_mismatch` | The record's own hash does not match its fields — tampering, not forking |
| `unreadable_record` | The line is not an evidence record at all |
| `scheme_downgrade` | A legacy-scheme record after a v3 one |

Opens the file read-only, takes no lock, writes nothing, and creates nothing —
safe on a live workspace. Exits **1** when the chain is damaged, so it works as
a CI gate; **0** when intact; **3** when there is no store.

```
mm chain survey                      # the workspace's own chain
mm chain survey --store /tmp/copy.jsonl --limit 0 --json
```

### `mm chain verify-archive [workspace] [--store PATH] [--json]`

Re-hash every archive a recovery anchor attests and compare it with the
sha256 that anchor recorded. Writes nothing. Exits 1 when an archive is
missing, unreadable, or altered, and when the store has no anchors.

| Flag | Default | Description |
|------|---------|-------------|
| `workspace` | `.` | Workspace path. |
| `--store` | empty | Check this JSONL file instead of `<workspace>/memory/evidence_chain.jsonl`. |
| `--json` | off | Emit machine-readable JSON. |

### `mm chain witness [workspace] --anchor-id ID --anchor-hash HEX [--entries N] [--authority A] [--trust-assumption TEXT] [--confirm] [--json]`

Fix a legacy recovery anchor's companion boundary under explicit operator
authority. Prints the witness and its digest. Writes nothing until that
digest is pinned in `mind-mem.json` and `--confirm` is given.

| Flag | Default | Description |
|------|---------|-------------|
| `workspace` | `.` | Workspace path. |
| `--store` | empty | Act on this JSONL file instead of the workspace ledger. |
| `--anchor-id` | required | The exact anchor evidence id. |
| `--anchor-hash` | required | The exact anchor evidence hash. |
| `--entries` | current chain length | Companion prefix length the boundary fixes. |
| `--authority` | `operator` | Authority the witness records. |
| `--trust-assumption` | `fixes the boundary under operator authority; restores no historic trust` | The explicit assumption, recorded verbatim. |
| `--confirm` | off | Append the attestation. Requires the digest already pinned. |
| `--json` | off | Emit machine-readable JSON. |

### `mm chain recover [workspace] [--store PATH] --confirm [--expect-sha256 HEX] [--actor A] [--reason R]`

Seal a damaged chain and re-anchor it. In order:

1. **Print the census** — every run, including the run that acts, so nothing
   is retired before the operator has seen what is being retired.
2. **Archive** the store byte-for-byte to `evidence_chain.jsonl.damaged-<UTC>`,
   prove the copy faithful by digest, and drop its write bits. An archive path
   that already exists is refused, never overwritten.
3. **Anchor** — replace the store with one record linked from the genesis hash,
   whose `payload_hash` *is* the archive's sha256 and whose metadata carries
   the record count, head hash and break census. Because the v3 preimage covers
   `metadata`, that census is as tamper-evident as the record itself.

Afterwards the new segment verifies from its own genesis and accepts governed
writes again; the archive still fails to verify, which is the point.

Refused — with nothing written — when the chain verifies clean (recovery seals
a broken history; it is not a tidy-up), when the store is absent or empty, and
whenever `--confirm` is absent. Exits **0** on success or on a dry run over a
damaged chain, **3** on a refusal.

```
mm chain recover                                    # census only, writes nothing
mm chain recover --confirm --expect-sha256 "$REVIEWED_DIGEST" \
  --actor operator --reason "3.8.3 genesis restarts"
```

Rehearse on a copy before running against a workspace — `--store` exists for
exactly that, and it is the only safe way to try an operation that retires a
ledger:

```
cp memory/evidence_chain.jsonl /tmp/rehearsal.jsonl
mm chain recover --store /tmp/rehearsal.jsonl --confirm
```

---

## Block-kind subcommands (5.0.1)

The v4 block-kind taxonomy's operator surface. Requires
`"v4": {"block_kinds": {"enabled": true}}` in `mind-mem.json`; every command
exits 64 with an actionable message when the flag is off.

### `mm kinds backfill`

Classify every **admitted** block into the v4 kind index. Writes only the v4
side store `<workspace>/index.db` — no corpus file is touched and nothing is
minted, so this is an index build, not an ingest. Blocks the governance gate
withholds (quarantined, pending) are never indexed.

Three further steps run only if their own flag is on, in this order:

| Flag | Step |
|------|------|
| `v4.kind_summaries` | Rebuild one summary per kind (read back via `category_summary`) |
| `v4.embedding_pipeline` | Derive an embedding per block, using `recall_vector`'s provider chain when available and the stdlib hashed-trigram embedder otherwise |
| `v4.hnsw_kind_index` | Register those embeddings under each block's primary kind, so `find_similar(..., kind=...)` has a partition to scan |

Idempotent and replayable: two runs over an unchanged corpus write identical
rows.

```
mm kinds backfill
```

### `mm kinds list [--kind KIND] [--limit N]`

List the block ids carrying one kind, with each block's full tag set. `--kind`
is one of `entity`, `concept`, `source`, `synthesis`, `image`, `audio`,
`code`, `structured`, `unspecified` (default `entity`). An empty answer on a
workspace that was never backfilled means exactly that — run `mm kinds
backfill` first.

---

## Vault subcommands

### `mm vault scan <vault_root>`

Walk a Markdown vault and print all parsed blocks as JSON. It reads regular files
of the vault only: a link that leads out of the vault, a pipe or a device, and a
note over 1 MiB are left out and named on stderr. `--sync-dirs` limits the scan to
some folders; a scan reads at most 50,000 notes and 256 MiB.

### `mm vault write <vault_root> <relative_path>`

Write a block to a vault file. A target in a directory that a workspace's store
owns (also the category summaries, frames, guardrails and `mind/` folders), in a
hidden folder under the workspace root, in a file that the workspace's
configuration names, or directly in the root folder of a workspace, is refused
with one `ERROR:` line and exit code 1, and nothing is written. A link at the root
or at any depth in the store's own folders is followed, and each folder that a
store link leads to is searched the same way, at each hop and wherever it lies,
so a store folder or file that a link takes elsewhere is still refused. The workspaces are each folder above the target that holds
`mind-mem.json`, and the workspace that `MIND_MEM_WORKSPACE` names or the current
folder when it holds `mind-mem.json`; a store of another workspace that a link
takes into the vault is not seen. A note goes in a folder of the vault.

---

## Skill subcommands

### `mm skill install [--target DIR] [--force] [--dry-run]`

Copy the bundled `mind-mem` agent skill — a table-of-contents `SKILL.md` plus
`references/*.md` (install, CLI, configuration, troubleshooting, MCP vs CLI,
FAQ) — into an agent skills directory. The skill lands in `<target>/mind-mem`
(default target: `~/.claude/skills`). An existing copy that differs is left
alone unless `--force` is given. The source files live at
[`skills/mind-mem/`](../skills/mind-mem/SKILL.md).

```bash
mm skill install                           # ~/.claude/skills/mind-mem
mm skill install --target ~/.codex/skills  # any agent that reads SKILL.md folders
```

### `mm skill list`

List all discovered skills across configured skill sources.

### `mm skill test <skill_id>`

Generate and run synthetic tests for a skill.

### `mm skill analyze <skill_id>`

Run a multi-model critique of a skill.

### `mm skill optimize <skill_id>`

Full optimization loop: test → analyze → mutate → validate → submit to governance.
A run that ended after its signal landed did not name the signal in the history. The next run for the skill does.

### `mm skill history <skill_id>`

Show optimization run history.

### `mm skill score <skill_id>`

Show the current consensus score for a skill.

---

## MIC/MAP subcommands (v3.8.11)

MIND-Mem ships the same MIC/MAP serialization formats used by the wider STARGA
stack — `mic@2` (text) and `mic-b` (varint binary). The `mm mic` subcommand
exposes them on the CLI; the corresponding MCP tools are documented in
[`docs/mcp-integration.md`](mcp-integration.md). For the format spec, runnable
example, and Python API see [`docs/mic-map.md`](mic-map.md).

### `mm mic convert <file> --to {mic2|micb} [-o <out>]`

Convert a MIC graph file between text and binary forms. Auto-detects the input
format from the magic bytes / leading header line. When `-o` is omitted, writes
to stdout (text for `mic2`, raw bytes for `micb`).

```
mm mic convert graph.mic2 --to micb -o graph.micb
mm mic convert graph.micb --to mic2          # text to stdout
```

### `mm mic inspect <file> [--json]`

Print a structural summary: format, type/value/node counts, output index, and a
per-value breakdown. `--json` emits a machine-readable envelope.

```
mm mic inspect graph.mic2
mm mic inspect graph.micb --json
```

---

## `mind-mem-bootstrap` — one-shot corpus backfill (5.0.1)

A separate console script rather than an `mm` subcommand, because it is a
one-time post-`mind-mem-init` operation and not part of the daily loop.

```
mind-mem-bootstrap <workspace> [--dry-run] [--max-transcripts N]
```

It mines four sources into the corpus: every JSONL transcript under
`~/.claude/projects/`, every daily log in `<workspace>/memory/`, `~/CLAUDE.md`
and `~/.claude/MEMORY.md`, and the entities extracted from all of that text.
Re-running is safe — signals are deduplicated by content hash. `--max-transcripts N` stops after
N transcripts that bring something new; one that has a stored summary is passed over, so the next run goes on with
the later ones.

**It is an ingest door, and it ships OFF.** Enable it deliberately:

```json
{ "v4": { "bootstrap_corpus": { "enabled": true } } }
```

With the flag off the command reads nothing, writes nothing, and exits `2`.

**Nothing it writes is servable.** Both write legs run under a governance
admission with `IngestTier.AUTO_CAPTURE`, which mints `Status: pending` — a
transcript holds whatever an agent was shown, including text an attacker chose,
so none of it is recallable until a human releases it. `recall` withholds those
blocks; `recall(..., include_pending=True)` shows them for review, and
`approve_apply` on a proposal is the only path to `active`. Start with
`--dry-run`, which reports what each phase found and writes nothing.

Exit codes: `0` ran, `2` the flag is off.


### Ranked receipt envelopes

`mm recall QUERY --receipt-envelope`, `mm context QUERY --receipt-envelope`
and `mm inject QUERY --receipt-envelope` opt into a JSON envelope. The default
list, packing JSON and rendered-text outputs remain compatible. The envelope
contains the existing `ranked_recall_evidence` and a separate `projection` with
included/dropped IDs and `rendered_text_attested: false`. It appends no second
serving row. Missing or degraded evidence is explicitly unproven; the receipt
does not certify generated or rendered text. `--kernel` has its own existing
receipt payload and is mutually exclusive with this ordinary-recall option.
