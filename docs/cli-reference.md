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
See [cli/receipts.md](cli/receipts.md#local-retrieval-receipts).

## Core commands
See [cli/core.md](cli/core.md#core-commands).

### `mm recall <query>`
See [cli/core.md](cli/core.md#mm-recall-query).

### `mm abstention-eval --labelled FILE`
See [cli/core.md](cli/core.md#mm-abstention-eval---labelled-file).

### `mm context <query>`
See [cli/core.md](cli/core.md#mm-context-query).

### `mm inject <query>`
See [cli/core.md](cli/core.md#mm-inject-query).

### `mm resume`
See [cli/core.md](cli/core.md#mm-resume).

### `mm dead-ends`
See [cli/core.md](cli/core.md#mm-dead-ends).

### `mm review`
See [cli/core.md](cli/core.md#mm-review).

### `mm record-integrity`
See [cli/core.md](cli/core.md#mm-record-integrity).

### `mm status`
See [cli/core.md](cli/core.md#mm-status).

### `mm usage`
See [cli/core.md](cli/core.md#mm-usage).

### `mm recompact BLOCK_ID`
See [cli/core.md](cli/core.md#mm-recompact-block_id).

### `mm detect`
See [cli/core.md](cli/core.md#mm-detect).

### `mm install <agent>`
See [cli/core.md](cli/core.md#mm-install-agent).

### `mm install-all`
See [cli/core.md](cli/core.md#mm-install-all).

### `mm self-update`
See [cli/core.md](cli/core.md#mm-self-update).

## Model checkpoint signing
See [cli/signing.md](cli/signing.md#model-checkpoint-signing).

## Debug visualization commands (v3.2.0)
See [cli/debug.md](cli/debug.md#debug-visualization-commands-v320).

### `mm inspect <block_id>`
See [cli/debug.md](cli/debug.md#mm-inspect-block_id).

### `mm explain <query>`
See [cli/debug.md](cli/debug.md#mm-explain-query).

### `mm trace`
See [cli/debug.md](cli/debug.md#mm-trace).

## Evidence-chain subcommands (5.0.2)
See [cli/subcommands.md](cli/subcommands.md#evidence-chain-subcommands-502).

### `mm chain survey [workspace] [--store PATH] [--limit N] [--json]`
See [cli/subcommands.md](cli/subcommands.md#mm-chain-survey-workspace---store-path---limit-n---json).

### `mm chain verify-archive [workspace] [--store PATH] [--json]`
See [cli/subcommands.md](cli/subcommands.md#mm-chain-verify-archive-workspace---store-path---json).

### `mm chain witness [workspace] --anchor-id ID --anchor-hash HEX [--entries N] [--authority A] [--trust-assumption TEXT] [--confirm] [--json]`
See [cli/subcommands.md](cli/subcommands.md#mm-chain-witness-workspace---anchor-id-id---anchor-hash-hex---entries-n---authority-a---trust-assumption-text---confirm---json).

### `mm chain recover [workspace] [--store PATH] --confirm [--expect-sha256 HEX] [--actor A] [--reason R]`
See [cli/subcommands.md](cli/subcommands.md#mm-chain-recover-workspace---store-path---confirm---expect-sha256-hex---actor-a---reason-r).

## Block-kind subcommands (5.0.1)
See [cli/subcommands.md](cli/subcommands.md#block-kind-subcommands-501).

### `mm kinds backfill`
See [cli/subcommands.md](cli/subcommands.md#mm-kinds-backfill).

### `mm kinds list [--kind KIND] [--limit N]`
See [cli/subcommands.md](cli/subcommands.md#mm-kinds-list---kind-kind---limit-n).

## Vault subcommands
See [cli/subcommands.md](cli/subcommands.md#vault-subcommands).

### `mm vault scan <vault_root>`
See [cli/subcommands.md](cli/subcommands.md#mm-vault-scan-vault_root).

### `mm vault write <vault_root> <relative_path>`
See [cli/subcommands.md](cli/subcommands.md#mm-vault-write-vault_root-relative_path).

## Skill subcommands
See [cli/subcommands.md](cli/subcommands.md#skill-subcommands).

### `mm skill install [--target DIR] [--force] [--dry-run]`
See [cli/subcommands.md](cli/subcommands.md#mm-skill-install---target-dir---force---dry-run).

### `mm skill list`
See [cli/subcommands.md](cli/subcommands.md#mm-skill-list).

### `mm skill test <skill_id>`
See [cli/subcommands.md](cli/subcommands.md#mm-skill-test-skill_id).

### `mm skill analyze <skill_id>`
See [cli/subcommands.md](cli/subcommands.md#mm-skill-analyze-skill_id).

### `mm skill optimize <skill_id>`
See [cli/subcommands.md](cli/subcommands.md#mm-skill-optimize-skill_id).

### `mm skill history <skill_id>`
See [cli/subcommands.md](cli/subcommands.md#mm-skill-history-skill_id).

### `mm skill score <skill_id>`
See [cli/subcommands.md](cli/subcommands.md#mm-skill-score-skill_id).

## MIC/MAP subcommands (v3.8.11)
See [cli/subcommands.md](cli/subcommands.md#micmap-subcommands-v3811).

### `mm mic convert <file> --to {mic2|micb} [-o <out>]`
See [cli/subcommands.md](cli/subcommands.md#mm-mic-convert-file---to-mic2micb--o-out).

### `mm mic inspect <file> [--json]`
See [cli/subcommands.md](cli/subcommands.md#mm-mic-inspect-file---json).

## `mind-mem-bootstrap` — one-shot corpus backfill (5.0.1)
See [cli/bootstrap.md](cli/bootstrap.md#mind-mem-bootstrap--one-shot-corpus-backfill-501).


### Ranked receipt envelopes
See [cli/bootstrap.md](cli/bootstrap.md#ranked-receipt-envelopes).
