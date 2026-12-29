# Usage

How to actually drive MIND-Mem from every surface the package
provides. See [setup.md](setup.md) first.

## Surfaces at a glance

| Surface | When to use |
|---|---|
| **MCP server** | Claude Code, Codex, OpenCode, Gemini, Cursor, Windsurf, Continue, Cline, Roo, Zed, OpenClaw, any MCP agent. 107 tools. |
| **`mm` CLI** | Non-MCP agents: codex, gemini CLI, Cursor, Windsurf, Aider, plain shell. |
| **`mind-mem-verify` CLI** | Third-party integrity audits. Standalone; no network but the PostgreSQL store of the workspace, for a delete with no removal row. |
| **Python library** | Direct import from your own code. |

## MCP tool index (107 tools)

### Retrieval
- `recall(query, limit, active_only, backend)` — BM25 / hybrid / auto
- `recall_with_axis(query, axes, weights, …)` — Observer-Dependent Cognition
- `hybrid_search(query)` — deprecated; use `recall(backend="hybrid")`
- `find_similar(block_id)` — blocks that past searches returned together with it
- `prefetch(signals, limit)` — warm blocks from signals. `limit` defaults to 5.

### Writing / governance
- `propose_update(block_type, statement, rationale, tags)` — draft a proposal. `block_type` is `decision` or `task`. `rationale` needs at least 8 non-whitespace characters.
- `approve_apply(proposal_id, dry_run, proposal_digest)` — admin scope. `dry_run` defaults to true. The id matches `P-YYYYMMDD-NNN`. With `proposal_digest` only the text that was reviewed is approved.
- `rollback_proposal(receipt_ts, reason)` — admin scope. `receipt_ts` is `YYYYMMDD-HHMMSS`. `reason` needs at least 8 non-whitespace characters.
- `delete_memory_item(block_id)` — admin scope
- `reindex()` — rebuild FTS + vector indexes

### Integrity / audit
- `verify_chain()` — verify all four ledgers and the workspace checks as one verdict
- `list_evidence(block_id, action)` — governance evidence
- `verify_merkle(block_id, content_hash)` — Merkle inclusion proof
- `mind_mem_verify(snapshot)` — run the standalone verifier

### Observability
- `index_stats()` — FTS presence, block counts, staleness, and MIND kernel status
- `memory_health()` — workspace health
- `retrieval_diagnostics(last_n, max_age_days)` — recent retrieval-log diagnostics. Defaults are `last_n` 50 and `max_age_days` 7.
- `category_summary(topic, limit)` — topic summaries. `limit` defaults to 3.

### Knowledge graph (v2.2)
- `graph_add_edge(subject, predicate, object, source_block_id)`
- `graph_query(entity, depth, predicate, direction, limit)`
- `graph_stats()`

### Context cores (v2.3)
- `build_core(namespace, version)` — snapshot current workspace
- `load_core(filename)` — mount a core
- `unload_core(namespace)` — unmount
- `list_cores()` — active cores + stats
- `export_core(name, format)` — render a core into a static interchange
  format under `memory/cores/exports/`: `okf` (a conformant Open
  Knowledge Format bundle), `jsonld`, or `markdown`. Requires the v4
  `core_export` flag (`mind-mem.json`: `v4.core_export.enabled = true`);
  it is inert while the flag is off.

  OKF is a round trip. `export_core(name, "okf")` writes a bundle, and
  `mm import --from okf <bundle-dir>` — the same flag gates the importer
  slug — reads one back in. The import direction is deliberately NOT an
  MCP tool: a foreign bundle is external ingest, so it goes through the
  normal importer and lands **quarantined** (`Status: quarantined`,
  `IngestTier: external-ingest`), withheld from recall until a governed
  release proposal is approved. See `docs/governance.md`.

### Cognitive memory (v2.4)
- `plan_consolidation(importance_threshold, stale_days, archive_after_days, grace_days)` — dry-run the forget cycle
  (with `v4.granularity_align` on, also returns proposal-only merge candidates for blocks that
  restate each other; nothing is written until `approve_apply` runs — see `docs/v4-release.md`)
- `pack_recall_budget(query, max_tokens, limit)` — recall + token-budget packing

### Ontology + streaming (v2.5)
- `ontology_load(spec, make_active)` — register an ontology. A spec needs at least one entity type; an unknown key, relation
  or type name and a text in place of a list are refused with their place.
- `ontology_validate(block, type_name, strict)` — validate a block

### Competitive intel (v2.6)
- `propagate_staleness(seed_block_ids, max_hops)`
- `project_profile(name, top_k)`
- `stream_status()` — change stream stats; plus an `ingest_door` object (queue depth, per-client 429 count) when `streaming.enabled` is set

### Agent bridge (v2.7)
- `agent_inject(query, agent, limit)` — render context for any CLI
- `vault_scan(vault_root, sync_dirs)`
- `vault_sync(vault_root, block_id, relative_path, body, …)`

### Corpus lint (v4, flag-gated)
- `lint(rule)` — deterministic corpus defects with stable `LF-` finding ids
- `lint_autofix(finding_id)` — stage a repair proposal for one finding (admin scope)

### Interaction signals (v2.1)
- `observe_signal(session_id, previous_query, new_query, previous_results)`
- `signal_stats()`

---

## `mm` CLI

```bash
# Search memory
mm recall "jwt auth"

# Token-budgeted context snippet (for prompt injection)
mm context "jwt auth" --max-tokens 2000

# Pre-rendered snippet for a specific agent
mm inject --agent codex "jwt auth"
mm inject --agent gemini "jwt auth" > /tmp/gem.md
mm inject --agent claude-code "jwt auth"

# Agent-to-agent messaging (see docs/agent-comm.md)
mm send "deploy the patch" --to agent-b --from agent-a --subject "patch"
mm send "fleet-wide notice" --from agent-a          # broadcast (no --to)
mm inbox --to agent-b                                # read your mail + broadcasts

# Status of current workspace
mm status

# Build a fixed-point sleep proposal for one active block (dry-run by default)
mm recompact DEC-20260101-001
mm recompact DEC-20260101-001 --compressor ollama --model llama3.2 --stage \
  --actor-id operator-1 --actor-role operator --session-id session-1 \
  --tool-id "mm recompact" --purpose "review a bounded sleep proposal"
# The opt-in dream-cycle spelling accepts explicit seeds and still stages only
# through propose_update; it never approves or applies a proposal.
python3 -m mind_mem.dream_cycle "$MIND_MEM_WORKSPACE" --dry-run --recompact DEC-20260101-001

Staging re-reads every active source block and hashes its workspace-relative
source file both after compression and immediately before the governed write.
Stale, forged, duplicate, malformed, oversized, or control-character payloads
are refused. The compressor output is a review proposal with
`semantic_verification: not_established`; no factual or byte-identity claim is
made. Under a required provenance policy, pass the five caller-supplied
provenance flags above; the command never invents an actor or session.

# Webhook ingest door (requires "v4": { "ingest_serve": { "enabled": true } })
mm ingest-serve --port 8788           # POST /ingest -> QUARANTINED blocks
mm ingest-serve --replay-only         # apply a WAL backlog left by a killed run

# Corpus lint (requires "v4": { "lint": { "enabled": true } } in mind-mem.json)
mm lint                       # report findings as JSON; exit 1 if any
mm lint --fix LF-b07a317a     # stage ONE repair proposal, then approve_apply it

# Vault sync
mm vault scan /path/to/obsidian/vault
mm vault scan /path/to/vault --sync-dirs decisions entities
mm vault write /path/to/vault entities/Alice.md \
  --id E-ALICE --type entity --title Alice --body "Engineer."
```

### Shell integration

```bash
# .bashrc / .zshrc
export MIND_MEM_WORKSPACE="$HOME/.openclaw/workspace"

# Alias example: inject memory before invoking codex
codex-mem() {
  mm inject --agent codex "$*" > /tmp/codex-ctx.md
  codex --context /tmp/codex-ctx.md "$@"
}
```

### Pre-session vs post-session

```bash
# Before a session: generate context
mm context "the feature I'm about to work on" > /tmp/ctx.md

# During a session: your agent posts tool outputs back into mind-mem
# via the hook auto-capture (see §Hook installer below)

# After a session: hooks/session-end.sh runs python3 -m mind_mem.capture
# when auto_capture is true in mind-mem.json.
```

## `mind-mem-verify` CLI

Standalone integrity audit — reads the four ledgers, the corpus and the
snapshots, and writes nothing. It uses no network, with one exception: for a
delete with no removal row it reads the journal of a PostgreSQL store.

```bash
# Verify the workspace in CWD
mind-mem-verify .

# Verify a snapshot against the live chain
mind-mem-verify . --snapshot snapshots/snap-2026-04-13

# JSON output for CI integration
mind-mem-verify . --json
```

Exit codes: 0 ok / 1 generic / 2 chain / 3 spec / 4 evidence /
5 merkle / 6 snapshot / 7 audit sidecar / 8 served ledger / 9 open scope /
10 unanchored block / 11 ledgers disagree / 12 a record or a sealed apply
state is not what its last admitted write left / 13 a delete removed a block
and has no removal row. Use these to gate CI promotions.

Exit code 12 also follows an edit that you made by hand in a corpus file.
`mm anchor` lists the records, and `mm anchor --accept-changed` admits the
text that is there now.

Exit code 13 follows a delete of 5.0.8 or later whose process ended before it
wrote what it removed. A delete of the same id again writes the row, and so does
`mm anchor --removals`, from the deletion journal. The row says `recorded_late`
and gives the time of the delete in `removed_at`. Deletes of 5.0.7 or older and of
other nodes on the same PostgreSQL schema are a note in the output and change no
exit code. On a PostgreSQL store the check reads the journal in the database, and
only when an admitted delete has no removal row. It waits about 10 seconds for a
database that does not answer.

[`SECURITY.md`](../SECURITY.md) says what the check
proves and what it does not.

## Hook installer

```python
from mind_mem.hook_installer import install_config

# Preview what would be written
install_config("claude-code", "~/ws", dry_run=True)

# Actually write the config
install_config("codex", "~/ws")
install_config("gemini", "~/ws")
install_config("cursor", "~/ws")
install_config("windsurf", "~/ws")
install_config("aider", "~/ws")
```

Each agent gets the right config file name (`~/.claude/settings.json`,
`AGENTS.md`, `.gemini/settings.json`, `.cursorrules`, `.windsurfrules`,
`.aider.conf.yml`).

## Python library

```python
from mind_mem.recall import recall
from mind_mem.axis_recall import recall_with_axis
from mind_mem.observation_axis import AxisWeights, ObservationAxis
from mind_mem.cognitive_forget import pack_to_budget, plan_consolidation
from mind_mem.knowledge_graph import KnowledgeGraph, Predicate
from mind_mem.context_core import build_core, load_core
from mind_mem.verify_cli import verify_workspace
from mind_mem.interaction_signals import SignalStore

# Plain recall
results = recall("/ws", "jwt", limit=5)

# Axis-aware recall
weights = AxisWeights.uniform([ObservationAxis.TEMPORAL, ObservationAxis.ENTITY_GRAPH])
packed = recall_with_axis("/ws", "who decided jwt", weights=weights)

# Token budget
pb = pack_to_budget(results, max_tokens=2000)

# Knowledge graph
with KnowledgeGraph("/ws/memory/knowledge_graph.db") as kg:
    kg.add_edge("Alice", Predicate.AUTHORED_BY, "Project X", source_block_id="D-001")
    neighbours = kg.neighbors("Alice", depth=2)

# Context core
manifest = build_core("/tmp/foo.mmcore", namespace="foo", version="1.0")
loaded = load_core("/tmp/foo.mmcore")

# Integrity
report = verify_workspace("/ws")
print(report.as_dict())

# Interaction signals
store = SignalStore("/ws/memory/interaction_signals.jsonl")
store.observe_pair(
    session_id="s1",
    previous_query="jwt",
    new_query="jwt rotation",
    previous_results=["D-001"],
)
```

## Proprietary code protection

MIND-Mem is a **public Apache-2.0 package**. It has **no proprietary
code**. Modules that can use a proprietary native accelerator resolve
it through one loader, `mind_mem.mind_ffi.load_kernels()` — when a
library is present it's loaded via `ctypes`; when absent the
pure-Python kernels in `mind_mem.mind_kernels` are used. Install, use,
and test the package without ever pointing at a library and everything
still works: MIND kernels are optional, and their absence is the
documented normal case, not a failure.

**The path is allowlisted.** `MIND_MEM_LIB` and `MIND_MEM_KERNELS_SO`
(and an explicit `load_kernels(path=...)`) are honoured only when they
resolve inside one of the package's `lib/` directories; anything else is
refused and the rejection is logged with the reason. Before 5.0.1 a
second loader handed `MIND_MEM_KERNELS_SO` straight to `ctypes.CDLL`, so
any path in the environment could pull arbitrary native code into the
process. That loader is gone.

`mind_mem.mind_kernels.load_kernels()` still exists and delegates here.
The accelerator library itself is distributed separately and is
not part of this repository.

## Worked example

```bash
# 1. init
mind-mem-init /tmp/demo
cd /tmp/demo
export MIND_MEM_WORKSPACE=/tmp/demo

# 2. add a couple of blocks
cat > decisions/auth.md <<'EOF'
[D-AUTH-001]
Statement: Use OAuth2 with PKCE
Status: active
Date: 2026-04-13
EOF

# 3. build the index
python3 -m mind_mem.sqlite_index build

# 4. recall
mm recall "oauth2"

# 5. verify
mind-mem-verify .

# 6. snapshot + share
python3 -c "
from mind_mem.context_core import build_core
from mind_mem.sqlite_index import merkle_leaves
leaves = merkle_leaves('.')
blocks = [{'_id': bid, 'content_hash': h} for bid, h in leaves]
build_core('/tmp/demo.mmcore', namespace='demo', version='1.0', blocks=blocks)
"

# 7. load elsewhere
python3 -c "
from mind_mem.context_core import load_core
c = load_core('/tmp/demo.mmcore')
print(c.manifest.as_dict())
"
```
