# MCP Integration Guide

## Overview

MIND-Mem exposes 107 MCP tools for integration with AI coding assistants like Claude Code, Codex, OpenCode, Gemini, Cursor, Windsurf, Continue, Cline, Roo, and Zed (v3.1.0+).

## Setup

### Claude Code

Add to `~/.claude.json`:

```json
{
  "mcpServers": {
    "mind-mem": {
      "command": "python3",
      "args": ["/path/to/mind-mem/mcp_server.py"],
      "env": {
        "MIND_MEM_WORKSPACE": "/path/to/workspace"
      }
    }
  }
}
```

## Tool Reference

### Retrieval Tools

| Tool | Description |
|------|-------------|
| `recall` | BM25F search with graph boost and knee cutoff |
| `hybrid_search` | Combined BM25 + vector + RRF fusion |
| `find_similar` | Blocks that past searches returned together with a given block ID |
| `prefetch` | Pre-assemble context based on signals |

### Mutation Tools

| Tool | Description |
|------|-------------|
| `propose_update` | Propose a memory change (requires approval) |
| `approve_apply` | Apply a staged proposal |
| `rollback_proposal` | Roll back a previously applied proposal |
| `delete_memory_item` | Delete a memory block |

### Analysis Tools

| Tool | Description |
|------|-------------|
| `scan` | Run integrity scan |
| `list_contradictions` | Show contradictions between blocks |
| `intent_classify` | Classify query intent type |
| `memory_evolution` | Show how a block is used: importance, access, keywords |
| `category_summary` | Topic summaries by category |

### Infrastructure Tools

| Tool | Description |
|------|-------------|
| `index_stats` | Memory index statistics |
| `reindex` | Rebuild FTS5 + vector index |
| `list_mind_kernels` | List MIND scoring kernels |
| `get_mind_kernel` | Read a MIND kernel |
| `export_memory` | Export as JSONL |
| `verify_chain` | Verify all four ledgers as one verdict: `hash_chain`, `evidence_chain`, `audit_sidecar`, `served_ledger` |
| `list_evidence` | List evidence entries with filters |
| `get_block` | Retrieve a single block by ID |
| `memory_health` | Full health summary (stats, drift, contradictions) |
| `traverse_graph` | Walk cross-reference graph from a block |
| `compact` | Archive old blocks, clean snapshots |
| `stale_blocks` | Find blocks with no recent access |

### Quality & Feedback Tools

| Tool | Description |
|------|-------------|
| `calibration_feedback` | Submit quality feedback for a block |
| `calibration_stats` | View per-block quality distributions (plus per-provider `llm_reliability` when `v4.llm_noise_profile` is on) |
| `report_outcome` | Report whether acting on recalled blocks actually worked (utility) |
| `outcome_stats` | Query recorded outcomes — corroborated vs. implicated blocks |
| `retrieval_diagnostics` | Analyze recent retrieval performance |

### Search Enhancement Tools

| Tool | Description |
|------|-------------|
| `expand_query` | not registered. Library function, not an MCP tool. |
| `smart_chunk` | not registered. Library function, not an MCP tool. |
| `chunk_and_index` | not registered. Library function, not an MCP tool. |
| `deduplicate_results` | not registered. Library function, not an MCP tool. |
| `dedup_search` | not registered. Library function, not an MCP tool. |

### Knowledge Enrichment Tools

| Tool | Description |
|------|-------------|
| `run_dream_cycle` | not registered. The registered tool is `dream_cycle`. |
| `dream_cycle_status` | not registered. No tool reads a dream-cycle status. |
| `compile_truth` | not registered. The dispatcher is `compiled_truth`, with actions `load`, `add_evidence`, and `contradictions`. |
| `get_compiled_truth` | not registered. Use `compiled_truth` action `load`, or `compiled_truth_load`. |
| `compiled_truth_load` | Load or create a compiled truth page for an entity |
| `compiled_truth_add_evidence` | Add timestamped evidence to an entity's truth page |
| `compiled_truth_contradictions` | Detect contradictions in an entity's evidence trail |
| `list_compiled_truths` | not registered. No tool lists compiled truth pages. |

### Vault Tools

| Tool | Description |
|------|-------------|
| `vault_scan` | Walk an Obsidian-style vault and return parsed blocks |
| `vault_sync` | Write a block back into the vault at a relative path |

### MIC/MAP Tools (v3.8.11)

| Tool | Description |
|------|-------------|
| `mic_convert_tool` | Convert between `mic@2` (text) and `mic-b` (binary) MIND IR formats. Auto-detect input. 8 MiB DoS guard. |
| `mic_inspect_tool` | Return a structural summary of a MIC graph (type/value/node counts, output index, per-value breakdown). |

Both tools take a `str` payload (text for `mic@2`, base64 for `mic-b`) and
return a JSON envelope (`{ok, ...}` on success; `{ok: false, error}` on
failure). The CLI equivalent is `mm mic convert / mm mic inspect`. See the
full format spec in [`docs/mic-map.md`](mic-map.md).

## Obsidian Graph View

When vault_sync writes a block, it can automatically append an Obsidian
`## Links` section that wires up MIND-Mem's internal KnowledgeGraph edges
as Obsidian wikilinks. This causes Obsidian's graph view to render the
same semantic relationships that MIND-Mem tracks internally — without
requiring users to author any links by hand.

### Enabling wikilinks

Pass `include_links: true` to `vault_sync`:

```json
{
  "tool": "vault_sync",
  "arguments": {
    "vault_root": "/path/to/vault",
    "block_id": "PRJ-mind-mem",
    "relative_path": "projects/mind-mem.md",
    "body": "The flagship memory product.",
    "include_links": true
  }
}
```

When the workspace `memory/knowledge_graph.db` contains outgoing edges from
`PRJ-mind-mem`, the written note will include:

```markdown
## Links
- [[prj-sqlite]] — depends_on
- [[prj-mem-os]] — supersedes
```

Obsidian resolves `[[prj-sqlite]]` to the note whose filename matches
(case-insensitively), creating a live graph edge. If no matching note
exists, Obsidian marks the link as unresolved — it will become live once
that block is synced.

### KG edge types rendered

Every `Predicate` value is rendered as-is:
`authored_by`, `depends_on`, `contradicts`, `supersedes`, `part_of`,
`mentioned_in`, `related_to`, `supports`, `refines`, `derived_from`,
`member_of`, `justified_by`, `owned_by`, `evidenced_by`, `same_as`.

When multiple edges share the same target slug (e.g. `depends_on` and
`related_to` both pointing at `prj-sqlite`), only one `[[slug]]` is
emitted with all predicate labels joined: `depends_on, related_to`.

### Without include_links

When `include_links` is `false` (the default) or the workspace has no
`memory/knowledge_graph.db`, the block is written without a `## Links` section.
This preserves backward-compatible behavior for vaults that do not use
Obsidian's graph view.

## Best Practices

1. Use `recall` for most queries — it's fast and well-tuned
2. Use `hybrid_search` when semantic matching matters more than keywords
3. Always use `propose_update` instead of direct file edits
4. Run `scan` periodically to check for contradictions
5. Run `dream_cycle` during idle periods to repair broken references and consolidate memory
6. Use `compiled_truth_load` to build per-entity knowledge pages that accumulate across sessions
7. Use `calibration_feedback` to improve retrieval quality over time — the system learns from your corrections
