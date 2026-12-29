# MCP Tool Examples

Practical examples for each MIND-Mem MCP tool.

## recall

Search memory using BM25 with graph boost and knee cutoff.

```json
{
  "tool": "recall",
  "arguments": {
    "query": "database migration decision",
    "limit": 5
  }
}
```

**Response.** A JSON object with `_schema_version`, `backend`, `query`, `query_id`, `count`, `scoring_instant`, and `results`. Each hit carries `_id`, `type`, `score`, `excerpt`, `file`, `line`, and `status`. The identity field is `_id`.

## propose_update

Propose a memory update (requires human approval).

```json
{
  "tool": "propose_update",
  "arguments": {
    "block_type": "decision",
    "statement": "Use Redis for session caching",
    "rationale": "Lower latency than database queries for session reads",
    "tags": "caching,redis"
  }
}
```

## hybrid_search

Combined BM25 + vector + RRF fusion search.

```json
{
  "tool": "hybrid_search",
  "arguments": {
    "query": "authentication flow design",
    "limit": 10
  }
}
```

## find_similar

Find the blocks that past searches returned together with a given block. A block that no search returned beside others gives an empty list.

```json
{
  "tool": "find_similar",
  "arguments": {
    "block_id": "DEC-20260215-001",
    "limit": 5
  }
}
```

## intent_classify

Classify a query's intent type.

```json
{
  "tool": "intent_classify",
  "arguments": {
    "query": "When did we decide to use PostgreSQL?"
  }
}
```

**Response.** One WHEN pattern matches (`when`) out of eight, so with no adaptation weight the confidence is 0.25:

```json
{
  "_schema_version": "1.0",
  "query": "When did we decide to use PostgreSQL?",
  "intent": "WHEN",
  "confidence": 0.25,
  "sub_intents": [],
  "params": {
    "expansion": "date",
    "graph_depth": 1,
    "rerank": "temporal"
  }
}
```

## scan

Run integrity scan for contradictions, drift, and dead decisions.

```json
{
  "tool": "scan",
  "arguments": {}
}
```

## list_contradictions

Show open contradictions between decisions.

```json
{
  "tool": "list_contradictions",
  "arguments": {}
}
```

## index_stats

Show memory index statistics.

```json
{
  "tool": "index_stats",
  "arguments": {}
}
```

**Response keys** when an FTS index file exists: `_schema_version`, `fts_index_exists`, `total_blocks`, `last_build`, `stale_files`, `db_size_bytes`, `mind_kernels`, `mind_kernel_compiled`, `mind_kernel_protected`. Counts come from that workspace. A markdown workspace with no FTS file reports per-kind `*_blocks` counts instead of `total_blocks`.

## category_summary

Get category-based topic summaries.

```json
{
  "tool": "category_summary",
  "arguments": {
    "topic": "decision",
    "limit": 3
  }
}
```

## prefetch

Pre-assemble context based on conversation signals.

```json
{
  "tool": "prefetch",
  "arguments": {
    "signals": "database, migration, PostgreSQL",
    "limit": 5
  }
}
```

## reindex

Rebuild FTS5 and optional vector index.

```json
{
  "tool": "reindex",
  "arguments": {
    "include_vectors": false
  }
}
```

## approve_apply

Apply a staged proposal. `dry_run` defaults to true. This call sets it false, which applies the proposal. The id must match `P-YYYYMMDD-NNN`.

```json
{
  "tool": "approve_apply",
  "arguments": {
    "proposal_id": "P-20260215-001",
    "dry_run": false,
    "proposal_digest": "0f3c1b5e7a9d2c4e6f8091a2b3c4d5e6"
  }
}
```

`proposal_digest` is optional. It is the `Digest` line of `mm review --show`.
When the stored proposal has another digest, the reply says so and nothing
changes. Without it the approval lands what the proposal file holds.

## rollback_proposal

Roll back a previously applied proposal.

```json
{
  "tool": "rollback_proposal",
  "arguments": {
    "receipt_ts": "20260215-143000",
    "reason": "The applied statement named the wrong cache"
  }
}
```

## memory_evolution

Show how a block is used: importance, access, keywords. It shows no edits.

```json
{
  "tool": "memory_evolution",
  "arguments": {
    "block_id": "DEC-20260215-001"
  }
}
```

## delete_memory_item

Delete a memory block by ID, and withhold every block derived from it.

```json
{
  "tool": "delete_memory_item",
  "arguments": {
    "block_id": "T-20260101-003",
    "rationale": "Task completed and archived"
  }
}
```

A reply with `erase_incomplete` is a partial erase: `source_removed`, `tombstoned` and `still_live`
say what was done, and `error` says how to finish it. `other_copies` names each namespace that still
holds a block of that id: a delete removes the block of the workspace store only
([GOVERNED_WRITES.md](GOVERNED_WRITES.md)).

## export_memory

Export memory as JSONL. `include_metadata` defaults to false. This call sets it true.

```json
{
  "tool": "export_memory",
  "arguments": {
    "format": "jsonl",
    "include_metadata": true
  }
}
```

## list_mind_kernels / get_mind_kernel

List and read MIND scoring kernels.

```json
{
  "tool": "list_mind_kernels",
  "arguments": {}
}
```

```json
{
  "tool": "get_mind_kernel",
  "arguments": {
    "name": "bm25"
  }
}
```
