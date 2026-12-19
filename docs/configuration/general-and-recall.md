[Back to the configuration reference](../configuration.md)

## General Settings

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `version` | string | `"4.4.0"` | Config file version. Set automatically by `init_workspace.py`. |
| `schema_version` | string | `"2.1.0"` | Workspace schema version. Used by `schema_version.py` for migrations. Falls back to `version` if absent. |
| `auto_capture` | bool | `true` | Run the capture engine automatically on session-end hooks. When `false`, `hooks/session-end.sh` exits without capturing signals. |
| `auto_recall` | bool | `true` | Show the health/recall context automatically on session start. When `false`, `hooks/session-start.sh` prints nothing. |
| `governance_mode` | string | `"detect_only"` | Controls how the intelligence scan handles findings. See Governance Modes below. |

Three keys were **removed** from the shipped defaults in 5.0.2 because nothing
read them — a setting no code consults is not a setting, it is a claim, and an
operator who moved one was told they had changed something they had not:

| Removed key | What it claimed | What to use instead |
| --- | --- | --- |
| `workspace_path` | "workspace root; relative paths resolved from the config file location" | The workspace is an argument, never a setting: pass it to the CLI/hook, or set `MIND_MEM_WORKSPACE`. |
| `scan_schedule` | `"daily"` / `"manual"` scan cadence | The daemon's job table (`cron_runner.JOB_DEFS`, job `intel_scan`) for automatic runs; `mind-mem-scan` for manual ones. |
| `mcp_rate_limit` | `max_calls_per_minute` / `query_timeout_seconds` | `limits.rate_limit_calls_per_minute` and `limits.query_timeout_seconds` — the same two numbers under the names the limiter actually reads. |

Keys already present in an existing `mind-mem.json` are ignored, not rejected;
there is nothing to migrate, because there was no behaviour to preserve.
`tests/test_config_keys_have_readers.py` is the gate: a `DEFAULT_CONFIG` key
with no reader under `src/` or `hooks/` fails the build.

### Governance Modes

| Mode | Behavior |
| --- | --- |
| `detect_only` | Detect contradictions and drift but take no action. Findings are written to intelligence reports only. |
| `propose` | Detect findings and generate fix proposals in `intelligence/proposed/`. Proposals require explicit human approval via `approve_apply`. |
| `enforce` | Detect findings, generate proposals, and auto-apply approved proposals. Use with caution. |

### Consensus voting on contradictions (`governance.consensus`)

Opt-in, **default off**. When enabled, a contradiction that no deterministic
strategy can settle -- same date, same priority, same scope specificity, the
`manual_review` fallback -- consults a multi-agent quorum before it is handed
to a human. It is only ever reached where `manual_review` would have been the
verdict, so it can never override timestamp/confidence/scope priority.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `governance.consensus.enabled` | bool | `false` | Consult the quorum on `manual_review` contradictions. Off: `intelligence/VOTES.md` is never read and resolution is byte-identical to a workspace without the file. |
| `governance.consensus.quorum_threshold` | float | `0.66` | Winning share of the weighted vote. Values outside `(0, 1]` fall back to the default. |
| `governance.consensus.min_votes` | int | `2` | Distinct agents required. Below it the outcome is `insufficient_votes` and the contradiction stays `manual_review` -- which is the single-operator case. |
| `namespaces.<agent_id>.trust_weight` | float | `1.0` | Per-agent vote weight. `0` excludes the agent. A vote block cannot set its own weight; only this config can. |

Votes live in `intelligence/VOTES.md` as ordinary blocks:

```
[V-20260201-001]
Contradiction: CONTRA-001
Agent: agent-alice
Choice: D-20260201-001
Status: active
Rationale: matches the shipped schema
```

Three properties are load-bearing:

* **Vote blocks pass through the admission filter.** A vote a governance gate
  has not admitted (`quarantined`, `pending`, or any status the package does
  not recognise) is not counted, so an ingest door cannot vote.
* **The winner must be one of the two contradicting blocks.** A quorum for any
  other id is refused rather than written onto a supersede proposal.
* **The winner is staged, never applied.** It becomes a `pending-review`
  proposal in `intelligence/proposed/RESOLUTIONS_PROPOSED.md` under strategy
  `consensus_quorum`; applying it stays `approve_apply`'s job.

```json
{
  "governance": { "consensus": { "enabled": true, "quorum_threshold": 0.66, "min_votes": 2 } },
  "namespaces": { "agent-alice": { "trust_weight": 1.5 } }
}
```

---

## Recall Settings

The `recall` section controls the search and retrieval engine. All keys are nested under `"recall"` in the config.

### Backend Selection

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.backend` | string | `"bm25"` | Recall backend to use. Determines the primary search strategy. See Backend Values below. |

When `init_workspace.py` creates the config, it sets `recall.backend` to `"bm25"`. The MCP server and CLI resolve the backend at query time: CLI flag takes precedence over config, which takes precedence over the default.

| Backend Value | Description | Dependencies |
| --- | --- | --- |
| `"scan"` / `"tfidf"` / `"bm25"` | In-memory BM25 full-text search. O(corpus) per query. Zero external dependencies. | None |
| `"sqlite"` | SQLite FTS5 index. O(log N) per query. Requires running `reindex` first to build the index. | None (stdlib sqlite3) |
| `"hybrid"` | BM25 + Vector search with Reciprocal Rank Fusion. Falls back to BM25-only if vector dependencies are missing. | `sentence-transformers` |
| `"vector"` | Vector-only semantic search. Requires embedding model. | `sentence-transformers` |

### RRF Fusion

These settings control Reciprocal Rank Fusion when `backend` is `"hybrid"`. RRF merges the ranked result lists from BM25 and vector search.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.rrf_k` | int | `60` | RRF smoothing constant. Higher values give more weight to lower-ranked results, reducing the dominance of top positions. |
| `recall.bm25_weight` | float | `1.0` | Weight multiplier for the BM25 result list in RRF fusion. |
| `recall.vector_weight` | float | `1.0` | Weight multiplier for the vector result list in RRF fusion. |

### Result Filtering

These settings control post-retrieval filtering and adaptive truncation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.knee_cutoff` | bool | `true` | Enable adaptive knee-point truncation. When enabled, results are cut at the steepest score drop instead of a fixed top-K. |
| `recall.min_score` | float | `0.0` | Minimum score threshold. Results below this score are discarded after retrieval. |

### Vector Search

These settings control the vector/embedding-based search component.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.vector_enabled` | bool | `false` | Enable the vector search backend. When `false`, hybrid mode falls back to BM25-only. |
| `recall.vector_model` | string | `"all-MiniLM-L6-v2"` | Embedding model name for the hybrid backend. Used by `HybridBackend`. |
| `recall.onnx_backend` | bool | `false` | Use ONNX runtime for local embedding inference instead of PyTorch. |
| `recall.ollama_url` | string | `""` | Ollama endpoint for `embed_ollama` (v4.3.1). Accepts `host:port` or a full `http[s]://` URL. Precedence: this key > `OLLAMA_HOST` env var > `http://localhost:11434`. Lets a fleet node use a central Ollama server. |

### Vector Provider Settings

When `recall.backend` is `"vector"`, these additional keys configure the vector provider. All are read from the `recall` section.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.provider` | string | `"local"` | Vector storage provider. Valid values: `"local"` (JSON file index), `"qdrant"` (Qdrant server), `"pinecone"` (Pinecone cloud). |
| `recall.model` | string | `"all-MiniLM-L6-v2"` | Embedding model name for the vector backend. |
| `recall.index_path` | string | `".mind-mem-vectors"` | Directory for the local vector index files. Relative to workspace root. |
| `recall.dimension` | int | `null` | Embedding dimension. Auto-detected from the model if not set. |

#### Qdrant Provider

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.qdrant_url` | string | `"http://localhost:6333"` | Qdrant server URL. |
| `recall.qdrant_collection` | string | `"mind-mem"` | Qdrant collection name. |

Requires: `pip install qdrant-client`

#### Pinecone Provider

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `PINECONE_API_KEY` (env var) | string | (none) | **Required.** Pinecone API key. Must be set via environment variable (not config file). |
| `recall.pinecone_environment` | string | (none) | Pinecone environment (e.g., `"us-east-1-aws"`). Required when provider is `"pinecone"`. |
| `recall.pinecone_index` | string | `"mind-mem"` | Pinecone index name. |

Requires: `pip install pinecone` (v3+)

### RM3 Query Expansion

RM3 (Relevance Model 3) performs pseudo-relevance feedback to expand the original query with terms from top-ranked results. Skipped automatically for adversarial queries.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.rm3.enabled` | bool | `false` | Enable RM3 dynamic query expansion. |
| `recall.rm3.alpha` | float | `0.6` | Interpolation weight between original query and expansion terms. `1.0` = original query only; `0.0` = expansion terms only. |
| `recall.rm3.fb_terms` | int | `10` | Number of expansion terms to extract from feedback documents. |
| `recall.rm3.fb_docs` | int | `5` | Number of top-ranked feedback documents to analyze. |
| `recall.rm3.min_idf` | float | `1.0` | Minimum IDF threshold for expansion terms. Filters out overly common terms. |

### Cross-Encoder Reranking

Optional neural reranking stage that rescores BM25 results using a cross-encoder model.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.cross_encoder.enabled` | bool | `false` | Enable cross-encoder reranking. |
| `recall.cross_encoder.model` | string | `"cross-encoder/ms-marco-MiniLM-L-6-v2"` | Hugging Face model name for cross-encoder scoring. |
| `recall.cross_encoder.blend_weight` | float | `0.6` | Blend factor between cross-encoder and original BM25 scores. `0.6` = 60% cross-encoder + 40% BM25. |

---

## Categories

Controls the category distiller, which auto-generates thematic summary files from memory blocks.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `categories.enabled` | bool | `true` | Enable category distillation. When `true`, the `reindex` tool regenerates category summaries. |
| `categories.extra_categories` | object | `{}` | Custom category definitions. Maps category name to a list of keyword strings. If a category name matches a built-in category, the keywords are appended. Otherwise a new category is created. |

### Extra Categories Example

```json
{
  "categories": {
    "enabled": true,
    "extra_categories": {
      "billing": ["invoice", "payment", "stripe", "subscription"],
      "deployment": ["deploy", "rollout", "release", "ci/cd"]
    }
  }
}
```

The built-in categories (infrastructure, security, database, api, testing, etc.) are defined in `category_distiller.py` and are always available. Extra categories extend or supplement them.

---

## Prompts

Reserved prompt override slots for future LLM-powered compression and extraction steps. Currently these keys are placeholders defined in `mind-mem.example.json`. When non-empty, they override the default system prompts used by the corresponding module.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `prompts.observation_compress` | string | `""` | Custom system prompt for the observation compression layer (`observation_compress.py`). When empty, the built-in `COMPRESS_SYSTEM_PROMPT` is used. |
| `prompts.entity_extract` | string | `""` | Custom system prompt for entity extraction. |
| `prompts.category_distill` | string | `""` | Custom system prompt for category distillation. |

---

