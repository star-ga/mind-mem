[Back to the configuration reference](../configuration.md)

## General Settings

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `version` | string | `"5.0.8"` | Config file version. `init_workspace.py` writes the package version. |
| `schema_version` | string | absent | Not written by `init_workspace.py`. `schema_version.py` reads this key, then `version`, then `"1.0.0"`. The migration target `CURRENT_SCHEMA_VERSION` is `"2.1.0"`. A new file's `version` is the package version, which is already past that target, so those steps do not run. |
| `auto_capture` | bool | `true` | Run the capture engine automatically on session-end hooks. When `false`, `hooks/session-end.sh` exits without capturing signals. |
| `auto_recall` | bool | `true` | Show the health/recall context automatically on session start. When `false`, `hooks/session-start.sh` prints nothing. |
| `governance_mode` | string | `"detect_only"` | Decides whether an approved proposal is applied, and whether a write is refused when the config changed since it was bound. The scan reads the key of the same name in `memory/intel-state.json`. See Governance Modes below. |

Four keys were **removed** from the shipped defaults in 5.0.2 because nothing
read them — a setting no code consults is not a setting, it is a claim, and an
operator who moved one was told they had changed something they had not:

| Removed key | What it claimed | What to use instead |
| --- | --- | --- |
| `workspace_path` | "workspace root; relative paths resolved from the config file location" | The workspace is an argument, never a setting: pass it to the CLI/hook, or set `MIND_MEM_WORKSPACE`. |
| `scan_schedule` | `"daily"` / `"manual"` scan cadence | The daemon's job table (`cron_runner.JOB_DEFS`, job `intel_scan`) for automatic runs; `mind-mem-scan` for manual ones. |
| `mcp_acl` | which MCP tools need the admin scope | Nothing: the tool ACL is defined in the code (`mcp/infra/acl.py`), and a config file cannot move it. |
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
| `enforce` | As `propose` for the scan and for applies: nothing applies a proposal by itself. In both modes a write is refused, not only recorded, when the config changed since it was bound. |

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

When `init_workspace.py` creates the config, it sets `recall.backend` to `"bm25"`. The loader in `_recall_core._load_backend` uses scan when the key is missing. scan, tfidf, and bm25 are the same in-memory engine: the loader returns no separate object for them. An unknown spelling logs `unknown_recall_backend` and still uses that engine. `hybrid` is not one of the loader's known names. On a markdown store the loader warns and uses the in-memory engine. On a postgres block store it delegates this value to the store. Reciprocal Rank Fusion is `hybrid_recall.py`, selected by the CLI and MCP `backend` argument (and by that postgres delegation), not by writing `hybrid` into a markdown workspace file. The MCP server and CLI still resolve an explicit backend argument ahead of the file.

| Backend Value | Description | Dependencies |
| --- | --- | --- |
| `"scan"` / `"tfidf"` / `"bm25"` | In-memory BM25 full-text search. O(corpus) per query. Zero external dependencies. The init file writes `bm25`; a missing key is scan. Same engine either way. | None |
| `"sqlite"` | SQLite FTS5 index. O(log N) per query. Requires running `reindex` first to build the index. | None (stdlib sqlite3) |
| `"hybrid"` | RRF across BM25 and vector when the CLI or MCP `backend` argument is `hybrid`, or when a postgres block store delegates this config value. On a markdown store the config value is not a known loader name, so the loader warns and uses the in-memory engine. The RRF object falls back to BM25-only when vector dependencies are missing. | `sentence-transformers` |
| `"vector"` | Vector-only semantic search. Requires embedding model. Returns no backend when `recall_vector` cannot be imported, and the caller uses the in-memory engine. | `sentence-transformers` |

### RRF Fusion

These settings control Reciprocal Rank Fusion when `backend` is `"hybrid"`. RRF merges the ranked result lists from BM25 and vector search.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.rrf_k` | int | `60` | RRF smoothing constant. Higher values give more weight to lower-ranked results, reducing the dominance of top positions. `HybridBackend` drops a present value that is not numeric and positive, then uses 60. `init_workspace.load_config` clamps a numeric value to 1–200 and replaces a non-numeric value with 60. |
| `recall.bm25_weight` | float | `1.0` | Weight multiplier for the BM25 result list in RRF fusion. Same two readers as `rrf_k`: the hybrid constructor drops a non-numeric or non-positive value and uses 1.0; `load_config` clamps to 0–10. |
| `recall.vector_weight` | float | `1.0` | Weight multiplier for the vector result list in RRF fusion. Same wrong-value behaviour as `bm25_weight`. |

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
| `recall.onnx_backend` | string | absent | Read by `VectorBackend._embed_for_provider` (`recall_vector.py`). The missing-key value inside that call is `True`. Only the string `llama_cpp` (compared case-insensitively) inserts llama.cpp before fastembed. A boolean, including `true` and `false`, does not select a runtime. Fastembed, which is the ONNX embedder, is attempted either way. Any other string leaves the chain unchanged. |
| `recall.ollama_url` | string | `""` | Ollama endpoint for `embed_ollama` (v4.3.1). Accepts `host:port` or a full `http[s]://` URL. Precedence: this key > `OLLAMA_HOST` env var > `http://localhost:11434`. Lets a fleet node use a central Ollama server. |

### Vector Provider Settings

When `recall.backend` is `"vector"`, these additional keys configure the vector provider. All are read from the `recall` section.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `recall.provider` | string | `"local"` | Vector storage provider. Valid values: `"local"` (JSON file index), `"qdrant"` (Qdrant server), `"pinecone"` (Pinecone cloud). |
| `recall.model` | string | `"all-MiniLM-L6-v2"` | Embedding model name for the vector backend. A local folder passes the audit of `mm audit-model` before it is loaded. |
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
| `recall.pinecone_index` | string | `"mind-mem"` | Pinecone index name. |
| `recall.pinecone_namespace` | string | `"default"` | Pinecone namespace. |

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
| `recall.cross_encoder.top_k` | int | the request limit | How many cross-encoder hits are kept. Absent uses the request `limit` (`_recall_core.py` and `hybrid_recall.py`). |
| `recall.llm_rerank` | bool | `false` | When truthy, `_recall_core.py` reranks with a local model call. Any truthy value turns the block on, not only literal `true`. A false value skips it. |
| `recall.llm_rerank_url` | string | absent | Full generate endpoint. Absent uses `recall.ollama_url`, then `OLLAMA_HOST`, then `http://localhost:11434`, plus `/api/generate`. Read only when `llm_rerank` is truthy. |
| `recall.llm_rerank_model` | string | `"qwen3-coder:30b"` | Model tag for that rerank call. Read only when `llm_rerank` is truthy. |
| `recall.llm_rerank_weight` | float | `0.3` | Blend weight for that rerank. `float()` raises `ValueError` on a non-numeric value, and that happens only when `llm_rerank` is truthy. |
| `recall.rerank_depth` | int | absent | How many fused candidates the reranker may see. Absent, a non-int, or a value `<= 0` uses `min(50, 5 * limit)`. The result is then `max(limit, min(depth, 200))`. |
| `recall.namespace_properties` | object | searchable / inherit-global | Retrieval reachability declarations. `init_workspace` writes `searchable` and `inherit-global` for `defaults`, `workspace`, `shared`, and `agents/*`. A non-object raises `ValueError`. |
| `recall.strict_hybrid` | bool | `false` | When truthy, an empty BM25 arm raises instead of degrading to single-arm RRF. `bool()` is the test, so any truthy value turns it on. |
| `recall.auto_build_index` | bool | `false` | When truthy, the first hybrid recall builds a missing FTS5 index. Any truthy value turns it on. The scan and the index rank differently, which is why the default is off. |
| `recall.query_expansion.enabled` | bool | `false` | When truthy, hybrid search expands the query and fuses the variants. Any truthy value turns it on. |
| `recall.query_expansion.auto_enable` | bool | `true` | When the enabled flag is off, multi-hop and temporal queries still expand unless this is a real false value. A missing key is treated as true. A non-empty string does not turn it off. |
| `recall.query_expansion.llm.enabled` | bool | `false` | When truthy, expansion may call a model. Any truthy value turns that call on. A non-object `query_expansion` section is treated as empty. |
| `recall.retrieval.query_decomposition.enabled` | bool | `false` | When truthy, hybrid search splits a query and fuses the parts. Any truthy value turns it on. A non-object section is treated as empty. |
| `recall.retrieval.query_decomposition.auto_enable` | bool | `true` | When the enabled flag is off, a multi-hop query still decomposes unless this is a real false value. A missing key is treated as true. |
| `recall.retrieval.query_decomposition.max_subqueries` | int | `4` | Cap on decomposed parts. `int()` raises `ValueError` on a non-numeric value, and that error is caught so search continues on the original query. |

---

## Categories

Controls the category distiller, which auto-generates thematic summary files from memory blocks.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `categories.enabled` | bool | not set | Accepted, but nothing reads it: the `reindex` tool regenerates the category summaries on every run. |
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

These three keys are named here and not read yet. No module reads them from `mind-mem.json`. They do not replace a built-in prompt.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `prompts.observation_compress` | string | not read yet | Nothing reads this key. Listed under code owed. |
| `prompts.entity_extract` | string | not read yet | Nothing reads this key. Listed under code owed. |
| `prompts.category_distill` | string | not read yet | Nothing reads this key. Listed under code owed. |

---
