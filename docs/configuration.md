# Configuration Reference

MIND-Mem is configured via `mind-mem.json` in your workspace root. This file is created automatically by `init_workspace.py`. Missing features use their documented defaults; enabling a feature may require additional fields, such as the explicit day limits for content-category lifetimes.

A section, a number or a switch of a wrong type (`"limits": 5`) stops no recall and no chat: a number and a switch take
their default, the features of such a section are off, and one warning (`config_field_ignored`) names the field. The served
ledger stays on: only `false` turns it off. A wrong `block_store` and a wrong `recall.namespace_properties` are
refused with the cause, because a default would read another store or show a namespace that you took out.

A model, embedding, rerank or vector server and a federation peer at a loopback or private address is asked with no proxy,
whatever `http_proxy`, `https_proxy`, `all_proxy` or the system settings say. A name with no dot, a name that ends in
`.local`, `.lan`, `.internal`, `.home.arpa` or the like, and a name that resolves to such an address count as private. A
public address keeps the proxy. A name of your own network that does not resolve at the moment is not known to be
private: list it in `no_proxy`.

---

## Full Configuration

This example covers the common settings. Opt-in declarations, including
[content-category lifetimes](content-lifecycle.md) and
[closed slots](design/m4-closed-set-slots-implementation.md), are documented
separately with their required fields.

```json
{
  "version": "5.0.7",
  "auto_capture": true,
  "auto_recall": true,
  "governance_mode": "detect_only",
  "recall": {
    "backend": "bm25",
    "rrf_k": 60,
    "bm25_weight": 1.0,
    "vector_weight": 1.0,
    "vector_enabled": false,
    "vector_model": "all-MiniLM-L6-v2",
    "provider": "local",
    "model": "all-MiniLM-L6-v2",
    "index_path": ".mind-mem-vectors",
    "dimension": null,
    "qdrant_url": "http://localhost:6333",
    "qdrant_collection": "mind-mem",
    "pinecone_environment": "",
    "pinecone_index": "mind-mem",
    "rm3": {
      "enabled": false,
      "alpha": 0.6,
      "fb_terms": 10,
      "fb_docs": 5,
      "min_idf": 1.0
    },
    "cross_encoder": {
      "enabled": false,
      "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
      "blend_weight": 0.6
    }
  },
  "categories": {
    "enabled": true,
    "extra_categories": {}
  },
  "extraction": {
    "enabled": false,
    "model": "qwen3.5:9b",
    "backend": "auto"
  },
  "prompts": {
    "observation_compress": "",
    "entity_extract": "",
    "category_distill": ""
  },
  "proposal_budget": {
    "per_run": 3,
    "per_day": 6,
    "backlog_limit": 30
  },
  "compaction": {
    "archive_days": 90,
    "snapshot_days": 30,
    "log_days": 180,
    "signal_days": 60
  },
  "auto_ingest": {
    "enabled": false,
    "transcript_scan": true,
    "entity_ingest": true,
    "intel_scan": true
  },
  "limits": {
    "max_recall_results": 100,
    "max_similar_results": 50,
    "max_prefetch_results": 20,
    "max_category_results": 10,
    "query_timeout_seconds": 30,
    "rate_limit_calls_per_minute": 120
  },
  "observability": {
    "otel_endpoint": null,
    "prom_port": 9090
  },
  "block_store": {
    "backend": "markdown",
    "dsn": ""
  }
}
```

---

## Auth Settings (v3.2.0)

The `api.auth` section controls how the REST API authenticates requests.

### Auth Mode

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `api.auth.mode` | string | `"bearer"` | Auth strategy. Valid values: `"bearer"` (env-var tokens), `"oidc"` (JWT SSO), `"api_keys"` (mmk_live_* keys), `"combined"` (bearer + api_keys, OIDC via /v1/auth/oidc/callback). |

### MCP Static-token Namespace Identity

The MCP HTTP server's built-in static verifier assigns the user and admin
credentials the verified principals `mind-mem-user` and `mind-mem-admin`; REST
and the stdlib HTTP transport give the same credentials the same principals.
An ACL entry named `user` or `admin` (the older REST names) applies to the
static token when the file has no entry for its canonical principal.
Their `client_id` values identify rate-limit buckets; `client_id` alone is
never a namespace identity. A custom token verifier must provide a verified
`sub` (or `agent_id`) claim for a namespaced call. A present token without a
verified principal is refused rather than treated as an unbound operator.

Namespace visibility remains an explicit workspace policy. For example, a
deployment that gives the static user shared read access and the static admin
shared plus agent read/write access can use:

```json
{
  "default_policy": "read",
  "agents": {
    "mind-mem-user": {
      "namespaces": ["shared"],
      "read": ["shared"],
      "write": []
    },
    "mind-mem-admin": {
      "namespaces": ["shared", "agents/*"],
      "read": ["shared", "agents/*"],
      "write": ["shared", "agents/*"]
    }
  }
}
```

When migrating from a verifier that used an arbitrary `client_id` as an
agent name, add the verified subject and an explicit matching entry to
`mind-mem-acl.json`; do not rely on the client id fallback. Existing root-level
corpus paths also need explicit read coverage if the deployment intends the
static principals to see them. Calls with no token and no pre-bound transport
identity remain the legacy unbound stdio/operator path. Each observed tool
call captures its authentication metadata once, so nested calls cannot switch
principal partway through a request.

`default_policy: "deny"` gives an unmatched principal no namespace access.
The `"read"` default permits shared reads. Exact, pattern, and `"*"` entries
take precedence over that fallback; explicit empty `read` grants deny reads.
Authenticated consolidation previews, staleness expansion, and project profiles
use the same admitted namespace corpus as recall, including live source status.
Consolidation suggestions and profile text are rebuilt from canonical source
blocks rather than cached index content.

### OIDC Configuration

Set these **environment variables** when `api.auth.mode` is `"oidc"` or `"combined"`:

| Variable | Description |
| --- | --- |
| `OIDC_ISSUER` | Issuer URL, e.g. `https://dev-123.okta.com/oauth2/default` |
| `OIDC_CLIENT_ID` | Application client ID from your identity provider |
| `OIDC_CLIENT_SECRET` | Application client secret (server-side only) |
| `OIDC_AUDIENCE` | Expected `aud` claim, e.g. `api://mind-mem` |
| `MIND_MEM_OIDC_ADMIN_SCOPES` (v3.2.1) | Space/comma-separated list of JWT scope names that grant admin access. Default: `"mind-mem.admin admin"`. Override when your IdP uses a different scope convention — e.g. set to `"roles:platform-admin"` for an Okta custom scope, or `"prod:mindmem:admin"` for an Auth0 namespaced permission. |

When OIDC is configured (both `OIDC_ISSUER` and `OIDC_AUDIENCE` are
set), every bearer token is first probed as a JWT:

- Valid JWT → agent authenticates; scopes drive the admin gate.
- JWT that fails signature / audience / expiry validation → 401.
- Non-JWT token → falls through to the `MIND_MEM_TOKEN` /
  `MIND_MEM_ADMIN_TOKEN` static-token path.

JWT `iat` handling follows PyJWT's issuance-time validation. When `iat` is
present it is converted to an integer timestamp and checked against the current time;
future timestamps are rejected with zero configured clock leeway. A missing
`iat` remains accepted for compatibility. Malformed `iat` values are rejected
as invalid tokens.

Supported providers via preset factories in `OIDCProvider`:

| Provider | Factory method |
| --- | --- |
| Okta | `OIDCProvider.for_okta(domain, client_id, client_secret, audience)` |
| Auth0 | `OIDCProvider.for_auth0(domain, client_id, client_secret, audience)` |
| Google Workspace | `OIDCProvider.for_google_workspace(client_id, client_secret, audience)` |
| Azure AD / Entra ID | `OIDCProvider.for_azure_ad(tenant_id, client_id, client_secret, audience)` |

### Per-Agent API Keys

| Variable | Description |
| --- | --- |
| `MIND_MEM_API_KEY_DB` | Filesystem path for the SQLite key store. Required to enable mmk_* keys. |
| `MIND_MEM_ENV` | `"production"` (default) issues `mmk_live_*` keys; any other value issues `mmk_test_*` keys. |

Keys are created via the admin REST endpoints:

```
POST   /v1/admin/api_keys               → create (returns raw key once)
GET    /v1/admin/api_keys               → list (key_hash never exposed)
DELETE /v1/admin/api_keys/{key_id}      → revoke
POST   /v1/admin/api_keys/{key_id}/rotate → rotate (revoke old, issue new)
```

All admin endpoints require an admin credential. A revoked key cannot be
rotated (`409`). The names `mind-mem-admin`, `mind-mem-user`, `admin`, `user`,
`anonymous` and `oidc-user` are reserved and get no key.

A key created or rotated over REST belongs to the party of the caller that asked
for it, and that party does not approve its own proposals
([Separation of duties](governance.md#separation-of-duties)). To give a person or
an agent a key that approves for others, issue it from a shell:

```bash
MIND_MEM_API_KEY_DB=/path/to/keys.db python3 -m mind_mem.api.issue_key --agent-id alice --scope admin
```

### Audit Attribution

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `observability.audit_agent_attribution` | bool | `true` | When true, every governance audit record carries the authenticated `agent_id` in its metadata and `actor` field. Set via the `current_agent_id` contextvar in `mind_mem.audit_context` (re-exported from `mind_mem.api.rest`, which sets it but no longer owns it). Any transport can bind the same identity with `audit_context.bind_current_agent()` at its entry point. |

---

## Block Store Settings (v3.2.0)

The `block_store` section selects the storage backend for block persistence.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `backend` | string | `"markdown"` | Storage backend. Valid values: `"markdown"`, `"encrypted"`, `"postgres"`. |
| `dsn` | string | `""` | PostgreSQL connection string. Required when `backend = "postgres"`. |

### Postgres Backend

```json
{
  "block_store": {
    "backend": "postgres",
    "dsn": "postgresql://user:password@localhost:5432/mind_mem"
  }
}
```

Install the optional dependency before enabling the Postgres backend:

```bash
pip install "mind-mem[postgres]"
```

See `docs/storage-backends.md` for a full setup guide including Docker Compose and schema details.

---

## General Settings

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `version` | string | `"5.0.7"` | Config file version. `init_workspace.py` writes the package version. |
| `schema_version` | string | absent | Not written by `init_workspace.py`. `schema_version.py` reads this key, then `version`, then `"1.0.0"`. The migration target `CURRENT_SCHEMA_VERSION` is `"2.1.0"`. A new file's `version` is the package version, which is already past that target, so those steps do not run. |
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

These three keys are named here and not read yet. No module reads them from `mind-mem.json`. They do not replace a built-in prompt.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `prompts.observation_compress` | string | not read yet | Nothing reads this key. Listed under code owed. |
| `prompts.entity_extract` | string | not read yet | Nothing reads this key. Listed under code owed. |
| `prompts.category_distill` | string | not read yet | Nothing reads this key. Listed under code owed. |

---

## Extraction (LLM Backend)

Controls the LLM used for memory extraction from transcripts and text. Added multi-backend support in v3.1.0.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `extraction.enabled` | bool | `false` | Enable LLM-based extraction. When `false`, only deterministic rule-based capture runs. `llm_extractor._DEFAULT_CONFIG` is the missing-key default. |
| `extraction.model` | string | `"qwen3.5:9b"` | Model identifier. For Ollama: the model tag (for example `mind-mem:4b` or `qwen3.5:9b`). For vLLM / OpenAI-compat: the served model name. For llama-cpp: absolute path to the GGUF file. |
| `extraction.backend` | string | `"auto"` | LLM backend. See Backend Values below. |
| `extraction.ollama_url` | string | `""` | Ollama endpoint for extraction (v4.3.1). Accepts `host:port` or a full `http[s]://` URL. Precedence: this key > `OLLAMA_HOST` env var > `http://localhost:11434`. |
| `extraction.enrich_on_recall` | bool | `false` | `llm_extractor.py` reads this with a truthiness test. Any truthy value runs recall enrichment. A false value skips it. Missing uses false. |

Recall enrichment additionally requires `extraction.enrich_on_recall: true`
(default `false`). It validates bounded entity/fact fields and closed category
vocabularies. Names and claims must be literal spans of the first 2,000 source
characters supplied to the model. Configured redaction screens that input before
the model call and screens returned annotation fields before serving. A rejected
or malformed annotation is withheld; it cannot replace the ranked excerpt.

`llm_enrichment` records the input digest, block/file identity and validation
scope. Its `semantic_verification` remains `not_established`: a source span
does not prove truth, entailment or the model's classification. These annotations
are an `unproven_supplement`, outside the ranked recall attestation. Standalone
`extract_entities` / `extract_facts` return bounded model proposals; they do not
authorize writes or certify semantic correctness.

### Backend Values

| Value | Description | Typical setup |
| --- | --- | --- |
| `"ollama"` | Ollama daemon — endpoint resolves `extraction.ollama_url` > `OLLAMA_HOST` env > `http://localhost:11434` | `ollama serve` + `ollama create mind-mem:4b -f Modelfile`; for a central server set `OLLAMA_HOST=<host>:11434` |
| `"vllm"` | Local vLLM OpenAI-compatible server | `vllm serve <model> --port 8000` → set `MIND_MEM_VLLM_URL` if non-default |
| `"openai-compatible"` | Any OpenAI-compatible endpoint (LM Studio, llama-server, TGI, OpenAI itself, Anthropic via proxy, etc.) | Set `MIND_MEM_LLM_BASE_URL` and optional `MIND_MEM_LLM_API_KEY` |
| `"llama-cpp"` | In-process `llama-cpp-python` | `pip install llama-cpp-python`; set `extraction.model` to GGUF path |
| `"transformers"` | In-process HuggingFace transformers | `pip install transformers torch`; slowest, no daemon required |
| `"auto"` | Try ollama, then each local model server that answers (vllm and openai-compatible among them), then llama-cpp, then transformers, until one returns a non-empty response | Missing-key default |

### mind-mem:4b (Recommended)

Full fine-tune of Qwen3.5-4B on STARGA-curated MIND-Mem corpus. The pinned Q4_K_M file `mind-mem-4b-Q4_K_M.gguf` is 2,708,803,840 bytes (~2.7 GB) in `model_pin.py`. It is published from [star-ga/mind-mem-4b](https://huggingface.co/star-ga/mind-mem-4b). Point `extraction.model` at `mind-mem:4b` and `extraction.backend` at `ollama` when that local tag is the one you want. Empirical on RTX 3080: 104 tok/s generation, 1585 tok/s prefill.

---

## Proposal Budget

Controls how many proposals the intelligence scan generates, preventing overload of the review queue.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `proposal_budget.per_run` | int | `3` | Maximum proposals generated per scan run. |
| `proposal_budget.per_day` | int | `6` | Maximum proposals generated per calendar day. Resets at midnight. |
| `proposal_budget.backlog_limit` | int | `30` | Pause all proposal generation when the number of pending (unapproved) proposals in `intelligence/proposed/` exceeds this limit. A scan stops at half of it, rounded down (with `1` it stages nothing), and leaves the rest to other proposals. |

---

## Compaction

Controls automated workspace maintenance -- archiving old blocks, removing expired snapshots, and cleaning up stale logs and signals.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `compaction.archive_days` | int | `90` | Archive completed/canceled task blocks and superseded/revoked decision blocks older than this many days. Blocks are moved to `*_ARCHIVE.md` files, not deleted. |
| `compaction.snapshot_days` | int | `30` | Remove apply-engine snapshots (from `intelligence/state/snapshots/`) older than this many days. Snapshots can be recreated from git history. |
| `compaction.log_days` | int | `180` | Archive daily summary logs older than this many days. |
| `compaction.signal_days` | int | `60` | Remove resolved or rejected signals from `intelligence/SIGNALS.md` older than this many days. |

---

## Auto-Ingest

Controls the automated ingestion pipeline managed by `cron_runner.py`. When enabled, periodic jobs scan transcripts, extract entities, and run intelligence scans.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `auto_ingest.enabled` | bool | `false` | Master toggle for the auto-ingest pipeline. When `false`, all periodic jobs are disabled regardless of individual toggles. Checked by the session-end hook, which reads only the transcript that the client names for the session that ends (`transcript_path` on stdin). |
| `auto_ingest.transcript_scan` | bool | `true` | Enable the transcript scan job (`transcript_capture.py --scan-recent`). Scans the transcripts of **every** project below `~/.claude/projects` that changed in the last day, not only the one of this workspace; set it to `false` to keep the transcripts of other projects out. It runs only from the cron entry or the daemon interval that you set. Default schedule: every 6 hours. |
| `auto_ingest.entity_ingest` | bool | `true` | Enable the entity ingestion job (`entity_ingest.py`). Extracts entities (projects, tools, people) from signals and logs. Default schedule: daily at 3am. |
| `auto_ingest.intel_scan` | bool | `true` | Enable the intelligence scan job (`intel_scan.py`). Runs contradiction detection, drift analysis, and briefing generation. Default schedule: daily at 3am. |
| `auto_ingest.session_summary` | bool | `false` | **Opt-in ingest door.** Enable the session-summary job (`session_summarizer.py --scan-recent`). Summarises recent Claude Code transcripts into `summaries/daily/<date>.md` plus a linking signal in `intelligence/SIGNALS.md`. Off unless set: the job reads transcripts from **outside** the workspace (`~/.claude/projects`). |

Individual job toggles are only checked when `auto_ingest.enabled` is `true`. When the master toggle is off, no jobs run.

`session_summary` is the one job whose per-job default is `false`. With no
config, `--job all` dispatches exactly the three default-on jobs and does not
mention the opt-in one — an ingest door has to be asked for by name.

**What it writes, and why it is not recallable.** Both of its writes are
admitted through the governance gate under `IngestTier.AUTO_CAPTURE`, whose
`INITIAL_STATUS` row is `pending`. `pending` is not in the servable
allow-list, so a session summary and its linking signal are withheld from
recall until a governance proposal releases them. The summary block declares
`Status: pending` in the block itself rather than relying on
`summaries/` happening to sit outside the indexed corpus.

To run it from the daemon instead of cron, give it an interval:

```json
{
  "daemon": {
    "enabled": true,
    "session_summary": { "auto_interval_seconds": 3600 }
  }
}
```

`auto_interval_seconds` defaults to `0` (off) exactly like every other daemon
task; `mm daemon --once` then writes one dated summary per new transcript, and
the transcript content-hash dedup stops a second run from rewriting it.

---

## Streaming Ingest Rate Limit

Per-client rate limiting for the `POST /ingest` webhook (`mm ingest-serve`).
Off unless `streaming.enabled` is `true`; with it off the webhook has no
rate-limit leg at all and behaves exactly as it did before 5.0.1.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `streaming.enabled` | bool | `false` | Master toggle for the front gate. Off: no limiter, no counters, and `stream_status` reports no `ingest_door` key. |
| `streaming.rate_limit.tokens_per_second` | float | `20` | Refill rate of the token bucket **each** client gets. Omit the whole `rate_limit` block to arm the gate's telemetry without throttling anything. |
| `streaming.rate_limit.burst` | float | `40` | Bucket size — the burst **each** client may spend before refill matters. |
| `streaming.rate_limit.max_clients` | int | `1024` | How many distinct `client_id` values keep their own bucket; the least-recently-used one is evicted past this. A **memory** bound, not an authentication one. |

```json
{
  "streaming": {
    "enabled": true,
    "rate_limit": { "tokens_per_second": 20, "burst": 40, "max_clients": 1024 }
  }
}
```

The client is read from the `X-Client-Id` request header, falling back to the
peer address. A refused request gets **HTTP 429** before its body reaches the
write-ahead log or the queue, so one flooding producer cannot spend another
producer's allowance — the cross-client denial of service the per-client
keying exists to prevent.

**The header identifies, it does not authenticate.** A producer free to invent
a fresh `client_id` per request is not throttled by per-client accounting under
any keying. Authenticate upstream if that matters.

**This gate stores nothing.** It decides who may knock; what gets stored is
decided by the ingest door's single governed write, which admits every event
under `IngestTier.EXTERNAL_INGEST` and therefore lands it `Status:
quarantined` — withheld from recall until a governance proposal releases it.
Queue depth (`queue_depth`), the 429 count (`rate_limited`) and how many
queued events the drain has written (`applied`) are visible through the
`stream_status` MCP tool, under its `ingest_door` key.

---

## Limits

Controls MCP server numeric limits for result caps, timeouts, and rate limiting. All values are integers. Missing keys fall back to their defaults. A value `int()` cannot parse is left at the default (`mcp/infra/config.py` `_get_limits`).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `limits.max_recall_results` | int | `100` | Maximum results cap for the `recall` and `hybrid_search` tools. User-provided `limit` values are clamped to `[1, max_recall_results]`. |
| `limits.max_similar_results` | int | `50` | Maximum results cap for the `find_similar` tool. |
| `limits.max_prefetch_results` | int | `20` | Maximum results cap for the `prefetch` tool. |
| `limits.max_category_results` | int | `10` | Maximum category summaries returned by the `category_summary` tool. |
| `limits.query_timeout_seconds` | int | `30` | Per-query timeout for MCP tool calls. |
| `limits.rate_limit_calls_per_minute` | int | `120` | Sliding-window rate limiter: maximum MCP tool calls per 60-second window. |

### Example

```json
{
  "limits": {
    "max_recall_results": 200,
    "max_similar_results": 100,
    "max_prefetch_results": 50,
    "max_category_results": 20,
    "query_timeout_seconds": 60,
    "rate_limit_calls_per_minute": 240
  }
}
```

---

## Quality gate

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `quality_gate.mode` | string | `"advisory"` | Read by `mcp/infra/config.py` `_get_quality_gate_mode`. Valid values are `off`, `advisory`, and `strict`. Any other value is replaced with `advisory`. |

---

## Block Store (Storage Backend)

Controls which storage backend is used for Markdown block I/O. Added in v3.2.0.

```json
{
  "block_store": {
    "backend": "markdown"
  }
}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `block_store.backend` | string | `"markdown"` | Storage backend for block data. See Backend Values below. |
| `block_store.dsn` | string | (none) | Connection string for the Postgres backend. Example: `"postgresql://user:pass@localhost/mind_mem"`. |
| `block_store.schema` | string | `"mind_mem"` | Database schema name for the Postgres backend. |

### Backend Values

| Value | Description | Requirements |
| --- | --- | --- |
| `"markdown"` | Default. Reads and writes plain Markdown files under the workspace corpus directories. Zero dependencies. | None |
| `"encrypted"` | Transparent authenticated encryption at rest (HMAC-SHA256 keystream + encrypt-then-MAC; **not** AES/SQLCipher — the recall index is not encrypted) via `EncryptedBlockStore`. Wraps the markdown backend. It seals no existing plaintext file: see [Known limits](#known-limits-of-the-encrypted-backend). | `MIND_MEM_ENCRYPTION_PASSPHRASE` env var must be set to a non-empty string. |
| `"postgres"` | Postgres-backed block store with atomic snapshot/restore, upsert writes, FTS search, and read-replica routing. Ships in v3.2.0. | `block_store.dsn` required; `pip install "mind-mem[postgres]"`. |

### Encrypted Backend

Set the passphrase via environment variable (never in the config file):

```bash
export MIND_MEM_ENCRYPTION_PASSPHRASE="your-strong-passphrase"
```

Then set the backend in `mind-mem.json`:

```json
{
  "block_store": {
    "backend": "encrypted"
  }
}
```

The factory raises `BlockStoreError` if `backend` is `"encrypted"` and the environment variable is absent or empty, or if the encrypted store cannot start (a passphrase under 8 characters, a damaged salt file, a key directory that cannot be written). The error names the cause and the workspace, never the passphrase. No caller opens the plain store in its place. The passphrase set on its own (backend `"markdown"` or no `block_store` section) selects the encrypted store too, with the same refusal: on a workspace that was never sealed that store reads and writes plaintext and creates `.mind-mem-keys/`. With no passphrase and no `"encrypted"` backend the plain Markdown store opens. When a corpus file of the workspace is sealed, that store takes no write: each one is refused with the cause `passphrase_missing`, because the text would lie in the clear beside the sealed files. A search refuses with the same cause, because an answer without the sealed files would look whole. A look at one block of a plain file, a list and an export are as before.

#### Known limits of the encrypted backend

Known limits of release 5.0.8:

- No command seals the files of an existing workspace, and the backend leaves a plaintext file in plaintext when it writes it. With the setup above, the corpus files of a new workspace are plaintext. The backend seals a new file only when the corpus already holds a sealed one.
- Two ways seal a file: the library call `mind_mem.block_store_encrypted.encrypt_workspace(workspace)` and the admin tool `encrypt_file` (one named file). After either one a search opens the sealed files in memory and finds their blocks. It reads the files themselves then, not the index, because no index holds a word of a sealed file: a large workspace answers slower. The vector search does not cover them. What a search writes down there, such as the log of retrievals, holds the ids and no word of the question. The served ledger keeps the SHA-256 of the question, as in every workspace: somebody who guesses a short question can check the guess. `propose_update` refuses with an error. An index that was built before the seal keeps its plaintext copy until the next build that changes a row.
- A search of a workspace with a sealed file asks no model to rank or label the hits (`recall.llm_rerank`, the `llm` member of `retrieval.reranker_ensemble`, `extraction.enrich_on_recall`), and its answers stay in no cache: not in Redis, not in the memory of the server. A chat (`chat_with_memory`) gives the excerpts to the model that you set for it, and a query expansion by a model gives it the question. Set a model of this machine for them when the text may not leave it.
- The text of a sealed file can be in the clear in other files of the workspace. What was written before the seal stays: the recall index and its vectors, the category files, the graph, and the records of an apply. After the seal, `mm index` writes the text to `index.md` and `log.md`, and an apply writes it to its undo records. Use disk encryption for the whole workspace folder.
- `encrypt_file` takes the files that `encrypt_workspace` seals: `.md` files below `decisions/`, `tasks/`, `entities/` and `intelligence/`. Key material, `mind-mem.json`, databases, locks and ledgers are refused by name. `decrypt_file` opens each sealed file of the workspace, wherever it stands. A salt that `encrypt_file` of release 5.0.4 or older sealed cannot be opened again: take the salt from a copy of `.mind-mem-keys/`.
- A start never makes a new salt where a sealed file exists. It refuses with the cause `salt_missing` and names the key folder: put it back with `mind-mem-backup restore`, or from another copy. When no salt is there and a file or folder of the workspace cannot be read, it refuses with the cause `workspace_unreadable` and names it. A folder that does not exist, or is empty, starts.
  - A workspace inside this one that has its own key in its own `.mind-mem-keys/` does not count: its files open with that key. `lost+found` in the root of the workspace is passed over.
  - In key service mode the files need the data key (`tenant-default.dek`), not the salt. When the data key is there and only the salt is lost, the start makes a new salt. With a list of the sealed files (below) the reads refuse then, because the list was made with the old salt: `mind-mem-backup restore` puts the old salt back, or `mm seal accept` makes the list again.
  - A key folder that this user cannot write (mode 0500, a mount that is read-only) opens for a read. Its mode stays.
  - Of several first starts at once one makes the salt. The others wait for it.

#### A sealed file that somebody else changed

`.mind-mem-sealed/list` names each sealed file of the workspace with the SHA-256 of its sealed bytes and has a counter that goes up with each change. A MAC with a key of the passphrase covers the list, and each file that this version seals carries its own path under its MAC. Your home folder keeps, beside the list of your workspaces (`~/.mind-mem/workspaces`, one small file with mode 0600), that this workspace has a list and the highest counter that this user account saw.

This is what is noticed when somebody can write into the folder (a sync folder, a file share) and does not have the passphrase. A read refuses with the cause `sealed_files_changed`, or `decrypt_failed` for a list or a file that does not open. No write builds on such a file, and no seal run and no change of the passphrase seals it again.

| Change without the passphrase | Noticed |
|---|---|
| A plain text, an older sealed copy, another sealed file or nothing in the place of a sealed file | yes |
| A link in the place of a sealed file or of its folder, also a link to a sealed file | yes |
| One changed bit in a sealed file or in the list, an entry taken off the list | yes |
| A sealed file that is not on the list, or one under another name | yes |
| A list that the passphrase did not make, also an empty one with every sealed file taken away | yes. Nothing of it is taken, also not its counter |
| The list deleted | yes, on a machine and user account that saw the list before. On another one only when a file is left that this version sealed |
| An older list put back, alone, with one older file or with the whole workspace | yes, on a machine and user account that saw a later list. On another one: no |
| A list that was copied during a write put back with another plain text | yes. The list takes only the text of that write |
| A plain text in the place of a file that a stopped write left open | yes, when it is not a text of that write |
| After a write that was cut off: the bytes from before that write, until the next write of that file | no |
| A new plain file. A workspace can hold both kinds, so a plain file that was never sealed is read as before | no |
| The snapshots and receipts below `intelligence/applied/` | no |
| Files that were changed before the first start of this version, or before the first look of a user account. They are taken as they are | no |
| Plain files, and files sealed by 5.0.6 or older, that were changed inside a backup archive before its restore | no |
| Any change, for a program that reads the workspace with the `markdown` backend and no passphrase | no |

- `mm seal check` names each difference and changes nothing. It exits 1 when there is one, and when the workspace has no list yet.
- `mm seal accept` takes the files as they are now. It is the way out of each of these refusals, except for a sealed file that no key opens: restore that file from a backup, or take it away. Run it when the change is yours: you put a copy back, renamed, linked or deleted a sealed file, copied the whole workspace back with another program, or made a new workspace in the place of an old one. When it is not yours, restore a backup with `mind-mem-backup restore --force`. Without `--force` a file that stands in the place of a sealed one stays, and goes on refusing. A path that cannot be read, and a sealed file below a key folder that is not the one of the workspace, are refusals of `accept` too, with their names: nothing is said of a file that was not read.
- A restore with `mind-mem-backup restore`, a rollback, a change of the passphrase and each write of mind-mem keep the list and the record in your home by themselves.
- The first start of this version on a workspace of 5.0.6 or older makes the list from the sealed files that are there, and logs `sealed_files_listed_for_the_first_time`. No other file is written for it. A file takes the new form at its next write.
- While a sealed file or a folder cannot be read, or a sealed file does not open with the keys at hand, no list is made: a list of a part of the files would lock the others. The workspace reads and writes as with 5.0.6, no change is noticed, and the log (`sealed_list_not_made`), `mm seal check`, `mm doctor` and the tool `memory_health` name the path. The first start after the repair makes the list. For a file that no key opens any more, `mm seal accept` makes the list without it.
- File names are compared in the Unicode form NFC, so a sync program that changes the form of a name changes nothing.

**Two user accounts or two machines on one workspace.** Each one has its own record. The first look of an account takes the list as it is, one time, and logs `sealed_list_seen_for_the_first_time` with what it could not check. After that each account refuses a deleted and an older list by itself. The counter goes on from the highest one, also after `mm seal accept` and after a restore, so what one account does by these ways in the present folder never makes the other one refuse. When one of them copies an older workspace back with another program, or restores a backup into a folder that was deleted, each account that saw a later list refuses, and `mm seal accept` ends it. Run it from the account that saw the highest counter (the refusal names it) and it ends for all of them. From another account it ends for that one only, and the next one that refuses runs it too. With a home that cannot be written the workspace works, and the log says what is not checked (`sealed_list_record_not_kept`). The same is true for a home that cannot be reached. Two system users can share a workspace when both can read the salt, the list and the folders: the list takes the group and the mode of the salt, and keeps the mode that you give it.

**5.0.6 and this version on one workspace.** Update all programs together. 5.0.6 cannot open a file that this version wrote, and this version refuses a file that 5.0.6 wrote after the list was made. When both wrote, neither version opens the whole workspace. Nothing is lost: stop every program of 5.0.6, then run `mm seal accept` with this version. It opens everything, with the changes of both. 5.0.6 stays locked out of the files that this version wrote. The way back to 5.0.6 is a restore of a backup that 5.0.6 made.

#### Change the passphrase

No command changes the passphrase. The library call does, with every other program of the workspace stopped:

```python
from mind_mem.encryption import EncryptionManager

EncryptionManager(workspace, old_passphrase).rotate_key(new_passphrase)
```

- It finds every sealed file of the workspace, snapshots included, and seals each one again under the new passphrase and a new salt. A list of files as the second argument must name them all, and can add files outside of the workspace. Their paths stand in the clear in `salt.next` until the rotation ends. A sealed file that the list misses, a file that does not open, a path that cannot be read, a file that the list of the sealed files names and that was not reached, and a sealed file below a key folder that is not the one of the workspace are refusals with the name of the file, and nothing is written.
- A stop at any point (a kill, a power failure, a full disk) loses no file. When the call raises `RotationStopped`, or its process ended, set the new passphrase and start any program: the start ends the rotation. The same call with the same new passphrase ends it too. Until then the key folder holds `salt.next`: do not delete it.
- When the start cannot end it (a folder that is read-only, a file outside of the workspace that is not there), it reads and writes with both keys, logs `stopped_key_rotation_not_ended` with the reason, and the next start tries again.
- When nothing was changed yet, the old passphrase still opens every file, and the rotation can run again, also to another passphrase. The `salt.next` of the first one is kept in the key folder as `salt.next.<8 characters>.aside`.
- A backup keeps the passphrase of its own time.

#### Backup of a sealed workspace

A backup that holds a sealed file also holds `.mind-mem-keys/` and a `backup-manifest.json` that says so. The key folder opens nothing without the passphrase. The passphrase is not in the archive, so keep it somewhere else.

A restore writes only what a backup holds: the corpus folders, `memory/`, `summaries/`, `shared/`, `agents/`, `mind-mem.json` and `mind-mem-acl.json`. Any other name in the archive is counted in `blocked`. The config and the access list of a workspace that is there stay as they are, also with `--force`.

A backup lists the sha256 of each of its files as its last member. A restore refuses an archive with a corpus file that differs from the list, is not on it or is gone, and writes nothing then. The reply of `restore_workspace` says `"digests": "verified"`, or `"absent"` for an archive of 5.0.6 or older.

A restore opens each sealed file of the archive in memory before it writes anything, so it needs `MIND_MEM_ENCRYPTION_PASSPHRASE` with the passphrase of the time of the backup:

- A sealed file that does not open is a refusal, and nothing is written. With `--force` the files that open are restored, and the others stay in the archive and are named. When none opens, `--force` is refused too.
- When the archive has other keys than the sealed files of the workspace, the restore is refused. With `--force` the present key folder, the sealed files and the files that the archive replaces move to `.mind-mem-aside/restore-<time>/` first, and the command names that folder. It is a workspace of its own: its files open with its keys. Nothing deletes it: `mm doctor` names it under `moved_aside` with its date and size, and the reply of a delete or a clear names it in `copy_may_be_in`, because an erased block can still be in it. Delete it when you no longer need it.
- A backup of release 5.0.4 or older holds no keys. It goes back into the workspace it came from while that workspace still has the same keys. Anywhere else the refusal says that the archive holds no key material: put the `.mind-mem-keys/` of that time in place first.
- When the key folder of the workspace is lost or damaged and the keys of the archive open its sealed files, the restore puts them back, with or without `--force`. No file moves. When only `salt` is lost and `salt.previous` or the data key is still there, the salt goes back beside it. Through a key folder that is a link the restore never writes: it says which file to copy.
- In key service mode (`v4.tenant_kms`) the restore also needs `MIND_MEM_KMS_MASTER_KEY_B64` and the package `cryptography`. The mode comes from the `mind-mem.json` of the workspace and from the records of the archive.
- Two members of the archive that are one file (`./tasks/TASKS.md` and `tasks/TASKS.md`) are a refusal. Undo journals, index files, `.mind-mem-aside/` and a key folder that opened no file are never written; `left_out` names them.
- From the check to its last write the restore keeps an apply, a passphrase rotation and each write to a sealed file out. A writer waits, or it refuses with the cause `keys_changed` and writes nothing: open the workspace again and repeat the write. The refusal names the lock file and the process that holds it. The lock of a process that ended counts for nothing, also when another program has its number now (Linux; on another system delete the lock file by hand in that case). A lock file with nothing in it, which a stop at the wrong moment can leave, counts for up to 5 minutes. When a writer does not end in 30 seconds, the restore refuses before it writes. A plain file that the restore replaces with `--force` is written over, as before.
- A sealed file of the workspace that no key opens is never written over: `--force` moves it aside, and `closed_here` names it.
- A sealed file outside of the backed-up folders, such as one in the root, is not in the backup. The backup names it in a warning.

### Postgres Backend (v3.2.0+)

```json
{
  "block_store": {
    "backend": "postgres",
    "dsn": "postgresql://mind_mem:secret@localhost:5432/mind_mem_db",
    "schema": "mind_mem"
  }
}
```

Install the optional dependency before enabling:

```bash
pip install "mind-mem[postgres]"
```

See `docs/storage-backends.md` for Docker Compose setup, schema details, read-replica routing, and performance tuning.

### Factory API

```python
from mind_mem.storage import get_block_store

# Auto-load backend from <workspace>/mind-mem.json
store = get_block_store("/path/to/workspace")

# Or pass config explicitly (useful in tests)
store = get_block_store("/path/to/workspace", config={"block_store": {"backend": "markdown"}})
```

---

## Environment Variables

Environment variables take precedence over config file values where applicable.

| Variable | Description |
| --- | --- |
| `MIND_MEM_WORKSPACE` | Workspace path. Used by the MCP server, hooks, and scripts to locate the workspace. This is the ONLY way to set it in config-space — `workspace_path` was removed in 5.0.2 because nothing read it. Use an absolute path. Falls back to the current directory; a workspace there (or at a relative path) is served only when you took it as yours with `mind-mem-init` or `mm trust` ([details](cli-reference.md)). |
| `MIND_MEM_WORKSPACE_REGISTRY` | Absolute path of the folder that lists the workspaces you took as yours, and keeps for each sealed workspace the highest counter of its list that you saw. Default: `~/.mind-mem/workspaces`. |
| `MIND_MEM_KNOWN_PICKLE_IMPORTS` | Imports that the pickle check of `mm audit-model` passes beside the known ones: exact names as `module.name`, with commas between them. An import can be a call, so add only names whose code you know. Default: none. |
| `MIND_MEM_TOKEN` | User bearer token of every server door (`mm http-serve`, REST, MCP HTTP, gRPC, `mm ingest-serve`). When set, protected requests must authenticate. Not required for stdio transport. Not read while `MIND_MEM_TOKENS` is set. HTTP/REST authentication fails closed without configured credentials or an explicit loopback opt-in validated by the official launcher. Other configured credential mechanisms retain their own verification requirements; the opt-in never bypasses them. |
| `MIND_MEM_TOKENS` | Comma-separated user tokens of every server door, in place of `MIND_MEM_TOKEN`; an entry may end in `\|exp=<epoch>`. `mm token rotate` writes it. |
| `MIND_MEM_HTTP_WHOLE_CORPUS` | `1` serves the whole workspace to each token of `mm http-serve`, as it was before 5.0.8. Default: `0`, the blocks of `shared`, as on REST and MCP HTTP without an ACL file. |
| `FORWARDED_ALLOW_IPS` | Address of the reverse proxy in front of REST or MCP HTTP (comma-separated for more). Unset, `X-Forwarded-For` is not read and the peer address of the connection counts for the rate limits. |
| `MIND_MEM_ADMIN_TOKEN` | Separate admin bearer token (comma-separated for more than one) for privileged routes and tools. Same fail-closed contract as `MIND_MEM_TOKEN`. |
| `MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST` | Development opt-in (set to `1` / `true` / `yes`), also available as `--allow-unauthenticated-localhost` on `mind-mem-mcp serve` and `mind-mem-rest`. The official launcher must validate a loopback bind (`127.0.0.1` / `::1` / `localhost`), and no authentication mechanism may be configured. REST apps constructed directly with `create_app()` fail closed even when this variable is set; the environment variable and request Host header cannot establish the server's bind address. Never enable anonymous access in production. Under a configured or invalid namespace ACL, anonymous MCP HTTP refuses every tool call and resource read. |
| `MIND_MEM_LOG_LEVEL` | Logging level for structured JSON logging. Valid values: `DEBUG`, `INFO`, `WARNING`, `ERROR`. Default: `INFO`. |
| `MIND_MEM_LIB` | Absolute path to the compiled MIND kernel shared library (`libmindmem.so` / `libmindmem.dylib`). Overrides the default search paths. Must point to a file within the `lib/` directory of the MIND-Mem installation for security. |
| `MIND_MEM_HOME` | Not read any more: the OpenClaw hook runs the installed package. |
| `MIND_MEM_TRUST_WITHOUT_AUDIT` | `1`: load a local checkpoint folder that the model gate refuses, code files included, and record it in the gate ledger. Without it, and for every hub name, the in-process model backend loads weights and settings only. It also holds for a local folder in `recall.model` or of a reranker. |
| `MIND_MEM_VLLM_URL` | Base URL for a local vLLM OpenAI-compatible server. Default: `http://127.0.0.1:8000/v1`. Used only when `extraction.backend` is `"vllm"` or `"auto"`. |
| `MIND_MEM_LLM_BASE_URL` | Base URL for any OpenAI-compatible endpoint (LM Studio, llama-server, TGI, OpenAI, etc.). No default. Used only when `extraction.backend` is `"openai-compatible"` or `"auto"`. |
| `MIND_MEM_LLM_API_KEY` | Optional API key for the `openai-compatible` backend. Sent as `Authorization: Bearer <key>`. Not required for local endpoints. |
| `MIND_MEM_ENCRYPTION_PASSPHRASE` | Passphrase for the `encrypted` block store backend. Required when `block_store.backend` is `"encrypted"`; set on its own, it selects the encrypted store for the Markdown corpus too. Spaces at its ends are removed. Never put this value in the config file — always use an environment variable or a secret manager. |

---

## MIND Kernel Configuration

In addition to `mind-mem.json`, MIND-Mem supports `.mind` kernel files -- INI-style configuration files in the `mind/` directory of the workspace. These provide fine-grained tuning for the recall pipeline.

Kernel files are loaded by `mind_ffi.py` and override BM25 parameters and field weights at query time.

### Kernel File Format

```ini
[bm25]
k1 = 1.5
b = 0.8

[fields]
Statement = 3.0
Tags = 2.0
Title = 2.5
```

### Available Kernels

Kernel files are discovered from `<workspace>/mind/` and listed via the `list_mind_kernels` MCP tool. Common kernel names include:

| Kernel | Purpose |
| --- | --- |
| `recall.mind` | BM25 parameters (`k1`, `b`) and field weight overrides |
| `rm3.mind` | RM3 expansion parameters |
| `rerank.mind` | Reranking configuration |
| `temporal.mind` | Temporal scoring adjustments |
| `adversarial.mind` | Adversarial query handling |
| `hybrid.mind` | Hybrid search tuning |

Kernel parameters override in-code defaults when present. The `get_mind_kernel` MCP tool reads a specific kernel as structured JSON.

---

## Example Configurations

### Minimal (BM25 only, zero dependencies)

```json
{
  "version": "5.0.7",
  "governance_mode": "detect_only",
  "recall": {
    "backend": "bm25"
  }
}
```

### Hybrid Search with RM3

```json
{
  "version": "5.0.7",
  "governance_mode": "propose",
  "recall": {
    "backend": "hybrid",
    "vector_enabled": true,
    "vector_model": "all-MiniLM-L6-v2",
    "onnx_backend": true,
    "rrf_k": 60,
    "rm3": {
      "enabled": true,
      "alpha": 0.6
    }
  }
}
```

### Full ML Pipeline

```json
{
  "version": "5.0.7",
  "governance_mode": "enforce",
  "recall": {
    "backend": "hybrid",
    "vector_enabled": true,
    "onnx_backend": true,
    "rrf_k": 60,
    "rm3": {
      "enabled": true
    },
    "cross_encoder": {
      "enabled": true,
      "blend_weight": 0.6
    }
  }
}
```

### Vector Search with Qdrant

```json
{
  "version": "5.0.7",
  "recall": {
    "backend": "vector",
    "provider": "qdrant",
    "model": "all-MiniLM-L6-v2",
    "qdrant_url": "http://localhost:6333",
    "qdrant_collection": "mind-mem"
  }
}
```

### Auto-Ingest Pipeline

```json
{
  "version": "5.0.7",
  "auto_capture": true,
  "auto_ingest": {
    "enabled": true,
    "transcript_scan": true,
    "entity_ingest": true,
    "intel_scan": true
  }
}
```

### Custom Categories with Proposal Limits

```json
{
  "version": "5.0.7",
  "governance_mode": "propose",
  "categories": {
    "enabled": true,
    "extra_categories": {
      "billing": ["invoice", "payment", "stripe"],
      "ml-ops": ["training", "model", "gpu", "inference"]
    }
  },
  "proposal_budget": {
    "per_run": 5,
    "per_day": 10,
    "backlog_limit": 50
  }
}
```

---

## Distributed Recall Cache (v3.2.0+)

Two-tier recall cache with an in-process LRU (L1) and an optional
Redis backend (L2). Shared across uvicorn workers when Redis is
configured; falls back to LRU-only when Redis is absent or
unreachable (fail-open).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `cache.enabled` | boolean | `true` | Set to `false` to bypass the cache entirely (useful for debugging recall changes). |
| `cache.redis_url` | string \| null | `null` | Optional Redis connection URL (e.g. `"redis://localhost:6379/0"`). When `null`, cache entries stay in the in-process LRU; Redis is not required for cache correctness. |
| `cache.ttl_seconds` | integer | `3600` | How long an entry keeps occupying a slot. The constant is `_DEFAULT_TTL_SECONDS` in `recall_cache.py`, and the MCP recall path uses the same number when the key is missing. A **memory** bound, not a freshness one: freshness comes from the governed-ledger head in the cache key (below), which retires an entry the moment the corpus it was computed against moves. `int()` raises `ValueError` on a non-numeric value. A value `<= 0` stores the entry with no expiry. |
| `cache.lru_max_entries` | integer | not read yet | Nothing reads this key. The in-process cap is the hardcoded `_LRU_MAX_ENTRIES` of 1024 in `recall_cache.py`. Listed under code owed. |
| `cache.anticipation.enabled` | boolean | `false` | Group J anticipation cache: answer a recall from the local bundle store, with no store round-trip, when the novel-term gate says the local bundles can plausibly answer it. Off by default — an anticipation-served recall reads a bundle rather than the corpus, so it carries **no `RECALL_ATTEST`**; it may carry a V2 local serving receipt bound to the captured request context. |
| `cache.anticipation.novel_ratio_threshold` | float | `0.45` | Suppress the local hit above this share of query stems the bundles do not hold. Strict: a ratio exactly at the threshold is served. |
| `cache.anticipation.min_corpus_stems` | integer | `200` | Distinct cached stems required before the ratio is trusted at all. Below this floor every query falls through to the store, so a cold cache resolves in the safe direction. |

**Checked entries.** Each value that goes to Redis carries an HMAC-SHA256 over
its cache key and its text, made with a local key file. A value with no MAC or a
wrong one is a miss: recall runs again and the value does not reach the
in-process LRU. The file is created with mode 0600 at
`~/.mind-mem/recall-cache.key`; `MIND_MEM_RECALL_CACHE_KEY_FILE` (an absolute
path, read from the environment only) names another one. Hosts or containers
that are to hit each other's entries need the same key file. A key file that
cannot be made or read, that others can read, that is a link, or that is shorter
than 32 bytes turns the Redis tier off with the warning
`recall_cache_key_unusable`; the LRU stays on.

**Cache key format:** `mindmem:recall:v4:<namespace>:<digest-prefix>`.
The digest binds the canonical local workspace path, versioned raw non-cache
configuration, MCP schema, query, namespace, limit, backend, active-only flag,
scoring instant, governed index anchor and selected filters. A workspace with
no governed anchor still has its own cache identity. Invalid programmatic
configuration bypasses caching instead of sharing a fallback key. This is a
configuration identity, not a claim to fingerprint external model weights or
mutable environment state.

Anticipation bundles also bind the raw configuration and schema that generated
them. A configuration change retires the prior local generation even if the
workspace's governed head has not moved. Active-only requests, explicit backend selections and filter-bearing
requests bypass anticipation so their constraints reach the retrieval path.
These bundles remain outside the normal recall attestation because they do not
read the corpus. A served anticipation hit may carry a V2 local serving receipt
bound to the captured request context; that receipt records the local serve and
does not certify a fresh corpus read or outcome credit.

`index_anchor` is the workspace's governed-ledger head — the hash chain the
governance gate appends to on every admitted write and delete. It is in the key because
it is the coordinate that names *which corpus* an answer belongs to. Replay
also fixes the query, configuration, `scoring_instant`, execution providers
and dependencies; the cache key does not fingerprint mutable external providers.
A governed write moves the head. With the head in the key, an entry computed against a
superseded corpus is unresolvable — no invalidation call to remember, and so no
write door (CLI, HTTP transport, apply engine, federation replication) that can
forget to make one. The explicit `invalidate()` the governance tools still call
now frees memory promptly; it is no longer what makes the cache correct.

```json
{
  "cache": {
    "enabled": true,
    "redis_url": "redis://cache.internal:6379/0",
    "ttl_seconds": 300,
    "lru_max_entries": 2048,
    "anticipation": {
      "enabled": false,
      "novel_ratio_threshold": 0.45,
      "min_corpus_stems": 200
    }
  }
}
```

The `ttl_seconds` value 300 in that example is an explicit override of the 3600 default. `lru_max_entries` in the example is not read.

The REDIS_URL can also be supplied via the `MIND_MEM_REDIS_URL`
environment variable, which takes precedence over the config file
so deployments can inject the URL via Kubernetes secrets without
mutating the workspace.

---

## Redaction Detectors (`v4.redaction`)

Redaction is off unless the flag is explicitly enabled. It covers each call
that stores something. The arguments of every storing MCP tool, of every writing
route of `mm http-serve`, of the key route of REST and of the storing `mm`
commands pass one screen before the call starts. `propose_update`, slot
proposals and the reasons of a rollback and a rejection have the same screen
with answers of their own, and so do `mm send`, the inbox folder,
`mm ingest-serve` (before its log), `mm import`, `mm tool-run`, session summaries
and the dream cycle. With `reject` a call with a finding stores nothing and names
the detectors. With `redact` a free text (a statement, a rationale, a reason, a
fact, an observation, a title, a body, evidence, the two queries of a signal)
is stored with `[REDACTED:<detector>]` in place of the value. A sender, a
recipient, an entity name, an id or a path is never rewritten: a finding there
refuses the call.

A search is answered in each mode. Its log keeps the question without the
findings, with `redact` and with `reject`.

A section that is no object (`"redaction": true`) and an `enabled` that is not
true or false are a malformed policy, not "off": a text is refused with
`compliance_config_invalid` until it is right. The same holds for a `mind-mem.json` that cannot be read or does not
parse, and for a `v4` that is no object.

The shipped detector pack is selected by `detectors` (all of them when omitted):
`email`, `credit_card`, `secret_key_prefix` and one for each credential shape of
`mind_mem.secret_shapes` (vendor tokens of AWS, GitHub, GitLab, Google, npm,
Slack, SendGrid, Stripe, xAI, model hubs, age and mind-mem itself, private key
blocks, signed web tokens, `bearer_token`, `url_credentials`, `password_value`
and `secret_value` for a value after a name such as `DB_PASSWORD=` or
`api_key:`, `password_in_address` and `secret_in_address` for one in a web
address, `tagged_value` for `<password>…</password>` and `option_value` for
`--password …`). A workspace may name
an external zero-argument `Detector` subclass explicitly with `plugins`:

```json
{
  "v4": {
    "redaction": {
      "enabled": true,
      "mode": "reject",
      "detectors": ["email", "secret_key_prefix"],
      "plugins": ["acme_memory_policy.detectors:CustomerTokenDetector"]
    }
  }
}
```

Plugin modules are imported only for references present in this list; there is
no installed-package scan or ambient entry-point discovery. Each reference
must be `module:Class`, resolve to a concrete `Detector` with a unique stable
`name` and `pii` or `secret` category, and return a list of valid `Finding`
objects. Malformed, unavailable, duplicate, colliding, or failing plugins
refuse the governed write before persistence. The combined chain is ordered by
detector name, and the detector name is retained in redaction results and
audit provenance. A scan exception or malformed finding returns
`compliance_detector_failed` from the governed proposal tool and its REST
adapter, without writing the proposal or returning the plugin exception text.
A missing or invalid plugin configuration returns `compliance_config_invalid`.

Plugins execute operator-selected Python code with the hosting process's
permissions; the loader is not a sandbox. Canonical ordering does not prove an
external detector is deterministic or that it detects every sensitive value.
Byte-identity claims for custom packs require separately validated deterministic
plugins and pinned versions. The built-in pack remains deterministic, and the
core package remains dependency-free.

## Compliance export (`v4.compliance_export`)

The export surface is disabled unless this flag is enabled for the workspace.
When enabled, `mm export` and the equivalent Python API build a deterministic
bundle over admitted blocks:

```json
{
  "v4": {
    "compliance_export": { "enabled": true }
  }
}
```

`full` retains every field, `redacted` runs string values through the resolved
detector chain, and `metadata-only` retains IDs, status/date/tag fields, the
five provenance fields, and a `ContentSha256` for the omitted content. The
`--since YYYY-MM-DD` filter uses `Date`, then `Updated`, then `Created`; blocks
without a readable date are excluded and counted as `undated_excluded`. The
envelope reports `withheld_count`, redaction findings/detector names when
applicable, and a deterministic `content_sha256` over the record section.
This digest detects changed or truncated content; it is not a cryptographic
signature or an independent observation authority.

## Provenance policy (`v4.provenance`)

The governed `propose_update` door recognizes five provenance fields: `ActorId`,
`ActorRole`, `SessionId`, `ToolId`, and `Purpose`. The flag is off by default;
`recommended` admits a write and reports missing fields, while `required`
refuses a write before persistence when any configured field is absent. The
required list defaults to all five and may be narrowed to known field names;
unknown names or malformed policy configuration are refusals. Existing blocks
can be inspected with `mm compliance provenance --json`, which reports the
admitted corpus and blocks missing required provenance.

## Producer Backpressure (`v4.backpressure`)

A producer loop that outruns the store grows its queue until the process is
OOM-killed. With this flag on, the loops that can do that report their backlog
depth and get an explicit "back off" answer.

Two watermarks with a gap between them, not one threshold: the state flips to
overloaded at `depth >= high_watermark` and back at `depth <= low_watermark`.
A queue hovering at 600 with the defaults (1000/200) therefore stays in the
state it is in instead of flapping on every tick.

**Off by default.** With the flag absent, every wired loop behaves exactly as
it did before — the probe reads the flag silently, so a flag-off process does
not even log differently.

```json
{
  "v4": {
    "backpressure": {
      "enabled": true,
      "high_watermark": 1000,
      "low_watermark": 200,
      "max_pause_seconds": 5.0,
      "producers": {
        "inbox": { "high_watermark": 20, "low_watermark": 5 }
      }
    }
  }
}
```

| Key | Default | Meaning |
|---|---|---|
| `high_watermark` | `1000` | depth at which a producer becomes overloaded |
| `low_watermark` | `200` | depth at which it recovers (must be `<=` high) |
| `max_pause_seconds` | `5.0` | cap on the exponential backoff hint |
| `producers.<name>` | — | per-producer overrides; 50 files and 5000 events are not the same kind of "deep" |

Producer names: `inbox` (the file-drop drain), `change_stream` (the in-process
event bus), `daemon` (scheduled maintenance ticks), and `webhook` (reserved —
the ingestion webhook drain is not wired yet).

What being overloaded actually does:

* **inbox** — a scheduled tick ingests `low_watermark` files and yields; the
  rest stay in the inbox root for the next pass. `mm`-driven one-shot runs are
  never capped.
* **change_stream** — `ChangeStream.is_overloaded()` starts answering `True`.
  The bus itself still delivers, queues and sheds exactly as before;
  backpressure is advice to producers, not policy the bus enforces.
* **daemon** — the tick is skipped and `last_run` is deliberately not stamped,
  so a deferred tick never reads as a completed one.

Deferring is not dropping: every wired loop leaves its input where it is and
picks it up on a later tick. Backpressure sheds rate, never data — and it
never touches an ingest path's admission, so a throttled inbox admits fewer
blocks per tick, never a different kind of block.

With the flag on, the `stream_status` MCP tool grows a `backpressure` object
(per-producer depth, watermarks, overload state). The key is absent when the
flag is off, so "nothing is measuring" is distinguishable from "measuring, and
fine".

## Structure-Aware Chunk Scoring (`retrieval.smart_chunking`)

Recall scores a long `Statement` twice — once whole, once as its best-scoring
sub-chunk — and blends the two, so a block whose match is concentrated in one
part is not penalised for everything around it. The sub-chunks are a
three-sentence sliding window, which knows nothing about the document: a window
routinely spans a markdown header, mixing two sections into one scoring unit.

Enabling this key takes the boundaries from `smart_chunker` instead, so a
chunk is a *section*. **Off by default** — chunk boundaries feed ranking, and
turning them over silently would change recall results for every existing
workspace.

```json
{
  "retrieval": {
    "smart_chunking": {
      "enabled": true
    }
  }
}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `retrieval.smart_chunking.enabled` | bool | `false` | Master switch. Must be literal `true`; a truthy string or `1` leaves it off. |
| `retrieval.smart_chunking.max_chunk_size` | int | `1500` | Hard ceiling in characters. A chunk is never larger. |
| `retrieval.smart_chunking.soft_max_chunk_size` | int | `1` | Arm the soft ceiling after this many characters, so a strong structural boundary closes a chunk instead of the character budget. `0` disables it, which makes short statements come back as a single chunk. |
| `retrieval.smart_chunking.soft_max_boundary_score` | float | `0.5` | Minimum boundary strength (0.0–1.0) that honours the soft ceiling. At `0.5` a markdown header splits and running prose does not. |
| `retrieval.smart_chunking.min_chunk_size` | int | `0` | Merge chunks below this size into a neighbour. `0` keeps the section split intact; raising it can re-merge a short section with the next one. |
| `retrieval.smart_chunking.overlap_sentences` | int | `0` | Trailing sentences repeated into the next chunk. `0` keeps sections from bleeding into each other's scores. |

Notes:

- **No LLM.** `smart_chunker` can refine boundaries with a local model. That is
  pinned off here and is deliberately not configurable: recall is a pure
  function of (corpus, config, scoring instant), and a model call on the scored
  path would break it.
- **Blank lines are reconstructed.** A hand-written continuation drops blank
  lines inside a field, so such a statement has no paragraph gaps left.
  The gap in front of each markdown header is restored before chunking —
  without it the structure-aware split would never fire at all.
- **Header-less text is unaffected.** When no structural boundary is found, the
  sentence window is used, so enabling the key never *removes* a chunk boost.
- This is a scoring surface only. Chunks are never stored, surfaced, or written
  back to the corpus.

---

## Multimodal Inbox Drops (`v4.multi_modal`)

Off by default. With the flag on, the inbox stops refusing image and audio
drops — but **nothing here interprets a media file**. There is no embedder, no
transcriber, and no extra that installs either one. What the door accepts is a
**sidecar** the operator wrote:

```
inbox/
  board.png          <- hashed, never interpreted
  board.png.txt      <- the description; this is what becomes the block
```

The sidecar name is the full media filename plus `.txt` or `.md`, never the
stem: `board.txt` is a legitimate text drop in its own right, and consuming it
as a caption would swallow a document the operator meant to ingest. When a pair
is present the watcher treats it as one drop and stages both files together; an
*orphan* sidecar with no media beside it is still an ordinary text drop.

```json
{
  "v4": {
    "multi_modal": { "enabled": true }
  }
}
```

A sidecar may also be a JSON object, which is the only way to state a duration
(the packer prices audio by it):

```json
{
  "transcript": "Standup: the migration is blocked on the index rebuild.",
  "duration_seconds": 90,
  "speakers": ["ana", "bo"],
  "dimensions": [1920, 1080]
}
```

| Sidecar field | Type | Notes |
| --- | --- | --- |
| `description` / `transcript` / `text` | string | The block's content. One is required; the first present wins, in that order. |
| `duration_seconds` | number | `0`–86400. Audio only. |
| `speakers` | list of strings | Max 64 entries, 128 characters each. |
| `dimensions` | `[width, height]` | Integers, `0`–1000000. Nothing reads the image header, so unstated means unknown. |

Anything else in the object is ignored — including `embedding`. The door will
not accept a vector from a file: an embedding is a scoring input, and taking
one from untrusted input would let a drop steer retrieval rather than merely
supply text for a human to admit.

**A media drop is an untrusted drop.** It goes through the same codepoint
sanitizer as the text door and is admitted under the same
`IngestTier.EXTERNAL_INGEST`, so the block lands `Status: quarantined` and is
invisible to recall until a governance proposal releases it. Turning this flag
on adds a door; it does not add a way to reach recall without a human.

The same flag makes `pack_recall_budget` price results by modality: an image
costs its tile count (85 tokens) rather than the length of its caption, and an
audio block that states a duration costs that duration. A text result costs
exactly what it costs with the flag off, so a text-only budget cannot move.

---

## Tier-Aware Retrieval Scoring — removed (RA.0)

`retrieval.tier_boost` and `retrieval.tier_boost_weights` no longer exist.
The module that read them (`tier_recall.py`) held a hard copy of
`memory_tiers.MemoryTier`'s ordinals as score multipliers, kept in lockstep
with the enum by comment. It had no importer outside its own tests, so the
boost never reached a ranking.

RA.0 collapsed the tree's tier ladders down to one —
`memory_tiers.MemoryTier` (`WORKING` / `SHARED` / `LONG_TERM` / `VERIFIED`) —
and deleted the duplicates rather than abstracting over them. The multipliers
went with them, deliberately: a tier that moves a recall score is a state
transition acting on the ranking, and the governance ruling routes tier
promotion through a proposal that `approve_apply` executes, never through a
direct write or an automatic promotion off usage counts.

Both keys are ignored if present in `mind-mem.json`. Nothing to migrate: the
boost had no effect to preserve.

---

## Served-Set Ledger (RA.1)

An append-only record of *what was served*, so a later outcome can be credited
to a **run** rather than correlated against a query string.

**Default ON since 5.0.2.** Opt out per workspace:

```json
{
  "served_ledger": {
    "enabled": false
  }
}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `served_ledger.enabled` | boolean | `true` | Exactly one value opts out: a literal `false`, for this key or for the whole section. An absent section, an absent key and every other value, also the text `"false"`, all mean on, so a workspace cannot end up unrecorded by omission. A workspace with no readable `mind-mem.json` is the one other off case — that is the workspace being absent, not the flag. |

It shipped opt-in through 5.0.1, and an opt-in proof is not a proof: "mind-mem
can prove what it served" was a property of a configuration rather than of the
product. Nothing the ledger writes is a judgement about an answer and nothing
in it can reach the scoring path, so the reason to leave it off was never
safety. `served_ledger.ledger_enabled` is the authority for this row, and
`tests/test_docs_alignment.py::TestServedLedgerDefault` fails the build if this
cell and that function disagree.

When on, every `recall` appends one row to `.mind-mem-ledger/served.jsonl`,
written **after** `recall()` returns. Each row carries exactly nine fields —
`seq`, `prev_row_hash`, `run_id`, `query_hash`, `served_digest`, `ids`,
`pipeline_hash`, `index_anchor`, `scoring_instant` — and no verdict, no
attestation, no score. `.mind-mem-ledger/served.head` seals the last row, which
no successor binds yet.

`run_id` is `sha256("MM_RUN_v1\0" || query_hash || served_digest ||
pipeline_hash)`. It names **the answer**, not the occurrence: the same question
answered with the same blocks in the same order under the same pipeline gets
the same id on any host on any day, so two rows sharing a `run_id` are two
servings of one answer. `seq` is the unique key.

Verify a workspace's chain with **`mm dashboard`**, which runs
`mind_mem.served_ledger.verify_served_chain` — it reads no clock, names the
first row that cannot be trusted, and the verb **exits 1** when the chain
fails, so it can be a cron job rather than something someone remembers to read.
`mm dashboard --json` emits the same verdict under `ledger`.

Check one *run* against the ledger with **`mm replay-check`**. The attestation
rides on the **MCP `recall` tool's** envelope under `attestation` (`mm recall`
prints results, not an envelope, so it has none to pass); save that envelope —
or just the `attestation` object off it — and hand it over. Both shapes are
accepted, from a file or on stdin.

```bash
mm dashboard                                    # exits 1 on a broken chain
mm replay-check --attestation ./envelope.json   # exits 1 unless corroborated
cat envelope.json | mm replay-check --attestation -
```

In-process, the same check is two lines:

```python
from mind_mem.replay_check import replay_check

verdict = replay_check(workspace, envelope["attestation"])
assert verdict.replayable, verdict.reason
```

The check is the join neither half can make alone. `run_id` binds the answer
*digest* and never its cardinality, so an attestation can claim
`result_count = 9` over a two-block answer and stay internally consistent
forever; the ledger row holds the ids, the chain walk has already proven they
hash to the row's `served_digest`, and `len(ids)` is therefore an independent
witness of the count. Verdicts: `REPLAYED` (this run is on the ledger),
`ANSWER_RECORDED` (the same answer, under a different anchor or instant — a
pass, since `run_id` excludes both), `NOT_RECORDED`, `MISMATCH`,
`CHAIN_BROKEN`, `UNVERIFIABLE`. Exit status is `0` only for the first two.

`NOT_RECORDED` is never evidence that a run did not happen: the ledger is
default OFF and proves nothing about completeness — an append that never
happened leaves no gap — so the reason names which kind of silence it is.

Nothing on the recall scoring path may read this file. Serve counts are
derivable from it, and that is only safe while they cannot flow back into a
ranking; the rule is enforced by an import-graph test, not by convention.
Tier promotion is likewise not a consequence of being served — it goes through
a proposal, or a `plan_consolidation` output that `approve_apply` executes.

---

## Observability Settings

Requires the optional `otel` extra: `pip install "mind-mem[otel]"`.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `observability.otel_endpoint` | string \| null | not read yet | Nothing reads this key from `mind-mem.json`. `telemetry.init_tracing` takes an `endpoint` argument. Listed under code owed. |
| `observability.prom_port` | integer | not read yet | Nothing reads this key from `mind-mem.json`. `telemetry.init_prometheus` takes a `port` argument and its own default is 9090. Listed under code owed. |

### Enabling Tracing at Runtime

```python
from mind_mem.telemetry import init_tracing, init_prometheus

# Send spans to a local Jaeger / OTLP collector
init_tracing(endpoint="http://localhost:4317")

# Expose /metrics on port 9090
init_prometheus(port=9090)
```

Both calls are idempotent and silently degrade when the optional packages
(`opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp`,
`prometheus-client`) are not installed.

### Grafana Dashboard

A pre-built dashboard JSON is included at `deploy/grafana/mind-mem-dashboard.json`.
Import it via Grafana UI → Dashboards → Import → Upload JSON file. It contains
four panels:

- **Recall Latency (p50 / p95 / p99)** — `histogram_quantile` over `recall_duration_seconds`.
- **Recall QPS** — `rate(recall_total[5m])`.
- **propose_update Rate** — `rate(propose_update_total[5m])`.
- **Apply Rollback Rate** — `rate(apply_rollback_total[5m])`.

---

## Served-run outcome attribution

Use `report_outcome(run_id=...)` to bind an outcome to an attested recall. The
run identity is currently exposed as `envelope["attestation"]["query_id"]`.
The tool validates the current workspace's served chain and requires the named
run to exist there. Omit `block_ids` to credit all blocks in that served run, or
provide a subset. Unknown runs, corrupt chains, foreign-workspace runs,
unserved block IDs and conflicting `run_id`/`query_id` values refuse before
outcome rows are written.

The identity names the deterministic query, ordered served set and pipeline;
it does not uniquely name a wall-clock invocation. Identical answers may share
it, while the served ledger's `seq` distinguishes recorded invocations. New
run-bound outcomes use a versioned, unambiguous payload: two distinct run IDs
produce distinct outcomes, and replaying the same report is idempotent.

`query_id` without `run_id` retains its historical caller-supplied-label
behavior and existing outcome IDs. It does not acquire the new validation
contract. Actor and tool labels remain descriptive, not authenticated principals.
Outcome reporting does not directly promote memory tiers or mutate governed
block content; the existing optional calibration projection remains opt-in.

## Computed abstention (`recall.abstention`)

Off by default and invisible when off: with neither the section below nor a
per-call `intended_use`, the recall response is byte-identical to one from a build
that never had the field. See [computed abstention](computed-abstention.md).

```json
{
  "recall": {
    "abstention": {
      "enabled": true,
      "default_use": "answer",
      "bands": {
        "summary":        {"act": 0.35, "caution": 0.10},
        "answer":         {"act": 0.55, "caution": 0.20},
        "governed_write": {"act": 0.70, "caution": 0.35}
      }
    }
  }
}
```

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | Only a literal `true` enables it: every MCP / REST / gRPC recall then carries the `abstention` field. A per-call `intended_use` asks for it regardless. `mm recall` and the stdlib `POST /query` route are per-request only. |
| `default_use` | `"answer"` | Band set used when the call names no `intended_use`. |
| `bands.<use>.act` | see above | Minimum separation (0–1) to `act`. |
| `bands.<use>.caution` | see above | Minimum separation to `proceed_with_caution`; below it the verdict is `do_not_act`. |

Overrides are merged over the defaults per use and per edge. The table is validated
as a whole: every value must be a number in `[0, 1]`, `caution` may not exceed
`act`, and a stricter use (`summary` < `answer` < `governed_write`) may not be
looser than a less strict one at either edge. A table that fails any of these falls
back to the shipped defaults for **every** use and says why in the response's
`config_warnings`. The shipped thresholds are provisional; run
`mm abstention-eval` on a labelled set before relying on them.

## LLM Reliability Profile (`v4.llm_noise_profile`)

Models each reporting agent as a noisy sensor and tracks how often it turns out
to have been right, per domain. The signal is one you are already producing:
`report_outcome` says whether acting on recalled blocks actually worked, and a
`success` / `failure` verdict is exactly a `was_correct` observation.

**Off by default.** With the flag absent nothing is read, written or logged on
the outcome path, and `calibration_stats` returns the same keys it always did.
The probe reads the flag silently, so a flag-off process is not even
distinguishable by its log lines.

```json
{
  "v4": {
    "llm_noise_profile": { "enabled": true }
  }
}
```

**What it records.** Reliability is an exponential moving average (α = 0.95,
starting at 0.7) kept per **provider** and per **domain**:

| Axis | Derived from | Example |
| --- | --- | --- |
| provider | `tool_id`, else `actor_id`, else the shared `unattributed` bucket | `gpt-4` |
| domain | the block-id family — the leading alphabetic run of the id | `D`, `T`, `INBOX` |

Persisted to `intelligence/llm_profiles.json` (state, not corpus: only `.md`
files under `intelligence/` are blocks). Load → update → save happens on every
recorded report, because an MCP call is frequently its own process — the file
*is* the state, so the profile survives a restart.

**What it deliberately does not do.**

- **It never reaches a score.** Nothing on the retrieval path reads the
  profile. It is evidence for an operator reading `calibration_stats`, not an
  input to ranking, and it must never become an agent leaderboard that routing
  consults — the moment "highest reliability" is a target, the incentive is to
  report less specifically rather than to be right more often.
- **Influence is bounded**, the same way the calibration projection already
  bounds it. Each stored report is folded one time, so
  replaying a report (same canonical payload → same outcome id) moves nothing.
  The one exception is a report whose process ended before its fold: the next
  replay does it. A report from a time with the flag off is not folded later.
  And one report is one observation *per distinct domain*: naming fifty blocks
  instead of one buys no extra movement.
- **`neutral` moves nothing.** "Not attributable to these blocks" is not
  evidence about the reporter's accuracy either.
- **It reads no block content** — only the ids the report already named — so it
  cannot surface quarantined material.

**Reproducible.** `report_outcome`'s `recorded_at` is injectable and is fed
through to the profile, so the same reports replayed on another machine write a
byte-identical file.

**Reading it back.** `calibration_stats` grows an `llm_reliability` section
while the flag is on:

```json
{
  "llm_reliability": {
    "flag": "v4.llm_noise_profile",
    "path": "intelligence/llm_profiles.json",
    "provider_count": 2,
    "providers": [
      {
        "provider_id": "mistral",
        "reliability": 0.715,
        "observation_noise": 0.285,
        "observations": 1,
        "errors": 0,
        "domains": { "T": 0.715 }
      }
    ]
  }
}
```

The key is **absent**, not null, when the flag is off.

## Model Reliability Score (`mrs`)

**Default OFF.** Turning it on adds an `mrs` section to `memory_health`: a
0–100 composite over latency percentiles, MCP error rate, and the corpus's own
drift / contradiction / staleness readings. A breach is routed through the
`alerts` sinks (`alerting.get_alert_router`, configured under the `alerts` key). With the flag off the tool is byte-identical to
what it returned before — the section is **absent**, not null, and the module
is not imported at all.

```json
{
  "mrs": {
    "enabled": true,
    "target": "retrieval",
    "latency_metric": "mcp_tool_duration_ms",
    "observation_days": 7,
    "alert": true,
    "alert_severity": "warning",
    "alert_below": 100.0,
    "slo": {
      "slis": [
        { "name": "p99_ms", "threshold": 2500 },
        { "name": "staleness_ratio", "threshold": 0.1, "weight": 2.0 }
      ]
    }
  }
}
```

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. There is deliberately no `auto_enable`: MRS reads the whole corpus and can fire alerts, so it turns on when an operator says so. |
| `target` | `"retrieval"` | Label the report is filed under. |
| `latency_metric` | `"mcp_tool_duration_ms"` | Which in-process observation series the latency percentiles are read from. |
| `latency_ms` | *(unset)* | A literal list of readings, which overrides `latency_metric`. For fixtures and replay. |
| `observation_days` | `1.0` | Window the `relevance_decay` rate is divided by. **Injected, never derived** — deriving it would mean reading a clock, and the score would stop being reproducible. |
| `alert` | `true` | Route breaches to the alert sinks. |
| `alert_severity` | `"warning"` | Severity of the `mrs_degraded` alert. Must clear the `alerts.min_severity` threshold to be delivered. |
| `alert_below` | `100.0` | Also alert when the score falls below this, even with no named violation. |
| `slo` | `{}` | Operator SLO spec. Entries join measured readings on `name` and override `threshold` / `weight`; an entry with no `threshold` keeps the built-in one rather than switching the violation off, and an entry naming an SLI nobody measured is ignored. |

**The SLIs.** `p50_ms` / `p95_ms` / `p99_ms` (thresholds 100 / 500 / 1500 ms);
`error_rate` (1%, and **omitted entirely** when nothing has been called — no
errors out of no requests is not a 0% error rate); `relevance_decay` (drift
items per servable block per day, 0.05); `contradiction_density` (per 100
servable blocks, 0.5); `staleness_ratio` (0.2). Each SLI contributes
`weight × (1 − penalty)`, where the penalty ramps from 0 at the threshold to 1
at double it, so one breached SLI out of six costs about 17 points.

**The denominator is the *servable* corpus.** The collector reads blocks, so it
goes through the same `admit_corpus` gate every retrieval leg uses: a
quarantined block is not counted, and a staleness flag pointing at one is not
counted either. That is the correct population as well as the required gate — a
quarantined block is not a retrieval problem, it is quarantine working.

**The alert payload carries aggregates only** — target, score, violated SLI
names and the numeric readings. Sinks write to log lines and third-party
webhooks, which is exactly the surface block text must not reach.


---

## Webhook Ingest Door (`v4.ingest_serve`)

Off by default. With the flag on, `mm ingest-serve` listens on loopback and
accepts `POST /ingest` with a JSON body, turning each event into a block.

```json
{
  "v4": {
    "ingest_serve": { "enabled": true }
  }
}
```

```bash
mm ingest-serve --port 8788
curl -X POST http://127.0.0.1:8788/ingest \
  -H 'Content-Type: application/json' \
  -d '{"text": "the deploy was rolled back at 14:02", "source": "ci"}'
```

**Who may post.** When a credential is configured, each request sends it as
`X-MindMem-Token` or as `Authorization: Bearer`, on a loopback bind too; any
other request gets `401`. When none is configured the door listens on loopback
only and serves requests addressed to its own loopback name and port; a request
with another `Host`, or with the `Origin` of another page, gets `403`.

**What arrives is quarantined.** The drain consumer admits every event through
`GovernanceGate.admit_block(tier=EXTERNAL_INGEST)` before a byte lands, and
that tier mints `Status: quarantined`: the block is on disk, it is in the audit
chain, and `recall` will not return it. Releasing a batch is one governed
decision (`propose_import_release` → `approve_apply`), exactly as for `mm
import` and the inbox drop folder. A producer cannot ask for a different
status — the gate refuses any tier that mints a servable one.

| Flag / option | Default | Notes |
| --- | --- | --- |
| `v4.ingest_serve.enabled` | `false` | Off means off: no socket is bound, no WAL is created, and the probe that reads this key logs nothing. |
| `--port` / `--host` | `8788` / `127.0.0.1` | Loopback by default. A routable address needs a credential: without `MIND_MEM_TOKEN`, `MIND_MEM_TOKENS` or `MIND_MEM_ADMIN_TOKEN` the command refuses to start on it. |
| `--wal` | `<workspace>/memory/ingest-wal.jsonl` | Every accepted event is fsynced here before the `202`. An event that is answered `503` is not in it. The log holds at most 256 MiB, and applied records leave it once it is larger than 8 MiB. |
| `--no-wal` | off | At-most-once: a kill loses whatever has not been drained. |
| `--interval` | `1.0` | Seconds between drain passes. |
| `--capacity` | `1024` | Queue depth before the endpoint answers `503` instead of `202`. |
| `--replay-only` | off | Apply the WAL backlog through the gate and exit; bind no socket. |

**Crash safety.** The WAL is the source of record and the drain tracks a
checkpoint beside it (`<wal>.applied`), advanced only *after* the blocks are
written. A kill therefore loses nothing: an event is either applied or still
pending. A record re-applied across the crash window is harmless because block
ids are content-addressed — the same event always yields the same
`INGEST-<sha256 prefix>` id, so a replay (or a producer retrying a `503`)
rewrites the identical block instead of duplicating it.

**Determinism.** Nothing on this path reads a clock or a random source: the id
is a hash of the event, and the block carries no generated timestamp. A
producer's own `timestamp` field is recorded verbatim as `EventTime` and is
never trusted or used for ordering. Arrival time is recorded where it is
accountable — the gate's tamper-evident chain entry.

**Event shape.** The text is taken from the first present of `text`,
`statement`, `content`, `body`, `message`; `source` and `subject` are optional
and are flattened to a single line (a newline in one would otherwise forge a
block field). An event with no usable text, or with text over 1 MiB, is
refused and counted rather than written. Invisible-Unicode codepoints are
stripped on the way in (`ingest.sanitize_codepoints`, on by default).

---

## Other v4 flags

A v4 flag is on only when `v4.<name>` is an object and `enabled` is the literal boolean `true` (`feature_flags._flag_is_on`). A bare `true`, a truthy string, or any other shape reads as off. Absence is off. The kill-switch set is empty, so none of these rows are default-on. Enabling an unimplemented flag raises `UnimplementedCapabilityError`. A flag that ships ungated still refuses when enabled, and the capability it names already runs with no flag in the path. That refusal is not a claim that the capability is absent.

These rows are the declared flags that do not already have a section on this page. `redaction`, `compliance_export`, `provenance`, `backpressure`, `multi_modal`, `llm_noise_profile`, and `ingest_serve` stay in those sections. `tenant_kms` stays in the encryption backup text.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `v4.cognitive_kernel.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.surprise_retrieval.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.block_kinds.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.lint.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.world_staleness.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.maintenance_layout.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.bootstrap_corpus.enabled` | bool | `false` | Wired. Absent is off. `mind-mem-bootstrap` exits 2 when this is off. |
| `v4.pq.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.hnsw_kind_index.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.federation.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.embedding_pipeline.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.kind_summaries.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.self_editing.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.granularity_align.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.observability.enabled` | bool | `false` | Wired. This is the v4 flag, not `observability.otel_endpoint`. Absent is off. |
| `v4.logging_context.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.block_metadata.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.circuit_breaker.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.vocabulary.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.entity_observations.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.core_export.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.mind_kernels.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.trajectory.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.context_budget.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.retrieval_metrics.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.online_training.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.health.enabled` | bool | `false` | Wired. Absent is off. |
| `v4.long_context_recall.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.fusion.enabled` | bool | `false` | Unimplemented, and the capability ships ungated in `hybrid_recall.py`. Enabling the key refuses. It does not turn fusion off. |
| `v4.streaming_recall.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.chat.enabled` | bool | `false` | Unimplemented, and the capability ships ungated in `chat_memory.py`. Enabling the key refuses. It does not turn chat off. |
| `v4.prompt_schema.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.idle_ingest.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.contradiction_states.enabled` | bool | `false` | Unimplemented, and the capability ships ungated in `contradiction_detector.py`. Enabling the key refuses. |
| `v4.self_heal.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.viewer.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.contradiction_stream.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.rust_hot_path.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.embedding_fallback.enabled` | bool | `false` | Unimplemented, and the capability ships ungated in `v4/embedding_pipeline.py`. Enabling the key refuses. |
| `v4.time_bounded_recall.enabled` | bool | `false` | Unimplemented, and the capability ships ungated in `_recall_temporal.py`. Enabling the key refuses. Setting it false does not lift the bound. |
| `v4.evidence.enabled` | bool | `false` | Unimplemented, and the capability ships ungated in `evidence_objects.py`. Enabling the key refuses. |
| `v4.tenant_chains.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.contraindicates_edges.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |
| `v4.typed_edges.enabled` | bool | `false` | Unimplemented. Enabling it refuses. |

---

## code owed

These keys are named on this page and nothing reads them. The rows stay. Do not treat a value here as a change in behaviour.

- `cache.lru_max_entries`
- `prompts.observation_compress`
- `prompts.entity_extract`
- `prompts.category_distill`
- `observability.otel_endpoint`
- `observability.prom_port`
