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
  "version": "5.0.8",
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
See [configuration/auth-and-block-store.md](configuration/auth-and-block-store.md#auth-settings-v320).

### Auth Mode
See [configuration/auth-and-block-store.md](configuration/auth-and-block-store.md#auth-mode).

### MCP Static-token Namespace Identity
See [configuration/auth-and-block-store.md](configuration/auth-and-block-store.md#mcp-static-token-namespace-identity).

### OIDC Configuration
See [configuration/auth-and-block-store.md](configuration/auth-and-block-store.md#oidc-configuration).

### Per-Agent API Keys
See [configuration/auth-and-block-store.md](configuration/auth-and-block-store.md#per-agent-api-keys).

### Audit Attribution
See [configuration/auth-and-block-store.md](configuration/auth-and-block-store.md#audit-attribution).

## Block Store Settings (v3.2.0)
See [configuration/auth-and-block-store.md](configuration/auth-and-block-store.md#block-store-settings-v320).

### Postgres Backend
See [configuration/auth-and-block-store.md](configuration/auth-and-block-store.md#postgres-backend).

## General Settings
See [configuration/general-and-recall.md](configuration/general-and-recall.md#general-settings).

### Governance Modes
See [configuration/general-and-recall.md](configuration/general-and-recall.md#governance-modes).

### Consensus voting on contradictions (`governance.consensus`)
See [configuration/general-and-recall.md](configuration/general-and-recall.md#consensus-voting-on-contradictions-governanceconsensus).

## Recall Settings
See [configuration/general-and-recall.md](configuration/general-and-recall.md#recall-settings).

### Backend Selection
See [configuration/general-and-recall.md](configuration/general-and-recall.md#backend-selection).

### RRF Fusion
See [configuration/general-and-recall.md](configuration/general-and-recall.md#rrf-fusion).

### Result Filtering
See [configuration/general-and-recall.md](configuration/general-and-recall.md#result-filtering).

### Vector Search
See [configuration/general-and-recall.md](configuration/general-and-recall.md#vector-search).

### Vector Provider Settings
See [configuration/general-and-recall.md](configuration/general-and-recall.md#vector-provider-settings).

#### Qdrant Provider
See [configuration/general-and-recall.md](configuration/general-and-recall.md#qdrant-provider).

#### Pinecone Provider
See [configuration/general-and-recall.md](configuration/general-and-recall.md#pinecone-provider).

### RM3 Query Expansion
See [configuration/general-and-recall.md](configuration/general-and-recall.md#rm3-query-expansion).

### Cross-Encoder Reranking
See [configuration/general-and-recall.md](configuration/general-and-recall.md#cross-encoder-reranking).

## Categories
See [configuration/general-and-recall.md](configuration/general-and-recall.md#categories).

### Extra Categories Example
See [configuration/general-and-recall.md](configuration/general-and-recall.md#extra-categories-example).

## Prompts
See [configuration/general-and-recall.md](configuration/general-and-recall.md#prompts).

## Extraction (LLM Backend)
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#extraction-llm-backend).

### Backend Values
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#backend-values).

### mind-mem:4b (Recommended)
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#mind-mem4b-recommended).

## Proposal Budget
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#proposal-budget).

## Compaction
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#compaction).

## Auto-Ingest
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#auto-ingest).

## Streaming Ingest Rate Limit
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#streaming-ingest-rate-limit).

## Limits
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#limits).

### Example
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#example).

## Quality gate
See [configuration/extraction-and-ingest.md](configuration/extraction-and-ingest.md#quality-gate).

## Block Store (Storage Backend)
See [configuration/storage-backend.md](configuration/storage-backend.md#block-store-storage-backend).

### Backend Values
See [configuration/storage-backend.md](configuration/storage-backend.md#backend-values).

### Encrypted Backend
See [configuration/storage-backend.md](configuration/storage-backend.md#encrypted-backend).

#### Known limits of the encrypted backend
See [configuration/storage-backend.md](configuration/storage-backend.md#known-limits-of-the-encrypted-backend).

#### A sealed file that somebody else changed
See [configuration/storage-backend.md](configuration/storage-backend.md#a-sealed-file-that-somebody-else-changed).

#### Change the passphrase
See [configuration/storage-backend.md](configuration/storage-backend.md#change-the-passphrase).

#### Backup of a sealed workspace
See [configuration/storage-backend.md](configuration/storage-backend.md#backup-of-a-sealed-workspace).

### Postgres Backend (v3.2.0+)
See [configuration/storage-backend.md](configuration/storage-backend.md#postgres-backend-v320).

### Factory API
See [configuration/storage-backend.md](configuration/storage-backend.md#factory-api).

## Environment Variables
See [configuration/storage-backend.md](configuration/storage-backend.md#environment-variables).

## MIND Kernel Configuration
See [configuration/storage-backend.md](configuration/storage-backend.md#mind-kernel-configuration).

### Kernel File Format
See [configuration/storage-backend.md](configuration/storage-backend.md#kernel-file-format).

### Available Kernels
See [configuration/storage-backend.md](configuration/storage-backend.md#available-kernels).

## Example Configurations
See [configuration/examples.md](configuration/examples.md#example-configurations).

### Minimal (BM25 only, zero dependencies)
See [configuration/examples.md](configuration/examples.md#minimal-bm25-only-zero-dependencies).

### Hybrid Search with RM3
See [configuration/examples.md](configuration/examples.md#hybrid-search-with-rm3).

### Full ML Pipeline
See [configuration/examples.md](configuration/examples.md#full-ml-pipeline).

### Vector Search with Qdrant
See [configuration/examples.md](configuration/examples.md#vector-search-with-qdrant).

### Auto-Ingest Pipeline
See [configuration/examples.md](configuration/examples.md#auto-ingest-pipeline).

### Custom Categories with Proposal Limits
See [configuration/examples.md](configuration/examples.md#custom-categories-with-proposal-limits).

## Distributed Recall Cache (v3.2.0+)
See [configuration/cache-and-data-policy.md](configuration/cache-and-data-policy.md#distributed-recall-cache-v320).

## Redaction Detectors (`v4.redaction`)
See [configuration/cache-and-data-policy.md](configuration/cache-and-data-policy.md#redaction-detectors-v4redaction).

## Compliance export (`v4.compliance_export`)
See [configuration/cache-and-data-policy.md](configuration/cache-and-data-policy.md#compliance-export-v4compliance_export).

## Provenance policy (`v4.provenance`)
See [configuration/cache-and-data-policy.md](configuration/cache-and-data-policy.md#provenance-policy-v4provenance).

## Producer Backpressure (`v4.backpressure`)
See [configuration/cache-and-data-policy.md](configuration/cache-and-data-policy.md#producer-backpressure-v4backpressure).

## Structure-Aware Chunk Scoring (`retrieval.smart_chunking`)
See [configuration/cache-and-data-policy.md](configuration/cache-and-data-policy.md#structure-aware-chunk-scoring-retrievalsmart_chunking).

## Multimodal Inbox Drops (`v4.multi_modal`)
See [configuration/ingest-ledger-observability.md](configuration/ingest-ledger-observability.md#multimodal-inbox-drops-v4multi_modal).

## Tier-Aware Retrieval Scoring — removed (RA.0)
See [configuration/ingest-ledger-observability.md](configuration/ingest-ledger-observability.md#tier-aware-retrieval-scoring--removed-ra0).

## Served-Set Ledger (RA.1)
See [configuration/ingest-ledger-observability.md](configuration/ingest-ledger-observability.md#served-set-ledger-ra1).

## Observability Settings
See [configuration/ingest-ledger-observability.md](configuration/ingest-ledger-observability.md#observability-settings).

### Enabling Tracing at Runtime
See [configuration/ingest-ledger-observability.md](configuration/ingest-ledger-observability.md#enabling-tracing-at-runtime).

### Grafana Dashboard
See [configuration/ingest-ledger-observability.md](configuration/ingest-ledger-observability.md#grafana-dashboard).

## Served-run outcome attribution
See [configuration/ingest-ledger-observability.md](configuration/ingest-ledger-observability.md#served-run-outcome-attribution).

## Computed abstention (`recall.abstention`)
See [configuration/abstention-reliability-webhook.md](configuration/abstention-reliability-webhook.md#computed-abstention-recallabstention).

## LLM Reliability Profile (`v4.llm_noise_profile`)
See [configuration/abstention-reliability-webhook.md](configuration/abstention-reliability-webhook.md#llm-reliability-profile-v4llm_noise_profile).

## Model Reliability Score (`mrs`)
See [configuration/abstention-reliability-webhook.md](configuration/abstention-reliability-webhook.md#model-reliability-score-mrs).

## Webhook Ingest Door (`v4.ingest_serve`)
See [configuration/abstention-reliability-webhook.md](configuration/abstention-reliability-webhook.md#webhook-ingest-door-v4ingest_serve).

## Other v4 flags
See [configuration/other-flags.md](configuration/other-flags.md#other-v4-flags).

## code owed
See [configuration/other-flags.md](configuration/other-flags.md#code-owed).
