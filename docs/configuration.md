# Configuration Reference

MIND-Mem is configured via `mind-mem.json` in your workspace root. This file is created automatically by `init_workspace.py`. Missing features use their documented defaults; enabling a feature may require additional fields, such as the explicit day limits for content-category lifetimes.

---

## Full Configuration

This example covers the common settings. Opt-in declarations, including
[content-category lifetimes](content-lifecycle.md) and
[closed slots](design/m4-closed-set-slots-implementation.md), are documented
separately with their required fields.

```json
{
  "version": "4.4.0",
  "schema_version": "2.1.0",
  "auto_capture": true,
  "auto_recall": true,
  "governance_mode": "detect_only",
  "recall": {
    "backend": "scan",
    "rrf_k": 60,
    "bm25_weight": 1.0,
    "vector_weight": 1.0,
    "vector_enabled": false,
    "vector_model": "all-MiniLM-L6-v2",
    "onnx_backend": false,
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
    "enabled": true,
    "model": "mind-mem:4b",
    "backend": "ollama"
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

## Pages

| Page | Sections |
| --- | --- |
| [auth-and-block-store.md](configuration/auth-and-block-store.md) | Auth Settings (v3.2.0); Block Store Settings (v3.2.0) |
| [general-and-recall.md](configuration/general-and-recall.md) | General Settings; Recall Settings; Categories; Prompts |
| [extraction-and-ingest.md](configuration/extraction-and-ingest.md) | Extraction (LLM Backend); Proposal Budget; Compaction; Auto-Ingest; Streaming Ingest Rate Limit; Limits |
| [storage-backend.md](configuration/storage-backend.md) | Block Store (Storage Backend); Environment Variables; MIND Kernel Configuration |
| [examples.md](configuration/examples.md) | Example Configurations |
| [cache-and-data-policy.md](configuration/cache-and-data-policy.md) | Distributed Recall Cache (v3.2.0+); Redaction Detectors (`v4.redaction`); Compliance export (`v4.compliance_export`); Provenance policy (`v4.provenance`); Producer Backpressure (`v4.backpressure`); Structure-Aware Chunk Scoring (`retrieval.smart_chunking`) |
| [ingest-ledger-observability.md](configuration/ingest-ledger-observability.md) | Multimodal Inbox Drops (`v4.multi_modal`); Tier-Aware Retrieval Scoring — removed (RA.0); Served-Set Ledger (RA.1); Observability Settings; Served-run outcome attribution |
| [abstention-reliability-webhook.md](configuration/abstention-reliability-webhook.md) | Computed abstention (`recall.abstention`); LLM Reliability Profile (`v4.llm_noise_profile`); Model Reliability Score (`mrs`); Webhook Ingest Door (`v4.ingest_serve`) |
