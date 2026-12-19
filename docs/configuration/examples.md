[Back to the configuration reference](../configuration.md)

## Example Configurations

### Minimal (BM25 only, zero dependencies)

```json
{
  "version": "4.4.0",
  "governance_mode": "detect_only",
  "recall": {
    "backend": "scan"
  }
}
```

### Hybrid Search with RM3

```json
{
  "version": "4.4.0",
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
  "version": "4.4.0",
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
  "version": "4.4.0",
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
  "version": "4.4.0",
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
  "version": "4.4.0",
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

