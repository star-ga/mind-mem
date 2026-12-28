[Back to the configuration reference](../configuration.md)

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
