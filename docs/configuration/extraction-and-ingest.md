[Back to the configuration reference](../configuration.md)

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
| `compaction.snapshot_days` | int | `30` | Remove the folders of applied proposals (`intelligence/applied/<time>/`) older than this many days: the snapshot and its `APPLY_RECEIPT.md`. Nothing makes them again, and a proposal whose folder is gone can't be rolled back. |
| `compaction.log_days` | int | `180` | Archive daily summary logs older than this many days. |
| `compaction.signal_days` | int | `60` | Remove resolved or rejected signals from `intelligence/SIGNALS.md` older than this many days. |

---

## Auto-Ingest

Controls the automated ingestion pipeline managed by `cron_runner.py`. When enabled, periodic jobs scan transcripts, extract entities, and run intelligence scans.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `auto_ingest.enabled` | bool | not set | Master toggle for the auto-ingest pipeline. When `false`, all periodic jobs are disabled regardless of individual toggles. Not set, the cron runner runs the jobs that are on by default, and the session-end hook ingests nothing. The hook reads only the transcript that the client names for the session that ends (`transcript_path` on stdin). |
| `auto_ingest.transcript_scan` | bool | `true` | Enable the transcript scan job (`transcript_capture.py --scan-recent`). Scans the transcripts of **every** project below `~/.claude/projects` that changed in the last day, not only the one of this workspace; set it to `false` to keep the transcripts of other projects out. It runs only from the cron entry or the daemon interval that you set. Default schedule: every 6 hours. |
| `auto_ingest.entity_ingest` | bool | `true` | Enable the entity ingestion job (`entity_ingest.py`). Extracts entities (projects, tools, people) from signals and logs. Default schedule: daily at 3am. |
| `auto_ingest.intel_scan` | bool | `true` | Enable the intelligence scan job (`intel_scan.py`). Runs contradiction detection, drift analysis, and briefing generation. Default schedule: daily at 3am. |
| `auto_ingest.session_summary` | bool | `false` | **Opt-in ingest door.** Enable the session-summary job (`session_summarizer.py --scan-recent`). Summarises recent Claude Code transcripts into `summaries/daily/<date>.md` plus a linking signal in `intelligence/SIGNALS.md`. Off unless set: the job reads transcripts from **outside** the workspace (`~/.claude/projects`). |

Individual job toggles are only checked when `auto_ingest.enabled` is not `false`. When the master toggle is off, no jobs run.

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
