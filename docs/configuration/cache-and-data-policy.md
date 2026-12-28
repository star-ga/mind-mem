[Back to the configuration reference](../configuration.md)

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
