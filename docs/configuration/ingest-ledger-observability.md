[Back to the configuration reference](../configuration.md)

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

`NOT_RECORDED` is never evidence that a run did not happen: the ledger can
be turned off and proves nothing about completeness — an append that never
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
