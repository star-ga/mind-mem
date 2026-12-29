[Back to the configuration reference](../configuration.md)

## Computed abstention (`recall.abstention`)

Off by default and invisible when off: with neither the section below nor a
per-call `intended_use`, the recall response is byte-identical to one from a build
that never had the field. See [computed abstention](../computed-abstention.md).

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
finds the id taken, keeps the stored block as it is and reports the id under
`duplicates`.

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
