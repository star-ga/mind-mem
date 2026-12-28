[Back to the CLI reference](../cli-reference.md)

## `mind-mem-bootstrap` — one-shot corpus backfill (5.0.1)

A separate console script rather than an `mm` subcommand, because it is a
one-time post-`mind-mem-init` operation and not part of the daily loop.

```
mind-mem-bootstrap <workspace> [--dry-run] [--max-transcripts N]
```

It mines four sources into the corpus: every JSONL transcript under
`~/.claude/projects/`, every daily log in `<workspace>/memory/`, `~/CLAUDE.md`
and `~/.claude/MEMORY.md`, and the entities extracted from all of that text.
Re-running is safe — signals are deduplicated by content hash. `--max-transcripts N` stops after
N transcripts that bring something new; one that has a stored summary is passed over, so the next run goes on with
the later ones.

**It is an ingest door, and it ships OFF.** Enable it deliberately:

```json
{ "v4": { "bootstrap_corpus": { "enabled": true } } }
```

With the flag off the command reads nothing, writes nothing, and exits `2`.

**Nothing it writes is servable.** Both write legs run under a governance
admission with `IngestTier.AUTO_CAPTURE`, which mints `Status: pending` — a
transcript holds whatever an agent was shown, including text an attacker chose,
so none of it is recallable until a human releases it. `recall` withholds those
blocks; `recall(..., include_pending=True)` shows them for review, and
`approve_apply` on a proposal is the only path to `active`. Start with
`--dry-run`, which reports what each phase found and writes nothing.

Exit codes: `0` ran, `2` the flag is off.

### Ranked receipt envelopes

`mm recall QUERY --receipt-envelope`, `mm context QUERY --receipt-envelope`
and `mm inject QUERY --receipt-envelope` opt into a JSON envelope. The default
list, packing JSON and rendered-text outputs remain compatible. The envelope
contains the existing `ranked_recall_evidence` and a separate `projection` with
included/dropped IDs and `rendered_text_attested: false`. It appends no second
serving row. Missing or degraded evidence is explicitly unproven; the receipt
does not certify generated or rendered text. `--kernel` has its own existing
receipt payload and is mutually exclusive with this ordinary-recall option.
