# Memory contract v1: shared parity corpus and gates

Group U of the roadmap. One corpus, one set of frozen goldens, and a gate in
every implementation that has to reproduce them byte for byte.

## Files

| File | Role |
| --- | --- |
| `tests/fixtures/memory_contract_v1/corpus.json` | The corpus: 12 blocks, 8 typed edges with provenance, 4-wide f32 vectors with stable u64 ids, a filter set and 5 queries. |
| `tests/fixtures/memory_contract_v1/goldens.json` | The frozen goldens: one digest per block, the adjacency digest, and the Top-K ids and their digest per query. |
| `scripts/memory_contract_reference.py` | The independent double-precision reference. It imports nothing from the package. `--check` proves it still reproduces the goldens. |
| `scripts/memory_contract_gate.py` | U.2 for this repository: `mm recall`, the graph query API and the local vector backend against the goldens. |
| `scripts/memory_contract_swap_guard.py` | U.4: a change that touches a swap path passes only when U.2 holds on its base and on its head. |
| `.github/workflows/memory-contract.yml` | Runs the reference check and U.2 on x86-64 and ARM64, and the swap guard on every pull request and every push to main. |
| `scripts/pre-push-hook.sh` | Runs the swap guard before a push to main, from the commit main holds, and refuses the push when it fails or is missing. |

## What the goldens fix

- Block content: SHA-256 of the canonical JSON of `{id, statement, status, tags}`.
- Adjacency: SHA-256 of the lex-sorted rows `[subject, predicate, object, provenance]`.
- Top-K: cosine similarity in double precision, descending score, ascending stable
  id on ties, the query's filter applied before admission. The local vector
  backend sorts with `mind_mem.topk_order.topk_key` on the raw score, before the
  score is rounded for display.

Canonical JSON is `sort_keys`, separators `,` and `:`, UTF-8, no ASCII escaping.

The contract fixes identities and orderings, never scores or confidence.
Matching the goldens proves parity, not retrieval quality.

## Gate states

Each leg reports `pass`, `fail` or `unverified`. A leg that raised, or that
matched nothing at all, is `unverified` and never a pass. The gate exits 0 only
when every leg passes, 1 when a leg failed, and 2 when nothing failed but a leg
is unverified.

## Swap paths

`mind/`, `lib/`, `libmindmem.so`, `src/mind_mem/mind_ffi.py` and
`src/mind_mem/mind_kernels.py`. A change that touches none of them is not a swap.
For a change that touches one, the head's gate, corpus and goldens run against
the base tree's `src` and then the head's; both must pass.

## Not covered here

The consumer gates (U.3) run in the MIND graph and vector engines. The other
vector providers (sqlite-vec, Qdrant, Pinecone, PostgreSQL) are not under this
gate.
