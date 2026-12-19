### Benchmarks — The LoCoMo evidence budget scales with `top_k` (500 characters per block, never below the historical 6,000; `MIND_MEM_EVIDENCE_MAX_CHARS` overrides)

- The LoCoMo evidence budget scales with `top_k` (500 characters per block, never below the
  historical 6,000; `MIND_MEM_EVIDENCE_MAX_CHARS` overrides), so raising `top_k` no longer
  silently drops retrieved blocks from the prompt.
