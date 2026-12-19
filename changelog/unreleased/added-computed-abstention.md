### Added — Computed abstention (`mind_mem.recall_abstention`, `docs/computed-abstention.md`)

- Computed abstention (`mind_mem.recall_abstention`, `docs/computed-abstention.md`).
  `recall` returned ranked candidates and left "is any of this a clear match?" to the
  caller, so "five blocks, none a clear match" and "five blocks, the first clearly right"
  were both a list of five. The served set now yields a first-class `abstention` field:
  one scale-free statistic for the SET (`separation = (top - runner_up) / top`, a lone hit
  is a neutral 0.5, an exact tie is 0.0), and one of three bands -- `act` /
  `proceed_with_caution` / `do_not_act` -- whose thresholds scale with `intended_use`
  (`summary` < `answer` < `governed_write`; a policy that makes a stricter use looser is
  rejected). Ask for it with `intended_use` on the MCP `recall` / `hybrid_search` tools,
  REST `POST /v1/recall`, `mm recall --intended-use USE` or the stdlib `POST /query` body,
  or opt a whole workspace in with `recall.abstention.enabled`. Off by default and
  invisible when off: the response is byte-identical and nothing is read, written or
  logged. Derived post-cache, so the recall cache never stores a verdict for the wrong
  use; it never changes the results, their order or their scores. No model, network call,
  clock or randomness. The shipped thresholds are provisional.
