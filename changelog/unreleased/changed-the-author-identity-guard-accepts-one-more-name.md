### Changed — The author identity guard accepts one more name and e-mail pair

- The author identity guard accepts one more name and e-mail pair,
  `Nikolai Nedovodin <info@star.ga>`, beside `STARGA Inc <noreply@star.ga>`.
  A commit passes only when its author pair and its committer pair are each an
  allowed pair; a name with the e-mail of the other pair is refused
  (`tests/test_author_identity_pairs.py`). History is not rewritten.
