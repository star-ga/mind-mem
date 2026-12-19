### Fixed — Hybrid fusion no longer erases a leg's metadata

- Hybrid fusion no longer erases a leg's metadata: the fused hit is still a copy of the
  freshest leg's dict, but fields only another leg returned (the lexical leg's `speaker`,
  `DiaID`, `tags`) are now kept, so evidence packers render the speaker and source id of
  every fused hit.
