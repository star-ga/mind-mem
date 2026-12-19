### Fixed — Session expansion (`mind_mem.session_expansion`, opt-in `chat_with_memory(session_expansion_chars=N)`)

- Session expansion (`mind_mem.session_expansion`, opt-in `chat_with_memory(session_expansion_chars=N)`):
  answer from the whole sessions the hits belong to, plus other sessions ranked by whole-session
  BM25, within a character budget, from the admitted corpus only. Off by default.
