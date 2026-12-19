### Fixed — A failed check or read on the summary and bootstrap paths now reaches the caller

- A failed check or read on the summary and bootstrap paths now reaches the
  caller. The bootstrap summary door logged a gate that it could not build and
  skipped the summary; it now raises that error and still writes nothing.
  `file_hash` gave the digest of the path for a transcript it could not read, and
  `write_summary` with no `transcript_hash` recorded that digest as the
  `TranscriptHash`; it now raises the `OSError`. The bootstrap ignored a read error
  of a daily log, `CLAUDE.md` or `MEMORY.md` when it collected entity text, and
  `find_recent_transcripts` ignored every stat error; the first now raises, and the
  second skips only a transcript removed after the folder walk listed it. A test
  holds `write_summary`, the summary CLI and the bootstrap to raise when the
  read-after-write check of the summary block fails. Upgrade note: a bootstrap run
  with no governance gate now stops with the gate error. Two more corpus files hold
  role and content text that a reader keeps as written: roles with compatibility
  characters, composed and decomposed accents and other scripts, and escaped and
  raw control characters inside the content. A planted fault for each transform of
  the role or the content (each Unicode normal form, case change, removal or edge
  strip of a character class, replacement of a control character, and cut at a
  length up to 1 MiB) must make the read differ from the reference. The dry-run
  integrity tests also compare the modification time of every file and folder, and
  run again with a read-only summary folder: a dry run takes no lock.
