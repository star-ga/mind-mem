### Fixed — A session summary's `TranscriptHash` now describes the bytes it summarised

- A session summary's `TranscriptHash` now describes the bytes it summarised. The
  summariser parsed the transcript in one read and hashed it in a second read, so a
  file that changed in between got the digest of content it never summarised, and
  the next summary of that content missed the dedup. `read_transcript` opens the
  file once and reads it in one forward pass, in chunks, so it never holds the
  whole file in memory. It parses every message from those bytes with the decoding
  `parse_transcript` uses, and hashes the first 64 KB of the same bytes. The digest
  still covers only that 64 KB prefix, as before: two transcripts that differ only
  after it get one digest, and the second is a dedup skip. The CLI and the corpus
  bootstrap use `read_transcript`, and the bootstrap takes its signals, its entity
  text and its summary from that one read. Both dedup checks, the block, the
  admission metadata, the bootstrap block id and the dry-run output carry that
  digest. A differential test compares `read_transcript` and `parse_transcript`
  with a text-mode read on long lines, CRLF, lone CR, U+2028 and invalid UTF-8, and
  with a whole-file read across byte 65,536. New tests cover the kept 64 KB limit,
  the memory bound, each record, one open per transcript and a dry-run dedup skip.
  Fault tests cover a file that starts with a UTF-8 byte order mark (decoded as a
  text-mode read does), a read error in the middle of the stream (raised, never a
  partial message list), short reads that cross byte 65,536 at odd offsets and a
  pipe (the digest covers exactly the first 64 KB), and an unreadable or invalid
  transcript in the bootstrap and the CLI scans (raised, never a silent skip).
  `write_summary` now raises `ValueError` for a `transcript_hash` that is not a
  16-character hex digest, where an empty value used to read the file again.
