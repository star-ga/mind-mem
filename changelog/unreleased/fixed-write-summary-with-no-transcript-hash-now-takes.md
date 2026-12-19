### Fixed — `write_summary` with no `transcript_hash` now takes the digest from `read_transcript`

- `write_summary` with no `transcript_hash` now takes the digest from
  `read_transcript`: the same buffered reader, the full 64 KB prefix across short
  reads, and the same strict UTF-8 decoding of the whole file. `file_hash` made one
  plain read of the first 64 KB, so a pipe that paused before byte 65,536 gave the
  digest of fewer bytes, and a file that `read_transcript` refuses still got a
  digest. Upgrade note: `file_hash` now raises `UnicodeDecodeError` for a file that
  is not UTF-8 text. An audit hook now counts the opens of each transcript in the
  tests, so every way to open a file counts (`open`, `io.open`, `os.open`,
  `io.FileIO`, `pathlib`, `os.fdopen`): every entry opens each transcript exactly
  once. A transcript hash with a non-ASCII digit or letter (each Unicode digit
  class, full-width forms) raises `ValueError`. A JSON line with more digits than
  `int()` takes (`ValueError`) or nested deeper than the recursion limit
  (`RecursionError`) reaches the caller of every entry, and a day file that is a
  folder stops the summary.
