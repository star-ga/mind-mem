### Fixed — The two-process session summary test no longer fails at random

- The two-process session summary test no longer fails at random. Its worker
  rewrote the shared transcript with a truncating open, so the other process could
  hash zero bytes, miss the dedup and write a second summary block. The worker now
  creates a transcript whole: it writes the bytes to a temp file in the same folder
  and links that file to the transcript path, so a reader sees all the bytes or no
  file. It never opens a transcript for writing or replaces one, and it ignores
  only an existing path. The test runs with the shared transcript created before
  the workers start, and with the workers racing to create it. A structural test holds the worker to the link, and behaviour
  tests check that existing transcripts keep their bytes, inode and mtime (also in
  a warm process), that the summary records the digest of the created bytes, and
  that any other creation error is raised.
