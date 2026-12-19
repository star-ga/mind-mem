### Fixed — A file that cannot be read on the summary

- A file that cannot be read on the summary, capture and bootstrap paths now stops
  the run; only a missing file or folder reads as empty. The summary dedup read of
  the day file, the transcript folder walk, the daily log folder, `CLAUDE.md` and
  `MEMORY.md`, the entities folder and `SIGNALS.md` were checked with `os.path`
  tests that report a permission error as "no file". So a day file that held the
  digest but could not be read gave a dry run that printed "Would write", and a
  transcript folder that could not be listed was left out of the scan. Each now
  raises the `OSError`. An empty day file now gets the day header. A table test
  makes one read fail for each reader on these paths (a file with mode 000 or 200,
  a folder that cannot be searched, a symbolic link loop) and requires the error
  at the caller with no summary or signal block written; an inventory test fails
  when a reader on these paths has no case. Upgrade note: a scan of
  `~/.claude/projects` with a folder the user cannot list now stops with
  `PermissionError`.
