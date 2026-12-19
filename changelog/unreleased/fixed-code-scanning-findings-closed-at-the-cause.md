### Fixed — Code-scanning findings closed at the cause

- Code-scanning findings closed at the cause: rollback confines the receipt
  timestamp to the applied-snapshots directory before any filesystem call; `scan`
  reports a generic world-staleness error (detail stays in the server log) instead of
  the exception text; two install-path `assert`s that guard runtime behaviour are now
  explicit exceptions, so they hold under `python -O`.
