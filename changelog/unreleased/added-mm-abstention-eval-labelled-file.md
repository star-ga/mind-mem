### Added — `mm abstention-eval --labelled FILE`

- `mm abstention-eval --labelled FILE`: the falsification condition as a command. Serves
  labelled present/absent queries through `mm recall`'s door and reports the AUC of the
  statistic, per-class distributions, how often the bands would act on an absent answer,
  and a verdict (`separates` / `weak` / `no_signal` -> exit 3 / `insufficient`). On the
  shipped fixture the statistic separates on the FTS-indexed path (AUC 0.92) and does not on
  the unindexed full-scan fallback (AUC 0.48); the fixture is not evidence about any real
  workspace.
