### Changed — The pre-push identity hook checks only the commits that origin does not have yet

- The pre-push identity hook checks only the commits that origin does not have
  yet. A branch that merges main is no longer refused for commits main already
  published; a new commit with a foreign identity is still refused
  (`tests/test_pre_push_hook_published_commits.py`).
