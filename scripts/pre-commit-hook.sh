#!/usr/bin/env bash

# Author guard (chained first: a wrong-identity commit must never be created).
# The guard program comes from MM_SDLC_BIN; with the variable unset the guard is
# skipped and the hook says so, so that the hook still works for other users.
if [ -n "${MM_SDLC_BIN:-}" ]; then
    bash "$MM_SDLC_BIN" precommit "$(git rev-parse --show-toplevel)" || exit 1
else
    echo "pre-commit: MM_SDLC_BIN is not set; the author guard was skipped" >&2
fi

# pre-commit-hook.sh — the repository's composite pre-commit hook.
#
# Install:
#   ln -sf ../../scripts/pre-commit-hook.sh .git/hooks/pre-commit
#
# This exists because there can only be ONE .git/hooks/pre-commit. Previously
# that slot was a symlink straight to scripts/anatomy-hook.sh; adding a second
# check by pointing the slot elsewhere would have silently disabled the first.
# New pre-commit checks belong here, in order.
#
# Ordering rationale: identity is checked FIRST and is fail-closed. There is no
# point regenerating documentation for a commit that must not be made.

set -euo pipefail

# Shared Git hooks may point into another checkout. Resolve helpers from the
# active worktree so generated documentation and its staged source agree.
SCRIPT_DIR="$(git rev-parse --show-toplevel)/scripts"

# 1. Identity guard — refuses a commit that would enter history under a
#    non-STARGA identity. Public history cannot be un-leaked, so this is a hard
#    stop, not a warning.
"$SCRIPT_DIR/check_author_identity.sh" staged

# 2. Anatomy refresh — regenerates and stages ANATOMY.md if stale.
[ -x "$SCRIPT_DIR/anatomy-hook.sh" ] && "$SCRIPT_DIR/anatomy-hook.sh"

# 3. Docs-alignment refresh — regenerates and stages the derived claim counts
#    (test functions, MCP tools, CI matrix) if a staged change made them stale.
#    Same shape as step 2 and advisory for the same reason: these numbers are a
#    cache of what the tree already knows, so the commit that invalidates them
#    should be the commit that refreshes them. Measured: the check_docs_alignment
#    CI job went red twice in one hour from three sessions, none of whom edited a doc.
[ -x "$SCRIPT_DIR/docs-alignment-hook.sh" ] && "$SCRIPT_DIR/docs-alignment-hook.sh"

exit 0
