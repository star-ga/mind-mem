#!/usr/bin/env bash
# pre-push-hook.sh — the last LOCAL gate before an identity becomes public.
#
# Why this exists in addition to the pre-commit hook: the pre-commit hook
# validates the identity that git *config* and the GIT_AUTHOR_*/GIT_COMMITTER_*
# environment would supply. It cannot see `git commit --author="..."`, which
# sets the author directly and bypasses both. Push is the moment the identity
# actually becomes public and the moment the real commit objects exist, so this
# is where the committed identity — not the configured one — can be checked.
#
# Install:
#   ln -sf ../../scripts/pre-push-hook.sh .git/hooks/pre-push
#
# stdin, one line per ref: <local ref> <local sha> <remote ref> <remote sha>
set -euo pipefail

ZERO='0000000000000000000000000000000000000000'
root="$(git rev-parse --show-toplevel)"
guard="$root/scripts/check_author_identity.sh"

# Fail CLOSED. A missing checker means the push is unverified, and an
# unverified push into public history is the exact thing being prevented.
if [ ! -x "$guard" ]; then
  echo "pre-push: $guard is missing or not executable — refusing to push unverified." >&2
  exit 1
fi

swap_guard="$root/scripts/memory_contract_swap_guard.py"
rc=0
swap_rc=0
while read -r _local_ref local_sha remote_ref remote_sha; do
  [ -n "${local_sha:-}" ] || continue
  # Branch deletion pushes nothing new.
  [ "$local_sha" = "$ZERO" ] && continue

  # Every commit this push brings that origin does not already have. A commit
  # already published (e.g. on main, reached through a merge) cannot be un-leaked
  # by refusing this push, and CI checks only base..head for the same reason.
  "$guard" range "$local_sha" --not --remotes=origin || rc=1

  # Main lands by direct push, so the memory contract swap guard (U.4) runs
  # here, on what main holds now and what this push would make it hold.
  if [ "${remote_ref:-}" = "refs/heads/main" ] && [ "${remote_sha:-$ZERO}" != "$ZERO" ]; then
    if [ ! -f "$swap_guard" ]; then
      echo "pre-push: $swap_guard is missing — refusing to push main unguarded." >&2
      swap_rc=1
    elif ! python3 "$swap_guard" --base "$remote_sha" --head "$local_sha"; then
      swap_rc=1
    fi
  fi
done

if [ "$swap_rc" -ne 0 ]; then
  echo "pre-push: refusing to push main — the memory contract swap guard did not pass (see above)." >&2
  exit 1
fi

if [ "$rc" -ne 0 ]; then
  echo "pre-push: refusing to push — the commits above carry a non-STARGA identity." >&2
  echo "Nothing was rewritten. Public history cannot be un-leaked, so this refuses before the push." >&2
  exit 1
fi
exit 0
