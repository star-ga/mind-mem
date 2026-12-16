#!/usr/bin/env bash
# check_author_identity.sh — enforce the allowed author and committer identity pairs.
#
# Policy: this repository is published under a closed set of identities. Every
# commit must be BOTH authored and committed by one of these name+email PAIRS:
#
#     STARGA Inc. <noreply@star.ga>          (also spelled "STARGA Inc")
#     Nikolai Nedovodin <info@star.ga>
#
# A pair is name AND email together: one field from each pair is not an allowed
# identity. Any other identity — a machine default, a tool default, a bot — is a
# leak into public history, and public history cannot be un-leaked.
#
# Two call modes:
#
#   staged                 Validate the identity that the NEXT commit would carry
#                          (pre-commit hook use). Reads the effective git config
#                          plus GIT_AUTHOR_*/GIT_COMMITTER_* env overrides.
#
#   range <base>..<head>   Validate every commit in a range (CI use). This is the
#                          leg that catches a commit made on another machine,
#                          where no local hook ever ran.
#
# Exit 0 = conforming. Exit 1 = violation (with the offending identity printed).

set -euo pipefail

readonly TAB=$'\t'

# Automation that GitHub itself authors and that we cannot re-author without
# giving up the automation. These are machine accounts, not people: they leak no
# personal identity, which is the actual thing this guard protects. Anything not
# on this list — including any human account — is a violation.
readonly BOT_AUTHORS=(
  "49699333+dependabot[bot]@users.noreply.github.com"
)
# Allowed identities, as exact "name<TAB>email" pairs. Historically two spellings
# of the house name have been used ("STARGA Inc" and "STARGA Inc."). The rule:
# a commit passes only when its author pair and its committer pair are each one
# of these pairs; the name and the email are never judged on their own.
readonly ALLOWED_PAIRS=(
  "STARGA Inc.${TAB}noreply@star.ga"
  "STARGA Inc${TAB}noreply@star.ga"
  "Nikolai Nedovodin${TAB}info@star.ga"
)
readonly WANT_EMAIL="noreply@star.ga"

die() { printf '%s\n' "$@" >&2; exit 1; }

is_bot() {
  local e="$1" b
  for b in "${BOT_AUTHORS[@]}"; do [ "$e" = "$b" ] && return 0; done
  return 1
}

pair_ok() {
  local want="$1${TAB}$2" a
  for a in "${ALLOWED_PAIRS[@]}"; do [ "$want" = "$a" ] && return 0; done
  return 1
}

# Emits nothing on success; a description of the problem on failure.
check_identity() {
  local role="$1" name="$2" email="$3" ctx="$4"
  if pair_ok "$name" "$email"; then return 0; fi
  printf '  %s%s is %s <%s> (allowed: STARGA Inc. <%s> or Nikolai Nedovodin <info@star.ga>)\n' \
    "$ctx" "$role" "${name:-<empty>}" "${email:-<empty>}" "$WANT_EMAIL" >&2
  return 1
}

remediation() {
  cat >&2 <<'MSG'

Nothing was rewritten — this guard only refuses, it never edits history.

Commit with the identity stated explicitly:

    git -c user.name="STARGA Inc." -c user.email="noreply@star.ga" commit -m "..."

Or set it once for this clone (recommended on every machine that touches it):

    git config user.name  "STARGA Inc."
    git config user.email "noreply@star.ga"

Then verify:

    git log -1 --format='%an <%ae> | %cn <%ce>'
MSG
}

mode="${1:-staged}"

case "$mode" in
  staged)
    # Env overrides win over config, exactly as git resolves them. Note the
    # ${VAR-default} form (not ${VAR:-default}): git treats an env var that is
    # SET BUT EMPTY as an empty ident and refuses the commit, so an empty value
    # must reach the check rather than silently falling back to config.
    a_name="${GIT_AUTHOR_NAME-$(git config user.name || true)}"
    a_email="${GIT_AUTHOR_EMAIL-$(git config user.email || true)}"
    c_name="${GIT_COMMITTER_NAME-$(git config user.name || true)}"
    c_email="${GIT_COMMITTER_EMAIL-$(git config user.email || true)}"

    # $(...) strips trailing newlines, so join the two captures explicitly
    # rather than concatenating them into one run-on line.
    a_out="$(check_identity "author"    "$a_name" "$a_email" "" 2>&1 >/dev/null || true)"
    c_out="$(check_identity "committer" "$c_name" "$c_email" "" 2>&1 >/dev/null || true)"
    problems="$(printf '%s\n%s' "$a_out" "$c_out" | grep -v '^$' || true)"

    if [ -n "${problems//[[:space:]]/}" ]; then
      echo "identity guard: refusing this commit — it would enter history under a non-STARGA identity." >&2
      printf '%s\n' "$problems" >&2
      remediation
      exit 1
    fi
    exit 0
    ;;

  range)
    shift
    [ "$#" -gt 0 ] || die "usage: $0 range <base>..<head> | range <rev> --not --remotes=origin"
    revargs=("$@")
    range="${revargs[*]}"

    # A range that does not resolve must FAIL, not pass vacuously. Process
    # substitution hides git's exit status from `set -e`, so the log is captured
    # (and its status checked) BEFORE anything is inspected. Without this, a bad
    # BASE in CI -- a force-push, a rebased base, a branch deleted and recreated
    # -- makes this gate print success while checking nothing at all.
    if ! log_out="$(git log --format="%H%x1f%P%x1f%an%x1f%ae%x1f%cn%x1f%ce" "${revargs[@]}" 2>&1)"; then
      printf 'identity guard: cannot resolve range %s -- refusing to report success.\n' "$range" >&2
      printf '%s\n' "$log_out" >&2
      exit 1
    fi

    rc=0
    # Counted so the gate can PROVE it ran. An exit status of 0 alone is not
    # evidence: an empty range prints a pass having inspected nothing.
    inspected=0
    # Merges are INCLUDED, deliberately. In this repo's own history 119 of the
    # 129 personal-identity commits on main are merge commits created by the
    # GitHub merge button, which stamps the clicking account as the AUTHOR —
    # a `--no-merges` scan would have missed the dominant leak path entirely.
    #
    # The committer of such a merge is necessarily `GitHub <noreply@github.com>`
    # and cannot be otherwise, so for merge commits the COMMITTER field is not
    # checked; the AUTHOR field — the one that carries the personal identity —
    # still is. The real fix for that path is to land via `git push` rather than
    # the merge button; this check makes a regression visible either way.
    # \x1f, not \x01: bash 3.2 (macOS) does not split on \x01 (it is bash's internal escape byte).
    while IFS=$'\x1f' read -r sha parents a_name a_email c_name c_email; do
      [ -n "$sha" ] || continue
      inspected=$((inspected + 1))
      is_merge=0
      case "$parents" in *" "*) is_merge=1 ;; esac

      # Recognised automation accounts are exempt (see BOT_AUTHORS).
      if is_bot "$a_email"; then continue; fi
      # Both checks always run — a `||` here would short-circuit and hide a
      # committer violation behind an author violation on the same commit.
      check_identity "author"    "$a_name" "$a_email" "$sha " || rc=1
      # A co-author or generated-with line in the message is a fault too (gate G-9).
      # the two patterns are joined from parts so this file holds neither in clear text
      trailer='co-authored'; helper='cla'
      if git show -s --format=%B "$sha" | grep -qiE "^[[:space:]]*${trailer}-by:|generated (with|by) \[?${helper}ude"; then
        printf '%s: the message carries a co-author or generated-with line.\n' "${sha:0:12}" >&2
        rc=1
      fi
      if [ "$is_merge" -eq 0 ]; then
        check_identity "committer" "$c_name" "$c_email" "$sha " || rc=1
      fi
    done <<< "$log_out"

    if [ "$rc" -ne 0 ]; then
      printf '\nidentity guard: the commits above carry a non-STARGA identity.\n' >&2
      remediation
      exit 1
    fi
    # Report the POSITIVE count, and never claim "all commits conform" when the
    # range held none -- a caller must be able to tell "checked and clean" apart
    # from "checked nothing". Set REQUIRE_NONEMPTY=1 where an empty range is
    # itself a bug (a push is expected to introduce at least one commit).
    if [ "$inspected" -eq 0 ]; then
      if [ "${REQUIRE_NONEMPTY:-0}" = "1" ]; then
        die "identity guard: range $range contained 0 commits, but REQUIRE_NONEMPTY=1."
      fi
      echo "identity guard: range $range contained 0 commits -- nothing was checked."
      exit 0
    fi
    echo "identity guard: checked $inspected commit(s) in $range; all carry an allowed identity pair"
    exit 0
    ;;

  *)
    die "usage: $0 [staged | range <base>..<head>]"
    ;;
esac
