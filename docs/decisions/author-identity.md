# Commit author identity: policy and guard

Status: **policy in force; enforced by the guard below** · Scope: all public STARGA repositories

## Policy

Every commit in a public repository must be authored *and* committed by an
allowed identity pair: `STARGA Inc. <noreply@star.ga>` (or the spelling
`STARGA Inc`) or `Nikolai Nedovodin <info@star.ga>`. A pair is a name and an
e-mail together: `Nikolai Nedovodin <noreply@star.ga>` and
`STARGA Inc <info@star.ga>` are refused. The author and the committer are each
checked, and may be different allowed pairs. No other personal identity belongs
in public history.

**Three** spellings of the name occur in public history, and they are not
interchangeable to a string check:

| Spelling | Status |
|---|---|
| `STARGA Inc`   | allowlisted; supplied by the global git config |
| `STARGA Inc.`  | allowlisted; used in the documented commit recipe |
| `STARGA, Inc.` | **not** allowlisted; a single historical commit in `mind-spec` |

The period-less and period forms are both in active use (the global git config
supplies one, the documented recipe supplies the other), so a guard hard-coded
to either would reject the other, and both are allowlisted. The comma form is
deliberately *not* allowlisted: blessing a third spelling to make one commit
pass would entrench the drift this section exists to remove.
The name and the e-mail are checked together as a pair; neither is judged alone.

### Identities the guard rejects

1. **A personal identity.** This is the actual leak.
2. **An account that is neither the organization account nor recognized
   automation.** Standing `write` access on a public repository for accounts that
   do not commit under the organization identity is the path by which such
   commits occur. See *Access control* below.
3. **A coding tool's default identity.**
4. **A mixed pair**: an allowed name with the e-mail of the other pair, such
   as `STARGA Inc <info@star.ga>`. It is policy drift, and materially less
   severe than classes 1 to 3.

To list the identities that appear in a repository:

```bash
git -C <repo> log --format='%an <%ae>' origin/main | LC_ALL=C sort | uniq -c | sort -rn
```

`LC_ALL=C` matters: under a UTF-8 locale `sort` and `uniq` disagree about
adjacency and one identity is reported as several separate groups.

### Access control

```bash
gh api repos/star-ga/mind-mem/collaborators --jq '.[] | "\(.login) \(.role_name)"'
```

Only the organization account holds `write` on a public repository. Any other
collaborator with `write` must be confirmed as ours or revoked. This has higher
value than any change to history.

## Root cause

Two paths put a non-house identity into history, and they need different
fixes. The discriminator is GitHub's web-flow signature: server-created commits
are signed, client-created ones are not.

```bash
gh api repos/star-ga/mind-mem/commits/<sha> -q .commit.verification.reason
```

- **The merge button re-authors, the dominant path.** A merge landed through the
  GitHub UI is committed by `GitHub <noreply@github.com>` and the clicking
  account is stamped as author. **The durable fix is on the account, not in the
  repository:** the organization GitHub account's profile name must not be a
  person's name and its primary address must be `noreply@star.ga`, otherwise
  *every* server-side commit it creates leaks by construction. Setting the
  profile name and the primary address closes this path for all repositories at
  once; a repository-side hook can never reach it.
- **A clone on another machine.** Unsigned commits come from a real git client.
  Where no local hook was installed, only a CI or server-side check catches
  them.

## Decision

Two standing rules interact: *never rewrite public history* and *only an
allowed identity pair in new public history* (the Policy section is binding).
Public history is not rewritten. The policy is
enforced from now on by the account setting above and by the guard below.

- Addresses already published are cloned, forked and served by the commits API.
  A rewrite does not un-publish them: forks share an object network, so old
  commits stay fetchable by id after a force-push.
- A revert adds a new commit and never removes the original. It does not
  address an identity leak.
- A rewrite changes every commit id and breaks every existing clone, open pull
  request, tag, release reference and package provenance record that points at
  an id.

## The guard

- `scripts/check_author_identity.sh`: `staged` validates the identity the next
  commit would carry; `range <rev-args>` validates a set of commits.
- `scripts/pre-commit-hook.sh`: composite pre-commit hook.
- `scripts/pre-push-hook.sh`: **pre-push**, install with
  `ln -sf ../../scripts/pre-push-hook.sh .git/hooks/pre-push`. The pre-commit
  hook reads git *config* and the `GIT_AUTHOR_*` environment, so it cannot see
  `git commit --author="..."`, which sets the author directly and passes the
  hook. Push is where the real commit objects exist and where identity becomes
  public, so that is where the committed identity is checked. Fails closed if
  the checker is missing.
- **`author-identity` job in `.github/workflows/ci.yml`**: the load-bearing leg,
  and the only one that catches a commit made in a clone where no hook was
  installed. Scoped to the commits a push or PR introduces so pre-existing
  violations do not hold the gate permanently red.

Merge commits are checked on the author field only: a GitHub-created merge is
necessarily committed by `GitHub <noreply@github.com>`. Recognized automation
(dependabot) is exempt by allowlist; machine accounts leak no personal identity.

### Defects found in the first implementation, now fixed

Verified by running it, not by reading it:

- **A range that fails to resolve reported success.** `git log` was consumed
  through process substitution, which hides its exit status from `set -e`;
  `range deadbeef..cafebabe` printed `fatal: ambiguous argument` on stderr and
  still exited 0 with an all-clear. In CI, any `BASE` that no longer resolves
  (after a force-push, a rebased base, a deleted and recreated branch) turned the
  gate green while it checked nothing. The range is now resolved and its status
  checked before any commit is inspected.
- **An empty range reported "all commits conform".** Zero commits inspected, exit
  0, success message. The checker now counts what it inspected and prints that
  count, so a passing run proves it ran; `REQUIRE_NONEMPTY=1` makes an empty
  range an error where one is expected to be impossible.
- **`git commit --author=` bypassed the pre-commit hook entirely**, producing a
  commit under a personal identity while the hook reported success. Closed by
  the pre-push hook above.
- **Still open, in the CI leg:** when `BASE` is absent or all-zeros (a new
  branch's first push) the workflow falls back to `RANGE="$HEAD~1..$HEAD"` and
  therefore checks only the tip commit. A new branch pushed with twenty commits
  has nineteen of them unchecked. The pre-push hook uses
  `<sha> --not --remotes=origin` for this case, which is the correct range;
  the workflow should use the same. Requirement: the CI leg adopts that range.

## Remaining actions

1. **Confirm or revoke every non-organization collaborator that holds `write`**
   on a public repository. Highest value, and unrelated to history.
2. **Fix the GitHub account profile**: display name off a personal name, primary
   address to `noreply@star.ga`. This is what actually closes the merge-button
   path; it is an account setting, not a repository change.
3. Stop landing PRs with the merge button on public repositories; land via
   `git push`.
4. Reconcile the name spelling (`STARGA Inc` vs `STARGA Inc.`) so config and the
   documented recipe agree; until then keep both in the allowlist.
5. Install the pre-commit **and** pre-push hooks in every clone on every machine
   that commits to a STARGA repository; hooks are not transferred by `git clone`.
6. Set every local clone to `noreply@star.ga`.
7. Adopt the `author-identity` CI job in the other public repositories
   (`mind`, `mind-spec`, `mind-nerve`).
