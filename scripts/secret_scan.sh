#!/usr/bin/env bash
# Secret scan of the history with the rules of .gitleaks.toml.
# First it proves that the scan can fail: a token made at run time must be found
# in an ordinary file, in a test file and in a document. Then it scans.
#
# usage: scripts/secret_scan.sh [git log options, default: HEAD]
# exit 0 = clean, 1 = a secret was found, 2 = the scan itself does not work
set -euo pipefail
root=$(git rev-parse --show-toplevel)
command -v gitleaks >/dev/null || { echo "secret scan: gitleaks is not installed" >&2; exit 2; }

plant=$(mktemp -d)
trap 'rm -rf -- "${plant:?}"' EXIT
token="ghp_$(python3 -c 'import secrets, string; print("".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(36)))')"
mkdir -p "$plant/src" "$plant/tests" "$plant/docs"
for file in src/settings.py tests/test_planted.py docs/planted.md; do
  printf 'github_token = "%s"\n' "$token" > "$plant/$file"
done
report="$plant/report.json"
status=0
gitleaks dir "$plant" --config "$root/.gitleaks.toml" --redact=100 --no-banner --log-level error \
  --report-format json --report-path "$report" || status=$?
found=$(python3 -c 'import json, sys; print(len({row["File"] for row in json.load(open(sys.argv[1]))}))' "$report" 2>/dev/null || echo 0)
if [ "$status" -ne 1 ] || [ "$found" -ne 3 ]; then
  echo "secret scan: the planted token was found in $found of 3 files (status $status): the rules do not work" >&2
  exit 2
fi
echo "secret scan: the planted token was found in 3 of 3 files"

gitleaks git "$root" --config "$root/.gitleaks.toml" --gitleaks-ignore-path "$root/.gitleaksignore" \
  --redact=100 --no-banner --log-opts="${*:-HEAD}" --exit-code 1
