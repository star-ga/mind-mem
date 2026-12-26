# Supply-Chain Security

MIND-Mem ships with a layered supply-chain security posture covering SAST,
dependency auditing, secret scanning, SBOM generation, and Sigstore signing
for every release artifact.

---

## What We Sign

Every `v*` tag triggers `.github/workflows/release.yml`, which signs:

| Artifact | Tool | Standard |
|---|---|---|
| `dist/*.whl` | Sigstore (`sigstore/gh-action-sigstore-python`) | SLSA provenance (keyless OIDC) |
| `dist/*.tar.gz` | Sigstore (`sigstore/gh-action-sigstore-python`) | SLSA provenance (keyless OIDC) |
| `sbom.cdx.json` | Attached to GitHub Release | CycloneDX 1.4+ |

PyPI uploads additionally generate PEP 740 attestations automatically via
`pypa/gh-action-pypi-publish` when the `id-token: write` permission is
present on a trusted publisher environment.

---

## How to Verify a Release

Each GitHub Release carries a Sigstore bundle beside the wheel and beside the source archive:
`<file>.sigstore.json`. The certificate in the bundle names the
workflow and the tag that made the file. A check that names no identity accepts a signature of
anybody, so both commands below name it.

Set the version once. The tag in the identity must be the tag of the file:

```bash
VERSION=5.0.7
FILE=mind_mem-${VERSION}-py3-none-any.whl
IDENTITY=https://github.com/star-ga/mind-mem/.github/workflows/release.yml@refs/tags/v${VERSION}
ISSUER=https://token.actions.githubusercontent.com

# the file and its bundle, from the GitHub Release
curl -fLO https://github.com/star-ga/mind-mem/releases/download/v${VERSION}/${FILE}
curl -fLO https://github.com/star-ga/mind-mem/releases/download/v${VERSION}/${FILE}.sigstore.json
```

### Verify wheel or tarball with cosign

With cosign 3 or later (cosign 2 needs `--new-bundle-format` too):

```bash
cosign verify-blob \
  --bundle "${FILE}.sigstore.json" \
  --certificate-identity "${IDENTITY}" \
  --certificate-oidc-issuer "${ISSUER}" \
  "${FILE}"

# Expected output:
# Verified OK
```

### Verify with the sigstore Python client

```bash
pip install sigstore
python -m sigstore verify identity \
  --bundle "${FILE}.sigstore.json" \
  --cert-identity "${IDENTITY}" \
  --cert-oidc-issuer "${ISSUER}" \
  "${FILE}"
```

### Verify PyPI attestation (PEP 740)

```bash
pip install pypi-attestations
python -m pypi_attestations verify pypi \
  --repository https://github.com/star-ga/mind-mem \
  "pypi:${FILE}"
```

For the source archive, set `FILE=mind_mem-${VERSION}.tar.gz`.

---

## Where SBOMs Live

- **GitHub Releases** — `sbom.cdx.json` is attached to every `v*` release
  as a CycloneDX JSON SBOM.  Download from:
  `https://github.com/star-ga/mind-mem/releases/latest`

- **CI artifacts** — the `sbom-cdx` artifact is retained for 90 days on
  every push to `main` and every PR (from the `sbom` job in
  `.github/workflows/security.yml`).

- **PyPI attestations** — PEP 740 attestations are attached to each PyPI
  upload and are visible at:
  `https://pypi.org/project/mind-mem/#attestations`

---

## SAST Results

### CodeQL

Runs on every push to `main`, every PR, and weekly (Monday 06:00 UTC).

- Config: `.github/workflows/security.yml` → `codeql` job
- Results: **GitHub Security tab** → Code scanning → CodeQL
- Query suite: `security-extended` (broader than the default suite)

### Bandit

Runs on every push to `main`, every PR, and weekly.

- Config: `.github/workflows/security.yml` → `bandit` job
- Results: **GitHub Security tab** → Code scanning → bandit (SARIF upload)
- Also enforced locally via `.pre-commit-config.yaml` (medium+ severity)

---

## Dependency Audit

`pip-audit` runs against the installed dependency graph on every push,
PR, and weekly schedule.

- Config: `.github/workflows/security.yml` → `pip-audit` job
- Artifact: `pip-audit-results` (JSON, retained 90 days)
- Advisory databases: PyPA, OSV

---

## Secret Scanning

Gitleaks scans the full commit history on every push and PR.

- Config: `.github/workflows/security.yml` → `secrets-scan` job
- `scripts/secret_scan.sh` runs the default rules of gitleaks. Before each
  scan it plants a token that it made at run time, in a source file, a test and
  a document, and stops when the scan does not find all three.
- `.gitleaks.toml` leaves out one table of published checksums.
  `.gitleaksignore` names single places of the history that hold a made-up value
- Local enforcement: `detect-secrets` pre-commit hook with baseline at
  `.secrets.baseline`

---

## Container Scanning

Trivy scans both shipped Docker images -- the root `Dockerfile` and the
multi-stage `deploy/docker/Dockerfile` -- for HIGH/CRITICAL CVEs whenever a
`Dockerfile` or `deploy/docker/` changes, and on the weekly schedule.

- Config: `.github/workflows/security.yml` → `docker-scan` job (one matrix row per image)
- Results: **GitHub Security tab** → Code scanning → `trivy` (root image) and `trivy-deploy` (deploy image), SARIF upload
- Severity gate: `HIGH,CRITICAL` with `--ignore-unfixed`

---

## Local Pre-Commit Enforcement

Install hooks once per clone:

```bash
pip install pre-commit
pre-commit install

# Generate detect-secrets baseline (first time only)
detect-secrets scan > .secrets.baseline
```

Hooks enforced on every `git commit`:

| Hook | What |
|---|---|
| `ruff` | Lint + auto-fix |
| `ruff-format` | Format |
| `bandit` | SAST (medium+ severity, `src/` only) |
| `detect-secrets` | Secret pattern detection |
| Standard hooks | Trailing whitespace, YAML/JSON/TOML validity, merge conflicts |
