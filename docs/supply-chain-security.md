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

### Verify wheel or tarball with cosign (Sigstore)

```bash
# Install cosign
brew install cosign          # macOS
# or: pip install sigstore   # cross-platform Python client

# Download the wheel + its .sigstore bundle from the GitHub Release
cosign verify-blob \
  --bundle mind_mem-4.4.0-py3-none-any.whl.sigstore \
  mind_mem-4.4.0-py3-none-any.whl

# Expected output:
# Verified OK
```

### Verify via sigstore Python client

```bash
pip install sigstore
python -m sigstore verify github \
  --cert-identity "https://github.com/star-ga/mind-mem/.github/workflows/release.yml@refs/tags/v3.2.0" \
  dist/mind_mem-4.4.0-py3-none-any.whl
```

### Verify PyPI attestation (PEP 740)

```bash
pip install pypi-attestations
python -m pypi_attestations verify mind-mem==4.4.0
```

### Verify the release checksum file

Every release carries `SHA256SUMS`, one line per release file (wheel, sdist,
signature bundles, SBOM). After downloading the release files into one
directory:

```bash
cd downloaded-release/
sha256sum --check SHA256SUMS
# or, from a checkout:
python scripts/release_checksums.py --verify downloaded-release/
```

`--verify` reports files that are missing, that differ, or that are present
but not listed.

### Package surface gate

The release job builds the sdist from the checkout and the wheel from the
unpacked sdist, then compares what the two packages expose against the
reviewed allow-list `security/package-surface.json`:

- console entry points, and the MCP tool names the built wheel's server
  registers when it is imported (`--runtime-tools`), joined with the names the
  source scan reads; the run-time list sees a registration however it is spelled
- declared dependencies
- install-time hooks (`setup.py`, the build backend, `.pth` files, data scripts)
- network hosts named in code (docstrings and comments do not count)
- subprocess targets, native library loads through `ctypes`, and dynamic
  execution (`eval`, `exec`, `compile`)
- encoded blobs over 1 KiB
- vendored files, by content hash

The scan finds a program start reached through these forms: an import alias
(also `from ... import ... as`), a second name made by assignment, annotation,
walrus, tuple unpacking, a default parameter or a loop variable, a star import,
`sys.modules`, `globals()`, `locals()`, `vars`, `__dict__`, `getattr`, a
computed import (`__import__`, `importlib.import_module`,
`importlib.__import__`, `builtins.__import__`) and an event loop's
`subprocess_exec` or `subprocess_shell`. A spawn module used for anything but
an attribute read (stored in a container, passed to a call, returned) is
listed as a `dynamic@` site. The scan does not find a program started through:
a spawn module kept as an object attribute or a class attribute and read back
later, a name reached through `builtins` or `__builtins__` other than
`__import__`, `multiprocessing` and `concurrent.futures.ProcessPoolExecutor`
(which start the Python interpreter), `webbrowser`, or a native extension
module other than the `ctypes` loaders. Code read from a data file and
executed is caught only as dynamic execution.

Any difference fails the release before upload. A change that is meant gets
reviewed and recorded with:

```bash
python scripts/package_surface.py --write
```

`python scripts/package_surface.py --check` runs the same comparison locally.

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
- Allowlist for test fixtures: `.gitleaks.toml` (dummy tokens, UUIDs,
  in-memory SQLite URIs)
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
