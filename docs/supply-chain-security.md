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

The package surface workflow (`.github/workflows/package-surface.yml`) runs on
every pull request and push to `main`, and in the release after the build and
before signing and publishing. It takes the built sdist and wheel, installs the
wheel with the test extras in a new environment, and compares what the two
packages expose against the reviewed allow-list `security/package-surface.json`:

- every wheel member outside `mind_mem/` and the dist-info folder, by path and
  content hash: a top-level module or package, a native library, a `.pth`
  file or a `.data` member that is not listed fails the gate. Every shipped
  Python file is scanned, imported and smoke-run, `mcp_server.py` included
- console entry points, and the MCP tool names. A tool that a shipped module
  registers when it is imported is seen wherever the module is and however the
  registration is spelled: the gate imports every shipped module of the built
  wheel and compares the tool names of every server object with the allow-list
- declared dependencies
- install-time hooks (`setup.py`, the build backend, `.pth` files, data scripts)
- network hosts named in code (docstrings and comments do not count)
- subprocess targets, native library loads through `ctypes`, and dynamic
  execution (`eval`, `exec`, `compile`)
- shell lines: shipped code starts no shell. A start whose program is a shell
  by its name (`sh`, `bash`, `dash`, `zsh`, `ksh`, `busybox`, `cmd`,
  `powershell`, `pwsh`, also behind `env`), whatever its options, and
  `os.system`, `os.popen`, `shell=True` and the `*_shell` calls, fails both
  legs unless the allow-list holds its whole argument list word for word. A
  computed word, or a call whose `**` mapping the scan cannot read, fails
  whatever the list holds
- star imports from a module of the scan's table, which fail whatever the list
  holds
- encoded blobs over 1 KiB
- vendored files, by content hash

Program starts have two legs. The run-time leg judges the code that the run executes, by Python audit events on Linux. It installs an interpreter audit
hook before the package is imported and records each `subprocess.Popen`, `os.system`,
`os.exec`, `os.posix_spawn`, `os.fork`, `os.forkpty`, `pty.spawn` and
`ctypes.dlopen` event. It runs in the test suite and in the child processes
that the tests start, in one test for each declared start site that a test can
execute, and in a smoke run that imports every module of the built wheel and
calls each console entry point with `--help`. A start belongs to the package
when a frame of the installed package folder is on its stack (the folder that
`mind_mem` is imported from, not any folder of that name). A start with only
test frames is the test's own; a start with a frame of a file outside the
package (a tool script that imports it), or in a process that loads no shipped
module (the pip process of the install test), has that process as its site and
needs its own entry; any other start is unattributed, and an unattributed
start fails the gate. The child start-up that installs the hook leaves the
child to import its own modules from its own path, as it would without it. A
started program is its resolved path: a declared name matches only the file
that the gate's own `PATH`, kept when the gate starts, gives for that name, so
`/tmp/x/git` is not `git`. A start that the gate cannot resolve fails: a
relative path, a bare name in a call that does not search `PATH`, an
environment that is not an exact `dict` of strings with an absolute `PATH`,
and a name that the search does not find. The shipped
names come from the wheel's list of files, so a start in `mcp_server.py` or any
other top-level module of the wheel is the package's.
Each run makes one known control start in a child process and needs its
record; a run with no control record fails, so a child start-up that breaks or
is left out cannot pass the gate silently. The scan judges the listed forms:
`tests/test_package_surface_forms.py` and `tests/test_package_surface_contract.py`
list them (among them the process pool reached through
`concurrent.futures.process`, `import concurrent.futures as cf`,
`from concurrent import futures`, `from multiprocessing import Process` and
`import multiprocessing.pool`), and it lists a spawn module that is stored,
passed or returned as a `dynamic@` site. Native code is judged by its load: a
`ctypes` load whose first frame outside the standard library is a package
frame, or with no frame outside it, must be declared, and what the loaded code
does afterwards is not seen. Neither leg sees: a start in code that no run
executes and that is written in a form outside the listed forms, a start
through `_posixsubprocess.fork_exec` or through `multiprocessing` with the
`spawn` or `forkserver` start method (these raise no audit event; the scan
lists each import of `multiprocessing`, `_posixsubprocess` and the process
pool in shipped code as a `process@` site), and a program that native code
starts after its load. The scan reads the forms that code writes in its
source. It does not follow a name put together at run time from strings, or a
start made by a C extension: both are limits of the gate. 11 of the 19 declared start sites are executed in the
test suite, and `tests/test_package_surface_runtime.py` names the others.

Any difference fails the release before upload. A change that is meant gets
reviewed and recorded with:

```bash
python scripts/package_surface.py --write
```

`python scripts/package_surface.py --check` runs the scan comparison locally,
and `--check --runtime` adds the run-time leg on the built wheel.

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
