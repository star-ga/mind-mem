"""Model checkpoint audit — scan for remote-code hooks, unsafe pickle, tokenizer injection.

Seven attack surfaces covered:
  1. Remote-code hooks  — auto_map / trust_remote_code flags in config files
  2. Python files       — any .py shipping with the checkpoint
  3. Weight format      — safetensors/gguf (safe) vs .bin/.pt/.pth (pickle, unsafe)
  4. Pickle opcodes     — every import is on a list of known ones, every stream parses to its end
  5. Tokenizer strings  — URLs / shell redirectors / script refs inside tokenizer.json
  6. Safetensors header — 8-byte LE length + JSON metadata sanity check
  7. Provenance         — base_model claim must match an allowlisted publisher
                           (Qwen / Llama / Mistral / Gemma / Granite / OpenAI /
                           Anthropic / DeepSeek / Phi / Falcon by default)

Plus a SHA-256 manifest of every file for tamper-detection downstream
(sign with ``mind_mem.model_signing`` to make the manifest signed).

Zero runtime dependencies beyond stdlib. No model loading. Static inspection only.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .path_redact import public_cause
from .pickle_scan import problems_of
from .terminal_text import styled

UNSAFE_WEIGHT_SUFFIXES = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
SAFE_WEIGHT_SUFFIXES = {".safetensors", ".gguf"}

URL_RE = re.compile(rb"https?://[^\s\"'<>\\]{8,}")
SHELL_RE = re.compile(rb"(?:curl|wget|bash\s+-|sh\s+-|nc\s+-|python\s+-c|import\s+os|import\s+subprocess)")


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    evidence: list[str] = field(default_factory=list)


@dataclass
class AuditReport:
    model_path: str
    checks: list[CheckResult] = field(default_factory=list)
    manifest: dict[str, str] = field(default_factory=dict)
    total_bytes: int = 0
    file_count: int = 0

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "passed": self.passed,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail, "evidence": c.evidence} for c in self.checks],
            "manifest": self.manifest,
        }


# --- Individual checks -------------------------------------------------------


def _config_candidates(root: Path) -> list[Path]:
    """Config files to inspect, de-duplicated and in a stable order.

    ``generation_config.json`` matches two of the globs below, so the raw
    concatenation lists it twice; ``rglob`` order is also filesystem
    dependent. Sorting a set fixes both — the same checkpoint must produce
    the same evidence on every machine.
    """
    found = set(root.rglob("config.json")) | set(root.rglob("*_config.json")) | set(root.rglob("generation_config.json"))
    return sorted(found)


def check_remote_code_hooks(root: Path) -> CheckResult:
    """Fail if any config file has auto_map or trust_remote_code=true.

    A config that cannot be read or parsed is *flagged*, not skipped. This
    check's PASS means "inspected every config, found no hooks"; silently
    dropping the unreadable ones would let it assert that over zero files,
    and an unparseable ``config.json`` is exactly what an author would ship
    to hide an ``auto_map`` from a scanner that a loader still honours.
    """
    hits: list[str] = []
    candidates = _config_candidates(root)
    for cfg in candidates:
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
        except Exception as exc:
            hits.append(f"{cfg.name}: unreadable ({public_cause(exc)})")
            continue
        if not isinstance(data, dict):
            hits.append(f"{cfg.name}: not a JSON object ({type(data).__name__})")
            continue
        if "auto_map" in data:
            hits.append(f"{cfg.name}: auto_map -> {data['auto_map']}")
        if data.get("trust_remote_code") is True:
            hits.append(f"{cfg.name}: trust_remote_code=true")
    return CheckResult(
        name="remote_code_hooks",
        passed=not hits,
        detail=(
            f"{len(candidates)} config file(s) parsed, no auto_map or trust_remote_code flags"
            if not hits
            else f"{len(hits)} problem(s) found"
        ),
        evidence=hits,
    )


def check_no_python_files(root: Path) -> CheckResult:
    """Fail if any .py file is present in the checkpoint."""
    py_files = [str(p.relative_to(root)) for p in root.rglob("*.py")]
    return CheckResult(
        name="no_python_files",
        passed=not py_files,
        detail="no .py files present" if not py_files else f"{len(py_files)} .py file(s) found",
        evidence=py_files,
    )


def check_weight_format(root: Path) -> CheckResult:
    """Prefer safetensors/gguf; flag every .bin/.pt/.pth/.ckpt."""
    unsafe: list[str] = []
    safe_count = 0
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in UNSAFE_WEIGHT_SUFFIXES:
            # training_args.bin is expected and gets separate pickle scan
            if p.name == "training_args.bin":
                continue
            unsafe.append(str(p.relative_to(root)))
        elif suffix in SAFE_WEIGHT_SUFFIXES:
            safe_count += 1
    return CheckResult(
        name="weight_format",
        passed=not unsafe,
        detail=(
            f"{safe_count} safetensors/gguf weight file(s); no pickle weights"
            if not unsafe
            else f"{len(unsafe)} unsafe pickle weight file(s) found"
        ),
        evidence=unsafe,
    )


def check_pickle_safety(root: Path) -> CheckResult:
    """Read the opcodes of every pickle file: each import is a known one, and each stream parses to its end."""
    flagged: list[str] = []
    pickle_files = sorted(p for p in root.rglob("*") if p.suffix.lower() in UNSAFE_WEIGHT_SUFFIXES and p.is_file())
    for pkl in pickle_files:
        flagged += [f"{pkl.name}: {problem}" for problem in problems_of(pkl)]
    return CheckResult(
        name="pickle_safety",
        passed=not flagged,
        detail=(
            f"{len(pickle_files)} pickle file(s) disassembled, only known imports"
            if not flagged
            else f"{len(flagged)} pickle file(s) with unknown imports or an unreadable stream"
        ),
        evidence=flagged,
    )


def check_tokenizer_injection(root: Path) -> CheckResult:
    """Scan high-risk tokenizer fields for URLs and shell commands.

    BPE vocab/merges naturally contain substrings like "curl" or "https://" as
    training-data artifacts — these are NOT attack surfaces. The real attack
    surface is: added_tokens, special_tokens, post_processor templates, and
    chat_template strings, where a malicious author can smuggle content that
    the *model sees* every turn or that tooling *renders* at load time.

    A tokenizer file that cannot be read or parsed is flagged rather than
    skipped: "no suspicious strings" must mean the file was inspected, not
    that it defeated the reader.
    """
    hits: list[str] = []
    scanned = 0

    def scan_value(source: str, value: Any) -> None:
        if isinstance(value, str):
            for url in URL_RE.findall(value.encode("utf-8")):
                try:
                    url_s = url.decode("utf-8", errors="replace")
                except Exception:
                    url_s = repr(url)
                if len(url_s) >= 20 and "/" in url_s[8:]:
                    hits.append(f"{source}: url {url_s[:120]}")
            for sh in SHELL_RE.findall(value.encode("utf-8")):
                hits.append(f"{source}: shell-like pattern {sh.decode('utf-8', errors='replace')}")
        elif isinstance(value, dict):
            for k, v in value.items():
                scan_value(f"{source}.{k}", v)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                scan_value(f"{source}[{i}]", v)

    for tok_file in sorted(root.rglob("tokenizer.json")):
        try:
            data = json.loads(tok_file.read_text(encoding="utf-8"))
        except Exception as exc:
            hits.append(f"{tok_file.name}: unreadable ({public_cause(exc)})")
            continue
        if not isinstance(data, dict):
            hits.append(f"{tok_file.name}: not a JSON object ({type(data).__name__})")
            continue
        scanned += 1
        # High-risk sections only — skip model.vocab and model.merges.
        for field_name in ("added_tokens", "post_processor", "normalizer", "pre_tokenizer", "decoder"):
            if field_name in data:
                scan_value(f"{tok_file.name}:{field_name}", data[field_name])

    for cfg_file in sorted(set(root.rglob("tokenizer_config.json")) | set(root.rglob("special_tokens_map.json"))):
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception as exc:
            hits.append(f"{cfg_file.name}: unreadable ({public_cause(exc)})")
            continue
        if not isinstance(data, dict):
            hits.append(f"{cfg_file.name}: not a JSON object ({type(data).__name__})")
            continue
        scanned += 1
        for field_name, value in data.items():
            # These are all attack-surface fields — tokenizer_config.json is
            # small and entirely operator-visible, so every field matters.
            scan_value(f"{cfg_file.name}:{field_name}", value)

    return CheckResult(
        name="tokenizer_injection",
        passed=not hits,
        detail=(
            f"{scanned} tokenizer file(s) scanned, no embedded URLs or shell patterns in tokenizer metadata"
            if not hits
            else f"{len(hits)} problem(s) found"
        ),
        evidence=hits[:20],  # cap noise
    )


def check_safetensors_header(root: Path) -> CheckResult:
    """Validate that every .safetensors has a well-formed header and no '__metadata__.code' key."""
    bad: list[str] = []
    count = 0
    for st in root.rglob("*.safetensors"):
        count += 1
        try:
            with st.open("rb") as f:
                hdr_len_bytes = f.read(8)
                if len(hdr_len_bytes) != 8:
                    bad.append(f"{st.name}: truncated header length")
                    continue
                (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
                if hdr_len > 100 * 1024 * 1024:
                    bad.append(f"{st.name}: header size {hdr_len} bytes (suspicious, >100MB)")
                    continue
                hdr_raw = f.read(hdr_len)
                hdr = json.loads(hdr_raw)
                meta = hdr.get("__metadata__", {})
                # Flag any metadata key that looks executable-intent.
                for key in meta:
                    if any(tok in key.lower() for tok in ("code", "script", "exec", "eval", "python")):
                        bad.append(f"{st.name}: suspicious metadata key {key}")
        except Exception as exc:
            bad.append(f"{st.name}: header parse failed ({public_cause(exc)})")
    return CheckResult(
        name="safetensors_header",
        passed=not bad,
        detail=f"{count} safetensors file(s), all headers clean" if not bad else f"{len(bad)} issue(s)",
        evidence=bad,
    )


def compute_manifest(root: Path) -> tuple[dict[str, str], int]:
    """SHA-256 every file in the checkpoint."""
    manifest: dict[str, str] = {}
    total = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
                total += len(chunk)
        # POSIX keys, matching ``model_manifest.compute_manifest_text``: a manifest is checked on a machine that is not
        # the one that built it, so os-native separators would mismatch every nested path.
        manifest[p.relative_to(root).as_posix()] = h.hexdigest()
    return manifest, total


# --- Top-level audit ---------------------------------------------------------


def audit_model(
    path: str | Path,
    *,
    allow_extra_publishers: tuple[str, ...] | None = None,
) -> AuditReport:
    """Run all seven static checks against a local model checkpoint.

    ``allow_extra_publishers`` augments the default provenance allowlist
    with operator-specific HF org slugs (e.g. an internal fine-tune
    org). Pass-through to :func:`mind_mem.model_provenance.check_provenance`.
    """
    from mind_mem.model_provenance import check_provenance

    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"model path not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"model path is not a directory: {root}")
    report = AuditReport(model_path=str(root))
    report.checks.append(check_remote_code_hooks(root))
    report.checks.append(check_no_python_files(root))
    report.checks.append(check_weight_format(root))
    report.checks.append(check_pickle_safety(root))
    report.checks.append(check_tokenizer_injection(root))
    report.checks.append(check_safetensors_header(root))

    # Provenance — translate ProvenanceFinding into our CheckResult shape
    # so it lands in the same report stream as the other six.
    prov = check_provenance(root, allow_extra=allow_extra_publishers)
    prov_evidence = list(prov.evidence)
    if prov.matched_publisher and prov.matched_publisher.startswith("operator-allowlist:"):
        prov_evidence.append(f"matched_via=operator allowlist ({prov.matched_publisher})")
    report.checks.append(
        CheckResult(
            name="provenance",
            passed=prov.passed,
            detail=prov.detail,
            evidence=prov_evidence,
        )
    )

    report.manifest, report.total_bytes = compute_manifest(root)
    report.file_count = len(report.manifest)
    return report


def format_report_text(report: AuditReport, *, color: bool = True) -> str:
    def c(text: str, code: str) -> str:
        return styled(text, code) if color else text

    ok = c("PASS", "32")
    bad = c("FAIL", "31")
    lines: list[str] = []
    lines.append(f"mind-mem model audit — {report.model_path}")
    lines.append(f"  files: {report.file_count}   total bytes: {report.total_bytes:,}")
    lines.append("")
    for chk in report.checks:
        tag = ok if chk.passed else bad
        lines.append(f"  [{tag}] {chk.name:24s} {chk.detail}")
        if not chk.passed:
            for ev in chk.evidence[:10]:
                lines.append(f"         · {ev}")
            if len(chk.evidence) > 10:
                lines.append(f"         · ... ({len(chk.evidence) - 10} more)")
    lines.append("")
    overall = ok if report.passed else bad
    lines.append(f"  overall: {overall}")
    return "\n".join(lines)
