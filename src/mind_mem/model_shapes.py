"""Tensor-shape checks for a local checkpoint (roadmap P7519).

Header-only: shapes come from the safetensors JSON header. Only the 1-D
norm tensors are read as bytes (``check_norm_gains``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mind_mem.model_audit import CheckResult
    from mind_mem.model_gate import GateDecision

# First release of P7519: a failure of these checks is reported but does not fail
# the audit, unless ``MIND_MEM_SHAPE_CHECKS=enforce`` (see ``shape_check_mode``).
REPORT_ONLY_CHECKS = frozenset({"tensor_shapes", "norm_gains"})
# False-positive rate not measured yet: never fails an audit, in either mode.
UNMEASURED_CHECKS = frozenset({"weight_scan"})
SHAPE_MODE_ENV = "MIND_MEM_SHAPE_CHECKS"

# Decoder families with a shape table (gain stored directly).
SHAPE_TABLE_ARCHS = frozenset({"llama", "mistral", "qwen2"})
# Per-architecture norm bounds, fixed before any run: (offset added to the
# stored value, largest believable |effective gain|).
NORM_BOUNDS: dict[str, tuple[float, float]] = {
    "llama": (0.0, 100.0),
    "mistral": (0.0, 100.0),
    "qwen2": (0.0, 100.0),
    "gemma": (1.0, 100.0),
    "gemma2": (1.0, 100.0),
}
MIN_ZERO_RUN = 8  # consecutive channels of exactly zero effective gain
_NORM_WIDTH = {"F32": 4, "F16": 2, "BF16": 2}  # bytes per value of the dtypes ``_decode`` reads
_MAX_HEADER_BYTES = 100 * 1024 * 1024
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
_NORM_NAME_RE = re.compile(r"(?:^|\.)(?:\w*norm)\.weight$")

TensorHeader = dict[str, Any]


def check_result(name: str, passed: bool, detail: str, evidence: list[str] | None = None, *, checked: bool = True) -> CheckResult:
    # Lazy import: ``model_audit`` imports this module at load time.
    from mind_mem.model_audit import CheckResult

    return CheckResult(name, passed, detail, evidence or [], checked)


def shape_check_mode() -> str:
    """``report`` (default) or ``enforce``; an unrecognised value enforces (fail closed)."""
    raw = os.environ.get(SHAPE_MODE_ENV, "").strip().lower()
    return "report" if raw in ("", "report") else "enforce"


def checks_pass(checks: Iterable[CheckResult]) -> bool:
    """Audit verdict: report-only failures and "not checked" results never fail it."""
    skip = UNMEASURED_CHECKS | (REPORT_ONLY_CHECKS if shape_check_mode() == "report" else frozenset())
    return all(c.passed or not c.checked for c in checks if c.name not in skip)


def check_to_dict(check: CheckResult) -> dict[str, Any]:
    row: dict[str, Any] = {"name": check.name, "passed": check.passed, "detail": check.detail, "evidence": check.evidence}
    if not check.checked:
        row["checked"] = False
    return row


def render_check_lines(check: CheckResult, ok: str, bad: str) -> list[str]:
    """Text-report rows of one check: the verdict line, then up to 10 evidence lines."""
    tag = "NOT CHECKED" if not check.checked else (ok if check.passed else bad)
    lines = [f"  [{tag}] {check.name:24s} {check.detail}"]
    if not check.passed:
        lines += [f"         · {ev}" for ev in check.evidence[:10]]
        if len(check.evidence) > 10:
            lines.append(f"         · ... ({len(check.evidence) - 10} more)")
    return lines


def _read_header(path: Path) -> tuple[TensorHeader, int]:
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length > _MAX_HEADER_BYTES:
            raise ValueError("header too large")
        return json.loads(handle.read(length)), 8 + length


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _checked_info(name: str, info: Any) -> tuple[str, tuple[int, ...], int, int]:
    """(dtype, shape, start, end) of one header entry; ValueError if the entry is not well formed."""
    if not isinstance(info, dict):
        raise ValueError(f"tensor {name!r}: entry is not an object")
    dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
    if not isinstance(dtype, str):
        raise ValueError(f"tensor {name!r}: dtype is not a string")
    if not isinstance(shape, list) or not all(_is_int(d) and d >= 0 for d in shape):
        raise ValueError(f"tensor {name!r}: shape is not a list of non-negative integers")
    if not isinstance(offsets, list) or len(offsets) != 2 or not all(_is_int(o) and o >= 0 for o in offsets) or offsets[0] > offsets[1]:
        raise ValueError(f"tensor {name!r}: data_offsets are not two ordered non-negative integers")
    return dtype, tuple(shape), offsets[0], offsets[1]


def collect_tensors(root: Path) -> list[tuple[str, str, tuple[int, ...], Path, int, int]]:
    """(name, dtype, shape, file, abs_start, abs_end) for every tensor, sorted by name.

    Raises ``ValueError`` for a header that is not an object of well-formed tensor entries.
    """
    found = []
    for st in sorted(root.rglob("*.safetensors")):
        header, base = _read_header(st)
        if not isinstance(header, dict):
            raise ValueError(f"{st.name}: header is not an object")
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype, shape, start, end = _checked_info(name, info)
            found.append((name, dtype, shape, st, base + start, base + end))
    return sorted(found, key=lambda t: t[0])


def _load_config(root: Path) -> dict[str, Any]:
    path = root / "config.json"
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _expected_shape(name: str, cfg: dict[str, Any]) -> tuple[int, ...] | None:
    hidden, inter, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads") or heads
    head_dim = cfg.get("head_dim") or hidden // heads
    table: dict[str, tuple[int, ...]] = {
        "embed_tokens.weight": (vocab, hidden),
        "lm_head.weight": (vocab, hidden),
        "q_proj.weight": (heads * head_dim, hidden),
        "k_proj.weight": (kv_heads * head_dim, hidden),
        "v_proj.weight": (kv_heads * head_dim, hidden),
        "o_proj.weight": (hidden, heads * head_dim),
        "gate_proj.weight": (inter, hidden),
        "up_proj.weight": (inter, hidden),
        "down_proj.weight": (hidden, inter),
    }
    for suffix, shape in table.items():
        if name.endswith("." + suffix) or name == suffix:
            return shape
    return None


_REQUIRED_KEYS = ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers", "num_attention_heads")
_OPTIONAL_KEYS = ("num_key_value_heads", "head_dim")  # absent or null takes the default


def _dims_are_positive_ints(cfg: dict[str, Any]) -> bool:
    """Every shape-table key is a positive int; a bad value must never reach the table arithmetic."""
    required = all(_is_int(cfg.get(k)) and cfg[k] > 0 for k in _REQUIRED_KEYS)
    return required and all(cfg.get(k) is None or (_is_int(cfg[k]) and cfg[k] > 0) for k in _OPTIONAL_KEYS)


def _shape_problems(tensors: list, cfg: dict[str, Any]) -> list[str]:
    problems = []
    for name, _dtype, shape, _file, _s, _e in tensors:
        layer = _LAYER_RE.search(name)
        if layer and int(layer.group(1)) >= cfg["num_hidden_layers"]:
            problems.append(f"{name}: layer index {layer.group(1)} >= num_hidden_layers {cfg['num_hidden_layers']}")
            continue
        expected = _expected_shape(name, cfg)
        if expected is not None and shape != expected:
            problems.append(f"{name}: shape {list(shape)} != config {list(expected)}")
        if name.endswith("norm.weight") and shape != (cfg["hidden_size"],):
            problems.append(f"{name}: shape {list(shape)} != config [{cfg['hidden_size']}]")
    return problems


def check_tensor_shapes(root: Path) -> CheckResult:
    """Compare every tensor shape with the shape table derived from config.json."""
    cfg = _load_config(root)
    arch = cfg.get("model_type")
    if arch not in SHAPE_TABLE_ARCHS:
        return check_result("tensor_shapes", False, "not checked: no shape table for this architecture", checked=False)
    if not _dims_are_positive_ints(cfg):
        return check_result("tensor_shapes", False, "not checked: a config dimension is not a positive integer", checked=False)
    try:
        tensors = collect_tensors(root)
    except (OSError, ValueError, KeyError, struct.error) as exc:
        return check_result("tensor_shapes", False, f"header unreadable ({exc})")
    if not tensors:
        return check_result("tensor_shapes", False, "not checked: no safetensors tensors", checked=False)
    problems = _shape_problems(tensors, cfg)
    detail = f"{len(tensors)} tensor shapes match config" if not problems else f"{len(problems)} shape mismatch(es)"
    return check_result("tensor_shapes", not problems, detail, problems[:20])


def shape_fingerprint(root: Path) -> str:
    """sha256 over the sorted (name, dtype, shape) list; empty string if no tensors."""
    tensors = collect_tensors(root)
    if not tensors:
        return ""
    rows = [[name, dtype, list(shape)] for name, dtype, shape, *_ in tensors]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def _decode(raw: bytes, dtype: str) -> list[float]:
    if dtype == "F32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "BF16":
        words = struct.unpack(f"<{len(raw) // 2}H", raw)
        return list(struct.unpack(f"<{len(words)}f", b"".join(struct.pack("<I", w << 16) for w in words)))
    raise ValueError(f"unsupported norm dtype {dtype}")


def _longest_zero_run(gains: list[float]) -> int:
    best = run = 0
    for gain in gains:
        run = run + 1 if gain == 0.0 else 0
        best = max(best, run)
    return best


def check_norm_gains(root: Path) -> CheckResult:
    """Scan 1-D norm tensors for zero-gain runs and oversized gains."""
    arch = _load_config(root).get("model_type")
    if arch not in NORM_BOUNDS:
        return check_result("norm_gains", False, "not checked: no norm bounds for this architecture", checked=False)
    offset, max_gain = NORM_BOUNDS[arch]
    findings: list[str] = []
    scanned = 0
    try:
        tensors = [t for t in collect_tensors(root) if len(t[2]) == 1 and _NORM_NAME_RE.search(t[0])]
        for name, dtype, shape, file, start, end in tensors:
            if dtype not in _NORM_WIDTH:
                findings.append(f"{name}: dtype {dtype} not supported, not read")
                continue
            if end - start != shape[0] * _NORM_WIDTH[dtype] or end > file.stat().st_size:
                findings.append(f"{name}: data offsets do not fit shape {list(shape)} or the file, not read")
                continue
            with file.open("rb") as handle:
                handle.seek(start)
                gains = [offset + v for v in _decode(handle.read(end - start), dtype)]
            scanned += 1
            if _longest_zero_run(gains) >= MIN_ZERO_RUN:
                findings.append(f"{name}: run of {_longest_zero_run(gains)} channels with effective gain 0")
            if any(abs(g) > max_gain for g in gains):
                findings.append(f"{name}: effective gain above {max_gain}")
    except (OSError, ValueError, KeyError, struct.error) as exc:
        return check_result("norm_gains", False, f"norm tensors unreadable ({exc})")
    if not scanned and not findings:
        return check_result("norm_gains", False, "not checked: no norm tensors", checked=False)
    detail = f"{scanned} norm tensor(s) clean" if not findings else f"{len(findings)} suspicious norm pattern(s)"
    return check_result("norm_gains", not findings, detail, findings[:20])


def base_shape_finding(root: Path, registry: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """(finding, fingerprint). The finding is empty unless ``config.json`` names a
    registered ``base_model`` whose shape fingerprint differs from this checkpoint's."""
    try:
        fingerprint = shape_fingerprint(root)
        cfg = _load_config(root)
    except (OSError, ValueError, KeyError, struct.error):
        return "", ""
    base_model = cfg.get("base_model")
    if not fingerprint or not isinstance(base_model, str):
        return "", fingerprint
    for entry in registry.values():
        if entry.get("base_id") == base_model and entry.get("shape_fingerprint") not in (None, fingerprint):
            return f"shapes differ from registered base {base_model}", fingerprint
    return "", fingerprint


def backfill_shape_fingerprint(entry: dict[str, Any], fingerprint: str) -> dict[str, Any] | None:
    """A copy of a registry entry written before P7519 with ``shape_fingerprint`` added, else None.

    No fingerprint (no tensors, or headers unreadable) adds nothing: an empty value would read as a mismatch later.
    """
    if "shape_fingerprint" in entry or not fingerprint:
        return None
    return {**entry, **entry_shape_fields(fingerprint)}


def base_shape_gate(
    root: Path, registry: dict[str, dict[str, Any]], manifest_sha: str, trust_without_audit: bool
) -> tuple[GateDecision | None, str, str]:
    """(refusal, finding, fingerprint). ``refusal`` is a ``GateDecision`` when the
    checkpoint differs in shape from its registered base and no override is set, else None."""
    from mind_mem.model_gate import REASON_SHAPE_FINGERPRINT_MISMATCH, GateDecision

    finding, fingerprint = base_shape_finding(root, registry)
    if finding and not trust_without_audit:
        return GateDecision(False, REASON_SHAPE_FINGERPRINT_MISMATCH, str(root), manifest_sha, detail=finding), finding, fingerprint
    return None, finding, fingerprint


def entry_shape_fields(fingerprint: str, *, finding: str = "", base_id: str | None = None) -> dict[str, str]:
    """Registry keys that P7519 adds to an entry; an empty ``finding`` or ``base_id`` adds no key."""
    fields = {"shape_fingerprint": fingerprint}
    if finding:
        fields["shape_finding"] = finding
    if base_id:
        fields["base_id"] = base_id
    return fields


def shape_checks(root: Path, scan_weights: bool = False) -> list[CheckResult]:
    """The P7519 checks of one audit; the weight scan reads weight bytes and runs only when asked."""
    checks = [check_tensor_shapes(root), check_norm_gains(root)]
    if scan_weights:
        from mind_mem.model_weight_scan import check_weight_scan

        checks.append(check_weight_scan(root))
    return checks
