"""Tensor-shape checks for a local checkpoint (roadmap P7519).

Header-only: shapes come from the safetensors JSON header. Only the 1-D
norm tensors are read as bytes (``check_norm_gains``).
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

from mind_mem.model_audit import CheckResult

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
_MAX_HEADER_BYTES = 100 * 1024 * 1024
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
_NORM_NAME_RE = re.compile(r"(?:^|\.)(?:\w*norm)\.weight$")

TensorHeader = dict[str, Any]


def _read_header(path: Path) -> tuple[TensorHeader, int]:
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length > _MAX_HEADER_BYTES:
            raise ValueError("header too large")
        return json.loads(handle.read(length)), 8 + length


def collect_tensors(root: Path) -> list[tuple[str, str, tuple[int, ...], Path, int, int]]:
    """(name, dtype, shape, file, abs_start, abs_end) for every tensor, sorted by name."""
    found = []
    for st in sorted(root.rglob("*.safetensors")):
        header, base = _read_header(st)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            found.append((name, str(info["dtype"]), tuple(info["shape"]), st, base + start, base + end))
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
    kv_heads = cfg.get("num_key_value_heads", heads)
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
    if arch not in SHAPE_TABLE_ARCHS or any(not isinstance(cfg.get(k), int) for k in _REQUIRED_KEYS):
        return CheckResult("tensor_shapes", False, "not checked: no shape table for this architecture", checked=False)
    try:
        tensors = collect_tensors(root)
    except (OSError, ValueError, KeyError, struct.error) as exc:
        return CheckResult("tensor_shapes", False, f"header unreadable ({exc})")
    if not tensors:
        return CheckResult("tensor_shapes", False, "not checked: no safetensors tensors", checked=False)
    problems = _shape_problems(tensors, cfg)
    detail = f"{len(tensors)} tensor shapes match config" if not problems else f"{len(problems)} shape mismatch(es)"
    return CheckResult("tensor_shapes", not problems, detail, problems[:20])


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
        return CheckResult("norm_gains", False, "not checked: no norm bounds for this architecture", checked=False)
    offset, max_gain = NORM_BOUNDS[arch]
    findings: list[str] = []
    scanned = 0
    try:
        tensors = [t for t in collect_tensors(root) if len(t[2]) == 1 and _NORM_NAME_RE.search(t[0])]
        for name, dtype, _shape, file, start, end in tensors:
            with file.open("rb") as handle:
                handle.seek(start)
                gains = [offset + v for v in _decode(handle.read(end - start), dtype)]
            scanned += 1
            if _longest_zero_run(gains) >= MIN_ZERO_RUN:
                findings.append(f"{name}: run of {_longest_zero_run(gains)} channels with effective gain 0")
            if any(abs(g) > max_gain for g in gains):
                findings.append(f"{name}: effective gain above {max_gain}")
    except (OSError, ValueError, KeyError, struct.error) as exc:
        return CheckResult("norm_gains", False, f"norm tensors unreadable ({exc})")
    if not scanned:
        return CheckResult("norm_gains", False, "not checked: no norm tensors", checked=False)
    detail = f"{scanned} norm tensor(s) clean" if not findings else f"{len(findings)} suspicious norm pattern(s)"
    return CheckResult("norm_gains", not findings, detail, findings[:20])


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
