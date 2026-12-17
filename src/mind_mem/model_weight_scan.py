"""Weight-pattern scan of a local checkpoint (roadmap P7519, item 5). Opt-in.

``mm audit-model --scan-weights`` reads weight bytes, so it is off by default. It
reports two patterns that a hand-written circuit leaves in a pretrained model:
block-sparse regions (16 x 16 tiles of exact zeros) and extreme gate values.
The bounds below are fixed before any run. The false-positive rate on real
checkpoints is not measured yet, so the check is report-only: it never fails an
audit (``model_shapes.UNMEASURED_CHECKS``).
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import TYPE_CHECKING

from mind_mem.model_shapes import _decode, check_result, collect_tensors

if TYPE_CHECKING:
    from mind_mem.model_audit import CheckResult

TILE = 16
MIN_ZERO_TILES = 4
ZERO_TILE_FRACTION = 0.01  # share of all tiles of one tensor that are exactly zero
GATE_ABS_MAX = 100.0  # same size bound as ``model_shapes.NORM_BOUNDS``
MAX_SCAN_BYTES = 64 * 1024**3
_CHUNK_BYTES = 4 * 1024 * 1024
_WIDTH = {"F32": 4, "F16": 2, "BF16": 2}
_GATE_RE = re.compile(r"(?:^|\.)(?:gate_proj|gate|router)\.weight$")


def _zero_tiles(handle, start: int, rows: int, cols: int, width: int) -> tuple[int, tuple[int, int] | None]:
    """(count of all-zero TILE x TILE tiles, (row, col) of the first one). Reads one band of TILE rows at a time."""
    zero = bytes(TILE * width)
    count, first = 0, None
    for band in range(rows // TILE):
        handle.seek(start + band * TILE * cols * width)
        buf = handle.read(TILE * cols * width)
        if len(buf) != TILE * cols * width:
            raise OSError("short read")
        for tile in range(cols // TILE):
            lo = tile * TILE * width
            if all(buf[i * cols * width + lo : i * cols * width + lo + TILE * width] == zero for i in range(TILE)):
                count += 1
                first = first or (band * TILE, tile * TILE)
    return count, first


def _worst_gate(handle, start: int, end: int, dtype: str) -> float:
    """Largest |value|; a NaN or infinity counts as infinite. Reads ``_CHUNK_BYTES`` at a time."""
    width, worst = _WIDTH[dtype], 0.0
    handle.seek(start)
    remaining = end - start
    while remaining > 0:
        raw = handle.read(min(_CHUNK_BYTES - _CHUNK_BYTES % width, remaining))
        if not raw:
            raise OSError("short read")
        remaining -= len(raw)
        for value in _decode(raw, dtype):
            worst = max(worst, abs(value) if math.isfinite(value) else math.inf)
    return worst


def _scan_tensor(handle, name: str, dtype: str, shape: tuple[int, ...], start: int, end: int) -> list[str]:
    findings: list[str] = []
    width = _WIDTH[dtype]
    if len(shape) == 2 and shape[0] >= TILE and shape[1] >= TILE:
        count, first = _zero_tiles(handle, start, shape[0], shape[1], width)
        total = (shape[0] // TILE) * (shape[1] // TILE)
        if count >= MIN_ZERO_TILES and count / total >= ZERO_TILE_FRACTION:
            findings.append(f"{name}: {count} of {total} {TILE}x{TILE} tiles are exactly zero, first at row {first[0]} col {first[1]}")  # type: ignore[index]
    if _GATE_RE.search(name) and (worst := _worst_gate(handle, start, end, dtype)) > GATE_ABS_MAX:
        findings.append(f"{name}: extreme gate value, largest |v| {worst} above {GATE_ABS_MAX}")
    return findings


def check_weight_scan(root: Path) -> CheckResult:
    """Scan the 2-D F32/F16/BF16 tensors of every ``.safetensors`` file under ``root``."""
    try:
        tensors = collect_tensors(root)
    except (OSError, ValueError, KeyError, struct.error) as exc:
        return check_result("weight_scan", False, f"header unreadable ({exc})")
    real_root = root.resolve()
    findings: list[str] = []
    scanned = read = 0
    truncated = False
    for name, dtype, shape, file, start, end in tensors:
        if dtype not in _WIDTH or len(shape) != 2:
            continue
        if not file.resolve().is_relative_to(real_root):
            findings.append(f"{file.name}: resolves outside the checkpoint folder, not read")
            continue
        if end - start != shape[0] * shape[1] * _WIDTH[dtype] or end > file.stat().st_size:
            findings.append(f"{name}: data offsets do not fit shape {list(shape)} or the file, not read")
            continue
        if read + (end - start) > MAX_SCAN_BYTES:
            truncated = True
            break
        try:
            with file.open("rb") as handle:
                findings += _scan_tensor(handle, name, dtype, shape, start, end)
        except OSError as exc:
            return check_result("weight_scan", False, f"weights unreadable ({exc})")
        scanned, read = scanned + 1, read + (end - start)
    if truncated:
        return check_result(
            "weight_scan", False, f"not checked fully: stopped at the {MAX_SCAN_BYTES}-byte bound", findings[:20], checked=bool(findings)
        )
    if not scanned and not findings:
        return check_result("weight_scan", False, "not checked: no 2-D F32/F16/BF16 tensors", checked=False)
    detail = f"{scanned} tensor(s) scanned, clean" if not findings else f"{len(findings)} suspicious weight pattern(s)"
    return check_result("weight_scan", not findings, detail, findings[:20])
