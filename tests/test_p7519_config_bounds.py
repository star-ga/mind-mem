"""P7519: config dimensions and norm tensor offsets are checked before any use.

A config value that is not a positive integer gives "not checked" (never a pass,
never an exception). A norm tensor whose data offsets do not fit its shape or its
file is reported and not read, so ``norm_gains`` never reads more than the norm bytes.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from mind_mem import model_audit, model_shapes
from tests.test_model_shapes import CFG, _ckpt, _tensors

BAD_VALUES = [0, -2, None, "2", 2.0, True, [2]]


KEYS = ["num_attention_heads", "num_key_value_heads", "head_dim", "hidden_size", "num_hidden_layers"]
# An explicit null of an optional key takes the default; that case is the next test.
BAD_CASES = [(k, v) for k in KEYS for v in BAD_VALUES if not (v is None and k in ("num_key_value_heads", "head_dim"))]


@pytest.mark.parametrize(("key", "value"), BAD_CASES, ids=[f"{k}={v!r}" for k, v in BAD_CASES])
def test_a_config_dimension_that_is_not_a_positive_integer_is_not_checked(tmp_path, key, value):
    root = _ckpt(tmp_path / "m", cfg={**CFG, key: value})
    check = model_shapes.check_tensor_shapes(root)
    assert check.checked is False and check.passed is False
    assert "positive integer" in check.detail


@pytest.mark.parametrize("key", ["num_key_value_heads", "head_dim"])
def test_an_explicit_null_of_an_optional_dimension_takes_the_default(tmp_path, key):
    root = _ckpt(tmp_path / "m", cfg={**CFG, key: None})
    check = model_shapes.check_tensor_shapes(root)
    assert check.checked and check.passed, check


def test_a_bad_config_dimension_does_not_stop_the_audit(tmp_path):
    root = _ckpt(tmp_path / "m", cfg={**CFG, "num_attention_heads": 0})
    report = model_audit.audit_model(root)
    row = next(c for c in report.to_dict()["checks"] if c["name"] == "tensor_shapes")
    assert row["checked"] is False


def test_the_unchanged_checkpoint_still_passes_with_every_key_valid(tmp_path):
    check = model_shapes.check_tensor_shapes(_ckpt(tmp_path / "m"))
    assert check.checked and check.passed, check


def _rewrite_norm_entry(root: Path, name: str, **changes) -> None:
    path = root / "model.safetensors"
    raw = path.read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + length])
    header[name] = {**header[name], **changes}
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + raw[8 + length :])


def _norm_offsets(root: Path, name: str) -> list[int]:
    raw = (root / "model.safetensors").read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    return json.loads(raw[8 : 8 + length])[name]["data_offsets"]


def test_norm_offsets_wider_than_the_shape_are_reported_and_not_read(tmp_path, monkeypatch):
    root = _ckpt(tmp_path / "m")
    start, _end = _norm_offsets(root, "model.norm.weight")
    # the offsets now cover 1,200 bytes (300 values, inside the file) for a norm of 8 values
    _rewrite_norm_entry(root, "model.norm.weight", data_offsets=[start, start + 1200])
    reads: list[int] = []
    real_open = Path.open

    def counting_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        if self.suffix != ".safetensors":
            return handle
        real_read = handle.read

        def read(size=-1):
            data = real_read(size)
            reads.append(len(data))
            return data

        handle.read = read
        return handle

    (header_len,) = struct.unpack("<Q", (root / "model.safetensors").read_bytes()[:8])
    span = 1200
    assert 8 + header_len + start + span <= (root / "model.safetensors").stat().st_size  # inside the file
    monkeypatch.setattr(Path, "open", counting_open)
    check = model_shapes.check_norm_gains(root)
    monkeypatch.undo()
    assert not check.passed and check.checked
    assert "model.norm.weight: data offsets do not fit shape [8] or the file, not read" in check.evidence
    assert span > max(header_len, 32)  # the widened span is larger than any read the check may make
    assert reads and all(r <= max(header_len, 32) for r in reads), reads


def test_norm_offsets_past_the_end_of_the_file_are_reported(tmp_path):
    root = _ckpt(tmp_path / "m")
    size = (root / "model.safetensors").stat().st_size
    _rewrite_norm_entry(root, "model.norm.weight", data_offsets=[size, size + 32])
    check = model_shapes.check_norm_gains(root)
    assert "model.norm.weight: data offsets do not fit shape [8] or the file, not read" in check.evidence


def test_a_norm_of_an_unsupported_dtype_is_reported_and_the_others_are_still_scanned(tmp_path):
    root = _ckpt(tmp_path / "m")
    start, _end = _norm_offsets(root, "model.norm.weight")
    _rewrite_norm_entry(root, "model.norm.weight", dtype="I8", data_offsets=[start, start + 8])
    check = model_shapes.check_norm_gains(root)
    assert "model.norm.weight: dtype I8 not supported, not read" in check.evidence
    assert check.checked and "1 norm tensor(s)" not in check.detail
    assert check.detail == "1 suspicious norm pattern(s)"


def test_clean_norms_still_pass(tmp_path):
    check = model_shapes.check_norm_gains(_ckpt(tmp_path / "m", _tensors()))
    assert check.passed and check.checked, check
