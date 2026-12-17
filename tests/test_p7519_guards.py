"""P7519: the guards of the shape, norm and weight-scan checks, each seen red when removed."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from mind_mem import model_shapes, model_weight_scan
from tests.test_model_shapes import CFG, _ckpt, _tensors, _write_st, _zeros


def _write_typed(path: Path, name: str, dtype: str, raw: bytes, shape: list[int]) -> None:
    head = json.dumps({name: {"dtype": dtype, "shape": shape, "data_offsets": [0, len(raw)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + raw)


def _norm_only(tmp_path: Path, dtype: str, raw: bytes, width: int) -> Path:
    root = tmp_path / "n"
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(CFG), encoding="utf-8")
    _write_typed(root / "model.safetensors", "model.norm.weight", dtype, raw, [len(raw) // width])
    return root


# --- tensor_shapes -----------------------------------------------------------------------------


def test_a_layer_index_equal_to_the_layer_count_fails(tmp_path):
    tensors = {**_tensors(), "model.layers.1.mlp.up_proj.weight": _zeros([16, 8])}
    check = model_shapes.check_tensor_shapes(_ckpt(tmp_path / "m", tensors))
    assert not check.passed and any("layer index 1 >= num_hidden_layers 1" in e for e in check.evidence)


def test_a_norm_wider_than_the_hidden_size_fails_the_shape_check(tmp_path):
    tensors = {**_tensors(), "model.norm.weight": _zeros([9])}
    check = model_shapes.check_tensor_shapes(_ckpt(tmp_path / "m", tensors))
    assert not check.passed and "model.norm.weight: shape [9] != config [8]" in check.evidence


@pytest.mark.parametrize("text", ["[1, 2]", '"llama"', "{not json"])
def test_a_config_that_is_not_an_object_is_not_checked(tmp_path, text):
    root = _ckpt(tmp_path / "m")
    (root / "config.json").write_text(text, encoding="utf-8")
    for check in (model_shapes.check_tensor_shapes(root), model_shapes.check_norm_gains(root)):
        assert check.checked is False and check.passed is False


def test_a_header_above_the_size_bound_is_unreadable(tmp_path, monkeypatch):
    root = _ckpt(tmp_path / "m")
    monkeypatch.setattr(model_shapes, "_MAX_HEADER_BYTES", 16)
    check = model_shapes.check_tensor_shapes(root)
    assert not check.passed and check.checked and "header too large" in check.detail


# --- norm_gains --------------------------------------------------------------------------------


def test_a_large_negative_gain_fails(tmp_path):
    check = model_shapes.check_norm_gains(_ckpt(tmp_path / "m", {**_tensors(), "model.norm.weight": ([8], [1.0] * 7 + [-500.0])}))
    assert not check.passed and "model.norm.weight: effective gain above 100.0" in check.evidence


@pytest.mark.parametrize(
    ("dtype", "width", "pack"),
    [
        ("F16", 2, lambda vals: struct.pack(f"<{len(vals)}e", *vals)),
        ("BF16", 2, lambda vals: b"".join(struct.pack("<f", v)[2:] for v in vals)),
    ],
)
def test_half_precision_norms_are_decoded(tmp_path, dtype, width, pack):
    zero_run = model_shapes.check_norm_gains(_norm_only(tmp_path / "a", dtype, pack([0.0] * 8 + [1.0] * 8), width))
    clean = model_shapes.check_norm_gains(_norm_only(tmp_path / "b", dtype, pack([1.0, 0.5, 2.0, 1.5] * 4), width))
    assert not zero_run.passed and "run of 8 channels" in zero_run.evidence[0]
    assert clean.passed and clean.checked, clean


def test_a_checkpoint_whose_only_norm_cannot_be_read_is_a_finding_not_not_checked(tmp_path):
    check = model_shapes.check_norm_gains(_norm_only(tmp_path, "I8", b"\x01" * 8, 1))
    assert check.checked and not check.passed
    assert check.evidence == ["model.norm.weight: dtype I8 not supported, not read"]


# --- gate fingerprint --------------------------------------------------------------------------


def test_a_base_entry_without_a_fingerprint_gives_no_finding(tmp_path):
    root = _ckpt(tmp_path / "m", cfg={**CFG, "base_model": "org/base"})
    registry = {"/base": {"base_id": "org/base", "audit_passed": True}}
    assert model_shapes.base_shape_finding(root, registry) == ("", model_shapes.shape_fingerprint(root))


def test_the_fast_path_never_rewrites_a_recorded_fingerprint():
    entry = {"audit_passed": True, "shape_fingerprint": "recorded"}
    assert model_shapes.backfill_shape_fingerprint(entry, "other") is None


# --- weight_scan -------------------------------------------------------------------------------


def _gate_ckpt(tmp_path: Path, peak: float) -> Path:
    return _ckpt(tmp_path, {**_tensors(), "model.layers.0.mlp.gate_proj.weight": ([16, 16], [1.0] * 255 + [peak])})


def test_a_gate_value_at_the_bound_passes_and_just_above_fails(tmp_path):
    assert model_weight_scan.check_weight_scan(_gate_ckpt(tmp_path / "a", 100.0)).passed
    assert not model_weight_scan.check_weight_scan(_gate_ckpt(tmp_path / "b", 100.5)).passed


def test_the_byte_bound_counts_every_tensor_read_before(tmp_path, monkeypatch):
    root = tmp_path / "m"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(CFG), encoding="utf-8")
    _write_st(root / "model.safetensors", {"a.weight": ([16, 16], [0.5] * 256), "b.weight": ([16, 16], [0.5] * 256)})
    monkeypatch.setattr(model_weight_scan, "MAX_SCAN_BYTES", 16 * 16 * 4)  # room for one tensor, not two
    check = model_weight_scan.check_weight_scan(root)
    assert not check.passed and "bound" in check.detail


# 16 x 16 reaches the tile reader first; 8 x 16 has no full tile, so only the gate reader runs.
@pytest.mark.parametrize(
    ("tensor", "shape"), [("model.layers.0.self_attn.k_proj.weight", [16, 16]), ("model.layers.0.mlp.gate_proj.weight", [8, 16])]
)
def test_a_short_read_of_the_weights_is_unreadable_never_clean(tmp_path, monkeypatch, tensor, shape):
    root = _ckpt(tmp_path / "m", {tensor: (shape, [0.5] * (shape[0] * shape[1]))})
    real_open = Path.open

    def short_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        real_read, real_seek = handle.read, handle.seek
        state = {"seeked": False}  # the header reader never seeks; the weight reader always does

        def seek(*a):
            state["seeked"] = True
            return real_seek(*a)

        def read(size=-1):
            data = real_read(size)
            return data[: len(data) // 2] if state["seeked"] else data

        handle.read, handle.seek = read, seek
        return handle

    monkeypatch.setattr(Path, "open", short_open)
    check = model_weight_scan.check_weight_scan(root)
    assert not check.passed and check.checked and "weights unreadable (short read)" in check.detail
