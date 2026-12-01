"""P7519: tensor shapes must match the declared config."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from mind_mem.model_audit import audit_model
from mind_mem.model_gate import gate_check
from mind_mem.model_shapes import check_norm_gains, check_tensor_shapes, shape_fingerprint

CFG = {
    "model_type": "llama", "hidden_size": 8, "intermediate_size": 16, "vocab_size": 10,
    "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
}


def _write_st(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header, blob = {}, b""
    for name, (shape, values) in tensors.items():
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)


def _zeros(shape: list[int]) -> tuple[list[int], list[float]]:
    count = 1
    for dim in shape:
        count *= dim
    return shape, [1.0] * count


def _tensors(hidden: int = 8) -> dict:
    p = "model.layers.0."
    return {
        "model.embed_tokens.weight": _zeros([10, hidden]),
        "lm_head.weight": _zeros([10, hidden]),
        "model.norm.weight": _zeros([hidden]),
        p + "input_layernorm.weight": _zeros([hidden]),
        p + "self_attn.q_proj.weight": _zeros([8, hidden]),
        p + "self_attn.o_proj.weight": _zeros([hidden, 8]),
        p + "mlp.down_proj.weight": _zeros([hidden, 16]),
        p + "mlp.up_proj.weight": _zeros([16, hidden]),
    }


def _ckpt(root: Path, tensors: dict | None = None, cfg: dict | None = None) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(cfg or CFG))
    _write_st(root / "model.safetensors", tensors or _tensors())
    return root


def test_unchanged_checkpoint_passes(tmp_path):
    result = check_tensor_shapes(_ckpt(tmp_path / "m"))
    assert result.passed and result.checked


def test_widened_hidden_dimension_fails(tmp_path):
    result = check_tensor_shapes(_ckpt(tmp_path / "m", _tensors(hidden=9)))
    assert not result.passed
    assert any("embed_tokens" in line for line in result.evidence)


def test_layer_index_beyond_config_fails(tmp_path):
    tensors = _tensors()
    tensors["model.layers.5.mlp.up_proj.weight"] = _zeros([16, 8])
    assert not check_tensor_shapes(_ckpt(tmp_path / "m", tensors)).passed


def test_unknown_architecture_is_not_checked_never_a_pass(tmp_path):
    result = check_tensor_shapes(_ckpt(tmp_path / "m", cfg={**CFG, "model_type": "mamba"}))
    assert result.checked is False


def test_norm_zero_run_flagged(tmp_path):
    tensors = _tensors()
    tensors["model.norm.weight"] = ([8], [0.0] * 8)
    assert not check_norm_gains(_ckpt(tmp_path / "m", tensors)).passed


def test_norm_clean_passes(tmp_path):
    assert check_norm_gains(_ckpt(tmp_path / "m")).passed


def test_failure_is_report_only_in_audit(tmp_path):
    report = audit_model(_ckpt(tmp_path / "m", _tensors(hidden=9)))
    shapes = next(c for c in report.checks if c.name == "tensor_shapes")
    assert not shapes.passed
    assert "tensor_shapes" not in [c.name for c in report.checks if not c.passed and c.name != "tensor_shapes"]
    assert all(c.passed for c in report.checks if c.name not in ("tensor_shapes", "norm_gains", "provenance"))


def test_fingerprint_differs_on_widening(tmp_path):
    base = _ckpt(tmp_path / "a")
    wide = _ckpt(tmp_path / "b", _tensors(hidden=9))
    assert shape_fingerprint(base) != shape_fingerprint(wide)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(tmp_path / "reg.json"))


def _register_base(tmp_path) -> None:
    base = _ckpt(tmp_path / "base")
    decision = gate_check(base, base_id="acme/base")
    assert decision.passed
    entry = json.loads((tmp_path / "reg.json").read_text())[str(base.resolve())]
    assert entry["shape_fingerprint"] == shape_fingerprint(base)


def test_edited_config_widening_fails_base_fingerprint(tmp_path, registry):
    _register_base(tmp_path)
    cfg = {**CFG, "hidden_size": 9, "base_model": "acme/base"}
    wide = _ckpt(tmp_path / "wide", _tensors(hidden=9), cfg=cfg)
    assert check_tensor_shapes(wide).passed  # item 1 fooled by the edited config
    decision = gate_check(wide)
    assert not decision.passed and decision.reason == "shape_fingerprint_mismatch"


def test_unchanged_finetune_passes_base_fingerprint(tmp_path, registry):
    _register_base(tmp_path)
    tune = _ckpt(tmp_path / "tune", cfg={**CFG, "base_model": "acme/base"})
    assert gate_check(tune).reason != "shape_fingerprint_mismatch"


def test_override_records_shape_finding(tmp_path, registry):
    _register_base(tmp_path)
    wide = _ckpt(tmp_path / "wide", _tensors(hidden=9), cfg={**CFG, "hidden_size": 9, "base_model": "acme/base"})
    assert gate_check(wide, trust_without_audit=True).passed
    entry = json.loads((tmp_path / "reg.json").read_text())[str(wide.resolve())]
    assert entry["shape_finding"]
