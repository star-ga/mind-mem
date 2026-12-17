"""P7519: grouped-query heads, an explicit head size, BF16 gains, MoE router names, and the base id of a failed audit."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from mind_mem import model_shapes, model_weight_scan
from mind_mem.model_gate import gate_check
from tests.test_model_shapes import CFG, _ckpt, _tensors, _write_st, _zeros
from tests.test_p7519_guards import _norm_only, _write_typed


def _bf16(value: float) -> bytes:
    """The BF16 encoding of *value*: the high 16 bits of its F32 encoding."""
    return struct.pack("<H", struct.unpack("<I", struct.pack("<f", value))[0] >> 16)


def _attention(q: list[int], kv: list[int], o: list[int]) -> dict:
    p = "model.layers.0.self_attn."
    tensors = {k: v for k, v in _tensors().items() if "self_attn" not in k}
    return {
        **tensors,
        p + "q_proj.weight": _zeros(q),
        p + "k_proj.weight": _zeros(kv),
        p + "v_proj.weight": _zeros(kv),
        p + "o_proj.weight": _zeros(o),
    }


# --- the shape table ---------------------------------------------------------------------------


def test_a_grouped_query_checkpoint_with_its_own_kv_head_count_passes(tmp_path):
    cfg = {**CFG, "num_key_value_heads": 1}  # 2 query heads share 1 KV head of size 4
    result = model_shapes.check_tensor_shapes(_ckpt(tmp_path / "m", _attention([8, 8], [4, 8], [8, 8]), cfg))
    assert result.passed and result.checked, result.evidence


def test_a_grouped_query_checkpoint_with_full_kv_tensors_fails(tmp_path):
    cfg = {**CFG, "num_key_value_heads": 1}
    result = model_shapes.check_tensor_shapes(_ckpt(tmp_path / "m", _attention([8, 8], [8, 8], [8, 8]), cfg))
    assert not result.passed
    assert "model.layers.0.self_attn.k_proj.weight: shape [8, 8] != config [4, 8]" in result.evidence


def test_an_absent_kv_head_count_takes_the_query_head_count(tmp_path):
    cfg = {k: v for k, v in CFG.items() if k != "num_key_value_heads"}
    assert model_shapes.check_tensor_shapes(_ckpt(tmp_path / "m", _attention([8, 8], [8, 8], [8, 8]), cfg)).passed


def test_an_explicit_head_size_sets_the_attention_shapes(tmp_path):
    cfg = {**CFG, "head_dim": 6}  # 2 heads of 6 on a hidden size of 8
    result = model_shapes.check_tensor_shapes(_ckpt(tmp_path / "m", _attention([12, 8], [12, 8], [8, 12]), cfg))
    assert result.passed and result.checked, result.evidence


def test_an_explicit_head_size_refuses_the_hidden_over_heads_shapes(tmp_path):
    cfg = {**CFG, "head_dim": 6}
    result = model_shapes.check_tensor_shapes(_ckpt(tmp_path / "m", _attention([8, 8], [12, 8], [8, 12]), cfg))
    assert "model.layers.0.self_attn.q_proj.weight: shape [8, 8] != config [12, 8]" in result.evidence


# --- BF16 decoding, in the norm check and in the weight scan -----------------------------------


def test_a_bf16_norm_gain_above_the_bound_is_flagged(tmp_path):
    check = model_shapes.check_norm_gains(_norm_only(tmp_path, "BF16", _bf16(1.0) * 7 + _bf16(200.0), 2))
    assert not check.passed and check.checked
    assert check.evidence == ["model.norm.weight: effective gain above 100.0"]


def test_bf16_values_decode_to_their_f32_value():
    raw = _bf16(1.5) + _bf16(-2.0) + _bf16(200.0)
    assert model_shapes._decode(raw, "BF16") == [1.5, -2.0, 200.0]


def test_a_bf16_gate_value_above_the_bound_is_flagged(tmp_path):
    root = _ckpt(tmp_path / "m")
    name = "model.layers.0.mlp.gate_proj.weight"
    _write_typed(root / "gate.safetensors", name, "BF16", _bf16(1.0) * 255 + _bf16(200.0), [16, 16])
    check = model_weight_scan.check_weight_scan(root)
    assert f"{name}: extreme gate value, largest |v| 200.0 above 100.0" in check.evidence


# --- gate and router names ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["model.layers.0.mlp.gate_proj.weight", "model.layers.0.block_sparse_moe.gate.weight", "model.layers.0.mlp.router.weight"]
)
def test_every_gate_and_router_name_is_scanned_for_extreme_values(tmp_path, name):
    root = _ckpt(tmp_path / "m", {**_tensors(), name: ([16, 16], [1.0] * 255 + [500.0])})
    check = model_weight_scan.check_weight_scan(root)
    assert f"{name}: extreme gate value, largest |v| 500.0 above 100.0" in check.evidence


@pytest.mark.parametrize("name", ["model.layers.0.mlp.gate_up.weight", "model.layers.0.mlp.aggregate.weight", "model.layers.0.subrouter.weight"])
def test_a_name_that_only_contains_gate_is_not_a_gate(tmp_path, name):
    assert model_weight_scan.check_weight_scan(_ckpt(tmp_path / "m", {**_tensors(), name: ([16, 16], [500.0] * 256)})).passed


# --- the base id of a failed audit -------------------------------------------------------------


def test_a_failed_audit_never_registers_its_base_id(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(tmp_path / "reg.json"))
    monkeypatch.setenv(model_shapes.SHAPE_MODE_ENV, "enforce")
    root = _ckpt(tmp_path / "wide", _tensors(hidden=9))
    decision = gate_check(root, base_id="acme/base")
    assert not decision.passed
    entry = json.loads((tmp_path / "reg.json").read_text(encoding="utf-8"))[str(root.resolve())]
    assert "base_id" not in entry and entry["shape_fingerprint"]


def test_a_passed_audit_registers_its_base_id(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(tmp_path / "reg.json"))
    monkeypatch.setenv(model_shapes.SHAPE_MODE_ENV, "enforce")
    root = _ckpt(tmp_path / "ok")
    assert gate_check(root, base_id="acme/base").passed
    assert json.loads((tmp_path / "reg.json").read_text(encoding="utf-8"))[str(root.resolve())]["base_id"] == "acme/base"


def test_the_test_writer_keeps_f32(tmp_path):
    """Positive control of the fixture writer used above."""
    _write_st(tmp_path / "x.safetensors", {"w": ([2], [1.0, 2.0])})
    assert model_shapes.collect_tensors(tmp_path)[0][1:3] == ("F32", (2,))
