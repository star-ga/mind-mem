"""P7519 follow-up: registry compatibility, not-checked summary, report/enforce switch, opt-in weight scan."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import pytest

from mind_mem import mm_cli, model_audit, model_gate, model_shapes, model_weight_scan
from mind_mem.audit_pinned import _summarise_audit as pinned_summary
from mind_mem.model_audit import AuditReport, CheckResult, audit_model, format_report_text
from mind_mem.model_gate import gate_check
from tests.test_model_shapes import CFG, _ckpt, _tensors, _write_st

# Golden pinned from integration head 1489eabb (before this lane), checkpoint = test_model_shapes._ckpt defaults.
GOLDEN_BASE_SHA = "1489eabb"
GOLDEN_REPORT_SHA = "5de1a279df4f4a772050693b29449dfa639f748ebe3b10b9f9a0fbba94a040f9"
GOLDEN_TEXT_SHA = "e71051703614c6f1cf3184db7a9a6ae18970d1a3afd655ff01b239bf6fc0eeda"


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(tmp_path / "reg.json"))
    monkeypatch.delenv(model_shapes.SHAPE_MODE_ENV, raising=False)
    return tmp_path / "reg.json"


def _load(reg: Path) -> dict:
    return json.loads(reg.read_text(encoding="utf-8"))


def _write_base_code_entry(reg: Path, root: Path) -> dict:
    """An entry as the code before P7519 wrote it: no shape_fingerprint, no base_id."""
    entry = {
        "audited_at": "2026-01-01T00:00:00Z",
        "manifest_sha256": model_gate._compute_manifest_sha256(root.resolve()),
        "audit_passed": True,
        "audit_report_summary": {"checks_failed": [], "file_count": 2, "total_bytes": 1},
        "trust_without_audit": False,
    }
    reg.write_text(json.dumps({str(root.resolve()): entry}), encoding="utf-8")
    return entry


# --- item 3 compatibility ---------------------------------------------------------------------


def test_base_code_registry_gives_the_base_decision_and_gains_the_keys_on_the_next_pass(tmp_path, registry):
    root = _ckpt(tmp_path / "m")
    entry = _write_base_code_entry(registry, root)
    first = gate_check(root)
    # Decision pinned from a run of the same scenario on base 4fd4c7f0: trusted_fresh.
    assert (first.passed, first.reason) == (True, "trusted_fresh")
    assert _load(registry)[str(root.resolve())] == {**entry, "shape_fingerprint": model_shapes.shape_fingerprint(root)}
    (root / "config.json").write_text(json.dumps({**CFG, "tie_word_embeddings": False}), encoding="utf-8")
    second = gate_check(root)
    assert (second.passed, second.reason) == (True, "drift_re_audited")
    gained = _load(registry)[str(root.resolve())]
    assert gained["shape_fingerprint"] == model_shapes.shape_fingerprint(root)
    assert "base_id" not in gained


def test_base_code_entry_gains_the_fingerprint_on_the_next_pass_with_the_files_unchanged(tmp_path, registry):
    root = _ckpt(tmp_path / "m")
    entry = _write_base_code_entry(registry, root)
    first = gate_check(root)
    assert (first.passed, first.reason) == (True, "trusted_fresh")
    gained = _load(registry)[str(root.resolve())]
    assert gained == {**entry, "shape_fingerprint": model_shapes.shape_fingerprint(root)}
    again = gate_check(root)
    assert (again.passed, again.reason) == (True, "trusted_fresh")
    assert _load(registry)[str(root.resolve())] == gained


def test_fast_path_writes_nothing_when_the_entry_already_has_the_fingerprint(tmp_path, registry):
    root = _ckpt(tmp_path / "m")
    gate_check(root)
    before = registry.read_bytes()
    assert gate_check(root).reason == "trusted_fresh"
    assert registry.read_bytes() == before


def test_fast_path_adds_no_empty_fingerprint_for_a_checkpoint_without_tensors(tmp_path, registry):
    root = _ckpt(tmp_path / "m")
    _write_base_code_entry(registry, root)
    assert model_shapes.backfill_shape_fingerprint(_load(registry)[str(root.resolve())], "") is None


def test_base_code_entry_gains_base_id_when_the_operator_registers_it(tmp_path, registry):
    root = _ckpt(tmp_path / "m")
    _write_base_code_entry(registry, root)
    decision = gate_check(root, base_id="acme/base")
    assert (decision.passed, decision.reason) == (True, "audited_now")
    gained = _load(registry)[str(root.resolve())]
    assert gained["base_id"] == "acme/base" and gained["shape_fingerprint"]


def test_finetune_of_a_base_registered_by_base_code_gives_no_shape_finding(tmp_path, registry):
    base = _ckpt(tmp_path / "base")
    _write_base_code_entry(registry, base)
    wide = _ckpt(tmp_path / "wide", _tensors(hidden=9), cfg={**CFG, "hidden_size": 9, "base_model": "acme/base"})
    assert model_shapes.base_shape_finding(wide, _load(registry)) == ("", model_shapes.shape_fingerprint(wide))
    assert gate_check(wide).reason != "shape_fingerprint_mismatch"


def _unknown_architecture(root: Path) -> Path:  # the gate summary must not count "not checked" as failed
    return _ckpt(root, cfg={**CFG, "model_type": "bert"})


def test_gate_summary_does_not_count_not_checked_as_failed(tmp_path):
    report = audit_model(_unknown_architecture(tmp_path / "m"))
    shapes = next(c for c in report.checks if c.name == "tensor_shapes")
    assert not shapes.passed and not shapes.checked
    assert model_gate._summarise_audit(report)["checks_failed"] == []
    assert pinned_summary(report)["checks_failed"] == []


def test_gate_summary_still_counts_a_checked_failure(tmp_path):
    report = audit_model(_ckpt(tmp_path / "m", _tensors(hidden=9)))
    assert model_gate._summarise_audit(report)["checks_failed"] == ["tensor_shapes"]


def test_gate_check_records_no_failed_check_for_an_unchecked_architecture(tmp_path, registry):
    root = _unknown_architecture(tmp_path / "m")
    assert gate_check(root).audit_summary["checks_failed"] == []


# --- item 6: report or enforce -----------------------------------------------------------------


def test_default_mode_reports_a_shape_failure_without_failing(tmp_path, registry):
    root = _ckpt(tmp_path / "m", _tensors(hidden=9))
    assert model_shapes.shape_check_mode() == "report"
    assert audit_model(root).passed
    assert gate_check(root).passed


@pytest.mark.parametrize("value", ["enforce", "ENFORCE", "enforced", "garbage"])
def test_enforce_mode_fails_a_shape_failure_in_audit_and_gate(tmp_path, registry, monkeypatch, value):
    root = _ckpt(tmp_path / "m", _tensors(hidden=9))
    monkeypatch.setenv(model_shapes.SHAPE_MODE_ENV, value)
    assert not audit_model(root).passed
    decision = gate_check(root)
    assert not decision.passed and decision.reason == "audit_failed"
    assert decision.audit_summary["checks_failed"] == ["tensor_shapes"]


@pytest.mark.parametrize("value", ["", "report", " Report "])
def test_report_values_keep_the_default(tmp_path, registry, monkeypatch, value):
    monkeypatch.setenv(model_shapes.SHAPE_MODE_ENV, value)
    assert audit_model(_ckpt(tmp_path / "m", _tensors(hidden=9))).passed


def test_enforce_mode_never_fails_on_not_checked(tmp_path, registry, monkeypatch):
    monkeypatch.setenv(model_shapes.SHAPE_MODE_ENV, "enforce")
    assert audit_model(_unknown_architecture(tmp_path / "m")).passed


def test_enforce_mode_passes_the_clean_checkpoint(tmp_path, registry, monkeypatch):
    monkeypatch.setenv(model_shapes.SHAPE_MODE_ENV, "enforce")
    assert audit_model(_ckpt(tmp_path / "m")).passed


def test_enforce_mode_still_fails_the_other_checks_alone(registry, monkeypatch):
    monkeypatch.setenv(model_shapes.SHAPE_MODE_ENV, "enforce")
    assert not AuditReport("x", checks=[CheckResult("provenance", False, "d")]).passed
    assert AuditReport("x", checks=[CheckResult("provenance", True, "d")]).passed


# --- moved names stay importable ----------------------------------------------------------------


def test_moved_names_are_still_importable_from_their_old_modules():
    assert model_audit.REPORT_ONLY_CHECKS is model_shapes.REPORT_ONLY_CHECKS
    assert model_audit._check_to_dict is model_shapes.check_to_dict
    assert mm_cli._cmd_audit_model.__module__ == "mind_mem.mm_cli_audit_model"
    assert model_gate.REASON_SHAPE_FINGERPRINT_MISMATCH == "shape_fingerprint_mismatch"


def test_render_check_lines_caps_evidence_at_ten():
    check = CheckResult("x", False, "bad", [f"e{i}" for i in range(12)])
    lines = model_shapes.render_check_lines(check, "PASS", "FAIL")
    assert lines[0].startswith("  [FAIL] x") and len(lines) == 12 and lines[-1].endswith("(2 more)")
    skipped = model_shapes.render_check_lines(CheckResult("y", False, "n", checked=False), "PASS", "FAIL")
    assert skipped == [f"  [NOT CHECKED] {'y':24s} n"]


# --- item 5: weight scan -----------------------------------------------------------------------


def _scan_ckpt(root: Path, **tensors: tuple[list[int], list[float]]) -> Path:
    return _ckpt(root, {**_tensors(), **{k.replace("__", "."): v for k, v in tensors.items()}})


def _filled(shape: list[int], value: float) -> tuple[list[int], list[float]]:
    return shape, [value] * (shape[0] * shape[1])


def test_scan_is_off_by_default_and_the_report_bytes_equal_the_pinned_golden(tmp_path):
    report = audit_model(_ckpt(tmp_path / "m"))
    assert "weight_scan" not in [c.name for c in report.checks]
    body = report.to_dict()
    body.pop("model_path")
    assert hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == GOLDEN_REPORT_SHA, GOLDEN_BASE_SHA
    text = format_report_text(report, color=False).split("\n", 1)[1]
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN_TEXT_SHA


def test_zero_tiles_are_reported(tmp_path):
    root = _scan_ckpt(tmp_path / "m", model__layers__0__self_attn__k_proj__weight=_filled([32, 32], 0.0))
    check = model_weight_scan.check_weight_scan(root)
    assert not check.passed and check.checked
    assert "model.layers.0.self_attn.k_proj.weight: 4 of 4 16x16 tiles are exactly zero, first at row 0 col 0" in check.evidence


def test_dense_weights_pass(tmp_path):
    root = _scan_ckpt(tmp_path / "m", model__layers__0__self_attn__k_proj__weight=_filled([32, 32], 0.5))
    check = model_weight_scan.check_weight_scan(root)
    assert check.passed and check.checked, check


def _with_zero_tiles(size: int, tiles: int) -> tuple[list[int], list[float]]:
    values = [0.5] * (size * size)
    for tile in range(tiles):  # tiles run along the first tile-row
        for row in range(16):
            start = row * size + tile * 16
            values[start : start + 16] = [0.0] * 16
    return [size, size], values


@pytest.mark.parametrize(
    ("size", "tiles", "flagged"),
    [(80, 3, False), (80, 4, True), (336, 4, False), (336, 5, True)],
    ids=["below-count-bound", "at-count-bound", "below-fraction-bound", "above-fraction-bound"],
)
def test_zero_tile_bounds(tmp_path, size, tiles, flagged):
    root = _scan_ckpt(tmp_path / "m", model__layers__0__self_attn__k_proj__weight=_with_zero_tiles(size, tiles))
    assert model_weight_scan.check_weight_scan(root).passed is not flagged


def test_extreme_gate_value_and_nan_are_reported(tmp_path):
    big = _scan_ckpt(tmp_path / "a", model__layers__0__mlp__gate_proj__weight=([16, 16], [1.0] * 255 + [500.0]))
    nan = _scan_ckpt(tmp_path / "b", model__layers__0__mlp__gate_proj__weight=([16, 16], [1.0] * 255 + [float("nan")]))
    for root in (big, nan):
        check = model_weight_scan.check_weight_scan(root)
        assert not check.passed and any("extreme gate value" in e for e in check.evidence), check.evidence
    clean = _scan_ckpt(tmp_path / "c", model__layers__0__mlp__gate_proj__weight=_filled([16, 16], 3.0))
    assert model_weight_scan.check_weight_scan(clean).passed


def test_a_large_value_outside_a_gate_tensor_is_not_a_gate_finding(tmp_path):
    root = _scan_ckpt(tmp_path / "m", model__layers__0__self_attn__k_proj__weight=([16, 16], [1.0] * 255 + [500.0]))
    assert model_weight_scan.check_weight_scan(root).passed


def test_scan_finding_is_report_only_in_both_modes(tmp_path, monkeypatch):
    root = _scan_ckpt(tmp_path / "m", model__layers__0__aux__weight=_filled([32, 32], 0.0))
    for mode in ("report", "enforce"):
        monkeypatch.setenv(model_shapes.SHAPE_MODE_ENV, mode)
        report = audit_model(root, scan_weights=True)
        assert next(c for c in report.checks if c.name == "weight_scan").passed is False
        assert report.passed


def test_no_scannable_tensor_is_not_checked(tmp_path):
    root = tmp_path / "m"
    root.mkdir()
    _write_st(root / "m.safetensors", {"v": ([4], [1.0] * 4)})
    check = model_weight_scan.check_weight_scan(root)
    assert not check.passed and not check.checked


def test_scan_bound_stops_without_a_pass(tmp_path, monkeypatch):
    root = _scan_ckpt(tmp_path / "m")
    monkeypatch.setattr(model_weight_scan, "MAX_SCAN_BYTES", 16)
    check = model_weight_scan.check_weight_scan(root)
    assert not check.passed and not check.checked and "bound" in check.detail


def test_a_shard_that_resolves_outside_the_folder_is_not_read(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    _write_st(outside / "x.safetensors", {"model.layers.0.self_attn.k_proj.weight": _filled([32, 32], 0.0)})
    root = _scan_ckpt(tmp_path / "m")
    os.symlink(outside / "x.safetensors", root / "linked.safetensors")
    check = model_weight_scan.check_weight_scan(root)
    assert any("resolves outside" in e for e in check.evidence)
    assert not any("tiles are exactly zero" in e for e in check.evidence)


def test_offsets_that_do_not_fit_the_shape_are_not_read(tmp_path):
    root = tmp_path / "m"
    root.mkdir()
    header = {"w": {"dtype": "F32", "shape": [32, 32], "data_offsets": [0, 16]}}
    head = json.dumps(header).encode()
    (root / "m.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"\x00" * 16)
    check = model_weight_scan.check_weight_scan(root)
    assert any("do not fit" in e for e in check.evidence)


def _raw_st(path: Path, header: object, blob: bytes = b"") -> None:
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)


def test_a_tensor_past_the_end_of_its_file_does_not_stop_the_scan_of_the_others(tmp_path):
    root = tmp_path / "m"
    root.mkdir()
    zeros = bytes(32 * 32 * 4)
    # "a_overrun" sorts first and runs past the end of the file; "z_zero" is fully present.
    header = {
        "a_overrun": {"dtype": "F32", "shape": [32, 32], "data_offsets": [4096, 8192]},
        "z_zero": {"dtype": "F32", "shape": [32, 32], "data_offsets": [0, 4096]},
    }
    _raw_st(root / "m.safetensors", header, zeros)
    check = model_weight_scan.check_weight_scan(root)
    assert any("a_overrun" in e and "not read" in e for e in check.evidence)
    assert any("z_zero" in e and "tiles are exactly zero" in e for e in check.evidence)
    assert not check.passed and check.checked and "unreadable" not in check.detail


_BAD_HEADERS = {
    "float_dim": {"w": {"dtype": "F32", "shape": [16.0, 16], "data_offsets": [0, 1024]}},
    "bool_dim": {"w": {"dtype": "F32", "shape": [True, 16], "data_offsets": [0, 1024]}},
    "negative_dim": {"w": {"dtype": "F32", "shape": [-16, 16], "data_offsets": [0, 1024]}},
    "shape_not_list": {"w": {"dtype": "F32", "shape": "16x16", "data_offsets": [0, 1024]}},
    "header_is_list": [],
    "info_is_string": {"w": "F32"},
    "dtype_missing": {"w": {"shape": [16, 16], "data_offsets": [0, 1024]}},
    "dtype_not_string": {"w": {"dtype": 3, "shape": [16, 16], "data_offsets": [0, 1024]}},
    "offsets_float": {"w": {"dtype": "F32", "shape": [16, 16], "data_offsets": [0.0, 1024]}},
    "offsets_short": {"w": {"dtype": "F32", "shape": [16, 16], "data_offsets": [0]}},
    "offsets_reversed": {"w": {"dtype": "F32", "shape": [16, 16], "data_offsets": [1024, 0]}},
    "offsets_missing": {"w": {"dtype": "F32", "shape": [16, 16]}},
}


@pytest.mark.parametrize("case", sorted(_BAD_HEADERS))
def test_a_malformed_header_gives_a_weight_scan_result_not_an_exception(tmp_path, case):
    root = tmp_path / "m"
    root.mkdir()
    _raw_st(root / "m.safetensors", _BAD_HEADERS[case], bytes(1024))
    check = model_weight_scan.check_weight_scan(root)
    assert check.name == "weight_scan" and not check.passed and "header unreadable" in check.detail


@pytest.mark.parametrize("case", ["float_dim", "header_is_list", "info_is_string"])
def test_audit_model_with_scan_survives_a_malformed_header_through_the_cli(tmp_path, capsys, case):
    root = tmp_path / "m"
    root.mkdir()
    _raw_st(root / "m.safetensors", _BAD_HEADERS[case], bytes(1024))
    mm_cli.main(["audit-model", str(root), "--json", "--scan-weights"])
    names = {c["name"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    assert names["weight_scan"]["passed"] is False


@pytest.mark.parametrize("case", ["header_is_list", "info_is_string", "float_dim"])
def test_shape_checks_of_a_llama_checkpoint_report_a_malformed_header(tmp_path, case):
    root = tmp_path / "m"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(CFG), encoding="utf-8")
    _raw_st(root / "m.safetensors", _BAD_HEADERS[case], bytes(1024))
    for check in model_shapes.shape_checks(root):
        assert not check.passed and "unreadable" in check.detail


def test_scan_reads_only_two_dimensional_tensors(tmp_path, monkeypatch):
    from tests.test_model_shapes import _bytes_read

    root = _scan_ckpt(tmp_path / "m")
    two_d_bytes = sum(len(v[1]) * 4 for k, v in _tensors().items() if len(v[0]) == 2)
    header = sum(8 + struct.unpack("<Q", p.read_bytes()[:8])[0] for p in root.glob("*.safetensors"))
    read = _bytes_read(monkeypatch, model_weight_scan.check_weight_scan, root)
    assert header <= read <= header + two_d_bytes


# --- the served door: mm audit-model ---------------------------------------------------------------


def test_mm_audit_model_scan_weights_flag_reaches_the_check(tmp_path, capsys):
    root = _scan_ckpt(tmp_path / "m", model__layers__0__self_attn__k_proj__weight=_filled([32, 32], 0.0))
    assert mm_cli.main(["audit-model", str(root), "--json", "--scan-weights"]) == 0
    names = {c["name"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    assert names["weight_scan"]["passed"] is False


def test_mm_audit_model_without_the_flag_has_no_weight_scan(tmp_path, capsys):
    root = _scan_ckpt(tmp_path / "m", model__layers__0__self_attn__k_proj__weight=_filled([32, 32], 0.0))
    assert mm_cli.main(["audit-model", str(root), "--json"]) == 0
    assert "weight_scan" not in {c["name"] for c in json.loads(capsys.readouterr().out)["checks"]}


def test_mm_audit_model_missing_path_still_exits_2(tmp_path, capsys):
    assert mm_cli.main(["audit-model", str(tmp_path / "nope")]) == 2
