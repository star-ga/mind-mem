# Copyright 2026 STARGA, Inc.
"""A ``mind-mem.json`` that is there and cannot be used is no answer of "off" for a control that screens a text.

The file cut in half (it no longer parses), mode 000 (it cannot be read) and a folder in its place each raise in
the four resolvers of the redaction and provenance policies, so each door that screens a text refuses with
``compliance_config_invalid`` (the doors with a reason or a proposal have their own cells beside the malformed
policy cells). No file at all is the default of off, and a file that parses keeps its rules. The other doors of
this file are the export bundle, the enrichment of a recall result by a model, and ``mm compliance screen``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _broken_config import BROKEN, break_config, mend_config

from mind_mem.compliance.provenance_policy import POLICY_OFF, ProvenanceConfigError, resolve_policy, resolve_required_fields
from mind_mem.compliance.redaction import MODE_OFF, RedactionConfigError, redaction_chain_for_workspace, resolve_mode

GITHUB = "ghp_" + "configbroken" + "0" * 26
RESOLVERS = {
    "resolve_mode": (resolve_mode, RedactionConfigError),
    "redaction_chain_for_workspace": (redaction_chain_for_workspace, RedactionConfigError),
    "resolve_policy": (resolve_policy, ProvenanceConfigError),
    "resolve_required_fields": (resolve_required_fields, ProvenanceConfigError),
}
STRICT = {"v4": {"redaction": {"enabled": True, "mode": "reject"}, "provenance": {"enabled": True, "policy": "required"}}}


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A folder with a strict ``mind-mem.json``; no ambient configuration answers for it."""
    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "ws"
    folder.mkdir()
    (folder / "mind-mem.json").write_text(json.dumps(STRICT, indent=1), encoding="utf-8")
    broken: list[Path] = []
    yield folder, broken
    for path in broken:
        mend_config(path)


@pytest.mark.parametrize("how", BROKEN)
@pytest.mark.parametrize("resolver", RESOLVERS)
def test_each_resolver_raises_on_a_file_that_cannot_be_used(ws, resolver: str, how: str) -> None:
    folder, broken = ws
    broken.append(break_config(folder, how))
    fn, error = RESOLVERS[resolver]
    with pytest.raises(error, match=r"mind-mem\.json cannot be used \(\w+\): the \w+ policy cannot be read") as raised:
        fn(str(folder))
    assert "reject" not in str(raised.value) and "required" not in str(raised.value), "the message quotes the file"


def test_no_file_at_all_is_the_default_of_off(ws) -> None:
    folder, _ = ws
    (folder / "mind-mem.json").unlink()
    assert (resolve_mode(str(folder)), resolve_policy(str(folder))) == (MODE_OFF, POLICY_OFF)


NO_OBJECT = {
    "a list at the top": ("[]", "its top level is no object"),
    "v4 a number": ('{"v4": 5}', "v4 is no object"),
    "v4 a list": ('{"v4": []}', "v4 is no object"),
    "a bare true": ('{"v4": {"redaction": true, "provenance": true}}', "is no object"),
    "a bare word": ('{"v4": {"redaction": "reject", "provenance": "required"}}', "is no object"),
    "a zero": ('{"v4": {"redaction": 0, "provenance": 0}}', "is no object"),
}


@pytest.mark.parametrize("case", NO_OBJECT)
@pytest.mark.parametrize("resolver", RESOLVERS)
def test_a_section_that_is_there_and_no_object_refuses(ws, resolver: str, case: str) -> None:
    folder, _ = ws
    text, why = NO_OBJECT[case]
    (folder / "mind-mem.json").write_text(text, encoding="utf-8")
    fn, error = RESOLVERS[resolver]
    with pytest.raises(error, match=why):
        fn(str(folder))


@pytest.mark.parametrize("text", ["{}", '{"v4": null}', '{"v4": false}', '{"v4": {"redaction": false, "provenance": null}}'])
def test_control_false_and_null_say_off(ws, tmp_path, monkeypatch, text: str) -> None:
    """They say it, and the workspace file answers: a broken active configuration is not read for a named section."""
    folder, _ = ws
    (folder / "mind-mem.json").write_text(text, encoding="utf-8")
    assert (resolve_mode(str(folder)), resolve_policy(str(folder))) == (MODE_OFF, POLICY_OFF)


@pytest.mark.parametrize("how", BROKEN)
def test_an_active_configuration_that_cannot_be_used_refuses_when_the_workspace_has_none(ws, tmp_path, monkeypatch, how) -> None:
    folder, broken = ws
    (folder / "mind-mem.json").unlink()
    active = tmp_path / "active"
    active.mkdir()
    (active / "mind-mem.json").write_text(json.dumps(STRICT), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_CONFIG", str(active / "mind-mem.json"))
    broken.append(break_config(active, how))
    with pytest.raises(RedactionConfigError, match="cannot be used"):
        resolve_mode(str(folder))


def test_the_workspace_file_answers_first_and_a_broken_active_one_is_not_read(ws, tmp_path, monkeypatch) -> None:
    folder, broken = ws
    active = tmp_path / "active"
    active.mkdir()
    (active / "mind-mem.json").write_text("{", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_CONFIG", str(active / "mind-mem.json"))
    assert resolve_mode(str(folder)) == "reject"


@pytest.mark.parametrize("how", BROKEN)
def test_the_export_bundle_refuses(ws, how) -> None:
    from mind_mem.compliance.export import build_bundle

    folder, broken = ws
    broken.append(break_config(folder, how))
    with pytest.raises(RedactionConfigError, match="cannot be used"):
        build_bundle(str(folder), require_flag=False)


@pytest.mark.parametrize("how", BROKEN)
def test_the_enrichment_of_a_result_refuses_before_the_text_leaves(ws, monkeypatch, how) -> None:
    from mind_mem import llm_extractor

    folder, broken = ws
    sent: list[str] = []
    monkeypatch.setattr(llm_extractor, "is_available", lambda *a, **k: True)
    monkeypatch.setattr(llm_extractor, "extract_entities", lambda text, **k: sent.append(text) or [])
    monkeypatch.setattr(llm_extractor, "extract_facts", lambda text, **k: sent.append(text) or [])
    broken.append(break_config(folder, how))
    with pytest.raises(RedactionConfigError, match="cannot be used"):
        llm_extractor.enrich_block({"excerpt": f"the token is {GITHUB}"}, enabled=True, workspace=str(folder))
    assert sent == [], "the text reached the model unscreened"


@pytest.mark.parametrize("how", BROKEN)
def test_mm_compliance_screen_refuses_and_names_the_file(ws, monkeypatch, capsys, how) -> None:
    from mind_mem.mm_cli import _COMPLIANCE_BAD_REQUEST, main

    folder, broken = ws
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(folder))
    broken.append(break_config(folder, how))
    code = main(["compliance", "screen", "--text", f"the token is {GITHUB}", "--actor-id", "a"])
    captured = capsys.readouterr()
    assert code == _COMPLIANCE_BAD_REQUEST and "mind-mem.json cannot be used" in captured.err, captured
    assert GITHUB not in captured.out + captured.err


@pytest.mark.parametrize("blocks", [1, 10])
def test_an_enrichment_resolves_the_policy_once_and_reads_the_file_a_fixed_number_of_times(ws, monkeypatch, blocks) -> None:
    """The opens of ``mind-mem.json`` do not grow with the blocks, the daily cap's included; each model call is still recorded."""
    import os
    import sys
    import traceback

    from mind_mem import llm_extractor
    from mind_mem.compliance import redaction

    folder, _ = ws
    (folder / "mind-mem.json").write_text(
        json.dumps({"extraction": {"enabled": True, "enrich_on_recall": True, "backend": "ollama"}}), encoding="utf-8"
    )
    monkeypatch.setattr(llm_extractor, "is_available", lambda *a, **k: True)
    monkeypatch.setattr(llm_extractor, "_ollama_call", lambda prompt, model, base_url=None: llm_extractor._ModelResponse("[]", None, None))
    resolved: list[str] = []
    real = redaction.resolve_mode
    monkeypatch.setattr(redaction, "resolve_mode", lambda w: resolved.append(w) or real(w))
    path, opens = str(folder / "mind-mem.json"), []

    def hook(event: str, args: tuple) -> None:
        if event == "open" and isinstance(args[0], str) and args[0] == path:
            opens.append(any("usage_meter" in frame.filename for frame in traceback.extract_stack()))

    sys.addaudithook(hook)
    results = [{"_id": f"D-{i}", "excerpt": f"block {i} says the plan moved"} for i in range(blocks)]
    try:
        llm_extractor.enrich_results(results, workspace=str(folder))
    finally:
        path = os.devnull  # an audit hook stays for the life of the process: it counts nothing more
    assert (len(resolved), opens.count(False), opens.count(True)) == (1, 3, 1), (resolved, opens)  # the cap is read once
    from mind_mem import usage_meter

    assert usage_meter.report(str(folder)).today_calls == 2 * blocks  # entities and facts for each block, each one recorded


def test_the_daily_cap_still_stops_an_enrichment_in_the_middle(ws, monkeypatch) -> None:
    """The cap is read once for the batch, and the ledger at each call: the call that reaches the cap is the last one made."""
    from mind_mem import llm_extractor, usage_meter
    from mind_mem.error_codes import DailyTokenCapExceeded

    folder, _ = ws
    config = {"extraction": {"enabled": True, "enrich_on_recall": True, "backend": "ollama"}, "usage": {"daily_token_cap": 25}}
    (folder / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(llm_extractor, "is_available", lambda *a, **k: True)
    monkeypatch.setattr(
        llm_extractor, "_ollama_call", lambda prompt, model, base_url=None: calls.append(prompt) or llm_extractor._ModelResponse("[]", 5, 5)
    )
    results = [{"_id": f"D-{i}", "excerpt": f"block {i} says the plan moved"} for i in range(10)]
    with pytest.raises(DailyTokenCapExceeded):
        llm_extractor.enrich_results(results, workspace=str(folder))
    assert (len(calls), usage_meter.report(str(folder)).today_calls) == (3, 3)  # 10 tokens a call: the third reaches 30 >= 25


def test_the_next_enrichment_reads_the_cap_again(ws, monkeypatch) -> None:
    """The cap read for one batch ends with it: a cap written between two recalls holds for the next one."""
    from mind_mem import llm_extractor
    from mind_mem.error_codes import DailyTokenCapExceeded

    folder, _ = ws
    config: dict = {"extraction": {"enabled": True, "enrich_on_recall": True, "backend": "ollama"}}
    (folder / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(llm_extractor, "is_available", lambda *a, **k: True)
    monkeypatch.setattr(llm_extractor, "_ollama_call", lambda prompt, model, base_url=None: llm_extractor._ModelResponse("[]", 5, 5))
    llm_extractor.enrich_results([{"_id": "D-1", "excerpt": "the plan moved"}], workspace=str(folder))  # 20 tokens, no cap
    (folder / "mind-mem.json").write_text(json.dumps({**config, "usage": {"daily_token_cap": 15}}), encoding="utf-8")
    with pytest.raises(DailyTokenCapExceeded):
        llm_extractor.enrich_results([{"_id": "D-2", "excerpt": "the plan moved again"}], workspace=str(folder))
    from mind_mem import usage_meter

    assert usage_meter.load_daily_cap(str(folder)) == 15  # outside a batch, each call reads the file
    (folder / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    assert usage_meter.load_daily_cap(str(folder)) is None
