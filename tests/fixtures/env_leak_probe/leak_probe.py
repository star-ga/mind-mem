"""Probe tests for tests/test_env_leak_guard.py. Not collected by the suite (the name is not test_*)."""

import os


def test_probe_leaks_the_config_path():
    os.environ["MIND_MEM_CONFIG"] = "/nonexistent/probe-value.json"


def test_probe_restores_through_monkeypatch(monkeypatch):
    monkeypatch.setenv("MIND_MEM_CONFIG", "/nonexistent/probe-value.json")
