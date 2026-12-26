# Copyright 2026 STARGA, Inc.
"""An answer from Redis is served only when the local key vouches for that value under that cache key."""

from __future__ import annotations

import importlib.machinery
import os
import stat
import sys
import types
from pathlib import Path

import pytest

from mind_mem.recall_cache import RecallCache, cached_recall, reset_singleton

KEY_ENV = "MIND_MEM_RECALL_CACHE_KEY_FILE"


class FakeRedis:
    """The calls that the cache makes, on a dict."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.calls: list[str] = []

    def get(self, key: str) -> str | None:
        self.calls.append("get")
        return self.data.get(key)

    def set(self, key: str, value: str) -> None:
        self.calls.append("set")
        self.data[key] = value

    def setex(self, key: str, ttl: int, value: str) -> None:
        self.set(key, value)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeRedis:
    fake = FakeRedis()
    module = types.ModuleType("redis")
    module.__spec__ = importlib.machinery.ModuleSpec("redis", None)
    module.from_url = lambda *args, **kwargs: fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "redis", module)
    monkeypatch.setenv(KEY_ENV, str(tmp_path / "state" / "recall-cache.key"))
    reset_singleton()
    yield fake
    reset_singleton()


def _node() -> RecallCache:
    """A cache with an empty first level, as another process has."""
    cache = RecallCache(redis_url="redis://cache.invalid:6379/0")
    assert cache.backend_label == "redis"
    return cache


def test_an_entry_that_nobody_changed_is_a_hit(server: FakeRedis) -> None:
    _node().set("key-a", '{"results":["alpha"]}')
    assert _node().get("key-a") == '{"results":["alpha"]}'


def test_a_changed_entry_is_a_miss_and_stays_out_of_the_first_level(server: FakeRedis) -> None:
    _node().set("key-a", '{"results":["alpha"]}')
    assert "alpha" in server.data["key-a"]
    server.data["key-a"] = server.data["key-a"].replace("alpha", "omega")
    node = _node()
    assert node.get("key-a") is None
    assert node._lru.get("key-a") is None


@pytest.mark.parametrize(
    "stored",
    ['{"results":["omega"]}', "", ":", "0" * 64 + ':{"results":["omega"]}', "é" * 64 + ":x", "\udcff" * 80],
    ids=["no-mac", "empty", "colon", "wrong-mac", "not-ascii", "surrogate"],
)
def test_an_entry_without_a_good_mac_is_a_miss(server: FakeRedis, stored: str) -> None:
    server.data["key-a"] = stored
    node = _node()
    assert node.get("key-a") is None
    assert node._lru.get("key-a") is None


def test_an_entry_of_another_key_is_a_miss(server: FakeRedis) -> None:
    _node().set("key-a", '{"results":["alpha"]}')
    server.data["key-b"] = server.data["key-a"]
    assert _node().get("key-b") is None


def test_an_entry_written_under_another_key_file_is_a_miss(server: FakeRedis, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _node().set("key-a", "value")
    monkeypatch.setenv(KEY_ENV, str(tmp_path / "other.key"))
    assert _node().get("key-a") is None


def test_the_recall_runs_again_when_the_entry_was_changed(server: FakeRedis) -> None:
    runs: list[str] = []

    def recall(query: str, **kwargs: object) -> str:
        runs.append(query)
        return '{"results":["alpha"]}'

    config = {"cache": {"redis_url": "redis://cache.invalid:6379/0"}}
    cached_recall(recall, "q", config=config)
    [key] = server.data
    server.data[key] = server.data[key].replace("alpha", "omega")
    reset_singleton()
    assert cached_recall(recall, "q", config=config) == '{"results":["alpha"]}'
    assert runs == ["q", "q"]


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_the_key_file_is_made_for_its_owner_only(server: FakeRedis, monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path(os.environ[KEY_ENV])
    old = os.umask(0)
    try:
        _node().set("key-a", "value")
    finally:
        os.umask(old)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert len(path.read_bytes()) >= 32
    assert list(path.parent.iterdir()) == [path]


def test_the_default_key_file_is_in_the_home_folder(server: FakeRedis, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(KEY_ENV)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    _node().set("key-a", "value")
    assert (tmp_path / "home" / ".mind-mem" / "recall-cache.key").is_file()


@pytest.mark.skipif(os.name != "posix", reason="file modes")
@pytest.mark.parametrize("fault", ["others-can-read", "short", "link", "folder"])
def test_a_key_file_that_cannot_be_used_turns_the_second_level_off(server: FakeRedis, tmp_path: Path, fault: str) -> None:
    path = Path(os.environ[KEY_ENV])
    path.parent.mkdir()
    if fault == "others-can-read":
        path.write_bytes(b"k" * 32)
        path.chmod(0o644)
    elif fault == "short":
        path.write_bytes(b"k" * 8)
        path.chmod(0o600)
    elif fault == "link":
        (tmp_path / "target").write_bytes(b"k" * 32)
        (tmp_path / "target").chmod(0o600)
        path.symlink_to(tmp_path / "target")
    else:
        path.mkdir()
    node = _node()
    node.set("key-a", "value")
    assert node.get("key-a") == "value"  # the first level still works
    assert _node().get("key-a") is None
    assert server.calls == []
