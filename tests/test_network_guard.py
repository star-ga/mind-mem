"""The default test run fails a test that opens a connection to an address that is not local, and names it.

Each cell runs a small test file in a child pytest with ``tests/_network_guard.py``
loaded, the way the repository's root conftest loads it. No cell reaches the
network: the addresses are refused before any packet is sent.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from _network_guard import _own_names, is_local

TESTS = Path(__file__).resolve().parent


def _inner(tmp_path: Path, body: str) -> tuple[int, str]:
    (tmp_path / "test_inner.py").write_text("import errno, os, socket\nimport pytest\n\n" + body, encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")  # not os.devnull: pytest then works on the /dev folder
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(TESTS), os.environ.get("PYTHONPATH", "")]), "HTTPS_PROXY": "http://127.0.0.1:9"}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"  # the child needs the guard only, not each installed plugin
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "_network_guard",
            "--rootdir",
            str(tmp_path),
            "-c",
            str(tmp_path / "pytest.ini"),
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=100,
    )
    return done.returncode, done.stdout + done.stderr


def test_a_connection_to_an_address_that_is_not_local_fails_the_test_and_names_it(tmp_path: Path) -> None:
    code, out = _inner(tmp_path, "def test_reaches_out():\n    socket.create_connection(('192.0.2.1', 9), timeout=1)\n")
    assert code == 1 and "test_inner.py::test_reaches_out opened a connection to an address that is not local" in out
    assert "192.0.2.1" in out


def test_a_test_that_catches_the_error_still_fails(tmp_path: Path) -> None:
    body = (
        "def test_swallows():\n    try:\n        socket.create_connection(('192.0.2.1', 9), timeout=1)\n    except OSError:\n        pass\n"
    )
    code, out = _inner(tmp_path, body)
    assert code == 1 and "test_swallows" in out


def test_connect_ex_and_sendto_are_refused_too(tmp_path: Path) -> None:
    body = (
        "def test_connect_ex():\n    s = socket.socket()\n"
        "    assert s.connect_ex(('192.0.2.1', 9)) == errno.ENETUNREACH\n    s.close()\n\n\n"
        "def test_sendto():\n    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n    s.sendto(b'x', ('192.0.2.1', 9))\n"
    )
    code, out = _inner(tmp_path, body)
    assert code == 1 and "test_connect_ex opened" in out and "test_sendto opened" in out


def test_a_name_other_than_localhost_is_refused_before_it_is_looked_up(tmp_path: Path) -> None:
    code, out = _inner(tmp_path, "def test_name():\n    socket.socket().connect(('example.invalid', 443))\n")
    assert code == 1 and "example.invalid" in out


def test_a_lookup_of_a_name_that_is_not_local_is_refused(tmp_path: Path) -> None:
    body = "def test_lookup():\n    socket.getaddrinfo('huggingface.co', 443)\n\n\n"
    body += "def test_own_name():\n    socket.getaddrinfo('localhost', 80)\n"
    code, out = _inner(tmp_path, body)
    assert code == 1 and "test_lookup opened" in out and "huggingface.co" in out and "1 failed, 1 passed" in out


def test_a_local_connection_and_a_setup_connection_are_judged(tmp_path: Path) -> None:
    body = (
        "@pytest.fixture\ndef reach():\n    socket.create_connection(('192.0.2.1', 9), timeout=1)\n\n\n"
        "def test_in_setup(reach):\n    pass\n\n\n"
        "def test_local():\n    server = socket.socket()\n    server.bind(('127.0.0.1', 0))\n    server.listen(1)\n"
        "    socket.create_connection(server.getsockname(), timeout=1).close()\n    server.close()\n\n\n"
        "def test_no_proxy_variables():\n    assert 'HTTPS_PROXY' not in os.environ and os.environ['HF_HUB_OFFLINE'] == '1'\n"
    )
    code, out = _inner(tmp_path, body)
    assert "1 failed, 2 passed" in out or "2 passed, 1 error" in out or "1 error" in out, out
    assert "test_in_setup opened a connection to an address that is not local in setup" in out


def test_a_teardown_connection_is_judged(tmp_path: Path) -> None:
    body = "@pytest.fixture\ndef leave():\n    yield\n    socket.create_connection(('192.0.2.1', 9), timeout=1)\n\n\n"
    code, out = _inner(tmp_path, body + "def test_in_teardown(leave):\n    pass\n")
    assert code == 1 and "test_in_teardown opened a connection to an address that is not local in teardown" in out


def test_a_collection_connection_is_judged(tmp_path: Path) -> None:
    at_import = "try:\n    socket.create_connection(('192.0.2.1', 9), timeout=1)\nexcept OSError:\n    pass\n\n\n"
    code, out = _inner(tmp_path, at_import + "def test_nothing():\n    pass\n")
    assert code != 0 and "test_inner.py opened a connection to an address that is not local at collection" in out


def test_sendmsg_and_gethostbyname_ex_are_refused_too(tmp_path: Path) -> None:
    body = "def test_lookup_ex():\n    socket.gethostbyname_ex('example.invalid')\n"
    if hasattr(socket.socket, "sendmsg"):
        body += "\n\ndef test_sendmsg():\n    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        body += "    s.sendmsg([b'x'], [], 0, ('192.0.2.1', 9))\n"
    code, out = _inner(tmp_path, body)
    assert code == 1 and "test_lookup_ex opened" in out and "example.invalid" in out
    assert not hasattr(socket.socket, "sendmsg") or "test_sendmsg opened" in out


@pytest.mark.timeout(300)  # the child imports the model library, which is slow on a small runner
@pytest.mark.parametrize("required", [False, True])
def test_the_embedding_probe_skips_without_its_model_unless_the_job_requires_it(tmp_path: Path, required: bool) -> None:
    root = TESTS.parent
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "MIND_MEM_REQUIRE"))}
    env.update(HF_HOME=str(tmp_path / "empty-cache"), PYTHONPATH=os.pathsep.join([str(root / "src"), str(TESTS), str(root)]))
    if required:
        env["MIND_MEM_REQUIRE_TEST_MODEL"] = "1"
    probe = str(TESTS / "test_embedding_augmentation_probe.py")
    run = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore", probe]
    done = subprocess.run(run, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", check=False)
    out = done.stdout + done.stderr
    if required:
        assert done.returncode == 1 and "the model is required" in out and "skipped" not in out, out[-1500:]
    else:
        assert done.returncode == 0 and "skipped" in out and "failed" not in out, out[-1500:]


@pytest.mark.parametrize(
    ("family", "address", "local"),
    [
        (socket.AF_INET, ("127.0.0.1", 80), True),
        (socket.AF_INET, ("127.8.9.10", 80), True),
        (socket.AF_INET, ("0.0.0.0", 80), True),
        (socket.AF_INET6, ("::1", 80, 0, 0), True),
        (socket.AF_INET6, ("::ffff:127.0.0.1", 80, 0, 0), True),
        (socket.AF_INET, ("localhost", 80), True),
        (socket.AF_INET, ("api.localhost", 80), True),
        (socket.AF_INET, ("10.0.0.1", 80), False),
        (socket.AF_INET, ("192.0.2.1", 80), False),
        (socket.AF_INET6, ("2001:db8::1", 80, 0, 0), False),
        (socket.AF_INET, ("huggingface.co", 443), False),
    ],
)
def test_what_counts_as_local(family: int, address: tuple, local: bool) -> None:
    assert is_local(family, address) is local


def test_this_run_has_the_guard() -> None:
    with pytest.raises(OSError):
        socket.create_connection(("192.0.2.1", 9), timeout=1)
    import _network_guard

    _network_guard._tried.clear()  # this cell tried on purpose: the run itself must not fail it


def test_the_guard_starts_without_a_reverse_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object) -> str:
        raise AssertionError("getfqdn is a lookup on the network")

    monkeypatch.setattr(socket, "getfqdn", refuse)
    monkeypatch.setattr(socket, "gethostname", lambda: "Runner-1.example.org")
    assert _own_names() == {"runner-1.example.org", "runner-1", "runner-1.local"}
