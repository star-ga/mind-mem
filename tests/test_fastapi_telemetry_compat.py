# Copyright 2026 STARGA, Inc.
"""The REST layer must survive the newest allowed fastapi + opentelemetry-api.

On 2026-12-04 opentelemetry-api 1.46.0 made ``get_logger`` arguments
keyword-only while fastapi >= 0.142 (which depends on opentelemetry-api) calls
``_logs.get_logger("fastapi", __version__, provider, schema_url=...)``
positionally on every request. Result: ``TypeError: get_logger() takes 1
positional argument but 3 positional arguments ... were given`` and HTTP 500 on
every REST route, on every OS and Python row. mind-mem installs no OpenTelemetry
provider on this path; the fault is the upstream pair. 1.46.1 restored the call
shape. The extras that install fastapi therefore exclude exactly 1.46.0.

Control: with opentelemetry-api 1.46.0 installed the request test below returns
500, and with the exclusion removed from pyproject the metadata test is red.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from _toml_compat import load_pyproject
from packaging.requirements import Requirement
from packaging.version import Version

_BAD = Version("1.46.0")
_GOOD = (Version("1.44.0"), Version("1.45.0"), Version("1.46.1"))


def _extras_with_fastapi() -> dict[str, list[Requirement]]:
    data = load_pyproject()
    if data is None:
        pytest.fail("a TOML parser is required to inspect pyproject.toml")
    found: dict[str, list[Requirement]] = {}
    for name, lines in data["project"].get("optional-dependencies", {}).items():
        reqs = [Requirement(line) for line in lines]
        if any(r.name == "fastapi" for r in reqs):
            found[name] = [r for r in reqs if r.name == "opentelemetry-api"]
    return found


def test_extras_with_fastapi_exist() -> None:
    # Positive control: a rename of the extras must not make the loop below vacuous.
    assert {"api", "test"} <= set(_extras_with_fastapi())


@pytest.mark.parametrize("extra", ["api", "test"])
def test_fastapi_extras_exclude_the_keyword_only_get_logger_release(extra: str) -> None:
    otel = _extras_with_fastapi()[extra]
    assert otel, f"extra [{extra}] installs fastapi but does not bound opentelemetry-api"
    spec = otel[0].specifier
    assert not spec.contains(_BAD, prereleases=True), "opentelemetry-api 1.46.0 breaks fastapi >= 0.142 (HTTP 500)"
    for good in _GOOD:
        assert spec.contains(good), f"the bound must not exclude {good}"


def test_rest_request_is_not_a_500_with_the_installed_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app
    from mind_mem.init_workspace import init

    init(str(tmp_path))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path))  # create_app publishes it; the teardown restores it
    app = create_app(str(tmp_path))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/v1/health")
    try:
        otel = version("opentelemetry-api")
    except PackageNotFoundError:
        otel = "absent"
    assert response.status_code != 500, f"HTTP 500 with opentelemetry-api {otel}: {response.text[:200]}"
