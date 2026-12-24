# Copyright 2026 STARGA, Inc.
"""The compose deployment publishes only the memory server, and names only variables that something reads."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "deploy" / "docker-compose.yml"
LOOPBACK = ("127.0.0.1:", "[::1]:", "localhost:")


def _services() -> dict[str, list[str]]:
    """The lines of each service. Read by indent: the test extra has no YAML parser."""
    text = COMPOSE.read_text(encoding="utf-8")
    services: dict[str, list[str]] = {}
    name = ""
    inside = False
    for line in text.splitlines():
        if re.match(r"^\S", line):
            inside = line.startswith("services:")
        elif inside and (head := re.match(r"^  ([\w-]+):\s*$", line)):
            name = head.group(1)
            services[name] = []
        elif inside and name and not line.lstrip().startswith("#"):
            services[name].append(line)
    return services


def _section(lines: list[str], key: str) -> list[str]:
    found: list[str] = []
    inside = False
    for line in lines:
        if re.match(r"^    \S", line):
            inside = line.strip().startswith(f"{key}:")
        elif inside and line.strip() and not line.strip().startswith("#"):
            found.append(line.strip())
    return found


def test_only_the_memory_server_is_published() -> None:
    services = _services()
    assert {"mind-mem", "postgres", "ollama"} <= set(services)
    assert _section(services["mind-mem"], "ports"), "control: the reader finds a published port"
    for name, lines in services.items():
        if name != "mind-mem":
            open_ports = [port for port in _section(lines, "ports") if not port.lstrip('- "').startswith(LOOPBACK)]
            assert open_ports == [], f"{name} is published beyond this host"


def test_the_model_address_is_a_name_the_server_reads() -> None:
    names = [line.split(":")[0] for line in _section(_services()["mind-mem"], "environment")]
    model = [name for name in names if name.startswith("OLLAMA")]
    source = (ROOT / "src" / "mind_mem" / "ollama_host.py").read_text(encoding="utf-8")
    assert model and all(f'environ.get("{name}"' in source for name in model), model
