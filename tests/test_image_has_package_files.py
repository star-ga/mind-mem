# Copyright 2026 STARGA, Inc.
"""Each image that builds the package copies every folder that the package takes files from.

A new folder in the ``data-files`` of the project broke the build of the image, and only a build showed it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ("Dockerfile", "deploy/docker/Dockerfile")


def _needed() -> set[str]:
    tool = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    files = [name for names in tool["data-files"].values() for name in names]
    return {name.split("/")[0] for name in files if "/" in name} | {"src"}


def _missing(image: str) -> set[str]:
    before = image.split("pip install --no-cache-dir -e .")[0].split("pip install --no-cache-dir --prefix=/install")[0]
    return _needed() - set(re.findall(r"^COPY (\w+)/ \1/$", before, re.M))


@pytest.mark.parametrize("name", IMAGES)
def test_the_image_copies_each_folder_of_the_package_before_the_install(name: str) -> None:
    assert _missing((ROOT / name).read_text(encoding="utf-8")) == set()


@pytest.mark.parametrize("name", IMAGES)
def test_a_folder_that_is_left_out_is_noticed(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    for folder in _needed():
        assert _missing(text.replace(f"COPY {folder}/ {folder}/\n", "", 1)) == {folder}
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert not {f"{folder}/" for folder in _needed()} & set(ignored)
