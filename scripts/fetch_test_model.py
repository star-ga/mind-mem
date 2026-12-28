"""Put the pinned embedding model in the local model cache for the test run.

The test run is offline (``tests/_network_guard.py`` sets ``HF_HUB_OFFLINE``),
so a test that needs the real model reads it from the cache. This script
fetches one pinned revision, points the cache's ``main`` at that revision so an
offline load of the model's name finds it, and then loads it offline. When the
cache already holds that revision it does no network work. Any failure exits
non-zero, so a CI job that runs it fails.

    python3 scripts/fetch_test_model.py                   # fetch if needed, then check
    python3 scripts/fetch_test_model.py --print-revision  # the pinned revision
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LOAD_OFFLINE = (
    "import sys; from sentence_transformers import SentenceTransformer as S; v = S(sys.argv[1]).encode(['probe']); assert v.shape[1] > 0"
)


def ref_file(cache: Path) -> Path:
    return cache / ("models--" + REPO_ID.replace("/", "--")) / "refs" / "main"


def loads_offline() -> bool:
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    run = subprocess.run(
        [sys.executable, "-c", LOAD_OFFLINE, REPO_ID],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if run.returncode != 0:
        sys.stderr.write(run.stderr[-2000:])
    return run.returncode == 0


def main(argv: list[str]) -> int:
    if argv == ["--print-revision"]:
        print(REVISION)
        return 0
    if argv:
        print("usage: fetch_test_model.py [--print-revision]", file=sys.stderr)
        return 2
    from huggingface_hub import constants, snapshot_download

    ref = ref_file(Path(constants.HF_HUB_CACHE))
    held = ref.read_text(encoding="utf-8").strip() if ref.is_file() else ""
    if held == REVISION and loads_offline():
        print(f"{REPO_ID}@{REVISION}: in the cache")
        return 0
    snapshot_download(
        REPO_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.txt", "README.md", "model.safetensors", "1_Pooling/*", "2_Normalize/*"],
    )
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(REVISION, encoding="utf-8")
    if not loads_offline():
        print(f"{REPO_ID}@{REVISION}: fetched, but an offline load failed", file=sys.stderr)
        return 1
    print(f"{REPO_ID}@{REVISION}: fetched")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
