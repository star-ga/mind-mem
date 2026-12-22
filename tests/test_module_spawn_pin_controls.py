# Copyright 2026 STARGA, Inc.
"""Controls of the static spawn pin: each planted spawn is found, and code with no spawn is clean.

The scanner and the scan of ``src/`` are in ``tests/test_module_spawn_pin.py``.
A planted form that is no longer found, or a clean form that is found, is a
regression of :func:`test_module_spawn_pin.scan`.
"""

from __future__ import annotations

import pytest
from test_module_spawn_pin import ALLOWED, scan


@pytest.mark.parametrize(
    "planted",
    [
        'import subprocess, sys\ndef go():\n    subprocess.run([sys.executable, "-m", "mind_mem.validate_py", "ws"])\n',
        'import subprocess\ndef go(py):\n    subprocess.Popen([py, "-m", "mind_mem.self_update"])\n',
        "import os\ndef go():\n    os.execv('/usr/bin/python3', ['python3'])\n",
        "import multiprocessing\ndef go():\n    multiprocessing.set_executable('/x')\n",
        # The fail-open forms: each one ran a child that could import a cwd package, and none was found.
        'from sys import executable\nimport subprocess\ndef go():\n    subprocess.run([executable, "-mmind_mem.x"])\n',
        'import shutil, subprocess\ndef go():\n    subprocess.run(shutil.which("python3") + " -mmind_mem.x", shell=True)\n',
        "import subprocess\ndef go():\n    subprocess.run(['python3', '-c', 'import mind_mem'])\n",
        "from concurrent.futures import ProcessPoolExecutor\ndef go():\n    ProcessPoolExecutor().submit(print)\n",
        "import concurrent.futures\ndef go():\n    concurrent.futures.ProcessPoolExecutor()\n",
        "import multiprocessing\ndef go():\n    multiprocessing.get_context('spawn').Process(target=print).start()\n",
        "from multiprocessing import get_context\ndef go():\n    get_context('forkserver').Process(target=print).start()\n",
        "import subprocess, sys\ndef go():\n    subprocess.run([getattr(sys, 'executable'), 'x.py'])\n",
        "import subprocess, sys\ndef go():\n    subprocess.run([sys._base_executable, 'x.py'])\n",
        "import pty\ndef go():\n    pty.spawn(['sh'])\n",
        "import os as o\ndef go():\n    o.execv('/bin/sh', ['sh'])\n",
        "from os import execv\ndef go():\n    execv('/bin/sh', ['sh'])\n",
        "import sys as s\nimport subprocess\ndef go():\n    subprocess.run([s.executable, 'x.py'])\n",
        # Joined or combined flags, a script on stdin, a command string, the process module.
        'import subprocess\ndef go(py):\n    subprocess.run([py, "-Bc", "import mind_mem"])\n',
        'import subprocess\ndef go(py):\n    subprocess.run([py, "-Em", "mind_mem.x"])\n',
        'import subprocess\ndef go(py):\n    subprocess.run([py, "-cimport mind_mem"])\n',
        'import subprocess\ndef go(py):\n    subprocess.run([py, "-"], input="import mind_mem")\n',
        'import subprocess\ndef go(py):\n    subprocess.run((py, "-B", "-"), input="import mind_mem")\n',
        'import subprocess\ndef go():\n    subprocess.run("python3 -m mind_mem.x ws", shell=True)\n',
        "import subprocess\ndef go():\n    subprocess.run(\"cd /w && /usr/bin/python3.12 -X utf8 -Bc 'import mind_mem'\", shell=True)\n",
        'import subprocess\ndef go():\n    subprocess.run("python3 - < x.py", shell=True)\n',
        'import subprocess\ndef go(py):\n    subprocess.run(f"{py} -m mind_mem.x", shell=True)\n',
        'import subprocess\ndef go(py):\n    subprocess.run("{} -m mind_mem.x".format(py), shell=True)\n',
        'import subprocess\ndef go(py):\n    subprocess.run("%s -mmind_mem.x" % py, shell=True)\n',
        "from concurrent.futures.process import ProcessPoolExecutor\ndef go():\n    ProcessPoolExecutor()\n",
        "import concurrent.futures.process\ndef go():\n    concurrent.futures.process.ProcessPoolExecutor()\n",
        # A launcher prefix, a valued flag before the run flag, an argv built from parts, a constant, a concatenation.
        'import subprocess\ndef go():\n    subprocess.run(["/usr/bin/env", "python3", "-Bc", "import mind_mem"])\n',
        'import subprocess\ndef go(py):\n    subprocess.run([py, "-X", "utf8", "-Bc", "import mind_mem"])\n',
        'import subprocess\ndef go(py):\n    subprocess.run([py, "-W", "ignore", "-"], input="import mind_mem")\n',
        'import subprocess\ndef go():\n    subprocess.run(["nice", "-n", "5", "python3", "-Em", "mind_mem.x"])\n',
        'import subprocess\ndef go():\n    subprocess.run(["env", "python3", "-"], input="import mind_mem")\n',
        'import subprocess\ndef go():\n    subprocess.run(["uv", "run", "python", "x.py"])\n',
        'import subprocess\ndef go(py):\n    subprocess.run(["timeout", "9", py, "-"], input="import mind_mem")\n',
        'import subprocess\ndef go(py):\n    subprocess.run(["nice", "-n", "5", py, "-X", "utf8", "-Q", "new", "-"], input="x")\n',
        'import subprocess\ndef go(py):\n    subprocess.run([py] + ["-Bc", "import mind_mem"])\n',
        'import subprocess\ndef go(py):\n    subprocess.run([py] * 1 + ["-"], input="import mind_mem")\n',
        'import subprocess\ndef go(py):\n    subprocess.run([py, *["-B", "-"]], input="import mind_mem")\n',
        'import subprocess\nFL = ("-B", "-")\ndef go(py):\n    subprocess.run([py, *FL], input="import mind_mem")\n',
        'import subprocess\nPY = "python3"\ndef go():\n    subprocess.run([PY, "x.py"])\n',
        "import subprocess, shlex\ndef go(py):\n    subprocess.run(shlex.split(py + \" -Bc 'import mind_mem'\"))\n",
        'import subprocess\ndef go(py, code):\n    subprocess.run([py, "-B", "-c", code])\n',
        # A process module by a dynamic or a star import, runpy, the argv of this run, a joined path, the py launcher.
        'def go():\n    __import__("os").execv("/bin/sh", ["sh"])\n',
        'import importlib\ndef go(py):\n    importlib.import_module("subprocess").run([py, "x.py"])\n',
        'import importlib\ndef go():\n    importlib.import_module("multiprocessing").get_context("spawn")\n',
        'from importlib import import_module as im\ndef go():\n    im("os.path") and im("asyncio")\n',
        'from os import *\ndef go():\n    execv("/bin/sh", ["sh"])\n',
        "from subprocess import *\ndef go(py):\n    run([py, 'x.py'])\n",
        'import runpy\ndef go():\n    runpy.run_module("mind_mem.x")\n',
        'from runpy import run_path\ndef go():\n    run_path("x.py")\n',
        'import subprocess, sys\ndef go():\n    subprocess.run([sys.orig_argv[0], "x.py"])\n',
        'import subprocess, sysconfig as sc, os\ndef go():\n    subprocess.run([os.path.join(sc.get_path("data"), "python3"), "x.py"])\n',
        'import subprocess\ndef go(d):\n    subprocess.run([d + "/bin/python3", "x.py"])\n',
        'import subprocess\ndef go(d):\n    subprocess.run([f"{d}/python", "x.py"])\n',
        'import subprocess\ndef go():\n    subprocess.run(["py", "-3", "x.py"])\n',
        'import os\ndef go():\n    getattr(os, "execv")("/bin/sh", ["sh"])\n',
        'import asyncio\nasync def go(py):\n    await getattr(asyncio, "create_subprocess_exec")(py, "x.py")\n',
        'import subprocess\ndef go():\n    subprocess.run(["C:\\\\Windows\\\\py.exe", "-3", "x.py"])\n',
    ],
)
def test_control_a_planted_direct_spawn_is_found(planted: str) -> None:
    findings = scan(planted)
    assert findings and all((("planted.py", func, kind) not in ALLOWED) for func, kind, _ in findings)


@pytest.mark.parametrize(
    "clean",
    [
        "import shutil\ndef go():\n    return shutil.which('git')\n",
        "from concurrent.futures import ThreadPoolExecutor\ndef go():\n    ThreadPoolExecutor().submit(print)\n",
        "import os as _os\ndef go():\n    return _os.path.join('a', 'b')\n",
        "def go():\n    return {'backend': 'python'}\n",
        # Text for people and plain strings that only look like flags.
        'import argparse\ndef go():\n    return argparse.ArgumentParser(prog="python -m mind_mem.x")\n',
        'def go():\n    """Run python3 -m mind_mem.x, or python3 - < file."""\n',
        'def go(error):\n    return f"{error} - the flag needs root"\n',
        'def go(ns):\n    return f"# log\\n- namespace: {ns}\\n- producer: x\\n"\n',
        "def go(s):\n    return s.strip().lstrip(('-', '\u2013'))\n",
        "def go(p):\n    return [p + '-shm', p + '-checkpoint.json', '-c statement_timeout=5000']\n",
        # Tuples of signs and suffixes, other tools' flags and stdin, a launcher of a plain command.
        "def go(s):\n    return s.split('-')[0] in ('-', '_') or s in (' ', '-') or s.endswith(('-state.json', '-checkpoint.json'))\n",
        "import subprocess\ndef go(d):\n    subprocess.run(['tar', '-czf', '-', d])\n",
        "import subprocess\ndef go(d):\n    subprocess.run(['env', 'LC_ALL=C', 'sort', '-'], input=d)\n",
        "def go(n):\n    return '-' * n + ' x'\n",
        # A dynamic or star import of a module that starts no process; "py" as a file suffix, and with no version flag.
        'import importlib\ndef go():\n    return importlib.import_module("json"), __import__("json.decoder")\n',
        "from json import *\ndef go():\n    return dumps({})\n",
        "import os\ndef go():\n    return getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)\n",
        "def go(d):\n    return {'py': d, 'ext': ('py', 'pyi')[0], 'win': ['py', 'x.py']}\n",
    ],
)
def test_control_code_with_no_spawn_is_clean(clean: str) -> None:
    assert scan(clean) == []
