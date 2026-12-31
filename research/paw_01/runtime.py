"""Keep PA-World's PID-based temporary-file sweeper within one process group."""
from __future__ import annotations
import atexit
import os
import shutil
import tempfile


def isolate_tmpdir() -> str:
    """Call before importing ARE; descendants inherit the private directory.

    This is execution hygiene for workers that share /tmp across PID namespaces.
    Upstream code and the simulated world semantics remain unchanged.
    """
    root = tempfile.mkdtemp(prefix="paw01-private-")
    os.environ["TMPDIR"] = root
    tempfile.tempdir = root
    atexit.register(shutil.rmtree, root, True)
    return root
