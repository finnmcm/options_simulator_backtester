"""Capture the environment a benchmark ran in.

Every result is meaningless without the hardware/build context, and the whole
point of the baseline is to compare future runs (e.g. the C++ engine migration)
against it — so each result file carries this block.
"""

from __future__ import annotations

import datetime
import os
import platform
import subprocess
import sys

import numpy as np


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def capture_environment() -> dict:
    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        # The compiled extension's build type is not introspectable at runtime;
        # scikit-build-core defaults to Release. Debug builds are ~10x slower,
        # so this assumption is load-bearing and recorded explicitly.
        "build_note": "extension build type assumed Release (scikit-build default)",
    }
