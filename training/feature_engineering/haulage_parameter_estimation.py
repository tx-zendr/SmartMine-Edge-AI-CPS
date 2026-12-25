#!/usr/bin/env python3
"""Thin wrapper delegating to `src/resource_optimization/parameter_estimation/estimator.py`."""

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.resource_optimization.parameter_estimation.estimator import *  # noqa: F401, F403

TARGET = REPO_ROOT / "src" / "resource_optimization" / "parameter_estimation" / "estimator.py"

if __name__ == "__main__":
    runpy.run_path(str(TARGET), run_name="__main__")
