#!/usr/bin/env python3
"""Thin CLI wrapper delegating to `src/models_code/rock_drill/feature_extraction/02_preprocess_pm_data.py`."""

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TARGET = REPO_ROOT / "src" / "models_code" / "rock_drill" / "feature_extraction" / "02_preprocess_pm_data.py"

if __name__ == "__main__":
    runpy.run_path(str(TARGET), run_name="__main__")
