#!/usr/bin/env python3
"""Thin CLI wrapper delegating to `src/models_code/rock_drill/feature_extraction/03_extract_pm_features.py`."""

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TARGET = REPO_ROOT / "src" / "models_code" / "rock_drill" / "feature_extraction" / "03_extract_pm_features.py"

if __name__ == "__main__":
    runpy.run_path(str(TARGET), run_name="__main__")
