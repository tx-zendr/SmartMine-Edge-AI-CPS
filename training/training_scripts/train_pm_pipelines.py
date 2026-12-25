# Production PM Models Training Script
# Trains Rock Drill, Vibration CBM, and CFG-42 pipelines

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure repository root is on sys.path for shared `src` package
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pm.core.rock_drill_pipeline import RockDrillPipeline
from src.pm.core.vibration_cbm_pipeline import VibrationCBMPipeline
from src.pm.core.cfg42_pipeline import CFG42Pipeline
from src.config import (
    MODELS_DIR,
    ROCK_DRILL_FEATURES_PARQUET,
    ROCK_DRILL_VAL_IND7_PARQUET,
    ROCK_DRILL_VAL_IND8_PARQUET,
    ROCK_DRILL_TEST_IND3_PARQUET,
    VIBRATION_FEATURES_PARQUET,
    VIBRATION_TEST_FEATURES_PARQUET,
    CFG42_RAW_DATA
)

DEFAULT_OUTPUT_DIR = MODELS_DIR / "model_files"
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("1. TRAINING ROCK DRILL PIPELINE ON WHOLE TRAINING DATASET (34,045 CYCLES)")
print("=" * 80)
t0 = time.time()
rd_pipe = RockDrillPipeline()
rd_pipe.fit(ROCK_DRILL_FEATURES_PARQUET)

rd_out = DEFAULT_OUTPUT_DIR / "rock_drill_pipeline.joblib"
rd_pipe.save(rd_out)
print(f"✓ Rock Drill Pipeline fitted on WHOLE training data and saved to: {rd_out} in {time.time() - t0:.2f}s")

# Validate on official held-out validation dataset (Units 7 & 8)
print("\n--- Evaluating on Official Validation Dataset (Units 7 & 8) ---")
val_results = rd_pipe.validate_on_heldout_dataset()
print(f"  Validation Samples Evaluated: {val_results['validation_samples']}")
print(f"  Evaluated Machine Units     : {val_results['individuals_evaluated']}")
print(f"  Mean Prediction Confidence  : {val_results['mean_prediction_confidence']:.4f}")
print(f"  Predicted Distribution      : {val_results['predicted_class_distribution']}")

# Test on official held-out test dataset (Unit 3)
print("\n--- Evaluating on Official Testing Dataset (Unit 3) ---")
test_df = rd_pipe.predict_test_dataset()
print(f"  Test Cycles Evaluated       : {len(test_df)}")
print(f"  Mean Test Confidence        : {test_df['confidence'].mean():.4f}")

print("=" * 80)
print("2. TRAINING VIBRATION CBM PIPELINE ON WHOLE TRAINING DATASET (2,016 SAMPLES)")
print("=" * 80)
t0 = time.time()
vib_pipe = VibrationCBMPipeline()
vib_pipe.fit(VIBRATION_FEATURES_PARQUET)

vib_out = DEFAULT_OUTPUT_DIR / "vibration_cbm_pipeline.joblib"
vib_pipe.save(vib_out)
print(f"✓ Vibration CBM Pipeline fitted on WHOLE training data and saved to: {vib_out} in {time.time() - t0:.2f}s")

# Test on official held-out test dataset (800 blind bursts)
print("\n--- Evaluating on Official PHM 2023 Testing Dataset (800 Bursts) ---")
test_vib_df = vib_pipe.predict_test_dataset(VIBRATION_TEST_FEATURES_PARQUET)
print(f"  Test Bursts Evaluated       : {len(test_vib_df)}")
print(f"  Mean Failure Probability    : {test_vib_df['failure_risk_probability'].mean():.4f}")
print(f"  Mean Predicted Severity     : {test_vib_df['predicted_severity'].mean():.2f} / 10.0")
print(f"  Mean Recommended CBM Window : {test_vib_df['cbm_interval_hours'].mean():.1f} hours")

print("=" * 80)
print("3. TRAINING CFG-42 PIPELINE ON FULL 1-YEAR SCADA DATASET (525,600 OBSERVATIONS)")
print("=" * 80)
t0 = time.time()
cfg_pipe = CFG42Pipeline()
cfg_pipe.fit(CFG42_RAW_DATA)

cfg_out = DEFAULT_OUTPUT_DIR / "cfg42_pipeline.joblib"
cfg_pipe.save(cfg_out)
print(f"✓ CFG-42 Pipeline fitted and saved to: {cfg_out} in {time.time() - t0:.2f}s")
#print(f"  Calibrated Regimes: {list(cfg_pipe.regime_stats.keys())}")

print(f"  Calibrated Regimes: {list(cfg_pipe.regime_stats.keys())}")

artifacts = [rd_out, vib_out, cfg_out]

print("=" * 90)
print(f"{'Artifact':<35} | {'Exists':<8} | {'File Size':<12} | {'Training Dataset Scope'}")
print("-" * 90)
print(f"{rd_out.name:<35} | {'YES':<8} | {rd_out.stat().st_size / (1024*1024):.2f} MB    | WHOLE Training Set (34,045 cycles)")
print(f"{vib_out.name:<35} | {'YES':<8} | {vib_out.stat().st_size / (1024*1024):.2f} MB    | WHOLE Training Set (2,016 samples)")
print(f"{cfg_out.name:<35} | {'YES':<8} | {cfg_out.stat().st_size / 1024:.2f} KB     | WHOLE SCADA Year (525,600 rows)")
print("=" * 90)
