#!/usr/bin/env python3
"""
Train Production Predictive Maintenance LightGBM Model
======================================================
Remediation Action ACT-01 (Addressing AUD-001, AUD-011)

Trains LightGBM classifier on all 34,045 development cycles (Individuals 1, 2, 4, 5, 6)
and evaluates on the 60 reserved reference nominal cycles (Individual 7/8/3 reference).
Serializes model to:
1. 02_Trained_Models/model_files/lightgbm_production_v1.joblib
Legacy F1 aliases are left unchanged.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent

def _data_root() -> Path:
    env_dir = os.environ.get("SMARTMINE_DATASETS_DIR", "").strip()
    if (BASE_DIR / "data" / "pm").exists():
        return BASE_DIR / "data" / "pm"
    if env_dir:
        ed = Path(env_dir)
        for sub in (ed / "pm", ed / "processed" / "pm" / "phm_rock_drill", ed):
            if (sub / "phm_rock_drill_features.parquet").exists():
                return sub
    return REPO_ROOT / "data" / "processed" / "pm" / "phm_rock_drill"

_RD_DATA = _data_root()
FEATURES_PATH = _RD_DATA / "phm_rock_drill_features.parquet"
REF_CYCLES_PATH = _RD_DATA / "phm_rock_drill_reserved_ref_cycles.parquet"
_env_models = os.environ.get("SMARTMINE_MODELS_DIR", "").strip()
OUTPUT_DIR = (
    Path(_env_models) / "model_files"
    if _env_models
    else (BASE_DIR.parent / "02_Trained_Models" / "model_files" if (BASE_DIR.parent / "02_Trained_Models").exists() else REPO_ROOT / "models" / "model_files")
)

# Canonical 54 features across pin, pdmp, po
CANONICAL_54_FEATURES = [
    # pin (18 features)
    'pin_mean', 'pin_std', 'pin_rms', 'pin_min', 'pin_max', 'pin_ptp', 'pin_median',
    'pin_skew', 'pin_kurt', 'pin_crest', 'pin_shape', 'pin_dom_freq', 'pin_spec_centroid',
    'pin_spec_bandwidth', 'pin_band_0_2k', 'pin_band_2_5k', 'pin_band_5_10k', 'pin_band_10_25k',
    # pdmp (18 features)
    'pdmp_mean', 'pdmp_std', 'pdmp_rms', 'pdmp_min', 'pdmp_max', 'pdmp_ptp', 'pdmp_median',
    'pdmp_skew', 'pdmp_kurt', 'pdmp_crest', 'pdmp_shape', 'pdmp_dom_freq', 'pdmp_spec_centroid',
    'pdmp_spec_bandwidth', 'pdmp_band_0_2k', 'pdmp_band_2_5k', 'pdmp_band_5_10k', 'pdmp_band_10_25k',
    # po (18 features)
    'po_mean', 'po_std', 'po_rms', 'po_min', 'po_max', 'po_ptp', 'po_median',
    'po_skew', 'po_kurt', 'po_crest', 'po_shape', 'po_dom_freq', 'po_spec_centroid',
    'po_spec_bandwidth', 'po_band_0_2k', 'po_band_2_5k', 'po_band_5_10k', 'po_band_10_25k'
]


def train_production_model():
    print(f"Loading development features from: {FEATURES_PATH}")
    df_dev = pd.read_parquet(FEATURES_PATH)
    print(f"Loaded {len(df_dev):,} development cycles across machines: {df_dev['individual'].unique().tolist()}")

    X_train = df_dev[CANONICAL_54_FEATURES].values.astype(np.float32)
    y_train = df_dev['fault_label'].values - 1  # 0-indexed labels for LightGBM

    print(f"Feature matrix shape: {X_train.shape}")
    print(f"Target distribution across 11 classes:\n{pd.Series(y_train).value_counts().sort_index()}")

    # Model configuration
    model = LGBMClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        num_leaves=31,
        random_state=42,
        n_jobs=4,
        verbose=-1
    )

    print("\nFitting LightGBM on all 34,045 development cycles...")
    model.fit(X_train, y_train)
    print("Training complete!")

    # Verify on reference cycles
    if REF_CYCLES_PATH.exists():
        df_ref = pd.read_parquet(REF_CYCLES_PATH)
        X_ref = df_ref[CANONICAL_54_FEATURES].values
        preds_ref = model.predict(X_ref)
        acc_ref = (preds_ref == 0).mean()
        print(f"Accuracy on 60 reserved reference nominal cycles: {acc_ref * 100:.2f}%")

    # Serialize
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_v1 = OUTPUT_DIR / "lightgbm_production_v1.joblib"

    joblib.dump(model, out_v1)
    print(f"\nModel artifacts successfully saved to:")
    print(f" - {out_v1}")


if __name__ == '__main__':
    train_production_model()
