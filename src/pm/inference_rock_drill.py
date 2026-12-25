"""
Rock Drill Diagnostic Inference Engine
======================================
Provides single-cycle and batch inference for the Epiroc Hydraulic Rock Drill
using the frozen LightGBM multiclass classifier.
Enforces schema validation, feature ordering, and generates structured CPS alerts
conforming to structured_pm_output_schema.json.
"""

import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.config import ROCK_DRILL_CHECKPOINTS_DIR, ROCK_DRILL_FEATURES_PARQUET

# Exact 11 Class Names
CLASS_NAMES = {
    1: "NF_NoFault",
    2: "T_ThickerDrillSteel",
    3: "A_ASealMissing",
    4: "B_BSealMissing",
    5: "R_DamagedReturnAccum",
    6: "S_LongerDrillSteel",
    7: "D_DamperOrificeLarger",
    8: "Q_LowDamperFlow",
    9: "V_ValveWearFlat",
    10: "O_ControlOutletOrificeLarger",
    11: "C_LowChargeHPAccum"
}

# Subsystem affected mapping
SUBSYSTEM_MAP = {
    1: ("Nominal Drilling Subsystem", "All hydraulic parameters within calibrated operating envelope.", "Continue standard drilling operation."),
    2: ("Drill Rod Assembly", "Thicker drill steel inertia alter impact stress waves.", "Verify drill rod specification matches drilling plan."),
    3: ("Damping Chamber Internal Seal A", "Damping seal A missing causing hydraulic fluid bypass.", "Inspect and replace damping chamber internal seal A."),
    4: ("Damping Chamber Internal Seal B", "Damping seal B missing causing damping pressure loss.", "Inspect and replace damping chamber internal seal B."),
    5: ("Return Hydraulic Accumulator", "Damaged return accumulator bladder causing fluid line pressure surges.", "Immediately service return accumulator bladder."),
    6: ("Drill Rod Assembly", "Longer drill steel installed changing cycle impact resonance.", "Confirm rod length against rock penetration schedule."),
    7: ("Damper Flow Circuit", "Damper control orifice enlarged causing excess chamber flow.", "Inspect and replace damper control orifice insert."),
    8: ("Damper Fluid Supply Circuit", "Insufficient damper flow supply detected in damping chamber.", "Check damper supply valve and line pressure settings."),
    9: ("Distributor Valve Assembly", "Wear flat degradation on main distributing valve land.", "Schedule distributor valve refurbishment at next maintenance window."),
    10: ("Control Outlet Circuit", "Enlarged control outlet orifice causing return throttling reduction.", "Replace control outlet flow orifice restriction."),
    11: ("High-Pressure Accumulator Circuit", "High-frequency supply chatter and acoustic shock wave attenuation failure.", "Check nitrogen pre-charge pressure in HP accumulator bladder before next drilling shift.")
}

ALERT_LEVEL_MAP = {
    1: "Normal",
    2: "Watch",
    3: "Watch",
    4: "Watch",
    5: "Critical",
    6: "Watch",
    7: "Critical",
    8: "Critical",
    9: "Critical",
    10: "Watch",
    11: "Critical"
}

# The 54 Frozen Engineered Features in Exact Training Order
FEATURE_NAMES_54 = [
    # pin channel (18 features)
    "pin_mean", "pin_std", "pin_rms", "pin_min", "pin_max", "pin_ptp", "pin_median", "pin_skew", "pin_kurt",
    "pin_crest", "pin_shape", "pin_dom_freq", "pin_spec_centroid", "pin_spec_bandwidth",
    "pin_band_0_2k", "pin_band_2_5k", "pin_band_5_10k", "pin_band_10_25k",
    # pdmp channel (18 features)
    "pdmp_mean", "pdmp_std", "pdmp_rms", "pdmp_min", "pdmp_max", "pdmp_ptp", "pdmp_median", "pdmp_skew", "pdmp_kurt",
    "pdmp_crest", "pdmp_shape", "pdmp_dom_freq", "pdmp_spec_centroid", "pdmp_spec_bandwidth",
    "pdmp_band_0_2k", "pdmp_band_2_5k", "pdmp_band_5_10k", "pdmp_band_10_25k",
    # po channel (18 features)
    "po_mean", "po_std", "po_rms", "po_min", "po_max", "po_ptp", "po_median", "po_skew", "po_kurt",
    "po_crest", "po_shape", "po_dom_freq", "po_spec_centroid", "po_spec_bandwidth",
    "po_band_0_2k", "po_band_2_5k", "po_band_5_10k", "po_band_10_25k"
]


class RockDrillInferenceEngine:
    """
    Production-grade inference engine for Epiroc Hydraulic Percussion Rock Drill.
    Loads frozen LightGBM or alternative candidate model and provides schema-safe predictions.
    """

    def __init__(self, model_name: str = "lightgbm_f1.joblib", checkpoint_path: str = None):
        if checkpoint_path is None:
            checkpoint_path = str(ROCK_DRILL_CHECKPOINTS_DIR / model_name)

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found at: {checkpoint_path}")

        self.checkpoint_path = checkpoint_path
        self.model_name = model_name
        self.model = joblib.load(checkpoint_path)
        self.feature_names = list(FEATURE_NAMES_54)

    def validate_features(self, df_or_dict):
        """
        Validates that all 54 frozen features are present with no NaN/Inf values.
        Returns a 2D numpy array with columns in exact frozen order.
        """
        if isinstance(df_or_dict, dict):
            df = pd.DataFrame([df_or_dict])
        elif isinstance(df_or_dict, pd.DataFrame):
            df = df_or_dict.copy()
        elif isinstance(df_or_dict, np.ndarray):
            if df_or_dict.ndim == 1:
                df_or_dict = df_or_dict.reshape(1, -1)
            if df_or_dict.shape[1] != len(self.feature_names):
                raise ValueError(f"Expected {len(self.feature_names)} features, got {df_or_dict.shape[1]}")
            if np.isnan(df_or_dict).any() or np.isinf(df_or_dict).any():
                raise ValueError("Input array contains NaN or Inf values")
            return df_or_dict.astype(np.float64)
        else:
            raise TypeError("Input must be a dict, pandas DataFrame, or numpy ndarray")

        missing = [f for f in self.feature_names if f not in df.columns]
        if missing:
            raise ValueError(f"Missing required features ({len(missing)}): {missing[:5]}...")

        # Reorder columns strictly to frozen order
        X = df[self.feature_names].values.astype(np.float64)
        if np.isnan(X).any() or np.isinf(X).any():
            raise ValueError("Feature matrix contains NaN or Inf values")
        return X

    def predict_batch(self, df_or_dict):
        """
        Batch prediction returning class IDs, class names, confidence scores, and probability matrix.
        """
        t0 = time.perf_counter()
        X = self.validate_features(df_or_dict)

        # Predict probabilities
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)
        else:
            raise RuntimeError("Class probabilities unavailable for this estimator")
        if (probs.shape != (len(X), 11) or not np.isfinite(probs).all()
                or (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1)):
            raise ValueError("Invalid drill probability matrix")

        # Classes in LightGBM are 1..11
        pred_indices = np.argmax(probs, axis=1)
        # Check if model classes are 0-indexed or 1-indexed
        if hasattr(self.model, "classes_") and min(self.model.classes_) == 0:
            pred_class_ids = pred_indices + 1
        elif hasattr(self.model, "classes_") and min(self.model.classes_) == 1:
            pred_class_ids = self.model.classes_[pred_indices]
        else:
            pred_class_ids = pred_indices + 1

        confidences = np.max(probs, axis=1)
        class_names = [CLASS_NAMES[cid] for cid in pred_class_ids]
        latency_ms = (time.perf_counter() - t0) * 1000.0 / len(X)

        return {
            "predicted_class_ids": pred_class_ids,
            "predicted_class_names": class_names,
            "confidences": confidences,
            "probabilities": probs,
            "latency_ms_per_cycle": latency_ms
        }

    def predict_cycle(self, cycle_data: dict, cycle_id: str = "CYCLE_001", rig_id: str = "Epiroc_RockDrill_1"):
        """
        Single-cycle inference formatted according to structured_pm_output_schema.json.
        """
        t0 = time.perf_counter()
        batch_res = self.predict_batch(cycle_data)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cid = int(batch_res["predicted_class_ids"][0])
        cname = batch_res["predicted_class_names"][0]
        conf = float(batch_res["confidences"][0])
        probs = batch_res["probabilities"][0]

        # Calculate confidence margin (difference between top and second probability)
        sorted_probs = np.sort(probs)
        margin = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) > 1 else conf

        subsystem, rationale, action = SUBSYSTEM_MAP[cid]
        alert_lvl = ALERT_LEVEL_MAP[cid]

        output = {
            "telemetry_metadata": {
                "cycle_id": cycle_id,
                "rig_identifier": rig_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "sampling_rate_hz": 50000
            },
            "classifier_inference": {
                "predicted_class_id": cid,
                "predicted_condition": cname,
                "confidence_score": round(conf, 4),
                "confidence_margin": round(margin, 4),
                "inference_latency_ms": round(elapsed_ms, 2)
            },
            "condition_alert": {
                "alert_level": alert_lvl,
                "subsystem_affected": subsystem,
                "operational_rationale": rationale,
                "recommended_action": action
            },
            "class_probabilities": {CLASS_NAMES[i+1]: round(float(probs[i]), 4) for i in range(11)}
        }
        return output


if __name__ == "__main__":
    print("Testing RockDrillInferenceEngine...")
    engine = RockDrillInferenceEngine()
    print(f"Loaded model: {engine.model_name}")

    # Test with sample record from parquet
    df = pd.read_parquet(ROCK_DRILL_FEATURES_PARQUET)
    sample = df.iloc[0].to_dict()
    result = engine.predict_cycle(sample, cycle_id=str(sample.get("cycle_id", "TEST_001")))
    print("Inference Result:")
    import json
    print(json.dumps(result, indent=2))
    assert result["classifier_inference"]["predicted_class_id"] in range(1, 12)
    print("\nInference Engine verified successfully!")
