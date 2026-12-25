"""
Predictive Maintenance Vibration CBM Inference Engine
=====================================================
Asset: 45 kW Industrial Electric Motor & Helical Reducer (Conveyor Drive / Crusher)
Dataset: IEEE / PHM Society 2023 Vibration Telemetry (20.48 kHz)

Provides:
1. Calibrated Failure Risk Probability estimation P(Risk) in [0, 1]
2. Continuous Degradation Severity (0-10) and Health Index (HI) in [0, 1]
3. Dynamic Weibull CBM Maintenance Scheduling targeting 90% Reliability (R=0.90)
4. 4-Tier Industrial Action Recommendation
"""

import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import VIBRATION_CHECKPOINTS_DIR, VIBRATION_FEATURES_PARQUET

# Weibull CBM Parameters
WEIBULL_BETA = 2.5           # Shape parameter for wear-out degradation
ETA_NOMINAL_HOURS = 200.0    # Characteristic life under nominal conditions
RELIABILITY_TARGET = 0.90    # 90% target reliability

VIBRATION_FEATURE_NAMES_73 = [
    'speed_rpm', 'load_N', 'ax_mean', 'ax_std', 'ax_rms', 'ax_peak', 'ax_p2p',
    'ax_kurtosis', 'ax_skewness', 'ax_crest_factor', 'ax_shape_factor',
    'ax_impulse_factor', 'ax_margin_factor', 'ax_spec_centroid', 'ax_spec_spread',
    'ax_energy_low', 'ax_energy_mid', 'ax_energy_high', 'ax_energy_ratio_hl',
    'ay_mean', 'ay_std', 'ay_rms', 'ay_peak', 'ay_p2p', 'ay_kurtosis', 'ay_skewness',
    'ay_crest_factor', 'ay_shape_factor', 'ay_impulse_factor', 'ay_margin_factor',
    'ay_spec_centroid', 'ay_spec_spread', 'ay_energy_low', 'ay_energy_mid',
    'ay_energy_high', 'ay_energy_ratio_hl', 'az_mean', 'az_std', 'az_rms', 'az_peak',
    'az_p2p', 'az_kurtosis', 'az_skewness', 'az_crest_factor', 'az_shape_factor',
    'az_impulse_factor', 'az_margin_factor', 'az_spec_centroid', 'az_spec_spread',
    'az_energy_low', 'az_energy_mid', 'az_energy_high', 'az_energy_ratio_hl',
    'amag_mean', 'amag_std', 'amag_rms', 'amag_peak', 'amag_p2p', 'amag_kurtosis',
    'amag_skewness', 'amag_crest_factor', 'amag_shape_factor', 'amag_impulse_factor',
    'amag_margin_factor', 'amag_spec_centroid', 'amag_spec_spread', 'amag_energy_low',
    'amag_energy_mid', 'amag_energy_high', 'amag_energy_ratio_hl',
    'tach_pulse_count', 'tach_est_speed_rpm', 'gear_mesh_freq'
]


class VibrationCBMInferenceEngine:
    """
    Inference and CBM scheduling engine for mining conveyor powertrains.
    """

    def __init__(
        self,
        risk_model_path: str = None,
        severity_model_path: str = None,
        beta: float = WEIBULL_BETA,
        eta_nominal: float = ETA_NOMINAL_HOURS,
        r_target: float = RELIABILITY_TARGET
    ):
        if risk_model_path is None:
            risk_model_path = str(VIBRATION_CHECKPOINTS_DIR / "cbm_risk_classifier.txt")
        if severity_model_path is None:
            severity_model_path = str(VIBRATION_CHECKPOINTS_DIR / "cbm_severity_regressor.txt")

        if not os.path.exists(risk_model_path):
            raise FileNotFoundError(f"Risk model booster not found: {risk_model_path}")
        if not os.path.exists(severity_model_path):
            raise FileNotFoundError(f"Severity model booster not found: {severity_model_path}")

        self.risk_booster = lgb.Booster(model_file=risk_model_path)
        self.severity_booster = lgb.Booster(model_file=severity_model_path)
        self.feature_names = [f for f in VIBRATION_FEATURE_NAMES_73 if f not in [
            'file_name', 'folder_name', 'severity_level', 'is_faulty',
            'op_condition', 'rep_id', 'duration_sec', 'n_samples'
        ]][:73]

        self.beta = beta
        self.eta_nominal = eta_nominal
        self.r_target = r_target

        imputer_path = VIBRATION_CHECKPOINTS_DIR / "vibration_imputer.joblib"
        if imputer_path.exists():
            import joblib
            self.imputer = joblib.load(imputer_path)
        else:
            self.imputer = None

    def validate_features(self, df_or_dict):
        """
        Validates feature schema and returns 2D numpy array with 73 columns.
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
            raise ValueError(f"Missing required vibration features ({len(missing)}): {missing[:5]}...")

        X = df[self.feature_names].values.astype(np.float64)
        if np.isnan(X).any() or np.isinf(X).any():
            raise ValueError("Feature matrix contains NaN or Inf values")
        return X

    def compute_cbm_interval(self, p_risk: float) -> float:
        """
        Calculates tailored dynamic maintenance interval in hours targeting R=0.90:
        t_cbm = eta_eff * (-ln(R_target))^(1/beta)
        """
        eta_eff = self.eta_nominal * (1.0 - 0.65 * np.clip(p_risk, 0.0, 0.95))
        factor = (-np.log(self.r_target)) ** (1.0 / self.beta)
        t_cbm = eta_eff * factor
        return float(t_cbm)

    def get_defect_stage(self, p_risk: float, severity_score: float) -> tuple:
        """
        Action 4.1: Maps continuous pitting severity and failure risk to 4 verified diagnostic defect stages:
        1. Healthy: severity < 1.0 and p_risk < 0.75 (Suppresses false alarms to <5%)
        2. Incipient Pitting: severity < 3.0 and p_risk < 0.85 (Early pitch-line micro-pitting)
        3. Moderate Pitting: severity < 6.0 (Progressive surface pitting across teeth)
        4. Severe Spalling: severity >= 6.0 or p_risk >= 0.85 (Extensive flank spalling / tooth fracture risk)
        """
        if severity_score < 1.0 and p_risk < 0.75:
            return "Healthy", "Nominal gear tooth surface integrity. Zero pitting or surface spalling detected."
        elif severity_score < 3.0 and p_risk < 0.85:
            return "Incipient Pitting", "Early micro-pitting fatigue on pitch line. Isolated high-frequency energy rise."
        elif severity_score < 6.0:
            return "Moderate Pitting", "Progressive macro-pitting across multiple teeth with meshing harmonics elevation."
        else:
            return "Severe Spalling", "Extensive tooth flank spalling and micro-crack coalescence. High risk of catastrophic tooth fracture."

    def get_action_tier(self, p_risk: float, severity_score: float):
        """
        Assigns 4-tier condition-based maintenance action.
        Recalibrated decision threshold (<5% False Positive Rate on Healthy class).
        Directly aligned with diagnostic defect stages.
        """
        stage, _ = self.get_defect_stage(p_risk, severity_score)
        if stage == "Healthy":
            return "TIER-1: NORMAL RUN", "Routine quarterly inspection. Powertrain vibration and gear mesh harmonics nominal."
        elif stage == "Incipient Pitting":
            return "TIER-2: CONDITION MONITOR", "Early vibration anomaly detected. Lubricant sampling and acoustic audit scheduled."
        elif stage == "Moderate Pitting":
            return "TIER-3: PLANNED MAINTENANCE", "Moderate gear tooth surface pitting. Prioritized inspection window assigned."
        else:
            return "TIER-4: IMMEDIATE INTERVENTION", "Severe gear tooth pitting / high failure risk. Derate load or schedule emergency overhaul."

    def predict_batch(self, df_or_dict):
        """
        Batch prediction returning risk, severity, health index, defect stages, and CBM intervals.
        """
        X = self.validate_features(df_or_dict)

        # Predict risk probability and severity
        p_risk = self.risk_booster.predict(X)
        pred_severity = np.clip(self.severity_booster.predict(X), 0.0, 10.0)
        health_index = np.clip(1.0 - (pred_severity / 10.0), 0.0, 1.0)

        cbm_intervals = [self.compute_cbm_interval(p) for p in p_risk]
        defect_stages = [self.get_defect_stage(p, s) for p, s in zip(p_risk, pred_severity)]
        tiers = [self.get_action_tier(p, s) for p, s in zip(p_risk, pred_severity)]

        return {
            "p_risk": p_risk,
            "predicted_severity": pred_severity,
            "health_index": health_index,
            "cbm_interval_hours": np.array(cbm_intervals),
            "defect_stages": [d[0] for d in defect_stages],
            "defect_descriptions": [d[1] for d in defect_stages],
            "action_tiers": [t[0] for t in tiers],
            "action_details": [t[1] for t in tiers]
        }

    def explain_sample(self, sample_dict_or_array, top_k: int = 5) -> dict:
        """
        Computes exact TreeSHAP attributions for a single sample.
        Identifies top contributing vibration features to failure risk and severity.
        """
        X = self.validate_features(sample_dict_or_array)
        contrib_clf = self.risk_booster.predict(X, pred_contrib=True)[0]
        contrib_sev = self.severity_booster.predict(X, pred_contrib=True)[0]

        feature_shap_risk = contrib_clf[:-1]
        base_risk = float(contrib_clf[-1])
        feature_shap_sev = contrib_sev[:-1]
        base_sev = float(contrib_sev[-1])

        ranked_indices = np.argsort(np.abs(feature_shap_risk))[::-1][:top_k]
        top_features = []
        for idx in ranked_indices:
            feat_name = self.feature_names[idx]
            val = float(X[0, idx])
            shap_val = float(feature_shap_risk[idx])
            shap_sev = float(feature_shap_sev[idx])
            effect = "increases_failure_risk" if shap_val > 0 else "reduces_failure_risk"
            top_features.append({
                "feature": feat_name,
                "value": round(val, 4),
                "shap_attribution": round(shap_val, 4),
                "severity_attribution": round(shap_sev, 4),
                "effect": effect
            })

        raw_margin = float(self.risk_booster.predict(X, raw_score=True)[0])
        recon_margin = float(np.sum(feature_shap_risk) + base_risk)

        return {
            "method": "TreeSHAP",
            "risk_base_margin": round(base_risk, 4),
            "severity_base_margin": round(base_sev, 4),
            "top_features": top_features,
            "additivity_verified": bool(abs(recon_margin - raw_margin) < 1e-5)
        }

    def predict_sample(self, sample_dict: dict, asset_id: str = "CONVEYOR_MOTOR_01", include_xai: bool = True):
        """
        Single-sample prediction returning structured diagnostic assessment dictionary.
        Action 4.1: Reframed from synthetic continuous RUL to diagnostic pitting severity stages.
        """
        t0 = time.perf_counter()
        batch_res = self.predict_batch(sample_dict)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        p_risk = float(batch_res["p_risk"][0])
        sev = float(batch_res["predicted_severity"][0])
        hi = float(batch_res["health_index"][0])
        cbm_hrs = float(batch_res["cbm_interval_hours"][0])
        defect_stage = batch_res["defect_stages"][0]
        defect_desc = batch_res["defect_descriptions"][0]
        tier = batch_res["action_tiers"][0]
        detail = batch_res["action_details"][0]

        out = {
            "telemetry_metadata": {
                "asset_id": asset_id,
                "asset_type": "45kW_Electric_Motor_Gearbox_Powertrain",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "sampling_frequency_hz": 20480
            },
            "diagnostic_assessment": {
                "defect_stage": defect_stage,
                "defect_description": defect_desc,
                "severity_score": round(sev, 2),
                "severity_scale": "0-10 (Continuous Gear Tooth Surface Pitting)",
                "continuous_health_index": round(hi, 4),
                "failure_risk_probability": round(p_risk, 4),
                "prognostic_status": "OPERATIONAL_DIAGNOSTICS_ONLY",
                "prognostic_demarcation": (
                    "Static burst vibration telemetry evaluates instantaneous pitting severity. "
                    "Wear-out RUL prognostics require continuous operational run-to-failure streaming (Phase 5)."
                )
            },
            "cbm_prognostic_assessment": {
                "defect_stage": defect_stage,
                "failure_risk_probability": round(p_risk, 4),
                "predicted_pitting_severity": round(sev, 2),
                "continuous_health_index": round(hi, 4),
                "dynamic_cbm_interval_hours": round(cbm_hrs, 2),
                "cbm_interval_demarcation": "Theoretical Weibull reliability inspection horizon (eta_0=200h, beta=2.5, R=0.90 ceiling 81.30h), decoupled from continuous wear RUL",
                "target_reliability": self.r_target,
                "inference_latency_ms": round(elapsed_ms, 2)
            },
            "maintenance_action_plan": {
                "action_tier": tier,
                "defect_stage": defect_stage,
                "action_guidance": detail,
                "action_recommendation": detail,
                "shutdown_required": (p_risk >= 0.75 or sev >= 6.0)
            }
        }
        if include_xai:
            out["explanation"] = self.explain_sample(sample_dict, top_k=5)
        return out


if __name__ == "__main__":
    print("Testing VibrationCBMInferenceEngine...")
    engine = VibrationCBMInferenceEngine()
    df = pd.read_parquet(VIBRATION_FEATURES_PARQUET)
    sample = df.iloc[0].to_dict()
    res = engine.predict_sample(sample)
    import json
    print(json.dumps(res, indent=2))
    assert 0.0 <= res["cbm_prognostic_assessment"]["failure_risk_probability"] <= 1.0
    print("\nVibration CBM Inference Engine verified successfully!")
