"""
IEEE PHM 2023 Vibration CBM Service & Inference Engine.
======================================================
Asset: 45 kW Industrial Electric Motor & Planetary/Spur Gearbox Transmission.
Dataset: IEEE / PHM Society 2023 Vibration Telemetry (20.48 kHz).

Provides:
1. Calibrated Failure Risk Probability estimation P(Risk) in [0, 1]
2. Continuous Pitting Degradation Severity (0-10) and Health Index (HI) in [0, 1]
3. Dynamic Weibull CBM Maintenance Scheduling targeting 90% Reliability (R=0.90, max 81.30h)
4. 4-Tier Industrial Action Recommendation with Recalibrated Threshold (<5% FPR on Healthy class)
5. Native LightGBM C++ TreeSHAP Local Attributions with Verified Additivity
"""

import os
import sys
import time
import math
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Weibull CBM Parameters (90% Target Reliability Standard)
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
    Inference and CBM scheduling engine for mining powertrain gearboxes and drive motors.
    """

    def __init__(
        self,
        risk_model_path: Optional[str] = None,
        severity_model_path: Optional[str] = None,
        beta: float = WEIBULL_BETA,
        eta_nominal: float = ETA_NOMINAL_HOURS,
        r_target: float = RELIABILITY_TARGET
    ):
        env_models = os.environ.get('SMARTMINE_MODELS_DIR', '').strip()
        repo_root = BASE_DIR.parent.parent
        search_dirs = []
        if env_models:
            em = Path(env_models)
            search_dirs.extend([em / 'vibration_cbm', em / 'model_files', em])
        search_dirs.extend([
            repo_root / 'models' / 'vibration_cbm',
            repo_root / 'models' / 'model_files',
            repo_root / 'models' / 'predictive_maintenance' / 'phm_vibration_2023',
            BASE_DIR / 'models' / 'predictive_maintenance' / 'phm_vibration_2023',
        ])
        if risk_model_path is None:
            cand = next((d / 'cbm_risk_classifier.txt' for d in search_dirs if (d / 'cbm_risk_classifier.txt').exists()), search_dirs[0] / 'cbm_risk_classifier.txt')
            risk_model_path = str(cand)
        if severity_model_path is None:
            cand = next((d / 'cbm_severity_regressor.txt' for d in search_dirs if (d / 'cbm_severity_regressor.txt').exists()), search_dirs[0] / 'cbm_severity_regressor.txt')
            severity_model_path = str(cand)

        self.risk_booster = None
        self.severity_booster = None
        if os.path.exists(risk_model_path):
            self.risk_booster = lgb.Booster(model_file=risk_model_path)
        if os.path.exists(severity_model_path):
            self.severity_booster = lgb.Booster(model_file=severity_model_path)

        widths = {m.num_feature() for m in (self.risk_booster, self.severity_booster) if m is not None}
        if widths and widths not in ({71}, {73}):
            raise ValueError("Incompatible vibration checkpoints")
        self.feature_names = list(VIBRATION_FEATURE_NAMES_73)
        if widths == {71}:
            self.feature_names = [k for k in self.feature_names if k not in ("speed_rpm", "load_N")]
        self.beta = beta
        self.eta_nominal = eta_nominal
        self.r_target = r_target

    def validate_features(self, df_or_dict: Union[dict, pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Validates feature schema and returns 2D numpy array with exact 73 columns.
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
        Theoretical maximum at P_risk=0 is 81.30 hours.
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

    def predict_batch(self, df_or_dict: Union[dict, pd.DataFrame, np.ndarray]) -> Dict[str, Any]:
        """
        Batch prediction returning risk, severity, health index, defect stages, and CBM intervals.
        """
        X = self.validate_features(df_or_dict)
        if self.risk_booster is None or self.severity_booster is None:
            raise RuntimeError("Vibration model unavailable. No diagnosis issued.")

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

    def explain_sample(self, sample_dict_or_array: Union[dict, pd.DataFrame, np.ndarray], top_k: int = 5) -> Dict[str, Any]:
        """
        Computes exact TreeSHAP attributions using LightGBM native C++ pred_contrib.
        Verifies mathematical additivity: sum(SHAP) + base_margin == raw_score.
        """
        X = self.validate_features(sample_dict_or_array)
        if self.risk_booster is None:
            raise RuntimeError("Cannot explain a missing model")

        contrib_clf = self.risk_booster.predict(X, pred_contrib=True)[0]
        feature_shap_risk = contrib_clf[:-1]
        base_risk = float(contrib_clf[-1])

        feature_shap_sev = None
        base_sev = 0.0
        if self.severity_booster is not None:
            contrib_sev = self.severity_booster.predict(X, pred_contrib=True)[0]
            feature_shap_sev = contrib_sev[:-1]
            base_sev = float(contrib_sev[-1])

        ranked_indices = np.argsort(np.abs(feature_shap_risk))[::-1][:top_k]
        top_features = []
        for idx in ranked_indices:
            feat_name = self.feature_names[idx]
            val = float(X[0, idx])
            shap_val = float(feature_shap_risk[idx])
            shap_sev = float(feature_shap_sev[idx]) if feature_shap_sev is not None else 0.0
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

    def predict_sample(self, sample_dict: dict, asset_id: str = "CONVEYOR_MOTOR_01", include_xai: bool = True) -> Dict[str, Any]:
        """
        Single-sample prediction returning structured diagnostic assessment dictionary.
        Action 4.1: Reframed from synthetic continuous RUL to diagnostic pitting severity stages.
        """
        batch_res = self.predict_batch(sample_dict)
        p_risk = float(batch_res["p_risk"][0])
        sev = float(batch_res["predicted_severity"][0])
        hi = float(batch_res["health_index"][0])
        cbm_hrs = float(batch_res["cbm_interval_hours"][0])
        defect_stage = batch_res["defect_stages"][0]
        defect_desc = batch_res["defect_descriptions"][0]
        tier = batch_res["action_tiers"][0]
        detail = batch_res["action_details"][0]

        shutdown = bool("IMMEDIATE" in tier or p_risk > 0.85 or sev >= 6.0)

        res = {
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
                "continuous_health_index": round(hi, 3),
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
                "continuous_health_index": round(hi, 3),
                "dynamic_cbm_interval_hours": round(cbm_hrs, 2),
                "cbm_interval_demarcation": "Theoretical Weibull reliability inspection horizon (eta_0=200h, beta=2.5, R=0.90 ceiling 81.30h), decoupled from continuous wear RUL",
                "target_reliability": self.r_target
            },
            "maintenance_action_plan": {
                "action_tier": tier,
                "defect_stage": defect_stage,
                "action_guidance": detail,
                "action_recommendation": detail,
                "shutdown_required": shutdown
            }
        }
        if include_xai:
            res["explanation"] = self.explain_sample(sample_dict, top_k=5)
        return res


# Global singleton instance
_GLOBAL_ENGINE: Optional[VibrationCBMInferenceEngine] = None

def get_vibration_engine() -> VibrationCBMInferenceEngine:
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is None:
        _GLOBAL_ENGINE = VibrationCBMInferenceEngine()
    return _GLOBAL_ENGINE


def compute_cbm_interval(p_risk: float, eta_0: float = ETA_NOMINAL_HOURS, beta: float = WEIBULL_BETA, r_target: float = RELIABILITY_TARGET) -> float:
    return get_vibration_engine().compute_cbm_interval(p_risk)


def classify_motor_vibration(features_dict: Dict[str, float]) -> Dict[str, Any]:
    engine = get_vibration_engine()
    res = engine.predict_sample(features_dict, include_xai=True)
    diag = res["diagnostic_assessment"]
    prog = res["cbm_prognostic_assessment"]
    plan = res["maintenance_action_plan"]
    xai = res.get("explanation", {})

    # Map tier to status state
    state = 'NORMAL'
    if 'IMMEDIATE' in plan['action_tier'] or diag['defect_stage'] == 'Severe Spalling':
        state = 'CRITICAL'
    elif 'PLANNED' in plan['action_tier'] or diag['defect_stage'] == 'Moderate Pitting':
        state = 'WARNING'
    elif 'MONITOR' in plan['action_tier'] or diag['defect_stage'] == 'Incipient Pitting':
        state = 'WATCH'

    return {
        'model_type': 'PHM2023_VIBRATION_CBM',
        'status': state,
        'defect_stage': diag['defect_stage'],
        'defect_description': diag['defect_description'],
        'prognostic_status': diag['prognostic_status'],
        'prognostic_demarcation': diag['prognostic_demarcation'],
        'failure_risk_pct': round(diag['failure_risk_probability'] * 100.0, 1),
        'failure_risk_raw': diag['failure_risk_probability'],
        'predicted_severity': diag['severity_score'],
        'health_index': diag['continuous_health_index'],
        'cbm_interval_hours': prog['dynamic_cbm_interval_hours'],
        'action_tier': plan['action_tier'],
        'action_plan': plan['action_guidance'],
        'shutdown_required': plan['shutdown_required'],
        'top_xai': xai.get('top_features', []),
        'dominant_features': [f['feature'] for f in xai.get('top_features', [])] if xai.get('top_features') else ['amag_rms', 'ax_rms', 'gear_mesh_freq', 'ay_peak']
    }


def explain_vibration_sample(features_dict: Dict[str, float], top_k: int = 5) -> List[Dict[str, Any]]:
    engine = get_vibration_engine()
    exp = engine.explain_sample(features_dict, top_k=top_k)
    return exp.get('top_features', [])


def get_vibration_cbm_summary() -> Dict[str, Any]:
    env_models = os.environ.get('SMARTMINE_MODELS_DIR', '').strip()
    candidates = [
        Path(env_models) / 'predictive_maintenance' / 'phm_vibration_2023' / 'tables' if env_models else None,
        BASE_DIR.parent.parent / 'models' / 'predictive_maintenance' / 'phm_vibration_2023' / 'tables',
        BASE_DIR / 'models' / 'predictive_maintenance' / 'phm_vibration_2023' / 'tables',
    ]
    base_tables = next((p for p in candidates if p is not None and p.exists()), BASE_DIR / 'models' / 'predictive_maintenance' / 'phm_vibration_2023' / 'tables')
    metrics = []
    recommendations = []
    importance = []

    m_path = base_tables / 'cbm_model_metrics.csv'
    if m_path.exists():
        metrics = pd.read_csv(m_path).to_dict(orient='records')

    r_path = base_tables / 'cbm_schedule_recommendations.csv'
    if r_path.exists():
        recommendations = pd.read_csv(r_path).to_dict(orient='records')

    i_path = base_tables / 'vibration_feature_importance.csv'
    if i_path.exists():
        df_imp = pd.read_csv(i_path)
        if 'Importance_Split' in df_imp.columns and 'Importance' not in df_imp.columns:
            df_imp['Importance'] = df_imp['Importance_Split']
        importance = df_imp.to_dict(orient='records')

    return {
        'metrics': metrics,
        'recommendations': recommendations,
        'importance': importance[:10]
    }
