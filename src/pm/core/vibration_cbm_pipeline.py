from scipy import stats
from scipy.signal import welch
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
import lightgbm as lgb

from src.pm.core.base import BasePMPipeline

# Weibull CBM Default Parameters
WEIBULL_BETA = 2.5
ETA_NOMINAL_HOURS = 200.0
RELIABILITY_TARGET = 0.90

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


class VibrationFeatureExtractor(BaseEstimator, TransformerMixin):
    """Vectorized extractor computing 73 triaxial vibration, magnitude, and tachometer features."""

    def __init__(self, fs: float = 20480.0):
        self.fs = fs
        self.feature_names = list(VIBRATION_FEATURE_NAMES_73)

    def fit(self, X: Any, y: Any = None):
        return self

    def _extract_axis(self, sig, prefix="ax"):
        """Extract time-domain and frequency-domain statistics for a single signal."""
        N = len(sig)
        mean_val = float(np.mean(sig))
        std_val = float(np.std(sig))
        rms_val = float(np.sqrt(np.mean(sig**2)))
        peak_val = float(np.max(np.abs(sig)))
        p2p_val = float(np.max(sig) - np.min(sig))
        abs_mean = float(np.mean(np.abs(sig)))
        root_amp = float(np.mean(np.sqrt(np.abs(sig))) ** 2)

        kurt_val = float(stats.kurtosis(sig, fisher=True))
        skew_val = float(stats.skew(sig))

        # Non-dimensional shape factors
        crest_factor = peak_val / (rms_val + 1e-9)
        shape_factor = rms_val / (abs_mean + 1e-9)
        impulse_factor = peak_val / (abs_mean + 1e-9)
        margin_factor = peak_val / (root_amp + 1e-9)

        # Frequency domain via Welch PSD
        nperseg = min(1024, N)
        freqs, psd = welch(sig, fs=self.fs, nperseg=nperseg)
        total_psd = np.sum(psd) + 1e-12

        spectral_centroid = float(np.sum(freqs * psd) / total_psd)
        spectral_spread = float(np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * psd) / total_psd))

        # Spectral energy in critical mechanical vibration bands
        low_band_mask = (freqs >= 0) & (freqs <= 500)
        mid_band_mask = (freqs > 500) & (freqs <= 3000)
        high_band_mask = (freqs > 3000) & (freqs <= 10000)

        e_low = float(np.sum(psd[low_band_mask]))
        e_mid = float(np.sum(psd[mid_band_mask]))
        e_high = float(np.sum(psd[high_band_mask]))
        e_ratio_high_low = e_high / (e_low + 1e-9)

        return {
            f"{prefix}_mean": mean_val,
            f"{prefix}_std": std_val,
            f"{prefix}_rms": rms_val,
            f"{prefix}_peak": peak_val,
            f"{prefix}_p2p": p2p_val,
            f"{prefix}_kurtosis": kurt_val,
            f"{prefix}_skewness": skew_val,
            f"{prefix}_crest_factor": crest_factor,
            f"{prefix}_shape_factor": shape_factor,
            f"{prefix}_impulse_factor": impulse_factor,
            f"{prefix}_margin_factor": margin_factor,
            f"{prefix}_spec_centroid": spectral_centroid,
            f"{prefix}_spec_spread": spectral_spread,
            f"{prefix}_energy_low": e_low,
            f"{prefix}_energy_mid": e_mid,
            f"{prefix}_energy_high": e_high,
            f"{prefix}_energy_ratio_hl": e_ratio_high_low,
        }

    def transform(self, data: Dict[str, Any]) -> pd.DataFrame:
        required = ("ax", "ay", "az", "tach", "speed_rpm", "load_N")
        if set(required).difference(data):
            raise ValueError("Missing vibration, tachometer, speed or load input")
        axes = [np.asarray(data[k], dtype=np.float32) for k in required[:4]]
        if len({a.shape for a in axes}) != 1 or any(a.ndim != 1 or not np.isfinite(a).all() for a in axes):
            raise ValueError("Expected four finite aligned signals")
        ax, ay, az, tach = axes
        row = {k: float(data[k]) for k in required[4:]}
        for k, a in zip(("ax","ay","az","amag"), (ax,ay,az,np.sqrt(ax**2+ay**2+az**2))):
            row.update(self._extract_axis(a,k))
        count = int(np.sum(np.diff((tach > .5).astype(np.int8)) == 1))
        rpm = count / (len(tach) / self.fs) * 60
        row.update(tach_pulse_count=count, tach_est_speed_rpm=rpm, gear_mesh_freq=rpm/60*40)
        if not np.isfinite(list(row.values())).all():
            raise ValueError("Invalid vibration descriptors")
        return pd.DataFrame([row])[self.feature_names]


class VibrationCBMPipeline(BasePMPipeline):
    """Production transformer pipeline for Vibration CBM, fault detection, and Weibull maintenance scheduling."""

    def __init__(self, risk_classifier=None, severity_regressor=None, imputer=None):
        super().__init__()
        self.risk_classifier = risk_classifier
        self.severity_regressor = severity_regressor
        self.imputer = imputer or SimpleImputer(strategy="median")
        self.feature_extractor = VibrationFeatureExtractor()
        self.feature_names = list(VIBRATION_FEATURE_NAMES_73)

        self.beta = WEIBULL_BETA
        self.eta_nominal = ETA_NOMINAL_HOURS
        self.r_target = RELIABILITY_TARGET

    def fit(self, X: Any, y: Any = None):
        """Fits feature imputer, risk classifier, and degradation severity regressor."""
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        elif isinstance(X, (str, Path)):
            p = Path(X)
            if p.is_file():
                df = pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)
            elif p.is_dir():
                pq_path = p / "phm_vibration_features.parquet"
                if pq_path.exists():
                    df = pd.read_parquet(pq_path)
                else:
                    from src.config import VIBRATION_FEATURES_PARQUET
                    fallback = VIBRATION_FEATURES_PARQUET
                    if fallback.exists():
                        df = pd.read_parquet(fallback)
                    else:
                        raise FileNotFoundError(f"Vibration feature dataset not found at {p}")
            else:
                raise FileNotFoundError(f"Vibration dataset path does not exist: {p}")
        else:
            raise TypeError(f"Unsupported input type for fit: {type(X)}")

        if set(self.feature_names).difference(df.columns):
            raise ValueError("Incomplete training schema")

        X_mat = df[self.feature_names].values
        y_risk = df["is_faulty"].values if "is_faulty" in df.columns else (y[0] if isinstance(y, (list, tuple)) else y)
        y_sev = df["severity_level"].values.astype(float) if "severity_level" in df.columns else (y[1] if isinstance(y, (list, tuple)) else y)

        X_imp = self.imputer.fit_transform(X_mat)

        self.risk_classifier = lgb.LGBMClassifier(
            n_estimators=100,
            num_leaves=31,
            learning_rate=0.05,
            reg_lambda=1.5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        self.risk_classifier.fit(X_imp, y_risk)

        self.severity_regressor = lgb.LGBMRegressor(
            n_estimators=100,
            num_leaves=31,
            learning_rate=0.05,
            reg_lambda=1.5,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        self.severity_regressor.fit(X_imp, y_sev)

        self.is_fitted = True
        return self

    def predict_test_dataset(self, test_path_or_df: Any = None) -> pd.DataFrame:
        """
        Generates official predictions on the held-out PHM 2023 Testing Dataset
        (800 blind vibration bursts across 18 speeds & 6 loads), NOT by partitioning training data.
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before testing.")

        if test_path_or_df is None:
            from src.config import VIBRATION_TEST_FEATURES_PARQUET
            test_pq = VIBRATION_TEST_FEATURES_PARQUET
            if not test_pq.exists():
                raise FileNotFoundError(f"Official test dataset not found at: {test_pq}")
            test_df = pd.read_parquet(test_pq)
        elif isinstance(test_path_or_df, (str, Path)):
            p = Path(test_path_or_df)
            test_df = pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)
        elif isinstance(test_path_or_df, pd.DataFrame):
            test_df = test_path_or_df.copy()
        else:
            raise TypeError(f"Unsupported test data type: {type(test_path_or_df)}")

        # Ensure all 73 features exist
        for col in self.feature_names:
            if col not in test_df.columns:
                test_df[col] = np.nan

        X_test = test_df[self.feature_names].values
        X_test_imp = self.imputer.transform(X_test)

        risk_probs = self.risk_classifier.predict_proba(X_test_imp)[:, 1]
        sev_preds = np.clip(self.severity_regressor.predict(X_test_imp), 0.0, 10.0)
        health_indices = np.clip(1.0 - (sev_preds / 10.0), 0.0, 1.0)

        # Dynamic Weibull intervals targeting R=0.90
        cbm_intervals = [
            float(max(10.0, self.eta_nominal * (1.0 - 0.75 * p)) * ((-np.log(self.r_target)) ** (1.0 / self.beta)))
            for p in risk_probs
        ]

        res = pd.DataFrame({
            "file_name": test_df["file_name"] if "file_name" in test_df.columns else [f"test_{i}.txt" for i in range(len(test_df))],
            "test_id": test_df["test_id"] if "test_id" in test_df.columns else np.arange(len(test_df)),
            "op_condition": test_df["op_condition"] if "op_condition" in test_df.columns else "Unknown",
            "speed_rpm": test_df["speed_rpm"] if "speed_rpm" in test_df.columns else 1500.0,
            "load_N": test_df["load_N"] if "load_N" in test_df.columns else 1000.0,
            "failure_risk_probability": risk_probs,
            "predicted_severity": sev_preds,
            "health_index": health_indices,
            "cbm_interval_hours": cbm_intervals
        })
        return res

    def validate_input(self, raw_data: Any) -> Dict[str, Any]:
        if raw_data is None:
            raise ValueError("Input data cannot be None")

        # Tabular feature vector input
        if isinstance(raw_data, dict) and all(k in raw_data for k in ["ax_rms", "ay_rms", "az_rms"]):
            return {"type": "tabular", "data": raw_data}

        # Raw triaxial signal dictionary
        if isinstance(raw_data, dict) and any(k in raw_data for k in ["ax", "ay", "az"]):
            for ch in ["ax", "ay", "az"]:
                if ch not in raw_data:
                    raise ValueError(f"Missing required acceleration channel: '{ch}'")
                arr = raw_data[ch]
                if not isinstance(arr, (list, np.ndarray, pd.Series)):
                    raise TypeError(f"Channel '{ch}' must be list or numpy array, got {type(arr)}")
                if len(arr) < 50:
                    raise ValueError(f"Channel '{ch}' contains {len(arr)} samples, minimum is 50")
            return {"type": "signal", "data": raw_data}

        if isinstance(raw_data, pd.DataFrame):
            return {"type": "dataframe", "data": raw_data}

        raise ValueError("Invalid input: expected triaxial vibration dictionary or 73-feature tabular data")

    def clean_and_impute(self, validated_data: Dict[str, Any]) -> Dict[str, Any]:
        v_type = validated_data["type"]
        raw = validated_data["data"]

        if v_type == "signal":
            cleaned = {}
            for ch in ["ax", "ay", "az"]:
                arr = np.asarray(raw[ch], dtype=np.float64).copy()
                nans = np.isnan(arr)
                if nans.any():
                    idx = np.arange(len(arr))
                    arr[nans] = np.interp(idx[nans], idx[~nans], arr[~nans])
                cleaned[ch] = arr
            if "tach" in raw:
                cleaned["tach"] = np.asarray(raw["tach"], dtype=np.float64)
            for k in ["speed_rpm", "load_N"]:
                if k in raw:
                    cleaned[k] = raw[k]
            return {"type": "signal", "data": cleaned}

        return validated_data

    def extract_features(self, cleaned_data: Dict[str, Any]) -> pd.DataFrame:
        v_type = cleaned_data["type"]
        data = cleaned_data["data"]

        if v_type == "signal":
            return self.feature_extractor.transform(data)

        if v_type == "tabular":
            df = pd.DataFrame([data])
            missing = set(self.feature_names).difference(df.columns)
            if missing or len(df) != 1 or not df.columns.is_unique:
                raise ValueError("Expected one complete feature row")
            X = df[self.feature_names].to_numpy(dtype=float)
            if not np.isfinite(X).all():
                raise ValueError("Nonfinite feature row")
            if hasattr(self.imputer, "statistics_"):
                X = self.imputer.transform(X)
            return pd.DataFrame(X, columns=self.feature_names)

        if v_type == "dataframe":
            df = data.copy()
            missing = set(self.feature_names).difference(df.columns)
            if missing or len(df) != 1 or not df.columns.is_unique:
                raise ValueError("Expected one complete feature row")
            X = df[self.feature_names].to_numpy(dtype=float)
            if not np.isfinite(X).all():
                raise ValueError("Nonfinite feature row")
            if hasattr(self.imputer, "statistics_"):
                X = self.imputer.transform(X)
            return pd.DataFrame(X, columns=self.feature_names)

        raise ValueError(f"Unknown data type: {v_type}")

    def _compute_weibull_cbm_lead_time(self, risk_prob: float, severity: float) -> Tuple[float, str]:
        """Calculates dynamic CBM maintenance interval using Weibull hazard scaling."""
        # Scale characteristic life eta downward based on degradation severity and risk
        degradation_factor = 1.0 + (1.5 * severity) + (2.0 * risk_prob)
        eta_eff = max(10.0, self.eta_nominal / degradation_factor)

        # Time corresponding to 90% target reliability: R(t) = exp(-(t/eta)^beta) = 0.90
        # t = eta * (-ln(0.90))^(1/beta)
        cbm_hours = float(eta_eff * ((-np.log(self.r_target)) ** (1.0 / self.beta)))

        if severity >= 6.0 or risk_prob >= 0.75:
            tier = "TIER-4: IMMEDIATE INTERVENTION"
        elif severity >= 3.5 or risk_prob >= 0.50:
            tier = "TIER-3: SCHEDULED OVERHAUL"
        elif severity >= 1.5 or risk_prob >= 0.25:
            tier = "TIER-2: PLANNED INSPECTION"
        else:
            tier = "TIER-1: NORMAL OPERATION"

        return round(cbm_hours, 1), tier

    def predict_internal(self, features: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        if self.risk_classifier is None:
            raise RuntimeError("Vibration CBM risk classifier is not fitted.")

        X = features[self.feature_names].values

        # Risk Classification
        if hasattr(self.risk_classifier, "predict_proba"):
            risk_prob = float(self.risk_classifier.predict_proba(X)[0, 1])
        elif hasattr(self.risk_classifier, "predict"):
            preds = self.risk_classifier.predict(X)
            risk_prob = float(preds[0]) if preds.ndim == 1 or preds.shape[1] == 1 else float(preds[0, 1])
        else:
            raise RuntimeError("Risk classifier unavailable")

        # Severity Estimation
        if self.severity_regressor is not None:
            sev_pred = self.severity_regressor.predict(X)
            severity = float(np.clip(sev_pred[0] if np.ndim(sev_pred) > 0 else sev_pred, 0.0, 10.0))
        else:
            raise RuntimeError("Severity model unavailable")

        cbm_hours, tier = self._compute_weibull_cbm_lead_time(risk_prob, severity)
        alert_level = "Normal" if "TIER-1" in tier else "Watch" if "TIER-2" in tier else "Critical"

        return {
            "risk_score": round(risk_prob, 4),
            "degradation_severity": round(severity, 2),
            "cbm_interval_hours": cbm_hours,
            "tier": tier,
            "alert_level": alert_level,
            "features_df": features
        }

    def format_output(self, raw_data: Any, inference_res: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "module": "vibration_cbm",
            "machinery": "45kW Drivetrain & Reducer Assembly",
            "status": "success",
            "risk_score": inference_res["risk_score"],
            "degradation_severity": inference_res["degradation_severity"],
            "cbm_interval_hours": inference_res["cbm_interval_hours"],
            "tier": inference_res["tier"],
            "alert_level": inference_res["alert_level"],
            "is_anomaly": inference_res["alert_level"] != "Normal"
        }
