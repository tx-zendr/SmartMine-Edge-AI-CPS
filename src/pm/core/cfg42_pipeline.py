import collections
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.pm.core.base import BasePMPipeline

# CFG-42 Regime Definitions
REGIME_SHUTDOWN = "Shutdown"
REGIME_IDLE = "Idle_Startup"
REGIME_LOW_LOAD = "Low_Load"
REGIME_NORMAL = "Normal_Production"
REGIME_HEAVY_LOAD = "Heavy_Load"

# State Labels
STATE_NORMAL = "Normal"
STATE_WATCH = "Watch"
STATE_WARNING = "Warning"
STATE_HIGH = "High"

# CDS Feature Weights
WEIGHT_VIBRATION = 0.5
WEIGHT_TEMP_SOLID = 0.3
WEIGHT_DTEMP = 0.2

# Calibrated Clean Baseline Huber Expected Values & MAD Scales
HUBER_BASELINES = {
    REGIME_SHUTDOWN: {
        "mu_vib": 0.08, "mad_vib": 0.04,
        "mu_ts": 24.5, "mad_ts": 2.1,
        "mu_dt": 0.5, "mad_dt": 0.3
    },
    REGIME_IDLE: {
        "mu_vib": 0.45, "mad_vib": 0.12,
        "mu_ts": 32.0, "mad_ts": 3.0,
        "mu_dt": 1.2, "mad_dt": 0.6
    },
    REGIME_LOW_LOAD: {
        "mu_vib": 0.72, "mad_vib": 0.18,
        "mu_ts": 41.5, "mad_ts": 3.8,
        "mu_dt": 2.4, "mad_dt": 0.9
    },
    REGIME_NORMAL: {
        "mu_vib": 0.95, "mad_vib": 0.22,
        "mu_ts": 52.8, "mad_ts": 4.5,
        "mu_dt": 3.8, "mad_dt": 1.1
    },
    REGIME_HEAVY_LOAD: {
        "mu_vib": 1.35, "mad_vib": 0.30,
        "mu_ts": 63.2, "mad_ts": 5.2,
        "mu_dt": 5.6, "mad_dt": 1.4
    }
}


class CFG42Pipeline(BasePMPipeline):
    """Production transformer pipeline for Sulzer CFG-42 continuous centrifuge monitoring."""

    def __init__(self, persistence_window: int = 15):
        super().__init__()
        self.persistence_window = persistence_window
        self.history_buffer = collections.deque(maxlen=persistence_window)
        self.baselines = dict(HUBER_BASELINES)

    def fit(self, X: Any, y: Any = None):
        """Fits regime-conditioned median location and MAD scale baselines from raw SCADA dataset."""
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        elif isinstance(X, (str, Path)):
            p = Path(X)
            if p.is_dir():
                csv_path = p / "CFG_42_EDS_Data_clean.csv"
                if not csv_path.exists():
                    csv_path = p / "cfg42" / "CFG_42_EDS_Data_clean.csv"
                if not csv_path.exists():
                    raise FileNotFoundError(f"CFG-42 raw CSV not found in {p}")
                df = pd.read_csv(csv_path)
            elif p.is_file():
                df = pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)
            else:
                raise FileNotFoundError(f"CFG-42 path does not exist: {p}")
        else:
            raise TypeError(f"Unsupported input type for CFG42Pipeline fit: {type(X)}")

        cols = ["Torque", "Vibration", "Bearing_Temp_SolidEnd", "Bearing_Temp_LiquidEnd"]
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=cols)
        df["Delta_Temp"] = (df["Bearing_Temp_SolidEnd"] - df["Bearing_Temp_LiquidEnd"]).abs()

        conditions = [
            (df["Torque"] < 1.0) | (df["Vibration"] < 0.2),
            (df["Torque"] < 15.0),
            (df["Torque"] < 35.0),
            (df["Torque"] < 65.0)
        ]
        choices = [REGIME_SHUTDOWN, REGIME_IDLE, REGIME_LOW_LOAD, REGIME_NORMAL]
        df["Regime"] = np.select(conditions, choices, default=REGIME_HEAVY_LOAD)

        self.baselines = {}
        self.history_buffer.clear()
        for regime in [REGIME_SHUTDOWN, REGIME_IDLE, REGIME_LOW_LOAD, REGIME_NORMAL, REGIME_HEAVY_LOAD]:
            sub = df[df["Regime"] == regime]
            if len(sub) >= 10:
                v = sub["Vibration"].values
                ts = sub["Bearing_Temp_SolidEnd"].values
                dt = sub["Delta_Temp"].values

                mu_v = float(np.median(v))
                mad_v = max(1e-4, float(1.4826 * np.median(np.abs(v - mu_v))))

                mu_ts = float(np.median(ts))
                mad_ts = max(1e-4, float(1.4826 * np.median(np.abs(ts - mu_ts))))

                mu_dt = float(np.median(dt))
                mad_dt = max(1e-4, float(1.4826 * np.median(np.abs(dt - mu_dt))))

                self.baselines[regime] = {
                    "mu_vib": round(mu_v, 4), "mad_vib": round(mad_v, 4),
                    "mu_ts": round(mu_ts, 4), "mad_ts": round(mad_ts, 4),
                    "mu_dt": round(mu_dt, 4), "mad_dt": round(mad_dt, 4)
                }

        self.is_fitted = True
        return self

    def validate_input(self, raw_data: Any) -> Dict[str, Any]:
        if raw_data is None:
            raise ValueError("Input data cannot be None")

        if isinstance(raw_data, dict):
            # Check required sensor keys
            req_keys = ["Torque", "Vibration", "Bearing_Temp_SolidEnd", "Bearing_Temp_LiquidEnd"]
            for k in req_keys:
                if k not in raw_data:
                    raise ValueError(f"Missing required SCADA sensor channel: '{k}'")
            return {"type": "dict", "data": raw_data}

        if isinstance(raw_data, pd.DataFrame):
            return {"type": "dataframe", "data": raw_data}

        raise ValueError("Invalid input: expected SCADA dictionary or DataFrame")

    def clean_and_impute(self, validated_data: Dict[str, Any]) -> Dict[str, Any]:
        raw = validated_data["data"]
        if validated_data["type"] == "dict":
            cleaned = {}
            for k in ["Torque", "Vibration", "Bearing_Temp_SolidEnd", "Bearing_Temp_LiquidEnd"]:
                v = float(raw[k])
                if not np.isfinite(v):
                    raise ValueError(f"Sensor '{k}' has nonfinite value")
                cleaned[k] = v
            return {"type": "dict", "data": cleaned}
        return validated_data

    def _determine_regime(self, torque: float, vibration: float) -> str:
        if torque < 1.0 or vibration < 0.2:
            return REGIME_SHUTDOWN
        if torque < 15.0:
            return REGIME_IDLE
        if torque < 35.0:
            return REGIME_LOW_LOAD
        if torque < 65.0:
            return REGIME_NORMAL
        return REGIME_HEAVY_LOAD

    def extract_features(self, cleaned_data: Dict[str, Any]) -> pd.DataFrame:
        data = cleaned_data["data"]
        torque = data["Torque"]
        vib = data["Vibration"]
        ts = data["Bearing_Temp_SolidEnd"]
        tl = data["Bearing_Temp_LiquidEnd"]
        dtemp = abs(ts - tl)

        regime = self._determine_regime(torque, vib)
        if regime not in self.baselines:
            raise ValueError("No fitted baseline for this regime")
        b = self.baselines[regime]

        # Robust Z-scores using Huber location and MAD scale
        zv = max(0.0, (vib - b["mu_vib"]) / max(1e-4, b["mad_vib"]))
        zts = max(0.0, (ts - b["mu_ts"]) / max(1e-4, b["mad_ts"]))
        zdt = max(0.0, (dtemp - b["mu_dt"]) / max(1e-4, b["mad_dt"]))

        # Composite Deviation Score
        cds_sq = (WEIGHT_VIBRATION * (zv ** 2)) + (WEIGHT_TEMP_SOLID * (zts ** 2)) + (WEIGHT_DTEMP * (zdt ** 2))
        cds = float(np.sqrt(cds_sq))

        row = {
            "Torque": torque, "Vibration": vib,
            "Bearing_Temp_SolidEnd": ts, "Bearing_Temp_LiquidEnd": tl,
            "Delta_Temp": dtemp, "Regime": regime,
            "Z_Vibration": zv, "Z_Temp_Solid": zts, "Z_Delta_Temp": zdt,
            "CDS": cds
        }
        return pd.DataFrame([row])

    def predict_internal(self, features: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        row = features.iloc[0]
        cds = float(row["CDS"])
        regime = str(row["Regime"])

        # Update causal persistence buffer
        self.history_buffer.append(cds)
        cds_15m = float(np.median(self.history_buffer))

        # Determine threshold state
        if regime == REGIME_SHUTDOWN:
            state = "Shutdown"
            alert_level = "Normal"
        elif cds_15m >= 7.0:
            state = STATE_HIGH
            alert_level = "Critical"
        elif cds_15m >= 4.0:
            state = STATE_WARNING
            alert_level = "Critical"
        elif cds_15m >= 2.5:
            state = STATE_WATCH
            alert_level = "Watch"
        else:
            state = STATE_NORMAL
            alert_level = "Normal"

        return {
            "state": state,
            "alert_level": alert_level,
            "regime": regime,
            "cds": round(cds, 3),
            "cds_15m": round(cds_15m, 3),
            "z_scores": {
                "vibration": round(float(row["Z_Vibration"]), 2),
                "temp_solid": round(float(row["Z_Temp_Solid"]), 2),
                "delta_temp": round(float(row["Z_Delta_Temp"]), 2)
            },
            "features_df": features
        }

    def format_output(self, raw_data: Any, inference_res: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "module": "cfg42",
            "machinery": "Sulzer CFG-42 Industrial Dewatering Centrifuge",
            "status": "success",
            "state": inference_res["state"],
            "regime": inference_res["regime"],
            "cds": inference_res["cds"],
            "cds_15m": inference_res["cds_15m"],
            "alert_level": inference_res["alert_level"],
            "z_scores": inference_res["z_scores"],
            "is_anomaly": inference_res["alert_level"] != "Normal"
        }
