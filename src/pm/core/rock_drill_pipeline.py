import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

from src.pm.core.base import BasePMPipeline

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

ALERT_LEVEL_MAP = {
    "NF_NoFault": "Normal",
    "T_ThickerDrillSteel": "Watch",
    "A_ASealMissing": "Watch",
    "B_BSealMissing": "Watch",
    "R_DamagedReturnAccum": "Critical",
    "S_LongerDrillSteel": "Watch",
    "D_DamperOrificeLarger": "Critical",
    "Q_LowDamperFlow": "Critical",
    "V_ValveWearFlat": "Critical",
    "O_ControlOutletOrificeLarger": "Watch",
    "C_LowChargeHPAccum": "Critical"
}


class RockDrillFeatureExtractor(BaseEstimator, TransformerMixin):
    """Vectorized feature extractor computing 54 statistical/spectral features from 50 kHz pressures."""

    def __init__(self, fs: float = 50000.0):
        self.fs = fs
        self.feature_names = list(FEATURE_NAMES_54)

    def fit(self, X: Any, y: Any = None):
        return self

    def _extract_channel(self, sig: np.ndarray, prefix: str) -> Dict[str, float]:
        n = len(sig)
        mean_v = float(np.mean(sig))
        diff = sig - mean_v
        var_v = float(np.mean(diff ** 2))
        std_v = float(np.sqrt(var_v))
        rms_v = float(np.sqrt(np.mean(sig ** 2)))
        min_v = float(np.min(sig))
        max_v = float(np.max(sig))
        ptp_v = max_v - min_v
        median_v = float(np.median(sig))

        m3 = float(np.mean(diff ** 3))
        m4 = float(np.mean(diff ** 4))
        skew_v = m3 / (std_v ** 3 + 1e-8)
        kurt_v = (m4 / (var_v ** 2 + 1e-8)) - 3.0
        crest_v = max(abs(min_v), abs(max_v)) / (rms_v + 1e-8)
        shape_v = rms_v / (float(np.mean(np.abs(sig))) + 1e-8)

        # FFT power spectral bands
        fft_v = np.abs(np.fft.rfft(sig))
        freqs = np.fft.rfftfreq(n, d=1.0 / self.fs)
        pwr = fft_v ** 2
        total_pwr = np.sum(pwr) + 1e-12

        dom_freq = float(freqs[1 + np.argmax(fft_v[1:])]) if len(freqs) > 0 else 0.0
        centroid = float(np.sum(freqs * pwr) / total_pwr)
        bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * pwr) / total_pwr))

        # 4 distinct frequency bands
        band_0_2k = float(np.sum(pwr[(freqs >= 0) & (freqs < 2000)]) / total_pwr)
        band_2_5k = float(np.sum(pwr[(freqs >= 2000) & (freqs < 5000)]) / total_pwr)
        band_5_10k = float(np.sum(pwr[(freqs >= 5000) & (freqs < 10000)]) / total_pwr)
        band_10_25k = float(np.sum(pwr[(freqs >= 10000) & (freqs <= 25000)]) / total_pwr)

        return {
            f"{prefix}_mean": mean_v, f"{prefix}_std": std_v, f"{prefix}_rms": rms_v,
            f"{prefix}_min": min_v, f"{prefix}_max": max_v, f"{prefix}_ptp": ptp_v,
            f"{prefix}_median": median_v, f"{prefix}_skew": skew_v, f"{prefix}_kurt": kurt_v,
            f"{prefix}_crest": crest_v, f"{prefix}_shape": shape_v,
            f"{prefix}_dom_freq": dom_freq, f"{prefix}_spec_centroid": centroid,
            f"{prefix}_spec_bandwidth": bandwidth,
            f"{prefix}_band_0_2k": band_0_2k, f"{prefix}_band_2_5k": band_2_5k,
            f"{prefix}_band_5_10k": band_5_10k, f"{prefix}_band_10_25k": band_10_25k
        }

    def transform(self, data: Dict[str, Any]) -> pd.DataFrame:
        row = {}
        for ch in ["pin", "pdmp", "po"]:
            sig = np.asarray(data[ch], dtype=np.float64)
            row.update(self._extract_channel(sig, ch))
        return pd.DataFrame([row])[self.feature_names]


class RockDrillPipeline(BasePMPipeline):
    """End-to-end production transformer pipeline for Rock Drill hydraulic fault diagnostics."""

    def __init__(self, classifier=None, imputer=None, label_encoder=None):
        super().__init__()
        self.classifier = classifier
        self.imputer = imputer or SimpleImputer(strategy="median")
        self.label_encoder = label_encoder or LabelEncoder()
        self.feature_extractor = RockDrillFeatureExtractor()
        self.feature_names = list(FEATURE_NAMES_54)

    def fit(self, X: Any, y: Any = None):
        """Fits imputer, label encoder, and regularized LightGBM classifier."""
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        elif isinstance(X, (str, Path)):
            p = Path(X)
            if p.is_file():
                df = pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)
            elif p.is_dir():
                pq_path = p / "phm_rock_drill_features.parquet"
                if pq_path.exists():
                    df = pd.read_parquet(pq_path)
                else:
                    from src.config import ROCK_DRILL_FEATURES_PARQUET
                    fallback = ROCK_DRILL_FEATURES_PARQUET
                    if fallback.exists():
                        df = pd.read_parquet(fallback)
                    else:
                        raise FileNotFoundError(f"Rock drill feature dataset not found at {p}")
            else:
                raise FileNotFoundError(f"Rock drill dataset path does not exist: {p}")
        else:
            raise TypeError(f"Unsupported input type for fit: {type(X)}")

        X_mat = df[self.feature_names].values
        if y is None:
            if "fault_name" in df.columns:
                y_raw = df["fault_name"].values
            elif "fault_label" in df.columns:
                y_raw = df["fault_label"].values
            else:
                raise ValueError("Target column 'fault_name' or 'fault_label' not found.")
        else:
            y_raw = y

        y_enc = self.label_encoder.fit_transform(y_raw)
        X_imp = self.imputer.fit_transform(X_mat)

        self.classifier = lgb.LGBMClassifier(
            n_estimators=100,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        self.classifier.fit(X_imp, y_enc)
        self.is_fitted = True
        return self

    def validate_on_heldout_dataset(self, val_path_or_df: Any = None) -> Dict[str, Any]:
        """
        Evaluates the model against the official held-out PHM 2022 Validation Dataset
        (Units 7 & 8: 16,396 cycles across val_ind7 and val_ind8), NOT by partitioning training data.
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before validation.")

        if val_path_or_df is None:
            from src.config import ROCK_DRILL_VAL_IND7_PARQUET, ROCK_DRILL_VAL_IND8_PARQUET
            p7 = ROCK_DRILL_VAL_IND7_PARQUET
            p8 = ROCK_DRILL_VAL_IND8_PARQUET
            dfs = []
            if p7.exists():
                dfs.append(pd.read_parquet(p7))
            if p8.exists():
                dfs.append(pd.read_parquet(p8))
            if not dfs:
                raise FileNotFoundError(f"Validation datasets not found at {p7.parent}")
            val_df = pd.concat(dfs, ignore_index=True)
        elif isinstance(val_path_or_df, (str, Path)):
            p = Path(val_path_or_df)
            val_df = pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)
        elif isinstance(val_path_or_df, pd.DataFrame):
            val_df = val_path_or_df.copy()
        else:
            raise TypeError(f"Unsupported validation data type: {type(val_path_or_df)}")

        X_val = val_df[self.feature_names].values
        X_val_imp = self.imputer.transform(X_val)
        probs = self.classifier.predict_proba(X_val_imp)
        preds = self.classifier.predict(X_val_imp)
        pred_names = self.label_encoder.inverse_transform(preds)

        class_dist = pd.Series(pred_names).value_counts().to_dict()
        mean_conf = float(np.mean(np.max(probs, axis=1)))

        return {
            "validation_samples": len(val_df),
            "individuals_evaluated": list(val_df["individual"].unique()) if "individual" in val_df.columns else ["7", "8"],
            "mean_prediction_confidence": mean_conf,
            "predicted_class_distribution": class_dist,
            "predictions": pred_names
        }

    def predict_test_dataset(self, test_path_or_df: Any = None) -> pd.DataFrame:
        """
        Generates official predictions on the held-out PHM 2022 Testing Dataset
        (Unit 3: 3,184 blind cycles across test_ind3), NOT by partitioning training data.
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before testing.")

        if test_path_or_df is None:
            from src.config import ROCK_DRILL_TEST_IND3_PARQUET
            test_pq = ROCK_DRILL_TEST_IND3_PARQUET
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

        X_test = test_df[self.feature_names].values
        X_test_imp = self.imputer.transform(X_test)
        probs = self.classifier.predict_proba(X_test_imp)
        preds = self.classifier.predict(X_test_imp)
        pred_names = self.label_encoder.inverse_transform(preds)

        res = pd.DataFrame({
            "cycle_id": test_df["cycle_id"] if "cycle_id" in test_df.columns else np.arange(len(test_df)),
            "individual": test_df["individual"] if "individual" in test_df.columns else "3",
            "predicted_fault": pred_names,
            "confidence": np.max(probs, axis=1)
        })
        return res

    def validate_input(self, raw_data: Any) -> Dict[str, Any]:
        if raw_data is None:
            raise ValueError("Input data cannot be None")

        # Tabular feature vector input (dict or dataframe row)
        if isinstance(raw_data, dict) and all(k in raw_data for k in self.feature_names[:3]):
            return {"type": "tabular", "data": raw_data}

        # Raw high-frequency signal dictionary
        if isinstance(raw_data, dict) and any(k in raw_data for k in ["pin", "pdmp", "po"]):
            for ch in ["pin", "pdmp", "po"]:
                if ch not in raw_data:
                    raise ValueError(f"Missing required hydraulic pressure channel: '{ch}'")
                arr = raw_data[ch]
                if not isinstance(arr, (list, np.ndarray, pd.Series)):
                    raise TypeError(f"Channel '{ch}' must be list or numpy array, got {type(arr)}")
                if len(arr) < 50:
                    raise ValueError(f"Channel '{ch}' contains {len(arr)} samples, minimum is 50")
            if len({len(raw_data[k]) for k in ("pin","pdmp","po")}) != 1:
                raise ValueError("Pressure channels are not aligned")
            return {"type": "signal", "data": raw_data}

        if isinstance(raw_data, pd.DataFrame):
            return {"type": "dataframe", "data": raw_data}

        raise ValueError("Invalid input format: expected raw pressure dictionary or 54-feature tabular data")

    def clean_and_impute(self, validated_data: Dict[str, Any]) -> Dict[str, Any]:
        v_type = validated_data["type"]
        raw = validated_data["data"]

        if v_type == "signal":
            cleaned = {}
            for ch in ["pin", "pdmp", "po"]:
                arr = np.asarray(raw[ch], dtype=np.float64).copy()
                nans = np.isnan(arr)
                if nans.any():
                    # Linear interpolation across temporal dropouts
                    idx = np.arange(len(arr))
                    arr[nans] = np.interp(idx[nans], idx[~nans], arr[~nans])
                cleaned[ch] = arr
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

    def predict_internal(self, features: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        if self.classifier is None:
            raise RuntimeError("Pipeline classifier is not fitted.")

        X = features[self.feature_names].values

        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(X)[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])
            prob_dict = {
                str(cls_): float(probs[i])
                for i, cls_ in enumerate(self.classifier.classes_)
            }
        else:
            pred = self.classifier.predict(X)[0]
            pred_idx = int(pred)
            conf = 1.0
            prob_dict = {str(pred_idx): 1.0}

        # Resolve human-readable class name
        if hasattr(self.label_encoder, "classes_") and 0 <= pred_idx < len(self.label_encoder.classes_):
            fault_name = str(self.label_encoder.classes_[pred_idx])
        elif pred_idx in CLASS_NAMES:
            fault_name = CLASS_NAMES[pred_idx]
        else:
            fault_name = f"Fault_Class_{pred_idx}"

        alert_level = ALERT_LEVEL_MAP.get(fault_name, "Watch" if "NoFault" not in fault_name else "Normal")

        return {
            "predicted_class_id": pred_idx,
            "fault_name": fault_name,
            "confidence": round(conf, 4),
            "probabilities": {k: round(v, 4) for k, v in prob_dict.items()},
            "alert_level": alert_level,
            "features_df": features
        }

    def format_output(self, raw_data: Any, inference_res: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "module": "rock_drill",
            "machinery": "Epiroc Hydraulic Percussion Rock Drill",
            "status": "success",
            "fault_name": inference_res["fault_name"],
            "alert_level": inference_res["alert_level"],
            "confidence": inference_res["confidence"],
            "probabilities": inference_res["probabilities"],
            "is_anomaly": inference_res["alert_level"] != "Normal"
        }
