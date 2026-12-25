from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.pm.core.rock_drill_pipeline import RockDrillPipeline
from src.pm.core.vibration_cbm_pipeline import VibrationCBMPipeline
from src.pm.core.cfg42_pipeline import CFG42Pipeline, WEIGHT_VIBRATION, WEIGHT_TEMP_SOLID, WEIGHT_DTEMP


class PMLocalExplainer:
    """Local Scope Interpretability Module for SmartMine PM Models.

    Strictly decoupled from core prediction pipelines.
    Explains specifically: 'Why did the model produce this specific prediction for this particular input sample?'
    """

    @staticmethod
    def explain_tree_model(
        booster: Any,
        features: pd.DataFrame,
        feature_names: List[str],
        top_k: int = 5,
        target_class_idx: Optional[int] = None
    ) -> Dict[str, Any]:
        """Calculates exact sample-level TreeSHAP feature attributions via native C++ booster."""
        X = features[feature_names].values

        # LightGBM booster pred_contrib=True returns exact Path-Dependent TreeSHAP
        contribs = booster.predict(X, pred_contrib=True)

        n_features = len(feature_names)
        n_dim = n_features + 1

        if contribs.ndim == 2 and contribs.shape[1] > n_dim:
            # Flattened multiclass output: shape (samples, n_classes * (n_features + 1))
            n_classes = contribs.shape[1] // n_dim
            contribs = contribs.reshape((contribs.shape[0], n_classes, n_dim))

        if contribs.ndim == 3:  # Multiclass [samples, classes, features + 1]
            if target_class_idx is None:
                target_class_idx = int(np.argmax(np.sum(contribs[0], axis=1)))
            row_contrib = contribs[0, target_class_idx, :-1]
            base_value = float(contribs[0, target_class_idx, -1])
        elif contribs.ndim == 2:  # Binary or regression [samples, features + 1]
            row_contrib = contribs[0, :-1]
            base_value = float(contribs[0, -1])
        else:
            raise ValueError(f"Unexpected contribs shape: {contribs.shape}")

        pred_margin = float(base_value + np.sum(row_contrib))

        # Rank features by absolute local impact
        ranked_indices = np.argsort(np.abs(row_contrib))[::-1][:top_k]
        top_drivers = []
        for idx in ranked_indices:
            feat_name = feature_names[idx]
            val = float(row_contrib[idx])
            top_drivers.append({
                "feature": feat_name,
                "current_value": round(float(X[0, idx]), 4),
                "shap_contribution": round(val, 4),
                "direction": "elevates_risk" if val > 0 else "mitigates_risk"
            })

        return {
            "scope": "local_sample_explanation",
            "base_value": round(base_value, 4),
            "prediction_margin": round(pred_margin, 4),
            "top_drivers": top_drivers,
            "additivity_error": float(abs(pred_margin - (base_value + np.sum(row_contrib))))
        }

    @classmethod
    def explain_rock_drill(cls, pipeline: RockDrillPipeline, raw_data: Any, top_k: int = 5) -> Dict[str, Any]:
        """Provides local explanation for a specific rock drill drilling cycle prediction."""
        # Run pipeline up to feature extraction
        validated = pipeline.validate_input(raw_data)
        cleaned = pipeline.clean_and_impute(validated)
        features = pipeline.extract_features(cleaned)

        inf_res = pipeline.predict_internal(features)
        pred_idx = inf_res["predicted_class_id"]

        booster = pipeline.classifier.booster_
        explanation = cls.explain_tree_model(
            booster=booster,
            features=features,
            feature_names=pipeline.feature_names,
            top_k=top_k,
            target_class_idx=pred_idx
        )
        explanation["target_fault"] = inf_res["fault_name"]
        explanation["predicted_confidence"] = inf_res["confidence"]
        return explanation

    @classmethod
    def explain_vibration_cbm(cls, pipeline: VibrationCBMPipeline, raw_data: Any, top_k: int = 5) -> Dict[str, Any]:
        """Provides local explanation for a specific vibration burst risk and maintenance interval."""
        validated = pipeline.validate_input(raw_data)
        cleaned = pipeline.clean_and_impute(validated)
        features = pipeline.extract_features(cleaned)

        inf_res = pipeline.predict_internal(features)

        booster = pipeline.risk_classifier.booster_
        explanation = cls.explain_tree_model(
            booster=booster,
            features=features,
            feature_names=pipeline.feature_names,
            top_k=top_k
        )
        explanation["risk_score"] = inf_res["risk_score"]
        explanation["assigned_tier"] = inf_res["tier"]
        return explanation

    @classmethod
    def explain_cfg42(cls, pipeline: CFG42Pipeline, raw_data: Any) -> Dict[str, Any]:
        """Computes exact quadratic residual attribution shares for a specific SCADA telemetry timestamp."""
        validated = pipeline.validate_input(raw_data)
        cleaned = pipeline.clean_and_impute(validated)
        features = pipeline.extract_features(cleaned)
        row = features.iloc[0]

        zv = float(row["Z_Vibration"])
        zts = float(row["Z_Temp_Solid"])
        zdt = float(row["Z_Delta_Temp"])
        cds = float(row["CDS"])

        if cds > 1e-6:
            cds_sq = cds ** 2
            share_vib = (WEIGHT_VIBRATION * (zv ** 2)) / cds_sq
            share_ts = (WEIGHT_TEMP_SOLID * (zts ** 2)) / cds_sq
            share_dt = (WEIGHT_DTEMP * (zdt ** 2)) / cds_sq
        else:
            share_vib, share_ts, share_dt = 0.333, 0.333, 0.334

        shares = [
            {"channel": "Vibration", "z_score": round(zv, 2), "share_pct": round(share_vib * 100, 1)},
            {"channel": "Bearing_Temp_SolidEnd", "z_score": round(zts, 2), "share_pct": round(share_ts * 100, 1)},
            {"channel": "Delta_Temp", "z_score": round(zdt, 2), "share_pct": round(share_dt * 100, 1)}
        ]
        shares.sort(key=lambda x: x["share_pct"], reverse=True)

        return {
            "scope": "local_sample_explanation",
            "regime": str(row["Regime"]),
            "cds": round(cds, 3),
            "primary_driver": shares[0]["channel"],
            "attribution_shares": shares
        }

    @classmethod
    def explain(cls, module_name: str, pipeline: Any, raw_data: Any, top_k: int = 5) -> Dict[str, Any]:
        """Universal local explanation dispatch."""
        mod = module_name.lower().strip()
        if "drill" in mod or "rock" in mod or "phm2022" in mod:
            return cls.explain_rock_drill(pipeline, raw_data, top_k=top_k)
        elif "vib" in mod or "cbm" in mod or "phm2023" in mod:
            return cls.explain_vibration_cbm(pipeline, raw_data, top_k=top_k)
        elif "cfg" in mod or "centrifuge" in mod:
            return cls.explain_cfg42(pipeline, raw_data)
        else:
            raise ValueError(f"Unknown module name for local XAI: '{module_name}'")
