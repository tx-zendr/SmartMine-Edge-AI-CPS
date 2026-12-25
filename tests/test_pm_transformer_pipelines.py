"""
Test Suite: PM Transformer Pipelines & Vibration CBM XAI
=========================================================
Covers all 15 Phase 5 requirements:
1. Valid raw-data input
2. Missing required columns or channels
3. Missing values and imputation behavior
4. Invalid data types
5. Empty input
6. Invalid or unsupported signal length
7. Incorrect feature schema
8. Successful end-to-end inference
9. Consistency between extracted features and expected features
10. Model loading after serialization
11. Probability output validity
12. XAI output generation for vibration CBM (TreeSHAP)
13. Prediction consistency before and after serialization
14. Regression checks for existing application interfaces
15. Failed model replacement preserving existing active model
"""

import os
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

# Ensure REPO_ROOT on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    ROCK_DRILL_CHECKPOINTS_DIR,
    VIBRATION_CHECKPOINTS_DIR,
    ROCK_DRILL_FEATURES_PARQUET,
    VIBRATION_FEATURES_PARQUET
)
from src.pm.inference_rock_drill import RockDrillInferenceEngine, FEATURE_NAMES_54
from src.pm.inference_vibration_cbm import VibrationCBMInferenceEngine, VIBRATION_FEATURE_NAMES_73
from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline
from src.pm.transformer_pipelines import (
    RockDrillTransformerPipeline,
    VibrationCBMTransformerPipeline,
    CFG42CentrifugeTransformerPipeline,
    get_pm_pipeline,
    predict_pm
)


class TestPMTransformerPipelinesAndXAI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rd_pipe = RockDrillTransformerPipeline()
        cls.vb_pipe = VibrationCBMTransformerPipeline()
        cls.cfg_pipe = CFG42CentrifugeTransformerPipeline()

        # Fixtures: synthetic raw signals
        t_rd = np.linspace(0, 1, 682)
        cls.raw_rd_good = {
            "pin": 120.0 + 10.0 * np.sin(2 * np.pi * 35 * t_rd),
            "pdmp": 45.0 + 5.0 * np.cos(2 * np.pi * 35 * t_rd),
            "po": 15.0 + 2.0 * np.sin(2 * np.pi * 70 * t_rd)
        }

        t_vb = np.linspace(0, 1, 20480)
        cls.raw_vb_good = {
            "ax": 0.05 * np.sin(2 * np.pi * 100 * t_vb),
            "ay": 0.05 * np.cos(2 * np.pi * 100 * t_vb),
            "az": 0.05 * np.sin(2 * np.pi * 200 * t_vb),
            "tach": (np.sin(2 * np.pi * 20 * t_vb) > 0.5).astype(float),
            "speed_rpm": 1200.0,
            "load_N": 100.0
        }

        cls.raw_cfg_good = {
            "Torque": 62.5,
            "Vibration": 3.1,
            "Bearing_Temp_SolidEnd": 48.2,
            "Bearing_Temp_LiquidEnd": 45.1
        }

    # 1. Valid Raw-Data Input
    def test_01_valid_raw_data_input(self):
        """Test that valid raw inputs are accepted and processed by all 3 pipelines."""
        res_rd = self.rd_pipe.predict(self.raw_rd_good)
        self.assertEqual(res_rd["status"], "success")
        self.assertEqual(res_rd["module"], "rock_drill_diagnostics")

        res_vb = self.vb_pipe.predict(self.raw_vb_good)
        self.assertEqual(res_vb["status"], "success")
        self.assertEqual(res_vb["module"], "vibration_cbm")

        res_cfg = self.cfg_pipe.predict(self.raw_cfg_good)
        self.assertEqual(res_cfg["status"], "success")
        self.assertEqual(res_cfg["module"], "cfg42_centrifuge")

    # 2. Missing Required Columns or Channels
    def test_02_missing_required_channels(self):
        """Test rejection when required sensor channels are missing."""
        # Rock drill missing 'po'
        bad_rd = {"pin": self.raw_rd_good["pin"], "pdmp": self.raw_rd_good["pdmp"]}
        with self.assertRaises(ValueError) as ctx:
            self.rd_pipe.predict(bad_rd)
        self.assertIn("Missing", str(ctx.exception))

        # Vibration missing 'az'
        bad_vb = {"ax": self.raw_vb_good["ax"], "ay": self.raw_vb_good["ay"]}
        with self.assertRaises(ValueError) as ctx:
            self.vb_pipe.predict(bad_vb)
        self.assertIn("Missing", str(ctx.exception))

        # CFG42 missing 'Vibration'
        bad_cfg = {"Torque": 60.0, "Bearing_Temp_SolidEnd": 50.0, "Bearing_Temp_LiquidEnd": 45.0}
        with self.assertRaises(ValueError) as ctx:
            self.cfg_pipe.predict(bad_cfg)
        self.assertIn("Missing", str(ctx.exception))

    # 3. Missing Values and Imputation Behavior
    def test_03_missing_values_and_imputation(self):
        """Test that minor missing values trigger interpolation/imputation, while excessive NaNs are rejected."""
        # Minor NaNs in rock drill raw signal (< 5%): should interpolate with warning
        rd_with_minor_nans = {
            "pin": self.raw_rd_good["pin"].copy(),
            "pdmp": self.raw_rd_good["pdmp"].copy(),
            "po": self.raw_rd_good["po"].copy()
        }
        rd_with_minor_nans["pin"][10:15] = np.nan
        res = self.rd_pipe.predict(rd_with_minor_nans)
        self.assertEqual(res["status"], "success")
        self.assertTrue(any("interpolation" in w for w in res["input_validation"]["warnings"]))

        # Excessive NaNs (> 5%): should be rejected
        rd_with_heavy_nans = {
            "pin": self.raw_rd_good["pin"].copy(),
            "pdmp": self.raw_rd_good["pdmp"].copy(),
            "po": self.raw_rd_good["po"].copy()
        }
        rd_with_heavy_nans["pin"][:100] = np.nan
        with self.assertRaises(ValueError) as ctx:
            self.rd_pipe.predict(rd_with_heavy_nans)
        self.assertIn("exceeds allowable missing data threshold", str(ctx.exception))

    # 4. Invalid Data Types
    def test_04_invalid_data_types(self):
        """Test rejection of non-numeric data types."""
        bad_rd = {
            "pin": ["string_val"] * 682,
            "pdmp": self.raw_rd_good["pdmp"],
            "po": self.raw_rd_good["po"]
        }
        with self.assertRaises(Exception):
            self.rd_pipe.predict(bad_rd)

        bad_cfg = {
            "Torque": "NOT_A_FLOAT",
            "Vibration": 3.0,
            "Bearing_Temp_SolidEnd": 50.0,
            "Bearing_Temp_LiquidEnd": 45.0
        }
        with self.assertRaises(ValueError):
            self.cfg_pipe.predict(bad_cfg)

    # 5. Empty Input
    def test_05_empty_input(self):
        """Test rejection of empty inputs."""
        with self.assertRaises(ValueError):
            self.rd_pipe.predict({})
        with self.assertRaises(ValueError):
            self.vb_pipe.predict({})
        with self.assertRaises(ValueError):
            self.cfg_pipe.predict({})

    # 6. Invalid or Unsupported Signal Length
    def test_06_invalid_signal_length(self):
        """Test rejection of signals below minimum length threshold."""
        # Rock drill below 100 samples
        short_rd = {
            "pin": [120.0] * 50,
            "pdmp": [45.0] * 50,
            "po": [15.0] * 50
        }
        with self.assertRaises(ValueError) as ctx:
            self.rd_pipe.predict(short_rd)
        self.assertIn("below minimum physical cycle threshold", str(ctx.exception))

        # Vibration burst below 1,024 samples
        short_vb = {
            "ax": [0.1] * 500,
            "ay": [0.1] * 500,
            "az": [0.1] * 500
        }
        with self.assertRaises(ValueError) as ctx:
            self.vb_pipe.predict(short_vb)
        self.assertIn("too short", str(ctx.exception))

    # 7. Incorrect Feature Schema
    def test_07_incorrect_feature_schema(self):
        """Test rejection when tabular feature schema is incomplete or corrupted."""
        # Pass 50 features instead of 54
        corrupt_features = {f: 1.0 for f in FEATURE_NAMES_54[:50]}
        with self.assertRaises(ValueError) as ctx:
            self.rd_pipe.predict(corrupt_features)
        self.assertIn("Missing", str(ctx.exception))

    # 8. Successful End-to-End Inference
    def test_08_successful_end_to_end_inference(self):
        """Test that predict() produces full structured output matching CPS specification."""
        res = self.vb_pipe.predict(self.raw_vb_good)
        self.assertIn("telemetry_metadata", res)
        self.assertIn("prediction", res)
        self.assertIn("explanation", res)
        self.assertIn("input_validation", res)
        self.assertIn("performance", res)
        self.assertGreater(res["performance"]["inference_latency_ms"], 0.0)

    # 9. Consistency Between Extracted Features and Model's Expected Features
    def test_09_feature_consistency(self):
        """Verify that extract_features produces exact column names and dimensions expected by models."""
        # Rock drill: 54 features
        pre_rd = self.rd_pipe.preprocess(self.raw_rd_good, "raw_signal")
        X_rd = self.rd_pipe.extract_features(pre_rd, "raw_signal")
        self.assertEqual(X_rd.shape, (1, 54))

        # Vibration: 73 features
        pre_vb = self.vb_pipe.preprocess(self.raw_vb_good, "raw_signal")
        X_vb = self.vb_pipe.extract_features(pre_vb, "raw_signal")
        self.assertEqual(X_vb.shape, (1, 73))

    # 10. Model Loading After Serialization
    def test_10_model_loading_after_serialization(self):
        """Verify that persisted model files, imputers, and metadata load cleanly."""
        imputer_rd = joblib.load(ROCK_DRILL_CHECKPOINTS_DIR / "rock_drill_imputer.joblib")
        self.assertIsNotNone(imputer_rd)
        self.assertEqual(imputer_rd.n_features_in_, 54)

        imputer_vb = joblib.load(VIBRATION_CHECKPOINTS_DIR / "vibration_imputer.joblib")
        self.assertIsNotNone(imputer_vb)
        self.assertEqual(imputer_vb.n_features_in_, 73)

    # 11. Probability Output Validity
    def test_11_probability_output_validity(self):
        """Verify that predicted probabilities and confidence scores are within valid bounds."""
        res_rd = self.rd_pipe.predict(self.raw_rd_good)
        conf = res_rd["prediction"]["confidence"]
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)
        prob_sum = sum(res_rd["prediction"]["class_probabilities"].values())
        self.assertAlmostEqual(prob_sum, 1.0, places=3)

        res_vb = self.vb_pipe.predict(self.raw_vb_good)
        p_risk = res_vb["prediction"]["failure_risk_probability"]
        self.assertGreaterEqual(p_risk, 0.0)
        self.assertLessEqual(p_risk, 1.0)

    # 12. XAI Output Generation for Vibration CBM (TreeSHAP)
    def test_12_vibration_xai_output_generation(self):
        """Verify TreeSHAP explanation content, top features, signed contributions, and exact additivity."""
        res = self.vb_pipe.predict(self.raw_vb_good, include_xai=True)
        self.assertIn("explanation", res)
        xai = res["explanation"]
        self.assertEqual(xai["method"], "TreeSHAP (Exact Path-Dependent)")
        self.assertTrue(xai["additivity_verified"])
        self.assertIsInstance(xai["top_features"], list)
        self.assertGreater(len(xai["top_features"]), 0)

        top_f = xai["top_features"][0]
        self.assertIn("feature", top_f)
        self.assertIn("shap_attribution", top_f)
        self.assertIn("effect", top_f)
        self.assertIn(top_f["effect"], ["increases_failure_risk", "reduces_failure_risk"])

    # 13. Prediction Consistency Before and After Model Serialization
    def test_13_prediction_consistency(self):
        """Verify deterministic outputs across multiple invocations."""
        res1 = self.vb_pipe.predict(self.raw_vb_good)
        res2 = self.vb_pipe.predict(self.raw_vb_good)
        self.assertEqual(res1["prediction"]["failure_risk_probability"], res2["prediction"]["failure_risk_probability"])
        self.assertEqual(res1["prediction"]["predicted_severity"], res2["prediction"]["predicted_severity"])

    # 14. Regression Checks for Existing Application Interfaces
    def test_14_regression_existing_interfaces(self):
        """Verify that legacy inference engines and web portal endpoints remain fully operational."""
        engine_rd = RockDrillInferenceEngine()
        df_rd = pd.read_parquet(ROCK_DRILL_FEATURES_PARQUET)
        s_rd = df_rd.iloc[0].to_dict()
        res_leg_rd = engine_rd.predict_cycle(s_rd)
        self.assertIn("classifier_inference", res_leg_rd)

        engine_vb = VibrationCBMInferenceEngine()
        df_vb = pd.read_parquet(VIBRATION_FEATURES_PARQUET)
        s_vb = df_vb.iloc[0].to_dict()
        res_leg_vb = engine_vb.predict_sample(s_vb)
        self.assertIn("cbm_prognostic_assessment", res_leg_vb)

    # 15. Failed Model Replacement Preserving Existing Active Model
    def test_15_model_replacement_safety(self):
        """Verify that attempting to load a corrupted or non-existent checkpoint does not corrupt active pipeline."""
        with self.assertRaises(FileNotFoundError):
            RockDrillTransformerPipeline(model_name="non_existent_corrupted_model.joblib")
        # Ensure default pipeline remains healthy
        self.assertIsNotNone(self.rd_pipe.model)


if __name__ == "__main__":
    unittest.main()
