"""
Automated Test Suite for Vibration CBM Engine (IEEE / PHM 2023)
==============================================================
Tests:
1. Dataset contract: 2,016 samples, 73 vibration features, zero nulls.
2. Checkpoints integrity: cbm_risk_classifier.txt and cbm_severity_regressor.txt loadable.
3. Risk probability bounds P(Risk) in [0, 1].
4. Continuous severity bounds [0, 10] and Health Index in [0, 1].
5. Dynamic Weibull CBM interval calculation: monotonicity with risk and target reliability R=0.90.
6. 4-tier industrial maintenance action assignment.
7. Input schema validation and error handling on corrupted inputs.
"""

import unittest
import numpy as np
import pandas as pd

from src.config import (
    VIBRATION_FEATURES_PARQUET,
    VIBRATION_CHECKPOINTS_DIR
)
from src.pm.inference_vibration_cbm import (
    VibrationCBMInferenceEngine,
    VIBRATION_FEATURE_NAMES_73,
    WEIBULL_BETA,
    ETA_NOMINAL_HOURS,
    RELIABILITY_TARGET
)


class TestVibrationCBMPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = VibrationCBMInferenceEngine()
        cls.df = pd.read_parquet(VIBRATION_FEATURES_PARQUET)
        cls.sample = cls.df.iloc[0].to_dict()

    def test_01_dataset_contract(self):
        """Verify row count, 73 feature columns, and nullness."""
        self.assertEqual(len(self.df), 2016, "Expected 2,016 samples in vibration dataset")
        self.assertEqual(int(self.df.isnull().sum().sum()), 0, "Expected zero nulls in vibration dataset")

        # Check that all 73 features are present in dataset columns
        for feat in self.engine.feature_names:
            self.assertIn(feat, self.df.columns, f"Feature missing in dataset: {feat}")

    def test_02_checkpoints_integrity(self):
        """Verify both LightGBM boosters exist and are valid."""
        p_risk = VIBRATION_CHECKPOINTS_DIR / "cbm_risk_classifier.txt"
        p_sev = VIBRATION_CHECKPOINTS_DIR / "cbm_severity_regressor.txt"
        self.assertTrue(p_risk.exists(), "Risk classifier checkpoint missing")
        self.assertTrue(p_sev.exists(), "Severity regressor checkpoint missing")
        self.assertEqual(self.engine.risk_booster.num_trees(), 150)
        self.assertEqual(self.engine.severity_booster.num_trees(), 180)

    def test_03_inference_predictions(self):
        """Test inference prediction ranges and structured output."""
        res = self.engine.predict_sample(self.sample, asset_id="TEST_CONVEYOR_45KW")

        # Metadata check
        self.assertEqual(res["telemetry_metadata"]["asset_id"], "TEST_CONVEYOR_45KW")
        self.assertEqual(res["telemetry_metadata"]["sampling_frequency_hz"], 20480)

        # Assessment check
        prog = res["cbm_prognostic_assessment"]
        self.assertGreaterEqual(prog["failure_risk_probability"], 0.0)
        self.assertLessEqual(prog["failure_risk_probability"], 1.0)
        self.assertGreaterEqual(prog["predicted_pitting_severity"], 0.0)
        self.assertLessEqual(prog["predicted_pitting_severity"], 10.0)
        self.assertGreaterEqual(prog["continuous_health_index"], 0.0)
        self.assertLessEqual(prog["continuous_health_index"], 1.0)
        self.assertGreater(prog["dynamic_cbm_interval_hours"], 0.0)
        self.assertEqual(prog["target_reliability"], RELIABILITY_TARGET)

        # Maintenance plan check
        plan = res["maintenance_action_plan"]
        self.assertIn(plan["action_tier"], [
            "TIER-1: NORMAL RUN",
            "TIER-2: CONDITION MONITOR",
            "TIER-3: PLANNED MAINTENANCE",
            "TIER-4: IMMEDIATE INTERVENTION"
        ])
        self.assertIsInstance(plan["shutdown_required"], bool)

    def test_04_weibull_monotonicity(self):
        """Verify that higher failure risk strictly yields shorter CBM intervals."""
        t_low_risk = self.engine.compute_cbm_interval(0.05)
        t_mid_risk = self.engine.compute_cbm_interval(0.50)
        t_high_risk = self.engine.compute_cbm_interval(0.95)

        self.assertGreater(t_low_risk, t_mid_risk, "Interval must decrease as risk rises")
        self.assertGreater(t_mid_risk, t_high_risk, "Interval must decrease as risk rises")

    def test_05_input_validation_missing_feature(self):
        """Verify that missing features raise ValueError."""
        bad_sample = self.sample.copy()
        del bad_sample["speed_rpm"]
        with self.assertRaises(ValueError):
            self.engine.validate_features(bad_sample)

    def test_06_input_validation_nan(self):
        """Verify that NaN features raise ValueError."""
        bad_sample = self.sample.copy()
        bad_sample["speed_rpm"] = np.nan
        with self.assertRaises(ValueError):
            self.engine.validate_features(bad_sample)

    def test_07_treeshap_explanation_generation(self):
        """Verify TreeSHAP explanation content, top features, and signed attributions."""
        res = self.engine.predict_sample(self.sample, include_xai=True)
        self.assertIn("explanation", res)
        xai = res["explanation"]
        self.assertEqual(xai["method"], "TreeSHAP")
        self.assertTrue(xai["additivity_verified"])
        self.assertGreater(len(xai["top_features"]), 0)

        for f in xai["top_features"]:
            self.assertIn("feature", f)
            self.assertIn("shap_attribution", f)
            self.assertIn("severity_attribution", f)
            self.assertIn(f["effect"], ["increases_failure_risk", "reduces_failure_risk"])

    def test_08_treeshap_additivity(self):
        """Verify that sum(SHAP) + base_margin equals raw model prediction exactly."""
        xai = self.engine.explain_sample(self.sample, top_k=73)
        self.assertTrue(xai["additivity_verified"])

    def test_09_diagnostic_defect_stages_delinking(self):
        """Action 4.1: Verify operational defect stages and RUL prognostics de-linking."""
        res = self.engine.predict_sample(self.sample)

        # 1. Primary diagnostic assessment present and structured
        self.assertIn("diagnostic_assessment", res)
        diag = res["diagnostic_assessment"]
        self.assertIn(diag["defect_stage"], ["Healthy", "Incipient Pitting", "Moderate Pitting", "Severe Spalling"])
        self.assertEqual(diag["prognostic_status"], "OPERATIONAL_DIAGNOSTICS_ONLY")
        self.assertIn("Wear-out RUL prognostics require continuous", diag["prognostic_demarcation"])
        self.assertGreaterEqual(diag["severity_score"], 0.0)
        self.assertLessEqual(diag["severity_score"], 10.0)

        # 2. Batch predictions return defect stages
        batch_res = self.engine.predict_batch(self.sample)
        self.assertIn("defect_stages", batch_res)
        self.assertIn(batch_res["defect_stages"][0], ["Healthy", "Incipient Pitting", "Moderate Pitting", "Severe Spalling"])

        # 3. Explicit stage mapping checks
        stage_h, _ = self.engine.get_defect_stage(0.1, 0.5)
        self.assertEqual(stage_h, "Healthy")
        stage_i, _ = self.engine.get_defect_stage(0.3, 2.0)
        self.assertEqual(stage_i, "Incipient Pitting")
        stage_m, _ = self.engine.get_defect_stage(0.5, 4.5)
        self.assertEqual(stage_m, "Moderate Pitting")
        stage_s, _ = self.engine.get_defect_stage(0.9, 7.5)
        self.assertEqual(stage_s, "Severe Spalling")

    def test_10_prognostics_steady_and_exponential(self):
        """Phase 5: Verify continuous wear degradation trajectory and 95% CI RUL bounds."""
        from src.pm.vibration_prognostics import VibrationDegradationTracker
        tracker = VibrationDegradationTracker(asset_id="TEST_DEGRADE_MOTOR")

        # 1. Steady state check
        tracker.record_observation(100.0, 0.05, 0.2, 0.98, "Healthy", 0.50)
        tracker.record_observation(120.0, 0.05, 0.2, 0.98, "Healthy", 0.52)
        res_steady = tracker.compute_prognostic_rul()
        self.assertEqual(res_steady["prognostic_state"], "NOMINAL_STEADY_STATE")
        self.assertIsNone(res_steady["rul_hours_mean"])
        self.assertEqual(res_steady["iso_severity_zone"], "ZONE_A")

        # 2. Progressive wear degradation trajectory check
        tracker.record_observation(150.0, 0.40, 3.0, 0.70, "Moderate Pitting", 2.10)
        tracker.record_observation(200.0, 0.65, 4.5, 0.55, "Moderate Pitting", 3.20)
        tracker.record_observation(250.0, 0.85, 6.5, 0.40, "Severe Spalling", 4.80)

        res_active = tracker.compute_prognostic_rul()
        self.assertEqual(res_active["prognostic_state"], "ACTIVE_DEGRADATION_TRACKING")
        self.assertIsNotNone(res_active["rul_hours_mean"])
        self.assertGreater(res_active["rul_hours_mean"], 0.0)
        self.assertLessEqual(res_active["rul_hours_lower_95"], res_active["rul_hours_mean"])
        self.assertGreaterEqual(res_active["rul_hours_upper_95"], res_active["rul_hours_mean"])
        self.assertLess(res_active["degradation_rate_per_100h"], 0.0)
        self.assertEqual(res_active["iso_severity_zone"], "ZONE_D")


if __name__ == "__main__":
    unittest.main()
