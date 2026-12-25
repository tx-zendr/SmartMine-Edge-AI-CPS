"""
Automated Test Suite for Vibration CBM Engine (IEEE / PHM 2023)
==============================================================
Adapted for Django test runner from SmartMine-Edge-AI-CPS test suite (Action 3.2).
Covers:
1. Dataset contract: 2,016 samples, 73 vibration features, zero nulls.
2. Checkpoints integrity: cbm_risk_classifier.txt and cbm_severity_regressor.txt loadable.
3. Risk probability bounds P(Risk) in [0, 1], severity bounds in [0, 10], HI in [0, 1].
4. Dynamic Weibull CBM interval calculation: monotonicity with risk and ceiling <= 81.30h.
5. 4-tier industrial maintenance action assignment.
6. Input schema validation and error handling on corrupted/missing inputs.
7. TreeSHAP feature attributions and exact mathematical additivity.
8. False alarm rate suppression (<5% FPR on Healthy class via recalibrated threshold).
"""

from pathlib import Path
from django.test import TestCase
import numpy as np
import pandas as pd

from apps.pm.vibration_service import (
    VibrationCBMInferenceEngine,
    VIBRATION_FEATURE_NAMES_73,
    WEIBULL_BETA,
    ETA_NOMINAL_HOURS,
    RELIABILITY_TARGET,
    get_vibration_engine,
    classify_motor_vibration,
    explain_vibration_sample
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class VibrationCBMTestCase(TestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine = get_vibration_engine()
        import os
        env_data = os.environ.get('SMARTMINE_DATASETS_DIR', '').strip()
        candidates = [
            Path(env_data) / 'processed' / 'pm' / 'phm_vibration_2023' / 'phm_vibration_features.parquet' if env_data else None,
            Path(env_data) / 'pm' / 'phm_vibration_features.parquet' if env_data else None,
            Path(env_data) / 'phm_vibration_features.parquet' if env_data else None,
            BASE_DIR.parent.parent / 'data' / 'processed' / 'pm' / 'phm_vibration_2023' / 'phm_vibration_features.parquet',
            BASE_DIR / 'data' / 'processed' / 'pm' / 'phm_vibration_2023' / 'phm_vibration_features.parquet',
        ]
        feat_pq = next((p for p in candidates if p is not None and p.exists()), None)
        if feat_pq is not None:
            cls.df = pd.read_parquet(feat_pq)
            cls.sample = cls.df.iloc[0].to_dict()
        else:
            cls.df = None
            cls.sample = {f: 0.5 for f in VIBRATION_FEATURE_NAMES_73}

    def test_01_dataset_contract(self):
        """Verify row count (2,016), 73 feature columns, and zero nulls."""
        self.assertIsNotNone(self.df, "Vibration dataset parquet must exist")
        self.assertEqual(len(self.df), 2016, "Expected 2,016 samples in vibration dataset")
        self.assertEqual(int(self.df.isnull().sum().sum()), 0, "Expected zero nulls in vibration dataset")

        for feat in self.engine.feature_names:
            self.assertIn(feat, self.df.columns, f"Feature missing in dataset: {feat}")

    def test_02_checkpoints_integrity(self):
        """Verify both LightGBM boosters exist, load, and have verified tree counts."""
        self.assertIsNotNone(self.engine.risk_booster, "Risk classifier booster must be loaded")
        self.assertIsNotNone(self.engine.severity_booster, "Severity regressor booster must be loaded")
        self.assertEqual(self.engine.risk_booster.num_trees(), 150)
        self.assertEqual(self.engine.severity_booster.num_trees(), 180)

    def test_03_inference_predictions(self):
        """Test inference prediction ranges, structured output, and Weibull ceiling <= 81.30h."""
        res = self.engine.predict_sample(self.sample, asset_id="TEST_CONVEYOR_45KW")

        # Telemetry metadata
        self.assertEqual(res["telemetry_metadata"]["asset_id"], "TEST_CONVEYOR_45KW")
        self.assertEqual(res["telemetry_metadata"]["sampling_frequency_hz"], 20480)

        # CBM assessment
        prog = res["cbm_prognostic_assessment"]
        self.assertGreaterEqual(prog["failure_risk_probability"], 0.0)
        self.assertLessEqual(prog["failure_risk_probability"], 1.0)
        self.assertGreaterEqual(prog["predicted_pitting_severity"], 0.0)
        self.assertLessEqual(prog["predicted_pitting_severity"], 10.0)
        self.assertGreaterEqual(prog["continuous_health_index"], 0.0)
        self.assertLessEqual(prog["continuous_health_index"], 1.0)
        self.assertGreater(prog["dynamic_cbm_interval_hours"], 0.0)
        # Verify theoretical ceiling of 81.30 hours
        self.assertLessEqual(prog["dynamic_cbm_interval_hours"], 81.31)
        self.assertEqual(prog["target_reliability"], RELIABILITY_TARGET)

        # Maintenance action plan
        plan = res["maintenance_action_plan"]
        self.assertIn(plan["action_tier"], [
            "TIER-1: NORMAL RUN",
            "TIER-2: CONDITION MONITOR",
            "TIER-3: PLANNED MAINTENANCE",
            "TIER-4: IMMEDIATE INTERVENTION"
        ])
        self.assertIsInstance(plan["shutdown_required"], bool)

    def test_04_weibull_monotonicity_and_bounds(self):
        """Verify that higher failure risk strictly yields shorter CBM intervals with ceiling 81.30h."""
        t_low_risk = self.engine.compute_cbm_interval(0.0)
        t_mid_risk = self.engine.compute_cbm_interval(0.50)
        t_high_risk = self.engine.compute_cbm_interval(0.95)

        # Ceiling check
        self.assertAlmostEqual(t_low_risk, 81.30, delta=0.05)
        # Strict monotonicity
        self.assertGreater(t_low_risk, t_mid_risk, "Interval must decrease as risk rises")
        self.assertGreater(t_mid_risk, t_high_risk, "Interval must decrease as risk rises")
        self.assertGreater(t_high_risk, 25.0)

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

    def test_08_recalibrated_threshold_suppresses_false_alarms(self):
        """Action 2.1: Verify recalibrated threshold classifies Healthy gearboxes as TIER-1."""
        if self.df is not None:
            # Select healthy baseline samples (severity_level == 0)
            healthy_df = self.df[self.df['severity_level'] == 0]
            if len(healthy_df) > 0:
                false_positives = 0
                total_healthy = min(100, len(healthy_df))
                for i in range(total_healthy):
                    s = healthy_df.iloc[i].to_dict()
                    batch_res = self.engine.predict_batch(s)
                    tier = batch_res["action_tiers"][0]
                    if "IMMEDIATE" in tier or "PLANNED" in tier:
                        false_positives += 1

                fpr = (false_positives / total_healthy) * 100.0
                # Must be under 5.0% (previously was 55.4%)
                self.assertLessEqual(fpr, 5.0, f"False Positive Rate {fpr}% exceeds 5% threshold")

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

    def test_10_api_predict_vibration(self):
        """Action 4.1: Test REST API endpoint /api/predict/vibration/."""
        import json
        from django.urls import reverse
        url = reverse('api_predict_vibration')
        response = self.client.post(
            url,
            data=json.dumps({'features': self.sample, 'asset_id': 'TEST_MOTOR_01'}),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload['success'])
        assessment = payload['assessment']
        self.assertIn('diagnostic_assessment', assessment)
        self.assertEqual(assessment['diagnostic_assessment']['prognostic_status'], 'OPERATIONAL_DIAGNOSTICS_ONLY')

    def test_11_prognostic_tracker_steady_state(self):
        """Phase 5: Verify nominal steady-state suppresses false RUL countdown."""
        from apps.pm.prognostics_service import VibrationDegradationTracker
        tracker = VibrationDegradationTracker(asset_id="TEST_STEADY_MOTOR")
        tracker.record_observation(100.0, 0.05, 0.2, 0.98, "Healthy", 0.50)
        tracker.record_observation(120.0, 0.05, 0.2, 0.98, "Healthy", 0.52)

        res = tracker.compute_prognostic_rul()
        self.assertEqual(res["prognostic_state"], "NOMINAL_STEADY_STATE")
        self.assertIsNone(res["rul_hours_mean"])
        self.assertEqual(res["iso_severity_zone"], "ZONE_A")

    def test_12_prognostic_tracker_exponential_decay(self):
        """Phase 5: Verify continuous wear degradation trajectory and 95% CI RUL bounds."""
        from apps.pm.prognostics_service import VibrationDegradationTracker
        tracker = VibrationDegradationTracker(asset_id="TEST_DEGRADE_MOTOR")
        tracker.record_observation(100.0, 0.20, 1.5, 0.85, "Incipient Pitting", 1.20)
        tracker.record_observation(150.0, 0.40, 3.0, 0.70, "Moderate Pitting", 2.10)
        tracker.record_observation(200.0, 0.65, 4.5, 0.55, "Moderate Pitting", 3.20)
        tracker.record_observation(250.0, 0.85, 6.5, 0.40, "Severe Spalling", 4.80)

        res = tracker.compute_prognostic_rul()
        self.assertEqual(res["prognostic_state"], "ACTIVE_DEGRADATION_TRACKING")
        self.assertIsNotNone(res["rul_hours_mean"])
        self.assertGreater(res["rul_hours_mean"], 0.0)
        self.assertLessEqual(res["rul_hours_lower_95"], res["rul_hours_mean"])
        self.assertGreaterEqual(res["rul_hours_upper_95"], res["rul_hours_mean"])
        self.assertLess(res["degradation_rate_per_100h"], 0.0)
        self.assertIn("ZONE_D", res["iso_severity_zone"])

    def test_13_api_vibration_prognostics(self):
        """Phase 5: Test REST API endpoint /api/prognostics/vibration/."""
        import json
        from django.urls import reverse
        url = reverse('api_vibration_prognostics')
        response = self.client.get(url, {'asset_id': 'TEST_PROG_MOTOR'})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload['success'])
        self.assertIn('prognostics', payload)
        self.assertIn('history', payload)

        # Test POST observation update
        post_data = {
            'asset_id': 'TEST_PROG_MOTOR',
            'operating_hours': 1300.0,
            'health_index': 0.65,
            'severity_score': 3.5,
            'defect_stage': 'Moderate Pitting',
            'vibration_rms': 2.4
        }
        post_res = self.client.post(url, data=json.dumps(post_data), content_type='application/json')
        self.assertEqual(post_res.status_code, 200)
        post_payload = post_res.json()
        self.assertTrue(post_payload['success'])
        self.assertIn('prognostics', post_payload)
