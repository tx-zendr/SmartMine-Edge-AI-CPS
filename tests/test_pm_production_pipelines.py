import pytest
import numpy as np
import pandas as pd

from src.pm.inference.runner import PredictiveMaintenanceRunner
from src.pm.core.rock_drill_pipeline import RockDrillPipeline, FEATURE_NAMES_54
from src.pm.core.vibration_cbm_pipeline import VibrationCBMPipeline, VIBRATION_FEATURE_NAMES_73
from src.pm.core.cfg42_pipeline import CFG42Pipeline
from src.pm.explainability.local_explainer import PMLocalExplainer


@pytest.fixture(scope="module")
def pm_runner():
    return PredictiveMaintenanceRunner()


class TestPMProductionArchitecture:
    """Validation test suite for the rebuilt, modular Predictive Maintenance architecture."""

    def test_01_runner_initialization_and_module_listing(self, pm_runner):
        modules = pm_runner.list_available_modules()
        assert "rock_drill" in modules
        assert "vibration_cbm" in modules
        assert "cfg42" in modules

    def test_02_rock_drill_pipeline_raw_signal_inference(self, pm_runner):
        # 50 kHz simulated pressure signal (1000 samples = 20ms)
        t = np.linspace(0, 0.02, 1000)
        raw_signal = {
            "pin": 150.0 + 15.0 * np.sin(2 * np.pi * 50 * t) + np.random.normal(0, 1.0, 1000),
            "pdmp": 40.0 + 5.0 * np.cos(2 * np.pi * 50 * t) + np.random.normal(0, 0.5, 1000),
            "po": 8.0 + 1.0 * np.sin(2 * np.pi * 25 * t) + np.random.normal(0, 0.2, 1000)
        }

        out = pm_runner.predict("rock_drill", raw_signal)
        assert out["status"] == "success"
        assert out["module"] == "rock_drill"
        assert "fault_name" in out
        assert "alert_level" in out
        assert out["alert_level"] in ["Normal", "Watch", "Critical"]
        assert 0.0 <= out["confidence"] <= 1.0
        assert out["execution_profiling"]["latency_ms"] < 2500.0

    def test_03_rock_drill_tabular_features_inference(self, pm_runner):
        tabular_data = {feat: float(np.random.uniform(5.0, 50.0)) for feat in FEATURE_NAMES_54}
        out = pm_runner.predict("rock_drill", tabular_data)
        assert out["status"] == "success"
        assert "fault_name" in out
        assert isinstance(out["probabilities"], dict)

    def test_04_vibration_cbm_raw_signal_inference(self, pm_runner):
        # 20.48 kHz simulated acceleration (2048 samples = 100ms)
        t = np.linspace(0, 0.1, 2048)
        raw_vib = {
            "ax": 0.5 * np.sin(2 * np.pi * 120 * t) + np.random.normal(0, 0.1, 2048),
            "ay": 0.4 * np.cos(2 * np.pi * 120 * t) + np.random.normal(0, 0.1, 2048),
            "az": 0.3 * np.sin(2 * np.pi * 240 * t) + np.random.normal(0, 0.08, 2048),
            "tach": 2.5 + 2.5 * np.sign(np.sin(2 * np.pi * 25 * t)),
            "speed_rpm": 1500.0,
            "load_N": 1200.0
        }

        out = pm_runner.predict("vibration_cbm", raw_vib)
        assert out["status"] == "success"
        assert out["module"] == "vibration_cbm"
        assert 0.0 <= out["risk_score"] <= 1.0
        assert 0.0 <= out["degradation_severity"] <= 10.0
        assert out["cbm_interval_hours"] > 0.0
        assert "TIER-" in out["tier"]
        assert out["execution_profiling"]["latency_ms"] < 100.0

    def test_05_cfg42_centrifuge_scada_inference(self, pm_runner):
        sample_scada = {
            "Torque": 52.4,
            "Vibration": 0.98,
            "Bearing_Temp_SolidEnd": 53.5,
            "Bearing_Temp_LiquidEnd": 49.6
        }

        out = pm_runner.predict("cfg42", sample_scada)
        assert out["status"] == "success"
        assert out["module"] == "cfg42"
        assert out["regime"] == "Normal_Production"
        assert out["state"] in ["Normal", "Watch", "Warning", "High"]
        assert out["cds"] >= 0.0
        assert out["cds_15m"] >= 0.0

    def test_06_local_scope_xai_rock_drill_treeshap(self, pm_runner):
        t = np.linspace(0, 0.02, 1000)
        raw_signal = {
            "pin": 150.0 + 15.0 * np.sin(2 * np.pi * 50 * t) + np.random.normal(0, 1.0, 1000),
            "pdmp": 40.0 + 5.0 * np.cos(2 * np.pi * 50 * t) + np.random.normal(0, 0.5, 1000),
            "po": 8.0 + 1.0 * np.sin(2 * np.pi * 25 * t) + np.random.normal(0, 0.2, 1000)
        }

        expl = pm_runner.explain("rock_drill", raw_signal, top_k=5)
        assert expl["scope"] == "local_sample_explanation"
        assert "target_fault" in expl
        assert len(expl["top_drivers"]) == 5
        assert expl["additivity_error"] < 1e-4

        for driver in expl["top_drivers"]:
            assert "feature" in driver
            assert "shap_contribution" in driver
            assert driver["direction"] in ["elevates_risk", "mitigates_risk"]

    def test_07_local_scope_xai_vibration_cbm_treeshap(self, pm_runner):
        t = np.linspace(0, 0.1, 2048)
        raw_vib = {
            "ax": 1.2 * np.sin(2 * np.pi * 350 * t) + np.random.normal(0, 0.2, 2048),
            "ay": 0.9 * np.cos(2 * np.pi * 350 * t) + np.random.normal(0, 0.2, 2048),
            "az": 0.8 * np.sin(2 * np.pi * 700 * t) + np.random.normal(0, 0.15, 2048),
            "tach": (np.sin(2 * np.pi * 30 * t) > 0).astype(float),
            "speed_rpm": 1800.0,
            "load_N": 2000.0
        }

        expl = pm_runner.explain("vibration_cbm", raw_vib, top_k=5)
        assert expl["scope"] == "local_sample_explanation"
        assert "risk_score" in expl
        assert len(expl["top_drivers"]) == 5
        assert expl["additivity_error"] < 1e-4

    def test_08_local_scope_xai_cfg42_quadratic_shares(self, pm_runner):
        sample_scada = {
            "Torque": 50.0,
            "Vibration": 12.5,  # heavily elevated vibration anomaly
            "Bearing_Temp_SolidEnd": 65.0,
            "Bearing_Temp_LiquidEnd": 63.0
        }

        expl = pm_runner.explain("cfg42", sample_scada)
        assert expl["scope"] == "local_sample_explanation"
        assert expl["primary_driver"] == "Vibration"
        total_share = sum(item["share_pct"] for item in expl["attribution_shares"])
        assert 99.0 <= total_share <= 101.0  # within rounding tolerance

    def test_09_predict_and_explain_combined_interface(self, pm_runner):
        sample_scada = {
            "Torque": 50.0,
            "Vibration": 1.1,
            "Bearing_Temp_SolidEnd": 52.0,
            "Bearing_Temp_LiquidEnd": 49.0
        }
        res = pm_runner.predict_and_explain("cfg42", sample_scada)
        assert "state" in res
        assert "local_explanation" in res
        assert res["local_explanation"]["scope"] == "local_sample_explanation"

    def test_10_rock_drill_official_validation_heldout_dataset(self, pm_runner):
        """Verify evaluation against official held-out validation dataset (Units 7 & 8: 16,396 cycles)."""
        val_res = pm_runner.validate_module("rock_drill")
        assert val_res["validation_samples"] == 16396
        assert "7" in val_res["individuals_evaluated"] or 7 in val_res["individuals_evaluated"]
        assert "8" in val_res["individuals_evaluated"] or 8 in val_res["individuals_evaluated"]
        assert 0.0 <= val_res["mean_prediction_confidence"] <= 1.0
        assert len(val_res["predicted_class_distribution"]) > 0

    def test_11_rock_drill_official_test_heldout_dataset(self, pm_runner):
        """Verify evaluation against official held-out test dataset (Unit 3: 3,184 cycles)."""
        test_df = pm_runner.test_module("rock_drill")
        assert len(test_df) == 3184
        assert "predicted_fault" in test_df.columns
        assert "confidence" in test_df.columns
        assert test_df["confidence"].min() >= 0.0

    def test_12_vibration_cbm_official_test_dataset(self, pm_runner):
        """Verify evaluation against official held-out test dataset (800 blind bursts)."""
        test_df = pm_runner.test_module("vibration_cbm")
        assert len(test_df) == 800
        assert "failure_risk_probability" in test_df.columns
        assert "predicted_severity" in test_df.columns
        assert "health_index" in test_df.columns
        assert "cbm_interval_hours" in test_df.columns
        assert 0.0 <= test_df["failure_risk_probability"].min() <= 1.0
        assert 0.0 <= test_df["failure_risk_probability"].max() <= 1.0
