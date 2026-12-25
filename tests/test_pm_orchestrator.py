"""
Automated Test Suite for Predictive Maintenance Pipeline Orchestrator
====================================================================
Tests:
1. Configuration loading and structural completeness.
2. Dataset schema validation for all 3 submodules.
3. Training stage verification.
4. Evaluation stage and metric auditing.
5. Production inference and output schema conformance.
6. Full end-to-end execution and JSON run manifest creation.
"""

import unittest
import os
import json
from pathlib import Path

from src.pm.pipeline import PMPipelineOrchestrator


class TestPMPipelineOrchestrator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.orchestrator = PMPipelineOrchestrator(log_level="WARNING")

    def test_01_config_validation(self):
        """Verify configuration validation passes."""
        res = self.orchestrator.validate_configuration()
        self.assertTrue(res)

    def test_02_datasets_validation(self):
        """Verify dataset validation for all modules."""
        results = self.orchestrator.validate_datasets(module="all")
        self.assertIn("rock_drill", results)
        self.assertIn("vibration_cbm", results)
        self.assertIn("cfg42_centrifuge", results)
        self.assertEqual(results["rock_drill"]["status"], "PASSED")
        self.assertEqual(results["vibration_cbm"]["status"], "PASSED")
        self.assertEqual(results["cfg42_centrifuge"]["status"], "PASSED")

    def test_03_training_stage(self):
        """Verify training checkpoints verification."""
        records = self.orchestrator.run_training(module="all")
        self.assertEqual(records["rock_drill"]["status"], "VERIFIED_ACTIVE")
        self.assertEqual(records["vibration_cbm"]["status"], "VERIFIED_ACTIVE")
        self.assertEqual(records["cfg42_centrifuge"]["status"], "VERIFIED_ACTIVE")

    def test_04_evaluation_stage(self):
        """Verify evaluation audit extraction."""
        evals = self.orchestrator.run_evaluation(module="all")
        self.assertIn("rock_drill", evals)
        self.assertIn("vibration_cbm", evals)
        self.assertIn("cfg42_centrifuge", evals)
        self.assertGreater(evals["rock_drill"]["macro_f1_mean"], 0.80)
        self.assertGreater(evals["vibration_cbm"]["risk_roc_auc"], 0.85)
        self.assertEqual(evals["cfg42_centrifuge"]["streaming_equivalence"], "PASSED")

    def test_05_inference_stage(self):
        """Verify live inference output contracts."""
        inf = self.orchestrator.run_inference(module="all")
        self.assertEqual(inf["rock_drill"]["schema_validation"], "PASSED")
        self.assertEqual(inf["vibration_cbm"]["schema_validation"], "PASSED")
        self.assertEqual(inf["cfg42_centrifuge"]["schema_validation"], "PASSED")

    def test_06_full_pipeline_run(self):
        """Verify complete full pipeline execution and manifest output."""
        metadata = self.orchestrator.run_full_pipeline(module="all")
        self.assertEqual(metadata["status"], "SUCCESS")
        self.assertIn("total_duration_sec", metadata)
        self.assertGreater(metadata["total_duration_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()
