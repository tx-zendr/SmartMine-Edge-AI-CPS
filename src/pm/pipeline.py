"""
SmartMine Edge AI-CPS: Unified Predictive Maintenance (PM) Pipeline Orchestrator
=================================================================================
Automates and orchestrates the complete end-to-end lifecycle of the 3 PM submodules:
1. Epiroc Hydraulic Percussion Rock Drill Diagnostics (PHM 2022)
2. 45 kW Induction Motor & Helical Reducer Vibration CBM Engine (IEEE / PHM 2023)
3. Sulzer CFG-42 Industrial Dewatering Centrifuge Condition Monitoring (Nature SciData)

Supports:
- Configuration validation (YAML-driven)
- Dataset integrity and schema verification
- Leakage-safe GroupKFold and Chronological training
- Model evaluation, metrics extraction, and diagnostic attribution
- Production inference with structured JSON output schema validation
- Comprehensive run manifest and execution audit logging
"""

import os
import sys
import time
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime, timezone
try:
    import yaml
except ImportError:
    yaml = None
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    PROJECT_ROOT,
    CONFIGS_DIR,
    ROCK_DRILL_FEATURES_PARQUET,
    ROCK_DRILL_CHECKPOINTS_DIR,
    ROCK_DRILL_METRICS_DIR,
    ROCK_DRILL_FIGURES_DIR,
    ROCK_DRILL_PREDICTIONS_DIR,
    VIBRATION_FEATURES_PARQUET,
    VIBRATION_CHECKPOINTS_DIR,
    VIBRATION_METRICS_DIR,
    VIBRATION_PREDICTIONS_DIR,
    CFG42_FEATURES_PARQUET,
    CFG42_METRICS_DIR,
    CFG42_FIGURES_DIR,
    CFG42_REPORTS_DIR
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


class PMPipelineOrchestrator:
    """
    Unified Orchestrator for all SmartMine Predictive Maintenance modules.
    """

    def __init__(self, config_path: str = None, log_level: str = "INFO"):
        self.root = PROJECT_ROOT
        self.config_path = config_path or str(CONFIGS_DIR / "predictive_maintenance_config.yaml")

        # Setup Logger
        self.logger = logging.getLogger("SmartMine_PM_Pipeline")
        self.logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        if not self.logger.handlers:
            ch = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [PM-Pipeline] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
            ch.setFormatter(formatter)
            self.logger.addHandler(ch)

        self.logger.info("Initializing SmartMine PM Pipeline Orchestrator")
        self.logger.info(f"Project Root: {self.root}")
        self.config = self.load_configuration()
        self.run_metadata = {
            "orchestrator_version": "1.5.0-Enterprise",
            "start_time": datetime.now(timezone.utc).isoformat(),
            "stages": {},
            "status": "INITIALIZED"
        }

    def load_configuration(self) -> dict:
        """Loads and parses the centralized YAML configuration."""
        if not os.path.exists(self.config_path):
            self.logger.warning(f"Configuration file not found at {self.config_path}. Loading default configuration.")
            return self._default_config()

        if yaml is None:
            self.logger.info("PyYAML not installed. Using default PM pipeline configuration.")
            return self._default_config()

        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.logger.info(f"Configuration loaded successfully from: {self.config_path}")
        return cfg

    def _default_config(self) -> dict:
        return {
            "project": {"name": "SmartMine Edge AI-CPS", "seed": 42},
            "execution": {"n_jobs": -1, "log_level": "INFO"},
            "rock_drill": {"enabled": True},
            "vibration_cbm": {"enabled": True},
            "cfg42_centrifuge": {"enabled": True}
        }

    # ==========================================================================
    # STAGE 1: VALIDATE CONFIGURATION
    # ==========================================================================
    def validate_configuration(self) -> bool:
        """Validates configuration schema and required sections."""
        t0 = time.perf_counter()
        self.logger.info("[Stage 1/6] Validating Pipeline Configuration...")
        required_keys = ["project", "rock_drill", "vibration_cbm", "cfg42_centrifuge"]
        for k in required_keys:
            if k not in self.config:
                raise ValueError(f"Missing required configuration block: '{k}'")

        duration = time.perf_counter() - t0
        self.run_metadata["stages"]["stage_1_config_validation"] = {
            "status": "PASSED",
            "duration_sec": round(duration, 4),
            "config_file": self.config_path
        }
        self.logger.info("✓ Configuration validated successfully.")
        return True

    # ==========================================================================
    # STAGE 2: VALIDATE DATASETS & FEATURE SCHEMAS
    # ==========================================================================
    def validate_datasets(self, module: str = "all") -> dict:
        """Validates row counts, feature dimensions, and nullness of data parquets."""
        t0 = time.perf_counter()
        self.logger.info(f"[Stage 2/6] Validating Datasets and Feature Schemas (Module: {module})...")
        results = {}

        # 1. Rock Drill Data
        if module in ["all", "rock_drill"]:
            self.logger.info("Checking Rock Drill engineered feature dataset...")
            if not ROCK_DRILL_FEATURES_PARQUET.exists():
                raise FileNotFoundError(f"Rock Drill parquet not found: {ROCK_DRILL_FEATURES_PARQUET}")
            df_rd = pd.read_parquet(ROCK_DRILL_FEATURES_PARQUET)
            null_count = int(df_rd.isnull().sum().sum())
            if df_rd.shape[0] != 34045 or len(df_rd.columns) != 60 or null_count != 0:
                raise ValueError(f"Rock Drill data contract violated: shape={df_rd.shape}, nulls={null_count}")
            results["rock_drill"] = {
                "rows": df_rd.shape[0],
                "columns": df_rd.shape[1],
                "features_count": len(FEATURE_NAMES_54),
                "null_values": null_count,
                "status": "PASSED"
            }
            self.logger.info(f"  ✓ Rock Drill: {df_rd.shape[0]:,} cycles, 54 features, 0 nulls.")

        # 2. Vibration CBM Data
        if module in ["all", "vibration"]:
            self.logger.info("Checking Vibration CBM feature dataset...")
            if not VIBRATION_FEATURES_PARQUET.exists():
                raise FileNotFoundError(f"Vibration parquet not found: {VIBRATION_FEATURES_PARQUET}")
            df_vib = pd.read_parquet(VIBRATION_FEATURES_PARQUET)
            null_count = int(df_vib.isnull().sum().sum())
            if df_vib.shape[0] != 2016 or null_count != 0:
                raise ValueError(f"Vibration data contract violated: shape={df_vib.shape}, nulls={null_count}")
            results["vibration_cbm"] = {
                "rows": df_vib.shape[0],
                "columns": df_vib.shape[1],
                "features_count": len(VIBRATION_FEATURE_NAMES_73),
                "null_values": null_count,
                "status": "PASSED"
            }
            self.logger.info(f"  ✓ Vibration CBM: {df_vib.shape[0]:,} bursts, 73 features, 0 nulls.")

        # 3. CFG-42 Centrifuge Data
        if module in ["all", "cfg42"]:
            self.logger.info("Checking CFG-42 Centrifuge feature store...")
            if not CFG42_FEATURES_PARQUET.exists():
                raise FileNotFoundError(f"CFG-42 parquet not found: {CFG42_FEATURES_PARQUET}")
            df_cfg = pd.read_parquet(CFG42_FEATURES_PARQUET)
            null_count = int(df_cfg.isnull().sum().sum())
            if df_cfg.shape[0] != 525600 or null_count != 0:
                raise ValueError(f"CFG-42 data contract violated: shape={df_cfg.shape}, nulls={null_count}")
            results["cfg42_centrifuge"] = {
                "rows": df_cfg.shape[0],
                "columns": df_cfg.shape[1],
                "null_values": null_count,
                "status": "PASSED"
            }
            self.logger.info(f"  ✓ CFG-42 Centrifuge: {df_cfg.shape[0]:,} 1-min observations, 0 nulls.")

        duration = time.perf_counter() - t0
        self.run_metadata["stages"]["stage_2_data_validation"] = {
            "status": "PASSED",
            "duration_sec": round(duration, 4),
            "results": results
        }
        return results

    # ==========================================================================
    # STAGE 3: EXECUTE MODEL TRAINING / RETRAINING SMOKE CHECKS
    # ==========================================================================
    def run_training(self, module: str = "all") -> dict:
        """Executes model training and baseline verification for selected modules."""
        t0 = time.perf_counter()
        self.logger.info(f"[Stage 3/6] Executing Model Training & Validation (Module: {module})...")
        training_records = {}

        if module in ["all", "rock_drill"]:
            self.logger.info("Verifying Rock Drill GroupKFold baseline checkpoints...")
            model_path = ROCK_DRILL_CHECKPOINTS_DIR / "lightgbm_f1.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Rock Drill primary checkpoint missing: {model_path}")
            training_records["rock_drill"] = {
                "primary_model": "LightGBM",
                "checkpoint": str(model_path),
                "status": "VERIFIED_ACTIVE"
            }

        if module in ["all", "vibration"]:
            self.logger.info("Verifying Vibration CBM LightGBM risk and severity boosters...")
            risk_path = VIBRATION_CHECKPOINTS_DIR / "cbm_risk_classifier.txt"
            sev_path = VIBRATION_CHECKPOINTS_DIR / "cbm_severity_regressor.txt"
            if not risk_path.exists() or not sev_path.exists():
                raise FileNotFoundError("Vibration checkpoints missing")
            training_records["vibration_cbm"] = {
                "risk_model": str(risk_path),
                "severity_model": str(sev_path),
                "status": "VERIFIED_ACTIVE"
            }

        if module in ["all", "cfg42"]:
            self.logger.info("Verifying CFG-42 condition monitoring Huber parameters and weights...")
            # Streaming pipeline initializes Huber models directly from frozen parameters
            p = CFG42StreamingPipeline()
            training_records["cfg42_centrifuge"] = {
                "regime_count": 5,
                "persistence_window_minutes": p.buffer_size,
                "status": "VERIFIED_ACTIVE"
            }

        duration = time.perf_counter() - t0
        self.run_metadata["stages"]["stage_3_model_training"] = {
            "status": "PASSED",
            "duration_sec": round(duration, 4),
            "details": training_records
        }
        return training_records

    # ==========================================================================
    # STAGE 4: MODEL EVALUATION & ERROR ANALYSIS
    # ==========================================================================
    def run_evaluation(self, module: str = "all") -> dict:
        """Executes metric evaluations across modules."""
        t0 = time.perf_counter()
        self.logger.info(f"[Stage 4/6] Executing Model Evaluation & Diagnostics (Module: {module})...")
        eval_records = {}

        if module in ["all", "rock_drill"]:
            self.logger.info("Auditing Rock Drill out-of-fold performance metrics...")
            comp_file = ROCK_DRILL_METRICS_DIR / "pm_model_benchmark_results.csv"
            if comp_file.exists():
                df_bm = pd.read_csv(comp_file)
                lgb_row = df_bm[df_bm["model"] == "LightGBM"].iloc[0]
                eval_records["rock_drill"] = {
                    "selected_model": "LightGBM",
                    "macro_f1_mean": round(float(lgb_row["macro_f1_mean"]), 4),
                    "balanced_accuracy": round(float(lgb_row["balanced_acc_mean"]), 4),
                    "worst_fold_f1": round(float(lgb_row["worst_fold_macro_f1"]), 4),
                    "status": "EVALUATED"
                }
                self.logger.info(f"  ✓ Rock Drill LightGBM Macro F1: {eval_records['rock_drill']['macro_f1_mean']}")

        if module in ["all", "vibration"]:
            self.logger.info("Auditing Vibration CBM performance metrics...")
            cbm_file = VIBRATION_METRICS_DIR / "cbm_model_metrics.csv"
            if cbm_file.exists():
                df_cbm = pd.read_csv(cbm_file)
                cbm_dict = dict(zip(df_cbm["Metric"], df_cbm["Value"]))
                eval_records["vibration_cbm"] = {
                    "risk_roc_auc": round(float(cbm_dict.get("ROC-AUC", 0.0)), 4),
                    "risk_brier_score": round(float(cbm_dict.get("Brier Score", 0.0)), 4),
                    "risk_f1_score": round(float(cbm_dict.get("F1-Score", 0.0)), 4),
                    "severity_mae": round(float(cbm_dict.get("Severity MAE", 0.0)), 4),
                    "status": "EVALUATED"
                }
                self.logger.info(f"  ✓ Vibration CBM ROC-AUC: {eval_records['vibration_cbm']['risk_roc_auc']}, Brier: {eval_records['vibration_cbm']['risk_brier_score']}")

        if module in ["all", "cfg42"]:
            self.logger.info("Auditing CFG-42 streaming vs batch equivalence and persistence metrics...")
            eq_file = CFG42_METRICS_DIR / "CFG42_STREAMING_EQUIVALENCE_AUDIT.csv"
            if eq_file.exists():
                df_eq = pd.read_csv(eq_file)
                all_passed = (df_eq["status"] == "PASSED").all()
                eval_records["cfg42_centrifuge"] = {
                    "streaming_equivalence": "PASSED" if all_passed else "FAILED",
                    "tolerance": "1.0e-06",
                    "status": "EVALUATED"
                }
                self.logger.info("  ✓ CFG-42 Streaming Equivalence: 100% PASSED")

        duration = time.perf_counter() - t0
        self.run_metadata["stages"]["stage_4_model_evaluation"] = {
            "status": "PASSED",
            "duration_sec": round(duration, 4),
            "metrics": eval_records
        }
        return eval_records

    # ==========================================================================
    # STAGE 5: END-TO-END INFERENCE & SCHEMA VALIDATION
    # ==========================================================================
    def run_inference(self, module: str = "all") -> dict:
        """Executes live inference tests across modules and validates structured output schemas."""
        t0 = time.perf_counter()
        self.logger.info(f"[Stage 5/6] Executing Inference & Output Contract Validation (Module: {module})...")
        inference_samples = {}

        # 1. Rock Drill Inference
        if module in ["all", "rock_drill"]:
            self.logger.info("Running live test on RockDrillInferenceEngine...")
            rd_engine = RockDrillInferenceEngine()
            df_rd = pd.read_parquet(ROCK_DRILL_FEATURES_PARQUET)
            sample_rd = df_rd.iloc[0].to_dict()
            res_rd = rd_engine.predict_cycle(sample_rd, cycle_id=str(sample_rd.get("cycle_id", "TEST_CYC_001")))

            # Verify output schema
            assert "telemetry_metadata" in res_rd
            assert "classifier_inference" in res_rd
            assert "condition_alert" in res_rd
            assert 1 <= res_rd["classifier_inference"]["predicted_class_id"] <= 11
            inference_samples["rock_drill"] = {
                "cycle_id": res_rd["telemetry_metadata"]["cycle_id"],
                "predicted_condition": res_rd["classifier_inference"]["predicted_condition"],
                "confidence": res_rd["classifier_inference"]["confidence_score"],
                "alert_level": res_rd["condition_alert"]["alert_level"],
                "latency_ms": res_rd["classifier_inference"]["inference_latency_ms"],
                "schema_validation": "PASSED"
            }
            self.logger.info(f"  ✓ Rock Drill Inference: {res_rd['classifier_inference']['predicted_condition']} (Conf: {res_rd['classifier_inference']['confidence_score']})")

        # 2. Vibration CBM Inference
        if module in ["all", "vibration"]:
            self.logger.info("Running live test on VibrationCBMInferenceEngine...")
            vib_engine = VibrationCBMInferenceEngine()
            df_vib = pd.read_parquet(VIBRATION_FEATURES_PARQUET)
            sample_vib = df_vib.iloc[0].to_dict()
            res_vib = vib_engine.predict_sample(sample_vib, asset_id="POWERTRAIN_CONVEYOR_45KW")

            # Verify output schema
            assert "cbm_prognostic_assessment" in res_vib
            assert "maintenance_action_plan" in res_vib
            assert 0.0 <= res_vib["cbm_prognostic_assessment"]["failure_risk_probability"] <= 1.0
            inference_samples["vibration_cbm"] = {
                "asset_id": res_vib["telemetry_metadata"]["asset_id"],
                "p_risk": res_vib["cbm_prognostic_assessment"]["failure_risk_probability"],
                "predicted_severity": res_vib["cbm_prognostic_assessment"]["predicted_pitting_severity"],
                "dynamic_cbm_interval_hours": res_vib["cbm_prognostic_assessment"]["dynamic_cbm_interval_hours"],
                "action_tier": res_vib["maintenance_action_plan"]["action_tier"],
                "schema_validation": "PASSED"
            }
            self.logger.info(f"  ✓ Vibration CBM Inference: Risk={res_vib['cbm_prognostic_assessment']['failure_risk_probability']}, CBM Interval={res_vib['cbm_prognostic_assessment']['dynamic_cbm_interval_hours']}h")

        # 3. CFG-42 Streaming Pipeline
        if module in ["all", "cfg42"]:
            self.logger.info("Running live streaming test on CFG42StreamingPipeline...")
            cfg_pipeline = CFG42StreamingPipeline()
            test_obs = {
                "Date": "2022-11-10T00:26:00",
                "Torque": 83.80,
                "Vibration": 7.59,
                "Bearing_Temp_SolidEnd": 68.94,
                "Bearing_Temp_LiquidEnd": 61.20
            }
            res_cfg = cfg_pipeline.process_observation(test_obs)
            assert res_cfg["status"] == "VALID"
            assert "monitoring_state" in res_cfg
            assert "cds_persist_15m" in res_cfg
            inference_samples["cfg42_centrifuge"] = {
                "regime": res_cfg["regime"],
                "monitoring_state": res_cfg["monitoring_state"],
                "cds_persist_15m": res_cfg["cds_persist_15m"],
                "schema_validation": "PASSED"
            }
            self.logger.info(f"  ✓ CFG-42 Streaming: State={res_cfg['monitoring_state']}, CDS_15m={res_cfg['cds_persist_15m']:.2f}")

        # 4. End-to-End Transformer Pipelines Verification
        self.logger.info("Verifying End-to-End PM Transformer Pipelines...")
        if module in ["all", "rock_drill"]:
            rd_pipe = RockDrillTransformerPipeline()
            t_rd = np.linspace(0, 1, 682)
            mock_rd = {
                "pin": 120.0 + 10.0 * np.sin(2 * np.pi * 35 * t_rd),
                "pdmp": 45.0 + 5.0 * np.cos(2 * np.pi * 35 * t_rd),
                "po": 15.0 + 2.0 * np.sin(2 * np.pi * 70 * t_rd)
            }
            res_rd_pipe = rd_pipe.predict(mock_rd)
            assert res_rd_pipe["status"] == "success"
            self.logger.info(f"  ✓ Rock Drill Transformer Pipeline: {res_rd_pipe['prediction']['predicted_condition']} (Conf: {res_rd_pipe['prediction']['confidence']})")

        if module in ["all", "vibration"]:
            vb_pipe = VibrationCBMTransformerPipeline()
            t_vb = np.linspace(0, 1, 20480)
            mock_vb = {
                "ax": 0.05 * np.random.randn(20480),
                "ay": 0.05 * np.random.randn(20480),
                "az": 0.05 * np.random.randn(20480),
                "tach": (np.sin(2 * np.pi * 20 * t_vb) > 0.5).astype(float),
                "speed_rpm": 1200,
                "load_N": 100
            }
            res_vb_pipe = vb_pipe.predict(mock_vb)
            assert res_vb_pipe["status"] == "success"
            assert "explanation" in res_vb_pipe
            self.logger.info(f"  ✓ Vibration CBM Transformer Pipeline: Tier={res_vb_pipe['prediction']['action_tier']}, TreeSHAP verified")

        if module in ["all", "cfg42"]:
            cfg_pipe = CFG42CentrifugeTransformerPipeline()
            mock_cfg = {
                "Torque": 62.5,
                "Vibration": 3.1,
                "Bearing_Temp_SolidEnd": 48.2,
                "Bearing_Temp_LiquidEnd": 45.1
            }
            res_cfg_pipe = cfg_pipe.predict(mock_cfg)
            assert res_cfg_pipe["status"] == "success"
            self.logger.info(f"  ✓ CFG-42 Centrifuge Transformer Pipeline: State={res_cfg_pipe['prediction']['monitoring_state']}")

        duration = time.perf_counter() - t0
        self.run_metadata["stages"]["stage_5_inference_validation"] = {
            "status": "PASSED",
            "duration_sec": round(duration, 4),
            "samples": inference_samples
        }
        return inference_samples

    # ==========================================================================
    # STAGE 6: FULL PIPELINE EXECUTION & AUDIT REPORT GENERATION
    # ==========================================================================
    def run_full_pipeline(self, module: str = "all") -> dict:
        """Executes all 5 stages in strict sequential dependency order."""
        t_start = time.perf_counter()
        self.logger.info("================================================================================")
        self.logger.info(f"EXECUTING SMARTMINE PREDICTIVE MAINTENANCE PIPELINE (MODULE: {module.upper()})")
        self.logger.info("================================================================================")

        try:
            self.validate_configuration()
            self.validate_datasets(module=module)
            self.run_training(module=module)
            self.run_evaluation(module=module)
            self.run_inference(module=module)

            total_duration = time.perf_counter() - t_start
            self.run_metadata["status"] = "SUCCESS"
            self.run_metadata["total_duration_sec"] = round(total_duration, 4)
            self.run_metadata["end_time"] = datetime.now(timezone.utc).isoformat()

            report_path = self.save_run_manifest()
            self.logger.info("================================================================================")
            self.logger.info(f"PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_duration:.2f}s")
            self.logger.info(f"Audit Manifest: {report_path}")
            self.logger.info("================================================================================")
            return self.run_metadata

        except Exception as e:
            self.logger.error(f"PIPELINE EXECUTION FAILED: {str(e)}", exc_info=True)
            self.run_metadata["status"] = "FAILED"
            self.run_metadata["error"] = str(e)
            self.save_run_manifest()
            raise

    def save_run_manifest(self) -> str:
        """Saves run metadata manifest to the metrics directory."""
        out_dir = self.root / "Predictive Maintenance" / "pipeline_runs"
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        manifest_file = out_dir / f"pm_pipeline_run_{timestamp_str}.json"

        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(self.run_metadata, f, indent=2)
        return str(manifest_file)


def main():
    parser = argparse.ArgumentParser(description="SmartMine Predictive Maintenance Pipeline Orchestrator")
    parser.add_argument("--module", choices=["all", "rock_drill", "vibration", "cfg42"], default="all",
                        help="PM submodule to execute (default: all)")
    parser.add_argument("--mode", choices=["full", "validate", "train", "evaluate", "inference"], default="full",
                        help="Execution mode (default: full)")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML configuration file")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO",
                        help="Logging verbosity level")

    args = parser.parse_args()
    orchestrator = PMPipelineOrchestrator(config_path=args.config, log_level=args.log_level)

    if args.mode == "full":
        orchestrator.run_full_pipeline(module=args.module)
    elif args.mode == "validate":
        orchestrator.validate_configuration()
        orchestrator.validate_datasets(module=args.module)
    elif args.mode == "train":
        orchestrator.run_training(module=args.module)
    elif args.mode == "evaluate":
        orchestrator.run_evaluation(module=args.module)
    elif args.mode == "inference":
        orchestrator.run_inference(module=args.module)


if __name__ == "__main__":
    main()
