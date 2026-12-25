"""
Centralized Configuration and Portable Path Management for SmartMine Edge AI-CPS
=================================================================================
Resolves repository-relative defaults cleanly while allowing external asset locations
via environment variables (`SMARTMINE_DATASETS_DIR`, `SMARTMINE_MODELS_DIR`,
`SMARTMINE_REPORTS_DIR`, `SMARTMINE_WORKSPACE_DIR`).
"""

import os
from pathlib import Path
from typing import Iterable, Optional

from src.env_config import load_repo_env, resolve_env_path

# Repository root (dynamically resolved relative to src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_repo_env(PROJECT_ROOT)


def _env_path(var_name: str, default: Path) -> Path:
    return resolve_env_path(var_name, default, PROJECT_ROOT)


# Core source, apps, training, tests, and config directories
SRC_DIR = PROJECT_ROOT / "src"
SRC_PM_DIR = SRC_DIR / "pm"
SRC_RO_DIR = SRC_DIR / "resource_optimization"
SRC_MODELS_CODE_DIR = SRC_DIR / "models_code"
APPS_DIR = PROJECT_ROOT / "apps"
BACKEND_DIR = APPS_DIR / "backend"
FRONTEND_DIR = APPS_DIR / "frontend"
FASTAPI_EDGE_DIR = BACKEND_DIR / "fastapi_edge"
TRAINING_DIR = PROJECT_ROOT / "training"
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment"
TESTS_DIR = PROJECT_ROOT / "tests"
CONFIGS_DIR = PROJECT_ROOT / "configs"
WEB_DIR = FASTAPI_EDGE_DIR

# Configurable Data Stores (defaults to repo-relative ./data, ignored in Git)
DATA_DIR = _env_path("SMARTMINE_DATASETS_DIR", PROJECT_ROOT / "data")
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"

# Raw Data Subdirectories
RAW_PM_DIR = DATA_RAW / "pm"
RAW_ROCK_DRILL_DIR = RAW_PM_DIR / "phm_rock_drill"
RAW_CFG42_DIR = RAW_PM_DIR / "cfg42"
RAW_RO_DIR = Path(os.environ.get("SMARTMINE_RO_RAW_DIR", "").strip() or (DATA_RAW / "ro"))
RAW_ENERGY_DIR = DATA_RAW / "energy"
RAW_SUPPORTING_DIR = DATA_RAW / "supporting"

# Processed Data Subdirectories
PROCESSED_PM_DIR = DATA_PROCESSED / "pm"
PROCESSED_PM_CFG42 = PROCESSED_PM_DIR / "cfg42"
PROCESSED_PM_ROCK_DRILL = PROCESSED_PM_DIR / "phm_rock_drill"
PROCESSED_PM_VIBRATION = PROCESSED_PM_DIR / "phm_vibration_2023"
PROCESSED_RO = DATA_PROCESSED / "ro"


def resolve_data_file(*candidates: Path) -> Path:
    """Return the first existing file candidate, falling back to repo-relative ./data."""
    repo_data = PROJECT_ROOT / "data"
    expanded: list[Path] = []
    for cand in candidates:
        if cand is None:
            continue
        expanded.append(cand)
        try:
            rel = cand.relative_to(DATA_DIR)
            expanded.append(repo_data / rel)
        except ValueError:
            pass
    for cand in expanded:
        if cand.is_file():
            return cand
    return expanded[0]


# Feature Parquets & Reference Tables (support both standard data/ tree and flat training_data/ bundle)
CFG42_FEATURES_PARQUET = resolve_data_file(
    PROCESSED_PM_CFG42 / "cfg42_engineered_features.parquet",
    DATA_DIR / "pm" / "cfg42_engineered_features.parquet",
)
CFG42_FEATURES_SAMPLE = PROCESSED_PM_CFG42 / "cfg42_engineered_features_sample.csv"
CFG42_RAW_DATA = resolve_data_file(
    RAW_CFG42_DIR / "CFG_42_EDS_Data_clean.csv",
    DATA_DIR / "CFG_42_EDS_Data_clean.csv",
)

ROCK_DRILL_FEATURES_PARQUET = resolve_data_file(
    PROCESSED_PM_ROCK_DRILL / "phm_rock_drill_features.parquet",
    DATA_DIR / "pm" / "phm_rock_drill_features.parquet",
)
ROCK_DRILL_FEATURES_CSV = PROCESSED_PM_ROCK_DRILL / "phm_rock_drill_features.csv"
ROCK_DRILL_VAL_IND7_PARQUET = resolve_data_file(PROCESSED_PM_ROCK_DRILL / "phm_rock_drill_val_ind7.parquet")
ROCK_DRILL_VAL_IND8_PARQUET = resolve_data_file(PROCESSED_PM_ROCK_DRILL / "phm_rock_drill_val_ind8.parquet")
ROCK_DRILL_TEST_IND3_PARQUET = resolve_data_file(PROCESSED_PM_ROCK_DRILL / "phm_rock_drill_test_ind3.parquet")
ROCK_DRILL_REF_CYCLES_PARQUET = resolve_data_file(
    PROCESSED_PM_ROCK_DRILL / "phm_rock_drill_reserved_ref_cycles.parquet",
    DATA_DIR / "pm" / "phm_rock_drill_reserved_ref_cycles.parquet",
)

VIBRATION_FEATURES_PARQUET = resolve_data_file(
    PROCESSED_PM_VIBRATION / "phm_vibration_features.parquet",
    DATA_DIR / "pm" / "phm_vibration_features.parquet",
)
VIBRATION_FEATURES_CSV = PROCESSED_PM_VIBRATION / "phm_vibration_features.csv"
VIBRATION_TEST_FEATURES_PARQUET = resolve_data_file(PROCESSED_PM_VIBRATION / "phm_vibration_test_features.parquet")

HAULAGE_BEFORE_CLEANED = resolve_data_file(PROCESSED_RO / "haulage_before_cleaned.parquet")
HAULAGE_AFTER_CLEANED = resolve_data_file(PROCESSED_RO / "haulage_after_cleaned.parquet")

# Configurable Models & Active Checkpoints (defaults to repo-relative ./models, ignored in Git)
MODELS_DIR = _env_path("SMARTMINE_MODELS_DIR", PROJECT_ROOT / "models")
ROCK_DRILL_CHECKPOINTS_DIR = (
    MODELS_DIR / "rock_drill"
    if (MODELS_DIR / "rock_drill").exists()
    else (MODELS_DIR / "model_files" if (MODELS_DIR / "model_files").exists() else MODELS_DIR / "rock_drill")
)
VIBRATION_CHECKPOINTS_DIR = (
    MODELS_DIR / "vibration_cbm"
    if (MODELS_DIR / "vibration_cbm").exists()
    else (MODELS_DIR / "model_files" if (MODELS_DIR / "model_files").exists() else MODELS_DIR / "vibration_cbm")
)

# Reports & Documentation
REPORTS_DIR = _env_path("SMARTMINE_REPORTS_DIR", PROJECT_ROOT / "reports")
DOCS_DIR = PROJECT_ROOT / "docs"
LOCAL_WORKSPACE = _env_path("SMARTMINE_WORKSPACE_DIR", PROJECT_ROOT / ".local_workspace")
WS_LOGS = LOCAL_WORKSPACE / "logs"
WS_SIMULATION_RESULTS = LOCAL_WORKSPACE / "simulation_results"
WS_ARTIFACTS = LOCAL_WORKSPACE / "generated_artifacts"

# Output & Metric Paths (written inside disposable local workspace or ./models/model_output)
PM_ROCK_DRILL_DIR = PROJECT_ROOT
PM_CFG42_DIR = PROJECT_ROOT
PM_VIBRATION_DIR = PROJECT_ROOT
RO_MOD_DIR = PROJECT_ROOT
ROCK_DRILL_METRICS_DIR = WS_ARTIFACTS / "PHM2022_Rock_Drill_Diagnostics_outputs" / "metrics"
ROCK_DRILL_PREDICTIONS_DIR = WS_ARTIFACTS / "PHM2022_Rock_Drill_Diagnostics_outputs" / "predictions"
ROCK_DRILL_XAI_TENSORS_DIR = WS_ARTIFACTS / "PHM2022_Rock_Drill_Diagnostics_outputs" / "xai_tensors"
ROCK_DRILL_FIGURES_DIR = WS_ARTIFACTS / "PHM2022_Rock_Drill_Diagnostics_figures"
CFG42_METRICS_DIR = WS_ARTIFACTS / "CFG42_Centrifuge_Condition_Monitoring_models_and_outputs" / "metrics"
CFG42_CANDIDATE_ANOMALIES_CSV = CFG42_METRICS_DIR / "cfg42_candidate_anomalies.csv"
CFG42_FIGURES_DIR = WS_ARTIFACTS / "CFG42_Centrifuge_Condition_Monitoring_figures"
CFG42_REPORTS_DIR = REPORTS_DIR
VIBRATION_METRICS_DIR = WS_ARTIFACTS / "PHM2023_Electric_Motor_Vibration_CBM_outputs" / "metrics"
VIBRATION_PREDICTIONS_DIR = WS_ARTIFACTS / "PHM2023_Electric_Motor_Vibration_CBM_outputs" / "predictions"
VIBRATION_FIGURES_DIR = WS_ARTIFACTS / "PHM2023_Electric_Motor_Vibration_CBM_figures"
RO_METRICS_DIR = WS_ARTIFACTS / "Real_Haulage_Dispatch_Optimization_outputs" / "metrics"
RO_FIGURES_DIR = WS_ARTIFACTS / "Real_Haulage_Dispatch_Optimization_figures"

ROCK_DRILL_TRAIN_DIR = RAW_ROCK_DRILL_DIR / "Data_Challenge_PHM2022_training_data"
ROCK_DRILL_VAL_DIR = RAW_ROCK_DRILL_DIR / "Data_Challenge_PHM2022_validation_data"
ROCK_DRILL_TEST_DIR = RAW_ROCK_DRILL_DIR / "Data_Challenge_PHM2022_testing_data"
ROCK_DRILL_PROCESSED_DATA = PROCESSED_PM_ROCK_DRILL


def ensure_dirs() -> None:
    """Create local runtime workspace directories when explicitly requested."""
    for d in [
        DATA_RAW, DATA_PROCESSED, MODELS_DIR,
        LOCAL_WORKSPACE, WS_LOGS, WS_SIMULATION_RESULTS,
    ]:
        d.mkdir(parents=True, exist_ok=True)
