"""
SmartMine Edge AI-CPS: Predictive Maintenance (PM) Package
===========================================================
Unified, modular architecture separating:
  - src.pm.core: Base and specialized Transformer pipelines & training
  - src.pm.explainability: Local-scope interpretability (TreeSHAP & attribution shares)
  - src.pm.inference: Production inference runner (PredictiveMaintenanceRunner)
"""

# Core Transformer Pipelines
from src.pm.core.base import BasePMPipeline
from src.pm.core.rock_drill_pipeline import (
    RockDrillPipeline,
    RockDrillFeatureExtractor,
    FEATURE_NAMES_54,
    CLASS_NAMES,
    ALERT_LEVEL_MAP
)
from src.pm.core.vibration_cbm_pipeline import (
    VibrationCBMPipeline,
    VibrationFeatureExtractor,
    VIBRATION_FEATURE_NAMES_73,
    WEIBULL_BETA,
    ETA_NOMINAL_HOURS,
    RELIABILITY_TARGET
)
from src.pm.core.cfg42_pipeline import (
    CFG42Pipeline,
    HUBER_BASELINES
)

# Local Scope Interpretability
from src.pm.explainability.local_explainer import PMLocalExplainer

# Unified Inference Runner
from src.pm.inference.runner import PredictiveMaintenanceRunner

# Backward-Compatibility Exports
from src.pm.inference_rock_drill import RockDrillInferenceEngine, SUBSYSTEM_MAP
from src.pm.inference_vibration_cbm import VibrationCBMInferenceEngine
from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline
from src.pm.transformer_pipelines import (
    RockDrillTransformerPipeline,
    VibrationCBMTransformerPipeline,
    CFG42CentrifugeTransformerPipeline,
    get_pm_pipeline,
    predict_pm,
    PMFactory,
    PMBasePipeline
)

__all__ = [
    # Unified Production Runner
    "PredictiveMaintenanceRunner",
    # Core Pipelines
    "BasePMPipeline",
    "RockDrillPipeline",
    "RockDrillFeatureExtractor",
    "VibrationCBMPipeline",
    "VibrationFeatureExtractor",
    "CFG42Pipeline",
    # Explainability
    "PMLocalExplainer",
    # Legacy & Backward-Compatible Aliases
    "PMBasePipeline",
    "PMFactory",
    "RockDrillInferenceEngine",
    "VibrationCBMInferenceEngine",
    "CFG42StreamingPipeline",
    "RockDrillTransformerPipeline",
    "VibrationCBMTransformerPipeline",
    "CFG42CentrifugeTransformerPipeline",
    "get_pm_pipeline",
    "predict_pm",
    # Constants
    "CLASS_NAMES",
    "FEATURE_NAMES_54",
    "ALERT_LEVEL_MAP",
    "SUBSYSTEM_MAP",
    "VIBRATION_FEATURE_NAMES_73",
    "WEIBULL_BETA",
    "ETA_NOMINAL_HOURS",
    "RELIABILITY_TARGET",
    "HUBER_BASELINES"
]
