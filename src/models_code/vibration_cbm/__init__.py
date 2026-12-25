"""
Vibration CBM Package
=====================
Exposes inference engines, feature extractors, and XAI utilities for 45 kW powertrain.
"""

from src.pm.inference_vibration_cbm import (
    VibrationCBMInferenceEngine,
    VIBRATION_FEATURE_NAMES_73,
    WEIBULL_BETA,
    ETA_NOMINAL_HOURS,
    RELIABILITY_TARGET
)
from src.pm.transformer_pipelines import VibrationCBMTransformerPipeline

__all__ = [
    "VibrationCBMInferenceEngine",
    "VibrationCBMTransformerPipeline",
    "VIBRATION_FEATURE_NAMES_73",
    "WEIBULL_BETA",
    "ETA_NOMINAL_HOURS",
    "RELIABILITY_TARGET"
]
