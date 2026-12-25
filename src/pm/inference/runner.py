from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union
import joblib

from src.config import MODELS_DIR
from src.pm.core.base import BasePMPipeline
from src.pm.core.rock_drill_pipeline import RockDrillPipeline
from src.pm.core.vibration_cbm_pipeline import VibrationCBMPipeline
from src.pm.core.cfg42_pipeline import CFG42Pipeline
from src.pm.explainability.local_explainer import PMLocalExplainer


def _resolve_default_output_dir() -> Path:
    candidates = [
        MODELS_DIR / "model_files",
        MODELS_DIR / "output",
        MODELS_DIR,
    ]
    for cand in candidates:
        if cand.exists() and any((cand / fn).exists() for fn in ("rock_drill_pipeline.joblib", "vibration_cbm_pipeline.joblib", "cfg42_pipeline.joblib")):
            return cand
    return MODELS_DIR / "output"


DEFAULT_OUTPUT_DIR = _resolve_default_output_dir()

MODULE_ALIASES = {
    "rock_drill": "rock_drill",
    "rock_drill_diagnostics": "rock_drill",
    "phm2022": "rock_drill",
    "drill": "rock_drill",
    "vibration": "vibration_cbm",
    "vibration_cbm": "vibration_cbm",
    "phm2023": "vibration_cbm",
    "bearing": "vibration_cbm",
    "drivetrain": "vibration_cbm",
    "cfg42": "cfg42",
    "cfg42_centrifuge": "cfg42",
    "centrifuge": "cfg42"
}

ARTIFACT_MAP = {
    "rock_drill": ("rock_drill_pipeline.joblib", RockDrillPipeline),
    "vibration_cbm": ("vibration_cbm_pipeline.joblib", VibrationCBMPipeline),
    "cfg42": ("cfg42_pipeline.joblib", CFG42Pipeline)
}


class PredictiveMaintenanceRunner:
    """Unified master runner for Predictive Maintenance inference across SmartMine assets."""

    def __init__(self, models_dir: Optional[Union[str, Path]] = None, cache_models: bool = True):
        self.models_dir = Path(models_dir) if models_dir else _resolve_default_output_dir()
        self.cache_models = cache_models
        self._loaded_pipelines: Dict[str, BasePMPipeline] = {}

    def _resolve_module_key(self, module_name: str) -> str:
        key = str(module_name).lower().strip()
        if key not in MODULE_ALIASES:
            valid = list(MODULE_ALIASES.keys())
            raise ValueError(f"Unknown PM module '{module_name}'. Valid options: {valid}")
        return MODULE_ALIASES[key]

    def get_pipeline(self, module_name: str) -> BasePMPipeline:
        """Retrieves or loads the serialized pipeline artifact for the requested module."""
        mod_key = self._resolve_module_key(module_name)
        if self.cache_models and mod_key in self._loaded_pipelines:
            return self._loaded_pipelines[mod_key]

        file_name, cls = ARTIFACT_MAP[mod_key]
        artifact_path = self.models_dir / file_name

        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model pipeline artifact for '{mod_key}' not found at: {artifact_path}. "
                "Provision local checkpoints or run the training pipeline first."
            )

        pipeline = cls.load(artifact_path)
        if self.cache_models:
            self._loaded_pipelines[mod_key] = pipeline
        return pipeline

    def predict(self, module: str, raw_data: Any, **kwargs) -> Dict[str, Any]:
        """Executes end-to-end inference from raw sensor inputs through the trained pipeline artifact."""
        t0 = time.perf_counter()
        pipeline = self.get_pipeline(module)
        output = pipeline.predict(raw_data, **kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        output["execution_profiling"] = {
            "latency_ms": round(latency_ms, 2),
            "engine": "PredictiveMaintenanceRunner",
            "artifact": ARTIFACT_MAP[self._resolve_module_key(module)][0]
        }
        return output

    def explain(self, module: str, raw_data: Any, top_k: int = 5) -> Dict[str, Any]:
        """Provides decoupled local-scope interpretability for this specific input sample."""
        pipeline = self.get_pipeline(module)
        return PMLocalExplainer.explain(
            module_name=module,
            pipeline=pipeline,
            raw_data=raw_data,
            top_k=top_k
        )

    def predict_and_explain(self, module: str, raw_data: Any, top_k: int = 5, **kwargs) -> Dict[str, Any]:
        """Convenience method combining inference and local explanation."""
        res = self.predict(module=module, raw_data=raw_data, **kwargs)
        res["local_explanation"] = self.explain(module=module, raw_data=raw_data, top_k=top_k)
        return res

    def validate_module(self, module: str, **kwargs) -> Dict[str, Any]:
        """Runs validation against the module's official held-out validation dataset."""
        pipeline = self.get_pipeline(module)
        if hasattr(pipeline, "validate_on_heldout_dataset"):
            return pipeline.validate_on_heldout_dataset(**kwargs)
        raise NotImplementedError(f"Module '{module}' does not have a separate validation dataset.")

    def test_module(self, module: str, **kwargs) -> Any:
        """Runs testing against the module's official held-out test dataset."""
        pipeline = self.get_pipeline(module)
        if hasattr(pipeline, "predict_test_dataset"):
            return pipeline.predict_test_dataset(**kwargs)
        raise NotImplementedError(f"Module '{module}' does not have a separate test dataset.")

    @staticmethod
    def list_available_modules() -> List[str]:
        return ["rock_drill", "vibration_cbm", "cfg42"]
