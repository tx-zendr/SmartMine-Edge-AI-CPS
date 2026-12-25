import abc
import joblib
from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class BasePMPipeline(BaseEstimator, TransformerMixin, abc.ABC):
    """Abstract base class for all SmartMine Predictive Maintenance pipelines.

    Encapsulates the end-to-end flow:
    Validation -> Imputation -> Feature Extraction -> Scaling -> Inference -> Output Formatting.
    """

    def __init__(self):
        self.is_fitted = False
        self.pipeline_name = self.__class__.__name__

    @abc.abstractmethod
    def validate_input(self, raw_data: Any) -> Dict[str, Any]:
        """Validate input structure, channel availability, and value domains."""
        pass

    @abc.abstractmethod
    def clean_and_impute(self, validated_data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply pre-fitted imputation and noise reduction."""
        pass

    @abc.abstractmethod
    def extract_features(self, cleaned_data: Dict[str, Any]) -> pd.DataFrame:
        """Extract domain-specific physical/statistical feature vectors."""
        pass

    @abc.abstractmethod
    def predict_internal(self, features: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Execute model inference using encapsulated model weights."""
        pass

    @abc.abstractmethod
    def format_output(self, raw_data: Any, inference_res: Dict[str, Any]) -> Dict[str, Any]:
        """Format the final standardized prediction telemetry dictionary."""
        pass

    def fit(self, X: Any, y: Any = None):
        """Fit transformer/model parameters on training data."""
        self.is_fitted = True
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        """Transform raw input into feature representation."""
        validated = self.validate_input(X)
        cleaned = self.clean_and_impute(validated)
        return self.extract_features(cleaned)

    def predict(self, raw_data: Any, **kwargs) -> Dict[str, Any]:
        """Execute end-to-end inference from raw sensor data to formatted prediction."""
        validated = self.validate_input(raw_data)
        cleaned = self.clean_and_impute(validated)
        features = self.extract_features(cleaned)
        inference_res = self.predict_internal(features, **kwargs)
        return self.format_output(raw_data, inference_res)

    def save(self, file_path: Union[str, Path]) -> None:
        """Serialize the entire fitted pipeline into a single artifact file."""
        target = Path(file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target, compress=3)

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "BasePMPipeline":
        """Deserialize a fitted pipeline artifact."""
        target = Path(file_path)
        if not target.exists():
            raise FileNotFoundError(f"Pipeline artifact not found: {target}")
        pipeline = joblib.load(target)
        if not isinstance(pipeline, cls):
            raise TypeError(f"Loaded artifact is {type(pipeline)}, expected {cls}")
        return pipeline
