"""Base model interface for credit risk models."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
import joblib


class BaseCreditModel(ABC):
    """Abstract base class for all credit risk models."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.model = None
        self.is_fitted = False
        self.feature_names: Optional[list] = None

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseCreditModel":
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        pass

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        return None

    def save(self, path: str) -> None:
        joblib.dump({"model": self.model, "config": self.config}, path)

    def load(self, path: str) -> "BaseCreditModel":
        data = joblib.load(path)
        self.model = data["model"]
        self.config = data["config"]
        self.is_fitted = True
        return self
