"""Random Forest model for credit risk prediction."""

import logging
from typing import Optional
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.models.base_model import BaseCreditModel
from src.config import Config

logger = logging.getLogger(__name__)


class RandomForestCreditModel(BaseCreditModel):
    """Random Forest classifier with balanced class weights."""

    def __init__(self, config: Optional[Config] = None):
        cfg = config or Config()
        super().__init__(cfg.get("models.random_forest", {}))

        self.n_estimators = self.config.get("n_estimators", 200)
        self.max_depth = self.config.get("max_depth", 12)
        self.min_samples_split = self.config.get("min_samples_split", 10)
        self.min_samples_leaf = self.config.get("min_samples_leaf", 5)
        self.class_weight = self.config.get("class_weight", "balanced")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestCreditModel":
        logger.info("Training Random Forest model")
        self.feature_names = X.columns.tolist()

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            random_state=42,
            n_jobs=-1,
        )

        self.model.fit(X, y)
        self.is_fitted = True
        logger.info("Random Forest model fitted")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        importance = self.model.feature_importances_
        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)

        return df
