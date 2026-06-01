"""Logistic regression with scorecard generation."""

import logging
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE

from src.models.base_model import BaseCreditModel
from src.config import Config

logger = logging.getLogger(__name__)


class LogisticCreditModel(BaseCreditModel):
    """Logistic regression baseline with built-in feature selection."""

    def __init__(self, config: Optional[Config] = None):
        cfg = config or Config()
        super().__init__(cfg.get("models.logistic_regression", {}))

        self.C = self.config.get("C", 1.0)
        self.class_weight = self.config.get("class_weight", "balanced")
        self.max_iter = self.config.get("max_iter", 1000)
        self.solver = self.config.get("solver", "lbfgs")
        self.penalty = self.config.get("penalty", "l2")
        self.use_rfe = self.config.get("use_rfe", False)
        self.n_features_rfe = self.config.get("n_features_rfe", 10)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LogisticCreditModel":
        logger.info("Training logistic regression model")
        self.feature_names = X.columns.tolist()

        self.model = LogisticRegression(
            C=self.C,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            solver=self.solver,
            penalty=self.penalty,
            random_state=42,
        )

        if self.use_rfe and X.shape[1] > self.n_features_rfe:
            selector = RFE(self.model, n_features_to_select=self.n_features_rfe)
            selector.fit(X, y)
            self.model = selector.estimator_
            self.selected_features = X.columns[selector.support_].tolist()
            self.feature_names = self.selected_features
        else:
            self.model.fit(X, y)
            self.selected_features = self.feature_names

        self.is_fitted = True
        logger.info(f"Logistic regression fitted. Features: {len(self.selected_features)}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return self.model.predict(X[self.selected_features] if hasattr(self, "selected_features") else X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        X_use = X[self.selected_features] if hasattr(self, "selected_features") else X
        return self.model.predict_proba(X_use)[:, 1]

    def get_feature_importance(self) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        coef = self.model.coef_[0]
        importance = np.abs(coef)

        df = pd.DataFrame({
            "feature": self.selected_features if hasattr(self, "selected_features") else self.feature_names,
            "coefficient": coef,
            "abs_coefficient": importance,
        }).sort_values("abs_coefficient", ascending=False)

        return df

    def get_scorecard_params(self) -> Dict[str, Any]:
        """Return parameters for scorecard conversion."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return {
            "intercept": float(self.model.intercept_[0]),
            "coefficients": dict(zip(
                (self.selected_features if hasattr(self, "selected_features") else self.feature_names),
                self.model.coef_[0].tolist()
            )),
        }
