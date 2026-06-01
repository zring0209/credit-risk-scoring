"""XGBoost gradient boosting model for credit risk."""

import logging
from typing import Optional
import pandas as pd
import numpy as np
import xgboost as xgb

from src.models.base_model import BaseCreditModel
from src.config import Config

logger = logging.getLogger(__name__)


class XGBoostCreditModel(BaseCreditModel):
    """XGBoost classifier with early stopping."""

    def __init__(self, config: Optional[Config] = None):
        cfg = config or Config()
        super().__init__(cfg.get("models.xgboost", {}))

        self.n_estimators = self.config.get("n_estimators", 200)
        self.max_depth = self.config.get("max_depth", 6)
        self.learning_rate = self.config.get("learning_rate", 0.1)
        self.subsample = self.config.get("subsample", 0.8)
        self.colsample_bytree = self.config.get("colsample_bytree", 0.8)
        self.scale_pos_weight = self.config.get("scale_pos_weight", 1)
        self.eval_metric = self.config.get("eval_metric", "auc")
        self.early_stopping_rounds = self.config.get("early_stopping_rounds", 20)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostCreditModel":
        logger.info("Training XGBoost model")
        self.feature_names = X.columns.tolist()

        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=self.scale_pos_weight,
            eval_metric=self.eval_metric,
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )

        self.model.fit(X, y)
        self.is_fitted = True
        logger.info("XGBoost model fitted")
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
