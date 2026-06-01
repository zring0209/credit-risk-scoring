"""Stacking ensemble combining multiple base models."""

import logging
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

from src.models.base_model import BaseCreditModel
from src.models.logistic_model import LogisticCreditModel
from src.models.xgboost_model import XGBoostCreditModel
from src.models.random_forest_model import RandomForestCreditModel
from src.config import Config

logger = logging.getLogger(__name__)


class EnsembleCreditModel(BaseCreditModel):
    """Stacking ensemble with meta-learner."""

    def __init__(self, config: Optional[Config] = None):
        cfg = config or Config()
        super().__init__(cfg.get("models.ensemble", {}))

        self.cv_folds = self.config.get("cv_folds", 5)
        self.meta_learner_type = self.config.get("meta_learner", "logistic_regression")
        self.base_models: Dict[str, BaseCreditModel] = {}
        self.meta_learner = None
        self._oof_predictions: Optional[Dict[str, np.ndarray]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EnsembleCreditModel":
        logger.info("Training ensemble model")
        self.feature_names = X.columns.tolist()

        # Initialize base models
        self.base_models = {
            "logistic": LogisticCreditModel(),
            "xgboost": XGBoostCreditModel(),
            "random_forest": RandomForestCreditModel(),
        }

        # Generate out-of-fold predictions for meta-learner
        oof_preds = self._generate_oof_predictions(X, y)

        # Train meta-learner on OOF predictions
        meta_features = np.column_stack([oof_preds[name] for name in self.base_models.keys()])

        if self.meta_learner_type == "logistic_regression":
            self.meta_learner = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        else:
            self.meta_learner = LogisticRegression(C=1.0, max_iter=1000, random_state=42)

        self.meta_learner.fit(meta_features, y)

        # Retrain base models on full data
        for name, model in self.base_models.items():
            logger.info(f"Retraining {name} on full dataset")
            model.fit(X, y)

        self.is_fitted = True
        logger.info("Ensemble model fitted")
        return self

    def _generate_oof_predictions(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, np.ndarray]:
        kfold = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        oof_preds = {name: np.zeros(len(X)) for name in self.base_models.keys()}

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
            logger.info(f"Ensemble fold {fold + 1}/{self.cv_folds}")
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train = y.iloc[train_idx]

            for name, model in self.base_models.items():
                model_copy = self._clone_model(model)
                model_copy.fit(X_train, y_train)
                oof_preds[name][val_idx] = model_copy.predict_proba(X_val)

        self._oof_predictions = oof_preds
        return oof_preds

    def _clone_model(self, model: BaseCreditModel) -> BaseCreditModel:
        if isinstance(model, LogisticCreditModel):
            return LogisticCreditModel()
        elif isinstance(model, XGBoostCreditModel):
            return XGBoostCreditModel()
        elif isinstance(model, RandomForestCreditModel):
            return RandomForestCreditModel()
        else:
            raise ValueError(f"Unknown model type: {type(model)}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        base_preds = np.column_stack([
            model.predict_proba(X) for model in self.base_models.values()
        ])
        return self.meta_learner.predict_proba(base_preds)[:, 1]

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        if not self.is_fitted or self.meta_learner is None:
            return None

        coef = self.meta_learner.coef_[0]
        df = pd.DataFrame({
            "model": list(self.base_models.keys()),
            "weight": coef,
            "abs_weight": np.abs(coef),
        }).sort_values("abs_weight", ascending=False)

        return df

    def get_base_predictions(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        preds = {name: model.predict_proba(X) for name, model in self.base_models.items()}
        return pd.DataFrame(preds)
