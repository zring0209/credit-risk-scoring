"""Unit tests for model implementations."""

import pytest
import pandas as pd
import numpy as np
from src.models.logistic_model import LogisticCreditModel
from src.models.xgboost_model import XGBoostCreditModel
from src.models.random_forest_model import RandomForestCreditModel
from src.models.ensemble_model import EnsembleCreditModel


@pytest.fixture
def sample_features():
    np.random.seed(42)
    return pd.DataFrame({
        "f1": np.random.normal(0, 1, 500),
        "f2": np.random.normal(5, 2, 500),
        "f3": np.random.choice([0, 1], 500),
    })


@pytest.fixture
def sample_target():
    np.random.seed(42)
    return pd.Series(np.random.binomial(1, 0.2, 500))


class TestLogisticModel:
    def test_fit_predict(self, sample_features, sample_target):
        model = LogisticCreditModel()
        model.fit(sample_features, sample_target)

        preds = model.predict(sample_features)
        proba = model.predict_proba(sample_features)

        assert len(preds) == len(sample_features)
        assert len(proba) == len(sample_features)
        assert all((proba >= 0) & (proba <= 1))

    def test_feature_importance(self, sample_features, sample_target):
        model = LogisticCreditModel()
        model.fit(sample_features, sample_target)

        importance = model.get_feature_importance()
        assert importance is not None
        assert len(importance) == len(sample_features.columns)


class TestXGBoostModel:
    def test_fit_predict(self, sample_features, sample_target):
        model = XGBoostCreditModel()
        model.fit(sample_features, sample_target)

        preds = model.predict(sample_features)
        proba = model.predict_proba(sample_features)

        assert len(preds) == len(sample_features)
        assert all((proba >= 0) & (proba <= 1))


class TestEnsembleModel:
    def test_fit_predict(self, sample_features, sample_target):
        model = EnsembleCreditModel()
        model.fit(sample_features, sample_target)

        preds = model.predict(sample_features)
        proba = model.predict_proba(sample_features)

        assert len(preds) == len(sample_features)
        assert all((proba >= 0) & (proba <= 1))
