"""Unit tests for feature engineering module."""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import FeatureEngineer


@pytest.fixture
def sample_data():
    np.random.seed(42)
    n = 1000
    return pd.DataFrame({
        "num_1": np.random.normal(0, 1, n),
        "num_2": np.random.normal(5, 2, n),
        "cat_1": np.random.choice(["A", "B", "C"], n),
        "target": np.random.binomial(1, 0.2, n),
    })


def test_iv_calculation(sample_data):
    y = sample_data.pop("target")
    engineer = FeatureEngineer()
    engineer.fit(sample_data, y)

    iv_table = engineer.get_iv_table()
    assert not iv_table.empty
    assert "Variable" in iv_table.columns
    assert "IV" in iv_table.columns
    assert all(iv_table["IV"] >= 0)


def test_feature_selection(sample_data):
    y = sample_data.pop("target")
    engineer = FeatureEngineer()
    engineer.fit(sample_data, y)

    selected = engineer.get_selected_features()
    assert isinstance(selected, list)
    assert len(selected) <= len(sample_data.columns)


def test_transform_shape(sample_data):
    y = sample_data.pop("target")
    engineer = FeatureEngineer()
    engineer.fit(sample_data, y)

    transformed = engineer.transform(sample_data)
    assert len(transformed) == len(sample_data)
    assert not transformed.isna().any().any()
