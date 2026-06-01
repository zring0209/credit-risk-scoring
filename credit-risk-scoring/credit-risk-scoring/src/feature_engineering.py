"""Feature engineering with IV/WOE analysis and optimal binning."""

import logging
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder

from src.config import Config

logger = logging.getLogger(__name__)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """End-to-end feature engineering pipeline."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.iv_threshold = self.config.get("feature_engineering.iv_threshold", 0.02)
        self.woe_bins = self.config.get("feature_engineering.woe_bins", 10)
        self.corr_threshold = self.config.get("feature_engineering.correlation_threshold", 0.85)
        self.outlier_method = self.config.get("feature_engineering.outlier_method", "iqr")
        self.outlier_multiplier = self.config.get("feature_engineering.outlier_multiplier", 1.5)

        self._scaler = StandardScaler()
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._woe_mappings: Dict[str, Dict] = {}
        self._iv_table: Optional[pd.DataFrame] = None
        self._selected_features: List[str] = []
        self._feature_stats: Dict = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureEngineer":
        logger.info("Starting feature engineering fit")
        df = X.copy()

        # Identify column types
        self.numerical_cols = self._get_numerical_cols(df)
        self.categorical_cols = self._get_categorical_cols(df)

        # Handle missing values
        df = self._handle_missing(df)

        # Handle outliers
        df = self._handle_outliers(df)

        # Calculate IV for all features
        self._iv_table = self._calculate_iv_all(df, y)

        # Select features based on IV
        self._selected_features = self._iv_table[
            self._iv_table["IV"] >= self.iv_threshold
        ]["Variable"].tolist()

        # Remove highly correlated features
        self._selected_features = self._remove_correlated(df, self._selected_features)

        # Fit WOE encoders for selected features
        for col in self._selected_features:
            if col in self.categorical_cols or df[col].nunique() <= self.woe_bins:
                self._woe_mappings[col] = self._calculate_woe(df[col], y)
            else:
                bins = self._optimal_binning(df[col], y, self.woe_bins)
                self._woe_mappings[col] = self._calculate_woe_binned(df[col], y, bins)

        # Fit scaler on numerical features
        num_selected = [c for c in self._selected_features if c in self.numerical_cols]
        if num_selected:
            self._scaler.fit(df[num_selected])

        logger.info(f"Selected {len(self._selected_features)} features")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = self._handle_missing(df)
        df = self._handle_outliers(df)

        result = pd.DataFrame(index=df.index)

        for col in self._selected_features:
            if col in self._woe_mappings:
                result[col] = self._apply_woe(df[col], self._woe_mappings[col])
            elif col in self.numerical_cols:
                result[col] = df[col]
            else:
                result[col] = df[col]

        # Scale numerical features
        num_cols = [c for c in self._selected_features if c in self.numerical_cols]
        if num_cols:
            result[num_cols] = self._scaler.transform(result[num_cols])

        return result

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        self.fit(X, y)
        return self.transform(X)

    def _get_numerical_cols(self, df: pd.DataFrame) -> List[str]:
        return df.select_dtypes(include=[np.number]).columns.tolist()

    def _get_categorical_cols(self, df: pd.DataFrame) -> List[str]:
        return df.select_dtypes(include=["object", "category"]).columns.tolist()

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in df.columns:
            if df[col].isna().sum() > 0:
                if df[col].dtype in [np.float64, np.int64]:
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0], inplace=True)
        return df

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.outlier_method != "iqr":
            return df
        df = df.copy()
        for col in self._get_numerical_cols(df):
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - self.outlier_multiplier * IQR
            upper = Q3 + self.outlier_multiplier * IQR
            df[col] = df[col].clip(lower, upper)
        return df

    def _optimal_binning(self, x: pd.Series, y: pd.Series, max_bins: int) -> List[float]:
        """Monotonic optimal binning using decision tree splits."""
        from sklearn.tree import DecisionTreeClassifier

        dt = DecisionTreeClassifier(max_leaf_nodes=max_bins, random_state=42)
        dt.fit(x.values.reshape(-1, 1), y)
        thresholds = [-np.inf] + sorted(dt.tree_.threshold[dt.tree_.threshold != -2]) + [np.inf]
        return thresholds

    def _calculate_woe(self, x: pd.Series, y: pd.Series) -> Dict:
        """Calculate WOE for categorical variables."""
        df = pd.DataFrame({"x": x, "y": y})
        grouped = df.groupby("x")["y"].agg(["count", "sum"])
        grouped["non_event"] = grouped["count"] - grouped["sum"]

        total_event = grouped["sum"].sum()
        total_non_event = grouped["non_event"].sum()

        grouped["event_rate"] = grouped["sum"] / total_event
        grouped["non_event_rate"] = grouped["non_event"] / total_non_event

        # Smoothing to avoid division by zero
        grouped["woe"] = np.log(
            (grouped["event_rate"] + 0.0001) / (grouped["non_event_rate"] + 0.0001)
        )
        return grouped["woe"].to_dict()

    def _calculate_woe_binned(self, x: pd.Series, y: pd.Series, bins: List[float]) -> Dict:
        """Calculate WOE for binned continuous variables."""
        df = pd.DataFrame({"x": pd.cut(x, bins=bins, duplicates="drop"), "y": y})
        grouped = df.groupby("x", observed=False)["y"].agg(["count", "sum"])
        grouped["non_event"] = grouped["count"] - grouped["sum"]

        total_event = grouped["sum"].sum()
        total_non_event = grouped["non_event"].sum()

        grouped["event_rate"] = grouped["sum"] / total_event
        grouped["non_event_rate"] = grouped["non_event"] / total_non_event
        grouped["woe"] = np.log(
            (grouped["event_rate"] + 0.0001) / (grouped["non_event_rate"] + 0.0001)
        )
        return grouped["woe"].to_dict()

    def _apply_woe(self, x: pd.Series, woe_map: Dict) -> pd.Series:
        if pd.api.types.is_numeric_dtype(x) and not all(k in woe_map for k in x.dropna().unique()):
            # Binned continuous
            bins = sorted([k for k in woe_map.keys() if isinstance(k, pd.Interval)])
            return pd.cut(x, bins=[b.left for b in bins] + [bins[-1].right]).map(woe_map)
        return x.map(woe_map).fillna(0)

    def _calculate_iv(self, x: pd.Series, y: pd.Series) -> float:
        """Calculate Information Value for a single feature."""
        if x.dtype == "object" or x.nunique() <= 20:
            woe_map = self._calculate_woe(x, y)
            df = pd.DataFrame({"x": x, "y": y})
            grouped = df.groupby("x")["y"].agg(["count", "sum"])
        else:
            bins = self._optimal_binning(x, y, self.woe_bins)
            df = pd.DataFrame({"x": pd.cut(x, bins=bins, duplicates="drop"), "y": y})
            grouped = df.groupby("x", observed=False)["y"].agg(["count", "sum"])

        grouped["non_event"] = grouped["count"] - grouped["sum"]
        total_event = grouped["sum"].sum()
        total_non_event = grouped["non_event"].sum()

        if total_event == 0 or total_non_event == 0:
            return 0.0

        grouped["event_rate"] = grouped["sum"] / total_event
        grouped["non_event_rate"] = grouped["non_event"] / total_non_event

        grouped["iv"] = (grouped["event_rate"] - grouped["non_event_rate"]) * np.log(
            (grouped["event_rate"] + 0.0001) / (grouped["non_event_rate"] + 0.0001)
        )
        return grouped["iv"].sum()

    def _calculate_iv_all(self, df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        results = []
        for col in df.columns:
            try:
                iv = self._calculate_iv(df[col], y)
                results.append({"Variable": col, "IV": iv})
            except Exception as e:
                logger.warning(f"Failed to calculate IV for {col}: {e}")
                results.append({"Variable": col, "IV": 0.0})

        iv_df = pd.DataFrame(results).sort_values("IV", ascending=False).reset_index(drop=True)

        # Categorize predictive power
        def iv_category(iv: float) -> str:
            if iv < 0.02:
                return "Useless"
            elif iv < 0.1:
                return "Weak"
            elif iv < 0.3:
                return "Medium"
            elif iv < 0.5:
                return "Strong"
            else:
                return "Suspicious"

        iv_df["Predictive_Power"] = iv_df["IV"].apply(iv_category)
        return iv_df

    def _remove_correlated(self, df: pd.DataFrame, features: List[str]) -> List[str]:
        if len(features) < 2:
            return features

        corr_matrix = df[features].corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper.columns if any(upper[column] > self.corr_threshold)]

        # Keep the one with higher IV
        if to_drop and self._iv_table is not None:
            iv_dict = dict(zip(self._iv_table["Variable"], self._iv_table["IV"]))
            for col in to_drop:
                correlated = upper[upper[col] > self.corr_threshold].index.tolist()
                if correlated:
                    corr_to_compare = [c for c in correlated if c in features]
                    if corr_to_compare:
                        ivs = {c: iv_dict.get(c, 0) for c in corr_to_compare + [col]}
                        keep = max(ivs, key=ivs.get)
                        drop_candidates = [c for c in corr_to_compare + [col] if c != keep]
                        to_drop = [d for d in to_drop if d not in drop_candidates]

        return [f for f in features if f not in to_drop]

    def get_iv_table(self) -> pd.DataFrame:
        if self._iv_table is None:
            raise ValueError("IV table not calculated. Call fit() first.")
        return self._iv_table

    def get_selected_features(self) -> List[str]:
        return self._selected_features
