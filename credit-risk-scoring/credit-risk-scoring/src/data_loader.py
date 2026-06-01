"""Data ingestion and preprocessing pipeline."""

import os
import logging
from typing import Tuple, Optional, List
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml

from src.config import Config

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles data loading, validation, and initial preprocessing."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.target_col = self.config.get("data.target_column", "target")
        self.id_col = self.config.get("data.id_column", "id")
        self.test_size = self.config.get("data.test_size", 0.2)
        self.val_size = self.config.get("data.validation_size", 0.1)
        self.random_state = self.config.get("project.random_state", 42)

    def load_csv(self, path: str) -> pd.DataFrame:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Data file not found: {path}")
        df = pd.read_csv(path)
        logger.info(f"Loaded {len(df)} rows from {path}")
        return df

    def load_german_credit(self) -> pd.DataFrame:
        """Load German Credit dataset from OpenML as fallback."""
        logger.info("Loading German Credit dataset from OpenML")
        X, y = fetch_openml("credit-g", version=1, as_frame=True, return_X_y=True)
        df = X.copy()
        df[self.target_col] = (y == "bad").astype(int)
        df[self.id_col] = range(len(df))
        return df

    def validate_schema(self, df: pd.DataFrame) -> None:
        required = [self.target_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if df[self.target_col].isna().sum() > 0:
            raise ValueError("Target column contains missing values")

        logger.info(f"Schema validation passed. Shape: {df.shape}")

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_df, temp_df = train_test_split(
            df,
            test_size=self.test_size + self.val_size,
            stratify=df[self.target_col],
            random_state=self.random_state,
        )
        val_ratio = self.val_size / (self.test_size + self.val_size)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=1 - val_ratio,
            stratify=temp_df[self.target_col],
            random_state=self.random_state,
        )
        logger.info(
            f"Split complete: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}"
        )
        return train_df, val_df, test_df

    def save_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        output_dir: str,
    ) -> None:
        os.makedirs(output_dir, exist_ok=True)
        train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
        test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
        logger.info(f"Saved splits to {output_dir}")
