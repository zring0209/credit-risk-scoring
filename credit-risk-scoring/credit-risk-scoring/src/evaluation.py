"""Model evaluation metrics and validation framework."""

import logging
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report, brier_score_loss,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.model_selection import StratifiedKFold

from src.models.base_model import BaseCreditModel
from src.config import Config

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive evaluation for credit risk models."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.cv_folds = self.config.get("evaluation.cv_folds", 5)
        self.threshold_method = self.config.get("evaluation.threshold_method", "youden")

    def evaluate(
        self, model: BaseCreditModel, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, float]:
        y_proba = model.predict_proba(X)
        y_pred = model.predict(X)

        metrics = {
            "auc": roc_auc_score(y, y_proba),
            "ks": self._calculate_ks(y, y_proba),
            "gini": 2 * roc_auc_score(y, y_proba) - 1,
            "brier_score": brier_score_loss(y, y_proba),
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "f1": f1_score(y, y_pred, zero_division=0),
        }

        return metrics

    def cross_validate(
        self, model_class, X: pd.DataFrame, y: pd.Series, **model_kwargs
    ) -> pd.DataFrame:
        kfold = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        results = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = model_class(**model_kwargs)
            model.fit(X_train, y_train)
            metrics = self.evaluate(model, X_val, y_val)
            metrics["fold"] = fold + 1
            results.append(metrics)

        df = pd.DataFrame(results)
        mean_row = df.mean(numeric_only=True).to_dict()
        mean_row["fold"] = "mean"
        std_row = df.std(numeric_only=True).to_dict()
        std_row["fold"] = "std"

        df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
        return df

    def _calculate_ks(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ks = np.max(np.abs(tpr - fpr))
        return ks

    def get_optimal_threshold(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        if self.threshold_method == "youden":
            fpr, tpr, thresholds = roc_curve(y_true, y_proba)
            j_scores = tpr - fpr
            optimal_idx = np.argmax(j_scores)
            return thresholds[optimal_idx]
        else:
            precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            optimal_idx = np.argmax(f1_scores[:-1])
            return thresholds[optimal_idx]

    def confusion_matrix_analysis(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        return {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0,
            "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0,
            "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
            "false_negative_rate": fn / (fn + tp) if (fn + tp) > 0 else 0,
        }

    def generate_report(
        self, model: BaseCreditModel, X: pd.DataFrame, y: pd.Series
    ) -> Dict:
        y_proba = model.predict_proba(X)
        y_pred = model.predict(X)
        threshold = self.get_optimal_threshold(y, y_proba)

        report = {
            "metrics": self.evaluate(model, X, y),
            "optimal_threshold": float(threshold),
            "confusion_matrix": self.confusion_matrix_analysis(y, y_pred),
            "classification_report": classification_report(y, y_pred, output_dict=True),
        }

        return report
