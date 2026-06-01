"""Visualization utilities for credit risk analysis."""

import os
import logging
from typing import Optional, List, Dict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

from src.config import Config

logger = logging.getLogger(__name__)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 10


class RiskVisualizer:
    """Generate publication-quality plots for credit risk analysis."""

    def __init__(self, config: Optional[Config] = None, output_dir: str = "reports/figures"):
        self.config = config or Config()
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_roc_curve(
        self, y_true: np.ndarray, y_proba: np.ndarray, model_name: str = "Model", save: bool = True
    ) -> plt.Figure:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = np.trapz(tpr, fpr)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend(loc="lower right")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3)

        if save:
            path = os.path.join(self.output_dir, f"roc_curve_{model_name.lower().replace(' ', '_')}.png")
            fig.savefig(path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved ROC curve to {path}")
        return fig

    def plot_ks_curve(
        self, y_true: np.ndarray, y_proba: np.ndarray, model_name: str = "Model", save: bool = True
    ) -> plt.Figure:
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        ks_values = np.abs(tpr - fpr)
        ks_max_idx = np.argmax(ks_values)
        ks_max = ks_values[ks_max_idx]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(thresholds, tpr, label="TPR (Cumulative Good)", linewidth=2)
        ax.plot(thresholds, fpr, label="FPR (Cumulative Bad)", linewidth=2)
        ax.axvline(
            thresholds[ks_max_idx], color="r", linestyle="--",
            label=f"KS = {ks_max:.3f} at {thresholds[ks_max_idx]:.3f}"
        )
        ax.set_xlabel("Score Threshold")
        ax.set_ylabel("Cumulative Rate")
        ax.set_title(f"KS Curve - {model_name}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save:
            path = os.path.join(self.output_dir, f"ks_curve_{model_name.lower().replace(' ', '_')}.png")
            fig.savefig(path, dpi=300, bbox_inches="tight")
        return fig

    def plot_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray, save: bool = True
    ) -> plt.Figure:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Non-Default", "Default"],
                    yticklabels=["Non-Default", "Default"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")

        if save:
            path = os.path.join(self.output_dir, "confusion_matrix.png")
            fig.savefig(path, dpi=300, bbox_inches="tight")
        return fig

    def plot_feature_importance(
        self, importance_df: pd.DataFrame, top_n: int = 20, save: bool = True
    ) -> plt.Figure:
        df = importance_df.head(top_n).sort_values(importance_df.columns[1], ascending=True)

        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
        ax.barh(df.iloc[:, 0], df.iloc[:, 1], color="steelblue")
        ax.set_xlabel("Importance")
        ax.set_title(f"Top {top_n} Feature Importance")
        ax.grid(True, alpha=0.3, axis="x")

        if save:
            path = os.path.join(self.output_dir, "feature_importance.png")
            fig.savefig(path, dpi=300, bbox_inches="tight")
        return fig

    def plot_score_distribution(
        self, scores: np.ndarray, target: Optional[np.ndarray] = None, save: bool = True
    ) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(10, 6))

        if target is not None:
            df = pd.DataFrame({"score": scores, "target": target})
            for label, color in [(0, "green"), (1, "red")]:
                subset = df[df["target"] == label]["score"]
                ax.hist(subset, bins=50, alpha=0.6, label=f"{'Default' if label else 'Non-Default'}", color=color)
            ax.legend()
        else:
            ax.hist(scores, bins=50, color="steelblue", alpha=0.7, edgecolor="black")

        ax.set_xlabel("Credit Score")
        ax.set_ylabel("Frequency")
        ax.set_title("Score Distribution")
        ax.grid(True, alpha=0.3, axis="y")

        if save:
            path = os.path.join(self.output_dir, "score_distribution.png")
            fig.savefig(path, dpi=300, bbox_inches="tight")
        return fig

    def plot_iv_analysis(self, iv_df: pd.DataFrame, save: bool = True) -> plt.Figure:
        df = iv_df.sort_values("IV", ascending=True).tail(20)
        colors = ["red" if iv > 0.5 else "orange" if iv > 0.3 else "green" if iv > 0.1 else "gray"
                  for iv in df["IV"]]

        fig, ax = plt.subplots(figsize=(10, max(6, len(df) * 0.4)))
        ax.barh(df["Variable"], df["IV"], color=colors)
        ax.set_xlabel("Information Value")
        ax.set_title("Feature Predictive Power (IV Analysis)")
        ax.axvline(0.02, color="black", linestyle="--", alpha=0.5, label="Weak (0.02)")
        ax.axvline(0.1, color="black", linestyle="--", alpha=0.5, label="Medium (0.1)")
        ax.axvline(0.3, color="black", linestyle="--", alpha=0.5, label="Strong (0.3)")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="x")

        if save:
            path = os.path.join(self.output_dir, "iv_analysis.png")
            fig.savefig(path, dpi=300, bbox_inches="tight")
        return fig

    def plot_model_comparison(
        self, metrics_dict: Dict[str, Dict[str, float]], save: bool = True
    ) -> plt.Figure:
        models = list(metrics_dict.keys())
        metrics = ["auc", "ks", "gini", "f1"]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()

        for idx, metric in enumerate(metrics):
            values = [metrics_dict[m].get(metric, 0) for m in models]
            axes[idx].bar(models, values, color="steelblue")
            axes[idx].set_title(metric.upper())
            axes[idx].set_ylim(0, 1)
            axes[idx].grid(True, alpha=0.3, axis="y")
            for i, v in enumerate(values):
                axes[idx].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)

        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, "model_comparison.png")
            fig.savefig(path, dpi=300, bbox_inches="tight")
        return fig

    def plot_precision_recall_curve(
        self, y_true: np.ndarray, y_proba: np.ndarray, model_name: str = "Model", save: bool = True
    ) -> plt.Figure:
        precision, recall, _ = precision_recall_curve(y_true, y_proba)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(recall, precision, linewidth=2, label=model_name)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save:
            path = os.path.join(self.output_dir, f"pr_curve_{model_name.lower().replace(' ', '_')}.png")
            fig.savefig(path, dpi=300, bbox_inches="tight")
        return fig
