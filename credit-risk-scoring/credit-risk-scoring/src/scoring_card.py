"""Credit scorecard generation from probability of default."""

import logging
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from src.config import Config
from src.models.logistic_model import LogisticCreditModel

logger = logging.getLogger(__name__)


class ScoreCardGenerator:
    """Convert PD to standardized credit score (300-850)."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.base_score = self.config.get("scoring_card.base_score", 500)
        self.pdo = self.config.get("scoring_card.pdo", 20)
        self.odds = self.config.get("scoring_card.odds", 50)
        self.min_score = self.config.get("scoring_card.min_score", 300)
        self.max_score = self.config.get("scoring_card.max_score", 850)

        # Precompute scaling factor
        self.factor = self.pdo / np.log(2)
        self.offset = self.base_score - self.factor * np.log(self.odds)

    def pd_to_score(self, pd: np.ndarray) -> np.ndarray:
        odds = (1 - pd) / (pd + 1e-8)
        scores = self.offset + self.factor * np.log(odds)
        return np.clip(scores, self.min_score, self.max_score).round().astype(int)

    def score_to_pd(self, scores: np.ndarray) -> np.ndarray:
        odds = np.exp((scores - self.offset) / self.factor)
        pd = 1 / (1 + odds)
        return pd

    def generate_scorecard_table(
        self, model: LogisticCreditModel, feature_bins: Optional[Dict] = None
    ) -> pd.DataFrame:
        """Generate scorecard table with points per feature bin."""
        if not isinstance(model, LogisticCreditModel):
            raise TypeError("Scorecard generation requires LogisticCreditModel")

        params = model.get_scorecard_params()
        intercept = params["intercept"]
        coefficients = params["coefficients"]

        rows = []
        for feature, coef in coefficients.items():
            if feature_bins and feature in feature_bins:
                bins = feature_bins[feature]
                for bin_name, woe_val in bins.items():
                    score_contrib = - (coef * woe_val + intercept / len(coefficients)) * self.factor
                    score_contrib = round(score_contrib)
                    rows.append({
                        "Feature": feature,
                        "Bin": bin_name,
                        "WOE": round(woe_val, 4),
                        "Coefficient": round(coef, 4),
                        "Score_Contribution": score_contrib,
                    })
            else:
                rows.append({
                    "Feature": feature,
                    "Bin": "continuous",
                    "WOE": None,
                    "Coefficient": round(coef, 4),
                    "Score_Contribution": None,
                })

        return pd.DataFrame(rows)

    def assign_rating(self, scores: np.ndarray) -> pd.Series:
        """Assign credit rating based on score ranges."""
        bins = [0, 400, 500, 600, 700, 750, 800, 850]
        labels = ["D", "C", "CC", "BBB", "BB", "A", "AA"]
        return pd.cut(scores, bins=bins, labels=labels, include_lowest=True)

    def calculate_population_stability_index(
        self, expected: np.ndarray, actual: np.ndarray, bins: int = 10
    ) -> float:
        """Calculate PSI to detect distribution shift."""
        expected_percents = pd.cut(expected, bins=bins).value_counts(normalize=True)
        actual_percents = pd.cut(actual, bins=bins).value_counts(normalize=True)

        psi = 0
        for bin_range in expected_percents.index:
            e = expected_percents.get(bin_range, 0.0001)
            a = actual_percents.get(bin_range, 0.0001)
            psi += (a - e) * np.log(a / e)

        return psi

    def get_score_distribution(self, scores: np.ndarray) -> Dict:
        return {
            "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),
            "std": float(np.std(scores)),
            "min": int(np.min(scores)),
            "max": int(np.max(scores)),
            "q25": float(np.percentile(scores, 25)),
            "q75": float(np.percentile(scores, 75)),
        }
