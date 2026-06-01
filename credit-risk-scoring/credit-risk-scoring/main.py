"""Main entry point for credit risk scoring pipeline."""

import os
import sys
import argparse
import logging
from typing import Optional
import pandas as pd
import numpy as np
import joblib

from src.config import Config
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.models.logistic_model import LogisticCreditModel
from src.models.xgboost_model import XGBoostCreditModel
from src.models.random_forest_model import RandomForestCreditModel
from src.models.ensemble_model import EnsembleCreditModel
from src.evaluation import ModelEvaluator
from src.scoring_card import ScoreCardGenerator
from src.visualization import RiskVisualizer
from src.utils.logger import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Credit Risk Scoring Pipeline")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "preprocess", "train", "evaluate", "scorecard"],
                        help="Pipeline execution mode")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to input CSV data")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                        help="Path to configuration file")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to saved model for evaluation")
    parser.add_argument("--output_dir", type=str, default="reports",
                        help="Output directory for reports")
    parser.add_argument("--use_sample", action="store_true",
                        help="Use generated sample data")
    return parser.parse_args()


def generate_sample_data(n_samples: int = 5000, output_path: str = "data/sample") -> str:
    """Generate synthetic credit data for demonstration."""
    np.random.seed(42)

    n_defaults = int(n_samples * 0.15)
    n_non_defaults = n_samples - n_defaults

    def make_group(n, is_default):
        income = np.random.lognormal(10.5, 0.5, n) if not is_default else np.random.lognormal(10.0, 0.7, n)
        loan_amount = income * np.random.uniform(0.3, 2.0, n)
        debt_to_income = np.random.beta(2, 5, n) * 0.6 if not is_default else np.random.beta(3, 3, n) * 0.8
        credit_history = np.random.poisson(60, n) if not is_default else np.random.poisson(30, n)
        num_inquiries = np.random.poisson(1, n) if not is_default else np.random.poisson(4, n)
        age = np.random.randint(22, 65, n)

        employment = np.random.choice(
            ["full_time", "part_time", "self_employed", "unemployed"],
            n, p=[0.6, 0.15, 0.2, 0.05] if not is_default else [0.3, 0.2, 0.3, 0.2]
        )
        education = np.random.choice(
            ["high_school", "bachelor", "master", "phd"],
            n, p=[0.2, 0.5, 0.25, 0.05] if not is_default else [0.4, 0.35, 0.2, 0.05]
        )

        return pd.DataFrame({
            "id": range(n),
            "age": age,
            "income": income,
            "loan_amount": loan_amount,
            "loan_term": np.random.choice([12, 24, 36, 48, 60], n),
            "debt_to_income": debt_to_income,
            "credit_history_length": credit_history,
            "num_inquiries": num_inquiries,
            "employment_type": employment,
            "education": education,
            "marital_status": np.random.choice(["single", "married", "divorced"], n),
            "has_mortgage": np.random.binomial(1, 0.4, n),
            "has_credit_card": np.random.binomial(1, 0.7, n),
            "target": int(is_default),
        })

    df = pd.concat([make_group(n_non_defaults, 0), make_group(n_defaults, 1)], ignore_index=True)
    df["id"] = range(len(df))

    os.makedirs(output_path, exist_ok=True)
    path = os.path.join(output_path, "sample_credit_data.csv")
    df.to_csv(path, index=False)
    return path


def run_full_pipeline(args: argparse.Namespace, logger: logging.Logger) -> None:
    """Execute complete pipeline from data to scorecard."""
    logger.info("=" * 60)
    logger.info("CREDIT RISK SCORING PIPELINE")
    logger.info("=" * 60)

    config = Config(args.config)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Data loading
    if args.use_sample or args.data_path is None:
        logger.info("Generating sample data...")
        args.data_path = generate_sample_data()

    loader = DataLoader(config)
    df = loader.load_csv(args.data_path)
    loader.validate_schema(df)

    # Split data
    target_col = config.get("data.target_column", "target")
    id_col = config.get("data.id_column", "id")

    X = df.drop(columns=[target_col, id_col])
    y = df[target_col]

    train_df, val_df, test_df = loader.split_data(df)
    X_train = train_df.drop(columns=[target_col, id_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col, id_col])
    y_val = val_df[target_col]
    X_test = test_df.drop(columns=[target_col, id_col])
    y_test = test_df[target_col]

    # Feature engineering
    logger.info("Feature engineering...")
    engineer = FeatureEngineer(config)
    X_train_fe = engineer.fit_transform(X_train, y_train)
    X_val_fe = engineer.transform(X_val)
    X_test_fe = engineer.transform(X_test)

    iv_table = engineer.get_iv_table()
    logger.info(f"
Top 10 features by IV:
{iv_table.head(10).to_string()}")

    # Save processed data
    loader.save_splits(
        pd.concat([X_train_fe, y_train.reset_index(drop=True)], axis=1),
        pd.concat([X_val_fe, y_val.reset_index(drop=True)], axis=1),
        pd.concat([X_test_fe, y_test.reset_index(drop=True)], axis=1),
        "data/processed",
    )

    # Model training
    logger.info("Training models...")
    models = {
        "LogisticRegression": LogisticCreditModel(config),
        "XGBoost": XGBoostCreditModel(config),
        "RandomForest": RandomForestCreditModel(config),
        "Ensemble": EnsembleCreditModel(config),
    }

    trained_models = {}
    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train_fe, y_train)
        trained_models[name] = model
        model.save(f"models/{name.lower()}.pkl")

    # Evaluation
    logger.info("Evaluating models...")
    evaluator = ModelEvaluator(config)
    visualizer = RiskVisualizer(config, output_dir=os.path.join(args.output_dir, "figures"))

    all_metrics = {}
    for name, model in trained_models.items():
        metrics = evaluator.evaluate(model, X_test_fe, y_test)
        all_metrics[name] = metrics
        logger.info(f"{name} metrics: {metrics}")

        y_proba = model.predict_proba(X_test_fe)
        visualizer.plot_roc_curve(y_test, y_proba, name)
        visualizer.plot_ks_curve(y_test, y_proba, name)

        if model.get_feature_importance() is not None:
            visualizer.plot_feature_importance(model.get_feature_importance())

    visualizer.plot_model_comparison(all_metrics)

    # Scorecard generation
    logger.info("Generating scorecard...")
    scorecard = ScoreCardGenerator(config)

    best_model = trained_models["LogisticRegression"]
    y_proba = best_model.predict_proba(X_test_fe)
    scores = scorecard.pd_to_score(y_proba)

    visualizer.plot_score_distribution(scores, y_test.values)

    score_table = scorecard.generate_scorecard_table(best_model)
    score_table.to_csv(os.path.join(args.output_dir, "scorecard_table.csv"), index=False)

    ratings = scorecard.assign_rating(scores)
    rating_dist = pd.Series(ratings).value_counts().sort_index()
    logger.info(f"Rating distribution:
{rating_dist}")

    # Summary report
    summary = {
        "dataset_size": len(df),
        "default_rate": float(y.mean()),
        "selected_features": engineer.get_selected_features(),
        "model_metrics": all_metrics,
        "score_distribution": scorecard.get_score_distribution(scores),
    }

    import json
    with open(os.path.join(args.output_dir, "summary_report.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info("Pipeline complete. Reports saved to " + args.output_dir)


def main():
    args = parse_args()
    logger = setup_logger(level="INFO", log_file="logs/pipeline.log")
    os.makedirs("logs", exist_ok=True)

    try:
        run_full_pipeline(args, logger)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
