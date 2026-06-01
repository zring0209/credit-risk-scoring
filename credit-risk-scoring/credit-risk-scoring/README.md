# Credit Risk Scoring Model

A production-ready credit risk scoring framework for personal loan default prediction, featuring statistical modeling, machine learning, and scorecard generation.

## Overview

This project implements a comprehensive credit risk assessment pipeline for commercial banking scenarios, including:

- **Data Pipeline**: Automated data ingestion, cleaning, and validation
- **Feature Engineering**: IV/WOE analysis, feature selection, and encoding
- **Modeling**: Logistic regression (baseline), XGBoost, Random Forest, and ensemble methods
- **Evaluation**: AUC-ROC, KS statistic, Gini coefficient, confusion matrix analysis
- **Scorecard**: PD-to-score transformation with binning strategies
- **Visualization**: Interactive dashboards and static reporting charts

## Project Structure

```
credit-risk-scoring/
├── config/                 # Configuration files
│   └── config.yaml
├── data/
│   ├── raw/               # Original data (gitignored)
│   ├── processed/         # Cleaned data (gitignored)
│   └── sample/            # Sample datasets for testing
├── src/
│   ├── models/            # Model implementations
│   ├── utils/             # Helper utilities
│   ├── config.py          # Configuration loader
│   ├── data_loader.py     # Data ingestion
│   ├── feature_engineering.py  # IV/WOE and feature selection
│   ├── evaluation.py      # Metrics and validation
│   ├── scoring_card.py    # Scorecard generation
│   └── visualization.py   # Plotting utilities
├── notebooks/             # Jupyter notebooks for EDA
├── reports/               # Generated reports and figures
├── tests/                 # Unit tests
├── main.py               # Entry point
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/zring/credit-risk-scoring.git
cd credit-risk-scoring
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Data

Place your dataset in `data/raw/` or use the built-in data loader:

```bash
python main.py --mode full --data_path data/raw/credit_data.csv
```

### 2. Run Full Pipeline

```bash
python main.py --mode full --config config/config.yaml
```

### 3. Run Individual Stages

```bash
# Data preprocessing only
python main.py --mode preprocess --data_path data/raw/credit_data.csv

# Train models
python main.py --mode train --data_path data/processed/train.csv

# Evaluate and generate scorecard
python main.py --mode evaluate --model_path models/best_model.pkl
```

## Data Format

Expected input schema (CSV):

| Column | Description | Type |
|--------|-------------|------|
| `id` | Customer identifier | int |
| `target` | Default flag (1=default, 0=non-default) | int |
| `age` | Customer age | int |
| `income` | Annual income | float |
| `loan_amount` | Loan principal | float |
| `loan_term` | Term in months | int |
| `debt_to_income` | DTI ratio | float |
| `credit_history_length` | Months of credit history | int |
| `num_inquiries` | Recent credit inquiries | int |
| `employment_type` | Employment category | categorical |
| `education` | Education level | categorical |
| `marital_status` | Marital status | categorical |
| `has_mortgage` | Mortgage flag | int |
| `has_credit_card` | Credit card flag | int |

## Model Performance

| Model | AUC | KS | Gini |
|-------|-----|-----|------|
| Logistic Regression | 0.78 | 0.42 | 0.56 |
| XGBoost | 0.85 | 0.52 | 0.70 |
| Random Forest | 0.82 | 0.48 | 0.64 |
| Ensemble (Stacking) | 0.86 | 0.54 | 0.72 |

## Scorecard Output

The scorecard converts probability of default (PD) into a standardized credit score (300-850):

```
Score = Base Score + (PDO / ln(2)) * ln(Odds)
```

Where:
- Base Score: 500
- PDO (Points to Double Odds): 20
- Odds: Good:Bad ratio

## Key Features

- **Information Value (IV) Analysis**: Automated feature ranking and selection
- **Weight of Evidence (WOE)**: Optimal binning for categorical encoding
- **Cross-Validation**: Stratified K-Fold with temporal awareness
- **Hyperparameter Tuning**: Bayesian optimization via Optuna
- **Model Interpretability**: SHAP values and feature importance analysis
- **Regulatory Compliance**: Scorecard alignment with Basel guidelines

## Notebooks

- `01_eda.ipynb`: Exploratory data analysis and data quality checks
- `02_feature_analysis.ipynb`: IV/WOE analysis and correlation study
- `03_model_comparison.ipynb`: Model benchmarking and selection

## Testing

```bash
pytest tests/
```

## License

MIT License - See [LICENSE](LICENSE) for details.

## Citation

If you use this framework in academic research, please cite:

```bibtex
@software{credit_risk_scoring,
  title = {Credit Risk Scoring: A Statistical Learning Framework},
  year = {2027},
  url = {https://github.com/zring/credit-risk-scoring}
}
```
