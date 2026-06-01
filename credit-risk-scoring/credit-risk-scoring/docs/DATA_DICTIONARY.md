# Data Dictionary

## Input Schema

### Target Variable
| Column | Description | Type | Values |
|--------|-------------|------|--------|
| `target` | Default indicator | int | 0 = Non-default, 1 = Default |

### Identifier
| Column | Description | Type |
|--------|-------------|------|
| `id` | Unique customer identifier | int |

### Demographic Features
| Column | Description | Type | Example |
|--------|-------------|------|---------|
| `age` | Customer age in years | int | 35 |
| `education` | Highest education level | categorical | bachelor, master, phd |
| `marital_status` | Marital status | categorical | single, married, divorced |
| `employment_type` | Employment category | categorical | full_time, part_time, self_employed |

### Financial Features
| Column | Description | Type | Unit |
|--------|-------------|------|------|
| `income` | Annual gross income | float | CNY |
| `loan_amount` | Principal loan amount | float | CNY |
| `loan_term` | Loan duration | int | months |
| `debt_to_income` | Total debt / annual income | float | ratio |
| `monthly_debt` | Monthly debt obligations | float | CNY |
| `monthly_income` | Monthly net income | float | CNY |

### Credit History Features
| Column | Description | Type | Unit |
|--------|-------------|------|------|
| `credit_history_length` | Months since first credit account | int | months |
| `num_inquiries` | Credit inquiries in last 12 months | int | count |
| `num_delinquencies` | Number of past delinquencies | int | count |
| `credit_utilization` | Credit used / credit limit | float | ratio |
| `has_mortgage` | Has mortgage flag | int | 0/1 |
| `has_credit_card` | Has credit card flag | int | 0/1 |

### Derived Features (Engineered)
| Column | Description | Formula |
|--------|-------------|---------|
| `loan_to_income` | Loan amount / annual income | loan_amount / income |
| `monthly_payment` | Estimated monthly payment | loan_amount / loan_term |
| `income_per_dependent` | Income per household member | income / (dependents + 1) |
| `credit_history_per_age` | Credit history relative to age | credit_history_length / (age * 12) |

## Output Schema

### Scorecard Output
| Column | Description | Type | Range |
|--------|-------------|------|-------|
| `customer_id` | Customer identifier | int | - |
| `pd` | Probability of default | float | [0, 1] |
| `score` | Credit score | int | 300-850 |
| `rating` | Credit rating grade | str | D, C, CC, BBB, BB, A, AA |
| `decision` | Recommended decision | str | REJECT, REVIEW, ACCEPT |

### Model Metrics
| Metric | Description | Threshold |
|--------|-------------|-----------|
| AUC | Area under ROC curve | > 0.7 |
| KS | Kolmogorov-Smirnov statistic | > 0.3 |
| Gini | Gini coefficient | > 0.4 |
| PSI | Population Stability Index | < 0.25 |
