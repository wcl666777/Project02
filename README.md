# Home Credit Default Risk Prediction

Predicting loan default risk using **LightGBM** with multi-table feature engineering on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) Kaggle dataset.

## Dataset

| Table | Rows | Columns | Description |
|-------|------|---------|-------------|
| `application_train.csv` | ~307K | 122 | Main application data with TARGET label |
| `application_test.csv` | ~49K | 121 | Test set (no TARGET) |
| `bureau.csv` | ~1.7M | 17 | Historical credit bureau records |
| `previous_application.csv` | ~1.7M | 37 | Previous loan applications |

**Target**: `TARGET` = 1 indicates a loan default. The dataset is highly imbalanced (~8% default rate).

## Project Structure

```
├── README.md
├── requirements.txt
├── run.py                          # Entry point: python run.py
├── data/                           # Raw CSV files (git-ignored)
├── notebooks/
│   └── 01_eda.ipynb                # EDA and visualization
├── src/
│   ├── config.py                   # Paths, parameters, constants
│   ├── preprocess.py               # Encoding and missing value handling
│   ├── features.py                 # Multi-table feature engineering
│   └── train.py                    # Model training, evaluation, prediction
└── output/
    ├── submission.csv              # Final predictions
    ├── feature_importance.png      # Top 25 feature importance chart
    └── model_comparison.txt        # LogisticRegression vs LightGBM AUC
```

## Technical Approach

### Feature Engineering

- **Application table**: age, employment years, credit/income ratios, external source statistics, document flag counts, social circle default ratios
- **Bureau table** (aggregated per user): loan count, active/closed counts, credit amount statistics, overdue metrics, credit type distribution
- **Previous application table** (aggregated per user): application count, approval/refusal rates, credit and annuity statistics

### Model

- **LightGBM** binary classifier with 5-fold stratified cross-validation
- **LogisticRegression** used as baseline for comparison
- AUC (Area Under ROC Curve) as the evaluation metric

## Results

| Model | AUC |
|-------|-----|
| LogisticRegression | baseline |
| LightGBM (5-fold CV) | target |

Top features include external credit scores (EXT_SOURCE_*), credit/income ratios, and bureau behavioral history.

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
pip install -r requirements.txt
```

### Download Data

Download the dataset from [Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data) and place all CSV files in the `data/` directory:

```
data/
  application_train.csv
  application_test.csv
  bureau.csv
  previous_application.csv
```

### Run

```bash
python run.py
```

This will:
1. Load all data
2. Engineer features
3. Compare models (LR vs LGBM)
4. Perform 5-fold cross-validation
5. Generate `output/submission.csv`, `output/feature_importance.png`, and `output/model_comparison.txt`

### EDA

```bash
jupyter notebook notebooks/01_eda.ipynb
```

## Tech Stack

`Python` `LightGBM` `Scikit-learn` `Pandas` `Feature Engineering` `Imbalanced Classification` `Cross-Validation`

## License

MIT
