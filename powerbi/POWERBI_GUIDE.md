# Power BI Dashboard Guide

## Data source

Import:

- `fraud_scored_transactions.csv`
- `risk_by_hour.csv`
- `risk_by_merchant.csv`
- `risk_by_city.csv`
- `risk_by_channel.csv`
- `risk_tiers.csv`
- `model_validation_comparison.csv`
- `final_test_metrics.csv`

The main table is `fraud_scored_transactions.csv`.

## Suggested dashboard layout

### KPI cards
- Total Transactions
- Fraud Transactions
- Fraud Rate %
- Fraud Amount
- Average Risk Score

### Risk overview
- Risk tier distribution
- Fraud rate by risk tier
- High/Critical transaction count

### Pattern analysis
- Fraud rate by hour
- Fraud rate by merchant category
- Fraud rate by city
- Fraud rate by channel

### Model performance
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix image from `outputs/charts/04_confusion_matrix_test.png`

## Suggested slicers

- Date
- City
- Merchant Category
- Channel
- Risk Tier
- Predicted Fraud

## Important

The values in the README should be updated after running the pipeline because the model metrics are generated from the current synthetic dataset.
