# Power BI Fraud Detection Dashboard

This folder contains the interactive Power BI dashboard developed for the **Fraud Transaction Detection & Risk Analytics** project.

## Dashboard File

`fraud_risk_dashboard.pbix`

Open this file using **Microsoft Power BI Desktop**.

## Dashboard Pages

### 1. Fraud Detection Dashboard

Provides an overview of transaction activity and fraud patterns.

Key features:
- Total transactions
- Total fraud transactions
- Fraud rate
- Predicted fraud transactions
- High-risk transactions
- Fraud vs. legitimate transaction analysis
- Fraud analysis by city, hour, merchant category and channel
- Risk-tier distribution
- Interactive filters for date, city, channel, merchant category, risk tier and predicted fraud

### 2. Model Performance

Provides an evaluation of the machine learning models.

Key features:
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Final test metrics
- Model comparison
- Confusion matrix

## Data Sources

The dashboard uses CSV files exported by the Python fraud detection pipeline.

The source files are stored in the project's `powerbi/` folder:

- `fraud_scored_transactions.csv`
- `risk_by_hour.csv`
- `risk_by_merchant.csv`
- `risk_by_city.csv`
- `risk_by_channel.csv`
- `risk_tiers.csv`
- `model_validation_comparison.csv`
- `final_test_metrics.csv`

## How to Open the Dashboard

1. Install Microsoft Power BI Desktop.
2. Open `fraud_risk_dashboard.pbix`.
3. If Power BI asks for data sources, reconnect the CSV files from the project's `powerbi/` folder.
4. Refresh the data if required.
5. Navigate between the two report pages to explore the dashboard.

## Screenshots

Dashboard screenshots are available in the main project's `images/` folder.

## Important Note

This project uses synthetic transaction data for educational and portfolio purposes. The dashboard is a demonstration of fraud analytics and machine learning reporting, not a production financial monitoring system.