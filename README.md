# Fraud Transaction Detection & Risk Analytics Dashboard

An end-to-end **Fraud Detection and Risk Analytics project** built using Python, Machine Learning, SQL, and Power BI.

The project analyzes synthetic financial transactions, identifies suspicious patterns, predicts fraudulent transactions, assigns risk scores, and presents actionable insights through an interactive Power BI dashboard.

## Project Overview

Financial fraud detection is an important challenge in transaction monitoring. This project demonstrates a complete data science workflow, from raw transaction data to machine learning predictions and interactive business intelligence reporting.

The pipeline includes:
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Behavioural feature engineering
- Time-based data splitting
- Machine learning model comparison
- Class imbalance handling
- Fraud prediction and risk scoring
- Interactive Power BI reporting
- SQL-based fraud analysis

**Dataset:** 120,000 base synthetic transactions, with 120,007 records after processing.

No real customer or payment information is used.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Database Querying | SQL |
| Business Intelligence | Power BI |
| Model Storage | Joblib |

## Project Workflow

```text
Synthetic Transaction Data
          ↓
    Data Cleaning
          ↓
 Exploratory Data Analysis
          ↓
 Behavioural Feature Engineering
          ↓
  Time-Based Data Splitting
          ↓
 Machine Learning Models
          ↓
 Model Evaluation & Selection
          ↓
 Fraud Prediction & Risk Scoring
          ↓
   CSV Data Exports
          ↓
 Interactive Power BI Dashboard
```

## Project Structure

```text
fraud-transaction-detection/
│
├── data/
│   └── README.md
│
├── dashboard/
│   └── README.md
│
├── outputs/
│   ├── charts/
│   ├── final_test_metrics.csv
│   ├── final_test_metrics.json
│   ├── kpis.json
│   ├── model_validation_comparison.csv
│   ├── top_high_risk_transactions.csv
│   └── best_model.joblib
│
├── powerbi/
│   ├── fraud_scored_transactions.csv
│   ├── risk_by_hour.csv
│   ├── risk_by_merchant.csv
│   ├── risk_by_city.csv
│   ├── risk_by_channel.csv
│   ├── risk_tiers.csv
│   ├── model_validation_comparison.csv
│   ├── final_test_metrics.csv
│   └── POWERBI_GUIDE.md
│
├── sql/
│   └── fraud_analysis.sql
│
├── generate_data.py
├── fraud_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Machine Learning Approach

The project compares three classification algorithms:

- Logistic Regression
- Random Forest
- Gradient Boosting

### Handling Class Imbalance

Since fraudulent transactions represent a minority class, accuracy alone is not sufficient.

The project uses:
- Class weighting
- Balanced sample weights
- Precision-recall threshold tuning
- Precision, Recall and F1-score
- ROC-AUC and PR-AUC

### Data Leakage Prevention

A chronological data split is used:

| Dataset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Final Testing | 15% |

The model is selected using validation PR-AUC. Final performance is measured on the untouched test dataset.

## Final Model Performance

**Selected Model: Gradient Boosting**

| Evaluation Metric | Score |
|---|---:|
| Precision | 0.5962 |
| Recall | 0.4792 |
| F1-score | 0.5314 |
| ROC-AUC | 0.9617 |
| PR-AUC | 0.5383 |
| Decision Threshold | 0.9377 |

These metrics are from the included synthetic-data pipeline run.

## Dataset Insights

| KPI | Value |
|---|---:|
| Clean Transactions | 120,007 |
| Fraud Transactions | 1,827 |
| Fraud Rate | 1.522% |
| Total Transaction Amount | 20,641,961.70 |
| Fraud Amount | 2,740,908.46 |
| Fraud Amount Share | 13.278% |

The Critical risk tier contains approximately 4.1% of transactions and captures 78.4% of actual fraud transactions in this synthetic run.

## Power BI Dashboard

The project includes two interactive report pages.

### Page 1: Fraud Detection Dashboard

Features:
- Total transaction KPI
- Total fraud transaction KPI
- Fraud rate
- Predicted fraud transactions
- High-risk transactions
- Fraud versus legitimate transaction analysis
- Fraud by city
- Fraud by hour
- Fraud by merchant category
- Transactions by channel
- Risk-tier distribution
- Interactive date, city, channel, merchant category, risk-tier and predicted-fraud filters

### Page 2: Model Performance

Features:
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Final test metrics table
- Machine learning model comparison
- Confusion matrix

**Dashboard screenshots:**

<WritingBlock id="63822" variant="standard">### Dashboard Screenshots

**Fraud Detection Dashboard**

![Fraud Detection Dashboard](images/fraud-dashboard.png)

**Model Performance Dashboard**

![Model Performance Dashboard](images/model-performance.png)</WritingBlock>


## SQL Analysis

SQL queries are included in:

`sql/fraud_analysis.sql`

The analysis covers:
- Fraud rate
- Fraud amount
- Merchant risk
- City risk
- Channel risk
- High-risk transactions
- Unusual transaction patterns

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd fraud-transaction-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate synthetic transaction data

```bash
python generate_data.py
```

### 4. Run the fraud detection pipeline

```bash
python fraud_pipeline.py
```

The pipeline generates model evaluation results, risk scores, charts, and Power BI-ready CSV exports.

### 5. Open the Power BI Dashboard

Open your completed `.pbix` file in Power BI Desktop and connect or refresh the exported CSV files as required.

## Resume Project Description

Built an end-to-end fraud detection pipeline using Python, Pandas, and Scikit-learn on 120K synthetic transactions. Implemented class imbalance handling, behavioural feature engineering, and precision-recall threshold tuning, achieving 0.9617 ROC-AUC and 0.5314 F1-score on a time-based test set. Developed an interactive Power BI dashboard for transaction risk analysis and model performance evaluation.

## Important Disclaimer

This project uses synthetic transaction data for educational and portfolio purposes. It is not a production fraud detection system, and its risk scores should not be interpreted as real-world financial risk estimates.

---

**Technologies:** Python · Pandas · NumPy · Scikit-learn · SQL · Power BI