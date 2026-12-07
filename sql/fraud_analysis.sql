-- Fraud Transaction Detection & Risk Dashboard
-- Run these queries against powerbi/fraud_scored_transactions.csv
-- after importing the CSV into your SQL database.

-- Q1: Overall fraud rate and fraud amount
SELECT
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_transactions,
    ROUND(
        100.0 * SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 3
    ) AS fraud_rate_pct,
    SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END) AS fraud_amount
FROM fraud_scored_transactions;

-- Q2: Fraud amount by merchant category
SELECT
    merchant_category,
    COUNT(*) AS transactions,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_transactions,
    SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END) AS fraud_amount
FROM fraud_scored_transactions
GROUP BY merchant_category
ORDER BY fraud_amount DESC;

-- Q3: Fraud rate by city
SELECT
    city,
    COUNT(*) AS transactions,
    100.0 * SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) / COUNT(*) AS fraud_rate_pct
FROM fraud_scored_transactions
GROUP BY city
ORDER BY fraud_rate_pct DESC;

-- Q4: Fraud rate by channel
SELECT
    channel,
    COUNT(*) AS transactions,
    100.0 * SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) / COUNT(*) AS fraud_rate_pct
FROM fraud_scored_transactions
GROUP BY channel
ORDER BY fraud_rate_pct DESC;

-- Q5: High-risk transactions
SELECT *
FROM fraud_scored_transactions
WHERE risk_tier IN ('High', 'Critical')
ORDER BY risk_score DESC
LIMIT 100;

-- Q6: Unusual transaction patterns
SELECT
    transaction_id,
    customer_id,
    amount,
    amount_zscore,
    mins_since_last_txn,
    txn_count_24h,
    risk_score,
    risk_tier
FROM fraud_scored_transactions
ORDER BY ABS(amount_zscore) DESC
LIMIT 100;

-- Q7: Rapid transactions
SELECT *
FROM fraud_scored_transactions
WHERE mins_since_last_txn < 5
ORDER BY mins_since_last_txn ASC, risk_score DESC;

-- Q8: Transactions with many previous transactions in 24 hours
SELECT *
FROM fraud_scored_transactions
WHERE txn_count_24h >= 5
ORDER BY txn_count_24h DESC, risk_score DESC;
