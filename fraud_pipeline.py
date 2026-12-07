
"""
Fraud Transaction Detection & Risk Dashboard

Workflow:
Transactions -> cleaning -> EDA -> leakage-safe feature engineering
-> time-based train/validation/test split -> classification -> risk score -> dashboard data
"""

import warnings
warnings.filterwarnings("ignore")

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
POWERBI_DIR = ROOT / "powerbi"

for folder in [OUTPUT_DIR, CHART_DIR, POWERBI_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_chart(name):
    plt.tight_layout()
    plt.savefig(CHART_DIR / name, dpi=130, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 1. CLEANING
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_DIR / "transactions_raw.csv", parse_dates=["timestamp"])
print(f"Raw rows: {len(df):,}")

df = df.drop_duplicates().copy()
df["merchant_category"] = df["merchant_category"].str.title()
df["city"] = df["city"].fillna("Unknown")
df["amount"] = df.groupby("merchant_category")["amount"].transform(
    lambda s: s.fillna(s.median())
)
print(f"Clean rows: {len(df):,}")


# ---------------------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------------------
fraud_rate = df["is_fraud"].mean()
kpi = {
    "total_transactions": int(len(df)),
    "fraud_transactions": int(df["is_fraud"].sum()),
    "fraud_rate_pct": round(100 * fraud_rate, 3),
    "total_amount": round(df["amount"].sum(), 2),
    "fraud_amount": round(df.loc[df["is_fraud"] == 1, "amount"].sum(), 2),
}
kpi["fraud_amount_pct"] = round(
    100 * kpi["fraud_amount"] / kpi["total_amount"], 3
)
print("\nKPIs:", json.dumps(kpi, indent=2))

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_night"] = df["hour"].between(0, 5).astype(int)


def rate_by(col):
    t = df.groupby(col).agg(
        transactions=("is_fraud", "size"),
        frauds=("is_fraud", "sum"),
        fraud_amount=(
            "amount",
            lambda s: s[df.loc[s.index, "is_fraud"] == 1].sum(),
        ),
    )
    t["fraud_rate_pct"] = 100 * t["frauds"] / t["transactions"]
    return t.reset_index()


by_hour, by_merchant, by_city, by_channel = map(
    rate_by, ["hour", "merchant_category", "city", "channel"]
)

fig, ax = plt.subplots(2, 2, figsize=(14, 9))
sns.barplot(
    data=by_hour, x="hour", y="fraud_rate_pct", color="#d62728", ax=ax[0, 0]
)
ax[0, 0].set_title("Fraud rate by hour of day (%)")
sns.barplot(
    data=by_merchant.sort_values("fraud_rate_pct"),
    y="merchant_category",
    x="fraud_rate_pct",
    color="#ff7f0e",
    ax=ax[0, 1],
)
ax[0, 1].set_title("Fraud rate by merchant category (%)")
sns.barplot(
    data=by_city.sort_values("fraud_rate_pct"),
    y="city",
    x="fraud_rate_pct",
    color="#1f77b4",
    ax=ax[1, 0],
)
ax[1, 0].set_title("Fraud rate by city (%)")
sns.barplot(
    data=by_channel,
    x="channel",
    y="fraud_rate_pct",
    color="#2ca02c",
    ax=ax[1, 1],
)
ax[1, 1].set_title("Fraud rate by channel (%)")
save_chart("01_fraud_risk_by_dimension.png")

plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="is_fraud", y="amount", showfliers=False)
plt.yscale("log")
plt.xticks([0, 1], ["Legit", "Fraud"])
plt.title("Transaction amount: legit vs fraud (log scale)")
save_chart("02_amount_distribution.png")

plt.figure(figsize=(5, 4))
df["is_fraud"].value_counts().sort_index().plot.bar(color=["#1f77b4", "#d62728"])
plt.xticks([0, 1], ["Legit", "Fraud"], rotation=0)
plt.title("Class imbalance")
save_chart("03_class_imbalance.png")


# ---------------------------------------------------------------------------
# 3. TIME-ORDERED SPLIT + LEAKAGE-SAFE FEATURE ENGINEERING
# ---------------------------------------------------------------------------
# Transactions are ordered by time so validation/test represent future data.
df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)

n = len(df)
train_end = int(n * 0.70)
valid_end = int(n * 0.85)

train_mask = np.arange(n) < train_end
valid_mask = (np.arange(n) >= train_end) & (np.arange(n) < valid_end)
test_mask = np.arange(n) >= valid_end

# Historical transaction features use only information available before
# the current transaction. Customer amount statistics are fit on TRAIN only.
train_customer_stats = (
    df.loc[train_mask]
    .groupby("customer_id")["amount"]
    .agg(["mean", "std"])
    .rename(columns={"mean": "cust_avg_amount", "std": "cust_std_amount"})
)

global_mean = df.loc[train_mask, "amount"].mean()
global_std = df.loc[train_mask, "amount"].std()
train_customer_stats["cust_avg_amount"] = train_customer_stats[
    "cust_avg_amount"
].fillna(global_mean)
train_customer_stats["cust_std_amount"] = (
    train_customer_stats["cust_std_amount"].fillna(global_std).replace(0, global_std)
)

df = df.join(train_customer_stats, on="customer_id")
df["cust_avg_amount"] = df["cust_avg_amount"].fillna(global_mean)
df["cust_std_amount"] = df["cust_std_amount"].fillna(global_std).replace(0, global_std)
df["amount_zscore"] = (
    (df["amount"] - df["cust_avg_amount"]) / df["cust_std_amount"]
)

# Previous transaction gap is historical and does not use the current target.
df["mins_since_last_txn"] = (
    df.groupby("customer_id")["timestamp"]
    .diff()
    .dt.total_seconds()
    .div(60)
    .fillna(1e5)
)

# Count transactions in the previous 24 hours, excluding the current row.
# It is a behavioural feature, not a target-derived feature.
def prior_24h_count(group):
    s = group.set_index("timestamp")["amount"]
    return s.rolling("24h", closed="left").count().to_numpy()


df["txn_count_24h"] = (
    df.groupby("customer_id", group_keys=False)
    .apply(prior_24h_count, include_groups=False)
    .explode()
    .astype(float)
    .to_numpy()
)

# Replace missing historical counts (first transaction for a customer).
df["txn_count_24h"] = df["txn_count_24h"].fillna(0)

df["is_new_city"] = (df["city"] != df["customer_home_city"]).astype(int)
df["is_high_amount"] = (df["amount"] > 500).astype(int)
df["is_rapid_txn"] = (df["mins_since_last_txn"] < 5).astype(int)

FEATURES_NUM = [
    "amount",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_night",
    "card_present",
    "is_international",
    "customer_age",
    "amount_zscore",
    "mins_since_last_txn",
    "txn_count_24h",
    "is_new_city",
    "is_high_amount",
    "is_rapid_txn",
]
FEATURES_CAT = ["merchant_category", "channel", "city"]

X = pd.get_dummies(
    df[FEATURES_NUM + FEATURES_CAT],
    columns=FEATURES_CAT,
    drop_first=True,
).astype(float)

X["log_amount"] = np.log1p(X["amount"])
X["log_mins"] = np.log1p(X["mins_since_last_txn"].clip(upper=1e5))
y = df["is_fraud"]

X_train = X.loc[train_mask].copy()
X_valid = X.loc[valid_mask].copy()
X_test = X.loc[test_mask].copy()
y_train = y.loc[train_mask]
y_valid = y.loc[valid_mask]
y_test = y.loc[test_mask]

scaler = StandardScaler().fit(X_train)

print(
    f"\nTime split: train={len(X_train):,}, "
    f"validation={len(X_valid):,}, test={len(X_test):,}"
)


# ---------------------------------------------------------------------------
# 4. MODEL COMPARISON
# ---------------------------------------------------------------------------
def make_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=5,
            learning_rate=0.08,
            max_iter=250,
            random_state=42,
        ),
    }


models = make_models()
validation_results = []
validation_probs = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(scaler.transform(X_train), y_train)
        p = model.predict_proba(scaler.transform(X_valid))[:, 1]
    elif name == "Gradient Boosting":
        model.fit(
            X_train,
            y_train,
            sample_weight=compute_sample_weight("balanced", y_train),
        )
        p = model.predict_proba(X_valid)[:, 1]
    else:
        model.fit(X_train, y_train)
        p = model.predict_proba(X_valid)[:, 1]

    validation_probs[name] = p

    pr, rc, thresholds = precision_recall_curve(y_valid, p)
    f1_values = 2 * pr * rc / (pr + rc + 1e-9)
    threshold = float(thresholds[np.argmax(f1_values[:-1])])
    pred = (p >= threshold).astype(int)

    validation_results.append(
        {
            "model": name,
            "threshold": round(threshold, 4),
            "precision": precision_score(y_valid, pred, zero_division=0),
            "recall": recall_score(y_valid, pred, zero_division=0),
            "f1": f1_score(y_valid, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_valid, p),
            "pr_auc": average_precision_score(y_valid, p),
        }
    )

validation_results_df = pd.DataFrame(validation_results).round(4)
validation_results_df.to_csv(
    OUTPUT_DIR / "model_validation_comparison.csv", index=False
)

# Model selection happens on validation only.
best_row = validation_results_df.sort_values("pr_auc", ascending=False).iloc[0]
best_name = best_row["model"]
best_threshold = float(best_row["threshold"])
best_model = models[best_name]

print("\nValidation model comparison:")
print(validation_results_df.to_string(index=False))
print(f"\nSelected model from validation: {best_name}")


# ---------------------------------------------------------------------------
# 5. FINAL EVALUATION ON UNTOUCHED TEST SET
# ---------------------------------------------------------------------------
if best_name == "Logistic Regression":
    test_prob = best_model.predict_proba(scaler.transform(X_test))[:, 1]
elif best_name == "Gradient Boosting":
    test_prob = best_model.predict_proba(X_test)[:, 1]
else:
    test_prob = best_model.predict_proba(X_test)[:, 1]

test_pred = (test_prob >= best_threshold).astype(int)
test_cm = confusion_matrix(y_test, test_pred)

final_metrics = {
    "model": best_name,
    "threshold": round(best_threshold, 4),
    "precision": round(precision_score(y_test, test_pred, zero_division=0), 4),
    "recall": round(recall_score(y_test, test_pred, zero_division=0), 4),
    "f1": round(f1_score(y_test, test_pred, zero_division=0), 4),
    "roc_auc": round(roc_auc_score(y_test, test_prob), 4),
    "pr_auc": round(average_precision_score(y_test, test_prob), 4),
}
with open(OUTPUT_DIR / "final_test_metrics.json", "w") as f:
    json.dump(final_metrics, f, indent=2)

pd.DataFrame([final_metrics]).to_csv(
    OUTPUT_DIR / "final_test_metrics.csv", index=False
)

ConfusionMatrixDisplay(
    test_cm, display_labels=["Legit", "Fraud"]
).plot(cmap="Blues", colorbar=False, values_format="d")
plt.title(f"Final test confusion matrix - {best_name}")
save_chart("04_confusion_matrix_test.png")

plt.figure(figsize=(7, 5))
for name, p in validation_probs.items():
    pr, rc, _ = precision_recall_curve(y_valid, p)
    plt.plot(
        rc,
        pr,
        label=f"{name} (AP={average_precision_score(y_valid, p):.2f})",
    )
plt.axhline(
    y_valid.mean(),
    ls="--",
    c="grey",
    label="Validation baseline",
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Validation precision-recall curves")
plt.legend()
save_chart("05_pr_curves_validation.png")

validation_results_df.set_index("model")[["precision", "recall", "f1"]].plot.bar(
    figsize=(8, 5), rot=0
)
plt.ylim(0, 1)
plt.title("Validation model comparison")
save_chart("06_model_comparison_validation.png")


# ---------------------------------------------------------------------------
# 6. RISK SCORE + FEATURE IMPORTANCE
# ---------------------------------------------------------------------------
def predict_probability(model, name, features):
    if name == "Logistic Regression":
        return model.predict_proba(scaler.transform(features))[:, 1]
    return model.predict_proba(features)[:, 1]


df["fraud_probability"] = predict_probability(best_model, best_name, X)
df["risk_score"] = (df["fraud_probability"] * 100).round(1)
df["risk_tier"] = pd.cut(
    df["fraud_probability"],
    [-1, 0.2, 0.5, 0.8, 1.01],
    labels=["Low", "Medium", "High", "Critical"],
)
df["split"] = np.select(
    [train_mask, valid_mask, test_mask],
    ["train", "validation", "test"],
    default="unknown",
)
df["predicted_fraud"] = (
    df["fraud_probability"] >= best_threshold
).astype(int)

tier = (
    df.groupby("risk_tier", observed=True)
    .agg(
        transactions=("is_fraud", "size"),
        actual_frauds=("is_fraud", "sum"),
    )
    .reset_index()
)
tier["fraud_rate_pct"] = 100 * tier["actual_frauds"] / tier["transactions"]
tier["fraud_capture_pct"] = (
    100 * tier["actual_frauds"] / max(1, int(df["is_fraud"].sum()))
)

if hasattr(best_model, "feature_importances_"):
    importance = pd.Series(
        best_model.feature_importances_, index=X.columns
    )
else:
    permutation = permutation_importance(
        best_model,
        X_test if best_name != "Logistic Regression" else scaler.transform(X_test),
        y_test,
        scoring="average_precision",
        n_repeats=3,
        random_state=0,
        n_jobs=-1,
    )
    importance = pd.Series(permutation.importances_mean, index=X.columns)

importance.sort_values().tail(15).plot.barh(figsize=(8, 6))
plt.title(f"Top feature importance - {best_name}")
save_chart("07_feature_importance.png")

print("\nFinal test metrics:")
print(json.dumps(final_metrics, indent=2))
print("\nRisk tiers:")
print(tier.to_string(index=False))


# ---------------------------------------------------------------------------
# 7. EXPORT FOR POWER BI
# ---------------------------------------------------------------------------
dash_cols = [
    "transaction_id",
    "customer_id",
    "timestamp",
    "amount",
    "merchant_category",
    "city",
    "channel",
    "card_present",
    "is_international",
    "hour",
    "day_of_week",
    "is_night",
    "is_new_city",
    "amount_zscore",
    "mins_since_last_txn",
    "txn_count_24h",
    "is_fraud",
    "predicted_fraud",
    "fraud_probability",
    "risk_score",
    "risk_tier",
    "split",
]

df[dash_cols].to_csv(
    POWERBI_DIR / "fraud_scored_transactions.csv", index=False
)
by_hour.to_csv(POWERBI_DIR / "risk_by_hour.csv", index=False)
by_merchant.to_csv(POWERBI_DIR / "risk_by_merchant.csv", index=False)
by_city.to_csv(POWERBI_DIR / "risk_by_city.csv", index=False)
by_channel.to_csv(POWERBI_DIR / "risk_by_channel.csv", index=False)
tier.to_csv(POWERBI_DIR / "risk_tiers.csv", index=False)
validation_results_df.to_csv(
    POWERBI_DIR / "model_validation_comparison.csv", index=False
)
pd.DataFrame([final_metrics]).to_csv(
    POWERBI_DIR / "final_test_metrics.csv", index=False
)

df[df["risk_tier"].isin(["High", "Critical"])].sort_values(
    "risk_score", ascending=False
).head(500)[dash_cols].to_csv(
    OUTPUT_DIR / "top_high_risk_transactions.csv", index=False
)

with open(OUTPUT_DIR / "kpis.json", "w") as f:
    json.dump(kpi, f, indent=2)

joblib.dump(
    {
        "model": best_model,
        "scaler": scaler,
        "columns": list(X.columns),
        "threshold": best_threshold,
        "name": best_name,
        "train_end": train_end,
        "valid_end": valid_end,
    },
    OUTPUT_DIR / "best_model.joblib",
)

print("\nDone. Files written to outputs/ and powerbi/")
