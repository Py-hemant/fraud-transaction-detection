"""Generate a synthetic transactions dataset with realistic fraud patterns."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
N = 120_000

merchants = {  # category: (fraud risk multiplier, avg amount)
    "Grocery": (0.5, 45), "Fuel": (0.6, 40), "Restaurants": (0.8, 35),
    "Travel": (2.0, 420), "Electronics": (3.0, 380), "Jewelry": (3.5, 650),
    "Online Retail": (2.2, 90), "Gambling": (4.0, 150), "Utilities": (0.3, 110),
    "Healthcare": (0.4, 130),
}
cities = {  # city: (risk multiplier, weight)
    "Mumbai": (1.0, 18), "Delhi": (1.2, 18), "Bengaluru": (0.9, 14), "Nagpur": (0.7, 6),
    "Pune": (0.8, 8), "Hyderabad": (1.0, 10), "Chennai": (0.9, 8), "Kolkata": (1.3, 7),
    "Lagos": (4.0, 1), "Dubai": (2.5, 2), "Singapore": (1.8, 2), "London": (2.0, 2),
}
cat_names = list(merchants)
city_names = list(cities)
city_w = np.array([cities[c][1] for c in city_names], float); city_w /= city_w.sum()

n_cust = 8000
cust_id = rng.integers(1, n_cust + 1, N)
home_city = dict(zip(range(1, n_cust + 1), rng.choice(city_names[:8], n_cust)))
cust_age = dict(zip(range(1, n_cust + 1), rng.integers(18, 80, n_cust)))

ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 180 * 24 * 3600, N), unit="s")
# Legit transactions skew toward daytime
hour = ts.hour.values
merchant = rng.choice(cat_names, N, p=[.22, .12, .16, .05, .06, .02, .14, .02, .12, .09])
city = rng.choice(city_names, N, p=city_w)
amount = np.array([rng.lognormal(np.log(merchants[m][1]), 0.8) for m in merchant]).round(2)
channel = rng.choice(["POS", "Online", "ATM", "Mobile App"], N, p=[.40, .30, .10, .20])
card_present = np.where(channel == "POS", 1, np.where(channel == "ATM", 1, 0))
intl = np.array([c in ("Lagos", "Dubai", "Singapore", "London") for c in city]).astype(int)

df = pd.DataFrame({
    "transaction_id": np.arange(1, N + 1), "customer_id": cust_id, "timestamp": ts,
    "amount": amount, "merchant_category": merchant, "city": city,
    "channel": channel, "card_present": card_present, "is_international": intl,
})
df["customer_home_city"] = df.customer_id.map(home_city)
df["customer_age"] = df.customer_id.map(cust_age)

# Fraud probability from latent risk factors
logit = np.full(N, -7.2)
logit += np.log([merchants[m][0] for m in merchant])
logit += np.log([cities[c][0] for c in city])
logit += np.where((hour >= 0) & (hour <= 5), 1.6, 0)
logit += np.where(df.amount > 500, 1.2, 0) + np.where(df.amount > 1500, 0.8, 0)
logit += np.where(df.card_present == 0, 0.9, 0)
logit += np.where(df.city != df.customer_home_city, 0.5, 0)
logit += np.where(df.customer_age > 65, 0.5, 0)
logit = -7.2 + 2.0 * (logit + 7.2) - 3.0   # amplify behavioural signal
p = 1 / (1 + np.exp(-logit))
df["is_fraud"] = (rng.random(N) < p).astype(int)

# Fraudsters often test with small amounts / bursts of high value
f = df.is_fraud == 1
df.loc[f, "amount"] = (df.loc[f, "amount"] * rng.choice([0.2, 1, 2.5, 4], f.sum(), p=[.15, .35, .3, .2])).round(2)

# Inject messy data for the cleaning step
df.loc[rng.choice(N, 300, replace=False), "city"] = None
df.loc[rng.choice(N, 150, replace=False), "amount"] = np.nan
df = pd.concat([df, df.sample(120, random_state=1)], ignore_index=True)  # duplicates
df["merchant_category"] = df["merchant_category"].str.lower().where(rng.random(len(df)) < 0.03, df["merchant_category"])

df.sort_values("timestamp").to_csv("data/transactions_raw.csv", index=False)
print(df.shape, "fraud rate: %.3f%%" % (100 * df.is_fraud.mean()))
