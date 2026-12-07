# Data

The transaction dataset is generated locally by:

```bash
python generate_data.py
```

This creates:

```text
data/transactions_raw.csv
```

The dataset is synthetic and contains no real customer/payment information.

For GitHub, you can either commit the generated CSV if its size is acceptable, or leave it out and let users regenerate it with `generate_data.py`.
