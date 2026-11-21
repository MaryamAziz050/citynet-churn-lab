import pandas as pd
df = pd.read_csv("data/citynet_churn.csv")
print(df.shape)
print(df.dtypes.value_counts().to_dict())
missing = df.isna().sum()
print("Missing values per column:")
print(missing[missing > 0].to_dict())
print("Churn rate:")
print(df["churned"].value_counts(normalize=True).round(3).to_dict())
print("Descriptive statistics for numerical columns:")
print(df[["tenure_months", "support_calls_90d", "outage_hours_90d"]].describe().loc[["mean", "min", "max"]].round(1))
print("\nChurn rate by support calls:")
print(df.groupby("support_calls_90d")["churned"].mean().round(2).head(6).to_dict())
print("Churn rate by cancel request:")
print(df.groupby("cancel_request_logged")["churned"].mean().round(3).to_dict())

# TODO 1: Which column is missing values, and how many?

# payment_method has 149 missing values.
# age has 411 missing values.

# TODO 2: What share of customers churned? Is the data balanced?

# 82.1% customers did not churn.
# 17.9% customers churned.
# The dataset is imbalanced.

# TODO 3: One column predicts churn almost perfectly. Which one, and why must we NOT use it?
# cancel_request_logged is the potential target leakage column.
# Its churn rate is 95.8% when its value is 1.
# We should exclude it from model features because it may
# reveal the target outcome and cause target leakage.

