import pandas as pd

df = pd.read_csv("h2h_results.csv")

# Convert to datetime first
df["date"] = pd.to_datetime(df["date"])

# Optional: only modern football
df = df[df["date"] >= "1990-01-01"].copy()

# Most recent match date
latest_date = df["date"].max()

# Age in years
df["years_old"] = (
    latest_date - df["date"]
).dt.days / 365.25

# Recency weighting
df["recency_weight"] = (
    1 / (1 + 0.15 * df["years_old"])
)

print(
    df[
        [
            "date",
            "years_old",
            "recency_weight"
        ]
    ].head()
)

print("\nWeight Summary")
print(df["recency_weight"].describe())

df.to_csv(
    "recency_results.csv",
    index=False
)

print("\nSaved to recency_results.csv")