import pandas as pd

df = pd.read_csv("recency_results.csv")

# Safety check
required_columns = [
    "competition_weight",
    "recency_weight"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

# Combined weight
df["combined_weight"] = (
    df["competition_weight"]
    * df["recency_weight"]
)

print("\nCombined Weight Summary")
print(df["combined_weight"].describe())

print("\nTop Weighted Matches")
print(
    df[
        [
            "date",
            "tournament",
            "competition_weight",
            "recency_weight",
            "combined_weight"
        ]
    ]
    .sort_values(
        "combined_weight",
        ascending=False
    )
    .head(20)
)

df.to_csv(
    "weighted_results.csv",
    index=False
)

print("\nSaved to weighted_results.csv")