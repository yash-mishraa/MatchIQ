import pandas as pd

df = pd.read_csv("h2h_results.csv")

elo_diff = df["home_elo"] - df["away_elo"]

df["home_elo_win_prob"] = (
    1 / (1 + 10 ** (-elo_diff / 400))
)

df.to_csv("h2h_results.csv", index=False)

print("Added home_elo_win_prob")