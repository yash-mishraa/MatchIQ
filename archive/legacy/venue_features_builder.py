import pandas as pd

df = pd.read_csv("h2h_results.csv")
stats = pd.read_csv("team_stats.csv")

home_advantage = []
away_advantage = []
venue_diff = []

for _, row in df.iterrows():

    home = stats[stats["team"] == row["home_team"]].iloc[0]
    away = stats[stats["team"] == row["away_team"]].iloc[0]

    h_adv = (
        home["home_avg_scored"]
        - away["away_avg_conceded"]
    )

    a_adv = (
        away["away_avg_scored"]
        - home["home_avg_conceded"]
    )

    home_advantage.append(h_adv)
    away_advantage.append(a_adv)
    venue_diff.append(h_adv - a_adv)

df["home_advantage"] = home_advantage
df["away_advantage"] = away_advantage
df["venue_diff"] = venue_diff

df.to_csv("h2h_results.csv", index=False)

print("Venue features added successfully.")