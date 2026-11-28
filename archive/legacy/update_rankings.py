import pandas as pd

df = pd.read_csv("results.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

teams = {}

K = 20


def expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


for _, row in df.iterrows():

    home = row["home_team"]
    away = row["away_team"]

    if home not in teams:
        teams[home] = {
            "elo": 1500,
            "matches": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "gf": 0,
            "ga": 0
        }

    if away not in teams:
        teams[away] = {
            "elo": 1500,
            "matches": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "gf": 0,
            "ga": 0
        }

    home_elo = teams[home]["elo"]
    away_elo = teams[away]["elo"]

    if pd.isna(row["home_score"]) or pd.isna(row["away_score"]):
        continue

    home_score = int(row["home_score"])
    away_score = int(row["away_score"])

    expected_home = expected_score(home_elo, away_elo)
    expected_away = expected_score(away_elo, home_elo)

    if home_score > away_score:
        actual_home = 1
        actual_away = 0

        teams[home]["wins"] += 1
        teams[away]["losses"] += 1

    elif home_score < away_score:
        actual_home = 0
        actual_away = 1

        teams[away]["wins"] += 1
        teams[home]["losses"] += 1

    else:
        actual_home = 0.5
        actual_away = 0.5

        teams[home]["draws"] += 1
        teams[away]["draws"] += 1

    teams[home]["elo"] += K * (actual_home - expected_home)
    teams[away]["elo"] += K * (actual_away - expected_away)

    teams[home]["matches"] += 1
    teams[away]["matches"] += 1

    teams[home]["gf"] += home_score
    teams[home]["ga"] += away_score

    teams[away]["gf"] += away_score
    teams[away]["ga"] += home_score


ranking_rows = []

for team, data in teams.items():

    ranking_rows.append({
        "team": team,
        "elo": round(data["elo"], 2),
        "matches_played": data["matches"],
        "wins": data["wins"],
        "draws": data["draws"],
        "losses": data["losses"],
        "goals_for": data["gf"],
        "goals_against": data["ga"]
    })


rankings = pd.DataFrame(ranking_rows)

rankings = rankings.sort_values(
    "elo",
    ascending=False
).reset_index(drop=True)

rankings["rank"] = rankings.index + 1

rankings = rankings[
    [
        "rank",
        "team",
        "elo",
        "matches_played",
        "wins",
        "draws",
        "losses",
        "goals_for",
        "goals_against"
    ]
]

print(rankings.head(25))

rankings.to_csv(
    "team_ratings.csv",
    index=False
)

print("\nRankings saved to team_ratings.csv")