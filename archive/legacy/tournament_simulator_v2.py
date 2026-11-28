import pandas as pd
import joblib
import random

from dixon_coles import score_probability

stats = pd.read_csv("team_stats.csv")

home_goals_model = joblib.load("home_goals_model.pkl")
away_goals_model = joblib.load("away_goals_model.pkl")

NUM_SIMULATIONS = 5000

teams = [
    "Argentina",
    "Brazil",
    "France",
    "Spain",
    "England",
    "Germany",
    "Portugal",
    "Netherlands"
]

winner_counts = {team: 0 for team in teams}


def get_team(team):

    return stats[stats["team"] == team].iloc[0]


def build_features(home_team, away_team):

    home = get_team(home_team)
    away = get_team(away_team)

    home_elo = home["elo"]
    away_elo = away["elo"]

    home_form = home["form"]
    away_form = away["form"]

    home_avg_scored = home["avg_scored"]
    away_avg_scored = away["avg_scored"]

    home_avg_conceded = home["avg_conceded"]
    away_avg_conceded = away["avg_conceded"]

    return pd.DataFrame([{
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": home_elo - away_elo,

        "home_form": home_form,
        "away_form": away_form,
        "form_diff": home_form - away_form,

        "neutral": 1,

        "home_avg_goals_scored": home_avg_scored,
        "away_avg_goals_scored": away_avg_scored,

        "home_avg_goals_conceded": home_avg_conceded,
        "away_avg_goals_conceded": away_avg_conceded,

        "goal_attack_diff":
            home_avg_scored - away_avg_scored,

        "goal_defense_diff":
            away_avg_conceded - home_avg_conceded,

        "h2h_home_wins": 0,
        "h2h_away_wins": 0,
        "h2h_draws": 0,
        "h2h_diff": 0
    }])


def play_match(team1, team2):

    X = build_features(team1, team2)

    home_goals = max(
        0,
        home_goals_model.predict(X)[0]
    )

    away_goals = max(
        0,
        away_goals_model.predict(X)[0]
    )

    home_win = 0
    draw = 0
    away_win = 0

    for h in range(8):
        for a in range(8):

            p = score_probability(
                h,
                a,
                home_goals,
                away_goals,
                rho=-0.2
            )

            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p

    total = home_win + draw + away_win

    home_win /= total
    draw /= total
    away_win /= total

    r = random.random()

    if r < home_win:
        return team1

    elif r < home_win + draw:

        # penalties
        if random.random() < 0.5:
            return team1

        return team2

    else:
        return team2


for _ in range(NUM_SIMULATIONS):

    bracket = teams[:]

    random.shuffle(bracket)

    semifinalists = []

    for i in range(0, len(bracket), 2):

        semifinalists.append(
            play_match(
                bracket[i],
                bracket[i + 1]
            )
        )

    finalists = []

    for i in range(0, len(semifinalists), 2):

        finalists.append(
            play_match(
                semifinalists[i],
                semifinalists[i + 1]
            )
        )

    champion = play_match(
        finalists[0],
        finalists[1]
    )

    winner_counts[champion] += 1


print("\nTOURNAMENT WIN PROBABILITIES\n")

for team, wins in sorted(
    winner_counts.items(),
    key=lambda x: x[1],
    reverse=True
):

    print(
        f"{team:<15}"
        f"{wins / NUM_SIMULATIONS * 100:.2f}%"
    )