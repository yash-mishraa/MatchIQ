import pandas as pd
import joblib
import numpy as np

from dixon_coles import score_probability

df = pd.read_csv("h2h_results.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)


features = [
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_elo_win_prob",

    "home_form",
    "away_form",
    "form_diff",

    "neutral",

    "home_avg_goals_scored",
    "away_avg_goals_scored",

    "home_avg_goals_conceded",
    "away_avg_goals_conceded",

    "goal_attack_diff",
    "goal_defense_diff",

    "h2h_home_wins",
    "h2h_away_wins",
    "h2h_draws",
    "h2h_diff",

    "home_advantage",
    "away_advantage",
    "venue_diff"
]

X = df[features]

split_index = int(0.8 * len(df))

X_test = X.iloc[split_index:]

actual_home = df["home_score"].iloc[split_index:].values
actual_away = df["away_score"].iloc[split_index:].values

home_model = joblib.load("home_goals_model_v2.pkl")
away_model = joblib.load("away_goals_model_v2.pkl")

pred_home = home_model.predict(X_test)
pred_away = away_model.predict(X_test)

rho_values = [
    -0.20,
    -0.15,
    -0.10,
    -0.05,
     0.00,
     0.05
]

max_goals = 10

print("\nRHO CALIBRATION")
print("=" * 50)

best_rho = None
best_accuracy = -1

for rho in rho_values:

    correct = 0

    for ph, pa, ah, aa in zip(
        pred_home,
        pred_away,
        actual_home,
        actual_away
    ):

        home_win = 0
        draw = 0
        away_win = 0

        for h in range(max_goals + 1):
            for a in range(max_goals + 1):

                prob = score_probability(
                    h,
                    a,
                    ph,
                    pa,
                    rho=rho
                )

                if h > a:
                    home_win += prob
                elif h == a:
                    draw += prob
                else:
                    away_win += prob

        probs = [
            ("H", home_win),
            ("D", draw),
            ("A", away_win)
        ]

        predicted = max(probs, key=lambda x: x[1])[0]

        if ah > aa:
            actual = "H"
        elif ah < aa:
            actual = "A"
        else:
            actual = "D"

        if predicted == actual:
            correct += 1

    accuracy = correct / len(actual_home)

    print(
        f"rho={rho:>5}   "
        f"winner accuracy={accuracy*100:.2f}%"
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_rho = rho

print("\nBEST RESULT")
print("-" * 50)
print(f"Best rho: {best_rho}")
print(f"Winner Accuracy: {best_accuracy*100:.2f}%")