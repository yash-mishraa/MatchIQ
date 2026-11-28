import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error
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

y_home = df["home_score"]
y_away = df["away_score"]

split_index = int(0.8 * len(df))

X_test = X.iloc[split_index:]

y_home_test = y_home.iloc[split_index:]
y_away_test = y_away.iloc[split_index:]

home_model = joblib.load("home_goals_model_v2.pkl")
away_model = joblib.load("away_goals_model_v2.pkl")

home_pred = home_model.predict(X_test)
away_pred = away_model.predict(X_test)

home_mae = mean_absolute_error(y_home_test, home_pred)
away_mae = mean_absolute_error(y_away_test, away_pred)

winner_correct = 0
draw_correct = 0
exact_score_correct = 0

total_matches = len(X_test)

for actual_h, actual_a, pred_h, pred_a in zip(
    y_home_test,
    y_away_test,
    home_pred,
    away_pred
):

    pred_h_round = round(pred_h)
    pred_a_round = round(pred_a)

    if actual_h > actual_a:
        actual_result = "H"
    elif actual_h < actual_a:
        actual_result = "A"
    else:
        actual_result = "D"

    if pred_h_round > pred_a_round:
        pred_result = "H"
    elif pred_h_round < pred_a_round:
        pred_result = "A"
    else:
        pred_result = "D"

    if actual_result == pred_result:
        winner_correct += 1

    if actual_result == "D" and pred_result == "D":
        draw_correct += 1

    if (
        pred_h_round == actual_h
        and pred_a_round == actual_a
    ):
        exact_score_correct += 1

print("\n" + "=" * 40)
print("SCORE MODEL EVALUATION")
print("=" * 40)

print(f"\nHome Goals MAE : {home_mae:.3f}")
print(f"Away Goals MAE : {away_mae:.3f}")

print(
    f"\nWinner Accuracy : "
    f"{100 * winner_correct / total_matches:.2f}%"
)

print(
    f"Draw Accuracy   : "
    f"{100 * draw_correct / total_matches:.2f}%"
)

print(
    f"Exact Score Accuracy : "
    f"{100 * exact_score_correct / total_matches:.2f}%"
)