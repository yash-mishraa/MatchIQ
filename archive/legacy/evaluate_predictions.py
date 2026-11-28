import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv('h2h_results.csv')
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

features = [
    "home_elo",
    "away_elo",
    "elo_diff",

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
    "h2h_diff"
]

X = df[features]

y_actual = df["result"]

split_index = int(0.8 * len(df))

X_test = X.iloc[split_index:]
y_test = y_actual.iloc[split_index:]

home_model = joblib.load("home_goals_model_v2.pkl")
away_model = joblib.load("away_goals_model_v2.pkl")

home_pred = home_model.predict(X_test)
away_pred = away_model.predict(X_test)

pred_results = []

for h, a in zip(home_pred, away_pred):

    if h > a:
        pred_results.append(0)  # home win

    elif h < a:
        pred_results.append(2)  # away win

    else:
        pred_results.append(1)  # draw
accuracy = accuracy_score(y_test, pred_results)

print("\n" + "="*40)
print("MATCH OUTCOME EVALUATION")
print("="*40)

print(f"\nAccuracy: {accuracy*100:.2f}%")

print("\nConfusion Matrix")
print("Rows = Actual")
print("Cols = Predicted\n")

print(confusion_matrix(y_test, pred_results))