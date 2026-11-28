import pandas as pd
import joblib

model = joblib.load("fifa_model_v2.pkl")

df = pd.read_csv("competition_results.csv")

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
    "venue_diff",
    "competition_weight"
]

X = df[features]
y = df["result"]

split_index = int(0.8 * len(df))

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

predictions = model.predict(X_test)

total_matches = len(X_test)

favorite_matches = 0
favorite_correct = 0

underdog_matches = 0
underdog_wins = 0

draw_matches = 0

for idx in range(len(X_test)):

    row = X_test.iloc[idx]

    actual = y_test.iloc[idx]
    predicted = predictions[idx]

    elo_diff = row["elo_diff"]

    if elo_diff > 0:
        favorite = 0    
        underdog = 2
    elif elo_diff < 0:
        favorite = 2     
        underdog = 0
    else:
        draw_matches += 1
        continue

    favorite_matches += 1

    if actual == favorite:
        favorite_correct += 1

    if actual == underdog:
        underdog_wins += 1
        underdog_matches += 1

favorite_accuracy = (
    100 * favorite_correct / favorite_matches
    if favorite_matches > 0 else 0
)

underdog_rate = (
    100 * underdog_wins / favorite_matches
    if favorite_matches > 0 else 0
)

model_accuracy = (
    100 * (predictions == y_test).sum() / len(y_test)
)

print("\n" + "="*50)
print("FAVORITE ANALYSIS")
print("="*50)

print(f"\nTest Matches              : {total_matches}")
print(f"Matches with Favorite     : {favorite_matches}")
print(f"Equal Elo Matches         : {draw_matches}")

print(f"\nFavorite Win Rate         : {favorite_accuracy:.2f}%")
print(f"Underdog Win Rate         : {underdog_rate:.2f}%")

print(f"\nModel Prediction Accuracy : {model_accuracy:.2f}%")

print("\nInterpretation:")
print("- Favorite Win Rate > 60% = reasonable")
print("- Favorite Win Rate > 65% = strong")
print("- Favorite Win Rate > 70% = excellent")
print("- Underdog Win Rate usually falls between 20%-35%")