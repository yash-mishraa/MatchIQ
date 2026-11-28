import pandas as pd
import joblib

home_model = joblib.load("home_goals_model_v2.pkl")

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

importance = pd.DataFrame({
    "feature": features,
    "importance": home_model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\nHOME MODEL FEATURE IMPORTANCE\n")
print(importance)