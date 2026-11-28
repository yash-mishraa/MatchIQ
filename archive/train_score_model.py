import pandas as pd
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

df=pd.read_csv('h2h_results.csv')

df["date"]=pd.to_datetime(df["date"])
df=df.sort_values("date").reset_index(drop=True)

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

X=df[features]

y_home=df["home_score"]
y_away=df["away_score"]

split_index=int(0.8*len(df))

X_train=X.iloc[:split_index]
X_test=X.iloc[split_index:]

y_home_train=y_home.iloc[:split_index]
y_home_test=y_home.iloc[split_index:]
y_away_train=y_away.iloc[:split_index]
y_away_test=y_away.iloc[split_index:]   

home_model=XGBRegressor(n_estimators=1000, max_depth=4, learning_rate=0.02, subsample=0.8, colsample_bytree=0.8,min_child_weight=5, random_state=42)
away_model=XGBRegressor(n_estimators=1000, max_depth=4, learning_rate=0.02, subsample=0.8, colsample_bytree=0.8,min_child_weight=5, random_state=42)

home_model.fit(X_train, y_home_train)
away_model.fit(X_train, y_away_train)

home_pred=home_model.predict(X_test)
away_pred=away_model.predict(X_test)

print("\nHome Goals MAE: ")
print(round(mean_absolute_error(y_home_test, home_pred), 3))
print("\nAway Goals MAE: ")
print(round(mean_absolute_error(y_away_test, away_pred), 3))

joblib.dump(home_model, 'home_goals_model.pkl')
joblib.dump(away_model, 'away_goals_model.pkl')

print("\nHome and Away goal models saved to 'home_goals_model.pkl' and 'away_goals_model.pkl' respectively")

