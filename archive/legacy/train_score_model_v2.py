import pandas as pd
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV

df=pd.read_csv('weighted_results.csv')

df["date"]=pd.to_datetime(df["date"])
df=df.sort_values("date").reset_index(drop=True)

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
]

X=df[features]
y_home=df["home_score"]
y_away=df["away_score"]
split_index=int(0.8*len(df))
weights_train = (
    df.iloc[:split_index]["combined_weight"]
)
X_train=X.iloc[:split_index]
X_test=X.iloc[split_index:]
y_home_train=y_home.iloc[:split_index]
y_home_test=y_home.iloc[split_index:]
y_away_train=y_away.iloc[:split_index]
y_away_test=y_away.iloc[split_index:]

param_grid = {
    "n_estimators": [300,500,800,1000,1200],
    "max_depth": [3,4,5,6],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "subsample": [0.7, 0.8,0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7]
}

base_model = XGBRegressor(objective='reg:squarederror', random_state=42)

home_search=RandomizedSearchCV(base_model,param_grid, n_iter=20, scoring='neg_mean_absolute_error', cv=3, verbose=1, n_jobs=-1 )
away_search=RandomizedSearchCV(base_model,param_grid, n_iter=20, scoring='neg_mean_absolute_error', cv=3, verbose=1, n_jobs=-1 )

print("\nTuning Home Score Model...")
home_search.fit(
    X_train,
    y_home_train,
    sample_weight=weights_train
)

print("\nTuning Away Score Model...")
away_search.fit(
    X_train,
    y_away_train,
    sample_weight=weights_train
)

home_model=home_search.best_estimator_
away_model=away_search.best_estimator_

home_pred=home_model.predict(X_test)
away_pred=away_model.predict(X_test)

home_mae=mean_absolute_error(y_home_test, home_pred)
away_mae=mean_absolute_error(y_away_test, away_pred)

print("\nBEST Home Score Model Parameters: ", home_search.best_params_)
print("\nBEST Away Score Model Parameters: ", away_search.best_params_) 
print("\nHome Goals MAE: ")
print(round(home_mae, 3))   
print("\nAway Goals MAE: ")
print(round(away_mae, 3))   
joblib.dump(home_model, 'home_goals_model_v2.pkl')
joblib.dump(away_model, 'away_goals_model_v2.pkl')
print("\nHome and Away goal models saved to 'home_goals_model_v2.pkl' and 'away_goals_model_v2.pkl' respectively")