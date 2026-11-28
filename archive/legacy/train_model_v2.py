import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df=pd.read_csv('weighted_results.csv')
df["date"]=pd.to_datetime(df["date"])
df=df.sort_values("date").reset_index(drop=True)

X=df[[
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
    ]]
y=df["result"]

split_index=int(0.8*len(df))

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

weights_train = (
    df.iloc[:split_index]["combined_weight"]
)

print("Training samples: ", len(X_train))
print("Testing samples: ", len(X_test))

model=RandomForestClassifier(n_estimators=500, max_depth=12, random_state=42,class_weight='balanced',n_jobs=-1)
model.fit(
    X_train,
    y_train,
    sample_weight=weights_train
)

predictions=model.predict(X_test)

accuracy=accuracy_score(y_test, predictions)
print("\nModel Accuracy: ")
print(round(accuracy*100, 2), "%")
print("\nClassification Report: ")
print(classification_report(y_test, predictions))

joblib.dump(model, 'fifa_model_v2.pkl')
print("\nModel saved to 'fifa_model_v2.pkl'")

feature_importances=pd.DataFrame({  
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

feature_importances=feature_importances.sort_values(by='Importance', ascending=False)
print("\nFeature Importances:" )
print(feature_importances)