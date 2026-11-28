import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df=pd.read_csv('h2h_results.csv')

X=df[["home_elo", "away_elo", "elo_diff","home_form", "away_form", "form_diff","neutral","home_avg_goals_scored","away_avg_goals_scored","home_avg_goals_conceded","away_avg_goals_conceded","goal_attack_diff","goal_defense_diff","h2h_home_wins","h2h_away_wins","h2h_draws","h2h_diff"]]
y=df["result"]

split_index=int(0.8*len(df))

X_train=X.iloc[:split_index]
X_test=X.iloc[split_index:]

y_train=y.iloc[:split_index]
y_test=y.iloc[split_index:]

print("Training samples: ", len(X_train))
print("Testing samples: ", len(X_test))

model=XGBClassifier(n_estimators=500, max_depth=6, random_state=42,learning_rate=0.05,objective="multi:softprob",num_class=3,eval_metric="mlogloss")

model.fit(X_train, y_train)
predictions=model.predict(X_test)
accuracy=accuracy_score(y_test, predictions)
print("\nModel Accuracy: ")
print(round(accuracy*100, 2), "%")
print("\nClassification Report: ")
print(classification_report(y_test, predictions))
joblib.dump(model, 'fifa_xgb_model.pkl')
print("\nModel saved to 'fifa_xgb_model.pkl'")

feature_importances=pd.DataFrame({  
    'Feature': X.columns,
    'Importance': model.feature_importances_
})
feature_importances=feature_importances.sort_values('Importance', ascending=False)
print("\nFeature Importances: ")
print(feature_importances)