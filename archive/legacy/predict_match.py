import joblib
import pandas as pd

model=joblib.load('fifa_model.pkl')

home_elo=float(input("Enter home team Elo rating: "))
away_elo=float(input("Enter away team Elo rating: "))
elo_diff=home_elo-away_elo

X=pd.DataFrame([{
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": elo_diff
    }
])

probabilities=model.predict_proba(X)[0]
print("\nPredicted probabilities:")
print("Home Win: ", round(probabilities[0] * 100, 2), "%")
print("Draw: ", round(probabilities[1] * 100, 2), "%")
print("Away Win: ", round(probabilities[2] * 100, 2), "%")