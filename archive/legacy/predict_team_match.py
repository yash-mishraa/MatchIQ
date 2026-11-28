import pandas as pd
import joblib

ratings_df=pd.read_csv('team_ratings.csv')
model=joblib.load('fifa_model.pkl')

home_team=input("Enter home team name: ").strip()
away_team=input("Enter away team name: ").strip()

if home_team not in ratings_df["team"].values:
    print(f"Error: Home team '{home_team}' not found in ratings.")
    exit(1)
if away_team not in ratings_df["team"].values:
    print(f"Error: Away team '{away_team}' not found in ratings.")
    exit(1)
home_elo=ratings_df.loc[ratings_df["team"]==home_team, "elo"].values[0]
away_elo=ratings_df.loc[ratings_df["team"]==away_team, "elo"].values[0]
elo_diff=home_elo-away_elo

X=pd.DataFrame([{
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": elo_diff
    }])

probabilities=model.predict_proba(X)[0]

print("\n Match Prediction:")
print(f"{home_team} Elo: {home_elo:.2f}")
print(f"{away_team} Elo: {away_elo:.2f}")

print("\nPredicted probabilities:") 
print("Home Win: ", round(probabilities[0] * 100, 2), "%")
print("Draw: ", round(probabilities[1] * 100, 2), "%")
print("Away Win: ", round(probabilities[2] * 100, 2), "%")

