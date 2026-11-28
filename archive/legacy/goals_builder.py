import pandas as pd

df=pd.read_csv("form_results.csv")

df["date"]=pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

goals_scored_history={}
goals_conceded_history={}

home_avg_scored=[]
away_avg_scored=[]
home_avg_conceded=[]
away_avg_conceded=[]    

for _, row in df.iterrows():
    home_team = row["home_team"]
    away_team = row["away_team"]

    if home_team not in goals_scored_history:
        goals_scored_history[home_team] = []
        goals_conceded_history[home_team] = []

    if away_team not in goals_scored_history:
        goals_scored_history[away_team] = []
        goals_conceded_history[away_team] = []

    h_scored = goals_scored_history[home_team][-5:]
    a_scored = goals_scored_history[away_team][-5:]

    h_conceded = goals_conceded_history[home_team][-5:]
    a_conceded = goals_conceded_history[away_team][-5:]

    home_avg_scored.append(sum(h_scored)/len(h_scored) if h_scored else 0)
    away_avg_scored.append(sum(a_scored)/len(a_scored) if a_scored else 0)

    home_avg_conceded.append(sum(h_conceded)/len(h_conceded) if h_conceded else 0)
    away_avg_conceded.append(sum(a_conceded)/len(a_conceded) if a_conceded else 0)

    goals_scored_history[home_team].append(row["home_score"])
    goals_conceded_history[home_team].append(row["away_score"])

    goals_scored_history[away_team].append(row["away_score"])
    goals_conceded_history[away_team].append(row["home_score"])

df["home_avg_goals_scored"]=home_avg_scored
df["away_avg_goals_scored"]=away_avg_scored

df["home_avg_goals_conceded"]=home_avg_conceded
df["away_avg_goals_conceded"]=away_avg_conceded     

df["goal_attack_diff"] = (df["home_avg_goals_scored"] - df["away_avg_goals_conceded"])
df["goal_defense_diff"] = (df["away_avg_goals_conceded"] - df["home_avg_goals_scored"])

print(df[["home_avg_goals_scored","away_avg_goals_scored","goal_attack_diff"]].head())

df.to_csv("goals_results.csv", index=False)
print("\nGoal data has been added and saved to goals_results.csv")
