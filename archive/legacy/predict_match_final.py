import pandas as pd
import joblib
from scipy.stats import poisson
from dixon_coles import score_probability
stats=pd.read_csv("team_stats.csv")
'''result_model=joblib.load("fifa_model.pkl")'''

home_goals_model=joblib.load("home_goals_model.pkl")
away_goals_model=joblib.load("away_goals_model.pkl")

home_team=input("Enter the home team: ").strip()
away_team=input("Enter the away team: ").strip()

if home_team not in stats["team"].values:
    print(f"Error: {home_team} not found in team stats.")
    exit(1)

if away_team not in stats["team"].values:
    print(f"Error: {away_team} not found in team stats.")
    exit(1)

home = stats[stats["team"]==home_team].iloc[0]
away = stats[stats["team"]==away_team].iloc[0]

home_elo = home["elo"]
away_elo = away["elo"]

home_form = home["form"]
away_form = away["form"]

home_avg_scored = home["avg_scored"]
away_avg_scored = away["avg_scored"]

home_avg_conceded = home["avg_conceded"]
away_avg_conceded = away["avg_conceded"]

elo_diff = home_elo - away_elo
form_diff = home_form - away_form

goal_attack_diff = home_avg_scored - away_avg_scored
goal_defense_diff = away_avg_conceded - home_avg_conceded

h2h_df = pd.read_csv("h2h_results.csv")

matches=h2h_df[((h2h_df["home_team"]==home_team) & (h2h_df["away_team"]==away_team)) | ((h2h_df["home_team"]==away_team) & (h2h_df["away_team"]==home_team))]

home_h2h_wins=0
away_h2h_wins=0
h2h_draws=0

for _, row in matches.iterrows():
    if row["result"]==1:
        h2h_draws+=1
    elif row["result"]==0:
        if row["home_team"]==home_team:
            home_h2h_wins+=1
        else:
            away_h2h_wins+=1
    elif row["result"]==2:
        if row["home_team"]==home_team:
            away_h2h_wins+=1
        else:
            home_h2h_wins+=1

h2h_diff=home_h2h_wins-away_h2h_wins

X = pd.DataFrame([{
    "home_elo": home_elo,
    "away_elo": away_elo,
    "elo_diff": elo_diff,
    "home_form": home_form,
    "away_form": away_form,
    "form_diff": form_diff,
    "neutral": 0,
    "home_avg_goals_scored": home_avg_scored,
    "away_avg_goals_scored": away_avg_scored,
    "home_avg_goals_conceded": home_avg_conceded,
    "away_avg_goals_conceded": away_avg_conceded,
    "goal_attack_diff": goal_attack_diff,
    "goal_defense_diff": goal_defense_diff,
    "h2h_home_wins": home_h2h_wins,
    "h2h_away_wins": away_h2h_wins,
    "h2h_draws": h2h_draws,
    "h2h_diff": h2h_diff,
}])

'''probs = result_model.predict_proba(X)[0]'''
pred_home_goals = home_goals_model.predict(X)[0]
pred_away_goals = away_goals_model.predict(X)[0]
pred_home_goals = max(pred_home_goals, 0)
pred_away_goals = max(pred_away_goals, 0)
max_goals=15

home_win_prob=0
draw_prob=0
away_win_prob=0

score_probs=[]

for h in range(max_goals + 1):
    for a in range(max_goals + 1):
        prob = score_probability(
            h,
            a,
            pred_home_goals,
            pred_away_goals,
            rho=-0.2
        )
        score_probs.append((h, a, prob))
        if h > a:
            home_win_prob += prob
        elif h == a:
            draw_prob += prob
        else:
            away_win_prob += prob

total_prob = home_win_prob + draw_prob + away_win_prob

home_win_prob /= total_prob
draw_prob /= total_prob
away_win_prob /= total_prob

score_probs.sort(key=lambda x: x[2], reverse=True)

print("\n" + "="*40)
print(f"{home_team} vs {away_team}")
print("="*40)

print("\nWin Probabilities")
print("------------------")
print(f"{home_team:<12}: {home_win_prob*100:.2f}%")
print(f"Draw{'':<8}: {draw_prob*100:.2f}%")
print(f"{away_team:<12}: {away_win_prob*100:.2f}%")

winner = max(
    [
        (home_win_prob, home_team),
        (draw_prob, "Draw"),
        (away_win_prob, away_team)
    ]
)[1]

print(f"\nModel Prediction: {winner}")
print("\nExpected Goals")
print(f"{home_team:<12}: {pred_home_goals:.2f}")
print(f"{away_team:<12}: {pred_away_goals:.2f}")

print("\nTop 5 Most Likely Scores")
print("------------------------")

for h, a, prob in score_probs[:5]:
    print(
        f"{home_team} {h}-{a} {away_team}"
        f" ({prob*100:.2f}%)"
    )