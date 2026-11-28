import pandas as pd

df=pd.read_csv("h2h_results.csv")

team_stats={}

for team in pd.concat([df["home_team"], df["away_team"]]).unique():
    
    home_matches=df[df["home_team"]==team]
    away_matches=df[df["away_team"]==team]

    elo = 1500 

    if len(home_matches) > 0:
        elo = home_matches.iloc[-1]["home_elo"]
    elif len(away_matches) > 0:
        elo = away_matches.iloc[-1]["away_elo"]

    form = 0
    if len(home_matches) > 0:
        form = home_matches.iloc[-1]["home_form"]
    elif len(away_matches) > 0:
        form = away_matches.iloc[-1]["away_form"]

    total_matches = len(home_matches) + len(away_matches)
    
    avg_scored=(home_matches["home_score"].sum() + away_matches["away_score"].sum()) / max(1, total_matches)
    avg_conceded=(home_matches["away_score"].sum() + away_matches["home_score"].sum()) / max(1, total_matches)

    home_avg_scored=(home_matches["home_score"].mean() if len(home_matches) > 0 else 0)
    home_avg_conceded=(home_matches["away_score"].mean() if len(home_matches) > 0 else 0)
    away_avg_scored=(away_matches["away_score"].mean() if len(away_matches) > 0 else 0)
    away_avg_conceded=(away_matches["home_score"].mean() if len(away_matches) > 0 else 0)

    team_stats[team]={"elo": elo, "form": form, "avg_scored": avg_scored, "avg_conceded": avg_conceded, "home_avg_scored": home_avg_scored, "home_avg_conceded": home_avg_conceded, "away_avg_scored": away_avg_scored, "away_avg_conceded": away_avg_conceded}
    
team_stats_df=pd.DataFrame(team_stats).T.reset_index()

team_stats_df.columns=["team", "elo", "form", "avg_scored", "avg_conceded", "home_avg_scored", "home_avg_conceded", "away_avg_scored", "away_avg_conceded"]
team_stats_df.to_csv("team_stats.csv", index=False)
print("Team stats have been calculated and saved to team_stats.csv")
