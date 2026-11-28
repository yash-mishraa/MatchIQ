import pandas as pd

df=pd.read_csv("goals_results.csv")
h2h_history={}

h2h_home_wins_list=[]
h2h_away_wins_list=[]
h2h_draws_list=[]
h2h_diff_list=[]

for _, row in df.iterrows():

    home_team=row["home_team"]  
    away_team=row["away_team"]

    pair = tuple(sorted([home_team, away_team]))

    if pair not in h2h_history:
        h2h_history[pair]={"wins":{}, "draws":0}

    pair_data=h2h_history[pair]

    home_wins=pair_data["wins"].get(home_team, 0)
    away_wins=pair_data["wins"].get(away_team, 0)
    draws=pair_data["draws"]

    h2h_home_wins_list.append(home_wins)
    h2h_away_wins_list.append(away_wins)
    h2h_draws_list.append(draws)
    h2h_diff_list.append(home_wins - away_wins)

    if row["result"] == 0:
        pair_data["wins"][home_team]=(pair_data["wins"].get(home_team, 0) + 1)
    elif row["result"] == 2:
        pair_data["wins"][away_team]=(pair_data["wins"].get(away_team, 0) + 1)
    else:
        pair_data["draws"] += 1

df["h2h_home_wins"]=h2h_home_wins_list
df["h2h_away_wins"]=h2h_away_wins_list  
df["h2h_draws"]=h2h_draws_list
df["h2h_diff"]=h2h_diff_list

print(df[["home_team","away_team","h2h_home_wins","h2h_away_wins","h2h_draws","h2h_diff"]].head(20))

df.to_csv("h2h_results.csv", index=False)
print("\nH2H data has been added and saved to h2h_results.csv")