import pandas as pd

df=pd.read_csv("elo_results.csv")

df["date"]=pd.to_datetime(df["date"])

df=df.sort_values("date").reset_index(drop=True)

team_history={}

home_form_list=[]
away_form_list=[]

for _, row in df.iterrows():
    home_team=row["home_team"]
    away_team=row["away_team"]
    
    if home_team not in team_history:
        team_history[home_team]=[]
    if away_team not in team_history:
        team_history[away_team]=[]

    home_form=sum(team_history[home_team][-5:])
    away_form=sum(team_history[away_team][-5:])

    home_form_list.append(home_form)
    away_form_list.append(away_form)

    if row["result"] == 0 :
        team_history[home_team].append(3)
        team_history[away_team].append(0)

    elif row["result"] == 2:
        team_history[home_team].append(0)
        team_history[away_team].append(3)

    else:
        team_history[home_team].append(1)
        team_history[away_team].append(1)   

df["home_form"]=home_form_list
df["away_form"]=away_form_list
df["form_diff"]=(df["home_form"]-df["away_form"])
print(df[["home_team","away_team","home_form","away_form","form_diff"]].head(20))
df.to_csv("form_results.csv", index=False)
print("\nForm data has been added and saved to form_results.csv")