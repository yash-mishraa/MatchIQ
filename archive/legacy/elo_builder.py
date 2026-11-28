import pandas as pd

df=pd.read_csv('processed_results.csv')
df["date"] = pd.to_datetime(df["date"])
df=df.sort_values("date").reset_index(drop=True)
ratings={}
K=20

home_elo_list=[]
away_elo_list=[]

for _,row in df.iterrows():
    home_team=row["home_team"]
    away_team=row["away_team"]
    
    if home_team not in ratings:
        ratings[home_team]=1500
    if away_team not in ratings:
        ratings[away_team]=1500
    
    home_elo=ratings[home_team]
    away_elo=ratings[away_team]
    
    home_elo_list.append(home_elo)
    away_elo_list.append(away_elo)
    
    expected_home=1/(1+10**((away_elo-home_elo)/400))
    expected_away=1-expected_home
    
    if row["result"]==0: #Home win
        actual_home=1
        actual_away=0
    elif row["result"]==2: #Away win
        actual_home=0
        actual_away=1
    else: #Draw
        actual_home=0.5
        actual_away=0.5

    ratings[home_team]=home_elo+K*(actual_home-expected_home)
    ratings[away_team]=away_elo+K*(actual_away-expected_away)

ratings_df=pd.DataFrame(list(ratings.items()), columns=["team", "elo"])
ratings_df = ratings_df.sort_values(by="elo",ascending=False).reset_index(drop=True)
print("\nTop 20 teams by Elo rating: ")
print(ratings_df.head(20))
ratings_df.to_csv('team_ratings.csv', index=False)
print("\nTeam ratings calculated and saved to 'team_ratings.csv'")

df["home_elo"]=home_elo_list
df["away_elo"]=away_elo_list
df["elo_diff"]=df["home_elo"]-df["away_elo"]

print(df[["home_team", "away_team", "home_elo", "away_elo", "elo_diff"]].head())

df.to_csv('elo_results.csv', index=False)
print("\nElo ratings added and saved to 'elo_results.csv'")
    