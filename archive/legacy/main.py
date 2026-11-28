import pandas as pd
df=pd.read_csv('results.csv')
df=df.dropna(subset=["home_score", "away_score"])

print("Dataset shape: ")
print(df.shape)

print("\nMissing values: ")
print(df.isnull().sum())

df["date"] = pd.to_datetime(df["date"])

print("\nData types: ")
print(df.dtypes)

def get_result(row):
    if row["home_score"] > row["away_score"]:
        return 0 #Home win
    elif row["home_score"] < row["away_score"]:
        return 2 #Away win
    else:
        return 1 #Draw

df["result"] = df.apply(get_result, axis=1)

print("\nResults distribution: ")
print(df["result"].value_counts())

df.to_csv('processed_results.csv', index=False)
print("\nProcessed dataset saved to 'processed_results.csv'")