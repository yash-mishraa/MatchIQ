import pandas as pd

df = pd.read_csv("h2h_results.csv")

competition_column = "tournament"

weights = {
    "FIFA World Cup": 1.30,
    "UEFA European Championship": 1.20,
    "Copa America": 1.20,
    "AFC Asian Cup": 1.15,
    "Africa Cup of Nations": 1.15,
    "CONCACAF Gold Cup": 1.10,
    "UEFA Nations League": 1.05,
    "FIFA Confederations Cup": 1.10,
    "World Cup qualification": 1.10,
    "UEFA Euro qualification": 1.05,
    "Copa America qualification": 1.05,
    "Friendly": 0.80
}

df["competition_weight"] = (
    df[competition_column]
    .map(weights)
    .fillna(1.00)
)

print(
    df[
        [competition_column, "competition_weight"]
    ].head(20)
)

df.to_csv("competition_results.csv", index=False)

print(
    "\nCompetition feature added and saved to competition_results.csv"
)