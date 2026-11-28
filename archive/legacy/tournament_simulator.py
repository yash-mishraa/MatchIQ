import pandas as pd
import random

ratings = pd.read_csv("team_ratings.csv")

NUM_SIMULATIONS = 5000

teams = [
    "Argentina",
    "Brazil",
    "France",
    "Spain",
    "England",
    "Germany",
    "Portugal",
    "Netherlands"
]

winner_counts = {team: 0 for team in teams}


def get_elo(team):
    return ratings.loc[
        ratings["team"] == team,
        "elo"
    ].iloc[0]


def win_probability(team1, team2):

    elo1 = get_elo(team1)
    elo2 = get_elo(team2)

    return 1 / (
        1 + 10 ** ((elo2 - elo1) / 400)
    )


def play_match(team1, team2):

    p = win_probability(team1, team2)

    if random.random() < p:
        return team1

    return team2


for _ in range(NUM_SIMULATIONS):

    quarterfinals = teams[:]

    random.shuffle(quarterfinals)

    semifinalists = []

    for i in range(0, len(quarterfinals), 2):

        winner = play_match(
            quarterfinals[i],
            quarterfinals[i + 1]
        )

        semifinalists.append(winner)

    finalists = []

    for i in range(0, len(semifinalists), 2):

        winner = play_match(
            semifinalists[i],
            semifinalists[i + 1]
        )

        finalists.append(winner)

    champion = play_match(
        finalists[0],
        finalists[1]
    )

    winner_counts[champion] += 1


print("\nTOURNAMENT WIN PROBABILITIES\n")

for team, wins in sorted(
    winner_counts.items(),
    key=lambda x: x[1],
    reverse=True
):

    print(
        f"{team:<15}"
        f"{wins / NUM_SIMULATIONS * 100:.2f}%"
    )