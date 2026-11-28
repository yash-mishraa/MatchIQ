import pandas as pd
import random

NUM_SIMULATIONS = 5000

rankings = pd.read_csv("team_ratings.csv")
print(rankings.columns.tolist())
print(len(rankings))

teams = rankings.sort_values(
    "elo",
    ascending=False
)["team"].head(32).tolist()

winner_counts = {team: 0 for team in teams}

def match_win_probability(team1_elo, team2_elo):

    return 1 / (1 + 10 ** ((team2_elo - team1_elo) / 400))

for _ in range(NUM_SIMULATIONS):

    tournament_teams = teams.copy()

    while len(tournament_teams) > 1:

        next_round = []

        random.shuffle(tournament_teams)

        for i in range(0, len(tournament_teams), 2):

            team_a = tournament_teams[i]
            team_b = tournament_teams[i + 1]

            elo_a = rankings.loc[
                rankings["team"] == team_a,
                "elo"
            ].values[0]

            elo_b = rankings.loc[
                rankings["team"] == team_b,
                "elo"
            ].values[0]

            p_a = match_win_probability(
                elo_a,
                elo_b
            )

            winner = (
                team_a
                if random.random() < p_a
                else team_b
            )

            next_round.append(winner)

        tournament_teams = next_round

    champion = tournament_teams[0]
    winner_counts[champion] += 1

print("\nWORLD CUP 2026 WIN PROBABILITIES\n")

for team, wins in sorted(
    winner_counts.items(),
    key=lambda x: x[1],
    reverse=True
):

    print(
        f"{team:<15}"
        f"{100 * wins / NUM_SIMULATIONS:.2f}%"
    )