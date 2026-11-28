import pandas as pd
import random
from collections import defaultdict

from match_engine import get_expected_goals
from dixon_coles import score_probability

NUM_SIMULATIONS = 2000
MAX_GOALS = 8
RHO = -0.2

rankings = pd.read_csv("team_ratings.csv")

teams = (
    rankings
    .sort_values("elo", ascending=False)
    ["team"]
    .head(32)
    .tolist()
)

winner_counts = defaultdict(int)


def simulate_match(team_a, team_b):

    home_xg, away_xg = get_expected_goals(
        team_a,
        team_b
    )

    score_probs = []

    total = 0

    for h in range(MAX_GOALS + 1):
        for a in range(MAX_GOALS + 1):

            p = score_probability(
                h,
                a,
                home_xg,
                away_xg,
                rho=RHO
            )

            score_probs.append(
                (h, a, p)
            )

            total += p

    score_probs = [
        (h, a, p / total)
        for h, a, p in score_probs
    ]

    r = random.random()
    cumulative = 0

    for h, a, p in score_probs:

        cumulative += p

        if r <= cumulative:

            if h > a:
                return team_a

            elif a > h:
                return team_b

            else:

                return random.choice(
                    [team_a, team_b]
                )

    return random.choice([team_a, team_b])


for sim in range(NUM_SIMULATIONS):

    bracket = teams.copy()

    random.shuffle(bracket)

    while len(bracket) > 1:

        next_round = []

        for i in range(0, len(bracket), 2):

            team_a = bracket[i]
            team_b = bracket[i + 1]

            winner = simulate_match(
                team_a,
                team_b
            )

            next_round.append(winner)

        bracket = next_round

    champion = bracket[0]

    winner_counts[champion] += 1


print("\nWORLD CUP 2026 WIN PROBABILITIES\n")

for team, wins in sorted(
    winner_counts.items(),
    key=lambda x: x[1],
    reverse=True
):

    print(
        f"{team:<15}"
        f"{100*wins/NUM_SIMULATIONS:.2f}%"
    )