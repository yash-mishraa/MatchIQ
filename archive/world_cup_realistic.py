import pandas as pd
import random
from collections import defaultdict

from match_engine import get_expected_goals
from dixon_coles import score_probability
goal_cache = {}
NUM_SIMULATIONS = 5000
RHO = -0.2

rankings = pd.read_csv("team_ratings.csv")

teams = (
    rankings
    .sort_values("elo", ascending=False)
    ["team"]
    .head(32)
    .tolist()
)


def simulate_match(team_a, team_b):

    key = (team_a, team_b)

    if key not in goal_cache:
        goal_cache[key] = get_expected_goals(
            team_a,
            team_b
        )

    home_xg, away_xg = goal_cache[key]

    score_probs = []

    for h in range(6):
        for a in range(6):

            p = score_probability(
                h,
                a,
                home_xg,
                away_xg,
                rho=RHO
            )

            score_probs.append((h, a, p))

    total = sum(x[2] for x in score_probs)

    r = random.random() * total
    cumulative = 0

    for h, a, p in score_probs:

        cumulative += p

        if cumulative >= r:
            return h, a

    return 1, 1

def simulate_group(group_teams):

    table = defaultdict(
        lambda: {
            "pts": 0,
            "gd": 0,
            "gf": 0
        }
    )

    n = len(group_teams)

    for i in range(n):
        for j in range(i + 1, n):

            team1 = group_teams[i]
            team2 = group_teams[j]

            g1, g2 = simulate_match(team1, team2)

            table[team1]["gf"] += g1
            table[team2]["gf"] += g2

            table[team1]["gd"] += g1 - g2
            table[team2]["gd"] += g2 - g1

            if g1 > g2:
                table[team1]["pts"] += 3

            elif g2 > g1:
                table[team2]["pts"] += 3

            else:
                table[team1]["pts"] += 1
                table[team2]["pts"] += 1

    standings = sorted(
        group_teams,
        key=lambda t: (
            table[t]["pts"],
            table[t]["gd"],
            table[t]["gf"]
        ),
        reverse=True
    )

    return standings[:2]

def knockout_match(team_a, team_b):

    g1, g2 = simulate_match(team_a, team_b)

    if g1 > g2:
        return team_a

    if g2 > g1:
        return team_b

    return random.choice([team_a, team_b])

champions = defaultdict(int)

for sim in range(NUM_SIMULATIONS):

    if sim % 10 == 0:
        print(f"Simulation {sim}/{NUM_SIMULATIONS}")

    shuffled = teams.copy()
    random.shuffle(shuffled)

    groups = [
        shuffled[i:i + 4]
        for i in range(0, 32, 4)
    ]

    qualifiers = []

    for group in groups:

        top2 = simulate_group(group)

        qualifiers.extend(top2)


    random.shuffle(qualifiers)

    current_round = qualifiers

    while len(current_round) > 1:

        next_round = []

        for i in range(0, len(current_round), 2):

            winner = knockout_match(
                current_round[i],
                current_round[i + 1]
            )

            next_round.append(winner)

        current_round = next_round

    champion = current_round[0]

    champions[champion] += 1


print("\nWORLD CUP 2026 REALISTIC SIMULATION")
print("=" * 45)
print(f"\nCached matchups: {len(goal_cache)}")

for team, wins in sorted(
    champions.items(),
    key=lambda x: x[1],
    reverse=True
):

    print(
        f"{team:<20}"
        f"{wins / NUM_SIMULATIONS * 100:.2f}%"
    )