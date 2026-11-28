import pandas as pd
import random
from collections import defaultdict

from match_engine import get_expected_goals
from dixon_coles import score_probability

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


pot1 = teams[0:8]
pot2 = teams[8:16]
pot3 = teams[16:24]
pot4 = teams[24:32]

goal_cache = {}

def simulate_match(team_a, team_b):

    key = tuple(sorted([team_a, team_b]))

    if key not in goal_cache:

        home_xg, away_xg = get_expected_goals(
            team_a,
            team_b
        )

        probs = []

        for h in range(8):
            for a in range(8):

                p = score_probability(
                    h,
                    a,
                    home_xg,
                    away_xg,
                    rho=RHO
                )

                probs.append((h, a, p))

        goal_cache[key] = probs

    probs = goal_cache[key]

    total = sum(x[2] for x in probs)

    r = random.random() * total

    cumulative = 0

    for h, a, p in probs:

        cumulative += p

        if cumulative >= r:
            return h, a

    return 1, 1


def simulate_group(group):

    table = defaultdict(
        lambda: {
            "pts": 0,
            "gd": 0,
            "gf": 0
        }
    )

    for i in range(len(group)):
        for j in range(i + 1, len(group)):

            t1 = group[i]
            t2 = group[j]

            g1, g2 = simulate_match(t1, t2)

            table[t1]["gf"] += g1
            table[t2]["gf"] += g2

            table[t1]["gd"] += g1 - g2
            table[t2]["gd"] += g2 - g1

            if g1 > g2:
                table[t1]["pts"] += 3

            elif g2 > g1:
                table[t2]["pts"] += 3

            else:
                table[t1]["pts"] += 1
                table[t2]["pts"] += 1

    standings = sorted(
        group,
        key=lambda t: (
            table[t]["pts"],
            table[t]["gd"],
            table[t]["gf"]
        ),
        reverse=True
    )

    return standings


def knockout_match(team_a, team_b):

    g1, g2 = simulate_match(team_a, team_b)

    if g1 > g2:
        return team_a

    if g2 > g1:
        return team_b

    return random.choice([team_a, team_b])



def create_groups():

    p1 = pot1.copy()
    p2 = pot2.copy()
    p3 = pot3.copy()
    p4 = pot4.copy()

    random.shuffle(p1)
    random.shuffle(p2)
    random.shuffle(p3)
    random.shuffle(p4)

    groups = []

    for i in range(8):

        groups.append([
            p1[i],
            p2[i],
            p3[i],
            p4[i]
        ])

    return groups


champions = defaultdict(int)

for sim in range(NUM_SIMULATIONS):

    if sim % 500 == 0:
        print(f"Simulation {sim}/{NUM_SIMULATIONS}")

    groups = create_groups()

    group_winners = []
    group_runners_up = []

    for group in groups:

        standings = simulate_group(group)

        group_winners.append(standings[0])
        group_runners_up.append(standings[1])


    round16 = []

    for i in range(8):

        round16.append(group_winners[i])
        round16.append(group_runners_up[(i + 1) % 8])

    current = round16

    while len(current) > 1:

        nxt = []

        for i in range(0, len(current), 2):

            winner = knockout_match(
                current[i],
                current[i + 1]
            )

            nxt.append(winner)

        current = nxt

    champions[current[0]] += 1



print("\nWORLD CUP 2026 SEEDED SIMULATION")
print("=" * 45)

print(f"\nCached matchups: {len(goal_cache)}\n")

for team, wins in sorted(
    champions.items(),
    key=lambda x: x[1],
    reverse=True
):

    print(
        f"{team:<20}"
        f"{wins / NUM_SIMULATIONS * 100:.2f}%"
    )