from match_engine import get_expected_goals

home_xg, away_xg = get_expected_goals(
    "Spain",
    "Germany"
)

print(home_xg)
print(away_xg)