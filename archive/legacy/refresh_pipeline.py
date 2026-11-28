import subprocess

steps = [
    "elo_builder.py",
    "form_builder.py",
    "goals_builder.py",
    "h2h_builder.py",
    "elo_probability_builder.py",
    "venue_features_builder.py",
    "competition_builder.py",
    "train_model_v2.py",
    "train_score_model_v2.py",
    "update_rankings.py"
]

for step in steps:

    print("\n" + "=" * 60)
    print(f"RUNNING: {step}")
    print("=" * 60)

    result = subprocess.run(
        ["python", step]
    )

    if result.returncode != 0:
        print(f"\nFAILED: {step}")
        break

print("\nPipeline Complete")