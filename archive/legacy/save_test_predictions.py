import subprocess
from datetime import datetime

test_matches = [
    ("Spain", "Germany"),
    ("Argentina", "Brazil"),
    ("France", "England")
]

output_file = "prediction_tests.txt"

with open(output_file, "w", encoding="utf-8") as f:

    f.write("=" * 60 + "\n")
    f.write(f"TEST RUN: {datetime.now()}\n")
    f.write("=" * 60 + "\n\n")

    for home, away in test_matches:

        print(f"Running: {home} vs {away}")

        process = subprocess.run(
            ["python", "predict_match_final.py"],
            input=f"{home}\n{away}\n",
            text=True,
            capture_output=True
        )

        f.write("\n")
        f.write("=" * 60 + "\n")
        f.write(f"{home} vs {away}\n")
        f.write("=" * 60 + "\n")
        f.write(process.stdout)
        f.write("\n")

print(f"\nSaved results to {output_file}")