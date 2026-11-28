"""Generate and structure the 5 MatchIQ Jupyter notebooks using nbformat."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"

SETUP_CODE = """from pathlib import Path
import sys

ROOT = Path.cwd() if (Path.cwd() / "matchiq").exists() else Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
"""


def _nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text)
        for kind, text in cells
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def build_nb01() -> nbf.NotebookNode:
    return _nb([
        ("md", "# 01 — Exploratory Data Analysis (MatchIQ)\n\nThis notebook audits the raw senior men's international football results dataset (`results.csv`), validates data quality, inspects missing/unplayed fixtures and duplicates, and visualizes historical goal and outcome distributions."),
        ("code", SETUP_CODE + """
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from matchiq.data_pipeline import clean_results, load_raw_results

sns.set_theme(style="darkgrid")
raw_df = load_raw_results()
print(f"Raw rows: {len(raw_df):,} | Columns: {list(raw_df.columns)}")
raw_df.head()"""),
        ("md", "## 1. Missing Values & Unplayed Fixtures\n\nNotice that scheduled future fixtures (e.g., FIFA World Cup 2026 group-stage rows) contain `NA` scores and must be excluded before modeling."),
        ("code", """missing_summary = raw_df.isna().sum()
print("Missing values per column:\\n", missing_summary)

clean_df, summary = clean_results(raw_df)
pd.Series(summary)"""),
        ("md", "## 2. Match Volume & Goals Over History (1872–2026)"),
        ("code", """clean_df["year"] = clean_df["date"].dt.year
clean_df["total_goals"] = clean_df["home_score"] + clean_df["away_score"]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
yearly_counts = clean_df.groupby("year").size()
axes[0].plot(yearly_counts.index, yearly_counts.values, color="#10b981", linewidth=1.8)
axes[0].set_title("Completed International Matches per Year")
axes[0].set_xlabel("Year")
axes[0].set_ylabel("Matches")

yearly_goals = clean_df.groupby("year")["total_goals"].mean()
axes[1].plot(yearly_goals.index, yearly_goals.values, color="#38bdf8", linewidth=1.8)
axes[1].axvline(1990, color="#f59e0b", linestyle="--", label="Modern Era Cutoff (1990)")
axes[1].set_title("Average Total Goals per Match by Year")
axes[1].set_xlabel("Year")
axes[1].set_ylabel("Goals / Match")
axes[1].legend()
plt.tight_layout()
plt.show()"""),
        ("md", "## 3. Outcome Distribution, Neutral Venues & Top Participating Teams"),
        ("code", """outcome_labels = {0: "Home Win", 1: "Draw", 2: "Away Win"}
modern_df = clean_df[clean_df["date"] >= "1990-01-01"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
modern_df["result"].map(outcome_labels).value_counts().plot(kind="bar", ax=axes[0], color=["#10b981", "#38bdf8", "#64748b"])
axes[0].set_title("Modern Era (1990+) Outcomes")
axes[0].tick_params(axis="x", rotation=0)

modern_df["home_score"].clip(upper=6).value_counts().sort_index().plot(kind="bar", ax=axes[1], color="#10b981")
axes[1].set_title("Home Goals Distribution (clipped at 6+)")

team_counts = pd.concat([clean_df["home_team"], clean_df["away_team"]]).value_counts().head(12)
team_counts.sort_values().plot(kind="barh", ax=axes[2], color="#38bdf8")
axes[2].set_title("Top 12 Most Active National Teams")
plt.tight_layout()
plt.show()"""),
    ])


def build_nb02() -> nbf.NotebookNode:
    return _nb([
        ("md", "# 02 — Time-Aware Feature Engineering (MatchIQ)\n\nThis notebook walks through MatchIQ's strictly causal feature engineering pipeline (`FEATURE_COLUMNS`), verifies zero future data leakage, inspects recency weighting, and analyzes feature correlations."),
        ("code", SETUP_CODE + """
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from matchiq.config import FEATURE_COLUMNS, FEATURES_DATA_PATH, MODERN_FOOTBALL_START
from matchiq.data_pipeline import compute_recency_weights, run_data_pipeline

if FEATURES_DATA_PATH.exists():
    features_df = pd.read_csv(FEATURES_DATA_PATH)
    features_df["date"] = pd.to_datetime(features_df["date"])
else:
    _, features_df, _, _ = run_data_pipeline(save=True)

print(f"Authoritative feature count: {len(FEATURE_COLUMNS)}")
print(FEATURE_COLUMNS)"""),
        ("md", "## 1. Causal Verification (Elo & Venue Features)\n\nUnlike the legacy `venue_features_builder.py` (which leaked post-2026 aggregate `team_stats.csv` back onto 1872 matches), MatchIQ updates Elo, form, goals, venue splits, and H2H **after** extracting pre-match features. Let's inspect an early match vs a modern match."),
        ("code", """sample_spain = features_df[(features_df["home_team"] == "Spain") | (features_df["away_team"] == "Spain")]
sample_spain[["date", "home_team", "away_team", "home_elo", "away_elo", "home_form", "home_advantage", "away_advantage"]].iloc[[0, 1, 2, -2, -1]]"""),
        ("md", "## 2. Leak-Free Recency Weighting\n\nRecency weights are computed strictly relative to the **training set maximum date** (`< 2022-01-01`), ensuring validation and test fixtures never influence sample weight scaling."),
        ("code", """modern_df = features_df[features_df["date"] >= MODERN_FOOTBALL_START].copy()
train_df = modern_df[modern_df["date"] < "2022-01-01"].copy()
weights = compute_recency_weights(train_df["date"], reference_date=train_df["date"].max())

fig, ax = plt.subplots(figsize=(9, 4))
ax.scatter(train_df["date"], weights, s=3, alpha=0.35, color="#10b981")
ax.set_title("Recency Sample Weights (Anchored to Training Cutoff 2021-12-31)")
ax.set_xlabel("Match Date")
ax.set_ylabel("Sample Weight")
plt.tight_layout()
plt.show()"""),
        ("md", "## 3. Feature Correlation Analysis"),
        ("code", """corr = modern_df[FEATURE_COLUMNS + ["home_score", "away_score", "result"]].corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Matrix — Authoritative MatchIQ Features & Targets")
plt.tight_layout()
plt.show()"""),
    ])


def build_nb03() -> nbf.NotebookNode:
    return _nb([
        ("md", "# 03 — Model Training & Selection (MatchIQ)\n\nThis notebook trains and benchmarks candidate outcome classifiers (Random Forest baseline, Logistic Regression, HistGradientBoosting, XGBoost) and expected-goals models (Poisson vs Squared-Error XGBRegressor) using strict chronological splits."),
        ("code", SETUP_CODE + """
import json
import pandas as pd

from matchiq.config import EVALUATION_REPORT_PATH
from matchiq.models import train_and_evaluate

if EVALUATION_REPORT_PATH.exists():
    report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
else:
    report = train_and_evaluate(save_artifacts=True)

print("Chronological Splits:", report["data_splits"])
print("Selected Classifier:", report["selected_classifier"])
print("Selected Goal Model:", report["selected_goal_model"])
print("Dixon-Coles rho:", report["dixon_coles"]["selected_rho"], "| Ensemble blend alpha:", report["dixon_coles"]["blend_alpha_dc"])"""),
        ("md", "## 1. Outcome Classifier Benchmark (Validation vs Untouched Test)"),
        ("code", """rows = []
for name, res in report["classifier_comparison"].items():
    vc = res["val_calibrated"]
    tc = res["test_calibrated"]
    rows.append({
        "model": name,
        "val_log_loss": vc["log_loss"],
        "val_macro_f1": vc["macro_f1"],
        "test_accuracy": tc["accuracy"],
        "test_macro_f1": tc["macro_f1"],
        "test_log_loss": tc["log_loss"],
        "test_brier": tc["brier_score"],
        "test_ece": tc["ece"],
    })
pd.DataFrame(rows).sort_values("test_log_loss")"""),
        ("md", "## 2. Expected Goals Regression Comparison vs Historical Mean Baseline"),
        ("code", """goal_rows = []
for name, res in report["goal_model_comparison"].items():
    goal_rows.append({
        "model": name,
        "home_mae": res["test_home"]["mae"],
        "home_rmse": res["test_home"]["rmse"],
        "away_mae": res["test_away"]["mae"],
        "away_rmse": res["test_away"]["rmse"],
    })
base = report["goal_historical_baseline"]
goal_rows.append({
    "model": "historical_mean_baseline",
    "home_mae": base["test_home"]["mae"],
    "home_rmse": base["test_home"]["rmse"],
    "away_mae": base["test_away"]["mae"],
    "away_rmse": base["test_away"]["rmse"],
})
pd.DataFrame(goal_rows)"""),
    ])


def build_nb04() -> nbf.NotebookNode:
    return _nb([
        ("md", "# 04 — Model Evaluation, Draw Analysis & Calibration (MatchIQ)\n\nEvaluates the validated MatchIQ ensemble on the untouched chronological holdout (`2024–2026`), walk-forward CV folds, confusion matrix, draw recall trade-offs, and goal residual diagnostics."),
        ("code", SETUP_CODE + """
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matchiq.config import EVALUATION_REPORT_PATH, FEATURE_COLUMNS, FEATURES_DATA_PATH
from matchiq.models import AWAY_GOALS_MODEL_PATH, HOME_GOALS_MODEL_PATH, TEST_START

report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
print("Final Ensemble Holdout Metrics:")
{k: v for k, v in report["final_ensemble_test"].items() if k not in ("confusion_matrix", "classification_report")}"""),
        ("md", "## 1. Confusion Matrix & Draw Prediction Trade-off\n\nBecause draws occur ~23–25% of the time and rarely exceed 33% raw probability under balanced conditions, naive argmax achieves near-zero draw recall. Tuning a draw decision multiplier on the validation set (`2022–2023`) recovers meaningful draw detection while keeping probability estimates calibrated."),
        ("code", """fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
cm = np.array(report["final_ensemble_test"]["confusion_matrix"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=["Home", "Draw", "Away"], yticklabels=["Home", "Draw", "Away"], ax=axes[0])
axes[0].set_title("Holdout Confusion Matrix (2024–2026)")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

dt = pd.DataFrame(report["draw_threshold_analysis"])
axes[1].plot(dt["draw_multiplier"], dt["accuracy"], marker="o", label="Accuracy", color="#38bdf8")
axes[1].plot(dt["draw_multiplier"], dt["macro_f1"], marker="o", label="Macro F1", color="#10b981")
axes[1].plot(dt["draw_multiplier"], dt["draw_recall"], marker="o", label="Draw Recall", color="#f59e0b")
axes[1].set_title("Draw Decision Multiplier Trade-off (Test)")
axes[1].set_xlabel("Draw Multiplier")
axes[1].legend()
plt.tight_layout()
plt.show()"""),
        ("md", "## 2. Walk-Forward Expanding-Window CV & Goal Residuals"),
        ("code", """display_wf = pd.DataFrame(report["walk_forward_cv"])
print(display_wf.to_string(index=False))

df = pd.read_csv(FEATURES_DATA_PATH)
df["date"] = pd.to_datetime(df["date"])
test_df = df[df["date"] >= TEST_START].copy()
hm = joblib.load(HOME_GOALS_MODEL_PATH)
am = joblib.load(AWAY_GOALS_MODEL_PATH)
pred_h = np.clip(hm.predict(test_df[FEATURE_COLUMNS]), 0.05, 10.0)
pred_a = np.clip(am.predict(test_df[FEATURE_COLUMNS]), 0.05, 10.0)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(test_df["home_score"] - pred_h, bins=25, color="#10b981", alpha=0.8)
axes[0].set_title("Home Goals Residuals (Actual - Predicted)")
axes[1].hist(test_df["away_score"] - pred_a, bins=25, color="#38bdf8", alpha=0.8)
axes[1].set_title("Away Goals Residuals (Actual - Predicted)")
plt.tight_layout()
plt.show()"""),
    ])


def build_nb05() -> nbf.NotebookNode:
    return _nb([
        ("md", "# 05 — Match Prediction Analysis & Interpretation (MatchIQ)\n\nDemonstrates end-to-end MatchIQ inference across marquee international fixtures, visualizes Dixon-Coles scoreline distributions, checks neutral-venue symmetry, and inspects feature importances."),
        ("code", SETUP_CODE + """
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matchiq.analytics import TeamAnalyticsEngine
from matchiq.config import FEATURE_COLUMNS
from matchiq.models import HOME_GOALS_MODEL_PATH
from matchiq.predictor import MatchPredictionEngine

engine = MatchPredictionEngine()
analytics = TeamAnalyticsEngine(clean_matches_df=engine.clean_matches_df, snapshots_df=engine.snapshots_df)

fixtures = [
    ("Spain", "Germany", False),
    ("Spain", "Germany", True),
    ("Argentina", "Brazil", True),
    ("France", "England", True),
]
rows = []
for a, b, neu in fixtures:
    res = engine.predict_match(a, b, neutral=neu)
    rows.append({
        "match": f"{a} vs {b}",
        "neutral": neu,
        "p_team_a": round(res["probabilities"]["team_a_win"], 3),
        "p_draw": round(res["probabilities"]["draw"], 3),
        "p_team_b": round(res["probabilities"]["team_b_win"], 3),
        "xg_a": res["expected_goals"]["team_a"],
        "xg_b": res["expected_goals"]["team_b"],
        "top_score": res["most_likely_scoreline"]["scoreline"],
        "outcome": res["predicted_outcome"],
    })
pd.DataFrame(rows)"""),
        ("md", "## 1. Scoreline Heatmap & Team Comparison (Spain vs Germany, Neutral)"),
        ("code", """pred = engine.predict_match("Spain", "Germany", neutral=True)
mat = np.array(pred["scoreline_matrix"])[:6, :6] * 100

fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(mat, annot=True, fmt=".1f", cmap="YlGn", ax=ax)
ax.set_title("Spain vs Germany (Neutral) — Scoreline Probabilities (%)")
ax.set_xlabel("Germany Goals")
ax.set_ylabel("Spain Goals")
plt.tight_layout()
plt.show()

analytics.get_head_to_head("Spain", "Germany", limit=5)["recent_meetings"]"""),
        ("md", "## 2. Expected Goals Feature Importances"),
        ("code", """home_model = joblib.load(HOME_GOALS_MODEL_PATH)
imp = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": home_model.feature_importances_}).sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(imp["feature"], imp["importance"], color="#10b981")
ax.set_title("Home Expected Goals (Poisson XGBRegressor) Feature Importance")
plt.tight_layout()
plt.show()"""),
    ])


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "01_exploratory_data_analysis.ipynb": build_nb01,
        "02_feature_engineering.ipynb": build_nb02,
        "03_model_training.ipynb": build_nb03,
        "04_model_evaluation.ipynb": build_nb04,
        "05_prediction_analysis.ipynb": build_nb05,
    }
    for filename, fn in builders.items():
        path = NOTEBOOKS_DIR / filename
        nbf.write(fn(), path)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
