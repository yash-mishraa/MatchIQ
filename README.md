# MatchIQ — International Football Analytics & Match Prediction Platform

MatchIQ is an end-to-end machine learning and sports analytics platform for **senior men's international football**. Select any two national teams in the dataset (337 teams, 50,092 completed matches from 1872 to November 2026) to generate calibrated 3-way match outcome probabilities, expected goals, exact Dixon-Coles scoreline distributions, team strength comparisons, head-to-head breakdowns, and historical performance analytics.

## Features
- **Pre-Match Prediction Engine**: Calibrated 3-way outcome probabilities (`Home Win`, `Draw`, `Away Win`), expected goals (`xG`), most likely scoreline, top 5 scoreline rankings, Over/Under & BTTS probabilities, confidence levels, and plain-English driver explanations.
- **Neutral & Home/Away Venue Modeling**: Toggle neutral venue mode cleanly; enforces mathematical order symmetry on neutral pitches.
- **Verified Team Registry**: Default match selector prioritizes the **211 verified FIFA Member Associations** (minimum 52 matches each), while an optional toggle exposes all **337 dataset teams** (including 9 defunct historical national teams and 117 non-FIFA/regional selections) with clear status and low-history warnings (`< 10` matches).
- **Automated Dataset Sync**: `scripts/update_data.py` + `.github/workflows/update-data.yml` automatically pull the latest verified international match results, rebuild features, retrain/validate models, and run tests on a weekly schedule.
- **Strictly Causal Data Pipeline**: Zero future-data leakage; every historical feature (Elo, form, rolling goals, venue splits, H2H) uses strictly prior matches.
- **Date-Aware Team & H2H Analytics**: Full Elo rating trajectories, recent form, home/away/neutral splits, yearly trends, and recent head-to-head results.
- **Interactive Dark-Theme Dashboard**: Streamlit + Plotly analytics application with responsive tabs and cached inference.
- **Reproducible DS/ML Notebooks & Test Suite**: 5 executable Jupyter notebooks and a pytest suite covering data, models, Dixon-Coles math, analytics, and Streamlit startup.

## Architecture
```mermaid
flowchart LR
    RAW["data/raw/results.csv<br/>(50,093 raw rows)"] --> PIPE["matchiq/data_pipeline.py<br/>Clean, Dedup, Causal Features"]
    PIPE --> PROC["data/processed/<br/>matches_features.csv & team_snapshots.csv"]
    PROC --> TRAIN["matchiq/models.py<br/>Chronological Train/Val/Test + Calibration"]
    TRAIN --> ART["models/<br/>HGB + Poisson XGB + Metadata"]
    PROC --> ENG["matchiq/predictor.py & analytics.py<br/>predict_match(a, b, neutral)"]
    ART --> ENG
    DC["matchiq/dixon_coles.py<br/>Normalized Scoreline Grid"] --> ENG
    ENG --> UI["app.py (Streamlit + Plotly)"]
```

## Screenshots
Launch the dashboard locally with `streamlit run app.py` to view:
- **Match Prediction**: 3-way probability bar, KPI cards, top-5 scorelines, and 0–5 joint scoreline heatmap.
- **Team Comparison**: Elo ratings, recent form, goals scored/conceded, and Home/Away/Neutral win rates.
- **Head-to-Head & Performance Analytics**: Historical meeting outcomes, Elo rating trajectories (1990–2026), and yearly win-rate trends.

*(Static screenshots are omitted in git; run `streamlit run app.py` locally to explore the live UI.)*

## Tech Stack
- **Core Python & Data**: Python 3.11+, `pandas`, `numpy`, `scipy`, `joblib`
- **Machine Learning**: `scikit-learn` (`HistGradientBoostingClassifier`, `CalibratedClassifierCV`, `RandomForestClassifier`, `LogisticRegression`), `xgboost` (`XGBRegressor`, `XGBClassifier`), custom Dixon-Coles scoreline model
- **Frontend & Visualization**: `streamlit`, `plotly`, `matplotlib`, `seaborn`
- **Testing & Notebooks**: `pytest`, `jupyter`, `nbformat`, `nbconvert`

## Dataset Sources & Licensing
- **Dataset**: Senior men's international football match results (`1872-11-30` to `2026-11-17`, 50,092 completed matches across 337 teams and 227 tournaments, including all 104 World Cup 2026 matches and November 2026 international windows).
- **Provenance**: Synced from Mart Jürisoo's canonical *International football results from 1872 to 2026* repository (`martj42/international_results`, matching the Kaggle dataset `martj42/international-football-results-from-1872-to-2017`, `CC0 1.0 Universal`).
- See [DATA.md](docs/DATA.md) for full cleaning logs, schema, and explicitly unavailable match-level metrics (possession, shots, cards, corners are not present in the dataset).

## Installation

### macOS (Apple Silicon M-Series / Intel, Python 3.11 — Primary)
```bash
git clone https://github.com/yash-mishraa/MatchIQ.git
cd MatchIQ
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows 11 (PowerShell, Python 3.11 — Secondary)
```powershell
git clone https://github.com/yash-mishraa/MatchIQ.git
cd MatchIQ
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Streamlit Application
```bash
streamlit run app.py
```

## Updating Dataset & Auto-Refresh
To pull the latest international match results, rebuild processed features, and retrain/validate models locally:
```bash
python scripts/update_data.py --source github
# Optional if Kaggle CLI (~/.kaggle/kaggle.json) is configured:
# python scripts/update_data.py --source kaggle
```
GitHub Actions (`.github/workflows/update-data.yml`) also runs this pipeline automatically every Monday at `06:00 UTC` and supports manual `workflow_dispatch`.

## Rebuilding Data & Training Models (Offline / Local Data)
```bash
python scripts/run_pipeline.py
```

## Running Automated Tests
```bash
pytest -v
```

## Jupyter Notebooks
All 5 notebooks under `notebooks/` use the same `matchiq` pipeline and feature schema:
1. [01_exploratory_data_analysis.ipynb](notebooks/01_exploratory_data_analysis.ipynb) — Dataset audit, unplayed/duplicate cleanup, match & goal trends.
2. [02_feature_engineering.ipynb](notebooks/02_feature_engineering.ipynb) — Causal Elo, form, rolling goals, venue splits, H2H, leak-free recency weights, and correlations.
3. [03_model_training.ipynb](notebooks/03_model_training.ipynb) — Chronological training and comparison of outcome classifiers and expected-goals models.
4. [04_model_evaluation.ipynb](notebooks/04_model_evaluation.ipynb) — Holdout confusion matrix, draw-multiplier analysis, walk-forward CV, and goal residuals.
5. [05_prediction_analysis.ipynb](notebooks/05_prediction_analysis.ipynb) — Matchup case studies, scoreline heatmaps, H2H, and feature importances.

## Evaluation Metrics (Untouched Holdout: `2024-01-01` to `2026-11-17`, `n=3,212`)
| Metric | Value | Notes |
| --- | --- | --- |
| Ensemble Log Loss | `0.8683` | Outperforms every standalone classifier (`0.8733–0.8783`) |
| Ensemble Brier Score | `0.5098` | Multiclass calibrated probability score |
| Expected Calibration Error (ECE) | `0.0162` | 1.62% top-label calibration error |
| Accuracy / Macro F1 (Argmax) | `60.71% / 0.4442` | High accuracy, `0.0%` draw recall under raw argmax |
| Accuracy / Macro F1 / Draw Recall (Draw-Tuned `mult=1.75`) | `58.16% / 0.5238 / 28.36%` | Validation-tuned decision boundary for balanced draw prediction |
| Home Goals MAE / RMSE | `1.0372 / 1.3548` | Beats historical mean baseline (`1.2272 / 1.5624`) |
| Away Goals MAE / RMSE | `0.8618 / 1.1454` | Beats historical mean baseline (`0.9581 / 1.3194`) |

See [MODEL_CARD.md](docs/MODEL_CARD.md) and [REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md) for detailed benchmarks and audit findings.

## Prediction Methodology
1. **Shared Causal Feature Schema**: Both training and `MatchPredictionEngine.predict_match()` invoke `compute_features_from_states()` over the exact 24 `FEATURE_COLUMNS` in `matchiq/config.py`.
2. **Outcome + Expected Goals**: Calibrated `HistGradientBoostingClassifier` predicts 3-way probabilities; Poisson `XGBRegressor` models predict expected goals $(\lambda_{\text{home}}, \lambda_{\text{away}})$.
3. **Coherent Dixon-Coles Alignment**: A normalized 11×11 Dixon-Coles scoreline matrix is blended with the classifier probabilities ($\alpha = 0.75$ tuned on `2022–2023` validation) and slice-aligned so scoreline probabilities sum strictly to the final 3-way probabilities.

## Known Limitations
- No live fixture feeds, live scores, or paid API integrations; predictions cover historical/user-selected matchups only and do not represent guaranteed match outcomes.
- Covers senior men's international matches only; does not support club, women's, or youth football.
- No player-level features (injuries, suspensions, lineups, tactical formations) or live odds/weather feeds.
- Predicts regular-time (90-minute) outcomes; knockout extra-time/penalties are not modeled.
- Newly formed or non-FIFA/regional teams with `< 10` historical matches have higher prediction uncertainty.

## Future Improvements
- Margin-of-victory and tournament-importance adjustments in Elo updates.
- FIFA confederation / tournament tier indicators validated against chronological holdouts.
- Automated scheduled data refresh from verified public international results feeds.

## License
Code is released under the [MIT License](LICENSE). See [DATA.md](docs/DATA.md) for dataset provenance and CC0 terms.
