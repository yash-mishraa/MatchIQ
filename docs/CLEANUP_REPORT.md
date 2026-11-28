# MatchIQ Repository Cleanup Report

> **Safety policy**: No existing files were deleted automatically during Milestone 8. Legacy scripts, intermediate CSVs, and original `.pkl` binaries remain accessible for historical reference.

## 1. Files to Retain (Core Production & Portfolio)
| Path | Reason |
| --- | --- |
| `matchiq/` | Production Python package (`config.py`, `data_pipeline.py`, `dixon_coles.py`, `models.py`, `predictor.py`, `analytics.py`, `team_registry.py`). |
| `app.py`, `.streamlit/config.toml` | MatchIQ dark-themed Streamlit web application and theme config. |
| `scripts/` | Reproducible CLI entry points (`run_pipeline.py`, `update_data.py`, `generate_notebooks.py`). |
| `.github/workflows/update-data.yml` | Weekly scheduled GitHub Actions workflow to sync new match results and retrain models. |
| `data/raw/results.csv`, `results.csv` | Raw senior men's international dataset (preserved untouched). |
| `data/processed/` | Cleaned match log, causal feature matrix, team snapshots, and manifest. |
| `models/` | Validated MatchIQ `.joblib` artifacts, `model_metadata.json`, and `evaluation_report.json`. |
| `notebooks/` | 5 executed, reproducible Jupyter notebooks (`01` through `05`). |
| `tests/` | Automated `pytest` suite covering pipeline, Dixon-Coles, registry, predictor, analytics, and Streamlit app. |
| `docs/`, `README.md`, `requirements.txt`, `pyproject.toml`, `LICENSE`, `.gitignore` | Documentation, dependency specification, licensing, and GitHub hygiene. |
| `match_engine.py`, `dixon_coles.py` | Kept as backward-compatible shims for legacy scripts (`test_engine.py`, `archive/`). |

## 2. Files Moved to Archive (`archive/legacy/` & `archive/`)
These legacy prototype scripts were moved into `archive/legacy/` to keep the repository root focused on MatchIQ while preserving all historical FIFA / World Cup work:
- Legacy feature builders (`archive/legacy/`): `main.py`, `elo_builder.py`, `form_builder.py`, `goals_builder.py`, `h2h_builder.py`, `elo_probability_builder.py`, `venue_features_builder.py`, `competition_builder.py`, `recency_weight_builder.py`, `combined_weight_builder.py`, `refresh_pipeline.py`, `team_stats_builder.py`, `update_rankings.py`
- Legacy training & evaluation scripts (`archive/legacy/`): `train_model_v2.py`, `train_score_model_v2.py`, `calibrate_rho.py`, `evaluate_favorites.py`, `evaluate_predictions.py`, `evaluate_score_predictions.py`, `feature_importance.py`
- Legacy CLI predictors & tournament simulators (`archive/legacy/`): `predict_match.py`, `predict_team_match.py`, `predict_match_final.py`, `save_test_predictions.py`, `test_engine.py`, `tournament_simulator.py`, `tournament_simulator_v2.py`
- Already archived in `archive/`: `train_model.py`, `train_score_model.py`, `train_xgb.py`, `world_cup_baseline*.py`, `world_cup_realistic.py`, `world_cup_seeded_experiment.py`, `fifa_model.pkl`, `fifa_xgb_model.pkl`, `h2h_results.csv`

## 3. Files Excluded via `.gitignore` (Scratch / Debug / Redundant Intermediate Artifacts)
Preserved locally without deletion, and excluded from git via `.gitignore`:
- **Unrelated scratch files**: `generator.py`, `numbers.txt` (phone-number generator unrelated to MatchIQ; `numbers.txt` is already excluded via `.gitignore`).
- **One-off debug snippets**: `check_model_features.py`, `checker.py`, `prediction_tests.txt`.
- **Redundant intermediate CSVs** (superseded by `data/processed/`): `processed_results.csv`, `elo_results.csv`, `form_results.csv`, `goals_results.csv`, `h2h_results.csv`, `competition_results.csv`, `recency_results.csv`, `team_ratings.csv`, `team_stats.csv`.
- **Oversized legacy `.pkl` binaries** (superseded by `models/*.joblib` ~2.2 MB total; `*.pkl` is excluded via `.gitignore`): `fifa_model.pkl` (118.5 MB), `fifa_model_v2.pkl` (97.5 MB), `home_goals_model.pkl`, `away_goals_model.pkl`, `home_goals_model_v2.pkl`, `away_goals_model_v2.pkl`.
