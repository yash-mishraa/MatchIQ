# MatchIQ Repository Audit Report (Milestone 0)

## 1. Repository Inventory

### Raw & Derived Datasets
| File | Rows | Columns | Date Span | Notes |
| --- | --- | --- | --- | --- |
| `results.csv` | 49,450 | 9 | 1872-11-30 to 2026-06-27 | Raw match dataset (`date, home_team, away_team, home_score, away_score, tournament, city, country, neutral`). Includes 72 unplayed WC 2026 fixtures (`NA` scores) from 2026-06-11 to 2026-06-27; 49,378 completed matches through 2026-06-08; 336 unique teams; 200 tournaments. |
| `processed_results.csv` | 49,378 | 10 | 1872-11-30 to 2026-06-08 | Drops `NA` scores, adds `result` (`0`=Home Win, `1`=Draw, `2`=Away Win). |
| `elo_results.csv` | 49,378 | 13 | 1872-11-30 to 2026-06-08 | Adds pre-match `home_elo`, `away_elo`, `elo_diff`. |
| `form_results.csv` | 49,378 | 16 | 1872-11-30 to 2026-06-08 | Adds last-5 `home_form`, `away_form`, `form_diff`. |
| `goals_results.csv` | 49,378 | 22 | 1872-11-30 to 2026-06-08 | Adds last-5 goal averages + `goal_attack_diff`, `goal_defense_diff`. |
| `h2h_results.csv` | 49,378 | 30 | 1872-11-30 to 2026-06-08 | Adds cumulative H2H counts, `home_elo_win_prob`, and leaked venue features. |
| `competition_results.csv` | 49,378 | 31 | 1872-11-30 to 2026-06-08 | Adds heuristic `competition_weight`. |
| `recency_results.csv` | 32,260 | 32 | 1990-01-01 to 2026-06-08 | Filtered `>= 1990-01-01`, adds `years_old`, `recency_weight`. Missing `competition_weight`. |
| `team_ratings.csv` | 336 | 9 | Snapshot | Final Elo & W/D/L/GF/GA summary from `update_rankings.py`. |
| `team_stats.csv` | 336 | 9 | Snapshot | All-time team averages + broken last-home/last-away Elo snapshot. |
| `weighted_results.csv` | Missing | — | — | Expected by `train_model_v2.py` & `train_score_model_v2.py`, not present on disk. |

### Model Artifacts
| Artifact | Class | Features | Status |
| --- | --- | --- | --- |
| `fifa_model.pkl` | `RandomForestClassifier` | 22 (incl. `competition_weight`) | Incompatible with `match_engine.py` and `predict_match*.py` (3-feature input). |
| `fifa_model_v2.pkl` | `RandomForestClassifier` | 21 (incl. `venue_diff` etc.) | Trained with leaked venue features; crashes `evaluate_favorites.py` (22 features). |
| `home_goals_model.pkl` / `away_goals_model.pkl` | `XGBRegressor` | 17 (no `home_elo_win_prob`, no venue features) | Usable by `match_engine.py` / `predict_match_final.py`, but lacks evaluation metrics and uses inconsistent `goal_*_diff` definitions. |
| `home_goals_model_v2.pkl` / `away_goals_model_v2.pkl` | `XGBRegressor` | 21 | Trained with leaked `home_advantage`, `away_advantage`, `venue_diff`. |
| `archive/fifa_model.pkl` | `RandomForestClassifier` | 17 | Legacy v1 RF classifier. |
| `archive/fifa_xgb_model.pkl` | `XGBClassifier` | 17 | Legacy v1 XGB classifier. |

### Scripts Classification
- **Feature Builders**: `main.py`, `elo_builder.py`, `form_builder.py`, `goals_builder.py`, `h2h_builder.py`, `elo_probability_builder.py`, `venue_features_builder.py`, `competition_builder.py`, `recency_weight_builder.py`, `combined_weight_builder.py`, `update_rankings.py`, `team_stats_builder.py`, `refresh_pipeline.py`.
- **Training & Evaluation**: `train_model_v2.py`, `train_score_model_v2.py`, `calibrate_rho.py`, `evaluate_predictions.py`, `evaluate_score_predictions.py`, `evaluate_favorites.py`, `feature_importance.py`.
- **Inference & Simulators**: `match_engine.py`, `dixon_coles.py`, `predict_match.py`, `predict_team_match.py`, `predict_match_final.py`, `save_test_predictions.py`, `test_engine.py`, `tournament_simulator.py`, `tournament_simulator_v2.py`.
- **Archived / Experimental**: `archive/train_model.py`, `archive/train_score_model.py`, `archive/train_xgb.py`, `archive/world_cup_*.py`.
- **Scratch / Unrelated**: `check_model_features.py`, `checker.py`, `generator.py`, `numbers.txt` (unrelated phone-number generator).

## 2. Critical Findings (Leakage, Schema Mismatches, Bugs)

1. **Severe Future Data Leakage (`venue_features_builder.py`)**: Reads all-time aggregate `team_stats.csv` (computed across 1872–2026) and writes `home_advantage`, `away_advantage`, `venue_diff` back into every historical row in `h2h_results.csv`, leaking future scoring/conceding rates into historical training splits.
2. **Training/Inference Definition Mismatch (`goals_builder.py` vs `match_engine.py`)**:
   - `goals_builder.py`: `goal_attack_diff = home_avg_goals_scored - away_avg_goals_conceded`; `goal_defense_diff = away_avg_goals_conceded - home_avg_goals_scored` (exact negative duplicate!).
   - `match_engine.py` / `predict_match_final.py`: `goal_attack_diff = home_avg_goals_scored - away_avg_goals_scored`; `goal_defense_diff = away_avg_goals_conceded - home_avg_goals_conceded`.
3. **Feature Count Mismatches**:
   - `predict_match.py` & `predict_team_match.py` pass 3 features to `fifa_model.pkl` (expects 22).
   - `evaluate_favorites.py` passes 22 features to `fifa_model_v2.pkl` (expects 21).
   - `evaluate_predictions.py` passes 18 features to `*_v2.pkl` (expects 21).
   - `match_engine.py` hardcodes `neutral=1` and all `h2h_* = 0` instead of computing real H2H history and accepting a `neutral` argument.
4. **Stale Elo & Form Snapshot (`team_stats_builder.py`)**: Picks `home_matches.iloc[-1]["home_elo"]` before checking `away_matches`, reading pre-match Elo from whichever home game was last rather than the team's true post-match Elo after its most recent match.
5. **Broken Pipeline Orchestration**: `refresh_pipeline.py` calls `"python"` (unavailable on macOS without a venv), omits `main.py`, `recency_weight_builder.py`, `combined_weight_builder.py`, and `team_stats_builder.py`. `recency_weight_builder.py` reads `h2h_results.csv` instead of `competition_results.csv`, causing `combined_weight_builder.py` to fail with `Missing column: competition_weight`.
6. **Data Quality Issues in `results.csv`**:
   - 72 unplayed scheduled WC 2026 rows (`home_score=NA, away_score=NA`).
   - Same-date duplicate: `2026-06-06 Gibraltar vs Cayman Islands (4-1)` appears twice (`Gibraltar` vs `Europa Point`).
   - Same-date conflicting entry: `1974-02-17 Tahiti vs New Caledonia` appears twice (`2-1` and `1-2`).
   - 336 teams include defunct historical nations (`Czechoslovakia`, `German DR`, `Yugoslavia`, `Saarland`, etc.) and non-FIFA/regional selections (`Abkhazia`, `Catalonia`, `Padania`, `Yorkshire`, etc.).
7. **Dixon-Coles Numerical Safety (`dixon_coles.py`)**: `tau()` can go negative for high `lambda_home * lambda_away` or extreme `rho`; no clamping or matrix normalization helper.
8. **Dataset Source & Licensing**: `results.csv` matches the schema and historical coverage (1872–2026) of Mart Jürisoo's public-domain *International football results from 1872 to 2026* dataset (CC0 1.0 Universal). No paid or proprietary data is present.

## 3. Target Architecture (`matchiq`)
- `matchiq/config.py`: Single authoritative feature schema, paths (`pathlib`), team alias normalization, and validation constants.
- `matchiq/data_pipeline.py`: Deterministic, leakage-free chronological data cleaning + time-aware feature engineering + up-to-date post-match team snapshots.
- `matchiq/dixon_coles.py`: Numerically stable, clamped, normalized Dixon-Coles scoreline grid + derived outcome, O/U, and BTTS probabilities.
- `matchiq/models.py`: Chronological & walk-forward evaluation for outcome classifiers (LogReg, RF, HGB, XGBoost) + goal regressors (XGBRegressor) + Dixon-Coles calibration and coherent outcome/scoreline blending.
- `matchiq/predictor.py`: Reusable, non-interactive `MatchPredictionEngine.predict_match(team_a, team_b, neutral=False)`.
- `matchiq/analytics.py`: Date-aware Team & Head-to-Head analytics engine.
- `app.py`: Dark-themed Streamlit MatchIQ dashboard.
- `notebooks/` (5 reproducible notebooks), `tests/` (pytest suite), and GitHub documentation.
