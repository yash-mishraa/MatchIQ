# MatchIQ Model Card

## 1. Model Overview
MatchIQ combines three validated statistical & machine-learning components for pre-match international football prediction:
1. **Outcome Classifier**: `HistGradientBoostingClassifier` with post-hoc Sigmoid calibration (`CalibratedClassifierCV`) trained on `1990-01-12` to `2021-12-31` (`n=27,728`) and calibrated on `2022-01-01` to `2023-12-16` (`n=2,034`).
2. **Expected Goals Regressors**: Separate `XGBRegressor` (`objective="count:poisson"`) models for home and away expected goals.
3. **Dixon-Coles Scoreline Model**: Numerically clamped, normalized 11×11 Poisson-Dixon-Coles matrix (`rho=0.0` selected on validation), coherently blended with the calibrated outcome classifier (`blend_alpha_dc=0.75`) and slice-aligned so exact scoreline probabilities sum strictly to the 3-way outcome probabilities.

## 2. Shared Feature Schema (`24` Features)
Defined once in `matchiq/config.py` (`FEATURE_COLUMNS`) and shared by training, evaluation, and inference:
- **Elo Strength & Momentum**: `home_elo`, `away_elo`, `elo_diff`, `abs_elo_diff`, `home_elo_win_prob`, `home_elo_trend`, `away_elo_trend`
- **Recent Form**: `home_form`, `away_form`, `form_diff` (last 5 matches, 3/1/0 pts)
- **Venue**: `neutral`, `home_advantage`, `away_advantage`, `venue_diff` (causal prior venue-specific goal differences when non-neutral; symmetric overall rates when neutral)
- **Goal Scoring & Conceding (Last 10 Matches)**: `home_avg_goals_scored`, `away_avg_goals_scored`, `home_avg_goals_conceded`, `away_avg_goals_conceded`, `goal_attack_diff`, `goal_defense_diff`
- **Head-to-Head History**: `h2h_home_wins`, `h2h_away_wins`, `h2h_draws`, `h2h_diff`

## 3. Untouched Chronological Holdout Evaluation (`2024-01-01` to `2026-11-17`, `n=3,212`)

### Calibrated Outcome Classifiers
| Model | Accuracy | Macro F1 | Draw Recall | Log Loss | Brier Score | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| `random_forest_baseline` | 0.6077 | 0.4494 | 0.0054 | 0.8783 | 0.5135 | 0.0295 |
| `logistic_regression` | 0.6087 | 0.4461 | 0.0014 | 0.8782 | 0.5146 | 0.0373 |
| `hist_gradient_boosting` | 0.6071 | 0.4462 | 0.0014 | 0.8733 | 0.5127 | 0.0211 |
| `xgboost_classifier` | 0.6040 | 0.4556 | 0.0190 | 0.8764 | 0.5126 | 0.0329 |
| **Final Ensemble (Argmax)** | **0.6071** | **0.4442** | **0.0000** | **0.8683** | **0.5098** | **0.0162** |
| **Final Ensemble (Draw-Tuned `mult=1.75`)** | **0.5816** | **0.5238** | **0.2836** | **0.8683** | **0.5098** | **0.0162** |

### Expected Goals vs. Historical Mean Baseline (`2024–2026`)
| Model | Home MAE | Home RMSE | Away MAE | Away RMSE |
| --- | --- | --- | --- | --- |
| Historical Mean Baseline | 1.2272 | 1.5624 | 0.9581 | 1.3194 |
| Squared-Error XGBRegressor | 1.0359 | 1.3508 | 0.8614 | 1.1453 |
| **Poisson XGBRegressor (Selected)** | **1.0372** | **1.3548** | **0.8618** | **1.1454** |

### Walk-Forward Expanding-Window CV (Logistic Regression Reference)
| Fold | Train N | Test N | Accuracy | Macro F1 | Log Loss | Brier Score |
| --- | --- | --- | --- | --- | --- | --- |
| 2018–2019 | 24,166 | 2,091 | 0.5925 | 0.4599 | 0.8713 | 0.5128 |
| 2020–2021 | 26,257 | 1,471 | 0.6193 | 0.4829 | 0.8404 | 0.4942 |
| 2022–2023 | 27,728 | 2,034 | 0.5939 | 0.4438 | 0.8898 | 0.5218 |
| 2024–2026 | 29,762 | 3,212 | 0.6074 | 0.4535 | 0.8673 | 0.5094 |

## 4. Limitations
- Does not incorporate squad lists, player injuries, suspensions, managerial changes, or tournament knockout context (extra time/penalties).
- Teams with `< 10` historical matches receive explicit low-history warnings and wider uncertainty.
- Predictions cover 90-minute regular-time outcomes in senior men's international matches.
