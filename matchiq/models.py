"""Model training, chronological/walk-forward validation, and calibration for MatchIQ."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from matchiq.config import (
    EVALUATION_REPORT_PATH,
    FEATURE_COLUMNS,
    FEATURES_DATA_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    MODERN_FOOTBALL_START,
    OUTCOME_MAP,
)
from matchiq.data_pipeline import compute_recency_weights
from matchiq.dixon_coles import compute_scoreline_matrix, summarize_scoreline_matrix

logger = logging.getLogger(__name__)

OUTCOME_MODEL_PATH = MODELS_DIR / "outcome_model.joblib"
HOME_GOALS_MODEL_PATH = MODELS_DIR / "home_goals_model.joblib"
AWAY_GOALS_MODEL_PATH = MODELS_DIR / "away_goals_model.joblib"

VAL_START = "2022-01-01"
TEST_START = "2024-01-01"


def multiclass_brier_score(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Compute multiclass Brier score (mean squared error of probability vectors)."""
    n_classes = y_proba.shape[1]
    one_hot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    confidences = np.max(y_proba, axis=1)
    predictions = np.argmax(y_proba, axis=1)
    accuracies = (predictions == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def evaluate_classifier(y_true: np.ndarray, y_proba: np.ndarray, y_pred: np.ndarray | None = None) -> dict[str, Any]:
    """Compute comprehensive outcome classification and probability calibration metrics."""
    preds = y_pred if y_pred is not None else np.argmax(y_proba, axis=1)
    f1_per_class = f1_score(y_true, preds, labels=[0, 1, 2], average=None, zero_division=0)
    recall_per_class = recall_score(y_true, preds, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_precision": round(float(precision_score(y_true, preds, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, preds, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "per_class_f1": {
            "home_win": round(float(f1_per_class[0]), 4),
            "draw": round(float(f1_per_class[1]), 4),
            "away_win": round(float(f1_per_class[2]), 4),
        },
        "draw_recall": round(float(recall_per_class[1]), 4),
        "log_loss": round(float(log_loss(y_true, y_proba, labels=[0, 1, 2])), 4),
        "brier_score": round(multiclass_brier_score(y_true, y_proba), 4),
        "ece": round(expected_calibration_error(y_true, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_true, preds, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y_true, preds, labels=[0, 1, 2], target_names=[OUTCOME_MAP[i] for i in (0, 1, 2)], zero_division=0, output_dict=True
        ),
    }


def evaluate_regressor(y_true: np.ndarray, y_pred: np.ndarray, dates: pd.Series | None = None) -> dict[str, Any]:
    """Evaluate expected-goals predictions against actual goals."""
    residuals = y_true - y_pred
    result: dict[str, Any] = {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mean_actual": round(float(np.mean(y_true)), 4),
        "mean_predicted": round(float(np.mean(y_pred)), 4),
        "residual_mean": round(float(np.mean(residuals)), 4),
        "residual_std": round(float(np.std(residuals)), 4),
    }
    if dates is not None:
        years = pd.to_datetime(dates).dt.year
        by_year: dict[str, dict[str, float]] = {}
        for yr in sorted(years.unique()):
            mask = (years == yr).to_numpy()
            if mask.sum() >= 20:
                by_year[str(int(yr))] = {
                    "n": int(mask.sum()),
                    "mae": round(float(mean_absolute_error(y_true[mask], y_pred[mask])), 4),
                    "rmse": round(float(root_mean_squared_error(y_true[mask], y_pred[mask])), 4),
                }
        result["by_year"] = by_year
    return result


def _candidate_classifiers() -> dict[str, Any]:
    return {
        "random_forest_baseline": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, max_depth=5, learning_rate=0.05, min_samples_leaf=30, random_state=42
        ),
        "xgboost_classifier": XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        ),
    }


def _fit_with_weights(model: Any, X: pd.DataFrame, y: np.ndarray, weights: np.ndarray) -> Any:
    if isinstance(model, Pipeline):
        model.fit(X, y, clf__sample_weight=weights)
    else:
        model.fit(X, y, sample_weight=weights)
    return model


def _dixon_coles_outcome_probs(home_xg: np.ndarray, away_xg: np.ndarray, rho: float) -> np.ndarray:
    probs = np.zeros((len(home_xg), 3), dtype=float)
    for i, (lh, la) in enumerate(zip(home_xg, away_xg)):
        mat = compute_scoreline_matrix(lh, la, rho=rho)
        dist = summarize_scoreline_matrix(mat, top_n=1)
        probs[i] = [dist.home_win_prob, dist.draw_prob, dist.away_win_prob]
    return probs


def run_walk_forward_cv(df_modern: pd.DataFrame) -> list[dict[str, Any]]:
    """Run expanding-window chronological cross-validation across recent multi-year folds."""
    folds = [
        ("2018-01-01", "2020-01-01"),
        ("2020-01-01", "2022-01-01"),
        ("2022-01-01", "2024-01-01"),
        ("2024-01-01", "2027-01-01"),
    ]
    results = []
    for start, end in folds:
        tr = df_modern[df_modern["date"] < start]
        te = df_modern[(df_modern["date"] >= start) & (df_modern["date"] < end)]
        if len(tr) < 500 or len(te) < 100:
            continue
        w = compute_recency_weights(tr["date"], reference_date=tr["date"].max())
        clf = LogisticRegression(max_iter=1000, random_state=42)
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(tr[FEATURE_COLUMNS], tr["result"].to_numpy(), clf__sample_weight=w)
        proba = pipe.predict_proba(te[FEATURE_COLUMNS])
        metrics = evaluate_classifier(te["result"].to_numpy(), proba)
        results.append(
            {
                "fold": f"{start[:4]}-{int(end[:4])-1}",
                "train_n": int(len(tr)),
                "test_n": int(len(te)),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
            }
        )
    return results


def train_and_evaluate(
    features_path: Path = FEATURES_DATA_PATH,
    save_artifacts: bool = True,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train, calibrate, and validate all MatchIQ models using strict chronological splits."""
    df = pd.read_csv(features_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "home_team", "away_team"], kind="mergesort").reset_index(drop=True)

    df_modern = df[df["date"] >= MODERN_FOOTBALL_START].copy().reset_index(drop=True)
    train_df = df_modern[df_modern["date"] < VAL_START].copy()
    val_df = df_modern[(df_modern["date"] >= VAL_START) & (df_modern["date"] < TEST_START)].copy()
    test_df = df_modern[df_modern["date"] >= TEST_START].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Chronological splits produced an empty partition.")

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["result"].to_numpy()
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["result"].to_numpy()
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["result"].to_numpy()

    train_weights = compute_recency_weights(train_df["date"], reference_date=train_df["date"].max())
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    train_val_weights = compute_recency_weights(train_val_df["date"], reference_date=train_val_df["date"].max())

    # 1. Compare Outcome Classifiers (fit on Train, calibrate/select on Val, evaluate on untouched Test)
    classifier_reports: dict[str, Any] = {}
    trained_candidates: dict[str, Any] = {}
    for name, raw_model in _candidate_classifiers().items():
        _fit_with_weights(raw_model, X_train, y_train, train_weights)
        val_proba_raw = raw_model.predict_proba(X_val)
        cal_model = CalibratedClassifierCV(FrozenEstimator(raw_model), method="sigmoid")
        cal_model.fit(X_val, y_val)
        val_proba_cal = cal_model.predict_proba(X_val)

        test_proba_raw = raw_model.predict_proba(X_test)
        test_proba_cal = cal_model.predict_proba(X_test)
        classifier_reports[name] = {
            "val_raw": evaluate_classifier(y_val, val_proba_raw),
            "val_calibrated": evaluate_classifier(y_val, val_proba_cal),
            "test_raw": evaluate_classifier(y_test, test_proba_raw),
            "test_calibrated": evaluate_classifier(y_test, test_proba_cal),
        }
        trained_candidates[name] = (raw_model, cal_model)

    # Select best classifier by validation calibrated log_loss (tie-breaking on macro_f1)
    best_clf_name = min(
        classifier_reports.keys(),
        key=lambda k: (
            classifier_reports[k]["val_calibrated"]["log_loss"],
            -classifier_reports[k]["val_calibrated"]["macro_f1"],
        ),
    )

    _, best_cal_model = trained_candidates[best_clf_name]
    val_probs_cal = best_cal_model.predict_proba(X_val)
    test_probs_cal = best_cal_model.predict_proba(X_test)

    # 2. Expected Goals Regressors (compare count:poisson vs reg:squarederror vs baseline on Val/Test)
    y_home_train = train_df["home_score"].to_numpy()
    y_away_train = train_df["away_score"].to_numpy()
    y_home_val = val_df["home_score"].to_numpy()
    y_away_val = val_df["away_score"].to_numpy()
    y_home_test = test_df["home_score"].to_numpy()
    y_away_test = test_df["away_score"].to_numpy()

    goal_candidates: dict[str, Any] = {}
    goal_models: dict[str, tuple[XGBRegressor, XGBRegressor]] = {}
    for obj_name, obj in (("poisson_xgb", "count:poisson"), ("squared_xgb", "reg:squarederror")):
        hm = XGBRegressor(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            objective=obj,
            random_state=42,
            n_jobs=-1,
        )
        am = XGBRegressor(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            objective=obj,
            random_state=42,
            n_jobs=-1,
        )
        hm.fit(X_train, y_home_train, sample_weight=train_weights)
        am.fit(X_train, y_away_train, sample_weight=train_weights)

        hp_val = np.clip(hm.predict(X_val), 0.05, 10.0)
        ap_val = np.clip(am.predict(X_val), 0.05, 10.0)
        hp_test = np.clip(hm.predict(X_test), 0.05, 10.0)
        ap_test = np.clip(am.predict(X_test), 0.05, 10.0)

        goal_candidates[obj_name] = {
            "val_home_mae": round(float(mean_absolute_error(y_home_val, hp_val)), 4),
            "val_away_mae": round(float(mean_absolute_error(y_away_val, ap_val)), 4),
            "test_home": evaluate_regressor(y_home_test, hp_test, test_df["date"]),
            "test_away": evaluate_regressor(y_away_test, ap_test, test_df["date"]),
        }
        goal_models[obj_name] = (hm, am)

    # Simple historical-average baseline on train set
    base_h = np.full_like(y_home_test, fill_value=float(np.mean(y_home_train)), dtype=float)
    base_a = np.full_like(y_away_test, fill_value=float(np.mean(y_away_train)), dtype=float)
    goal_baseline_report = {
        "test_home": evaluate_regressor(y_home_test, base_h),
        "test_away": evaluate_regressor(y_away_test, base_a),
    }

    best_goal_key = min(
        goal_candidates.keys(),
        key=lambda k: goal_candidates[k]["val_home_mae"] + goal_candidates[k]["val_away_mae"],
    )
    home_goal_model, away_goal_model = goal_models[best_goal_key]

    # 3. Dixon-Coles rho calibration + coherent outcome/scoreline blend on Validation split
    val_home_xg = np.clip(home_goal_model.predict(X_val), 0.05, 10.0)
    val_away_xg = np.clip(away_goal_model.predict(X_val), 0.05, 10.0)
    best_rho = -0.10
    best_dc_ll = float("inf")
    rho_grid_results = []
    for rho in (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05):
        dc_val = _dixon_coles_outcome_probs(val_home_xg, val_away_xg, rho=rho)
        ll = float(log_loss(y_val, dc_val, labels=[0, 1, 2]))
        rho_grid_results.append({"rho": rho, "val_log_loss": round(ll, 4)})
        if ll < best_dc_ll:
            best_dc_ll = ll
            best_rho = rho

    dc_val_probs = _dixon_coles_outcome_probs(val_home_xg, val_away_xg, rho=best_rho)
    best_alpha = 0.5
    best_blend_ll = float("inf")
    for alpha in np.linspace(0.0, 1.0, 21):
        blended_val = (1.0 - alpha) * val_probs_cal + alpha * dc_val_probs
        ll = float(log_loss(y_val, blended_val, labels=[0, 1, 2]))
        if ll < best_blend_ll:
            best_blend_ll = ll
            best_alpha = float(round(alpha, 2))

    # Untouched Holdout Evaluation of final coherent MatchIQ ensemble
    blended_val_probs = (1.0 - best_alpha) * val_probs_cal + best_alpha * dc_val_probs
    best_draw_mult = 1.0
    best_val_macro_f1 = -1.0
    draw_threshold_analysis = []
    for mult in np.round(np.linspace(1.0, 1.75, 16), 2):
        adj_val = blended_val_probs.copy()
        adj_val[:, 1] *= mult
        val_preds = np.argmax(adj_val, axis=1)
        vm = evaluate_classifier(y_val, blended_val_probs, y_pred=val_preds)
        if vm["accuracy"] >= 0.54 and vm["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = vm["macro_f1"]
            best_draw_mult = float(mult)

    test_home_xg = np.clip(home_goal_model.predict(X_test), 0.05, 10.0)
    test_away_xg = np.clip(away_goal_model.predict(X_test), 0.05, 10.0)
    dc_test_probs = _dixon_coles_outcome_probs(test_home_xg, test_away_xg, rho=best_rho)
    blended_test_probs = (1.0 - best_alpha) * test_probs_cal + best_alpha * dc_test_probs

    for mult in (1.0, 1.25, 1.40, best_draw_mult, 1.60):
        adj_t = blended_test_probs.copy()
        adj_t[:, 1] *= mult
        tm = evaluate_classifier(y_test, blended_test_probs, y_pred=np.argmax(adj_t, axis=1))
        draw_threshold_analysis.append(
            {
                "draw_multiplier": float(mult),
                "accuracy": tm["accuracy"],
                "macro_f1": tm["macro_f1"],
                "draw_recall": tm["draw_recall"],
                "draw_f1": tm["per_class_f1"]["draw"],
            }
        )

    adj_final = blended_test_probs.copy()
    adj_final[:, 1] *= best_draw_mult
    final_ensemble_metrics = evaluate_classifier(y_test, blended_test_probs, y_pred=np.argmax(adj_final, axis=1))
    final_ensemble_argmax = evaluate_classifier(y_test, blended_test_probs)
    dc_only_metrics = evaluate_classifier(y_test, dc_test_probs)

    walk_forward = run_walk_forward_cv(df_modern)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_splits": {
            "modern_start": MODERN_FOOTBALL_START,
            "train_range": f"{train_df['date'].min().strftime('%Y-%m-%d')} to {train_df['date'].max().strftime('%Y-%m-%d')}",
            "val_range": f"{val_df['date'].min().strftime('%Y-%m-%d')} to {val_df['date'].max().strftime('%Y-%m-%d')}",
            "test_range": f"{test_df['date'].min().strftime('%Y-%m-%d')} to {test_df['date'].max().strftime('%Y-%m-%d')}",
            "train_n": int(len(train_df)),
            "val_n": int(len(val_df)),
            "test_n": int(len(test_df)),
        },
        "feature_columns": FEATURE_COLUMNS,
        "classifier_comparison": classifier_reports,
        "selected_classifier": best_clf_name,
        "draw_decision_multiplier": best_draw_mult,
        "draw_threshold_analysis": draw_threshold_analysis,
        "goal_model_comparison": goal_candidates,
        "goal_historical_baseline": goal_baseline_report,
        "selected_goal_model": best_goal_key,
        "dixon_coles": {
            "rho_grid": rho_grid_results,
            "selected_rho": best_rho,
            "blend_alpha_dc": best_alpha,
            "dixon_coles_only_test": dc_only_metrics,
        },
        "final_ensemble_test": final_ensemble_metrics,
        "final_ensemble_argmax_test": final_ensemble_argmax,
        "walk_forward_cv": walk_forward,
    }

    metadata = {
        "version": "2.0.0",
        "trained_at": report["generated_at"],
        "feature_columns": FEATURE_COLUMNS,
        "selected_classifier": best_clf_name,
        "selected_goal_model": best_goal_key,
        "dixon_coles_rho": best_rho,
        "blend_alpha_dc": best_alpha,
        "draw_decision_multiplier": best_draw_mult,
        "train_n": int(len(train_df)),
        "val_n": int(len(val_df)),
        "test_n": int(len(test_df)),
        "test_range": report["data_splits"]["test_range"],
        "holdout_metrics": {
            "accuracy": final_ensemble_metrics["accuracy"],
            "macro_f1": final_ensemble_metrics["macro_f1"],
            "draw_recall": final_ensemble_metrics["draw_recall"],
            "log_loss": final_ensemble_metrics["log_loss"],
            "brier_score": final_ensemble_metrics["brier_score"],
            "ece": final_ensemble_metrics["ece"],
            "home_goals_mae": goal_candidates[best_goal_key]["test_home"]["mae"],
            "away_goals_mae": goal_candidates[best_goal_key]["test_away"]["mae"],
        },
    }

    if save_artifacts:
        models_dir.mkdir(parents=True, exist_ok=True)
        for fname, obj in (
            (OUTCOME_MODEL_PATH.name, best_cal_model),
            (HOME_GOALS_MODEL_PATH.name, home_goal_model),
            (AWAY_GOALS_MODEL_PATH.name, away_goal_model),
        ):
            dest = models_dir / fname
            tmp = dest.with_name(f".{dest.name}.tmp")
            joblib.dump(obj, tmp)
            os.replace(tmp, dest)

        for fname, payload in (
            (MODEL_METADATA_PATH.name, metadata),
            (EVALUATION_REPORT_PATH.name, report),
        ):
            dest = models_dir / fname
            tmp = dest.with_name(f".{dest.name}.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, dest)
        logger.info("Saved trained MatchIQ models and evaluation report to %s", models_dir)

    return report
