"""CLI entry point to rebuild processed datasets, train MatchIQ models, and print validation metrics."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matchiq.data_pipeline import run_data_pipeline
from matchiq.models import train_and_evaluate


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    _, _, _, data_summary = run_data_pipeline(save=True)
    print(f"Data pipeline complete: {data_summary['clean_rows']} matches ({data_summary['date_min']} to {data_summary['date_max']})")

    report = train_and_evaluate(save_artifacts=True)
    splits = report["data_splits"]
    print(f"\nChronological splits: train={splits['train_n']}, val={splits['val_n']}, test={splits['test_n']} ({splits['test_range']})")

    print("\nClassifier Comparison (Untouched Test, Calibrated):")
    for name, res in report["classifier_comparison"].items():
        tc = res["test_calibrated"]
        print(
            f"  {name:<26} acc={tc['accuracy']:.4f}  macro_f1={tc['macro_f1']:.4f}  "
            f"draw_rec={tc['draw_recall']:.4f}  draw_f1={tc['per_class_f1']['draw']:.4f}  "
            f"log_loss={tc['log_loss']:.4f}  brier={tc['brier_score']:.4f}  ece={tc['ece']:.4f}"
        )

    print(f"\nSelected Classifier: {report['selected_classifier']}")
    print("Draw-Multiplier Trade-off on Test:")
    for row in report["draw_threshold_analysis"]:
        print(
            f"  mult={row['draw_multiplier']:.2f}  acc={row['accuracy']:.4f}  "
            f"macro_f1={row['macro_f1']:.4f}  draw_rec={row['draw_recall']:.4f}  draw_f1={row['draw_f1']:.4f}"
        )

    print("\nExpected Goals Comparison (Test):")
    for k, v in report["goal_model_comparison"].items():
        print(
            f"  {k:<14} home_mae={v['test_home']['mae']:.4f} (rmse={v['test_home']['rmse']:.4f})  "
            f"away_mae={v['test_away']['mae']:.4f} (rmse={v['test_away']['rmse']:.4f})"
        )
    gb = report["goal_historical_baseline"]
    print(
        f"  {'hist_mean':<14} home_mae={gb['test_home']['mae']:.4f} (rmse={gb['test_home']['rmse']:.4f})  "
        f"away_mae={gb['test_away']['mae']:.4f} (rmse={gb['test_away']['rmse']:.4f})"
    )

    dc = report["dixon_coles"]
    ens = report["final_ensemble_test"]
    print(f"\nDixon-Coles rho={dc['selected_rho']}, blend_alpha_dc={dc['blend_alpha_dc']}")
    print(
        f"Final Ensemble Test -> acc={ens['accuracy']:.4f}, macro_f1={ens['macro_f1']:.4f}, "
        f"draw_rec={ens['draw_recall']:.4f}, log_loss={ens['log_loss']:.4f}, "
        f"brier={ens['brier_score']:.4f}, ece={ens['ece']:.4f}"
    )
    print(f"Confusion Matrix [H, D, A]: {ens['confusion_matrix']}")


if __name__ == "__main__":
    main()
