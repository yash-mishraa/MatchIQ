"""Fetch, validate, stage, and atomically apply the latest international football match results."""

from __future__ import annotations

import argparse
import io
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matchiq.config import FEATURES_DATA_PATH, MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, RAW_RESULTS_PATH
from matchiq.data_pipeline import clean_results, run_data_pipeline
from matchiq.models import train_and_evaluate

UPSTREAM_CSV_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
KAGGLE_DATASET_SLUG = "martj42/international-football-results-from-1872-to-2017"

logger = logging.getLogger(__name__)


def _download_from_github(url: str = UPSTREAM_CSV_URL, timeout: int = 30) -> pd.DataFrame:
    logger.info("Fetching latest international results from %s", url)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = resp.read()
    if not payload or not payload.strip():
        raise ValueError("Downloaded dataset is empty.")
    return pd.read_csv(io.BytesIO(payload), keep_default_na=True, na_values=["NA", "NaN", ""])


def _download_from_kaggle(slug: str = KAGGLE_DATASET_SLUG) -> pd.DataFrame:
    if shutil.which("kaggle") is None:
        raise RuntimeError("Kaggle CLI ('kaggle') is not installed or not on PATH.")
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", tmpdir]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Kaggle download failed: {res.stderr.strip() or res.stdout.strip()}")
        zips = list(Path(tmpdir).glob("*.zip"))
        if not zips:
            raise FileNotFoundError("Kaggle download produced no zip archive.")
        with ZipFile(zips[0]) as zf:
            with zf.open("results.csv") as fh:
                return pd.read_csv(fh, keep_default_na=True, na_values=["NA", "NaN", ""])


def _atomic_promote_dir(src_dir: Path, dest_dir: Path) -> None:
    """Atomically move every file from src_dir into dest_dir via same-filesystem temp files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src_file in src_dir.iterdir():
        if src_file.is_file():
            dest_file = dest_dir / src_file.name
            tmp_file = dest_dir / f".{src_file.name}.tmp"
            shutil.copy2(src_file, tmp_file)
            os.replace(tmp_file, dest_file)


def update_dataset(
    source: str = "github",
    retrain: bool = True,
    target_path: Path = RAW_RESULTS_PATH,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    min_clean_rows: int = 40000,
) -> dict[str, object]:
    """Download, validate, and stage the latest match results before atomically promoting outputs."""
    if source == "kaggle":
        raw_df = _download_from_kaggle()
    elif source == "github":
        raw_df = _download_from_github()
    else:
        raise ValueError(f"Unsupported source '{source}'. Use 'github' or 'kaggle'.")

    if raw_df.empty:
        raise ValueError("Validation failed: downloaded CSV contains 0 rows.")

    clean_df, summary = clean_results(raw_df)
    if len(clean_df) < min_clean_rows:
        raise ValueError(f"Validation failed: unexpectedly low match count ({len(clean_df)} < {min_clean_rows}).")

    previous_max_date = None
    if target_path.exists():
        try:
            old_df = pd.read_csv(target_path, keep_default_na=True, na_values=["NA", "NaN", ""])
            old_clean, _ = clean_results(old_df)
            previous_max_date = old_clean["date"].max().strftime("%Y-%m-%d")
        except Exception:
            previous_max_date = None

    # Stage all generated artifacts in a temporary directory first so partial failures never corrupt production
    with tempfile.TemporaryDirectory() as stage_root:
        stage = Path(stage_root)
        staged_raw = stage / "results.csv"
        staged_proc = stage / "processed"
        staged_models = stage / "models"
        raw_df.to_csv(staged_raw, index=False)

        source_tag = f"github:{UPSTREAM_CSV_URL}" if source == "github" else f"kaggle:{KAGGLE_DATASET_SLUG}"
        _, _, _, pipeline_summary = run_data_pipeline(
            raw_path=staged_raw,
            save=True,
            source=source_tag,
            output_dir=staged_proc,
        )

        eval_report = None
        if retrain:
            eval_report = train_and_evaluate(
                features_path=staged_proc / FEATURES_DATA_PATH.name,
                save_artifacts=True,
                models_dir=staged_models,
            )

        # Promote staged artifacts atomically only after validation + training succeed
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_raw = target_path.with_name(f".{target_path.name}.tmp")
        shutil.copy2(staged_raw, tmp_raw)
        os.replace(tmp_raw, target_path)
        _atomic_promote_dir(staged_proc, processed_dir)
        if retrain:
            _atomic_promote_dir(staged_models, models_dir)

    logger.info(
        "Atomically promoted updated dataset (%d rows, max %s) to %s",
        len(raw_df),
        pipeline_summary["date_max"],
        target_path,
    )

    return {
        "source": source_tag,
        "previous_max_date": previous_max_date,
        "new_max_date": pipeline_summary["date_max"],
        "clean_rows": pipeline_summary["clean_rows"],
        "unique_teams": pipeline_summary["unique_teams"],
        "retrained": retrain,
        "holdout_log_loss": eval_report["final_ensemble_test"]["log_loss"] if eval_report else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Update MatchIQ match results dataset and rebuild pipeline.")
    parser.add_argument("--source", choices=["github", "kaggle"], default="github", help="Upstream dataset source.")
    parser.add_argument("--skip-retrain", action="store_true", help="Only update data/processed without retraining models.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    result = update_dataset(source=args.source, retrain=not args.skip_retrain)
    print("Dataset update complete:", result)


if __name__ == "__main__":
    main()
