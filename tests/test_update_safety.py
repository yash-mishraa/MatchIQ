"""Failure-safety and atomic staging tests for scripts/update_data.py and data_pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError

import pandas as pd
import pytest

from matchiq.data_pipeline import clean_results
from scripts import update_data


def _seed_existing_env(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw_path = tmp_path / "raw" / "results.csv"
    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_path.write_text("existing-raw-sentinel\n", encoding="utf-8")
    (proc_dir / "matches_clean.csv").write_text("existing-proc-sentinel\n", encoding="utf-8")
    (models_dir / "outcome_model.joblib").write_bytes(b"existing-model-sentinel")
    return raw_path, proc_dir, models_dir


def test_update_preserves_existing_on_network_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_path, proc_dir, models_dir = _seed_existing_env(tmp_path)

    def _fail_download(*args, **kwargs):
        raise URLError("network down")

    monkeypatch.setattr(update_data, "_download_from_github", _fail_download)
    with pytest.raises(URLError):
        update_data.update_dataset(
            source="github", retrain=True, target_path=raw_path, processed_dir=proc_dir, models_dir=models_dir, min_clean_rows=1
        )

    assert raw_path.read_text(encoding="utf-8") == "existing-raw-sentinel\n"
    assert (proc_dir / "matches_clean.csv").read_text(encoding="utf-8") == "existing-proc-sentinel\n"
    assert (models_dir / "outcome_model.joblib").read_bytes() == b"existing-model-sentinel"


@pytest.mark.parametrize(
    "bad_df",
    [
        pd.DataFrame(),  # Empty CSV
        pd.DataFrame([{"date": "2024-01-01", "home_team": "Spain"}]),  # Missing required columns
        pd.DataFrame([{"date": "not-a-date", "home_team": "Spain", "away_team": "Germany", "home_score": 1, "away_score": 0, "tournament": "Friendly", "neutral": "FALSE"}]),  # All invalid dates
    ],
)
def test_update_preserves_existing_on_bad_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_df: pd.DataFrame) -> None:
    raw_path, proc_dir, models_dir = _seed_existing_env(tmp_path)
    monkeypatch.setattr(update_data, "_download_from_github", lambda *a, **kw: bad_df)

    with pytest.raises(ValueError):
        update_data.update_dataset(
            source="github", retrain=False, target_path=raw_path, processed_dir=proc_dir, models_dir=models_dir, min_clean_rows=1
        )

    assert raw_path.read_text(encoding="utf-8") == "existing-raw-sentinel\n"
    assert (proc_dir / "matches_clean.csv").read_text(encoding="utf-8") == "existing-proc-sentinel\n"


def test_update_preserves_existing_on_training_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_path, proc_dir, models_dir = _seed_existing_env(tmp_path)
    valid_df = pd.DataFrame(
        [
            {"date": "2024-01-01", "home_team": "Spain", "away_team": "Germany", "home_score": 2, "away_score": 1, "tournament": "Friendly", "neutral": "FALSE"},
            {"date": "2024-02-01", "home_team": "France", "away_team": "England", "home_score": 1, "away_score": 1, "tournament": "Friendly", "neutral": "TRUE"},
        ]
    )
    monkeypatch.setattr(update_data, "_download_from_github", lambda *a, **kw: valid_df)

    def _fail_train(*args, **kwargs):
        raise RuntimeError("simulated training failure")

    monkeypatch.setattr(update_data, "train_and_evaluate", _fail_train)

    with pytest.raises(RuntimeError, match="simulated training failure"):
        update_data.update_dataset(
            source="github", retrain=True, target_path=raw_path, processed_dir=proc_dir, models_dir=models_dir, min_clean_rows=1
        )

    assert raw_path.read_text(encoding="utf-8") == "existing-raw-sentinel\n"
    assert (proc_dir / "matches_clean.csv").read_text(encoding="utf-8") == "existing-proc-sentinel\n"
    assert (models_dir / "outcome_model.joblib").read_bytes() == b"existing-model-sentinel"


def test_update_success_writes_manifest_and_deduplicates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_path, proc_dir, models_dir = _seed_existing_env(tmp_path)
    valid_with_dup = pd.DataFrame(
        [
            {"date": "2024-01-01", "home_team": "Spain", "away_team": "Germany", "home_score": 2, "away_score": 1, "tournament": "Friendly", "neutral": "FALSE"},
            {"date": "2024-01-01", "home_team": "Spain", "away_team": "Germany", "home_score": 2, "away_score": 1, "tournament": "Friendly", "neutral": "FALSE"},
            {"date": "invalid-date", "home_team": "Italy", "away_team": "Brazil", "home_score": 0, "away_score": 1, "tournament": "Friendly", "neutral": "TRUE"},
        ]
    )
    monkeypatch.setattr(update_data, "_download_from_github", lambda *a, **kw: valid_with_dup)

    res = update_data.update_dataset(
        source="github", retrain=False, target_path=raw_path, processed_dir=proc_dir, models_dir=models_dir, min_clean_rows=1
    )
    assert res["clean_rows"] == 1
    assert res["new_max_date"] == "2024-01-01"
    manifest = json.loads((proc_dir / "data_manifest.json").read_text(encoding="utf-8"))
    assert "source" in manifest and manifest["source"].startswith("github:")
    assert "updated_at" in manifest
    assert manifest["summary"]["duplicates_removed"] == 1
    assert manifest["summary"]["invalid_dates_dropped"] == 1
