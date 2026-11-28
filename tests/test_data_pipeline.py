"""Tests for MatchIQ data loading, cleaning, normalization, and causal features."""

from __future__ import annotations

import pandas as pd
import pytest

from matchiq.config import FEATURE_COLUMNS
from matchiq.data_pipeline import (
    build_time_aware_features,
    clean_results,
    compute_recency_weights,
    load_raw_results,
    normalize_team_name,
    resolve_team_name,
)


def test_team_name_normalization_and_resolution() -> None:
    assert normalize_team_name("  usa ") == "United States"
    assert normalize_team_name("Korea Republic") == "South Korea"
    assert normalize_team_name("Côte d'Ivoire") == "Ivory Coast"

    known = ["United States", "South Korea", "Spain", "Germany"]
    assert resolve_team_name("USA", known) == "United States"
    assert resolve_team_name("spain", known) == "Spain"
    with pytest.raises(ValueError, match="Unknown team"):
        resolve_team_name("Atlantis", known)


def test_clean_results_removes_na_and_duplicates() -> None:
    raw = pd.DataFrame(
        [
            {"date": "2024-01-01", "home_team": "Spain", "away_team": "Germany", "home_score": 2, "away_score": 1, "tournament": "Friendly", "city": "Madrid", "country": "Spain", "neutral": "FALSE"},
            {"date": "2024-01-01", "home_team": "Spain", "away_team": "Germany", "home_score": 2, "away_score": 1, "tournament": "Friendly", "city": "Madrid", "country": "Spain", "neutral": "FALSE"},
            {"date": "2026-06-11", "home_team": "Mexico", "away_team": "South Africa", "home_score": None, "away_score": None, "tournament": "FIFA World Cup", "city": "Mexico City", "country": "Mexico", "neutral": "FALSE"},
        ]
    )
    clean, summary = clean_results(raw)
    assert len(clean) == 1
    assert summary["unplayed_or_missing_scores_dropped"] == 1
    assert summary["duplicates_removed"] == 1
    assert clean.iloc[0]["result"] == 0
    assert clean.iloc[0]["neutral"] == 0


def test_time_aware_features_have_no_future_leakage() -> None:
    raw = pd.DataFrame(
        [
            {"date": "2020-01-01", "home_team": "Alpha", "away_team": "Beta", "home_score": 3, "away_score": 0, "tournament": "Friendly", "neutral": "FALSE"},
            {"date": "2020-02-01", "home_team": "Alpha", "away_team": "Beta", "home_score": 1, "away_score": 1, "tournament": "Friendly", "neutral": "TRUE"},
        ]
    )
    clean, _ = clean_results(raw)
    feats, snaps = build_time_aware_features(clean)
    assert not feats[FEATURE_COLUMNS].isna().any().any()
    # First match must have zero prior form, zero H2H, and 1500 Elo
    first = feats.iloc[0]
    assert first["home_elo"] == 1500.0
    assert first["away_elo"] == 1500.0
    assert first["home_form"] == 0.0
    assert first["h2h_home_wins"] == 0.0
    # Second match sees Alpha's prior 3-0 win
    second = feats.iloc[1]
    assert second["home_elo"] > 1500.0
    assert second["h2h_home_wins"] == 1.0
    # Snapshots reflect post-match values after match 2
    assert len(snaps) == 2


def test_recency_weights_monotonic_and_bounded() -> None:
    dates = pd.Series(["2010-01-01", "2020-01-01", "2021-12-31"])
    w = compute_recency_weights(dates, reference_date="2021-12-31")
    assert w[0] < w[1] < w[2]
    assert w[2] == pytest.approx(1.0)
    assert (w > 0).all() and (w <= 1.0).all()


def test_load_raw_results_exists() -> None:
    df = load_raw_results()
    assert len(df) > 40000
    assert {"date", "home_team", "away_team", "home_score", "away_score"}.issubset(df.columns)
