"""Tests for MatchIQ model loading, prediction engine, analytics, and Streamlit app."""

from __future__ import annotations

import json

import pytest
from streamlit.testing.v1 import AppTest

from matchiq.analytics import TeamAnalyticsEngine
from matchiq.config import FEATURE_COLUMNS, MODEL_METADATA_PATH, ROOT_DIR
from matchiq.predictor import MatchPredictionEngine


@pytest.fixture(scope="module")
def engine() -> MatchPredictionEngine:
    return MatchPredictionEngine()


@pytest.fixture(scope="module")
def analytics(engine: MatchPredictionEngine) -> TeamAnalyticsEngine:
    return TeamAnalyticsEngine(
        clean_matches_df=engine.clean_matches_df,
        snapshots_df=engine.snapshots_df,
    )


def test_model_metadata_feature_parity() -> None:
    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["feature_columns"] == FEATURE_COLUMNS


def test_prediction_outputs_and_probability_normalization(engine: MatchPredictionEngine) -> None:
    res = engine.predict_match("Spain", "Germany", neutral=False)
    probs = res["probabilities"]
    total = probs["team_a_win"] + probs["draw"] + probs["team_b_win"]
    assert total == pytest.approx(1.0, abs=1e-4)
    assert all(0.0 <= v <= 1.0 for v in probs.values())
    assert res["expected_goals"]["team_a"] > 0.0
    assert res["expected_goals"]["team_b"] > 0.0
    assert len(res["top_scorelines"]) == 5


def test_neutral_venue_reversed_team_order_symmetry(engine: MatchPredictionEngine) -> None:
    ab = engine.predict_match("Spain", "Germany", neutral=True)
    ba = engine.predict_match("Germany", "Spain", neutral=True)
    assert ab["probabilities"]["team_a_win"] == pytest.approx(ba["probabilities"]["team_b_win"], abs=1e-5)
    assert ab["probabilities"]["team_b_win"] == pytest.approx(ba["probabilities"]["team_a_win"], abs=1e-5)
    assert ab["probabilities"]["draw"] == pytest.approx(ba["probabilities"]["draw"], abs=1e-5)
    assert ab["expected_goals"]["team_a"] == pytest.approx(ba["expected_goals"]["team_b"], abs=1e-3)


def test_error_handling_same_and_missing_teams(engine: MatchPredictionEngine) -> None:
    with pytest.raises(ValueError, match="same team"):
        engine.predict_match("Brazil", "Brazil")
    with pytest.raises(ValueError, match="Unknown team"):
        engine.predict_match("Brazil", "NonExistentNation")


def test_insufficient_history_warning(engine: MatchPredictionEngine) -> None:
    low_hist_team = engine.snapshots_df[engine.snapshots_df["matches_played"] < 10].iloc[0]["team"]
    res = engine.predict_match(low_hist_team, "Spain", neutral=True)
    assert res["data_availability"]["sufficient_history"] is False
    assert any("limited history" in w for w in res["data_availability"]["warnings"])


def test_analytics_date_awareness_and_h2h(analytics: TeamAnalyticsEngine) -> None:
    now = analytics.get_team_profile("Argentina")
    past = analytics.get_team_profile("Argentina", as_of_date="2015-01-01")
    assert past["matches_played"] < now["matches_played"]
    assert "possession" in now["unavailable_metrics"]

    h2h = analytics.get_head_to_head("Argentina", "Brazil", limit=5)
    assert h2h["total_meetings"] > 50
    assert len(h2h["recent_meetings"]) == 5


def test_streamlit_app_startup_and_interaction() -> None:
    at = AppTest.from_file(ROOT_DIR / "app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 5
    at.selectbox[0].set_value("France")
    at.selectbox[1].set_value("England")
    at.toggle[1].set_value(True)
    at.button[0].click()
    at.run()
    assert not at.exception
