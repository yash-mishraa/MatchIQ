"""Backward-compatible wrapper delegating match predictions to matchiq.predictor."""

from __future__ import annotations

from matchiq.predictor import MatchPredictionEngine, get_default_engine, predict_match


def get_expected_goals(home_team: str, away_team: str, neutral: bool = True) -> tuple[float, float]:
    """Return expected goals (team_a, team_b) via the validated MatchIQ engine."""
    result = predict_match(home_team, away_team, neutral=neutral)
    return float(result["expected_goals"]["team_a"]), float(result["expected_goals"]["team_b"])


__all__ = ["MatchPredictionEngine", "get_default_engine", "get_expected_goals", "predict_match"]
