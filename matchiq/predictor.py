"""Reusable MatchIQ prediction service (non-interactive, training/inference parity)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from matchiq.config import (
    CLEAN_MATCHES_PATH,
    DEFAULT_DIXON_COLES_RHO,
    FEATURE_COLUMNS,
    MIN_HISTORY_MATCHES,
    MODEL_METADATA_PATH,
    TEAM_SNAPSHOTS_PATH,
)
from matchiq.data_pipeline import build_matchup_feature_row, resolve_team_name
from matchiq.dixon_coles import (
    align_matrix_to_outcomes,
    compute_scoreline_matrix,
    summarize_scoreline_matrix,
)
from matchiq.models import AWAY_GOALS_MODEL_PATH, HOME_GOALS_MODEL_PATH, OUTCOME_MODEL_PATH
from matchiq.team_registry import TeamRegistry

logger = logging.getLogger(__name__)


class MatchPredictionEngine:
    """Stateless, reusable prediction engine backed by validated MatchIQ artifacts."""

    def __init__(
        self,
        snapshots_df: pd.DataFrame | None = None,
        clean_matches_df: pd.DataFrame | None = None,
        outcome_model: Any | None = None,
        home_goals_model: Any | None = None,
        away_goals_model: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.snapshots_df = (
            snapshots_df if snapshots_df is not None else pd.read_csv(TEAM_SNAPSHOTS_PATH)
        )
        if clean_matches_df is not None:
            self.clean_matches_df = clean_matches_df
        else:
            df = pd.read_csv(CLEAN_MATCHES_PATH)
            df["date"] = pd.to_datetime(df["date"])
            self.clean_matches_df = df

        self.outcome_model = outcome_model if outcome_model is not None else joblib.load(OUTCOME_MODEL_PATH)
        self.home_goals_model = (
            home_goals_model if home_goals_model is not None else joblib.load(HOME_GOALS_MODEL_PATH)
        )
        self.away_goals_model = (
            away_goals_model if away_goals_model is not None else joblib.load(AWAY_GOALS_MODEL_PATH)
        )
        if metadata is not None:
            self.metadata = metadata
        elif MODEL_METADATA_PATH.exists():
            self.metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        else:
            self.metadata = {}

        self.rho = float(self.metadata.get("dixon_coles_rho", DEFAULT_DIXON_COLES_RHO))
        self.blend_alpha = float(self.metadata.get("blend_alpha_dc", 0.5))
        self.draw_multiplier = float(self.metadata.get("draw_decision_multiplier", 1.5))
        self.registry = TeamRegistry(self.snapshots_df)
        self.known_teams = sorted(self.snapshots_df["team"].astype(str).tolist())

    def _raw_single_direction(self, team_a: str, team_b: str, neutral: bool) -> tuple[np.ndarray, float, float, dict[str, Any]]:
        X, meta = build_matchup_feature_row(
            team_a=team_a,
            team_b=team_b,
            neutral=neutral,
            snapshots_df=self.snapshots_df,
            clean_matches_df=self.clean_matches_df,
        )
        X = X[FEATURE_COLUMNS]
        clf_probs = np.asarray(self.outcome_model.predict_proba(X)[0], dtype=float)
        home_xg = float(np.clip(self.home_goals_model.predict(X)[0], 0.05, 10.0))
        away_xg = float(np.clip(self.away_goals_model.predict(X)[0], 0.05, 10.0))
        dc_mat = compute_scoreline_matrix(home_xg, away_xg, rho=self.rho)
        dc_dist = summarize_scoreline_matrix(dc_mat, top_n=1)
        dc_probs = np.array([dc_dist.home_win_prob, dc_dist.draw_prob, dc_dist.away_win_prob], dtype=float)
        blended = (1.0 - self.blend_alpha) * clf_probs + self.blend_alpha * dc_probs
        blended = np.clip(blended, 0.0, None)
        blended /= blended.sum()
        return blended, home_xg, away_xg, meta

    def predict_match(self, team_a: str, team_b: str, neutral: bool = False) -> dict[str, Any]:
        """Generate a comprehensive pre-match prediction report for team_a vs team_b."""
        resolved_a = resolve_team_name(team_a, self.known_teams)
        resolved_b = resolve_team_name(team_b, self.known_teams)
        if resolved_a == resolved_b:
            raise ValueError(f"Cannot predict a match between the same team ('{resolved_a}').")

        if neutral:
            # Enforce exact team-order symmetry on neutral ground
            probs_ab, xg_a1, xg_b1, meta = self._raw_single_direction(resolved_a, resolved_b, True)
            probs_ba, xg_b2, xg_a2, _ = self._raw_single_direction(resolved_b, resolved_a, True)
            probs_ba_swapped = np.array([probs_ba[2], probs_ba[1], probs_ba[0]], dtype=float)
            final_probs = 0.5 * (probs_ab + probs_ba_swapped)
            final_probs /= final_probs.sum()
            xg_a = 0.5 * (xg_a1 + xg_a2)
            xg_b = 0.5 * (xg_b1 + xg_b2)
        else:
            final_probs, xg_a, xg_b, meta = self._raw_single_direction(resolved_a, resolved_b, False)

        raw_matrix = compute_scoreline_matrix(xg_a, xg_b, rho=self.rho)
        aligned_matrix = align_matrix_to_outcomes(
            raw_matrix,
            target_home_win=float(final_probs[0]),
            target_draw=float(final_probs[1]),
            target_away_win=float(final_probs[2]),
        )
        dist = summarize_scoreline_matrix(aligned_matrix, top_n=5)

        # Highest calibrated probability outcome vs draw-adjusted classification call
        labels = [resolved_a, "Draw", resolved_b]
        highest_prob_idx = int(np.argmax(final_probs))
        highest_probability_outcome = labels[highest_prob_idx]
        decision_scores = [final_probs[0], final_probs[1] * self.draw_multiplier, final_probs[2]]
        draw_adjusted_idx = int(np.argmax(decision_scores))
        draw_adjusted_outcome = labels[draw_adjusted_idx]

        snap_lookup = self.snapshots_df.set_index("team")
        sa = snap_lookup.loc[resolved_a]
        sb = snap_lookup.loc[resolved_b]
        reg_a = self.registry.get_team_info(resolved_a)
        reg_b = self.registry.get_team_info(resolved_b)

        warnings: list[str] = []
        for reg in (reg_a, reg_b):
            if reg["is_defunct"]:
                warnings.append(f"{reg['team']} is a historical/defunct national team ({reg['note']}).")
            elif not reg["is_fifa_member"]:
                warnings.append(f"{reg['team']} is a non-FIFA/regional selection.")
        if meta["team_a_matches"] < MIN_HISTORY_MATCHES:
            warnings.append(f"{resolved_a} has limited history ({meta['team_a_matches']} matches).")
        if meta["team_b_matches"] < MIN_HISTORY_MATCHES:
            warnings.append(f"{resolved_b} has limited history ({meta['team_b_matches']} matches).")
        if meta["h2h_total"] == 0:
            warnings.append(f"No prior historical meetings between {resolved_a} and {resolved_b}.")

        sorted_p = sorted(final_probs, reverse=True)
        prob_margin = float(sorted_p[0] - sorted_p[1])
        if warnings and min(meta["team_a_matches"], meta["team_b_matches"]) < MIN_HISTORY_MATCHES:
            confidence_level = "Low"
        elif prob_margin >= 0.22:
            confidence_level = "High"
        elif prob_margin >= 0.09:
            confidence_level = "Medium"
        else:
            confidence_level = "Low"

        elo_diff = float(sa["elo"]) - float(sb["elo"])
        form_diff = float(sa["form"]) - float(sb["form"])
        xg_a_rounded = round(xg_a, 3)
        xg_b_rounded = round(xg_b, 3)
        explanations = self._build_explanations(
            resolved_a, resolved_b, elo_diff, form_diff, round(xg_a_rounded, 2), round(xg_b_rounded, 2), neutral, meta
        )

        return {
            "team_a": resolved_a,
            "team_b": resolved_b,
            "neutral": bool(neutral),
            "probabilities": {
                "team_a_win": round(dist.home_win_prob, 6),
                "draw": round(dist.draw_prob, 6),
                "team_b_win": round(dist.away_win_prob, 6),
            },
            "highest_probability_outcome": highest_probability_outcome,
            "draw_adjusted_outcome": draw_adjusted_outcome,
            "predicted_outcome": draw_adjusted_outcome,
            "decision_rule": {
                "draw_decision_multiplier": self.draw_multiplier,
                "note": "Multiplier affects discrete classification threshold only; calibrated probabilities remain unaltered.",
            },
            "team_registry": {
                "team_a": reg_a,
                "team_b": reg_b,
            },
            "confidence": {
                "level": confidence_level,
                "probability_margin": round(prob_margin, 4),
            },
            "expected_goals": {
                "team_a": round(xg_a, 3),
                "team_b": round(xg_b, 3),
            },
            "most_likely_scoreline": dist.top_scorelines[0],
            "top_scorelines": dist.top_scorelines,
            "markets": {
                "over_1_5": round(dist.over_1_5_prob, 4),
                "over_2_5": round(dist.over_2_5_prob, 4),
                "over_3_5": round(dist.over_3_5_prob, 4),
                "btts_yes": round(dist.btts_yes_prob, 4),
            },
            "scoreline_matrix": dist.matrix.tolist(),
            "team_a_stats": {
                "rank": int(sa["rank"]),
                "elo": round(float(sa["elo"]), 2),
                "elo_trend": round(float(sa["elo_trend"]), 2),
                "form": float(sa["form"]),
                "avg_goals_scored_recent": round(float(sa["avg_goals_scored_recent"]), 2),
                "avg_goals_conceded_recent": round(float(sa["avg_goals_conceded_recent"]), 2),
                "matches_played": int(sa["matches_played"]),
                "win_rate": round(float(sa["win_rate"]), 4),
                "last_match_date": str(sa["last_match_date"]),
            },
            "team_b_stats": {
                "rank": int(sb["rank"]),
                "elo": round(float(sb["elo"]), 2),
                "elo_trend": round(float(sb["elo_trend"]), 2),
                "form": float(sb["form"]),
                "avg_goals_scored_recent": round(float(sb["avg_goals_scored_recent"]), 2),
                "avg_goals_conceded_recent": round(float(sb["avg_goals_conceded_recent"]), 2),
                "matches_played": int(sb["matches_played"]),
                "win_rate": round(float(sb["win_rate"]), 4),
                "last_match_date": str(sb["last_match_date"]),
            },
            "head_to_head": {
                "total_meetings": meta["h2h_total"],
                "team_a_wins": meta["h2h_team_a_wins"],
                "team_b_wins": meta["h2h_team_b_wins"],
                "draws": meta["h2h_draws"],
            },
            "explanation": explanations,
            "data_availability": {
                "sufficient_history": len(warnings) == 0,
                "warnings": warnings,
                "dataset_date_max": str(self.clean_matches_df["date"].max().strftime("%Y-%m-%d")),
            },
        }

    @staticmethod
    def _build_explanations(
        team_a: str,
        team_b: str,
        elo_diff: float,
        form_diff: float,
        xg_a: float,
        xg_b: float,
        neutral: bool,
        meta: dict[str, Any],
    ) -> list[str]:
        notes = []
        if abs(elo_diff) >= 40:
            leader = team_a if elo_diff > 0 else team_b
            notes.append(f"{leader} holds a {abs(elo_diff):.0f}-point Elo rating advantage.")
        else:
            notes.append(f"Elo ratings are closely matched (gap: {abs(elo_diff):.0f} points).")

        if abs(form_diff) >= 3:
            leader = team_a if form_diff > 0 else team_b
            notes.append(f"{leader} enters in stronger recent 5-match form (+{abs(form_diff):.0f} pts).")
        else:
            notes.append("Recent 5-match form is evenly balanced.")

        notes.append(f"Projected expected goals: {team_a} {xg_a:.2f} vs {team_b} {xg_b:.2f}.")
        if neutral:
            notes.append("Neutral venue mode removes home-ground advantage.")
        else:
            notes.append(f"Home-venue advantage is factored in for {team_a}.")

        if meta["h2h_total"] > 0:
            notes.append(
                f"Historical H2H ({meta['h2h_total']} meetings): "
                f"{team_a} {meta['h2h_team_a_wins']}W - {meta['h2h_draws']}D - {meta['h2h_team_b_wins']}W {team_b}."
            )
        return notes


_DEFAULT_ENGINE: MatchPredictionEngine | None = None


def get_default_engine() -> MatchPredictionEngine:
    """Return a cached singleton MatchPredictionEngine instance."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = MatchPredictionEngine()
    return _DEFAULT_ENGINE


def predict_match(team_a: str, team_b: str, neutral: bool = False) -> dict[str, Any]:
    """Convenience function to predict a match using the default MatchIQ engine."""
    return get_default_engine().predict_match(team_a=team_a, team_b=team_b, neutral=neutral)
