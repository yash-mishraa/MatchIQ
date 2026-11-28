"""Data cleaning, team standardization, and time-aware feature engineering for MatchIQ."""

from __future__ import annotations

import json
import logging
import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from matchiq.config import (
    CLEAN_MATCHES_PATH,
    DATA_MANIFEST_PATH,
    ELO_INITIAL,
    ELO_K,
    ELO_TREND_WINDOW,
    FALLBACK_RAW_RESULTS_PATH,
    FEATURE_COLUMNS,
    FEATURES_DATA_PATH,
    FORM_WINDOW,
    GOALS_WINDOW,
    PROCESSED_DATA_DIR,
    RAW_RESULTS_PATH,
    RECENCY_DECAY_RATE,
    TEAM_ALIASES,
    TEAM_SNAPSHOTS_PATH,
    VENUE_GOALS_WINDOW,
)

logger = logging.getLogger(__name__)


def normalize_team_name(name: str) -> str:
    """Standardize whitespace and resolve known national team aliases."""
    if not isinstance(name, str):
        raise ValueError(f"Team name must be a string, got {type(name).__name__}")
    cleaned = " ".join(name.strip().split())
    if not cleaned:
        raise ValueError("Team name cannot be empty.")
    return TEAM_ALIASES.get(cleaned.lower(), cleaned)


def resolve_team_name(name: str, known_teams: set[str] | list[str]) -> str:
    """Resolve user-supplied team name against known dataset teams (case-insensitive + aliases)."""
    normalized = normalize_team_name(name)
    known_set = set(known_teams)
    if normalized in known_set:
        return normalized
    lower_lookup = {team.lower(): team for team in known_set}
    if normalized.lower() in lower_lookup:
        return lower_lookup[normalized.lower()]
    raise ValueError(f"Unknown team: '{name}'.")


def parse_neutral_column(series: pd.Series) -> pd.Series:
    """Parse boolean/string neutral flag values into 0/1 integers."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    mapped = (
        series.astype(str)
        .str.strip()
        .str.upper()
        .map({"TRUE": 1, "T": 1, "1": 1, "YES": 1, "FALSE": 0, "F": 0, "0": 0, "NO": 0})
    )
    if mapped.isna().any():
        bad_vals = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unexpected values in 'neutral' column: {bad_vals}")
    return mapped.astype(int)


def load_raw_results(raw_path: Path | None = None) -> pd.DataFrame:
    """Load the raw international match results CSV."""
    path = raw_path
    if path is None:
        path = RAW_RESULTS_PATH if RAW_RESULTS_PATH.exists() else FALLBACK_RAW_RESULTS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")
    logger.info("Loading raw results from %s", path)
    return pd.read_csv(path, keep_default_na=True, na_values=["NA", "NaN", ""])


def clean_results(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw match data: parse dates, validate scores, standardize names, deduplicate safely."""
    required = {"date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"}
    missing_cols = required - set(raw_df.columns)
    if missing_cols:
        raise ValueError(f"Raw dataset missing required columns: {sorted(missing_cols)}")

    df = raw_df.copy()
    initial_rows = len(df)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"]).copy()

    missing_scores = int((df["home_score"].isna() | df["away_score"].isna()).sum())
    df = df.dropna(subset=["home_score", "away_score"]).copy()

    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    invalid_scores = int((df["home_score"].isna() | df["away_score"].isna()).sum())
    df = df.dropna(subset=["home_score", "away_score"]).copy()

    non_int_or_neg = int(
        (
            (df["home_score"] < 0)
            | (df["away_score"] < 0)
            | (df["home_score"] % 1 != 0)
            | (df["away_score"] % 1 != 0)
        ).sum()
    )
    df = df[
        (df["home_score"] >= 0)
        & (df["away_score"] >= 0)
        & (df["home_score"] % 1 == 0)
        & (df["away_score"] % 1 == 0)
    ].copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)

    df["home_team"] = df["home_team"].astype(str).map(normalize_team_name)
    df["away_team"] = df["away_team"].astype(str).map(normalize_team_name)
    self_matches = int((df["home_team"] == df["away_team"]).sum())
    df = df[df["home_team"] != df["away_team"]].copy()

    for col in ["tournament", "city", "country"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    df["neutral"] = parse_neutral_column(df["neutral"])

    df = df.sort_values(["date", "home_team", "away_team"], kind="mergesort").reset_index(drop=True)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["date", "home_team", "away_team"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)
    if df.empty:
        raise ValueError("No valid completed matches remain after cleaning.")

    df["result"] = np.where(
        df["home_score"] > df["away_score"],
        0,
        np.where(df["home_score"] < df["away_score"], 2, 1),
    ).astype(int)

    summary = {
        "initial_rows": initial_rows,
        "invalid_dates_dropped": invalid_dates,
        "unplayed_or_missing_scores_dropped": missing_scores,
        "invalid_scores_dropped": invalid_scores + non_int_or_neg,
        "self_matches_dropped": self_matches,
        "duplicates_removed": duplicates_removed,
        "clean_rows": len(df),
        "date_min": df["date"].min().strftime("%Y-%m-%d"),
        "date_max": df["date"].max().strftime("%Y-%m-%d"),
        "unique_teams": int(pd.concat([df["home_team"], df["away_team"]]).nunique()),
        "unique_tournaments": int(df["tournament"].nunique()),
    }
    return df, summary


@dataclass
class _TeamState:
    elo: float = ELO_INITIAL
    elo_history: deque = field(default_factory=lambda: deque(maxlen=ELO_TREND_WINDOW))
    points: deque = field(default_factory=lambda: deque(maxlen=FORM_WINDOW))
    goals_scored: deque = field(default_factory=lambda: deque(maxlen=GOALS_WINDOW))
    goals_conceded: deque = field(default_factory=lambda: deque(maxlen=GOALS_WINDOW))
    home_scored: deque = field(default_factory=lambda: deque(maxlen=VENUE_GOALS_WINDOW))
    home_conceded: deque = field(default_factory=lambda: deque(maxlen=VENUE_GOALS_WINDOW))
    away_scored: deque = field(default_factory=lambda: deque(maxlen=VENUE_GOALS_WINDOW))
    away_conceded: deque = field(default_factory=lambda: deque(maxlen=VENUE_GOALS_WINDOW))
    matches_played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    total_gf: int = 0
    total_ga: int = 0
    first_match_date: str = ""
    last_match_date: str = ""


def _safe_mean(values: deque, default: float = 0.0) -> float:
    return float(sum(values) / len(values)) if values else default


def compute_features_from_states(
    home_state: _TeamState,
    away_state: _TeamState,
    h2h_home_wins: int,
    h2h_away_wins: int,
    h2h_draws: int,
    neutral: int | bool,
) -> dict[str, float]:
    """Single shared feature constructor used by both training pipeline and live prediction."""
    is_neutral = int(bool(neutral))

    home_elo = float(home_state.elo)
    away_elo = float(away_state.elo)
    elo_diff = home_elo - away_elo
    home_elo_win_prob = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

    home_elo_trend = home_elo - home_state.elo_history[0] if home_state.elo_history else 0.0
    away_elo_trend = away_elo - away_state.elo_history[0] if away_state.elo_history else 0.0

    home_form = float(sum(home_state.points))
    away_form = float(sum(away_state.points))
    form_diff = home_form - away_form

    home_avg_scored = _safe_mean(home_state.goals_scored, 0.0)
    away_avg_scored = _safe_mean(away_state.goals_scored, 0.0)
    home_avg_conceded = _safe_mean(home_state.goals_conceded, 0.0)
    away_avg_conceded = _safe_mean(away_state.goals_conceded, 0.0)

    goal_attack_diff = home_avg_scored - away_avg_scored
    goal_defense_diff = away_avg_conceded - home_avg_conceded

    if is_neutral == 1:
        h_venue_scored = home_avg_scored
        h_venue_conceded = home_avg_conceded
        a_venue_scored = away_avg_scored
        a_venue_conceded = away_avg_conceded
    else:
        h_venue_scored = _safe_mean(home_state.home_scored, home_avg_scored)
        h_venue_conceded = _safe_mean(home_state.home_conceded, home_avg_conceded)
        a_venue_scored = _safe_mean(away_state.away_scored, away_avg_scored)
        a_venue_conceded = _safe_mean(away_state.away_conceded, away_avg_conceded)

    home_advantage = h_venue_scored - a_venue_conceded
    away_advantage = a_venue_scored - h_venue_conceded
    venue_diff = home_advantage - away_advantage

    return {
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": elo_diff,
        "abs_elo_diff": abs(elo_diff),
        "home_elo_win_prob": home_elo_win_prob,
        "home_elo_trend": home_elo_trend,
        "away_elo_trend": away_elo_trend,
        "home_form": home_form,
        "away_form": away_form,
        "form_diff": form_diff,
        "neutral": float(is_neutral),
        "home_avg_goals_scored": home_avg_scored,
        "away_avg_goals_scored": away_avg_scored,
        "home_avg_goals_conceded": home_avg_conceded,
        "away_avg_goals_conceded": away_avg_conceded,
        "goal_attack_diff": goal_attack_diff,
        "goal_defense_diff": goal_defense_diff,
        "h2h_home_wins": float(h2h_home_wins),
        "h2h_away_wins": float(h2h_away_wins),
        "h2h_draws": float(h2h_draws),
        "h2h_diff": float(h2h_home_wins - h2h_away_wins),
        "home_advantage": home_advantage,
        "away_advantage": away_advantage,
        "venue_diff": venue_diff,
    }


def build_time_aware_features(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate strictly causal pre-match features and post-match team snapshots."""
    df = clean_df.sort_values(["date", "home_team", "away_team"], kind="mergesort").reset_index(drop=True)

    states: dict[str, _TeamState] = {}
    h2h_records: dict[tuple[str, str], dict[str, Any]] = {}
    feature_rows: list[dict[str, float]] = []

    for row in df.itertuples(index=False):
        home = row.home_team
        away = row.away_team
        hs = states.setdefault(home, _TeamState())
        as_ = states.setdefault(away, _TeamState())

        pair = (home, away) if home < away else (away, home)
        pair_rec = h2h_records.setdefault(pair, {"wins": {}, "draws": 0})
        h2h_hw = pair_rec["wins"].get(home, 0)
        h2h_aw = pair_rec["wins"].get(away, 0)
        h2h_d = pair_rec["draws"]

        feats = compute_features_from_states(
            home_state=hs,
            away_state=as_,
            h2h_home_wins=h2h_hw,
            h2h_away_wins=h2h_aw,
            h2h_draws=h2h_d,
            neutral=row.neutral,
        )
        feats["home_matches_prior"] = float(hs.matches_played)
        feats["away_matches_prior"] = float(as_.matches_played)
        feature_rows.append(feats)

        # Post-match updates strictly AFTER feature extraction
        exp_home = 1.0 / (1.0 + 10.0 ** ((as_.elo - hs.elo) / 400.0))
        exp_away = 1.0 - exp_home
        if row.result == 0:
            act_home, act_away = 1.0, 0.0
            pts_home, pts_away = 3, 0
            hs.wins += 1
            as_.losses += 1
            pair_rec["wins"][home] = pair_rec["wins"].get(home, 0) + 1
        elif row.result == 2:
            act_home, act_away = 0.0, 1.0
            pts_home, pts_away = 0, 3
            as_.wins += 1
            hs.losses += 1
            pair_rec["wins"][away] = pair_rec["wins"].get(away, 0) + 1
        else:
            act_home, act_away = 0.5, 0.5
            pts_home, pts_away = 1, 1
            hs.draws += 1
            as_.draws += 1
            pair_rec["draws"] += 1

        hs.elo_history.append(hs.elo)
        as_.elo_history.append(as_.elo)
        hs.elo += ELO_K * (act_home - exp_home)
        as_.elo += ELO_K * (act_away - exp_away)

        hs.points.append(pts_home)
        as_.points.append(pts_away)

        h_sc, a_sc = int(row.home_score), int(row.away_score)
        hs.goals_scored.append(h_sc)
        hs.goals_conceded.append(a_sc)
        as_.goals_scored.append(a_sc)
        as_.goals_conceded.append(h_sc)

        if int(row.neutral) == 0:
            hs.home_scored.append(h_sc)
            hs.home_conceded.append(a_sc)
            as_.away_scored.append(a_sc)
            as_.away_conceded.append(h_sc)

        hs.matches_played += 1
        as_.matches_played += 1
        hs.total_gf += h_sc
        hs.total_ga += a_sc
        as_.total_gf += a_sc
        as_.total_ga += h_sc

        date_str = row.date.strftime("%Y-%m-%d")
        if not hs.first_match_date:
            hs.first_match_date = date_str
        if not as_.first_match_date:
            as_.first_match_date = date_str
        hs.last_match_date = date_str
        as_.last_match_date = date_str

    features_df = pd.concat([df, pd.DataFrame(feature_rows)], axis=1)

    snapshot_rows = []
    for team, st in states.items():
        avg_scored_recent = _safe_mean(st.goals_scored, 0.0)
        avg_conceded_recent = _safe_mean(st.goals_conceded, 0.0)
        snapshot_rows.append(
            {
                "team": team,
                "elo": round(st.elo, 4),
                "elo_trend": round(st.elo - st.elo_history[0], 4) if st.elo_history else 0.0,
                "form": float(sum(st.points)),
                "avg_goals_scored_recent": avg_scored_recent,
                "avg_goals_conceded_recent": avg_conceded_recent,
                "home_avg_scored_recent": _safe_mean(st.home_scored, avg_scored_recent),
                "home_avg_conceded_recent": _safe_mean(st.home_conceded, avg_conceded_recent),
                "away_avg_scored_recent": _safe_mean(st.away_scored, avg_scored_recent),
                "away_avg_conceded_recent": _safe_mean(st.away_conceded, avg_conceded_recent),
                "matches_played": st.matches_played,
                "wins": st.wins,
                "draws": st.draws,
                "losses": st.losses,
                "win_rate": round(st.wins / max(1, st.matches_played), 4),
                "goals_for": st.total_gf,
                "goals_against": st.total_ga,
                "avg_goals_scored_all": st.total_gf / max(1, st.matches_played),
                "avg_goals_conceded_all": st.total_ga / max(1, st.matches_played),
                "first_match_date": st.first_match_date,
                "last_match_date": st.last_match_date,
            }
        )

    snapshots_df = (
        pd.DataFrame(snapshot_rows)
        .sort_values("elo", ascending=False)
        .reset_index(drop=True)
    )
    snapshots_df.insert(0, "rank", snapshots_df.index + 1)
    return features_df, snapshots_df


def build_matchup_feature_row(
    team_a: str,
    team_b: str,
    neutral: bool,
    snapshots_df: pd.DataFrame,
    clean_matches_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build an inference feature vector using the exact same feature schema as training."""
    snap_lookup = snapshots_df.set_index("team")
    if team_a not in snap_lookup.index:
        raise ValueError(f"Team '{team_a}' not found in team snapshots.")
    if team_b not in snap_lookup.index:
        raise ValueError(f"Team '{team_b}' not found in team snapshots.")

    sa = snap_lookup.loc[team_a]
    sb = snap_lookup.loc[team_b]

    h2h = clean_matches_df[
        ((clean_matches_df["home_team"] == team_a) & (clean_matches_df["away_team"] == team_b))
        | ((clean_matches_df["home_team"] == team_b) & (clean_matches_df["away_team"] == team_a))
    ]
    h2h_a_wins = int(
        ((h2h["home_team"] == team_a) & (h2h["result"] == 0)).sum()
        + ((h2h["away_team"] == team_a) & (h2h["result"] == 2)).sum()
    )
    h2h_b_wins = int(
        ((h2h["home_team"] == team_b) & (h2h["result"] == 0)).sum()
        + ((h2h["away_team"] == team_b) & (h2h["result"] == 2)).sum()
    )
    h2h_draws = int((h2h["result"] == 1).sum())

    # Construct lightweight _TeamState objects from snapshots so the exact shared function runs
    def _state_from_snap(row: pd.Series) -> _TeamState:
        st = _TeamState(
            elo=float(row["elo"]),
            matches_played=int(row["matches_played"]),
        )
        st.elo_history.append(float(row["elo"]) - float(row["elo_trend"]))
        st.points.append(float(row["form"]))
        st.goals_scored.append(float(row["avg_goals_scored_recent"]))
        st.goals_conceded.append(float(row["avg_goals_conceded_recent"]))
        st.home_scored.append(float(row["home_avg_scored_recent"]))
        st.home_conceded.append(float(row["home_avg_conceded_recent"]))
        st.away_scored.append(float(row["away_avg_scored_recent"]))
        st.away_conceded.append(float(row["away_avg_conceded_recent"]))
        return st

    feats = compute_features_from_states(
        home_state=_state_from_snap(sa),
        away_state=_state_from_snap(sb),
        h2h_home_wins=h2h_a_wins,
        h2h_away_wins=h2h_b_wins,
        h2h_draws=h2h_draws,
        neutral=neutral,
    )
    feature_df = pd.DataFrame([{col: feats[col] for col in FEATURE_COLUMNS}])
    meta = {
        "h2h_total": int(len(h2h)),
        "h2h_team_a_wins": h2h_a_wins,
        "h2h_team_b_wins": h2h_b_wins,
        "h2h_draws": h2h_draws,
        "team_a_matches": int(sa["matches_played"]),
        "team_b_matches": int(sb["matches_played"]),
    }
    return feature_df, meta


def compute_recency_weights(
    dates: pd.Series,
    reference_date: pd.Timestamp | str | None = None,
    decay_rate: float = RECENCY_DECAY_RATE,
) -> np.ndarray:
    """Compute leak-free recency sample weights anchored to a training reference date."""
    parsed = pd.to_datetime(dates)
    ref = pd.to_datetime(reference_date) if reference_date is not None else parsed.max()
    age_years = np.maximum(0.0, (ref - parsed).dt.days.to_numpy(dtype=float) / 365.25)
    weights = 1.0 / (1.0 + decay_rate * age_years)
    return weights.astype(float)


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_data_pipeline(
    raw_path: Path | None = None,
    save: bool = True,
    source: str = "local",
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run the full raw -> clean -> time-aware feature pipeline and optionally persist outputs."""
    raw_df = load_raw_results(raw_path)
    clean_df, summary = clean_results(raw_df)
    features_df, snapshots_df = build_time_aware_features(clean_df)

    if features_df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Generated feature matrix contains NaN values.")

    if save:
        dest_dir = output_dir or PROCESSED_DATA_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)
        clean_path = dest_dir / CLEAN_MATCHES_PATH.name
        features_path = dest_dir / FEATURES_DATA_PATH.name
        snapshots_path = dest_dir / TEAM_SNAPSHOTS_PATH.name
        manifest_path = dest_dir / DATA_MANIFEST_PATH.name

        _atomic_write_csv(clean_df, clean_path)
        _atomic_write_csv(features_df, features_path)
        _atomic_write_csv(snapshots_df, snapshots_path)
        manifest = {
            "source": source,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "feature_columns": FEATURE_COLUMNS,
            "outputs": {
                "clean_matches": "data/processed/matches_clean.csv",
                "features": "data/processed/matches_features.csv",
                "team_snapshots": "data/processed/team_snapshots.csv",
            },
        }
        _atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
        logger.info("Saved processed datasets and manifest to %s", dest_dir)

    return clean_df, features_df, snapshots_df, summary
