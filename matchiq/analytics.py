"""Date-aware Team Analytics and Head-to-Head Engine for MatchIQ."""

from __future__ import annotations

from typing import Any

import pandas as pd

from matchiq.config import CLEAN_MATCHES_PATH, ELO_INITIAL, ELO_K, FEATURES_DATA_PATH, TEAM_SNAPSHOTS_PATH
from matchiq.data_pipeline import resolve_team_name

UNAVAILABLE_METRICS: list[str] = [
    "possession",
    "shots",
    "shots_on_target",
    "actual_match_xg",
    "cards",
    "corners",
]


def _compute_split_stats(sub_df: pd.DataFrame, team: str) -> dict[str, Any]:
    n = int(len(sub_df))
    if n == 0:
        return {
            "matches": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "win_pct": 0.0,
            "goals_for": 0,
            "goals_against": 0,
            "avg_gf": 0.0,
            "avg_ga": 0.0,
        }
    is_home = sub_df["home_team"] == team
    gf = sub_df["home_score"].where(is_home, sub_df["away_score"]).astype(int)
    ga = sub_df["away_score"].where(is_home, sub_df["home_score"]).astype(int)
    wins = int((gf > ga).sum())
    draws = int((gf == ga).sum())
    losses = int((gf < ga).sum())
    return {
        "matches": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_pct": round(100.0 * wins / n, 2),
        "goals_for": int(gf.sum()),
        "goals_against": int(ga.sum()),
        "avg_gf": round(float(gf.mean()), 2),
        "avg_ga": round(float(ga.mean()), 2),
    }


class TeamAnalyticsEngine:
    """Computes date-aware national team performance analytics and H2H records."""

    def __init__(
        self,
        clean_matches_df: pd.DataFrame | None = None,
        snapshots_df: pd.DataFrame | None = None,
        features_df: pd.DataFrame | None = None,
    ) -> None:
        if clean_matches_df is not None:
            self.matches_df = clean_matches_df.copy()
        else:
            self.matches_df = pd.read_csv(CLEAN_MATCHES_PATH)
        self.matches_df["date"] = pd.to_datetime(self.matches_df["date"])
        self.matches_df = self.matches_df.sort_values(
            ["date", "home_team", "away_team"], kind="mergesort"
        ).reset_index(drop=True)

        self.snapshots_df = (
            snapshots_df.copy() if snapshots_df is not None else pd.read_csv(TEAM_SNAPSHOTS_PATH)
        )
        if features_df is not None:
            self.features_df = features_df.copy()
            self.features_df["date"] = pd.to_datetime(self.features_df["date"])
        elif FEATURES_DATA_PATH.exists():
            self.features_df = pd.read_csv(FEATURES_DATA_PATH)
            self.features_df["date"] = pd.to_datetime(self.features_df["date"])
        else:
            self.features_df = None

        self.known_teams = sorted(self.snapshots_df["team"].astype(str).tolist())

    def get_supported_teams(self, min_matches: int = 1) -> list[str]:
        """Return teams sorted by Elo descending (or alphabetical) meeting minimum match count."""
        filtered = self.snapshots_df[self.snapshots_df["matches_played"] >= min_matches]
        return sorted(filtered["team"].astype(str).tolist())

    def _elo_as_of(self, team: str, as_of_date: pd.Timestamp) -> float:
        """Compute a team's post-match Elo strictly before as_of_date."""
        sub = self.matches_df[self.matches_df["date"] < as_of_date]
        ratings: dict[str, float] = {}
        for row in sub.itertuples(index=False):
            h, a = row.home_team, row.away_team
            he = ratings.get(h, ELO_INITIAL)
            ae = ratings.get(a, ELO_INITIAL)
            exp_h = 1.0 / (1.0 + 10.0 ** ((ae - he) / 400.0))
            act_h = 1.0 if row.result == 0 else (0.0 if row.result == 2 else 0.5)
            ratings[h] = he + ELO_K * (act_h - exp_h)
            ratings[a] = ae + ELO_K * ((1.0 - act_h) - (1.0 - exp_h))
        return round(float(ratings.get(team, ELO_INITIAL)), 2)

    def get_team_profile(
        self,
        team_name: str,
        as_of_date: str | pd.Timestamp | None = None,
    ) -> dict[str, Any]:
        """Calculate date-aware team performance statistics and historical trends."""
        team = resolve_team_name(team_name, self.known_teams)
        cutoff = pd.to_datetime(as_of_date) if as_of_date is not None else None

        df = self.matches_df
        if cutoff is not None:
            df = df[df["date"] < cutoff]

        team_matches = df[(df["home_team"] == team) | (df["away_team"] == team)].copy()
        overall = _compute_split_stats(team_matches, team)

        home_non_neutral = team_matches[(team_matches["home_team"] == team) & (team_matches["neutral"] == 0)]
        away_non_neutral = team_matches[(team_matches["away_team"] == team) & (team_matches["neutral"] == 0)]
        neutral_matches = team_matches[team_matches["neutral"] == 1]

        # Recent form (last 5 and last 10)
        last_10_df = team_matches.tail(10)
        recent_records = []
        for row in last_10_df.itertuples(index=False):
            is_home = row.home_team == team
            gf = int(row.home_score if is_home else row.away_score)
            ga = int(row.away_score if is_home else row.home_score)
            opp = row.away_team if is_home else row.home_team
            outcome = "W" if gf > ga else ("D" if gf == ga else "L")
            pts = 3 if gf > ga else (1 if gf == ga else 0)
            recent_records.append(
                {
                    "date": row.date.strftime("%Y-%m-%d"),
                    "opponent": opp,
                    "venue": "Neutral" if int(row.neutral) == 1 else ("Home" if is_home else "Away"),
                    "goals_for": gf,
                    "goals_against": ga,
                    "outcome": outcome,
                    "points": pts,
                    "tournament": row.tournament,
                }
            )

        last_5 = recent_records[-5:]
        form_points = sum(r["points"] for r in last_5)
        form_string = "-".join(r["outcome"] for r in last_5) if last_5 else "N/A"

        # Yearly trend
        yearly_trend = []
        if not team_matches.empty:
            tm = team_matches.copy()
            tm["year"] = tm["date"].dt.year
            is_h = tm["home_team"] == team
            tm["gf"] = tm["home_score"].where(is_h, tm["away_score"]).astype(int)
            tm["ga"] = tm["away_score"].where(is_h, tm["home_score"]).astype(int)
            tm["win"] = (tm["gf"] > tm["ga"]).astype(int)
            tm["draw"] = (tm["gf"] == tm["ga"]).astype(int)
            tm["loss"] = (tm["gf"] < tm["ga"]).astype(int)
            grouped = tm.groupby("year", as_index=False).agg(
                matches=("gf", "count"),
                wins=("win", "sum"),
                draws=("draw", "sum"),
                losses=("loss", "sum"),
                avg_gf=("gf", "mean"),
                avg_ga=("ga", "mean"),
            )
            for g in grouped.itertuples(index=False):
                yearly_trend.append(
                    {
                        "year": int(g.year),
                        "matches": int(g.matches),
                        "wins": int(g.wins),
                        "draws": int(g.draws),
                        "losses": int(g.losses),
                        "win_pct": round(100.0 * g.wins / g.matches, 2),
                        "avg_gf": round(float(g.avg_gf), 2),
                        "avg_ga": round(float(g.avg_ga), 2),
                    }
                )

        # Elo rating & trajectory (using pre-match Elo from features_df if available, else snapshot)
        snap_row = self.snapshots_df[self.snapshots_df["team"] == team].iloc[0]
        if cutoff is None:
            current_elo = round(float(snap_row["elo"]), 2)
            rank = int(snap_row["rank"])
        else:
            current_elo = self._elo_as_of(team, cutoff)
            rank = None

        elo_trajectory = []
        if self.features_df is not None:
            fdf = self.features_df
            if cutoff is not None:
                fdf = fdf[fdf["date"] < cutoff]
            t_fdf = fdf[(fdf["home_team"] == team) | (fdf["away_team"] == team)]
            for row in t_fdf.itertuples(index=False):
                is_h = row.home_team == team
                elo_trajectory.append(
                    {
                        "date": row.date.strftime("%Y-%m-%d"),
                        "elo": round(float(row.home_elo if is_h else row.away_elo), 2),
                        "opponent": row.away_team if is_h else row.home_team,
                    }
                )
            if cutoff is None and not t_fdf.empty:
                elo_trajectory.append(
                    {
                        "date": str(snap_row["last_match_date"]),
                        "elo": current_elo,
                        "opponent": "Latest",
                    }
                )

        return {
            "team": team,
            "as_of_date": cutoff.strftime("%Y-%m-%d") if cutoff is not None else "latest",
            "elo_rating": current_elo,
            "rank": rank,
            "matches_played": overall["matches"],
            "wins": overall["wins"],
            "draws": overall["draws"],
            "losses": overall["losses"],
            "win_percentage": overall["win_pct"],
            "goals_scored": overall["goals_for"],
            "goals_conceded": overall["goals_against"],
            "avg_goals_scored": overall["avg_gf"],
            "avg_goals_conceded": overall["avg_ga"],
            "recent_form": {
                "points_last_5": form_points,
                "max_points": len(last_5) * 3,
                "form_string": form_string,
                "recent_matches": list(reversed(recent_records)),
            },
            "splits": {
                "home": _compute_split_stats(home_non_neutral, team),
                "away": _compute_split_stats(away_non_neutral, team),
                "neutral": _compute_split_stats(neutral_matches, team),
            },
            "yearly_trend": yearly_trend,
            "elo_trajectory": elo_trajectory,
            "unavailable_metrics": UNAVAILABLE_METRICS,
        }

    def get_head_to_head(
        self,
        team_a: str,
        team_b: str,
        as_of_date: str | pd.Timestamp | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Calculate date-aware head-to-head statistics between two national teams."""
        ra = resolve_team_name(team_a, self.known_teams)
        rb = resolve_team_name(team_b, self.known_teams)
        if ra == rb:
            raise ValueError(f"Head-to-head requires two distinct teams, got '{ra}'.")

        df = self.matches_df
        if as_of_date is not None:
            cutoff = pd.to_datetime(as_of_date)
            df = df[df["date"] < cutoff]

        h2h = df[
            ((df["home_team"] == ra) & (df["away_team"] == rb))
            | ((df["home_team"] == rb) & (df["away_team"] == ra))
        ].copy()

        total = int(len(h2h))
        if total == 0:
            return {
                "team_a": ra,
                "team_b": rb,
                "total_meetings": 0,
                "team_a_wins": 0,
                "team_b_wins": 0,
                "draws": 0,
                "team_a_goals": 0,
                "team_b_goals": 0,
                "avg_goals_per_meeting": 0.0,
                "recent_meetings": [],
            }

        is_a_home = h2h["home_team"] == ra
        a_goals = h2h["home_score"].where(is_a_home, h2h["away_score"]).astype(int)
        b_goals = h2h["away_score"].where(is_a_home, h2h["home_score"]).astype(int)

        a_wins = int((a_goals > b_goals).sum())
        b_wins = int((b_goals > a_goals).sum())
        draws = int((a_goals == b_goals).sum())
        total_a_goals = int(a_goals.sum())
        total_b_goals = int(b_goals.sum())

        recent_df = h2h.sort_values("date", ascending=False).head(limit)
        recent_meetings = [
            {
                "date": r.date.strftime("%Y-%m-%d"),
                "home_team": r.home_team,
                "away_team": r.away_team,
                "home_score": int(r.home_score),
                "away_score": int(r.away_score),
                "tournament": r.tournament,
                "neutral": bool(int(r.neutral)),
            }
            for r in recent_df.itertuples(index=False)
        ]

        return {
            "team_a": ra,
            "team_b": rb,
            "total_meetings": total,
            "team_a_wins": a_wins,
            "team_b_wins": b_wins,
            "draws": draws,
            "team_a_goals": total_a_goals,
            "team_b_goals": total_b_goals,
            "avg_goals_per_meeting": round((total_a_goals + total_b_goals) / total, 2),
            "recent_meetings": recent_meetings,
        }
