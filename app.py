"""MatchIQ — International Football Analytics & Match Prediction Platform."""

from __future__ import annotations

import html
import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from matchiq.analytics import TeamAnalyticsEngine
from matchiq.config import DATA_MANIFEST_PATH, EVALUATION_REPORT_PATH, MODEL_METADATA_PATH
from matchiq.predictor import MatchPredictionEngine

st.set_page_config(
    page_title="MatchIQ | International Football Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #0f1c33 0%, #070b14 55%);
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .mq-hero {
        background: linear-gradient(135deg, #0d1729 0%, #111f38 100%);
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .mq-brand {
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .mq-accent {
        color: #10b981;
    }
    .mq-sub {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: 0.25rem;
    }
    .mq-card {
        background: #0e1729;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
        min-height: 138px;
    }
    .mq-kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
    }
    .mq-kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.15rem;
    }
    .mq-kpi-sub {
        font-size: 0.82rem;
        color: #10b981;
        margin-top: 0.15rem;
    }
    .mq-prob-bar {
        display: flex;
        height: 36px;
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
        margin: 0.75rem 0 0.5rem 0;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .mq-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading MatchIQ models and historical database...")
def load_resources() -> tuple[MatchPredictionEngine, TeamAnalyticsEngine, dict[str, Any], dict[str, Any], dict[str, Any]]:
    engine = MatchPredictionEngine()
    analytics = TeamAnalyticsEngine(
        clean_matches_df=engine.clean_matches_df,
        snapshots_df=engine.snapshots_df,
    )
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8")) if MODEL_METADATA_PATH.exists() else {}
    eval_report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8")) if EVALUATION_REPORT_PATH.exists() else {}
    manifest = json.loads(DATA_MANIFEST_PATH.read_text(encoding="utf-8")) if DATA_MANIFEST_PATH.exists() else {}
    return engine, analytics, metadata, eval_report, manifest


def _plotly_dark_layout(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.02, y=0.97, font=dict(size=14, color="#e2e8f0")),
        paper_bgcolor="#0e1729",
        plot_bgcolor="#0e1729",
        font=dict(color="#cbd5e1", size=12),
        height=height,
        margin=dict(l=35, r=20, t=58, b=66),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    return fig


def render_probability_bar(team_a: str, team_b: str, p_a: float, p_d: float, p_b: float) -> None:
    wa = max(p_a * 100, 6.0)
    wd = max(p_d * 100, 6.0)
    wb = max(p_b * 100, 6.0)
    total = wa + wd + wb
    wa, wd, wb = wa / total * 100, wd / total * 100, wb / total * 100
    # Ensure displayed rounded percentages sum cleanly to 100.0%
    pct_a = round(p_a * 100, 1)
    pct_d = round(p_d * 100, 1)
    pct_b = round(100.0 - pct_a - pct_d, 1)
    safe_a = html.escape(team_a)
    safe_b = html.escape(team_b)
    lbl_a = f"{safe_a} {pct_a:.1f}%" if pct_a >= 14.0 else f"{pct_a:.1f}%"
    lbl_d = f"Draw {pct_d:.1f}%" if pct_d >= 12.0 else f"{pct_d:.1f}%"
    lbl_b = f"{safe_b} {pct_b:.1f}%" if pct_b >= 14.0 else f"{pct_b:.1f}%"
    bar_html = f"""
    <div style="display:flex;justify-content:space-between;font-size:0.86rem;color:#cbd5e1;margin-top:0.5rem;">
        <span><strong style="color:#10b981;">{safe_a}</strong> {pct_a:.1f}%</span>
        <span><strong>Draw</strong> {pct_d:.1f}%</span>
        <span><strong style="color:#38bdf8;">{safe_b}</strong> {pct_b:.1f}%</span>
    </div>
    <div class="mq-prob-bar">
        <div style="width:{wa:.2f}%;background:#10b981;color:#04120c;display:flex;align-items:center;justify-content:center;white-space:nowrap;overflow:hidden;padding:0 4px;">
            {lbl_a}
        </div>
        <div style="width:{wd:.2f}%;background:#475569;color:#f8fafc;display:flex;align-items:center;justify-content:center;white-space:nowrap;overflow:hidden;padding:0 4px;">
            {lbl_d}
        </div>
        <div style="width:{wb:.2f}%;background:#38bdf8;color:#04121c;display:flex;align-items:center;justify-content:center;white-space:nowrap;overflow:hidden;padding:0 4px;">
            {lbl_b}
        </div>
    </div>
    """
    st.markdown(bar_html, unsafe_allow_html=True)


def main() -> None:
    try:
        engine, analytics, metadata, eval_report, manifest = load_resources()
    except Exception as exc:
        st.error(f"Failed to initialize MatchIQ resources: {exc}")
        st.stop()

    data_summary = manifest.get("summary", {})
    reg_counts = engine.registry.summary_counts()

    st.markdown(
        f"""
        <div class="mq-hero">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <h1 class="mq-brand">Match<span class="mq-accent">IQ</span></h1>
                    <div class="mq-sub">
                        International Football Analytics &amp; Match Prediction Platform ·
                        Senior Men's Internationals ({data_summary.get('date_min', '1872')} to {data_summary.get('date_max', '2026')} ·
                        {reg_counts['active_fifa']} FIFA Members / {reg_counts['total_teams']} Total Dataset Teams)
                    </div>
                </div>
                <span class="mq-badge">Model v{metadata.get('version', '2.0.0')} · Calibrated Dixon-Coles + ML</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # A. HOME / MATCH CENTER
    include_extended = st.toggle(
        "Include Non-FIFA, Regional & Historical Teams",
        value=False,
        help="Default prioritizes the 211 verified FIFA Member Associations. Enable to include non-FIFA selections and defunct historical teams.",
    )
    teams_selectable = engine.registry.get_selectable_teams(
        include_non_fifa=include_extended,
        include_defunct=include_extended,
        min_matches=0 if include_extended else 10,
    )
    default_a = teams_selectable.index("Spain") if "Spain" in teams_selectable else 0
    default_b = teams_selectable.index("Germany") if "Germany" in teams_selectable else min(1, len(teams_selectable) - 1)

    with st.form("match_center_form"):
        col1, col2, col3, col4 = st.columns([3, 3, 2, 2])
        with col1:
            team_a = st.selectbox("Home / First Team", options=teams_selectable, index=default_a)
        with col2:
            team_b = st.selectbox("Away / Second Team", options=teams_selectable, index=default_b)
        with col3:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            neutral = st.toggle("Neutral Venue", value=False)
        with col4:
            st.markdown("<div style='height:1.45rem'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Predict Match", type="primary", width="stretch")

    if "selected_match" not in st.session_state:
        st.session_state["selected_match"] = (team_a, team_b, neutral)
    if submitted:
        st.session_state["selected_match"] = (team_a, team_b, neutral)

    sel_a, sel_b, sel_neutral = st.session_state["selected_match"]
    if sel_a == sel_b:
        st.warning("Please select two different national teams to generate a match prediction.")
        st.stop()

    try:
        with st.spinner("Computing pre-match probabilities, expected goals, and team analytics..."):
            pred = engine.predict_match(sel_a, sel_b, neutral=sel_neutral)
            prof_a = analytics.get_team_profile(sel_a)
            prof_b = analytics.get_team_profile(sel_b)
            h2h = analytics.get_head_to_head(sel_a, sel_b, limit=10)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    for warn in pred["data_availability"]["warnings"]:
        st.info(warn)

    tabs = st.tabs(
        [
            "Match Prediction",
            "Team Comparison",
            "Head-to-Head",
            "Performance Analytics",
            "Model Information",
        ]
    )

    # B. MATCH PREDICTION
    with tabs[0]:
        probs = pred["probabilities"]
        xg = pred["expected_goals"]
        top_score = pred["most_likely_scoreline"]
        venue_label = "Neutral Venue" if sel_neutral else f"Home Advantage: {sel_a}"

        st.markdown(f"### {sel_a} vs {sel_b} · `{venue_label}`")
        render_probability_bar(sel_a, sel_b, probs["team_a_win"], probs["draw"], probs["team_b_win"])
        st.caption(
            f"Calibrated 3-way probabilities sum to 100.0% and match the scoreline matrix below. "
            f"The draw decision multiplier ({pred['decision_rule']['draw_decision_multiplier']:.2f}x) only guides discrete Draw classification calls and does not alter calibrated probabilities."
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            highest_lbl = pred["highest_probability_outcome"]
            draw_call = pred["draw_adjusted_outcome"]
            mult = pred["decision_rule"]["draw_decision_multiplier"]
            call_note = (
                f"Draw-adjusted call: {html.escape(draw_call)} (mult {mult:.2f}x)"
                if draw_call != highest_lbl
                else f"Confidence: {pred['confidence']['level']} (margin {pred['confidence']['probability_margin']*100:.1f}%)"
            )
            st.markdown(
                f"<div class='mq-card'><div class='mq-kpi-label'>Most Likely Outcome (Prob.)</div>"
                f"<div class='mq-kpi-value'>{html.escape(highest_lbl)}</div>"
                f"<div class='mq-kpi-sub'>{call_note}</div></div>",
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"<div class='mq-card'><div class='mq-kpi-label'>Expected Goals (xG)</div>"
                f"<div class='mq-kpi-value'>{xg['team_a']:.2f} – {xg['team_b']:.2f}</div>"
                f"<div class='mq-kpi-sub'>{sel_a} vs {sel_b}</div></div>",
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"<div class='mq-card'><div class='mq-kpi-label'>Most Likely Scoreline</div>"
                f"<div class='mq-kpi-value'>{top_score['scoreline']}</div>"
                f"<div class='mq-kpi-sub'>{top_score['probability']*100:.1f}% probability</div></div>",
                unsafe_allow_html=True,
            )
        with k4:
            mk = pred["markets"]
            st.markdown(
                f"<div class='mq-card'><div class='mq-kpi-label'>Goal Markets</div>"
                f"<div class='mq-kpi-value'>O2.5: {mk['over_2_5']*100:.1f}%</div>"
                f"<div class='mq-kpi-sub'>BTTS Yes: {mk['btts_yes']*100:.1f}% · O1.5: {mk['over_1_5']*100:.1f}%</div></div>",
                unsafe_allow_html=True,
            )

        c_left, c_right = st.columns([1.05, 1.25])
        with c_left:
            st.subheader("Top 5 Scoreline Predictions")
            top5_df = pd.DataFrame(pred["top_scorelines"])
            top5_rev = top5_df.iloc[::-1].reset_index(drop=True)
            fig_top = go.Figure(
                go.Bar(
                    x=top5_rev["probability"] * 100,
                    y=[f"{sel_a} {r['scoreline']} {sel_b}" for _, r in top5_rev.iterrows()],
                    orientation="h",
                    marker_color="#10b981",
                    text=[f"{p*100:.1f}%" for p in top5_rev["probability"]],
                    textposition="outside",
                )
            )
            fig_top.update_yaxes(title="")
            fig_top.update_xaxes(title="Probability (%)", range=[0, max(top5_df["probability"] * 100) * 1.25])
            st.plotly_chart(_plotly_dark_layout(fig_top, "Most Probable Exact Scores", height=320), width="stretch")

            st.subheader("Key Prediction Drivers")
            for note in pred["explanation"]:
                st.markdown(f"- {note}")

        with c_right:
            st.subheader("Scoreline Probability Matrix (0–5 Goals)")
            mat = np.array(pred["scoreline_matrix"])[:6, :6] * 100.0
            fig_heat = go.Figure(
                go.Heatmap(
                    z=mat,
                    x=[f"{sel_b} {i}" for i in range(6)],
                    y=[f"{sel_a} {i}" for i in range(6)],
                    colorscale=[[0.0, "#0b1322"], [0.5, "#065f46"], [1.0, "#10b981"]],
                    text=np.round(mat, 1),
                    texttemplate="%{text}%",
                    hovertemplate="%{y} vs %{x}: %{z:.2f}%<extra></extra>",
                )
            )
            fig_heat.update_yaxes(autorange="reversed")
            st.plotly_chart(_plotly_dark_layout(fig_heat, "Joint Scoreline Distribution (%)", height=420), width="stretch")

    # C. TEAM COMPARISON
    with tabs[1]:
        st.subheader("Strength, Form & Venue Splits")
        comp_rows = [
            {"Metric": "Global Elo Rating", sel_a: f"{prof_a['elo_rating']:.1f} (#{prof_a['rank']})", sel_b: f"{prof_b['elo_rating']:.1f} (#{prof_b['rank']})"},
            {"Metric": "Matches Played", sel_a: str(prof_a["matches_played"]), sel_b: str(prof_b["matches_played"])},
            {"Metric": "Overall Win Rate", sel_a: f"{prof_a['win_percentage']:.1f}%", sel_b: f"{prof_b['win_percentage']:.1f}%"},
            {"Metric": "Recent Form (Last 5)", sel_a: f"{prof_a['recent_form']['form_string']} ({prof_a['recent_form']['points_last_5']}/{prof_a['recent_form']['max_points']} pts)", sel_b: f"{prof_b['recent_form']['form_string']} ({prof_b['recent_form']['points_last_5']}/{prof_b['recent_form']['max_points']} pts)"},
            {"Metric": "Avg Goals Scored (All-Time)", sel_a: f"{prof_a['avg_goals_scored']:.2f}", sel_b: f"{prof_b['avg_goals_scored']:.2f}"},
            {"Metric": "Avg Goals Conceded (All-Time)", sel_a: f"{prof_a['avg_goals_conceded']:.2f}", sel_b: f"{prof_b['avg_goals_conceded']:.2f}"},
            {"Metric": "Recent Goals Scored / Match", sel_a: f"{pred['team_a_stats']['avg_goals_scored_recent']:.2f}", sel_b: f"{pred['team_b_stats']['avg_goals_scored_recent']:.2f}"},
            {"Metric": "Recent Goals Conceded / Match", sel_a: f"{pred['team_a_stats']['avg_goals_conceded_recent']:.2f}", sel_b: f"{pred['team_b_stats']['avg_goals_conceded_recent']:.2f}"},
            {"Metric": "Home Win % (Non-Neutral)", sel_a: f"{prof_a['splits']['home']['win_pct']:.1f}% ({prof_a['splits']['home']['matches']} m)", sel_b: f"{prof_b['splits']['home']['win_pct']:.1f}% ({prof_b['splits']['home']['matches']} m)"},
            {"Metric": "Away Win % (Non-Neutral)", sel_a: f"{prof_a['splits']['away']['win_pct']:.1f}% ({prof_a['splits']['away']['matches']} m)", sel_b: f"{prof_b['splits']['away']['win_pct']:.1f}% ({prof_b['splits']['away']['matches']} m)"},
            {"Metric": "Neutral Venue Win %", sel_a: f"{prof_a['splits']['neutral']['win_pct']:.1f}% ({prof_a['splits']['neutral']['matches']} m)", sel_b: f"{prof_b['splits']['neutral']['win_pct']:.1f}% ({prof_b['splits']['neutral']['matches']} m)"},
        ]
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True, height=425)

        c1, c2 = st.columns(2)
        with c1:
            metrics_labels = ["Recent GF", "Recent GA", "All-Time GF", "All-Time GA"]
            fig_g = go.Figure(
                data=[
                    go.Bar(
                        name=sel_a,
                        x=metrics_labels,
                        y=[
                            pred["team_a_stats"]["avg_goals_scored_recent"],
                            pred["team_a_stats"]["avg_goals_conceded_recent"],
                            prof_a["avg_goals_scored"],
                            prof_a["avg_goals_conceded"],
                        ],
                        marker_color="#10b981",
                    ),
                    go.Bar(
                        name=sel_b,
                        x=metrics_labels,
                        y=[
                            pred["team_b_stats"]["avg_goals_scored_recent"],
                            pred["team_b_stats"]["avg_goals_conceded_recent"],
                            prof_b["avg_goals_scored"],
                            prof_b["avg_goals_conceded"],
                        ],
                        marker_color="#38bdf8",
                    ),
                ]
            )
            fig_g.update_layout(barmode="group")
            st.plotly_chart(_plotly_dark_layout(fig_g, "Goals Scored & Conceded Comparison", height=340), width="stretch")

        with c2:
            venue_labels = ["Home", "Away", "Neutral"]
            fig_v = go.Figure(
                data=[
                    go.Bar(
                        name=sel_a,
                        x=venue_labels,
                        y=[prof_a["splits"][k]["win_pct"] for k in ("home", "away", "neutral")],
                        marker_color="#10b981",
                    ),
                    go.Bar(
                        name=sel_b,
                        x=venue_labels,
                        y=[prof_b["splits"][k]["win_pct"] for k in ("home", "away", "neutral")],
                        marker_color="#38bdf8",
                    ),
                ]
            )
            fig_v.update_layout(barmode="group")
            fig_v.update_yaxes(title="Win Rate (%)")
            st.plotly_chart(_plotly_dark_layout(fig_v, "Venue Win Percentage Comparison", height=340), width="stretch")

    # D. HEAD-TO-HEAD
    with tabs[2]:
        st.subheader(f"Historical Head-to-Head: {sel_a} vs {sel_b}")
        if h2h["total_meetings"] == 0:
            st.info(f"No recorded international matches between {sel_a} and {sel_b} in the dataset.")
        else:
            h1, h2, h3, h4, h5 = st.columns(5)
            h1.metric("Total Meetings", h2h["total_meetings"])
            h2.metric(f"{sel_a} Wins", h2h["team_a_wins"])
            h3.metric("Draws", h2h["draws"])
            h4.metric(f"{sel_b} Wins", h2h["team_b_wins"])
            h5.metric("Avg Goals / Match", f"{h2h['avg_goals_per_meeting']:.2f}")

            c_left, c_right = st.columns([1, 1.5])
            with c_left:
                fig_h2h = go.Figure(
                    go.Bar(
                        x=[f"{sel_a} Wins", "Draws", f"{sel_b} Wins"],
                        y=[h2h["team_a_wins"], h2h["draws"], h2h["team_b_wins"]],
                        marker_color=["#10b981", "#64748b", "#38bdf8"],
                        text=[h2h["team_a_wins"], h2h["draws"], h2h["team_b_wins"]],
                        textposition="auto",
                    )
                )
                st.plotly_chart(_plotly_dark_layout(fig_h2h, "H2H Outcome Split", height=320), width="stretch")
            with c_right:
                st.markdown("**Most Recent Meetings**")
                h2h_tbl = pd.DataFrame(h2h["recent_meetings"])
                h2h_display = pd.DataFrame(
                    {
                        "Date": h2h_tbl["date"],
                        "Matchup": h2h_tbl["home_team"] + " " + h2h_tbl["home_score"].astype(str) + "–" + h2h_tbl["away_score"].astype(str) + " " + h2h_tbl["away_team"],
                        "Tournament": h2h_tbl["tournament"],
                        "Neutral": h2h_tbl["neutral"].map({True: "Yes", False: "No"}),
                    }
                )
                st.dataframe(h2h_display, width="stretch", hide_index=True)

    # E. PERFORMANCE ANALYTICS
    with tabs[3]:
        st.subheader("Historical Elo, Form & Outcome Distributions")
        traj_a = pd.DataFrame(prof_a["elo_trajectory"])
        traj_b = pd.DataFrame(prof_b["elo_trajectory"])
        fig_elo = go.Figure()
        if not traj_a.empty:
            traj_a = traj_a[traj_a["date"] >= "1990-01-01"]
            fig_elo.add_trace(go.Scatter(x=traj_a["date"], y=traj_a["elo"], name=sel_a, line=dict(color="#10b981", width=2.2)))
        if not traj_b.empty:
            traj_b = traj_b[traj_b["date"] >= "1990-01-01"]
            fig_elo.add_trace(go.Scatter(x=traj_b["date"], y=traj_b["elo"], name=sel_b, line=dict(color="#38bdf8", width=2.2)))
        st.plotly_chart(_plotly_dark_layout(fig_elo, "Modern-Era Elo Rating Trajectory (1990–2026)", height=360), width="stretch")

        p1, p2 = st.columns(2)
        with p1:
            fig_wdl = go.Figure(
                data=[
                    go.Bar(name=sel_a, x=["Wins", "Draws", "Losses"], y=[prof_a["wins"], prof_a["draws"], prof_a["losses"]], marker_color="#10b981"),
                    go.Bar(name=sel_b, x=["Wins", "Draws", "Losses"], y=[prof_b["wins"], prof_b["draws"], prof_b["losses"]], marker_color="#38bdf8"),
                ]
            )
            fig_wdl.update_layout(barmode="group")
            st.plotly_chart(_plotly_dark_layout(fig_wdl, "All-Time Match Outcome Distribution", height=320), width="stretch")

        with p2:
            yr_a = pd.DataFrame(prof_a["yearly_trend"])
            yr_b = pd.DataFrame(prof_b["yearly_trend"])
            fig_yr = go.Figure()
            if not yr_a.empty:
                yr_a = yr_a[yr_a["year"] >= 2000]
                fig_yr.add_trace(go.Scatter(x=yr_a["year"], y=yr_a["win_pct"], name=f"{sel_a} Win%", mode="lines+markers", line=dict(color="#10b981")))
            if not yr_b.empty:
                yr_b = yr_b[yr_b["year"] >= 2000]
                fig_yr.add_trace(go.Scatter(x=yr_b["year"], y=yr_b["win_pct"], name=f"{sel_b} Win%", mode="lines+markers", line=dict(color="#38bdf8")))
            fig_yr.update_yaxes(title="Win Rate (%)")
            st.plotly_chart(_plotly_dark_layout(fig_yr, "Yearly Win-Rate Trend (2000–2026)", height=320), width="stretch")

        def _format_recent_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
            df_r = pd.DataFrame(rows)
            if df_r.empty:
                return df_r
            return pd.DataFrame(
                {
                    "Date": df_r["date"],
                    "Opponent": df_r["opponent"],
                    "Score": df_r["goals_for"].astype(str) + "–" + df_r["goals_against"].astype(str),
                    "Res": df_r["outcome"],
                    "Venue": df_r["venue"],
                }
            )

        r1, r2 = st.columns(2)
        with r1:
            st.markdown(f"**{sel_a} — Last 10 Matches**")
            st.dataframe(_format_recent_table(prof_a["recent_form"]["recent_matches"]), width="stretch", hide_index=True)
        with r2:
            st.markdown(f"**{sel_b} — Last 10 Matches**")
            st.dataframe(_format_recent_table(prof_b["recent_form"]["recent_matches"]), width="stretch", hide_index=True)

        st.caption(
            "Data availability note: MatchIQ displays statistics supported by the historical results dataset "
            "(goals, scores, venues, tournaments). Match-level possession, shots, cards, corners, and historical actual xG "
            "are not recorded in the underlying dataset and are never fabricated."
        )

    # F. MODEL INFORMATION
    with tabs[4]:
        st.subheader("Architecture, Validation & Limitations")
        hm = metadata.get("holdout_metrics", {})
        splits = eval_report.get("data_splits", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Holdout Accuracy", f"{hm.get('accuracy', 0)*100:.2f}%", f"n={splits.get('test_n', 0)}")
        m2.metric("Macro F1", f"{hm.get('macro_f1', 0):.3f}", f"Draw Recall {hm.get('draw_recall', 0)*100:.1f}%")
        m3.metric("Log Loss", f"{hm.get('log_loss', 0):.4f}", f"ECE {hm.get('ece', 0):.4f}")
        m4.metric("Goals MAE (H / A)", f"{hm.get('home_goals_mae', 0):.3f} / {hm.get('away_goals_mae', 0):.3f}", "Poisson XGBoost")

        st.markdown(
            f"""
            **Prediction Methodology**
            - **Strictly Causal Feature Engineering**: Every historical match uses only prior Elo ratings (`K=20`), prior 5-match form, prior 10-match rolling goal rates, prior venue-specific rates, and prior head-to-head records.
            - **Outcome Classifier**: `{metadata.get('selected_classifier', 'hist_gradient_boosting')}` calibrated with Sigmoid scaling on chronological validation (`2022–2023`).
            - **Expected Goals & Scorelines**: Poisson `XGBRegressor` models predict home/away expected goals, mapped through a normalized Dixon-Coles matrix (`rho={metadata.get('dixon_coles_rho', 0.0)}`), blended coherently (`alpha={metadata.get('blend_alpha_dc', 0.75)}`), and evaluated on an untouched chronological holdout (`{splits.get('test_range', '2024–2026')}`, `n={splits.get('test_n', 0)}`).
            - **Known Limitations**: Does not model player injuries, lineups, tactical formations, match-day weather, or live tournament stakes beyond Elo/venue/form history; covers senior men's international matches only.
            """
        )

        if "classifier_comparison" in eval_report:
            comp_tbl = []
            for cname, res in eval_report["classifier_comparison"].items():
                tc = res["test_calibrated"]
                comp_tbl.append(
                    {
                        "Model": cname,
                        "Accuracy": tc["accuracy"],
                        "Macro F1": tc["macro_f1"],
                        "Draw Recall": tc["draw_recall"],
                        "Log Loss": tc["log_loss"],
                        "Brier Score": tc["brier_score"],
                        "ECE": tc["ece"],
                    }
                )
            st.markdown("**Chronological Holdout Model Benchmark (2024–2026, Calibrated)**")
            st.dataframe(pd.DataFrame(comp_tbl), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
