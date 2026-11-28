"""Milestone 8 release acceptance tests: team registry, probability separation, and path hygiene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matchiq.config import ROOT_DIR
from matchiq.predictor import MatchPredictionEngine
from matchiq.team_registry import DEFUNCT_HISTORICAL_TEAMS, FIFA_MEMBER_TEAMS, TeamRegistry


def test_team_registry_classification_counts() -> None:
    registry = TeamRegistry()
    counts = registry.summary_counts()
    assert len(FIFA_MEMBER_TEAMS) == 211
    assert len(DEFUNCT_HISTORICAL_TEAMS) == 9
    assert counts["active_fifa"] == 211
    assert counts["defunct_historical"] == 9
    assert counts["total_teams"] >= 336
    default_teams = registry.get_selectable_teams()
    assert len(default_teams) == 211
    all_teams = registry.get_selectable_teams(include_non_fifa=True, include_defunct=True, min_matches=0)
    assert len(all_teams) == counts["total_teams"]


def test_defunct_and_non_fifa_warnings_and_unsupported_error() -> None:
    engine = MatchPredictionEngine()
    res_defunct = engine.predict_match("Yugoslavia", "Spain", neutral=True)
    assert any("historical/defunct" in w for w in res_defunct["data_availability"]["warnings"])

    res_regional = engine.predict_match("Catalonia", "Spain", neutral=True)
    assert any("non-FIFA" in w for w in res_regional["data_availability"]["warnings"])

    with pytest.raises(ValueError, match="Unknown team"):
        engine.predict_match("Spain", "Narnia")


def test_probability_and_scoreline_matrix_consistency() -> None:
    engine = MatchPredictionEngine()
    res = engine.predict_match("Brazil", "Argentina", neutral=True)
    probs = res["probabilities"]
    assert probs["team_a_win"] + probs["draw"] + probs["team_b_win"] == pytest.approx(1.0, abs=1e-4)

    labels = ["Brazil", "Draw", "Argentina"]
    p_vec = [probs["team_a_win"], probs["draw"], probs["team_b_win"]]
    mult = res["decision_rule"]["draw_decision_multiplier"]
    assert res["highest_probability_outcome"] == labels[int(np.argmax(p_vec))]
    assert res["draw_adjusted_outcome"] == labels[int(np.argmax([p_vec[0], p_vec[1] * mult, p_vec[2]]))]

    # Verify scoreline matrix marginals match displayed 3-way probabilities
    mat = np.array(res["scoreline_matrix"])
    gh, ga = np.indices(mat.shape)
    assert float(mat[gh > ga].sum()) == pytest.approx(probs["team_a_win"], abs=1e-5)
    assert float(mat[gh == ga].sum()) == pytest.approx(probs["draw"], abs=1e-5)
    assert float(mat[gh < ga].sum()) == pytest.approx(probs["team_b_win"], abs=1e-5)


def test_no_hardcoded_machine_paths_in_code_or_notebooks() -> None:
    targets = (
        list((ROOT_DIR / "matchiq").glob("*.py"))
        + list((ROOT_DIR / "scripts").glob("*.py"))
        + list((ROOT_DIR / "notebooks").glob("*.ipynb"))
        + [ROOT_DIR / "app.py"]
    )
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "/Users/" not in text, f"Found hardcoded macOS user path in {path}"
        assert "C:\\\\" not in text, f"Found hardcoded Windows path in {path}"


def test_auto_update_workflow_and_script_exist() -> None:
    assert (ROOT_DIR / "scripts" / "update_data.py").is_file()
    wf = ROOT_DIR / ".github" / "workflows" / "update-data.yml"
    assert wf.is_file()
    assert "scripts/update_data.py" in wf.read_text(encoding="utf-8")
