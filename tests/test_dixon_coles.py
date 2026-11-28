"""Tests for Dixon-Coles numerical stability, normalization, and outcome alignment."""

from __future__ import annotations

import numpy as np
import pytest

from matchiq.dixon_coles import (
    align_matrix_to_outcomes,
    compute_scoreline_matrix,
    score_probability,
    summarize_scoreline_matrix,
)


def test_scoreline_matrix_normalized_and_non_negative() -> None:
    mat = compute_scoreline_matrix(lambda_home=1.8, lambda_away=1.1, rho=-0.1)
    assert mat.shape == (11, 11)
    assert np.all(mat >= 0.0)
    assert mat.sum() == pytest.approx(1.0, abs=1e-9)


def test_extreme_lambdas_and_rho_never_produce_negative_probabilities() -> None:
    p = score_probability(0, 0, lambda_home=8.0, lambda_away=8.0, rho=0.5)
    assert p >= 0.0
    mat = compute_scoreline_matrix(lambda_home=0.0, lambda_away=12.0, rho=-0.9)
    assert np.all(np.isfinite(mat))
    assert np.all(mat >= 0.0)
    assert mat.sum() == pytest.approx(1.0, abs=1e-9)


def test_align_matrix_to_outcomes_preserves_coherence() -> None:
    mat = compute_scoreline_matrix(1.6, 1.3, rho=-0.1)
    aligned = align_matrix_to_outcomes(mat, target_home_win=0.50, target_draw=0.25, target_away_win=0.25)
    dist = summarize_scoreline_matrix(aligned, top_n=5)
    assert dist.home_win_prob == pytest.approx(0.50, abs=1e-6)
    assert dist.draw_prob == pytest.approx(0.25, abs=1e-6)
    assert dist.away_win_prob == pytest.approx(0.25, abs=1e-6)
    assert 0.0 <= dist.over_2_5_prob <= 1.0
    assert 0.0 <= dist.btts_yes_prob <= 1.0
    assert len(dist.top_scorelines) == 5
