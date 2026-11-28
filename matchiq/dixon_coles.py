"""Numerically stable Dixon-Coles scoreline distribution and derived markets."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from matchiq.config import DEFAULT_DIXON_COLES_RHO, MAX_SCORE_GOALS


@dataclass(frozen=True)
class ScorelineDistribution:
    """Normalized joint scoreline probability grid and derived statistics."""

    matrix: np.ndarray  # shape (max_goals + 1, max_goals + 1), rows=home, cols=away
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    over_1_5_prob: float
    over_2_5_prob: float
    over_3_5_prob: float
    btts_yes_prob: float
    top_scorelines: list[dict[str, float | int]]


def tau(
    home_goals: int,
    away_goals: int,
    lambda_home: float,
    lambda_away: float,
    rho: float,
) -> float:
    """Dixon-Coles low-score dependence correction clamped to non-negative values."""
    if home_goals == 0 and away_goals == 0:
        val = 1.0 - (lambda_home * lambda_away * rho)
    elif home_goals == 0 and away_goals == 1:
        val = 1.0 + (lambda_home * rho)
    elif home_goals == 1 and away_goals == 0:
        val = 1.0 + (lambda_away * rho)
    elif home_goals == 1 and away_goals == 1:
        val = 1.0 - rho
    else:
        val = 1.0
    return max(0.0, float(val))


def poisson_pmf(k: int, lam: float) -> float:
    """Log-space Poisson PMF to prevent integer overflow for large k."""
    if k < 0:
        return 0.0
    lam_safe = max(1e-6, float(lam))
    log_p = -lam_safe + k * math.log(lam_safe) - math.lgamma(k + 1)
    return math.exp(log_p)


def score_probability(
    home_goals: int,
    away_goals: int,
    lambda_home: float,
    lambda_away: float,
    rho: float = DEFAULT_DIXON_COLES_RHO,
) -> float:
    """Unnormalized Dixon-Coles probability for a single (home_goals, away_goals) score."""
    lh = max(1e-6, float(lambda_home))
    la = max(1e-6, float(lambda_away))
    base = poisson_pmf(home_goals, lh) * poisson_pmf(away_goals, la)
    return max(0.0, base * tau(home_goals, away_goals, lh, la, rho))


def compute_scoreline_matrix(
    lambda_home: float,
    lambda_away: float,
    rho: float = DEFAULT_DIXON_COLES_RHO,
    max_goals: int = MAX_SCORE_GOALS,
) -> np.ndarray:
    """Compute a normalized (max_goals+1, max_goals+1) joint scoreline probability matrix."""
    lh = float(np.clip(lambda_home, 1e-4, 15.0))
    la = float(np.clip(lambda_away, 1e-4, 15.0))

    h_pmf = np.array([poisson_pmf(h, lh) for h in range(max_goals + 1)], dtype=float)
    a_pmf = np.array([poisson_pmf(a, la) for a in range(max_goals + 1)], dtype=float)
    matrix = np.outer(h_pmf, a_pmf)

    for h in (0, 1):
        for a in (0, 1):
            if h <= max_goals and a <= max_goals:
                matrix[h, a] *= tau(h, a, lh, la, rho)

    matrix = np.clip(matrix, 0.0, None)
    total = float(matrix.sum())
    if total <= 0.0 or not np.isfinite(total):
        # Safe fallback to independent normalized Poisson
        matrix = np.outer(h_pmf, a_pmf)
        total = float(matrix.sum())
    return matrix / total


def align_matrix_to_outcomes(
    matrix: np.ndarray,
    target_home_win: float,
    target_draw: float,
    target_away_win: float,
) -> np.ndarray:
    """Coherently scale outcome slices of a scoreline matrix to match calibrated 3-way probabilities."""
    probs = np.array([target_home_win, target_draw, target_away_win], dtype=float)
    probs = np.clip(probs, 0.0, None)
    probs /= probs.sum()

    n = matrix.shape[0]
    grid_h, grid_a = np.indices((n, n))
    home_mask = grid_h > grid_a
    draw_mask = grid_h == grid_a
    away_mask = grid_h < grid_a

    aligned = matrix.copy()
    for mask, target in ((home_mask, probs[0]), (draw_mask, probs[1]), (away_mask, probs[2])):
        slice_sum = float(aligned[mask].sum())
        if slice_sum > 1e-12:
            aligned[mask] *= target / slice_sum
        else:
            count = int(mask.sum())
            if count > 0:
                aligned[mask] = target / count

    return aligned / float(aligned.sum())


def summarize_scoreline_matrix(
    matrix: np.ndarray,
    top_n: int = 5,
) -> ScorelineDistribution:
    """Extract 3-way probabilities, O/U, BTTS, and top scorelines from a normalized matrix."""
    n = matrix.shape[0]
    grid_h, grid_a = np.indices((n, n))
    total_goals = grid_h + grid_a

    home_win_prob = float(matrix[grid_h > grid_a].sum())
    draw_prob = float(matrix[grid_h == grid_a].sum())
    away_win_prob = float(matrix[grid_h < grid_a].sum())

    over_1_5_prob = float(matrix[total_goals >= 2].sum())
    over_2_5_prob = float(matrix[total_goals >= 3].sum())
    over_3_5_prob = float(matrix[total_goals >= 4].sum())
    btts_yes_prob = float(matrix[(grid_h >= 1) & (grid_a >= 1)].sum())

    flat_indices = np.argsort(matrix.ravel())[::-1][:top_n]
    top_scores = []
    for idx in flat_indices:
        h, a = divmod(int(idx), n)
        top_scores.append(
            {
                "home_goals": h,
                "away_goals": a,
                "scoreline": f"{h}-{a}",
                "probability": float(matrix[h, a]),
            }
        )

    return ScorelineDistribution(
        matrix=matrix,
        home_win_prob=home_win_prob,
        draw_prob=draw_prob,
        away_win_prob=away_win_prob,
        over_1_5_prob=over_1_5_prob,
        over_2_5_prob=over_2_5_prob,
        over_3_5_prob=over_3_5_prob,
        btts_yes_prob=btts_yes_prob,
        top_scorelines=top_scores,
    )
