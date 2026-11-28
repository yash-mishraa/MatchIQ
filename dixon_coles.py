import math


def tau(x, y, lambda_home, lambda_away, rho):


    if x == 0 and y == 0:
        return 1 - (lambda_home * lambda_away * rho)

    elif x == 0 and y == 1:
        return 1 + (lambda_home * rho)

    elif x == 1 and y == 0:
        return 1 + (lambda_away * rho)

    elif x == 1 and y == 1:
        return 1 - rho

    else:
        return 1


def poisson_prob(k, lam):
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def score_probability(
    home_goals,
    away_goals,
    lambda_home,
    lambda_away,
    rho=-0.10
):


    base_prob = (
        poisson_prob(home_goals, lambda_home)
        *
        poisson_prob(away_goals, lambda_away)
    )

    correction = tau(
        home_goals,
        away_goals,
        lambda_home,
        lambda_away,
        rho
    )

    return base_prob * correction