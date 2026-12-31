"""Unit tests for the TradingCosts model."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pytest

from cvxmarkowitz import CvxDataError, MinVar
from cvxmarkowitz.models.trading_costs import TradingCosts
from cvxmarkowitz.names import DataNames as D


def test_trading_costs():
    """Trading costs should aggregate powered absolute position changes."""
    assets = 3
    model = TradingCosts(assets=assets)

    model.update(**{D.WEIGHTS: np.array([0.1, 0.2])})

    # weights not explicitly set are zero
    assert model.data[D.WEIGHTS].value == pytest.approx(np.array([0.1, 0.2, 0.0]))

    # here it's important that the weights
    weights = cp.Variable(assets)
    weights.value = np.array([0.4, 0.7, 0.0])

    variables = {D.WEIGHTS: weights}
    assert model.estimate(variables).value == pytest.approx(0.8)


def test_dimensions():
    """The model reports the universe its previous weights describe.

    Keyed by `D.WEIGHTS` in both halves of the pair: the previous weights are
    the previous value of the weight variable, and are sized by it.
    """
    model = TradingCosts(assets=3)

    assert model.dimensions(**{D.WEIGHTS: np.array([0.1, 0.2])}) == ((D.WEIGHTS, 2),)


@pytest.mark.parametrize("power", [1.0, 1.5, 2.0])
def test_problem_with_a_cost_limit(power):
    """A problem with trading costs in a constraint builds, solves and follows new data.

    The limit allows a trade of 0.1 in each asset, whatever the exponent.
    """
    costs = TradingCosts(assets=2, power=power)
    builder = MinVar(assets=2, model={"trading_costs": costs})
    builder.constraints["max_costs"] = costs.estimate(builder.variables) <= 2 * 0.1**power
    problem = builder.build()
    data = {
        D.CHOLESKY: np.eye(2),
        D.VOLA_UNCERTAINTY: np.zeros(2),
        D.LOWER_BOUND_ASSETS: np.zeros(2),
        D.UPPER_BOUND_ASSETS: np.ones(2),
    }

    for previous, expected in (([1.0, 0.0], [0.9, 0.1]), ([0.2, 0.8], [0.3, 0.7])):
        problem.update(**data, **{D.WEIGHTS: np.array(previous)})
        problem.solve()
        assert problem.weights == pytest.approx(np.array(expected), abs=1e-4)


@pytest.mark.parametrize("power", [0.5, -1.0, np.nan, np.inf])
def test_invalid_power_is_rejected(power):
    """An exponent below 1 is not convex, and cvxpy cannot use one that is not finite."""
    with pytest.raises(CvxDataError, match="power must be finite and at least 1"):
        TradingCosts(assets=2, power=power)
