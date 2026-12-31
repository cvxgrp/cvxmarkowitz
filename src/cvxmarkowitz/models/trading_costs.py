#    Copyright 2023 Stanford University Convex Optimization Group
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
"""Model for trading costs."""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from cvxmarkowitz.cvxerror import CvxDataError
from cvxmarkowitz.model import Model
from cvxmarkowitz.names import DataNames as D
from cvxmarkowitz.types import Dimensions, Matrix, Variables
from cvxmarkowitz.utils.fill import fill_vector


@dataclass(frozen=True)
class TradingCosts(Model):
    """Model for trading costs: the sum of `|trade| ** power` over all assets.

    Attributes:
        power: Exponent of the cost, at least 1. It is fixed when the model is
            created, because cvxpy cannot compile a problem whose exponent is a
            Parameter. Create a new model and problem to change it.

    Example:
        Moving from a portfolio held entirely in the first asset, with a limit
        on the costs:

        >>> import numpy as np
        >>> from cvxmarkowitz import MinVar
        >>> from cvxmarkowitz.models.trading_costs import TradingCosts
        >>> from cvxmarkowitz.names import DataNames as D
        >>> costs = TradingCosts(assets=2, power=2)
        >>> builder = MinVar(assets=2, model={"trading_costs": costs})
        >>> builder.constraints["max_costs"] = costs.estimate(builder.variables) <= 0.02
        >>> problem = builder.build()
        >>> problem.update(
        ...     **{
        ...         D.CHOLESKY: np.eye(2),
        ...         D.VOLA_UNCERTAINTY: np.zeros(2),
        ...         D.LOWER_BOUND_ASSETS: np.zeros(2),
        ...         D.UPPER_BOUND_ASSETS: np.ones(2),
        ...         D.WEIGHTS: np.array([1.0, 0.0]),
        ...     }
        ... )
        >>> _ = problem.solve()
        >>> [round(float(weight), 2) for weight in problem.weights]
        [0.9, 0.1]
    """

    power: float = 1.0

    def __post_init__(self) -> None:
        """Check the exponent and initialize the previous-weights cache.

        Raises:
            CvxDataError: If `power` is less than 1, which would make the costs
                non-convex, or not finite.
        """
        if not 1 <= self.power < np.inf:
            msg = f"power must be finite and at least 1, got {self.power}"
            raise CvxDataError(msg)

        # initial weights before rebalancing -- keyed by D.WEIGHTS, the same name
        # the decision variable uses, since it is the previous value of it.
        self.data[D.WEIGHTS] = cp.Parameter(shape=self.assets, name=D.WEIGHTS, value=np.zeros(self.assets))

    def estimate(self, variables: Variables) -> cp.Expression:
        """Estimate trading costs for a rebalance.

        Args:
            variables: Optimization variables, expected to contain D.WEIGHTS.

        Returns:
            A convex expression representing the p-power cost of trades
            between current and previous weights.
        """
        return cp.sum(
            cp.power(
                cp.abs(variables[D.WEIGHTS] - self.data[D.WEIGHTS]),
                p=self.power,
            )
        )

    def dimensions(self, **kwargs: Matrix) -> Dimensions:
        """Return the number of assets the previous weights imply."""
        return ((D.WEIGHTS, len(kwargs[D.WEIGHTS])),)

    def update(self, **kwargs: Matrix) -> None:
        """Update cached data values.

        Expected keyword arguments:
            weights: Vector of previous weights used as the trading baseline.
        """
        self.data[D.WEIGHTS].value = fill_vector(num=self.assets, x=kwargs[D.WEIGHTS])
