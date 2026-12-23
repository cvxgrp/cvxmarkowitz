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
"""Model for expected returns."""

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
class ExpectedReturns(Model):
    """Model for expected returns."""

    def __post_init__(self) -> None:
        """Initialize expected-return parameters and uncertainty bounds."""
        self.data[D.MU] = cp.Parameter(
            shape=self.assets,
            name=D.MU,
            value=np.zeros(self.assets),
        )

        # Robust return estimate
        self.parameter[D.MU_UNCERTAINTY] = cp.Parameter(
            shape=self.assets,
            name=D.MU_UNCERTAINTY,
            value=np.zeros(self.assets),
            nonneg=True,
        )

    @property
    def keywords(self) -> tuple[str, ...]:
        """Return the keywords `update` consumes, including `mu_uncertainty`.

        `mu_uncertainty` is registered in `parameter` rather than `data`, so the
        base implementation -- the keys of `data` -- would not list it, and
        `Problem.update` would let a caller omit it and then fail with a
        `KeyError` from `update` below.
        """
        return (*self.data, D.MU_UNCERTAINTY)

    def estimate(self, variables: Variables) -> cp.Expression:
        """Return robust expected return w^T mu - mu_uncertainty^T |w|.

        Args:
            variables: Optimization variables containing D.WEIGHTS.

        Returns:
            A CVXPY expression for the robust expected return.
        """
        return self.data[D.MU] @ variables[D.WEIGHTS] - self.parameter[D.MU_UNCERTAINTY] @ cp.abs(variables[D.WEIGHTS])

    def dimensions(self, **kwargs: Matrix) -> Dimensions:
        """Return the number of assets `mu` and its uncertainty imply."""
        return (
            (D.WEIGHTS, len(kwargs[D.MU])),
            (D.WEIGHTS, len(kwargs[D.MU_UNCERTAINTY])),
        )

    def update(self, **kwargs: Matrix) -> None:
        """Update expected returns and their uncertainty bounds.

        Expected keyword arguments:
            mu: Vector of expected returns.
            mu_uncertainty: Nonnegative vector with element-wise uncertainty.
        """
        exp_returns = kwargs[D.MU]
        self.data[D.MU].value = fill_vector(num=self.assets, x=exp_returns)

        # Robust return estimate
        uncertainty = kwargs[D.MU_UNCERTAINTY]
        if uncertainty.shape[0] != exp_returns.shape[0]:
            msg = "Mismatch in length for mu and mu_uncertainty"
            raise CvxDataError(msg)

        self.parameter[D.MU_UNCERTAINTY].value = fill_vector(num=self.assets, x=uncertainty)
