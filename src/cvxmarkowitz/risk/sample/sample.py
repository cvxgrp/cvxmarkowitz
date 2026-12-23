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
"""Risk models based on the sample covariance matrix."""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from cvxmarkowitz.cvxerror import CvxDataError
from cvxmarkowitz.model import Model
from cvxmarkowitz.names import DataNames as D
from cvxmarkowitz.types import Constraints, Dimensions, Matrix, Variables
from cvxmarkowitz.utils.fill import fill_matrix, fill_vector


@dataclass(frozen=True)
class SampleCovariance(Model):
    """Risk model based on the Cholesky decomposition of the sample cov matrix."""

    def __post_init__(self) -> None:
        """Initialize parameters for the sample-covariance risk model."""
        self.data[D.CHOLESKY] = cp.Parameter(
            shape=(self.assets, self.assets),
            name=D.CHOLESKY,
            value=np.zeros((self.assets, self.assets)),
        )

        self.data[D.VOLA_UNCERTAINTY] = cp.Parameter(
            shape=self.assets,
            name=D.VOLA_UNCERTAINTY,
            value=np.zeros(self.assets),
            nonneg=True,
        )

    # x: array([ 5.19054e-01,  4.80946e-01, -1.59557e-12, -1.59557e-12])
    def estimate(self, variables: Variables) -> cp.Expression:
        """Estimate risk via Cholesky-based norm of exposures and uncertainties."""
        return cp.norm2(
            cp.hstack(
                [
                    self.data[D.CHOLESKY] @ variables[D.WEIGHTS],
                    self.data[D.VOLA_UNCERTAINTY] @ variables[D._ABS],
                ]
            )
        )

    def dimensions(self, **kwargs: Matrix) -> Dimensions:
        """Return the number of assets the Cholesky factor and uncertainty imply."""
        rows, cols = np.shape(kwargs[D.CHOLESKY])

        return (
            (D.WEIGHTS, rows),
            (D.WEIGHTS, cols),
            (D.WEIGHTS, len(kwargs[D.VOLA_UNCERTAINTY])),
        )

    def update(self, **kwargs: Matrix) -> None:
        """Assign Cholesky factor and volatility-uncertainty vector.

        Expected keyword arguments:
            D.CHOLESKY: Cholesky factor of the covariance matrix (assets x assets).
            D.VOLA_UNCERTAINTY: Nonnegative vector of per-asset uncertainty.
        """
        if kwargs[D.CHOLESKY].shape[0] != kwargs[D.VOLA_UNCERTAINTY].shape[0]:
            msg = "Mismatch in length for chol and vola_uncertainty"
            raise CvxDataError(msg)

        self.data[D.CHOLESKY].value = fill_matrix(rows=self.assets, cols=self.assets, x=kwargs[D.CHOLESKY])
        self.data[D.VOLA_UNCERTAINTY].value = fill_vector(num=self.assets, x=kwargs[D.VOLA_UNCERTAINTY])

    def constraints(self, variables: Variables) -> Constraints:
        """Return auxiliary constraints used for robust risk modeling."""
        return {
            "dummy": variables[D._ABS] >= cp.abs(variables[D.WEIGHTS]),  # Robust risk dummy variable
        }
