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
"""The built problem container returned by :meth:`Builder.build`."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any, cast

import cvxpy as cp
import numpy as np
from cvxpy.settings import GENERAL_PROJECTION_TOL

from cvxmarkowitz.cvxerror import CvxDataError, CvxSolverError
from cvxmarkowitz.model import Model
from cvxmarkowitz.names import DataNames as D
from cvxmarkowitz.types import Matrix, Parameter, Variables


@dataclass(frozen=True)
class Problem:
    """Frozen container holding a built cvxpy problem and its named models."""

    problem: cp.Problem
    model: dict[str, Model] = field(default_factory=dict)

    def update(self, **kwargs: Matrix) -> None:
        """Overwrite the parameter values of every model, **in place**.

        This mutates the problem rather than returning a new one. `frozen=True`
        on this dataclass only stops attribute rebinding; the `model` mapping and
        the cvxpy Parameters it holds stay mutable, and that is deliberate --
        writing new values into the same compiled problem is exactly what lets
        cvxpy reuse its cached canonicalization across solves:

            problem = MinVar(assets=4).build()   # compile once
            for data in datasets:
                problem.update(**data)           # overwrite in place
                problem.solve()

        Consequently there is only ever one problem. Two `update` calls against
        the same object do not yield two independently parametrized problems --
        the second overwrites the first. Call `build()` again for that.

        The whole payload is validated against every model before the first
        value is written, so a rejected payload leaves the problem exactly as it
        was rather than half-overwritten. See `_as_arrays` and `_validate`.

        Returns `None` (like `Model.update`) so the in-place semantics are
        visible at the call site.

        Raises:
            CvxDataError: If any model is missing data for one of its parameters,
                if the models disagree about how large the universe is, if
                the universe is larger than the one the problem was built for,
                if any data is not numeric or has the wrong number of dimensions,
                if any data contains NaN, or if an uncertainty is negative.

        Example:
            An incomplete payload is rejected before anything is written; a
            complete one describing 2 of the 4 compiled assets is accepted:

            >>> import numpy as np
            >>> from cvxmarkowitz import MinVar
            >>> from cvxmarkowitz.names import DataNames as D
            >>> problem = MinVar(assets=4).build()
            >>> chol = np.linalg.cholesky(np.array([[1.0, 0.5], [0.5, 2.0]])).T
            >>> problem.update(**{D.CHOLESKY: chol})
            Traceback (most recent call last):
            ...
            cvxmarkowitz.cvxerror.CvxDataError: Missing data for vola_uncertainty in model risk
            >>> problem.update(
            ...     **{
            ...         D.CHOLESKY: chol,
            ...         D.LOWER_BOUND_ASSETS: np.zeros(2),
            ...         D.UPPER_BOUND_ASSETS: np.ones(2),
            ...         D.VOLA_UNCERTAINTY: np.zeros(2),
            ...     }
            ... )
        """
        data = self._as_arrays(**kwargs)
        self._validate(**data)

        for model in self.model.values():
            # It's tempting to operate without the models at this stage.
            # However, we would give up a lot of convenience. For example,
            # the models can be prepared to deal with data that has not
            # exactly the correct shape.
            model.update(**data)

    def _as_arrays(self, **kwargs: Matrix) -> dict[str, Matrix]:
        """Return the payload with the data of every model as numeric arrays.

        This accepts a list wherever an array is expected. A keyword no model
        declares is passed on as it is, and a missing one is left to `_validate`.

        Raises:
            CvxDataError: On data that is not numeric, or that has a different
                number of dimensions than the parameter it is meant for, such
                as a column where a vector is expected.
        """
        data = dict(kwargs)
        for name, model in self.model.items():
            parameters = {**model.data, **model.parameter}
            for key in kwargs.keys() & set(model.keywords):
                try:
                    data[key] = np.asarray(kwargs[key], dtype=float)
                except (TypeError, ValueError) as err:
                    msg = f"Data for {key} in model {name} is not a numeric array"
                    raise CvxDataError(msg) from err

                if key in parameters and data[key].ndim != parameters[key].ndim:
                    msg = (
                        f"Data for {key} in model {name} must have {parameters[key].ndim} "
                        f"dimension(s), got shape {data[key].shape}"
                    )
                    raise CvxDataError(msg)

        return data

    def _validate(self, **kwargs: Matrix) -> None:
        """Check the payload against every model, writing nothing.

        Four checks, each raising `CvxDataError`:

        1. every keyword each model declares is present,
        2. the models agree on the size of each variable they describe,
        3. that size fits the variable the problem was compiled with, and
        4. no data contains NaN, and data that has to be nonnegative, such as
           an uncertainty, is.

        The second is not redundant with the shape checks inside the models.
        `Model.update` pads a short input up to the compiled size, so a payload
        that describes two assets to the risk model and four to the bounds
        solves without complaint -- and solves wrongly, because the padded tail
        carries no risk while the bounds leave it free, which the solver reads as
        two riskless assets. Nothing inside a single model can see that; only
        comparing the models can.

        Raises:
            CvxDataError: On a missing keyword, on models that disagree about
                the size of a variable, on a size that exceeds the compiled one,
                on NaN, or on a negative value where cvxpy requires a
                nonnegative one.
        """
        for name, model in self.model.items():
            # `Model.keywords`, not `model.data`: a model may consume a keyword
            # that `data` does not back (see `ExpectedReturns.keywords`), and
            # checking `data` alone let those through to a bare KeyError.
            for key in model.keywords:
                if key not in kwargs:
                    msg = f"Missing data for {key} in model {name}"
                    raise CvxDataError(msg)

        claimed: dict[str, tuple[str, int]] = {}

        for name, model in self.model.items():
            for variable, size in model.dimensions(**kwargs):
                first_name, first_size = claimed.setdefault(variable, (name, size))

                if size != first_size:
                    msg = (
                        f"Inconsistent size for {variable}: model {first_name} was given "
                        f"{first_size}, model {name} was given {size}"
                    )
                    raise CvxDataError(msg)

        self._check_capacity({variable: size for variable, (_, size) in claimed.items()})
        self._check_values(**kwargs)

    def _check_capacity(self, sizes: dict[str, int]) -> None:
        """Reject sizes larger than the variables the problem was compiled with.

        The models would reject them too, but only while writing, when an
        earlier model may already hold new values.
        """
        variables = self.variables
        for variable, size in sizes.items():
            if variable in variables and size > variables[variable].size:
                msg = f"Data of size {size} for {variable} does not fit a problem built for {variables[variable].size}"
                raise CvxDataError(msg)

    def _check_values(self, **kwargs: Matrix) -> None:
        """Reject values a cvxpy Parameter would refuse: NaN, or a negative uncertainty.

        cvxpy checks them too, but only while writing, with a plain
        `ValueError`. The tolerance is cvxpy's own, so no negative value it
        accepts is rejected here.
        """
        for name, model in self.model.items():
            parameters = {**model.data, **model.parameter}
            for key in model.keywords:
                values = kwargs[key]
                nonneg = key in parameters and parameters[key].attributes["nonneg"]
                if nonneg and not np.all(values >= -GENERAL_PROJECTION_TOL):
                    msg = f"Data for {key} in model {name} must not be negative or NaN"
                    raise CvxDataError(msg)
                if np.isnan(values).any():
                    msg = f"Data for {key} in model {name} must not contain NaN"
                    raise CvxDataError(msg)

    def solve(self, solver: str = cp.CLARABEL, **kwargs: Any) -> float:
        """Solve the problem.

        Example:
            >>> import numpy as np
            >>> from cvxmarkowitz import MinVar
            >>> from cvxmarkowitz.names import DataNames as D
            >>> problem = MinVar(assets=4).build()
            >>> problem.update(
            ...     **{
            ...         D.CHOLESKY: np.linalg.cholesky(np.array([[1.0, 0.5], [0.5, 2.0]])).T,
            ...         D.LOWER_BOUND_ASSETS: np.zeros(2),
            ...         D.UPPER_BOUND_ASSETS: np.ones(2),
            ...         D.VOLA_UNCERTAINTY: np.zeros(2),
            ...     }
            ... )
            >>> round(problem.solve(), 4)
            0.9354
            >>> np.round(problem.weights, 3).tolist()
            [0.75, 0.25, 0.0, 0.0]
        """
        value = self.problem.solve(solver=solver, **kwargs)

        if self.problem.status is not cp.OPTIMAL:
            msg = f"Problem status is {self.problem.status}"
            raise CvxSolverError(msg)

        return float(value)

    def get_problem_data(
        self,
        solver: str = cp.CLARABEL,
        gp: bool = False,
        enforce_dpp: bool = False,
        ignore_dpp: bool = False,
        verbose: bool = False,
        canon_backend: str | None = None,
        solver_opts: dict[str, Any] | None = None,
    ) -> Any:
        """Return the low-level data the solver would be handed for this problem.

        This forwards to :meth:`cvxpy.Problem.get_problem_data`, exposing the
        compiled form of the problem without solving it. Useful for inspecting
        the canonicalization or for driving a solver directly.

        Args:
            solver: The target solver to compile for.
            gp: Whether to parse the problem as a disciplined geometric program.
            enforce_dpp: Raise if the problem is not DPP-compliant.
            ignore_dpp: Treat the problem as non-DPP even if it is compliant.
            verbose: Print compilation progress.
            canon_backend: Canonicalization backend to use, or None for the default.
            solver_opts: Extra options forwarded to the solver.

        Returns:
            The ``(data, chain, inverse_data)`` triple produced by cvxpy.
        """
        return self.problem.get_problem_data(
            solver,
            gp=gp,
            enforce_dpp=enforce_dpp,
            ignore_dpp=ignore_dpp,
            verbose=verbose,
            canon_backend=canon_backend,
            solver_opts=solver_opts,
        )

    @property
    def value(self) -> float:
        """Return the current objective value of the solved problem."""
        return float(cast("float", self.problem.value))

    def is_dpp(self) -> bool:
        """Return True if the problem satisfies disciplined parameterized programming."""
        return bool(self.problem.is_dpp())

    @property
    def data(self) -> Generator[tuple[tuple[str, str], cp.Parameter]]:
        """Yield ``((model_name, param_key), parameter)`` pairs for all models."""
        for name, model in self.model.items():
            for key, value in model.data.items():
                yield (name, key), value

    @property
    def parameter(self) -> Parameter:
        """Return a mapping of parameter names to cvxpy Parameter objects."""
        return dict(self.problem.param_dict.items())

    @property
    def variables(self) -> Variables:
        """Return a mapping of variable names to cvxpy Variable objects."""
        return dict(self.problem.var_dict.items())

    @property
    def weights(self) -> Matrix:
        """Return the optimal asset weights as a numpy array."""
        return np.array(self.variables[D.WEIGHTS].value)

    @property
    def factor_weights(self) -> Matrix:
        """Return the optimal factor weights as a numpy array.

        Raises:
            CvxDataError: If the problem was built without a factor risk model,
                in which case there is no factor-weight variable.
        """
        try:
            return np.array(self.variables[D.FACTOR_WEIGHTS].value)
        except KeyError as err:
            msg = "No factor weights: this problem was built without 'factors'."
            raise CvxDataError(msg) from err
