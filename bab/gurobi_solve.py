from collections.abc import Mapping
from pathlib import Path

import numpy as np
from pyomo.environ import (
    Binary,
    ConcreteModel,
    Objective,
    RangeSet,
    SolverFactory,
    Var,
    minimize,
    quicksum,
    value,
)
from pyomo.opt import SolverStatus, TerminationCondition


SUPPORTED_SOLVERS = ("gurobi", "baron", "scip")
DEFAULT_BARON_LICENSE_PATH = Path("/scratch/gilbreth/chen4433/baronlice.txt")


def _build_max_cut_model(n, branch_block):
    if (
        not isinstance(n, (int, np.integer))
        or isinstance(n, (bool, np.bool_))
        or n <= 0
    ):
        raise ValueError(f"n must be a positive integer, got {n!r}")

    L = np.asarray(branch_block, dtype=float)
    if L.shape != (n, n):
        raise ValueError(f"branch_block must have shape ({n}, {n}), got {L.shape}")
    if not np.isfinite(L).all():
        raise ValueError("branch_block must contain only finite values")

    model = ConcreteModel("maxcut_original")
    model.I = RangeSet(0, n - 1)
    model.x = Var(model.I, within=Binary)
    model.obj = Objective(
        expr=-quicksum(
            L[i, j] * model.x[i] * model.x[j]
            for i in range(n)
            for j in range(n)
        ),
        sense=minimize,
    )
    return model


def _configure_solver(
    solver_name,
    *,
    time_limit,
    threads,
    tee,
    baron_license_path,
    solver_options,
):
    opt = SolverFactory(solver_name)
    if not opt.available(exception_flag=False):
        raise RuntimeError(
            f"The {solver_name!r} solver executable is unavailable. "
            "Activate opt-ml-env and make sure the solver is on PATH."
        )

    if solver_name == "gurobi":
        if not tee:
            opt.options["OutputFlag"] = 0
        if threads is not None:
            opt.options["Threads"] = threads
        if time_limit is not None:
            opt.options["TimeLimit"] = time_limit
    elif solver_name == "baron":
        license_path = Path(baron_license_path).expanduser()
        if not license_path.is_file():
            raise FileNotFoundError(f"BARON license file not found: {license_path}")
        opt.options["LicName"] = str(license_path.resolve())
        if threads is not None:
            opt.options["Threads"] = threads
        if time_limit is not None:
            opt.options["MaxTime"] = time_limit
    elif solver_name == "scip":
        if not tee:
            opt.options["display/verblevel"] = 0
        if threads is not None:
            opt.options["parallel/maxnthreads"] = threads
        if time_limit is not None:
            opt.options["limits/time"] = time_limit

    if solver_options is not None:
        opt.options.update(solver_options)
    return opt


def _optional_number(value, number_type):
    try:
        return number_type(value)
    except (TypeError, ValueError):
        return None


def _solver_metadata(result):
    nodes_evaluated = _optional_number(
        getattr(result.solver, "node_count", None), int
    )
    if nodes_evaluated is None:
        try:
            nodes_evaluated = _optional_number(
                result.solver.statistics.branch_and_bound.number_of_created_subproblems,
                int,
            )
        except (AttributeError, TypeError):
            pass

    return {
        "status": str(result.solver.status),
        "termination_condition": str(result.solver.termination_condition),
        "solver_time_sec": _optional_number(
            getattr(result.solver, "time", None), float
        ),
        "nodes_evaluated": nodes_evaluated,
    }


def solve_max_cut(
    n,
    branch_block,
    solver="gurobi",
    *,
    time_limit=3600,
    threads=None,
    tee=False,
    baron_license_path=DEFAULT_BARON_LICENSE_PATH,
    solver_options: Mapping | None = None,
    return_metadata=False,
):
    """Solve a binary Max-Cut quadratic model with Gurobi, BARON, or SCIP.

    The returned objective uses the existing minimization convention, so it is
    the negative of the cut value represented by ``branch_block``.
    ``solver_options`` is applied last and can override any default option. Set
    ``return_metadata=True`` to also return solver status, runtime, and node
    count when the Pyomo solver interface provides them.
    """
    solver_name = str(solver).lower()
    if solver_name not in SUPPORTED_SOLVERS:
        choices = ", ".join(SUPPORTED_SOLVERS)
        raise ValueError(f"Unsupported solver {solver!r}; choose one of: {choices}")
    if time_limit is not None and time_limit <= 0:
        raise ValueError(f"time_limit must be positive or None, got {time_limit!r}")
    if threads is not None and (
        not isinstance(threads, (int, np.integer))
        or isinstance(threads, (bool, np.bool_))
        or threads <= 0
    ):
        raise ValueError(f"threads must be a positive integer or None, got {threads!r}")
    if solver_options is not None and not isinstance(solver_options, Mapping):
        raise TypeError("solver_options must be a mapping or None")

    model = _build_max_cut_model(n, branch_block)
    opt = _configure_solver(
        solver_name,
        time_limit=time_limit,
        threads=threads,
        tee=tee,
        baron_license_path=baron_license_path,
        solver_options=solver_options,
    )

    result = opt.solve(model, tee=tee)
    termination = result.solver.termination_condition
    acceptable_terminations = {
        TerminationCondition.optimal,
        TerminationCondition.feasible,
        TerminationCondition.maxTimeLimit,
    }
    variable_values = [value(model.x[i], exception=False) for i in range(n)]
    acceptable_status = result.solver.status == SolverStatus.ok or (
        termination == TerminationCondition.maxTimeLimit
        and result.solver.status in {SolverStatus.warning, SolverStatus.aborted}
    )
    if not acceptable_status or termination not in acceptable_terminations or any(
        x is None for x in variable_values
    ):
        raise RuntimeError(
            f"{solver_name} failed: status={result.solver.status}, "
            f"termination={termination}"
        )

    x_opt = np.asarray(variable_values, dtype=float)
    objective_value = float(value(model.obj))
    if return_metadata:
        return x_opt, objective_value, _solver_metadata(result)
    return x_opt, objective_value


def solve_max_cut_gurobi(n, branch_block, **kwargs):
    """Backward-compatible Gurobi wrapper around :func:`solve_max_cut`."""
    return solve_max_cut(n, branch_block, solver="gurobi", **kwargs)


def solve_max_cut_baron(n, branch_block, **kwargs):
    """Solve Max-Cut with BARON."""
    return solve_max_cut(n, branch_block, solver="baron", **kwargs)


def solve_max_cut_scip(n, branch_block, **kwargs):
    """Solve Max-Cut with SCIP."""
    return solve_max_cut(n, branch_block, solver="scip", **kwargs)
