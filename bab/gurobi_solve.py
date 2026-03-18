import numpy as np
from pyomo.environ import (
    Binary,
    ConcreteModel,
    ConstraintList,
    Objective,
    RangeSet,
    Reals,
    Set,
    SolverFactory,
    Var,
    minimize,
    quicksum,
    value,
)
from pyomo.opt import SolverStatus, TerminationCondition


def solve_max_cut_gurobi(n, branch_block):
    L = np.asarray(branch_block, dtype=float)

    model = ConcreteModel("maxcut_original")
    model.I = RangeSet(0, n - 1)
    model.x = Var(model.I, within=Binary)

    model.obj = Objective(
            expr=-quicksum(L[i, j] * model.x[i] * model.x[j] for i in range(n) for j in range(n)),
            sense=minimize,
        )

    opt = SolverFactory("gurobi")

    opt.options["OutputFlag"] = 0
    opt.options["Threads"] = 16
    opt.options["TimeLimit"] = 3600

    result = opt.solve(model, tee=False)
    if (
        result.solver.status != SolverStatus.ok
        or result.solver.termination_condition
        not in {TerminationCondition.optimal, TerminationCondition.feasible}
    ):
        raise RuntimeError(
            f"Solver failed: status={result.solver.status}, "
            f"termination={result.solver.termination_condition}"
        )

    x_opt = np.array([float(value(model.x[i])) for i in range(n)], dtype=float)
    pobj_val = model.obj()
    return x_opt, pobj_val
