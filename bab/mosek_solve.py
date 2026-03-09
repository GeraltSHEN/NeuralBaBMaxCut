import numpy as np
import mosek.fusion as mf


def solve_max_cut_sdp_mosek(n, C, mccormick_rows=None, mccormick_cols=None, mccormick_vals=None, mccormick_b=None,
                            problem="primal"):
    C = np.asarray(C, dtype=float)
    LOG = 0
    NUM_THREADS = 16
    OPTIMIZER_MAX_TIME = 3600.0
    def solve_primal(n, C):
        model_p = mf.Model("maxcut_sdp_primal")
        model_p.setSolverParam("log", LOG)
        model_p.setSolverParam("numThreads", NUM_THREADS)
        model_p.setSolverParam("optimizerMaxTime", OPTIMIZER_MAX_TIME)
        X = model_p.variable("X", mf.Domain.inPSDCone(n))
        diagc = model_p.constraint("diagc", X.diag(), mf.Domain.equalsTo(1.0))

        if mccormick_rows is not None and mccormick_cols is not None and mccormick_vals is not None:
            m = int(mccormick_b.shape[0])
            G = mf.Matrix.sparse(m, n * n, 
                                 mccormick_rows.tolist(), mccormick_cols.tolist(), mccormick_vals.tolist())
            mccormickc = model_p.constraint("mccormickc", 
                                mf.Expr.mul(G, mf.Expr.flatten(X)), mf.Domain.lessThan(mccormick_b.tolist()))

        model_p.objective(mf.ObjectiveSense.Minimize, mf.Expr.mul(1.0, mf.Expr.dot(C, X)))
        model_p.solve()
        X_opt = np.asarray(X.level(), dtype=float).reshape(n, n)
        S_opt = np.asarray(X.dual(), dtype=float).reshape(n, n) # this is NSD, not PSD
        y_opt = np.asarray(diagc.dual(), dtype=float)
        if mccormick_rows is not None and mccormick_cols is not None and mccormick_vals is not None:
            u_opt = np.asarray(mccormickc.dual(), dtype=float)
        else:
            u_opt = None
        pobj_val = model_p.primalObjValue()
        dobj_val = model_p.dualObjValue()
        sol_status = model_p.getPrimalSolutionStatus()
        return X_opt, - S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status
    if problem == "primal":
        X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status = solve_primal(n, C)
    else:
        raise ValueError(f"Invalid problem type: {problem}")
    return X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status


def solve_max_cut_sdp_mosek_pp(n, C, lb, ub, mccormick_rows=None, mccormick_cols=None, mccormick_vals=None, mccormick_b=None,
                               problem="primal"):
    """
    Solve the lifted SDP with elementwise bounds on the matrix variable `X`.

    Use `lb[i, j] = ub[i, j] = 1` or `-1` to fix `X_{ij}`, and keep
    `lb[i, j] = -1`, `ub[i, j] = 1` for unconstrained off-diagonal entries.

    Used to solve subproblems that keep the graph size fixed but add additional constraints on X_{ij}
    """
    C = np.asarray(C, dtype=float)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    expected_shape = (n, n)
    if lb.shape != expected_shape or ub.shape != expected_shape:
        raise ValueError(f"lb and ub must have shape {expected_shape}, but got {lb.shape} and {ub.shape}.")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub entrywise.")

    diag_lb = np.diag(lb)
    diag_ub = np.diag(ub)
    if np.any(diag_lb > 1.0) or np.any(diag_ub < 1.0):
        raise ValueError("Diagonal bounds must contain 1.0 because X_ii is fixed to 1.")

    tol = 1e-12
    triu_i, triu_j = np.triu_indices(n, k=1)
    pair_lb = np.maximum(lb[triu_i, triu_j], lb[triu_j, triu_i])
    pair_ub = np.minimum(ub[triu_i, triu_j], ub[triu_j, triu_i])
    if np.any(pair_lb > pair_ub):
        raise ValueError("Symmetric bounds are inconsistent for some off-diagonal entries.")

    active_mask = (pair_lb > -1.0 + tol) | (pair_ub < 1.0 - tol)
    bounded_i = triu_i[active_mask]
    bounded_j = triu_j[active_mask]
    bounded_lb = pair_lb[active_mask]
    bounded_ub = pair_ub[active_mask]

    LOG = 0
    NUM_THREADS = 16
    OPTIMIZER_MAX_TIME = 3600.0
    def solve_primal(n, C):
        model_p = mf.Model("maxcut_sdp_primal")
        model_p.setSolverParam("log", LOG)
        model_p.setSolverParam("numThreads", NUM_THREADS)
        model_p.setSolverParam("optimizerMaxTime", OPTIMIZER_MAX_TIME)
        X = model_p.variable("X", mf.Domain.inPSDCone(n))
        diagc = model_p.constraint("diagc", X.diag(), mf.Domain.equalsTo(1.0))

        if mccormick_rows is not None and mccormick_cols is not None and mccormick_vals is not None:
            m = int(mccormick_b.shape[0])
            G = mf.Matrix.sparse(m, n * n, 
                                 mccormick_rows.tolist(), mccormick_cols.tolist(), mccormick_vals.tolist())
            mccormickc = model_p.constraint("mccormickc", 
                                mf.Expr.mul(G, mf.Expr.flatten(X)), mf.Domain.lessThan(mccormick_b.tolist()))

        for idx_i, idx_j, entry_lb, entry_ub in zip(bounded_i, bounded_j, bounded_lb, bounded_ub):
            if entry_ub - entry_lb <= tol:
                model_p.constraint(X.index(int(idx_i), int(idx_j)), mf.Domain.equalsTo(float(entry_lb)))
            else:
                model_p.constraint(X.index(int(idx_i), int(idx_j)), mf.Domain.inRange(float(entry_lb), float(entry_ub)))

        model_p.objective(mf.ObjectiveSense.Minimize, mf.Expr.mul(1.0, mf.Expr.dot(C, X)))
        model_p.solve()
        X_opt = np.asarray(X.level(), dtype=float).reshape(n, n)
        S_opt = np.asarray(X.dual(), dtype=float).reshape(n, n) # this is NSD, not PSD
        y_opt = np.asarray(diagc.dual(), dtype=float)
        if mccormick_rows is not None and mccormick_cols is not None and mccormick_vals is not None:
            u_opt = np.asarray(mccormickc.dual(), dtype=float)
        else:
            u_opt = None
        pobj_val = model_p.primalObjValue()
        dobj_val = model_p.dualObjValue()
        sol_status = model_p.getPrimalSolutionStatus()
        return X_opt, - S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status
    if problem == "primal":
        X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status = solve_primal(n, C)
    else:
        raise ValueError(f"Invalid problem type: {problem}")
    return X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status
