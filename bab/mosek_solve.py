import numpy as np
import mosek.fusion as mf


TOL = None


def solve_max_cut_sdp_mosek(n, C, mccormick_rows=None, mccormick_cols=None, mccormick_vals=None, mccormick_b=None,
                            problem="primal"):
    C = np.asarray(C, dtype=float)
    LOG = 0
    NUM_THREADS = 16
    OPTIMIZER_MAX_TIME = 3600.0
    def solve_primal(n, C):
        with mf.Model("maxcut_sdp_primal") as model_p:
            model_p.setSolverParam("log", LOG)
            model_p.setSolverParam("numThreads", NUM_THREADS)
            model_p.setSolverParam("optimizerMaxTime", OPTIMIZER_MAX_TIME)
            if TOL is not None:
                model_p.setSolverParam("intpntCoTolPfeas", TOL)
                # model_p.setSolverParam("intpntCoTolDfeas", TOL)
                model_p.setSolverParam("intpntCoTolRelGap", TOL)
                model_p.setSolverParam("intpntCoTolMuRed", TOL)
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


def solve_max_cut_sdp_mosek_pp(n, C, fixing_rows, fixing_cols, fixing_vals, fixing_b,
                               mccormick_rows=None, mccormick_cols=None, mccormick_vals=None, mccormick_b=None,
                               problem="primal"):
    """
    Solve the lifted SDP with explicit fixing constraints on the matrix variable `X`.
    Used to solve subproblems that keep the graph size fixed but add additional constraints on X_{ij}.
    """
    C = np.asarray(C, dtype=float)
    LOG = 0
    NUM_THREADS = 16
    OPTIMIZER_MAX_TIME = 3600.0
    def solve_primal(n, C):
        with mf.Model("maxcut_sdp_primal") as model_p:
            model_p.setSolverParam("log", LOG)
            model_p.setSolverParam("numThreads", NUM_THREADS)
            model_p.setSolverParam("optimizerMaxTime", OPTIMIZER_MAX_TIME)
            if TOL is not None:
                model_p.setSolverParam("intpntCoTolPfeas", TOL)
                model_p.setSolverParam("intpntCoTolDfeas", TOL)
                model_p.setSolverParam("intpntCoTolRelGap", TOL)
                model_p.setSolverParam("intpntCoTolMuRed", TOL)
            X = model_p.variable("X", mf.Domain.inPSDCone(n))
            diagc = model_p.constraint("diagc", X.diag(), mf.Domain.equalsTo(1.0))

            if mccormick_rows is not None and mccormick_cols is not None and mccormick_vals is not None:
                m1 = int(mccormick_b.shape[0])
                G1 = mf.Matrix.sparse(m1, n * n, 
                                     mccormick_rows.tolist(), mccormick_cols.tolist(), mccormick_vals.tolist())
                mccormickc = model_p.constraint("mccormickc", 
                                    mf.Expr.mul(G1, mf.Expr.flatten(X)), mf.Domain.lessThan(mccormick_b.tolist()))

            m2 = int(fixing_b.shape[0])
            G2 = mf.Matrix.sparse(m2, n * n,
                        fixing_rows.tolist(), fixing_cols.tolist(), fixing_vals.tolist())
            fixingc = model_p.constraint("fixingc",
                            mf.Expr.mul(G2, mf.Expr.flatten(X)), mf.Domain.equalsTo(fixing_b.tolist()))

            model_p.objective(mf.ObjectiveSense.Minimize, mf.Expr.mul(1.0, mf.Expr.dot(C, X)))
            model_p.solve()
            X_opt = np.asarray(X.level(), dtype=float).reshape(n, n)
            S_opt = np.asarray(X.dual(), dtype=float).reshape(n, n) # this is NSD, not PSD
            y_opt = np.asarray(diagc.dual(), dtype=float)
            if mccormick_rows is not None and mccormick_cols is not None and mccormick_vals is not None:
                u_opt = np.asarray(mccormickc.dual(), dtype=float)
            else:
                u_opt = None
            v_opt = np.asarray(fixingc.dual(), dtype=float)
            pobj_val = model_p.primalObjValue()
            dobj_val = model_p.dualObjValue()
            sol_status = model_p.getPrimalSolutionStatus()
            return X_opt, - S_opt, y_opt, u_opt, v_opt, pobj_val, dobj_val, sol_status
    if problem == "primal":
        X_opt, S_opt, y_opt, u_opt, v_opt, pobj_val, dobj_val, sol_status = solve_primal(n, C)
    else:
        raise ValueError(f"Invalid problem type: {problem}")
    return X_opt, S_opt, y_opt, u_opt, v_opt, pobj_val, dobj_val, sol_status
