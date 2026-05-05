import numpy as np
import scs
from scipy import sparse


def vec(S):
    n = S.shape[0]
    S = np.copy(S)
    S *= np.sqrt(2)
    S[range(n), range(n)] /= np.sqrt(2)
    return S[np.triu_indices(n)]


def mat(s):
    n = int((np.sqrt(8 * len(s) + 1) - 1) / 2)
    S = np.zeros((n, n))
    S[np.triu_indices(n)] = s / np.sqrt(2)
    S = S + S.T
    S[range(n), range(n)] /= np.sqrt(2)
    return S


def solve_maxcut_sdp_scs(C, verbose=False, gpu=False):
    r"""
    Solves the Max-Cut SDP relaxation:
        min  <C, X>
        s.t. X_{ii} = 1 for all i
             X >= 0 (positive semidefinite)

    This function explicitly builds the diagonal constraints, completely bypassing
    the need to provide general A matrices and a b vector.
    """
    n = C.shape[0]
    nvec = (n + 1) * n // 2

    # Vectorize the objective matrix
    c = vec(C)

    # In the vec() format, the diagonal elements X_ii appear at specific indices.
    # We calculate those indices to build the equality constraint matrix A_eq directly.
    row_lengths = np.arange(n, 1, -1)
    diag_indices = np.concatenate(([0], np.cumsum(row_lengths)))

    # A_eq represents X_{ii} = 1. It is an (n x nvec) matrix.
    # It has a 1 exactly at the index of the vectorized diagonal elements.
    A_eq = sparse.csc_matrix((np.ones(n), (np.arange(n), diag_indices)), shape=(n, nvec))

    # Stack A_eq (zero cone / equalities) and -I (positive semidefinite cone)
    A_sp = sparse.vstack(
        [
            A_eq,
            -sparse.eye(nvec)
        ],
        format="csc",
    )

    # b is 1 for the n equalities, 0 for the nvec semidefinite inequalities
    b = np.hstack([np.ones(n), np.zeros(nvec)])

    data = dict(A=A_sp, b=b, c=c)

    # zero cone: n equalities, spd cone: n matrix dimension
    cone = dict(z=n, s=n)

    # Setup workspace
    solver = scs.SCS(data, cone, verbose=verbose, gpu=gpu)
    sol = solver.solve()

    if sol['info']['status'].startswith('solved'):  # allowed to be inaccurate
        X = mat(sol["x"])
        y_dual = sol['y'][:n]  # dual variables corresponding to X_ii = 1
        dual = mat(sol['y'][n:])  # slack matrix S
    else:
        X = None
        y_dual = None
        dual = None

    return X, y_dual, dual, sol
