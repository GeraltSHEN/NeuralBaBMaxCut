import numpy as np
from max_cut_sp import Problem, extract_branch_quadratic


class BabNode:
    """
    `xfixed`: 1-d boolean array indicating which variables are fixed.
    `sol`: 1-d array storing the fixed 0/1 value when `xfixed[i]` is true.
    """

    def __init__(self, xfixed: np.ndarray, sol: np.ndarray, fracsol: np.ndarray | None = None, level: int = 0, upper_bound: float | None = None) -> None:
        self.xfixed = np.asarray(xfixed, dtype=bool)
        self.sol = np.asarray(sol, dtype=np.int8)
        self.fracsol = fracsol
        self.level = level
        self.upper_bound = None if upper_bound is None else float(upper_bound)
        if self.xfixed.ndim != 1 or self.sol.ndim != 1:
            raise ValueError("xfixed and sol must be 1-D arrays.")
        if self.xfixed.shape != self.sol.shape:
            raise ValueError(f"xfixed has shape {self.xfixed.shape} but sol has shape {self.sol.shape}.")
        if not np.all(np.isin(self.sol, [0, 1])):
            raise ValueError("sol must contain only 0/1 values.")
        if self.fracsol is not None:
            self.fracsol = np.asarray(self.fracsol, dtype=np.float64)


class ReducedQuadraticForm:
    """
    Reduced 0/1 quadratic form after fixing branch variables.

    The original branchable objective is `x^T A x`. 
    For a node with fixed set `F`, free set `U`, and fixed values `a in {0,1}^{|F|}`, MADAM reduces it to

        x_U^T B x_U + 2 r^T x_U + c

    where:
        B = A_{UU}
        r = A_{UF} a
        c = a^T A_{FF} a
    """

    def __init__(self, B: np.ndarray, r: np.ndarray, c: float) -> None:
        self.B = B
        self.r = r
        self.c = c


def new_root_node(problem: Problem) -> BabNode:
    size = problem.bab_pb_size
    return BabNode(
        xfixed=np.zeros(size, dtype=bool),
        sol=np.zeros(size, dtype=np.int8),
        fracsol=None,
        level=0,
    )


def new_child_node(parent: BabNode) -> BabNode:
    sol = np.where(parent.xfixed, parent.sol, 0).astype(np.int8, copy=False)
    return BabNode(
        xfixed=parent.xfixed.copy(),
        sol=sol,
        fracsol=None,
        level=parent.level + 1,
    )


def count_fixed_variables(node: BabNode) -> int:
    return int(np.count_nonzero(node.xfixed))


def reduce_quadratic_form(node: BabNode, problem: Problem) -> ReducedQuadraticForm:
    """
    Apply the reduction to the branchable quadratic block.

    If `A` is the lower-right branch block of `SP->L`, and the node fixes variables in
    `F` to values `a`, then:

        x^T A x = x_U^T A_{UU} x_U + 2 a^T A_{FU} x_U + a^T A_{FF} a

    the linear term is represented by

        r = A_{UF} a

    so the reduced form becomes

        x_U^T B x_U + 2 r^T x_U + c.
    """
    if node.xfixed.shape[0] != problem.bab_pb_size:
        raise ValueError(f"Node has {node.xfixed.shape[0]} branch variables but problem expects {problem.bab_pb_size}.")

    A = extract_branch_quadratic(problem)
    fixed = np.where(node.xfixed)[0]
    unfixed = np.where(~node.xfixed)[0]

    B = A[np.ix_(unfixed, unfixed)].astype(np.float64, copy=True)

    if fixed.size:
        a = node.sol[fixed].astype(np.float64, copy=False)
        c = float(a @ A[np.ix_(fixed, fixed)] @ a)

        fixed_one = fixed[node.sol[fixed] == 1]
        if fixed_one.size:
            r = A[np.ix_(unfixed, fixed_one)].sum(axis=1, dtype=np.float64)
        else:
            r = np.zeros(unfixed.shape[0], dtype=np.float64)
    else:
        c = 0.0
        r = np.zeros(unfixed.shape[0], dtype=np.float64)

    return ReducedQuadraticForm(B=B, r=r, c=c)


def get_fixed_value(node: BabNode, problem: Problem) -> float:
    """
    Return the constant term `c = a^T A_{FF} a`.

    the constant will be added back to the SDP bound after solving the reduced subproblem.
    """
    return reduce_quadratic_form(node, problem).c


def build_x_bounds(node: BabNode, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build entrywise bounds and McCormick-style sparse fixing constraints for the full lifted matrix variable `X`.

    The returned `(lb, ub)` are both `n x n`. By default, every off-diagonal
    entry is left free in `[-1, 1]`, while the diagonal is fixed to `1`.
    Whenever the node fixes branch variables, only the corresponding first-row
    and first-column entries are tightened to exact values `-1` or `1`.
    NOTE: top-left X_ij bounds are not updated - should be valid to update as well

    The additional `(fixing_rows, fixing_cols, fixing_vals, fixing_b)` is used to construct

        G_fix * vec(X) = fixing_b
    
    which only takes into account the lifted spin entries `X[i + 1, 0]`.

    X = [ 1   z^T ]
        [ z  zz^T ]

    z_i = 2 * x_i - 1
    """
    lb = np.full((n, n), -1.0, dtype=np.float64)
    ub = np.full((n, n), 1.0, dtype=np.float64)
    np.fill_diagonal(lb, 1.0)
    np.fill_diagonal(ub, 1.0)

    fixed_idx = np.flatnonzero(node.xfixed)
    if not fixed_idx.size:
        empty_idx = np.empty(0, dtype=np.int64)
        empty_val = np.empty(0, dtype=np.float64)
        return lb, ub, empty_idx, empty_idx.copy(), empty_val, empty_val.copy()

    spins = 2.0 * node.sol[fixed_idx].astype(np.float64, copy=False) - 1.0
    ref_idx = 0
    lifted_idx = fixed_idx + 1

    lb[lifted_idx, ref_idx] = spins
    ub[lifted_idx, ref_idx] = spins
    lb[ref_idx, lifted_idx] = spins
    ub[ref_idx, lifted_idx] = spins
    m = fixed_idx.shape[0]
    fixing_rows = np.arange(m, dtype=np.int64)
    fixing_cols = lifted_idx.astype(np.int64, copy=False) * n + ref_idx
    fixing_vals = np.ones(m, dtype=np.float64)
    fixing_b = spins.astype(np.float64, copy=False)
    return lb, ub, fixing_rows, fixing_cols, fixing_vals, fixing_b


def build_pp_lifted_matrix(reduced: ReducedQuadraticForm) -> np.ndarray:
    """
    Rebuild the lifted matrix passed to the SDP solver for the subproblem.

    For the reduced 0/1 objective

        x_U^T B x_U + 2 r^T x_U + c

    Change variables with `x_U = (z + 1) / 2`, `z in {-1, 1}^|U|`, and
    forms the lifted matrix

        L_hat = [ 1^T B 1 + 2 1^T r   (B 1 + 2 r)^T ]
                [ B 1 + 2 r           B + 2 Diag(r) ]

    Store

        PP->L = 0.25 * L_hat.

    The constant term `c` is intentionally not included here.
    """

    B = np.asarray(reduced.B, dtype=np.float64)
    r = np.asarray(reduced.r, dtype=np.float64)

    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError(f"reduced.B must be square, got shape {B.shape}.")
    if r.ndim != 1 or r.shape[0] != B.shape[0]:
        raise ValueError(f"reduced.r has shape {r.shape}, expected {(B.shape[0],)}.")

    m = B.shape[0]
    lifted = np.zeros((m + 1, m + 1), dtype=np.float64)

    if m:
        spin_affine = B.sum(axis=1) + 2.0 * r
        lifted[0, 0] = spin_affine.sum()
        lifted[0, 1:] = spin_affine
        lifted[1:, 0] = spin_affine
        lifted[1:, 1:] = B

        diag_idx = np.arange(m) + 1
        lifted[diag_idx, diag_idx] += 2.0 * r

    return 0.25 * lifted


def reconstruct_graph_laplacian_from_pp(pp: Problem):
    A = 4.0 * pp.L[1:, 1:]
    w = 4.0 * pp.L[0, 1:]
    n = pp.n

    laplacian = np.zeros((n, n), dtype=np.float64)
    laplacian[:-1, :-1] = A
    laplacian[:-1, -1] = -w
    laplacian[-1, :-1] = -w
    laplacian[-1, -1] = w.sum()
    return laplacian


def create_subproblem(node: BabNode, problem: Problem) -> Problem:
    """
    Reduce then lift
    """
    reduced = reduce_quadratic_form(node, problem)
    lifted = build_pp_lifted_matrix(reduced)
    return Problem(L=lifted, n=lifted.shape[0])


def evaluate_node(node: BabNode, problem: Problem) -> tuple[Problem, float]:
    """
    Return the exact pair MADAM passes into its bound computation:
    - the reduced lifted matrix `PP->L`
    - the constant contribution of fixed variables
    """
    reduced = reduce_quadratic_form(node, problem)
    pp = Problem(L=build_pp_lifted_matrix(reduced), n=reduced.B.shape[0] + 1)
    return pp, reduced.c
