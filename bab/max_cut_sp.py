import numpy as np


class Problem:
    """
    L:
        Lifted objective matrix used by the SDP relaxation.
    n:
        Size of `L`. This matches the original graph size because one vertex is
        treated as the reference vertex and the remaining `n - 1` variables are
        branchable. The lifted/reference slot is stored at matrix index `0`.
    """

    def __init__(self, L: np.ndarray, n: int) -> None:
        self.L = L
        self.n = n

    @property
    def bab_pb_size(self) -> int:
        return self.n - 1


def build_sp_from_laplacian(laplacian: np.ndarray) -> Problem:
    """
    Build the lifted matrix `SP->L` from the full graph Laplacian of the source problem.

    Let `L_g` be the full graph Laplacian of size `n x n`. 
    Fix the last vertex as the reference vertex, so the branchable quadratic block is
        
        A = L_g[:-1, :-1]

    The resulting lifted matrix is 

        SP->L = [ 1^T A 1  (A 1)^T ]
                [ A 1          A   ]
    """
    n = laplacian.shape[0]
    branch_block = laplacian[:-1, :-1].copy()
    row_sums = branch_block.sum(axis=1)

    lifted = np.zeros((n, n), dtype=np.float64)
    lifted[0, 0] = row_sums.sum()
    lifted[0, 1:] = row_sums
    lifted[1:, 0] = row_sums
    lifted[1:, 1:] = branch_block

    return Problem(L=lifted, n=n)


def build_sp_from_adjacency(adjacency: np.ndarray) -> Problem:
    """
    Build the lifted matrix `SP->L` directly from a symmetric adjacency matrix of the source problem by
    forming the graph Laplacian `L_g = D - C` where `C` is the adjacency matrix.
    """
    degrees = adjacency.sum(axis=1)
    laplacian = np.diag(degrees) - adjacency
    return build_sp_from_laplacian(laplacian)


def extract_branch_quadratic(problem: Problem) -> np.ndarray:
    """
    Return the branchable quadratic block `A` from `SP->L`.

    In the first-index lifted layout this is the lower-right `(n - 1) x (n - 1)` block.
    """
    return np.asarray(problem.L[1:, 1:], dtype=np.float64)
