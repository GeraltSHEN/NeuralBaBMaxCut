from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from bab_functions import evaluate_solution, initialize_bab_solution
    from max_cut_pp import BabNode
    from max_cut_sp import Problem
except ImportError:  # pragma: no cover
    from .bab_functions import evaluate_solution, initialize_bab_solution
    from .max_cut_pp import BabNode
    from .max_cut_sp import Problem


@dataclass(slots=True)
class HeuristicResult:
    solution: np.ndarray
    value: float
    lifted_spins: np.ndarray


def psd_factor_from_matrix(X: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """
    Return Z such that X_+ = Z Z^T for the positive-eigenvalue part of X.

    This is the NumPy equivalent of MADAM's `project_SDP`, where the columns
    of `Z` are the positive eigenvectors scaled by sqrt(eigenvalue).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] != X.shape[1]:
        raise ValueError(f"X must be square, got shape {X.shape}.")

    sym_X = 0.5 * (X + X.T)
    eigenvalues, eigenvectors = np.linalg.eigh(sym_X)
    keep = eigenvalues > tol
    if not np.any(keep):
        return np.zeros((X.shape[0], 0), dtype=np.float64)

    return eigenvectors[:, keep] * np.sqrt(eigenvalues[keep])


def _coerce_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def spins_from_random_hyperplane(
    embedding: np.ndarray,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """
    Goemans-Williamson random hyperplane cut in the lifted spin space.
    """
    embedding = np.asarray(embedding, dtype=np.float64)
    if embedding.ndim != 2:
        raise ValueError(f"embedding must be 2-D, got shape {embedding.shape}.")

    n, rank = embedding.shape
    if rank == 0:
        return np.ones(n, dtype=np.int8)

    generator = _coerce_rng(rng)
    hyperplane = generator.random(rank) - 0.5
    scores = embedding @ hyperplane
    return np.where(scores < 0.0, -1, 1).astype(np.int8, copy=False)


def mc_1opt(
    x: np.ndarray,
    problem: Problem,
    improvement_tol: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """
    Port of MADAM's `mc_1opt` working on the lifted {-1, 1} subproblem.
    """
    spins = np.asarray(x, dtype=np.int8).copy()
    if spins.ndim != 1 or spins.shape[0] != problem.n:
        raise ValueError(f"x must have shape {(problem.n,)}, got {spins.shape}.")

    L = np.asarray(problem.L, dtype=np.float64)
    Lx = L @ spins.astype(np.float64)
    diagonal = np.diag(L)
    delta = diagonal - spins * Lx

    index = int(np.argmax(delta))
    best = float(delta[index])

    while best > improvement_tol:
        nonzero = np.abs(L[:, index]) > improvement_tol
        if spins[index] > 0:
            Lx[nonzero] -= 2.0 * L[nonzero, index]
        else:
            Lx[nonzero] += 2.0 * L[nonzero, index]

        spins[index] *= -1
        delta = diagonal - spins * Lx
        index = int(np.argmax(delta))
        best = float(delta[index])

    cost = float(spins.astype(np.float64) @ L @ spins.astype(np.float64))
    return spins, cost


def lifted_spins_to_full_solution(node: BabNode, lifted_spins: np.ndarray) -> np.ndarray:
    """
    Convert the lifted {-1, 1} subproblem assignment back to the full 0/1 B&B vector.

    The lifted/reference variable is stored at index 0 in the Python formulation,
    so free variables are read from indices 1: and interpreted relative to the
    reference spin.
    """
    lifted_spins = np.asarray(lifted_spins, dtype=np.int8)
    num_free = int(np.count_nonzero(~node.xfixed))
    expected_shape = (num_free + 1,)
    if lifted_spins.ndim != 1 or lifted_spins.shape != expected_shape:
        raise ValueError(f"lifted_spins must have shape {expected_shape}, got {lifted_spins.shape}.")

    reference_spin = int(lifted_spins[0])
    free_binary = ((reference_spin * lifted_spins[1:] + 1) // 2).astype(np.int8, copy=False)

    solution = node.sol.copy()
    solution[~node.xfixed] = free_binary
    return solution


def update_best(
    problem0: Problem,
    xbest: np.ndarray,
    xnew: np.ndarray,
    best: float,
) -> tuple[np.ndarray, float, bool]:
    heur_val = evaluate_solution(problem0, xnew)
    if heur_val > best:
        return np.asarray(xnew, dtype=np.int8).copy(), float(heur_val), True
    return np.asarray(xbest, dtype=np.int8).copy(), float(best), False


def gw_heuristic(
    problem0: Problem,
    subproblem: Problem,
    node: BabNode,
    *,
    X: np.ndarray | None = None,
    embedding: np.ndarray | None = None,
    xbest: np.ndarray | None = None,
    num_hyperplanes: int | None = None,
    rng: np.random.Generator | int | None = None,
    improvement_tol: float = 1e-3,
) -> HeuristicResult:
    """
    Python port of MADAM's `GW_heuristic`.

    Supply either:
    - `X`: a PSD matrix from the relaxed subproblem, or
    - `embedding`: a factor with rows as lifted vectors and columns as the
      positive-eigenvalue coordinates.
    """
    if embedding is None:
        if X is None:
            raise ValueError("Either X or embedding must be provided.")
        embedding = psd_factor_from_matrix(X)
    else:
        embedding = np.asarray(embedding, dtype=np.float64)

    if embedding.ndim != 2 or embedding.shape[0] != subproblem.n:
        raise ValueError(f"embedding must have shape ({subproblem.n}, rank), got {embedding.shape}.")

    generator = _coerce_rng(rng)
    rounds = problem0.n if num_hyperplanes is None else int(num_hyperplanes)
    if rounds <= 0:
        raise ValueError("num_hyperplanes must be positive.")

    if xbest is None:
        best_solution = initialize_bab_solution(problem0)
    else:
        best_solution = np.asarray(xbest, dtype=np.int8).copy()
        if best_solution.ndim != 1 or best_solution.shape[0] != problem0.bab_pb_size:
            raise ValueError(
                f"xbest must have shape {(problem0.bab_pb_size,)}, got {best_solution.shape}."
            )

    best_solution[node.xfixed] = node.sol[node.xfixed]

    best_value = evaluate_solution(problem0, best_solution)
    best_lifted_spins = np.ones(subproblem.n, dtype=np.int8)

    for _ in range(rounds):
        lifted_spins = spins_from_random_hyperplane(embedding, generator)
        lifted_spins, _ = mc_1opt(lifted_spins, subproblem, improvement_tol=improvement_tol)
        candidate = lifted_spins_to_full_solution(node, lifted_spins)
        best_solution, best_value, improved = update_best(problem0, best_solution, candidate, best_value)
        if improved:
            best_lifted_spins = lifted_spins.copy()

    return HeuristicResult(
        solution=best_solution,
        value=float(best_value),
        lifted_spins=best_lifted_spins,
    )


def run_heuristic(
    problem0: Problem,
    subproblem: Problem,
    node: BabNode,
    *,
    X: np.ndarray | None = None,
    embedding: np.ndarray | None = None,
    xbest: np.ndarray | None = None,
    rng: np.random.Generator | int | None = None,
    improvement_tol: float = 1e-3,
) -> HeuristicResult:
    """
    Port of MADAM's `runHeuristic`, which currently just calls GW with
    `num_hyperplanes = problem0.n`.
    """
    return gw_heuristic(
        problem0,
        subproblem,
        node,
        X=X,
        embedding=embedding,
        xbest=xbest,
        num_hyperplanes=problem0.n,
        rng=rng,
        improvement_tol=improvement_tol,
    )
