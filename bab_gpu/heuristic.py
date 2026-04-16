from __future__ import annotations

from dataclasses import dataclass

import torch

from .bab_functions import initialize_bab_solution
from .max_cut_pp import BabNode
from .max_cut_sp import Problem, extract_branch_quadratic


@dataclass(slots=True)
class HeuristicResult:
    solution: torch.Tensor
    value: float
    lifted_spins: torch.Tensor


def psd_factor_from_matrix(X: torch.Tensor, tol: float = 1e-8) -> torch.Tensor:
    """
    Return Z such that X_+ = Z Z^T for the positive-eigenvalue part of X.
    """
    X_t = torch.as_tensor(X, dtype=torch.float64)
    if X_t.ndim != 2 or X_t.shape[0] != X_t.shape[1]:
        raise ValueError(f"X must be square, got shape {tuple(X_t.shape)}.")

    sym_X = 0.5 * (X_t + X_t.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(sym_X)
    keep = eigenvalues > tol
    if not bool(torch.any(keep).item()):
        return torch.zeros((X_t.shape[0], 0), dtype=torch.float64, device=X_t.device)

    return eigenvectors[:, keep] * torch.sqrt(eigenvalues[keep])


def _coerce_rng(rng: torch.Generator | int | None, device: torch.device) -> torch.Generator:
    if isinstance(rng, torch.Generator):
        return rng
    generator = torch.Generator(device=device)
    if isinstance(rng, int):
        generator.manual_seed(rng)
    return generator


def spins_from_random_hyperplane(
    embedding: torch.Tensor,
    rng: torch.Generator | int | None = None,
) -> torch.Tensor:
    """
    Goemans-Williamson random hyperplane cut in the lifted spin space.
    """
    emb = torch.as_tensor(embedding, dtype=torch.float64)
    if emb.ndim != 2:
        raise ValueError(f"embedding must be 2-D, got shape {tuple(emb.shape)}.")

    n, rank = int(emb.shape[0]), int(emb.shape[1])
    if rank == 0:
        return torch.ones(n, dtype=torch.int8, device=emb.device)

    generator = _coerce_rng(rng, emb.device)
    hyperplane = torch.rand(rank, dtype=emb.dtype, device=emb.device, generator=generator) - 0.5
    scores = emb @ hyperplane
    return (2 * (scores >= 0.0).to(torch.int8)) - 1


def mc_1opt(
    x: torch.Tensor,
    problem: Problem,
    improvement_tol: float = 1e-3,
) -> tuple[torch.Tensor, float]:
    """
    Single-solution local search, kept for parity/debug use.
    """
    refined = mc_1opt_batch(
        torch.as_tensor(x, dtype=torch.int8, device=problem.L.device).view(1, -1),
        problem,
        improvement_tol=improvement_tol,
    )[0]
    spins_f = refined.to(dtype=torch.float64)
    cost = float((spins_f @ problem.L.to(dtype=torch.float64) @ spins_f).item())
    return refined, cost


def mc_1opt_batch(
    spins: torch.Tensor,
    problem: Problem,
    improvement_tol: float = 1e-3,
    *,
    max_iterations: int | None = None,
) -> torch.Tensor:
    """
    Batched variant of MADAM's mc_1opt.

    `spins` shape: [batch, n], each entry in {-1, 1}.
    """
    spins_f = torch.as_tensor(spins, dtype=torch.float64, device=problem.L.device).clone()
    if spins_f.ndim != 2 or int(spins_f.shape[1]) != problem.n:
        raise ValueError(f"spins must have shape (batch, {problem.n}), got {tuple(spins_f.shape)}.")

    batch_size = int(spins_f.shape[0])
    if batch_size == 0:
        return spins_f.to(dtype=torch.int8)

    L = problem.L.to(dtype=torch.float64)
    diagonal = torch.diagonal(L)
    Lx = spins_f @ L.T
    delta = diagonal.unsqueeze(0) - spins_f * Lx
    indices = torch.argmax(delta, dim=1)
    best = delta.gather(1, indices[:, None]).squeeze(1)

    max_iters = int(problem.n * 8 if max_iterations is None else max_iterations)
    if max_iters <= 0:
        raise ValueError("max_iterations must be positive.")

    for _ in range(max_iters):
        active = best > improvement_tol
        if not bool(torch.any(active).item()):
            break

        active_rows = torch.where(active)[0]
        active_cols = indices[active_rows]

        active_spin = spins_f[active_rows, active_cols]
        active_cols_matrix = L[:, active_cols].T

        updated_Lx = Lx[active_rows] - (2.0 * active_spin).unsqueeze(1) * active_cols_matrix
        Lx[active_rows] = updated_Lx
        spins_f[active_rows, active_cols] = -active_spin

        delta_active = diagonal.unsqueeze(0) - spins_f[active_rows] * updated_Lx
        new_indices = torch.argmax(delta_active, dim=1)
        indices[active_rows] = new_indices
        best[active_rows] = delta_active.gather(1, new_indices[:, None]).squeeze(1)

    return spins_f.to(dtype=torch.int8)


def lifted_spins_to_full_solution(node: BabNode, lifted_spins: torch.Tensor) -> torch.Tensor:
    """
    Convert lifted {-1, 1} assignment to full 0/1 B&B vector.
    """
    lifted = torch.as_tensor(lifted_spins, dtype=torch.int8, device=node.sol.device)
    num_free = int((~node.xfixed).sum().item())
    expected_shape = (num_free + 1,)
    if lifted.ndim != 1 or tuple(lifted.shape) != expected_shape:
        raise ValueError(f"lifted_spins must have shape {expected_shape}, got {tuple(lifted.shape)}.")

    reference_spin = lifted[0].to(torch.int16)
    free_binary = ((reference_spin * lifted[1:].to(torch.int16) + 1) // 2).to(torch.int8)

    solution = node.sol.clone()
    solution[~node.xfixed] = free_binary
    return solution


def _evaluate_solution_fast(branch_block: torch.Tensor, solution: torch.Tensor) -> torch.Tensor:
    x = solution.to(dtype=torch.float64)
    return x @ branch_block @ x


def _evaluate_solutions_batch(branch_block: torch.Tensor, solutions: torch.Tensor) -> torch.Tensor:
    x = solutions.to(dtype=torch.float64)
    return (x @ branch_block * x).sum(dim=1)


def gw_heuristic(
    problem0: Problem,
    subproblem: Problem,
    node: BabNode,
    *,
    X: torch.Tensor | None = None,
    embedding: torch.Tensor | None = None,
    xbest: torch.Tensor | None = None,
    num_hyperplanes: int | None = None,
    rng: torch.Generator | int | None = None,
    improvement_tol: float = 1e-3,
) -> HeuristicResult:
    """
    GPU-native batched GW heuristic + batched 1-opt local search.
    """
    device = problem0.L.device
    if device.type != "cuda":
        raise RuntimeError(f"bab_gpu heuristic must run on CUDA, got {device}.")

    if embedding is None:
        if X is None:
            raise ValueError("Either X or embedding must be provided.")
        embedding_t = psd_factor_from_matrix(X).to(device=device)
    else:
        embedding_t = torch.as_tensor(embedding, dtype=torch.float64, device=device)

    if embedding_t.ndim != 2 or int(embedding_t.shape[0]) != subproblem.n:
        raise ValueError(f"embedding must have shape ({subproblem.n}, rank), got {tuple(embedding_t.shape)}.")

    rounds = problem0.n if num_hyperplanes is None else int(num_hyperplanes)
    if rounds <= 0:
        raise ValueError("num_hyperplanes must be positive.")

    if xbest is None:
        best_solution = initialize_bab_solution(problem0)
    else:
        best_solution = torch.as_tensor(xbest, dtype=torch.int8, device=device).clone()
        if best_solution.ndim != 1 or int(best_solution.shape[0]) != problem0.bab_pb_size:
            raise ValueError(f"xbest must have shape {(problem0.bab_pb_size,)}, got {tuple(best_solution.shape)}.")
    best_solution[node.xfixed] = node.sol[node.xfixed]

    branch_block = extract_branch_quadratic(problem0).to(dtype=torch.float64, device=device)
    best_value_t = _evaluate_solution_fast(branch_block, best_solution)
    best_lifted_spins = torch.ones(subproblem.n, dtype=torch.int8, device=device)

    rank = int(embedding_t.shape[1])
    if rank == 0:
        lifted_spins = torch.ones((rounds, subproblem.n), dtype=torch.int8, device=device)
    else:
        generator = _coerce_rng(rng, device)
        hyperplanes = torch.rand((rounds, rank), dtype=embedding_t.dtype, device=device, generator=generator) - 0.5
        scores = hyperplanes @ embedding_t.T
        lifted_spins = (2 * (scores >= 0.0).to(torch.int8)) - 1

    lifted_spins = mc_1opt_batch(lifted_spins, subproblem, improvement_tol=improvement_tol)

    free_mask = ~node.xfixed
    num_free = int(free_mask.sum().item())
    if int(lifted_spins.shape[1]) != num_free + 1:
        raise ValueError(
            f"lifted spins width mismatch: got {int(lifted_spins.shape[1])}, expected {num_free + 1}."
        )

    reference = lifted_spins[:, :1].to(torch.int16)
    free_binary = ((reference * lifted_spins[:, 1:].to(torch.int16) + 1) // 2).to(torch.int8)
    candidates = node.sol.unsqueeze(0).expand(rounds, -1).clone()
    candidates[:, free_mask] = free_binary
    candidate_values = _evaluate_solutions_batch(branch_block, candidates)

    best_candidate_idx = int(torch.argmax(candidate_values).item())
    best_candidate_value = candidate_values[best_candidate_idx]
    if bool((best_candidate_value > best_value_t).item()):
        best_solution = candidates[best_candidate_idx].clone()
        best_value_t = best_candidate_value
        best_lifted_spins = lifted_spins[best_candidate_idx].clone()

    return HeuristicResult(
        solution=best_solution,
        value=float(best_value_t.item()),
        lifted_spins=best_lifted_spins,
    )


def run_heuristic(
    problem0: Problem,
    subproblem: Problem,
    node: BabNode,
    *,
    X: torch.Tensor | None = None,
    embedding: torch.Tensor | None = None,
    xbest: torch.Tensor | None = None,
    rng: torch.Generator | int | None = None,
    improvement_tol: float = 1e-3,
) -> HeuristicResult:
    """
    Port of MADAM's runHeuristic, currently GW with rounds=problem0.n.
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
