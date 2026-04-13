from __future__ import annotations

from dataclasses import dataclass

import torch

from .max_cut_sp import Problem, extract_branch_quadratic


class BabNode:
    """
    Torch-native branch-and-bound node.

    `xfixed`, `sol`, and `fracsol` stay on CUDA for method='gnn'.
    """

    def __init__(
        self,
        xfixed: torch.Tensor,
        sol: torch.Tensor,
        fracsol: torch.Tensor | None = None,
        level: int = 0,
        upper_bound: float | None = None,
    ) -> None:
        if not isinstance(xfixed, torch.Tensor) or not isinstance(sol, torch.Tensor):
            raise TypeError("xfixed and sol must be torch.Tensors.")
        if xfixed.ndim != 1 or sol.ndim != 1:
            raise ValueError("xfixed and sol must be 1-D tensors.")
        if xfixed.shape != sol.shape:
            raise ValueError(f"xfixed has shape {tuple(xfixed.shape)} but sol has shape {tuple(sol.shape)}.")

        self.xfixed = xfixed.to(dtype=torch.bool)
        self.sol = sol.to(dtype=torch.int8, device=self.xfixed.device)
        if not bool(torch.all((self.sol == 0) | (self.sol == 1)).item()):
            raise ValueError("sol must contain only 0/1 values.")

        self.fracsol = None if fracsol is None else fracsol.to(dtype=torch.float64, device=self.xfixed.device)
        self.level = int(level)
        self.upper_bound = None if upper_bound is None else float(upper_bound)


@dataclass(slots=True)
class ReducedQuadraticForm:
    B: torch.Tensor
    r: torch.Tensor
    c: float


def new_root_node(problem: Problem) -> BabNode:
    size = problem.bab_pb_size
    device = problem.L.device
    return BabNode(
        xfixed=torch.zeros(size, dtype=torch.bool, device=device),
        sol=torch.zeros(size, dtype=torch.int8, device=device),
        fracsol=None,
        level=0,
    )


def new_child_node(parent: BabNode) -> BabNode:
    zeros = torch.zeros_like(parent.sol)
    sol = torch.where(parent.xfixed, parent.sol, zeros)
    return BabNode(
        xfixed=parent.xfixed.clone(),
        sol=sol,
        fracsol=None,
        level=parent.level + 1,
    )


def count_fixed_variables(node: BabNode) -> int:
    return int(node.xfixed.sum().item())


def reduce_quadratic_form(node: BabNode, problem: Problem) -> ReducedQuadraticForm:
    if int(node.xfixed.shape[0]) != problem.bab_pb_size:
        raise ValueError(
            f"Node has {int(node.xfixed.shape[0])} branch variables but problem expects {problem.bab_pb_size}."
        )

    A = extract_branch_quadratic(problem)
    fixed = torch.where(node.xfixed)[0]
    unfixed = torch.where(~node.xfixed)[0]

    B = A.index_select(0, unfixed).index_select(1, unfixed).clone()

    if fixed.numel() > 0:
        a = node.sol.index_select(0, fixed).to(dtype=torch.float64)
        A_ff = A.index_select(0, fixed).index_select(1, fixed)
        c = float((a @ A_ff @ a).item())

        fixed_vals = node.sol.index_select(0, fixed)
        fixed_one = fixed[fixed_vals == 1]
        if fixed_one.numel() > 0:
            r = A.index_select(0, unfixed).index_select(1, fixed_one).sum(dim=1)
        else:
            r = torch.zeros(unfixed.shape[0], dtype=torch.float64, device=A.device)
    else:
        c = 0.0
        r = torch.zeros(unfixed.shape[0], dtype=torch.float64, device=A.device)

    return ReducedQuadraticForm(B=B, r=r, c=c)


def get_fixed_value(node: BabNode, problem: Problem) -> float:
    return reduce_quadratic_form(node, problem).c


def build_pp_lifted_matrix(reduced: ReducedQuadraticForm) -> torch.Tensor:
    B = reduced.B.to(dtype=torch.float64)
    r = reduced.r.to(dtype=torch.float64, device=B.device)

    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError(f"reduced.B must be square, got shape {tuple(B.shape)}.")
    if r.ndim != 1 or r.shape[0] != B.shape[0]:
        raise ValueError(f"reduced.r has shape {tuple(r.shape)}, expected {(int(B.shape[0]),)}.")

    m = int(B.shape[0])
    lifted = torch.zeros((m + 1, m + 1), dtype=torch.float64, device=B.device)

    if m:
        spin_affine = B.sum(dim=1) + 2.0 * r
        lifted[0, 0] = spin_affine.sum()
        lifted[0, 1:] = spin_affine
        lifted[1:, 0] = spin_affine
        lifted[1:, 1:] = B

        diag_idx = torch.arange(m, device=B.device, dtype=torch.long) + 1
        lifted[diag_idx, diag_idx] += 2.0 * r

    return 0.25 * lifted


def reconstruct_graph_laplacian_from_pp(pp: Problem) -> torch.Tensor:
    A = 4.0 * pp.L[1:, 1:]
    w = 4.0 * pp.L[0, 1:]
    n = pp.n

    laplacian = torch.zeros((n, n), dtype=torch.float64, device=pp.L.device)
    laplacian[0, 0] = w.sum()
    laplacian[0, 1:] = -w
    laplacian[1:, 0] = -w
    laplacian[1:, 1:] = A
    return laplacian


def create_subproblem(node: BabNode, problem: Problem) -> Problem:
    reduced = reduce_quadratic_form(node, problem)
    lifted = build_pp_lifted_matrix(reduced)
    return Problem(L=lifted, n=int(lifted.shape[0]))


def evaluate_node(node: BabNode, problem: Problem) -> tuple[Problem, float]:
    reduced = reduce_quadratic_form(node, problem)
    pp = Problem(L=build_pp_lifted_matrix(reduced), n=int(reduced.B.shape[0] + 1))
    return pp, reduced.c
