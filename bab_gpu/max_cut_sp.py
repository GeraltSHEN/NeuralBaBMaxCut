from __future__ import annotations

import torch


class Problem:
    """
    Torch-native lifted objective matrix for branch-and-bound.

    `L` is kept on the target CUDA device to avoid host/device churn in
    method='gnn' branch-and-bound runs.
    """

    def __init__(self, L: torch.Tensor, n: int | None = None) -> None:
        if not isinstance(L, torch.Tensor):
            raise TypeError("L must be a torch.Tensor.")
        if L.ndim != 2 or L.shape[0] != L.shape[1]:
            raise ValueError(f"L must be square, got shape {tuple(L.shape)}.")
        self.L = L
        self.n = int(L.shape[0] if n is None else n)
        if self.n != int(L.shape[0]):
            raise ValueError(f"n={self.n} does not match L shape {tuple(L.shape)}.")

    @property
    def bab_pb_size(self) -> int:
        return self.n - 1


def _as_float64_tensor(
    value: torch.Tensor | list | tuple,
    *,
    device: str | torch.device | None,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.to(dtype=torch.float64)
        if device is not None:
            t = t.to(device)
        return t
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def build_sp_from_laplacian(
    laplacian: torch.Tensor | list | tuple,
    *,
    device: str | torch.device = "cuda",
) -> Problem:
    """
    Build lifted `SP->L` on GPU from a graph Laplacian.
    """
    lap_t = _as_float64_tensor(laplacian, device=device)
    if lap_t.ndim != 2 or lap_t.shape[0] != lap_t.shape[1]:
        raise ValueError(f"laplacian must be square, got shape {tuple(lap_t.shape)}.")

    n = int(lap_t.shape[0])
    if n <= 1:
        raise ValueError("Problem size must be > 1.")

    branch_block = lap_t[1:, 1:]
    row_sums = branch_block.sum(dim=1)

    lifted = torch.zeros((n, n), dtype=torch.float64, device=lap_t.device)
    lifted[0, 0] = row_sums.sum()
    lifted[0, 1:] = row_sums
    lifted[1:, 0] = row_sums
    lifted[1:, 1:] = branch_block
    return Problem(L=lifted, n=n)


def build_sp_from_adjacency(
    adjacency: torch.Tensor | list | tuple,
    *,
    device: str | torch.device = "cuda",
) -> Problem:
    """
    Build lifted `SP->L` on GPU from an adjacency matrix.
    """
    adj_t = _as_float64_tensor(adjacency, device=device)
    if adj_t.ndim != 2 or adj_t.shape[0] != adj_t.shape[1]:
        raise ValueError(f"adjacency must be square, got shape {tuple(adj_t.shape)}.")
    degrees = adj_t.sum(dim=1)
    laplacian = torch.diag(degrees) - adj_t
    return build_sp_from_laplacian(laplacian, device=adj_t.device)


def extract_branch_quadratic(problem: Problem) -> torch.Tensor:
    return problem.L[1:, 1:]
