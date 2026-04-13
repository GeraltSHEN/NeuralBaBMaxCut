from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
from torch_geometric.data import Batch, HeteroData

from .bab_functions import RelaxationResult, fractional_solution_from_pp_matrix, store_fractional_solution
from .heuristic import HeuristicResult, run_heuristic
from .max_cut_pp import BabNode, evaluate_node
from .max_cut_sp import Problem


INTEGER_UB_LB_GAP = 1.0
_GNN_BATCH_CACHE: dict[tuple[str, int], Batch] = {}


@dataclass(slots=True)
class RelaxedSdpSolution:
    X: torch.Tensor | None
    objective_value: float
    payload: Any = None


@dataclass(slots=True)
class BoundResult:
    pp: Problem
    X: torch.Tensor | None
    fixed_value: float
    relaxed_value: float
    upper_bound: float
    fracsol: torch.Tensor
    heuristic_result: HeuristicResult | None
    payload: Any = None

    def to_relaxation_result(self) -> RelaxationResult:
        feasible_solution = None if self.heuristic_result is None else self.heuristic_result.solution
        feasible_value = None if self.heuristic_result is None else self.heuristic_result.value
        return RelaxationResult(
            upper_bound=self.upper_bound,
            fracsol=self.fracsol,
            feasible_solution=feasible_solution,
            feasible_value=feasible_value,
            payload=self.payload,
        )


BasicSdpSolver = Callable[[Problem], RelaxedSdpSolution]
BasicSdpSolverName = Literal["gnn"]


def _get_cached_dense_gnn_batch(n: int, device: torch.device) -> Batch:
    key = (str(device), int(n))
    cached = _GNN_BATCH_CACHE.get(key)
    if cached is not None:
        return cached

    diag_idx = torch.arange(n, dtype=torch.long, device=device)
    c2v_idx = torch.stack((diag_idx, diag_idx * n + diag_idx), dim=0)
    c2v_value = torch.ones((n, 1), dtype=torch.float32, device=device)

    vals_idx = torch.arange(n * n, dtype=torch.long, device=device)
    o2v_idx = torch.stack((torch.zeros_like(vals_idx), vals_idx), dim=0)
    o2v_value = torch.zeros((n * n, 1), dtype=torch.float32, device=device)

    graph = HeteroData(
        cons={"num_nodes": n, "x": torch.empty((n, 0), device=device)},
        vals={"num_nodes": n**2, "x": torch.empty((n**2, 0), device=device)},
        obj={"num_nodes": 1, "x": torch.ones((1,), dtype=torch.float32, device=device)},
        cons__to__vals={"edge_index": c2v_idx, "edge_attr": c2v_value},
        obj__to__vals={"edge_index": o2v_idx, "edge_attr": o2v_value},
        b=torch.ones((n,), dtype=torch.float32, device=device),
    )
    batch = Batch.from_data_list([graph], exclude_keys=["x", "nulls", "c_eigval", "c_eigvec"])

    flip_tensor = torch.tensor([1, 0], dtype=torch.long, device=device)
    for edge_type in graph.edge_index_dict:
        src, rel, dst = edge_type
        if src != dst:
            batch[(dst, rel, src)].edge_index = batch[(src, rel, dst)].edge_index[flip_tensor]
            batch[(dst, rel, src)].edge_attr = batch[(src, rel, dst)].edge_attr

    # Single-graph batch: first-order (variable) nodes all belong to batch id 0.
    batch.first_order_batch = torch.zeros(n, dtype=torch.long, device=device)
    _GNN_BATCH_CACHE[key] = batch
    return batch


def _reconstruct_laplacian_adjacency_from_pp(pp: Problem, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # Recover Laplacian/adjacency directly from lifted PP matrix:
    # A = 4*L[1:,1:], w = 4*L[0,1:].
    n = pp.n
    A = 4.0 * pp.L[1:, 1:]
    w = 4.0 * pp.L[0, 1:]

    laplacian_pp = torch.zeros((n, n), dtype=torch.float64, device=device)
    laplacian_pp[0, 0] = w.sum()
    laplacian_pp[0, 1:] = -w
    laplacian_pp[1:, 0] = -w
    laplacian_pp[1:, 1:] = A

    adjacency_pp = torch.zeros((n, n), dtype=torch.float64, device=device)
    adjacency_pp[0, 1:] = w
    adjacency_pp[1:, 0] = w
    adjacency_pp[1:, 1:] = -A
    if n > 1:
        adjacency_pp[1:, 1:].fill_diagonal_(0.0)
    adjacency_pp[0, 0] = 0.0
    return laplacian_pp, adjacency_pp


def _update_cached_batch_objective_edge_attr(batch: Batch, adjacency_pp: torch.Tensor) -> None:
    flat_adj = adjacency_pp.to(dtype=torch.float32).reshape(-1, 1)
    batch[("obj", "to", "vals")].edge_attr.copy_(flat_adj)
    rev_key = ("vals", "to", "obj")
    if rev_key in batch.edge_types:
        batch[rev_key].edge_attr.copy_(flat_adj)


def _build_gnn_batch_from_pp(pp: Problem, device: torch.device):
    laplacian_pp, adjacency_pp = _reconstruct_laplacian_adjacency_from_pp(pp, device)

    batch = _get_cached_dense_gnn_batch(pp.n, device)
    _update_cached_batch_objective_edge_attr(batch, adjacency_pp)
    return batch, laplacian_pp, adjacency_pp


def _resolve_model_device(model: Any, device: str | None) -> torch.device:
    if device is None:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        model_device = torch.device(device)
    return model_device


def _assert_cuda_tensor(name: str, tensor: torch.Tensor | None) -> None:
    if tensor is None:
        return
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} is expected to be a torch.Tensor, got {type(tensor)}")
    if tensor.device.type != "cuda":
        raise RuntimeError(f"{name} must be on CUDA for bab_gpu, got device={tensor.device}.")


def solve_basic_sdp_gnn(
    pp: Problem,
    *,
    model: Any | None = None,
    device: str | None = None,
    primal_model: Any | None = None,
    primal_device: str | None = None,
) -> RelaxedSdpSolution:
    """
    Solve the basic SDP approximately with a trained GNN on CUDA.
    """
    if model is None:
        raise ValueError("`model` must be provided for solve_basic_sdp_gnn.")

    model_device = _resolve_model_device(model, device)
    if model_device.type != "cuda":
        raise RuntimeError(
            "bab_gpu with method='gnn' requires CUDA. "
            f"Resolved model device is {model_device}."
        )

    data, laplacian_pp, adjacency_pp = _build_gnn_batch_from_pp(pp, model_device)

    model.eval()
    with torch.no_grad():
        _assert_cuda_tensor("data.b", data.b)

        pred_X, pred_y, pred_S, C, b = model(data)
        _assert_cuda_tensor("pred_y", pred_y)
        _assert_cuda_tensor("pred_S", pred_S)
        _assert_cuda_tensor("C", C)
        _assert_cuda_tensor("b", b)

        if pred_y is None:
            raise ValueError(
                "The provided GNN checkpoint does not predict dual variables `y`. "
                "B&B upper bounds require a dual-capable model (target='dual' or 'primal+dual')."
            )

        dual_objective = (pred_y * b).sum(1)[0]
        lap_t = laplacian_pp.to(dtype=pred_y.dtype, device=pred_y.device)
        degree_sum = torch.diagonal(lap_t).sum()
        relaxed_value = 0.25 * (degree_sum - dual_objective)

        pred_X_t = pred_X[0].detach() if pred_X is not None else None

    heuristic_source = "dual"
    if pred_X_t is None and primal_model is not None:
        primal_model_device = _resolve_model_device(primal_model, primal_device)
        if primal_model_device.type != "cuda":
            raise RuntimeError(
                "Primal model in bab_gpu must be on CUDA. "
                f"Resolved primal model device is {primal_model_device}."
            )

        primal_data, _, _ = _build_gnn_batch_from_pp(pp, primal_model_device)
        primal_model.eval()
        with torch.no_grad():
            primal_pred_X, _, _, _, _ = primal_model(primal_data)
            if primal_pred_X is not None:
                pred_X_t = primal_pred_X[0].detach()
                heuristic_source = "primal"
            else:
                heuristic_source = "none"
    elif pred_X_t is None:
        heuristic_source = "none"

    if pred_X_t is not None:
        _assert_cuda_tensor("pred_X", pred_X_t)

    return RelaxedSdpSolution(
        X=pred_X_t,
        objective_value=float(relaxed_value.item()),
        payload={
            "laplacian_pp": laplacian_pp.detach(),
            "adjacency_pp": adjacency_pp.detach(),
            "pred_S": pred_S[0].detach(),
            "pred_y": pred_y[0].detach(),
            "dual_objective": float(dual_objective.item()),
            "degree_sum": float(degree_sum.item()),
            "heuristic_source": heuristic_source,
            "device": str(model_device),
        },
    )


def make_gnn_sdp_solver(
    model: Any,
    *,
    device: str | None = None,
    primal_model: Any | None = None,
    primal_device: str | None = None,
) -> BasicSdpSolver:
    def _solver(pp: Problem) -> RelaxedSdpSolution:
        return solve_basic_sdp_gnn(
            pp,
            model=model,
            device=device,
            primal_model=primal_model,
            primal_device=primal_device,
        )

    return _solver


def resolve_basic_sdp_solver(
    sdp_solver: BasicSdpSolver | BasicSdpSolverName,
    *,
    gnn_model: Any | None = None,
    gnn_device: str | None = None,
    gnn_primal_model: Any | None = None,
    gnn_primal_device: str | None = None,
) -> BasicSdpSolver:
    if callable(sdp_solver):
        if sdp_solver is solve_basic_sdp_gnn:
            if gnn_model is None:
                raise ValueError("`gnn_model` must be provided when sdp_solver is solve_basic_sdp_gnn.")
            return make_gnn_sdp_solver(
                gnn_model,
                device=gnn_device,
                primal_model=gnn_primal_model,
                primal_device=gnn_primal_device,
            )
        return sdp_solver

    solver_name = str(sdp_solver).strip().lower()
    if solver_name == "gnn":
        if gnn_model is None:
            raise ValueError("`gnn_model` must be provided when sdp_solver='gnn'.")
        return make_gnn_sdp_solver(
            gnn_model,
            device=gnn_device,
            primal_model=gnn_primal_model,
            primal_device=gnn_primal_device,
        )

    raise ValueError(
        f"Unsupported sdp_solver '{sdp_solver}' for bab_gpu. "
        "Use 'gnn' or pass a callable."
    )


def evaluate_basic_sdp_bound(
    node: BabNode,
    problem: Problem,
    sdp_solver: BasicSdpSolver,
    *,
    use_heuristic: bool = True,
    heuristic_runner: Callable[..., HeuristicResult] = run_heuristic,
    heuristic_xbest: torch.Tensor | None = None,
    heuristic_rng: torch.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> BoundResult:
    pp, fixed_value = evaluate_node(node, problem)
    relaxed = sdp_solver(pp)
    if relaxed.X is None:
        num_free = int((~node.xfixed).sum().item())
        fracsol = store_fractional_solution(
            node,
            torch.full((num_free,), 0.5, dtype=torch.float64, device=node.sol.device),
        )
    else:
        fracsol = fractional_solution_from_pp_matrix(node, relaxed.X)

    heuristic_result = None
    if use_heuristic and relaxed.X is not None:
        heuristic_result = heuristic_runner(
            problem,
            pp,
            node,
            X=relaxed.X,
            xbest=heuristic_xbest,
            rng=heuristic_rng,
            improvement_tol=heuristic_improvement_tol,
        )

    upper_bound = float(relaxed.objective_value + fixed_value)
    payload = {
        "pp": pp,
        "X_opt": relaxed.X,
        "fixed_value": float(fixed_value),
        "relaxed_value": float(relaxed.objective_value),
        "solver_payload": relaxed.payload,
        "heuristic_lifted_spins": None if heuristic_result is None else heuristic_result.lifted_spins,
    }
    return BoundResult(
        pp=pp,
        X=relaxed.X,
        fixed_value=float(fixed_value),
        relaxed_value=float(relaxed.objective_value),
        upper_bound=upper_bound,
        fracsol=fracsol,
        heuristic_result=heuristic_result,
        payload=payload,
    )


def make_relaxation_callback(
    sdp_solver: BasicSdpSolver | BasicSdpSolverName = "gnn",
    *,
    gnn_model: Any | None = None,
    gnn_device: str | None = None,
    gnn_primal_model: Any | None = None,
    gnn_primal_device: str | None = None,
    use_heuristic: bool = True,
    heuristic_runner: Callable[..., HeuristicResult] = run_heuristic,
    heuristic_xbest: torch.Tensor | None = None,
    heuristic_rng: torch.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    resolved_solver = resolve_basic_sdp_solver(
        sdp_solver,
        gnn_model=gnn_model,
        gnn_device=gnn_device,
        gnn_primal_model=gnn_primal_model,
        gnn_primal_device=gnn_primal_device,
    )

    def relaxation(node: BabNode, problem: Problem) -> RelaxationResult:
        bound = evaluate_basic_sdp_bound(
            node,
            problem,
            sdp_solver=resolved_solver,
            use_heuristic=use_heuristic,
            heuristic_runner=heuristic_runner,
            heuristic_xbest=heuristic_xbest,
            heuristic_rng=heuristic_rng,
            heuristic_improvement_tol=heuristic_improvement_tol,
        )
        return bound.to_relaxation_result()

    return relaxation


def make_gnn_relaxation(
    model: Any,
    *,
    device: str | None = None,
    primal_model: Any | None = None,
    primal_device: str | None = None,
    use_heuristic: bool = True,
    heuristic_xbest: torch.Tensor | None = None,
    heuristic_rng: torch.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    return make_relaxation_callback(
        "gnn",
        gnn_model=model,
        gnn_device=device,
        gnn_primal_model=primal_model,
        gnn_primal_device=primal_device,
        use_heuristic=use_heuristic,
        heuristic_xbest=heuristic_xbest,
        heuristic_rng=heuristic_rng,
        heuristic_improvement_tol=heuristic_improvement_tol,
    )
