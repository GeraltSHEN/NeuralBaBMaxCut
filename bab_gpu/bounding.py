from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
from torch_geometric.data import Batch, HeteroData

from .bab_functions import RelaxationResult, fractional_solution_from_pp_matrix, store_fractional_solution
from .heuristic import HeuristicResult, gw_heuristic_batch, run_heuristic
from .max_cut_pp import BabNode, evaluate_node
from .max_cut_sp import Problem

INTEGER_UB_LB_GAP = 1.0


@dataclass(slots=True)
class RelaxedSdpSolution:
    X: torch.Tensor | None
    objective_value: float
    payload: Any = None
    V: torch.Tensor | None = None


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


def _build_gnn_batch_from_pp(pp: Problem, device: torch.device):
    c2v_idx = pp.c2v_idx
    c2v_value = pp.c2v_value 
    o2v_idx = pp.o2v_idx
    o2v_value = pp.o2v_value
    b = pp.gnn_rhs

    graph = HeteroData(
        cons={"num_nodes": pp.n, "x": torch.empty((pp.n, 0), device=device)},
        vals={"num_nodes": pp.n**2, "x": torch.empty((pp.n**2, 0), device=device)},
        obj={"num_nodes": 1, "x": torch.ones((1,), dtype=torch.float32, device=device)},
        cons__to__vals={"edge_index": c2v_idx, "edge_attr": c2v_value},
        obj__to__vals={"edge_index": o2v_idx, "edge_attr": o2v_value},
        b=b,
    )
    batch = Batch.from_data_list([graph], exclude_keys=["x", "nulls", "c_eigval", "c_eigvec"])

    flip_tensor = torch.tensor([1, 0], dtype=torch.long, device=device)
    for edge_type in graph.edge_index_dict:
        src, rel, dst = edge_type
        if src != dst:
            batch[(dst, rel, src)].edge_index = batch[(src, rel, dst)].edge_index[flip_tensor]
            batch[(dst, rel, src)].edge_attr = batch[(src, rel, dst)].edge_attr

    batch.first_order_batch = torch.zeros(pp.n, dtype=torch.long, device=device)

    pp.batch = batch
    laplacian_pp = pp.laplacian
    adjacency_pp = pp.adjacency
    return batch, laplacian_pp, adjacency_pp


def _build_gnn_batch_from_pps(pps: list[Problem], device: torch.device):
    graphs = []
    first_order_batch = []
    for batch_idx, pp in enumerate(pps):
        graph = HeteroData(
            cons={"num_nodes": pp.n, "x": torch.empty((pp.n, 0), device=device)},
            vals={"num_nodes": pp.n**2, "x": torch.empty((pp.n**2, 0), device=device)},
            obj={"num_nodes": 1, "x": torch.ones((1,), dtype=torch.float32, device=device)},
            cons__to__vals={"edge_index": pp.c2v_idx, "edge_attr": pp.c2v_value},
            obj__to__vals={"edge_index": pp.o2v_idx, "edge_attr": pp.o2v_value},
            b=pp.gnn_rhs,
        )
        graphs.append(graph)
        first_order_batch.append(torch.full((pp.n,), batch_idx, dtype=torch.long, device=device))

    batch = Batch.from_data_list(graphs, exclude_keys=["x", "nulls", "c_eigval", "c_eigvec"])

    flip_tensor = torch.tensor([1, 0], dtype=torch.long, device=device)
    for edge_type in list(batch.edge_index_dict):
        src, rel, dst = edge_type
        if src != dst:
            batch[(dst, rel, src)].edge_index = batch[(src, rel, dst)].edge_index[flip_tensor]
            batch[(dst, rel, src)].edge_attr = batch[(src, rel, dst)].edge_attr

    batch.first_order_batch = torch.cat(first_order_batch, dim=0)
    for pp in pps:
        pp.batch = batch
    return batch, [pp.laplacian for pp in pps], [pp.adjacency for pp in pps]


def solve_basic_sdp_gnn(
    pp: Problem,
    *,
    model: Any | None = None,
    device: str | None = None,
) -> RelaxedSdpSolution:
    """
    Solve the basic SDP approximately with a trained GNN on CUDA.
    """
    if model is None:
        raise ValueError("`model` must be provided for solve_basic_sdp_gnn.")

    if device is None:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        model_device = torch.device(device)
    if model_device.type != "cuda":
        raise RuntimeError(
            "bab_gpu with method='gnn' requires CUDA. "
            f"Resolved model device is {model_device}."
        )

    data, laplacian_pp, adjacency_pp = _build_gnn_batch_from_pp(pp, model_device)

    model.eval()
    with torch.no_grad():
        pred_X, pred_V, pred_y, pred_S, C, b = model(data)
        if pred_y is None:
            raise ValueError("The provided GNN checkpoint does not predict dual variables `y`. ")

        dual_objective = (pred_y * b).sum(1)[0]
        degree_sum = pp.degree_sum.to(dtype=pred_y.dtype, device=pred_y.device)
        relaxed_value = 0.25 * (degree_sum - dual_objective)

        pred_X_t = pred_X[0].detach() if pred_X is not None else None
        pred_V_t = pred_V[0].detach() if pred_V is not None else None

    heuristic_source = "gnn" if pred_V_t is not None else "none"

    return RelaxedSdpSolution(
        X=pred_X_t,
        V=pred_V_t,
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


def solve_basic_sdp_gnn_batch(
    pps: list[Problem],
    *,
    model: Any | None = None,
    device: str | None = None,
) -> list[RelaxedSdpSolution]:
    if model is None:
        raise ValueError("`model` must be provided for solve_basic_sdp_gnn_batch.")

    if device is None:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        model_device = torch.device(device)
    if model_device.type != "cuda":
        raise RuntimeError(
            "bab_gpu with method='gnn' requires CUDA. "
            f"Resolved model device is {model_device}."
        )

    data, laplacian_pps, adjacency_pps = _build_gnn_batch_from_pps(pps, model_device)

    model.eval()
    with torch.no_grad():
        pred_X, pred_V, pred_y, pred_S, C, b = model(data)
        if pred_y is None:
            raise ValueError("The provided GNN checkpoint does not predict dual variables `y`. ")

        dual_objective = (pred_y * b).sum(1)
        degree_sum = torch.stack([pp.degree_sum.to(dtype=pred_y.dtype, device=pred_y.device) for pp in pps])
        relaxed_values = 0.25 * (degree_sum - dual_objective)

    results = []
    for idx, pp in enumerate(pps):
        n = pp.n
        pred_X_t = pred_X[idx, :n, :n].detach() if pred_X is not None else None
        pred_V_t = pred_V[idx, :n].detach() if pred_V is not None else None
        pred_S_t = pred_S[idx, :n, :n].detach() if pred_S is not None else None
        pred_y_t = pred_y[idx, :n].detach()
        dual_objective_t = dual_objective[idx]
        degree_sum_t = degree_sum[idx]
        heuristic_source = "gnn" if pred_V_t is not None else "none"

        results.append(
            RelaxedSdpSolution(
                X=pred_X_t,
                V=pred_V_t,
                objective_value=float(relaxed_values[idx].item()),
                payload={
                    "laplacian_pp": laplacian_pps[idx].detach(),
                    "adjacency_pp": adjacency_pps[idx].detach(),
                    "pred_S": pred_S_t,
                    "pred_y": pred_y_t,
                    "dual_objective": float(dual_objective_t.item()),
                    "degree_sum": float(degree_sum_t.item()),
                    "heuristic_source": heuristic_source,
                    "device": str(model_device),
                },
            )
        )

    return results


def make_gnn_sdp_solver(
    model: Any,
    *,
    device: str | None = None,
) -> BasicSdpSolver:
    def _solver(pp: Problem) -> RelaxedSdpSolution:
        return solve_basic_sdp_gnn(
            pp,
            model=model,
            device=device,
        )

    def _solve_batch(pps: list[Problem]) -> list[RelaxedSdpSolution]:
        return solve_basic_sdp_gnn_batch(
            pps,
            model=model,
            device=device,
        )

    _solver._solve_batch = _solve_batch
    return _solver


def resolve_basic_sdp_solver(
    sdp_solver: BasicSdpSolver | BasicSdpSolverName,
    *,
    gnn_model: Any | None = None,
    gnn_device: str | None = None,
) -> BasicSdpSolver:
    if callable(sdp_solver):
        if sdp_solver is solve_basic_sdp_gnn:
            if gnn_model is None:
                raise ValueError("`gnn_model` must be provided when sdp_solver is solve_basic_sdp_gnn.")
            return make_gnn_sdp_solver(
                gnn_model,
                device=gnn_device,
            )
        return sdp_solver

    solver_name = str(sdp_solver).strip().lower()
    if solver_name == "gnn":
        if gnn_model is None:
            raise ValueError("`gnn_model` must be provided when sdp_solver='gnn'.")
        return make_gnn_sdp_solver(
            gnn_model,
            device=gnn_device,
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
    if use_heuristic and relaxed.V is not None:
        heuristic_result = heuristic_runner(
            problem,
            pp,
            node,
            embedding=relaxed.V,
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


def evaluate_basic_sdp_bounds(
    nodes: list[BabNode],
    problem: Problem,
    sdp_solver: BasicSdpSolver,
    *,
    use_heuristic: bool = True,
    heuristic_runner: Callable[..., HeuristicResult] = run_heuristic,
    heuristic_xbest: torch.Tensor | None = None,
    heuristic_rng: torch.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> list[BoundResult]:
    pp_fixed = [evaluate_node(node, problem) for node in nodes]
    pps = [item[0] for item in pp_fixed]
    fixed_values = [item[1] for item in pp_fixed]
    solve_batch = getattr(sdp_solver, "_solve_batch", None)
    relaxed_solutions = solve_batch(pps) if solve_batch is not None else [sdp_solver(pp) for pp in pps]

    fracsols = []
    for node, relaxed in zip(nodes, relaxed_solutions):
        if relaxed.X is None:
            free_values = torch.full(
                (int((~node.xfixed).sum().item()),),
                0.5,
                dtype=torch.float64,
                device=node.sol.device,
            )
        else:
            free_values = 0.5 * (relaxed.X[1:, 0].to(dtype=torch.float64, device=node.sol.device) + 1.0)
        fracsol = node.sol.to(dtype=torch.float64).clone()
        fracsol[~node.xfixed] = free_values
        node.fracsol = fracsol
        fracsols.append(fracsol)

    heuristic_results: list[HeuristicResult | None] = [None] * len(nodes)
    if use_heuristic and all(relaxed.V is not None for relaxed in relaxed_solutions):
        if heuristic_runner is run_heuristic:
            heuristic_results = gw_heuristic_batch(
                problem,
                pps,
                nodes,
                [relaxed.V for relaxed in relaxed_solutions],
                xbest=heuristic_xbest,
                rng=heuristic_rng,
                improvement_tol=heuristic_improvement_tol,
            )
        else:
            heuristic_results = [
                heuristic_runner(
                    problem,
                    pp,
                    node,
                    embedding=relaxed.V,
                    xbest=heuristic_xbest,
                    rng=heuristic_rng,
                    improvement_tol=heuristic_improvement_tol,
                )
                for node, pp, relaxed in zip(nodes, pps, relaxed_solutions)
            ]

    bounds = []
    for node, pp, fixed_value, relaxed, fracsol, heuristic_result in zip(
        nodes,
        pps,
        fixed_values,
        relaxed_solutions,
        fracsols,
        heuristic_results,
    ):
        upper_bound = float(relaxed.objective_value + fixed_value)
        payload = {
            "pp": pp,
            "X_opt": relaxed.X,
            "fixed_value": float(fixed_value),
            "relaxed_value": float(relaxed.objective_value),
            "solver_payload": relaxed.payload,
            "heuristic_lifted_spins": None if heuristic_result is None else heuristic_result.lifted_spins,
        }
        bounds.append(
            BoundResult(
                pp=pp,
                X=relaxed.X,
                fixed_value=float(fixed_value),
                relaxed_value=float(relaxed.objective_value),
                upper_bound=upper_bound,
                fracsol=fracsol,
                heuristic_result=heuristic_result,
                payload=payload,
            )
        )

    return bounds


def make_relaxation_callback(
    sdp_solver: BasicSdpSolver | BasicSdpSolverName = "gnn",
    *,
    gnn_model: Any | None = None,
    gnn_device: str | None = None,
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

    def evaluate_batch(nodes: list[BabNode], problem: Problem) -> list[RelaxationResult]:
        bounds = evaluate_basic_sdp_bounds(
            nodes,
            problem,
            sdp_solver=resolved_solver,
            use_heuristic=use_heuristic,
            heuristic_runner=heuristic_runner,
            heuristic_xbest=heuristic_xbest,
            heuristic_rng=heuristic_rng,
            heuristic_improvement_tol=heuristic_improvement_tol,
        )
        return [bound.to_relaxation_result() for bound in bounds]

    relaxation._evaluate_batch = evaluate_batch
    return relaxation


def make_gnn_relaxation(
    model: Any,
    *,
    device: str | None = None,
    use_heuristic: bool = True,
    heuristic_xbest: torch.Tensor | None = None,
    heuristic_rng: torch.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    return make_relaxation_callback(
        "gnn",
        gnn_model=model,
        gnn_device=device,
        use_heuristic=use_heuristic,
        heuristic_xbest=heuristic_xbest,
        heuristic_rng=heuristic_rng,
        heuristic_improvement_tol=heuristic_improvement_tol,
    )
