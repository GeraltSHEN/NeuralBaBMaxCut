from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData

from bab_functions import RelaxationResult, fractional_solution_from_pp_matrix, store_fractional_solution
from heuristic import HeuristicResult, run_heuristic
from max_cut_pp import BabNode, evaluate_node, reconstruct_graph_laplacian_from_pp
from max_cut_sp import Problem
from mosek_solve import solve_max_cut_sdp_mosek

INTEGER_UB_LB_GAP = 1.0


@dataclass(slots=True)
class RelaxedSdpSolution:
    X: np.ndarray | None
    objective_value: float
    payload: Any = None


@dataclass(slots=True)
class BoundResult:
    pp: Problem
    X: np.ndarray | None
    fixed_value: float
    relaxed_value: float
    upper_bound: float
    fracsol: np.ndarray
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
BasicSdpSolverName = Literal["mosek", "gnn", "gnn_augmented_mosek"]


def convert_laplacian_to_adjacency(laplacian: np.ndarray) -> np.ndarray:
    laplacian = np.asarray(laplacian, dtype=np.float64)
    degrees = laplacian.diagonal()
    return (np.diag(degrees) - laplacian).astype(np.float64, copy=False)


def solve_basic_sdp_mosek(pp: Problem) -> RelaxedSdpSolution:
    laplacian_pp = reconstruct_graph_laplacian_from_pp(pp)
    adjacency_pp = convert_laplacian_to_adjacency(laplacian_pp)
    X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek(
        pp.n,
        adjacency_pp,
        problem="primal",
    )
    relaxed_value = float(0.25 * np.trace(laplacian_pp @ X_opt))
    # # recover feasibility (for high tol, i.e., 1e-3)
    # dual_slack = adjacency_pp - np.diag(y_opt)
    # dual_slack = 0.5 * (dual_slack + dual_slack.T)
    # dual_slack_min_eigenvalue = float(np.linalg.eigvalsh(dual_slack)[0])
    # recovered_y_opt = y_opt + min(dual_slack_min_eigenvalue, 0.0)
    # recovered_dobj_val = float(np.sum(recovered_y_opt))
    
    # degree_sum = float(np.trace(laplacian_pp))
    # relaxed_value = 0.25 * (degree_sum - float(dobj_val))
    # relaxed_value = 0.25 * (degree_sum - recovered_dobj_val)
    return RelaxedSdpSolution(
        X=X_opt,
        objective_value=relaxed_value,
        payload={
            "laplacian_pp": laplacian_pp,
            "adjacency_pp": adjacency_pp,
            "S_opt": S_opt,
            "y_opt": y_opt,
            "u_opt": u_opt,
            "pobj_val": pobj_val,
            "dobj_val": dobj_val,
            # "recovered_y_opt": recovered_y_opt,
            # "recovered_dobj_val": recovered_dobj_val,
            # "dual_slack_min_eigenvalue": dual_slack_min_eigenvalue,
            "sol_status": sol_status,
        },
    )


def _dense_constraint_matrix_to_edges(A: np.ndarray):
    A_t = torch.from_numpy(A).float().reshape(-1, A.shape[-1]).T
    where = torch.where(A_t != 0)
    if where[0].numel() == 0:
        return (
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0, 1), dtype=torch.float32),
        )
    return torch.vstack(where), A_t[where][:, None]


def _dense_objective_matrix_to_edges(C: np.ndarray):
    C_t = torch.from_numpy(C).float().reshape(-1)[None]
    where = torch.where(C_t != 0)
    if where[0].numel() == 0:
        return (
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0, 1), dtype=torch.float32),
        )
    return torch.vstack(where), C_t[where][:, None]


def _build_gnn_batch_from_pp(pp: Problem):
    laplacian_pp = reconstruct_graph_laplacian_from_pp(pp)
    adjacency_pp = convert_laplacian_to_adjacency(laplacian_pp)
    n = pp.n

    A = np.zeros((n, n, n), dtype=np.float32)
    idx = np.arange(n)
    A[idx, idx, idx] = 1.0
    b = np.ones(n, dtype=np.float32)

    c2v_idx, c2v_value = _dense_constraint_matrix_to_edges(A)
    o2v_idx, o2v_value = _dense_objective_matrix_to_edges(adjacency_pp)

    graph = HeteroData(
        cons={"num_nodes": n, "x": torch.empty(n, 0)},
        vals={"num_nodes": n ** 2, "x": torch.empty(n ** 2, 0)},
        obj={"num_nodes": 1, "x": torch.ones(1).float()},
        cons__to__vals={"edge_index": c2v_idx, "edge_attr": c2v_value},
        obj__to__vals={"edge_index": o2v_idx, "edge_attr": o2v_value},
        b=torch.from_numpy(b).float(),
    )

    batch = Batch.from_data_list([graph], exclude_keys=["x", "nulls", "c_eigval", "c_eigvec"])
    flip_tensor = torch.tensor([1, 0], dtype=torch.long)
    for edge_type in graph.edge_index_dict:
        src, rel, dst = edge_type
        if src != dst:
            batch[(dst, rel, src)].edge_index = batch[(src, rel, dst)].edge_index[flip_tensor]
            batch[(dst, rel, src)].edge_attr = batch[(src, rel, dst)].edge_attr

    val_nnodes = batch["vals"].ptr[1:] - batch["vals"].ptr[:-1]
    batch.first_order_batch = torch.arange(1, device=val_nnodes.device).repeat_interleave((val_nnodes ** 0.5).long())
    return batch, laplacian_pp, adjacency_pp


def solve_basic_sdp_gnn(
    pp: Problem,
    *,
    model: Any | None = None,
    device: str | None = None,
    primal_model: Any | None = None,
    primal_device: str | None = None,
) -> RelaxedSdpSolution:
    """
    Solve the basic SDP approximately with a trained GNN.

    The `data` object is built from `pp` using the same schema used in
    `bab/generate_data.py` for contracted subproblems:
    - objective matrix `C`: adjacency reconstructed from `pp`,
    - constraints `A, b`: diagonal-equals-one constraints.
    """
    if model is None:
        raise ValueError("`model` must be provided for solve_basic_sdp_gnn.")

    data, laplacian_pp, adjacency_pp = _build_gnn_batch_from_pp(pp)

    if device is None:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        model_device = torch.device(device)


    model.eval()
    with torch.no_grad():
        data = data.to(model_device)
        pred_X, pred_V, pred_y, pred_S, C, b = model(data)
        pred_X_np = pred_X[0].detach().cpu().numpy() if pred_X is not None else None
        if pred_y is None:
            raise ValueError(
                "The provided GNN checkpoint does not predict dual variables `y`. "
                "B&B upper bounds require a dual-capable model (target='dual' or 'primal+dual')."
            )
        # Dual objective should match trainer/eval convention: (pred_y * b).sum(1)
        dual_objective = (pred_y * b).sum(1)[0]

        lap_t = torch.as_tensor(laplacian_pp, dtype=pred_y.dtype, device=pred_y.device)
        degree_sum = torch.diagonal(lap_t).sum()
        relaxed_value = 0.25 * (degree_sum - dual_objective)

    heuristic_source = "dual"
    if pred_X_np is None and primal_model is not None:
        primal_data, _, _ = _build_gnn_batch_from_pp(pp)
        if primal_device is None:
            try:
                primal_model_device = next(primal_model.parameters()).device
            except StopIteration:
                primal_model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            primal_model_device = torch.device(primal_device)

        primal_model.eval()
        with torch.no_grad():
            primal_data = primal_data.to(primal_model_device)
            primal_pred_X, primal_pred_V, _, _, _, _ = primal_model(primal_data)
            if primal_pred_X is not None:
                pred_X_np = primal_pred_X[0].detach().cpu().numpy()
                heuristic_source = "primal"
            else:
                heuristic_source = "none"
    elif pred_X_np is None:
        heuristic_source = "none"

    return RelaxedSdpSolution(
        X=pred_X_np,
        objective_value=float(relaxed_value.item()),
        payload={
            "laplacian_pp": laplacian_pp,
            "adjacency_pp": adjacency_pp,
            "pred_S": pred_S[0].detach().cpu().numpy(),
            "pred_y": pred_y[0].detach().cpu().numpy(),
            "dual_objective": float(dual_objective.item()),
            "degree_sum": float(degree_sum.item()),
            "C": C[0].detach().cpu().numpy(),
            "b": b[0].detach().cpu().numpy(),
            "heuristic_source": heuristic_source,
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
    if solver_name == "mosek":
        return solve_basic_sdp_mosek
    if solver_name == "gnn":
        if gnn_model is None:
            raise ValueError("`gnn_model` must be provided when sdp_solver='gnn'.")
        return make_gnn_sdp_solver(
            gnn_model,
            device=gnn_device,
            primal_model=gnn_primal_model,
            primal_device=gnn_primal_device,
        )
    if solver_name == "gnn_augmented_mosek":
        raise ValueError(
            "sdp_solver='gnn_augmented_mosek' is handled directly in make_relaxation_callback."
        )

    raise ValueError(
        f"Unsupported sdp_solver '{sdp_solver}'. "
        "Use 'mosek', 'gnn', or 'gnn_augmented_mosek', or pass a callable."
    )


def _payload_as_dict(payload: Any) -> dict[str, Any]:
    if payload is None:
        return {}
    if isinstance(payload, dict):
        return dict(payload)
    return {"raw_payload": payload}


def make_gnn_augmented_mosek_relaxation(
    model: Any,
    *,
    device: str | None = None,
    use_heuristic: bool = True,
    heuristic_runner: Callable[..., HeuristicResult] = run_heuristic,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    gnn_solver = make_gnn_sdp_solver(model, device=device)
    current_lower_bound = -np.inf

    def _set_current_lower_bound(value: float) -> None:
        nonlocal current_lower_bound
        current_lower_bound = float(value)

    def relaxation(node: BabNode, problem: Problem) -> RelaxationResult:
        gnn_bound = evaluate_basic_sdp_bound(
            node,
            problem,
            sdp_solver=gnn_solver,
            use_heuristic=False,
            heuristic_runner=heuristic_runner,
            heuristic_xbest=heuristic_xbest,
            heuristic_rng=heuristic_rng,
            heuristic_improvement_tol=heuristic_improvement_tol,
        )

        if gnn_bound.upper_bound < current_lower_bound + INTEGER_UB_LB_GAP:
            result = gnn_bound.to_relaxation_result()
            payload = _payload_as_dict(result.payload)
            payload.update(
                {
                    "screening_solver": "gnn_augmented_mosek",
                    "gnn_screening_upper_bound": float(gnn_bound.upper_bound),
                    "screening_lower_bound": float(current_lower_bound),
                    "gnn_pruned_without_mosek": True,
                    "mosek_pruned_with_screening": False,
                }
            )
            result.payload = payload
            return result

        mosek_bound = evaluate_basic_sdp_bound(
            node,
            problem,
            sdp_solver=solve_basic_sdp_mosek,
            use_heuristic=use_heuristic,
            heuristic_runner=heuristic_runner,
            heuristic_xbest=heuristic_xbest,
            heuristic_rng=heuristic_rng,
            heuristic_improvement_tol=heuristic_improvement_tol,
        )
        mosek_pruned_with_screening = mosek_bound.upper_bound < current_lower_bound + INTEGER_UB_LB_GAP
        result = mosek_bound.to_relaxation_result()
        payload = _payload_as_dict(result.payload)
        payload.update(
            {
                "screening_solver": "gnn_augmented_mosek",
                "gnn_screening_upper_bound": float(gnn_bound.upper_bound),
                "screening_lower_bound": float(current_lower_bound),
                "gnn_pruned_without_mosek": False,
                "mosek_pruned_with_screening": bool(mosek_pruned_with_screening),
            }
        )
        result.payload = payload
        return result

    relaxation._set_current_lower_bound = _set_current_lower_bound
    return relaxation


def evaluate_basic_sdp_bound(
    node: BabNode,
    problem: Problem,
    sdp_solver: BasicSdpSolver = solve_basic_sdp_mosek,
    *,
    use_heuristic: bool = True,
    heuristic_runner: Callable[..., HeuristicResult] = run_heuristic,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> BoundResult:
    """
    1. build the reduced subproblem `PP`,
    2. solve the basic SDP relaxation,
    3. extract the fractional solution back into `node.fracsol`,
    4. optionally run the GW heuristic + 1-opt once,
    5. return the bound and heuristic candidate.
    """
    pp, fixed_value = evaluate_node(node, problem)
    relaxed = sdp_solver(pp)
    if relaxed.X is None:
        num_free = int(np.count_nonzero(~node.xfixed))
        fracsol = store_fractional_solution(node, np.full(num_free, 0.5, dtype=np.float64))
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
    sdp_solver: BasicSdpSolver | BasicSdpSolverName = solve_basic_sdp_mosek,
    *,
    gnn_model: Any | None = None,
    gnn_device: str | None = None,
    gnn_primal_model: Any | None = None,
    gnn_primal_device: str | None = None,
    use_heuristic: bool = True,
    heuristic_runner: Callable[..., HeuristicResult] = run_heuristic,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    if isinstance(sdp_solver, str) and sdp_solver.strip().lower() == "gnn_augmented_mosek":
        if gnn_model is None:
            raise ValueError("`gnn_model` must be provided when sdp_solver='gnn_augmented_mosek'.")
        return make_gnn_augmented_mosek_relaxation(
            gnn_model,
            device=gnn_device,
            use_heuristic=use_heuristic,
            heuristic_runner=heuristic_runner,
            heuristic_xbest=heuristic_xbest,
            heuristic_rng=heuristic_rng,
            heuristic_improvement_tol=heuristic_improvement_tol,
        )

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


def make_mosek_relaxation(
    *,
    use_heuristic: bool = True,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    return make_relaxation_callback(
        solve_basic_sdp_mosek,
        use_heuristic=use_heuristic,
        heuristic_xbest=heuristic_xbest,
        heuristic_rng=heuristic_rng,
        heuristic_improvement_tol=heuristic_improvement_tol,
    )


def make_gnn_relaxation(
    model: Any,
    *,
    device: str | None = None,
    primal_model: Any | None = None,
    primal_device: str | None = None,
    use_heuristic: bool = True,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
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


def make_gnn_augmented_mosek_callback(
    model: Any,
    *,
    device: str | None = None,
    use_heuristic: bool = True,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    return make_relaxation_callback(
        "gnn_augmented_mosek",
        gnn_model=model,
        gnn_device=device,
        use_heuristic=use_heuristic,
        heuristic_xbest=heuristic_xbest,
        heuristic_rng=heuristic_rng,
        heuristic_improvement_tol=heuristic_improvement_tol,
    )
