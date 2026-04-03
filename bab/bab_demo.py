import time
import numpy as np
import torch
import yaml
import sys
from pathlib import Path
from types import SimpleNamespace

from generate_graph import generate_max_cut_sdp
from bounding import make_relaxation_callback
from max_cut_sp import build_sp_from_adjacency, extract_branch_quadratic
from max_cut_pp import new_root_node
from bab_functions import (MOST_FRACTIONAL, SimpleBabSolver, evaluate_solution,
                           get_branching_variable, store_fractional_solution)
from gurobi_solve import solve_max_cut_gurobi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import get_model


np.set_printoptions(precision=3, suppress=True)


def fixed_assignments(xfixed: np.ndarray, sol: np.ndarray) -> dict[int, int]:
    return {int(i): int(sol[i]) for i in np.where(xfixed)[0]}


def exact_max_cut(problem):
    best_solution = None
    best_value = -np.inf
    for mask in range(1 << problem.bab_pb_size):
        solution = np.array([(mask >> bit) & 1 for bit in range(problem.bab_pb_size)], dtype=np.int8)
        value = evaluate_solution(problem, solution)
        if value > best_value:
            best_value = value
            best_solution = solution
    return best_solution, float(best_value)


def build_relaxation(
    how_to_solve_sdp_relaxation: str,
    *,
    gnn_model=None,
    gnn_device: str | None = None,
    gnn_primal_model=None,
    gnn_primal_device: str | None = None,
):
    solver = how_to_solve_sdp_relaxation.strip().lower()
    if solver == "mosek":
        return make_relaxation_callback(sdp_solver="mosek")
    if solver == "gnn":
        if gnn_model is None:
            raise ValueError(
                "GNN relaxation selected, but `gnn_model` is None. "
                "Please provide a trained model and pass it to build_relaxation(..., gnn_model=...)."
            )
        return make_relaxation_callback(
            sdp_solver="gnn",
            gnn_model=gnn_model,
            gnn_device=gnn_device,
            gnn_primal_model=gnn_primal_model,
            gnn_primal_device=gnn_primal_device,
        )
    if solver == "gnn_augmented_mosek":
        if gnn_model is None:
            raise ValueError(
                "GNN-augmented Mosek selected, but `gnn_model` is None. "
                "Please provide a trained model."
            )
        return make_relaxation_callback(
            sdp_solver="gnn_augmented_mosek",
            gnn_model=gnn_model,
            gnn_device=gnn_device,
        )
    raise ValueError(
        f"Unsupported solver '{how_to_solve_sdp_relaxation}'. "
        "Use 'mosek', 'gnn', or 'gnn_augmented_mosek'."
    )


def load_gnn_model_for_demo(
    checkpoint_path: str,
    config_path: str,
    *,
    device: str | None = None,
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    gnn_cfg = SimpleNamespace(**cfg["gnn"])
    model = get_model(gnn_cfg)

    if device is None:
        load_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        load_device = device

    state_dict = torch.load(checkpoint_path, map_location=load_device, weights_only=False)
    model.load_state_dict(state_dict)
    model = model.to(load_device)
    model.eval()
    return model, load_device


def main() -> None:
    adjacency, _, _ = generate_max_cut_sdp(nnodes=50, density=0.5)
    problem = build_sp_from_adjacency(adjacency)

    # branch_block = extract_branch_quadratic(problem)
    # best_exact_solution, best_exact_value = solve_max_cut_gurobi(problem.bab_pb_size, branch_block)
    # print("Gurobi Exact optimum value:", best_exact_value)
    # print("Gurobi Exact optimum solution:", best_exact_solution)

    # best_exact_solution, best_exact_value = exact_max_cut(problem)
    # print("Exact optimum value:", best_exact_value)
    # print("Exact optimum solution:", best_exact_solution)

    # raise ValueError("STOP HERE")

    for choice in ["mosek", "gnn_augmented_mosek"]: # , "gnn"]:
        start = time.time()
        time_limit_sec = None  # e.g., 60.0
        how_to_solve_sdp_relaxation = choice
        gnn_model = None
        gnn_device = None
        gnn_primal_model = None
        gnn_primal_device = None

        if how_to_solve_sdp_relaxation in {"gnn", "gnn_augmented_mosek"}:
            checkpoint_dir = PROJECT_ROOT / (
                "logs/1005097primaldual" if how_to_solve_sdp_relaxation == "gnn" else "logs/1005097dual20x20x1000x"
            )
            gnn_model, gnn_device = load_gnn_model_for_demo(
                checkpoint_path=str(checkpoint_dir / "best_model0.pt"),
                config_path=str(checkpoint_dir / "config.yaml"),
                device=None,
            )
        relaxation = build_relaxation(
            how_to_solve_sdp_relaxation,
            gnn_model=gnn_model,
            gnn_device=gnn_device,
            gnn_primal_model=gnn_primal_model,
            gnn_primal_device=gnn_primal_device,
        )

        root = new_root_node(problem)
        root_result = relaxation(root, problem)
        root.upper_bound = float(root_result.upper_bound)
        store_fractional_solution(root, root_result.fracsol)
        root_branch_idx = get_branching_variable(root, MOST_FRACTIONAL)

        print(f"How to solve SDP relaxation: {how_to_solve_sdp_relaxation}")
        print("Root fixed assignments:", fixed_assignments(root.xfixed, root.sol))
        print("Root upper bound:", root.upper_bound)
        print("Root fractional solution:", root.fracsol)
        print("Root branching suggestion (MOST_FRACTIONAL):", root_branch_idx)
        print()

        solver = SimpleBabSolver(
            problem,
            relaxation,
            branching_strategy=MOST_FRACTIONAL,
            time_limit_sec=time_limit_sec,
        )
        result = solver.solve()

        print("B&B status:", result.status)
        print("UB-LB rule: prune/stop when UB < LB + 1")
        print("Nodes evaluated:", result.evaluated_nodes)
        print("Nodes branched:", result.branched_nodes)
        print("Nodes pruned:", result.pruned_nodes)
        print("Nodes pruned by GNN screening:", result.gnn_pruned_nodes)
        print("Nodes pruned by Mosek screening:", result.mosek_pruned_nodes)
        print("Root bound:", result.root_bound)
        print("Active queue bound:", result.active_bound)
        print("Best B&B value:", result.best_value)
        print("Accumulated node time (sec):", result.accumulated_node_time_sec)
        print("Best B&B solution:", result.best_solution)
        print(f"-------- {(time.time() - start) / 60} min --------")
        print("\n\n")


if __name__ == "__main__":
    main()
