import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

import generate_graph
import mosek_solve
from test_time_training import training
from generate_graph import generate_max_cut_regular_sdp, generate_max_cut_sdp
from bounding import make_relaxation_callback
from convert_biqmac_lib import mac_to_bab_adjacency
from max_cut_sp import build_sp_from_adjacency
from max_cut_pp import new_root_node
from bab_functions import MOST_FRACTIONAL, SimpleBabSolver, get_branching_variable, store_fractional_solution

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import get_model
import bab_gpu.bab_functions as bab_functions_gpu
from bab_gpu.bounding import make_gnn_relaxation as make_gnn_relaxation_gpu
from bab_gpu.max_cut_sp import build_sp_from_adjacency as build_sp_from_adjacency_gpu
from bab_gpu.max_cut_pp import new_root_node as new_root_node_gpu
from bab_gpu.bab_functions import (
    MOST_FRACTIONAL as MOST_FRACTIONAL_GPU,
    SimpleBabSolver as SimpleBabSolverGPU,
    get_branching_variable as get_branching_variable_gpu,
    store_fractional_solution as store_fractional_solution_gpu,
)


np.set_printoptions(precision=3, suppress=True)

VALID_PROBLEMS = ("max_cut_sdp", "max_cut_regular_sdp")
VALID_CHOICES = ("mosek", "gnn_augmented_mosek", "gnn")


def require_cuda_device(device: str | None, *, reason: str = "solver=gnn") -> str:
    if not torch.cuda.is_available():
        raise RuntimeError(f"{reason} requires CUDA, but torch.cuda.is_available() is False.")
    if device is None:
        return "cuda"
    resolved = torch.device(device)
    if resolved.type != "cuda":
        raise ValueError(f"{reason} requires a CUDA device, got '{device}'.")
    return str(resolved)


def density_to_probability(density: float) -> float:
    if density <= 0:
        raise ValueError("--density must be > 0.")
    if density <= 1:
        return float(density)
    if density <= 100:
        return float(density / 100.0)
    raise ValueError("--density must be in (0, 1] or (0, 100].")


def parse_choices(raw_choices: list[str]) -> list[str]:
    parsed: list[str] = []
    for item in raw_choices:
        for token in item.split(","):
            name = token.strip().lower()
            if not name:
                continue
            if name not in VALID_CHOICES:
                raise ValueError(f"Unsupported --choice '{name}'. Use one or more of {VALID_CHOICES}.")
            if name not in parsed:
                parsed.append(name)
    if not parsed:
        raise ValueError(f"At least one valid --choice is required from {VALID_CHOICES}.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--problem",
        type=str,
        default="max_cut_sdp",
        choices=VALID_PROBLEMS,
        help="Graph family used to generate max-cut SDP instances.",
    )
    parser.add_argument("--nnodes", type=int, default=50, help="Number of nodes in each graph.")
    parser.add_argument(
        "--density",
        type=float,
        default=50.0,
        help="ER edge density as percent (0,100] or probability (0,1]. Used for max_cut_sdp.",
    )
    parser.add_argument(
        "--deg",
        type=int,
        default=3,
        help="Node degree for random regular graphs. Used for max_cut_regular_sdp.",
    )
    parser.add_argument("--num-instances", type=int, default=1, help="Number of graph instances to run.")
    parser.add_argument("--seed", type=int, default=1, help="Seed for graph generation and NumPy randomness.")
    parser.add_argument("--out-dir", type=str, default="outputs/bab_experiment", help="Parent output directory.")
    parser.add_argument(
        "--instance-dir",
        type=str,
        default=None,
        help="Folder of instance files. If set, random graph generation is skipped.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory containing config.yaml and best_model0.pt for the dual-capable GNN (required for gnn/gnn_augmented_mosek).",
    )
    parser.add_argument(
        "--choice",
        type=str,
        nargs="+",
        required=True,
        help="One or more solvers: mosek gnn_augmented_mosek gnn (space or comma separated).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device for GNN checkpoint load (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--time-limit-sec",
        type=float,
        default=0.0,
        help="B&B accumulated node-evaluation time limit in seconds. 0 disables.",
    )
    parser.add_argument(
        "--mosek-tol",
        type=float,
        default=None,
        help="Set the four MOSEK conic termination tolerances. Omit to keep MOSEK defaults.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=bab_functions_gpu.TOPK,
        help="Number of active bab_gpu queue nodes to pop and batch for --choice gnn.",
    )
    parser.add_argument(
        "--opt-lb",
        type=float,
        nargs="+",
        default=None,
        help="Optional fixed lower bound(s), space-separated with one value per solved instance.",
    )
    # test time training
    parser.add_argument(
        "--finetune-dual-iter",
        type=int,
        default=0,
        help="iterations for the model to be finetuned.",
    )
    parser.add_argument(
        "--finetune-primal-iter",
        type=int,
        default=0,
        help="iterations for the model to be finetuned.",
    )
    parser.add_argument(
        "--finetune-batchsize",
        type=int,
        default=32,
        help="Batch size of test time training.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace, choices: list[str]) -> float | None:
    if args.num_instances <= 0:
        raise ValueError("--num-instances must be > 0.")
    if args.time_limit_sec < 0:
        raise ValueError("--time-limit-sec must be >= 0.")
    if args.topk <= 0:
        raise ValueError("--topk must be > 0.")
    if args.opt_lb is not None and not np.all(np.isfinite(args.opt_lb)):
        raise ValueError("--opt-lb values must all be finite numbers.")

    density_prob = None
    if args.instance_dir is None:
        if args.nnodes <= 1:
            raise ValueError("--nnodes must be > 1.")
        density_prob = density_to_probability(args.density)
        if args.problem == "max_cut_regular_sdp":
            if args.deg <= 0:
                raise ValueError("--deg must be > 0 for max_cut_regular_sdp.")
            if args.deg >= args.nnodes:
                raise ValueError("--deg must be smaller than --nnodes.")
            if (args.nnodes * args.deg) % 2 != 0:
                raise ValueError("--nnodes * --deg must be even for random regular graphs.")

    if any(choice in {"gnn", "gnn_augmented_mosek"} for choice in choices):
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint-dir is required when using gnn or gnn_augmented_mosek.")
    if "gnn" in choices:
        require_cuda_device(args.device, reason="--choice gnn")

    return density_prob


def load_gnn_model(
    checkpoint_dir: str,
    *,
    device: str | None = None,
):
    checkpoint_path = Path(checkpoint_dir) / "best_model0.pt"
    config_path = Path(checkpoint_dir) / "config.yaml"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if "gnn" not in cfg:
        raise KeyError(f"`gnn` section not found in {config_path}")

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


def build_relaxation(
    choice: str,
    *,
    gnn_model=None,
    gnn_device: str | None = None,
    use_heuristic: bool = True,
):
    solver = choice.strip().lower()
    if solver == "mosek":
        return make_relaxation_callback(sdp_solver="mosek", use_heuristic=use_heuristic)
    if solver == "gnn":
        if gnn_model is None:
            raise ValueError("GNN relaxation selected but gnn_model is None.")
        gpu_device = require_cuda_device(gnn_device, reason="--choice gnn")
        return make_gnn_relaxation_gpu(
            model=gnn_model,
            device=gpu_device,
            use_heuristic=use_heuristic,
        )
    if solver == "gnn_augmented_mosek":
        if gnn_model is None:
            raise ValueError("GNN-augmented Mosek selected but gnn_model is None.")
        return make_relaxation_callback(
            sdp_solver="gnn_augmented_mosek",
            gnn_model=gnn_model,
            gnn_device=gnn_device,
            use_heuristic=use_heuristic,
        )
    raise ValueError(f"Unsupported solver '{choice}'.")


def generate_instances(args: argparse.Namespace, density_prob: float) -> list[np.ndarray]:
    generate_graph.rng = np.random.RandomState(args.seed)
    instances: list[np.ndarray] = []
    for _ in range(args.num_instances):
        if args.problem == "max_cut_sdp":
            adjacency, _, _ = generate_max_cut_sdp(nnodes=args.nnodes, density=density_prob)
        else:
            adjacency, _, _ = generate_max_cut_regular_sdp(nnodes=args.nnodes, deg=args.deg)
        instances.append(np.asarray(adjacency, dtype=np.float64))
    return instances


def load_instances_from_folder(instance_dir: str, num_instances: int) -> tuple[list[np.ndarray], list[str]]:
    files = sorted(p for p in Path(instance_dir).iterdir() if p.is_file())
    if num_instances > 0:
        files = files[:num_instances]
    instances = [mac_to_bab_adjacency(path) for path in files]
    return instances, [path.name for path in files]


def resolve_opt_lbs(args: argparse.Namespace, num_instances: int) -> list[float | None]:
    if args.opt_lb is None:
        return [None] * num_instances

    opt_lbs = [float(value) for value in args.opt_lb]
    if len(opt_lbs) != num_instances:
        raise ValueError(
            f"--opt-lb expects exactly one value per solved instance; got {len(opt_lbs)} values "
            f"for {num_instances} instances."
        )
    return opt_lbs


def run_single_instance(
    adjacency: np.ndarray,
    relaxation,
    solver_name: str,
    instance_idx: int,
    total_instances: int,
    instance_name: str,
    args: argparse.Namespace,
    gnn_device: str | None = None,
    opt_lb: float | None = None,
    ttt_time: float | None = None,
) -> dict[str, object]:
    start = time.time()
    if solver_name == "gnn":
        gpu_device = require_cuda_device(gnn_device, reason="--choice gnn")
        problem = build_sp_from_adjacency_gpu(adjacency, device=gpu_device)
        root = new_root_node_gpu(problem)
        root_result = relaxation(root, problem)
        root.upper_bound = float(root_result.upper_bound)
        store_fractional_solution_gpu(root, root_result.fracsol)
        root_branch_idx = int(get_branching_variable_gpu(root, MOST_FRACTIONAL_GPU))

        solver = SimpleBabSolverGPU(
            problem,
            relaxation,
            branching_strategy=MOST_FRACTIONAL_GPU,
            time_limit_sec=(args.time_limit_sec if args.time_limit_sec > 0 else None),
            opt_lb=opt_lb,
        )
    else:
        problem = build_sp_from_adjacency(adjacency)
        root = new_root_node(problem)
        root_result = relaxation(root, problem)
        root.upper_bound = float(root_result.upper_bound)
        store_fractional_solution(root, root_result.fracsol)
        root_branch_idx = int(get_branching_variable(root, MOST_FRACTIONAL))

        solver = SimpleBabSolver(
            problem,
            relaxation,
            branching_strategy=MOST_FRACTIONAL,
            time_limit_sec=(args.time_limit_sec if args.time_limit_sec > 0 else None),
            opt_lb=opt_lb,
        )

    print(f"How to solve SDP relaxation: {solver_name}")
    print(f"Instance: {instance_idx + 1}/{total_instances} ({instance_name})")
    print("Root upper bound:", root.upper_bound)
    # print("Root branching suggestion (MOST_FRACTIONAL):", root_branch_idx)
    print()

    result = solver.solve()
    runtime_sec = float(time.time() - start)
    avg_node_eval_time_sec = (
        float(result.accumulated_node_time_sec) / float(result.evaluated_nodes)
        if result.evaluated_nodes > 0
        else 0.0
    )

    print("B&B status:", result.status)
    print("Nodes evaluated:", result.evaluated_nodes)
    print("Nodes branched:", result.branched_nodes)
    print("Leaf nodes visited:", result.leaf_nodes_visited)
    print("Nodes pruned:", result.pruned_nodes)
    print("Nodes pruned by GNN screening:", result.gnn_pruned_nodes)
    print("Nodes pruned by Mosek screening:", result.mosek_pruned_nodes)
    print("Active queue bound:", result.active_bound)
    print("Best B&B value:", result.best_value)
    print("Accumulated node time (sec):", result.accumulated_node_time_sec)
    print("Avg node eval time (sec/node):", avg_node_eval_time_sec)
    print("TTT time (sec):", ttt_time)  # Print the TTT time
    print(f"-------- {runtime_sec / 60.0} min --------")
    print("\n\n")

    n = adjacency.shape[0]
    num_edges = int(np.count_nonzero(np.triu(adjacency, k=1)))
    edge_density = 0.0 if n <= 1 else float(num_edges / (n * (n - 1) / 2.0))

    return {
        "instance_idx": int(instance_idx),
        "instance_name": instance_name,
        "solver": solver_name,
        "problem": args.problem,
        "nnodes": int(adjacency.shape[0]),
        "density_input": float(args.density),
        "deg": int(args.deg),
        "seed": int(args.seed),
        "topk": int(args.topk),
        "opt_lb": None if opt_lb is None else float(opt_lb),
        "num_edges": num_edges,
        "edge_density": edge_density,
        "root_upper_bound": float(root.upper_bound),
        "status": str(result.status),
        "evaluated_nodes": int(result.evaluated_nodes),
        "branched_nodes": int(result.branched_nodes),
        "leaf_nodes_visited": int(result.leaf_nodes_visited),
        "pruned_nodes": int(result.pruned_nodes),
        "gnn_pruned_nodes": int(result.gnn_pruned_nodes),
        "mosek_pruned_nodes": int(result.mosek_pruned_nodes),
        "active_bound": None if result.active_bound is None else float(result.active_bound),
        "best_value": float(result.best_value),
        "accumulated_node_time_sec": float(result.accumulated_node_time_sec),
        "avg_node_eval_time_sec": avg_node_eval_time_sec,
        "runtime_sec": runtime_sec,
        "ttt_time_sec": ttt_time,
    }


def write_csv(rows: list[dict[str, object]], csv_path: Path) -> None:
    if not rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as _:
            pass
        return

    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def average(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def summarize_rows(
    rows: list[dict[str, object]],
    *,
    solver_name: str,
    args: argparse.Namespace,
    opt_lbs: list[float] | None,
) -> dict[str, object]:
    numeric_fields = [
        "evaluated_nodes",
        "branched_nodes",
        "leaf_nodes_visited",
        "pruned_nodes",
        "gnn_pruned_nodes",
        "mosek_pruned_nodes",
        "accumulated_node_time_sec",
        "avg_node_eval_time_sec",
        "runtime_sec",
        "ttt_time_sec",
        "num_edges",
        "edge_density",
    ]

    avg_stats: dict[str, float | None] = {}
    for field in numeric_fields:
        values: list[float] = []
        for row in rows:
            val = row[field]
            if val is None:
                continue
            values.append(float(val))
        avg_stats[field] = average(values)

    status_counts = Counter(str(row["status"]) for row in rows)
    return {
        "solver": solver_name,
        "num_instances": int(len(rows)),
        "config": {
            "problem": args.problem,
            "nnodes": int(args.nnodes),
            "density_input": float(args.density),
            "deg": int(args.deg),
            "seed": int(args.seed),
            "instance_dir": args.instance_dir,
            "checkpoint_dir": args.checkpoint_dir,
            "time_limit_sec": float(args.time_limit_sec),
            "topk": int(args.topk),
            "opt_lb": None if opt_lbs is None else [float(v) for v in opt_lbs],
            "TTT_dual": args.finetune_dual_iter,
            "TTT_primal": args.finetune_primal_iter,
            "TTT_bs": args.finetune_batchsize,
        },
        "status_counts": dict(status_counts),
        "avg_stats": avg_stats,
    }


def main() -> None:
    args = parse_args()
    choices = parse_choices(args.choice)
    density_prob = validate_args(args, choices)
    bab_functions_gpu.TOPK = int(args.topk)
    mosek_solve.TOL = args.mosek_tol

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.instance_dir is None:
        adjacency_instances = generate_instances(args, float(density_prob))
        instance_names = [f"random_{idx}" for idx in range(len(adjacency_instances))]
    else:
        adjacency_instances, instance_names = load_instances_from_folder(args.instance_dir, args.num_instances)
    opt_lbs = resolve_opt_lbs(args, len(adjacency_instances))
    fixed_opt_lb_mode = args.opt_lb is not None
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    gnn_model = None
    gnn_device = None
    gnn_load_device = args.device
    if "gnn" in choices:
        gnn_load_device = require_cuda_device(args.device, reason="--choice gnn")
    if any(choice in {"gnn", "gnn_augmented_mosek"} for choice in choices):
        gnn_model, gnn_device = load_gnn_model(args.checkpoint_dir, device=gnn_load_device)

    total_instances = len(adjacency_instances)
    for choice in choices:
        relaxation = build_relaxation(
            choice,
            gnn_model=gnn_model,
            gnn_device=gnn_device,
            use_heuristic=not fixed_opt_lb_mode,
        )
        rows: list[dict[str, object]] = []

        for idx, adjacency in enumerate(adjacency_instances):
            ttt_time = 0.
            if args.finetune_dual_iter or args.finetune_primal_iter:
                # refresh model
                gnn_model, gnn_device = load_gnn_model(args.checkpoint_dir, device=gnn_load_device)
                # todo: test time training
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.time()
                training(args.finetune_dual_iter,
                         args.finetune_primal_iter,
                         args.finetune_batchsize,
                         adjacency.copy(),
                         gnn_model, gnn_device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ttt_time = time.time() - t1
                relaxation = build_relaxation(
                    choice,
                    gnn_model=gnn_model,
                    gnn_device=gnn_device,
                    use_heuristic=not fixed_opt_lb_mode,
                )

            row = run_single_instance(
                adjacency,
                relaxation,
                choice,
                idx,
                total_instances,
                instance_names[idx],
                args,
                gnn_device=gnn_device if choice == "gnn" else None,
                opt_lb=opt_lbs[idx],
                ttt_time=ttt_time,
            )
            rows.append(row)
            print(f"[progress] {choice}: solved {idx + 1}/{total_instances} instances")

        solver_dir = out_root / choice
        solver_dir.mkdir(parents=True, exist_ok=True)
        stamp = 1
        while (solver_dir / f"instances_{stamp}.csv").exists() or (solver_dir / f"avg_stats_{stamp}.json").exists():
            stamp += 1

        csv_path = solver_dir / f"instances_{stamp}.csv"
        json_path = solver_dir / f"avg_stats_{stamp}.json"

        write_csv(rows, csv_path)
        summary = summarize_rows(
            rows,
            solver_name=choice,
            args=args,
            opt_lbs=None if args.opt_lb is None else [float(v) for v in args.opt_lb],
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"[saved] {csv_path}")
        print(f"[saved] {json_path}")


if __name__ == "__main__":
    main()
