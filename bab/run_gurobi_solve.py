import argparse
import csv
import time
from pathlib import Path

from convert_biqmac_lib import mac_to_bab_adjacency
from gurobi_solve import SUPPORTED_SOLVERS, solve_max_cut
from max_cut_sp import build_sp_from_adjacency, extract_branch_quadratic


def parse_args():
    parser = argparse.ArgumentParser(
        description="Solve Max-Cut files from one mac_all instance directory."
    )
    parser.add_argument("--instance-dir", required=True)
    parser.add_argument("--solver", required=True, choices=SUPPORTED_SOLVERS)
    parser.add_argument(
        "--num-instances", type=int, default=0, help="0 means all files."
    )
    parser.add_argument("--time-limit-sec", type=float, default=3600)
    parser.add_argument("--output", default=None, help="Output CSV path.")
    parser.add_argument("--tee", action="store_true", help="Show solver output.")
    return parser.parse_args()


def next_available_path(path):
    if not path.exists():
        return path
    for index in range(2, 10_000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find an available output name for {path}")


def main():
    args = parse_args()
    instance_dir = Path(args.instance_dir)
    if not instance_dir.is_dir():
        raise NotADirectoryError(f"Instance directory not found: {instance_dir}")
    if args.num_instances < 0:
        raise ValueError("--num-instances must be >= 0")
    if args.time_limit_sec < 0:
        raise ValueError("--time-limit-sec must be >= 0")
    instance_files = sorted(path for path in instance_dir.iterdir() if path.is_file())
    if args.num_instances:
        instance_files = instance_files[: args.num_instances]
    if not instance_files:
        raise FileNotFoundError(f"No instance files found in {instance_dir}")

    default_output = (
        Path("outputs/exact_solver")
        / f"{instance_dir.name}_{args.solver}.csv"
    )
    output_path = next_available_path(
        Path(args.output) if args.output else default_output
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "instance_name",
        "solver",
        "nnodes",
        "best_value",
        "runtime_sec",
        "nodes_evaluated",
        "status",
        "termination_condition",
        "solver_time_sec",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()

        for index, instance_path in enumerate(instance_files, start=1):
            adjacency = mac_to_bab_adjacency(instance_path)
            problem = build_sp_from_adjacency(adjacency)
            branch_block = extract_branch_quadratic(problem)

            start = time.perf_counter()
            _, objective_value, metadata = solve_max_cut(
                problem.bab_pb_size,
                branch_block,
                solver=args.solver,
                time_limit=(
                    args.time_limit_sec if args.time_limit_sec > 0 else None
                ),
                tee=args.tee,
                return_metadata=True,
            )
            runtime_sec = time.perf_counter() - start
            best_value = -objective_value

            writer.writerow(
                {
                    "instance_name": instance_path.name,
                    "solver": args.solver,
                    "nnodes": adjacency.shape[0],
                    "best_value": best_value,
                    "runtime_sec": runtime_sec,
                    **metadata,
                }
            )
            output_file.flush()
            print(
                f"[{index}/{len(instance_files)}] {instance_path.name}: "
                f"best_value={best_value}, runtime_sec={runtime_sec:.3f}, "
                f"nodes={metadata['nodes_evaluated']}"
            )

    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
