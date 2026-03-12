import argparse

import numpy as np
from mosek.fusion import SolutionStatus

from generate_data import (
    density_to_probability,
    generate_instance,
    solve_node_relaxation,
    sparse_constraints_to_dense,
)
from max_cut_pp import BabNode, evaluate_node, reconstruct_graph_laplacian_from_pp
from max_cut_sp import build_sp_from_adjacency


np.set_printoptions(precision=6, suppress=True)

rng = np.random.RandomState(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--problem",
        type=str,
        default="max_cut_sdp",
        choices=["max_cut_sdp", "max_cut_regular_sdp"],
        help="Graph family used to generate max-cut SDP instances.",
    )
    parser.add_argument("--nnodes", type=int, default=20, help="Number of nodes in each graph.")
    parser.add_argument(
        "--density",
        type=float,
        default=30.0,
        help="ER edge density as percent (0,100] or probability (0,1]. Used for max_cut_sdp.",
    )
    parser.add_argument(
        "--deg",
        type=int,
        default=3,
        help="Node degree for random regular graphs. Used for max_cut_regular_sdp.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--num-branches",
        type=int,
        default=2,
        help="Maximum branch depth to sample in the sanity trace.",
    )
    parser.add_argument(
        "--bb-data-type",
        type=str,
        default="contract",
        choices=["bound", "contract"],
        help="Use full-size node bounds or contracted subproblems for branch-and-bound data.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=10,
        help="Maximum instance-generation attempts before failing.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace):
    if args.nnodes <= 1:
        raise ValueError("--nnodes must be > 1.")
    if args.num_branches < 0:
        raise ValueError("--num-branches must be >= 0.")
    if args.num_branches > args.nnodes - 1:
        raise ValueError("--num-branches must be <= --nnodes - 1.")
    if args.max_attempts <= 0:
        raise ValueError("--max-attempts must be > 0.")
    if args.problem == "max_cut_regular_sdp":
        if args.deg <= 0:
            raise ValueError("--deg must be > 0 for max_cut_regular_sdp.")
        if args.deg >= args.nnodes:
            raise ValueError("--deg must be smaller than --nnodes.")
        if (args.nnodes * args.deg) % 2 != 0:
            raise ValueError("--nnodes * --deg must be even for random regular graphs.")


def fixed_assignments(node: BabNode) -> dict[int, int]:
    return {int(i): int(node.sol[i]) for i in np.where(node.xfixed)[0]}


def symmetric_constraint_tensor(result, name: str, matrix_size: int) -> np.ndarray | None:
    rows = getattr(result, f"{name}_rows")
    cols = getattr(result, f"{name}_cols")
    vals = getattr(result, f"{name}_vals")
    rhs = getattr(result, f"{name}_b")
    if rhs is None:
        return None
    dense = sparse_constraints_to_dense(int(rhs.shape[0]), matrix_size, rows, cols, vals)
    return 0.5 * (dense + np.transpose(dense, (0, 2, 1)))


def describe_result(label: str, result, L_source: np.ndarray):
    matrix_size = result.C.shape[0]
    dual_matrix = np.diag(result.y_opt) - result.C
    dual_obj = float(np.dot(result.b, result.y_opt))

    sym_mccormick = symmetric_constraint_tensor(result, "mccormick", matrix_size)
    if sym_mccormick is not None:
        dual_matrix = dual_matrix + np.einsum("i,ijk->jk", result.u_opt, sym_mccormick)
        dual_obj += float(np.dot(result.mccormick_b, result.u_opt))

    sym_fixing = symmetric_constraint_tensor(result, "fixing", matrix_size)
    if sym_fixing is not None:
        dual_matrix = dual_matrix + np.einsum("i,ijk->jk", result.v_opt, sym_fixing)
        dual_obj += float(np.dot(result.fixing_b, result.v_opt))

    residual = np.linalg.norm(result.S_opt - dual_matrix)
    eigvals = np.linalg.eigvalsh(result.S_opt)

    print(f"{label}: pobj={result.pobj}, dobj={result.dobj}, status={result.sol_status}")
    print(f"{label}: 1/4 <L,X>={0.25 * np.trace(L_source @ result.X_opt)}, <C,X>={np.trace(result.C @ result.X_opt)}")
    print(f"{label}: dual linear form={dual_obj}")
    print(f"{label}: ||S - (Diag(y) - C + A*(u,v))||_F={residual}")
    print(f"{label}: eig(S) min={eigvals[0]}, max={eigvals[-1]}")


def node_source_laplacian(node: BabNode, sp, bb_data_type: str) -> np.ndarray:
    if bb_data_type == "bound":
        return sp.L
    if bb_data_type == "contract":
        pp, _ = evaluate_node(node, sp)
        return reconstruct_graph_laplacian_from_pp(pp)
    raise ValueError(f"Unsupported bb_data_type: {bb_data_type}")


def compare_node(node: BabNode, sp, bb_data_type: str):
    tight = solve_node_relaxation(node, sp, bb_data_type=bb_data_type, add_mccormick=True)
    basic = solve_node_relaxation(node, sp, bb_data_type=bb_data_type, add_mccormick=False)
    if tight.sol_status != SolutionStatus.Optimal or basic.sol_status != SolutionStatus.Optimal:
        raise AssertionError("Solver did not return optimal status.")

    L_source = node_source_laplacian(node, sp, bb_data_type)

    print(f"=== branch depth {node.level} ({bb_data_type}) ===")
    print(f"fixed assignments: {fixed_assignments(node)}")
    describe_result("with mccormick", tight, L_source)
    describe_result("without mccormick", basic, L_source)
    print(f"tight_obj: {tight.pobj}; basic_obj: {basic.pobj}")
    print(f"tight_dobj: {tight.dobj}; basic_dobj: {basic.dobj}")
    print(f"tight_pobj - basic_pobj: {tight.pobj - basic.pobj}")
    print()


def main():
    global rng
    args = parse_args()
    validate_args(args)
    rng = np.random.RandomState(args.seed)

    if args.problem == "max_cut_sdp":
        density_prob = density_to_probability(args.density)
        print(f"[config] problem={args.problem} nnodes={args.nnodes} density_prob={density_prob}")
    else:
        print(f"[config] problem={args.problem} nnodes={args.nnodes} deg={args.deg}")
    print(
        f"[config] bb_data_type={args.bb_data_type} num_branches={args.num_branches} "
        f"seed={args.seed} max_attempts={args.max_attempts}"
    )

    for attempt in range(1, args.max_attempts + 1):
        try:
            adjacency, _, _ = generate_instance(args)
            sp = build_sp_from_adjacency(adjacency)
        except AssertionError:
            continue

        branch_order = rng.permutation(sp.bab_pb_size)[: args.num_branches]
        branch_values = rng.randint(0, 2, size=args.num_branches).astype(np.int8, copy=False)
        xfixed = np.zeros(sp.bab_pb_size, dtype=bool)
        sol = np.zeros(sp.bab_pb_size, dtype=np.int8)

        print(f"[attempt] {attempt}")
        for branch_depth in range(args.num_branches + 1):
            node = BabNode(xfixed=xfixed.copy(), sol=sol.copy(), level=branch_depth)
            compare_node(node, sp, args.bb_data_type)

            if branch_depth < args.num_branches:
                next_idx = int(branch_order[branch_depth])
                next_val = int(branch_values[branch_depth])
                xfixed[next_idx] = True
                sol[next_idx] = next_val
                print(f"[branch] next fix x[{next_idx}] = {next_val}")
        return

    raise RuntimeError(f"Failed to generate a valid instance after {args.max_attempts} attempts.")


if __name__ == "__main__":
    main()
