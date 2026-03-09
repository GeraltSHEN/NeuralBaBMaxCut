import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData, InMemoryDataset
from tqdm import tqdm

from generate_graph import (
    convert_laplacian_to_adj,
    generate_max_cut_regular_sdp,
    generate_max_cut_sdp,
    generate_mccormick,
)
from max_cut_pp import BabNode, build_x_bounds, evaluate_node, reconstruct_graph_laplacian_from_pp
from max_cut_sp import build_sp_from_adjacency
from mosek.fusion import SolutionStatus
from mosek_solve import solve_max_cut_sdp_mosek, solve_max_cut_sdp_mosek_pp


rng = np.random.RandomState(1)


@dataclass
class RelaxationSolveResult:
    C: np.ndarray
    A: np.ndarray
    b: np.ndarray
    X_opt: np.ndarray
    S_opt: np.ndarray
    y_opt: np.ndarray
    u_opt: np.ndarray | None
    v_opt: np.ndarray | None
    pobj: float
    dobj: float
    sol_status: SolutionStatus
    fixing_rows: np.ndarray | None = None
    fixing_cols: np.ndarray | None = None
    fixing_vals: np.ndarray | None = None
    fixing_b: np.ndarray | None = None
    mccormick_rows: np.ndarray | None = None
    mccormick_cols: np.ndarray | None = None
    mccormick_vals: np.ndarray | None = None
    mccormick_b: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--problem",
        type=str,
        default="max_cut_sdp",
        choices=["max_cut_sdp", "max_cut_regular_sdp"],
        help="Graph family used to generate max-cut SDP instances.",
    )
    parser.add_argument("--nnodes", type=int, default=50, help="Number of nodes in each graph.")
    parser.add_argument(
        "--density",
        type=float,
        default=60.0,
        help="ER edge density as percent (0,100] or probability (0,1]. Used for max_cut_sdp.",
    )
    parser.add_argument(
        "--deg",
        type=int,
        default=3,
        help="Node degree for random regular graphs. Used for max_cut_regular_sdp.",
    )
    parser.add_argument(
        "--num-instances",
        type=int,
        default=100,
        help="Number of base graph instances to generate.",
    )
    parser.add_argument(
        "--samples-per-batch",
        type=int,
        default=20,
        help="Number of instances per batch{i}.pt file.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum instance-generation attempts. Defaults to 2 * num-instances.",
    )
    parser.add_argument(
        "--regularization",
        type=float,
        default=1e-5,
        help="Regularization argument passed to solve_sdp_scs.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=str, default="datasets", help="Parent directory")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument(
        "--num-branches",
        type=int,
        default=0,
        help="Maximum branch depth to sample per generated instance.",
    )
    parser.add_argument(
        "--bb-data-type",
        type=str,
        default="contract",
        choices=["bound", "contract"],
        help="Use full-size node bounds or contracted subproblems for branch-and-bound data.",
    )
    parser.add_argument(
        "--add-mccormick",
        action="store_true",
        help="Use McCormick inequalities in SDP",
    )
    parser.add_argument(
        "--no-shuffle-split",
        action="store_true",
        help="Disable shuffling before splitting train/valid/test.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing *.pt files under processed/ before generation.",
    )
    return parser.parse_args()


def density_to_probability(density: float) -> float:
    if density <= 0:
        raise ValueError("--density must be > 0.")
    if density <= 1:
        return density
    if density <= 100:
        return density / 100.0
    raise ValueError("--density must be in (0, 1] or (0, 100].")


def density_tag(density_prob: float) -> str:
    density_pct = density_prob * 100
    if abs(density_pct - round(density_pct)) < 1e-8:
        return str(int(round(density_pct)))
    return f"{density_pct:.4f}".rstrip("0").rstrip(".").replace(".", "p")


def generate_instance(args: argparse.Namespace):
    if args.problem == "max_cut_sdp":
        density_prob = density_to_probability(args.density)
        return generate_max_cut_sdp(nnodes=args.nnodes, density=density_prob)
    if args.problem == "max_cut_regular_sdp":
        return generate_max_cut_regular_sdp(nnodes=args.nnodes, deg=args.deg)
    raise ValueError(f"Unsupported problem: {args.problem}")


def dense_constraint_matrix_to_edges(A: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    A_t = torch.from_numpy(A).float().reshape(-1, A.shape[-1]).T
    where = torch.where(A_t != 0)
    if where[0].numel() == 0:
        return (torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1), dtype=torch.float32))
    return torch.vstack(where), A_t[where][:, None]


def dense_objective_matrix_to_edges(C: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    C_t = torch.from_numpy(C).float().reshape(-1)[None]
    where = torch.where(C_t != 0)
    if where[0].numel() == 0:
        return (torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1), dtype=torch.float32))
    return torch.vstack(where), C_t[where][:, None]


def symmetrize_sparse_constraints(n: int, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    cols = np.asarray(cols, dtype=np.int64).reshape(-1)
    vals = np.asarray(vals, dtype=np.float32).reshape(-1)

    row_idx = cols // n
    col_idx = cols % n
    off_diag = row_idx != col_idx

    sym_rows = np.concatenate([rows, rows[off_diag]])
    sym_cols = np.concatenate([cols, col_idx[off_diag] * n + row_idx[off_diag]])
    sym_vals = np.concatenate([vals, vals[off_diag]])

    order = np.lexsort((sym_cols, sym_rows))
    sym_rows = sym_rows[order]
    sym_cols = sym_cols[order]
    sym_vals = sym_vals[order]

    duplicate = (sym_rows[1:] == sym_rows[:-1]) & (sym_cols[1:] == sym_cols[:-1])
    if np.any(duplicate):
        if not np.allclose(sym_vals[1:][duplicate], sym_vals[:-1][duplicate]):
            raise ValueError("Duplicate sparse coefficients disagree after symmetrization.")
        keep = np.ones(sym_rows.shape[0], dtype=bool)
        keep[1:] = ~duplicate
        sym_rows = sym_rows[keep]
        sym_cols = sym_cols[keep]
        sym_vals = sym_vals[keep]

    return sym_rows, sym_cols, sym_vals


def sparse_constraints_to_edges(n: int, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    sym_rows, sym_cols, sym_vals = symmetrize_sparse_constraints(n, rows, cols, vals)
    if sym_rows.size == 0:
        return (torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1), dtype=torch.float32))
    edge_index = torch.from_numpy(np.vstack([sym_rows, sym_cols])).long()
    edge_attr = torch.from_numpy(sym_vals)[:, None]
    return edge_index, edge_attr


def sparse_constraints_to_dense(m: int, n: int, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> np.ndarray:
    dense = np.zeros((m, n, n), dtype=np.float64)
    if m == 0:
        return dense
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    cols = np.asarray(cols, dtype=np.int64).reshape(-1)
    vals = np.asarray(vals, dtype=np.float64).reshape(-1)
    if rows.size:
        dense[rows, cols // n, cols % n] = vals
    return dense


def add_sparse_constraint(data_kwargs: dict, name: str, n: int, 
                          rows: np.ndarray | None, cols: np.ndarray | None, vals: np.ndarray | None, rhs: np.ndarray | None):
    if rows is None:
        return

    rhs_t = torch.from_numpy(np.asarray(rhs, dtype=np.float32).reshape(-1))
    edge_index, edge_attr = sparse_constraints_to_edges(n, rows, cols, vals)

    data_kwargs[name] = {"num_nodes": int(rhs_t.shape[0]), "x": torch.empty(int(rhs_t.shape[0]), 0)}
    data_kwargs[f"{name}__to__vals"] = {"edge_index": edge_index, "edge_attr": edge_attr}
    data_kwargs[f"{name}_b"] = rhs_t


def build_hetero_data(
    C: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    dual: np.ndarray,
    pobj: float,
    fixing_rows: np.ndarray | None = None,
    fixing_cols: np.ndarray | None = None,
    fixing_vals: np.ndarray | None = None,
    fixing_b: np.ndarray | None = None,
    mccormick_rows: np.ndarray | None = None,
    mccormick_cols: np.ndarray | None = None,
    mccormick_vals: np.ndarray | None = None,
    mccormick_b: np.ndarray | None = None,
):
    m = b.shape[0]
    n = C.shape[0]

    c2v_idx, c2v_value = dense_constraint_matrix_to_edges(A)
    o2v_idx, o2v_value = dense_objective_matrix_to_edges(C)

    data_kwargs = dict(
        cons={"num_nodes": m, "x": torch.empty(m, 0)},
        vals={"num_nodes": n ** 2, "x": torch.empty(n ** 2, 0)},
        obj={"num_nodes": 1, "x": torch.ones(1).float()},
        cons__to__vals={"edge_index": c2v_idx, "edge_attr": c2v_value},
        obj__to__vals={"edge_index": o2v_idx, "edge_attr": o2v_value},
        x_solution=torch.from_numpy(X).float().reshape(-1),
        y_solution=torch.from_numpy(y).float(),
        dual_solution=torch.from_numpy(dual).float().reshape(-1),
        obj_solution=torch.tensor([float(pobj)], dtype=torch.float32),
        b=torch.from_numpy(b).float(),
    )

    add_sparse_constraint(
        data_kwargs,
        "fixing",
        n,
        fixing_rows,
        fixing_cols,
        fixing_vals,
        fixing_b,
    )
    add_sparse_constraint(
        data_kwargs,
        "mccormick",
        n,
        mccormick_rows,
        mccormick_cols,
        mccormick_vals,
        mccormick_b,
    )
    return HeteroData(**data_kwargs)


def build_hetero_data_from_result(result: RelaxationSolveResult) -> HeteroData:
    return build_hetero_data(
        result.C,
        result.A,
        result.b,
        result.X_opt,
        result.y_opt,
        result.S_opt,
        result.pobj,
        fixing_rows=result.fixing_rows,
        fixing_cols=result.fixing_cols,
        fixing_vals=result.fixing_vals,
        fixing_b=result.fixing_b,
        mccormick_rows=result.mccormick_rows,
        mccormick_cols=result.mccormick_cols,
        mccormick_vals=result.mccormick_vals,
        mccormick_b=result.mccormick_b,
    )


_DIAG_CONSTRAINT_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_MCCORMICK_CONSTRAINT_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def build_diagonal_constraints(n: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _DIAG_CONSTRAINT_CACHE.get(n)
    if cached is not None:
        return cached

    A = np.zeros((n, n, n), dtype=np.float32)
    idx = np.arange(n)
    A[idx, idx, idx] = 1.0
    b = np.ones(n, dtype=np.float32)
    _DIAG_CONSTRAINT_CACHE[n] = (A, b)
    return A, b


def build_mccormick_constraints(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cached = _MCCORMICK_CONSTRAINT_CACHE.get(n)
    if cached is not None:
        return cached

    A, b, rows, cols, vals = generate_mccormick(n)
    _MCCORMICK_CONSTRAINT_CACHE[n] = (A, b, rows, cols, vals)
    return A, b, rows, cols, vals


def solve_bound_relaxation(node: BabNode, sp, add_mccormick: bool) -> RelaxationSolveResult:
    A_data, b_data = build_diagonal_constraints(sp.n)
    _, C_data = convert_laplacian_to_adj(sp.L)
    _, _, fixing_rows, fixing_cols, fixing_vals, fixing_b = build_x_bounds(node, sp.n)

    mccormick_rows = mccormick_cols = mccormick_vals = mccormick_b = None
    if add_mccormick:
        _, mccormick_b, mccormick_rows, mccormick_cols, mccormick_vals = build_mccormick_constraints(sp.n)

    X_opt, S_opt, y_opt, u_opt, v_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek_pp(
        sp.n,
        C_data,
        fixing_rows=fixing_rows,
        fixing_cols=fixing_cols,
        fixing_vals=fixing_vals,
        fixing_b=fixing_b,
        mccormick_rows=mccormick_rows,
        mccormick_cols=mccormick_cols,
        mccormick_vals=mccormick_vals,
        mccormick_b=mccormick_b,
        problem="primal",
    )
    return RelaxationSolveResult(
        C=C_data,
        A=A_data,
        b=b_data,
        X_opt=X_opt,
        S_opt=S_opt,
        y_opt=y_opt,
        u_opt=u_opt,
        v_opt=v_opt,
        pobj=float(pobj_val),
        dobj=float(dobj_val),
        sol_status=sol_status,
        fixing_rows=fixing_rows,
        fixing_cols=fixing_cols,
        fixing_vals=fixing_vals,
        fixing_b=fixing_b,
        mccormick_rows=mccormick_rows,
        mccormick_cols=mccormick_cols,
        mccormick_vals=mccormick_vals,
        mccormick_b=mccormick_b,
    )


def solve_contract_relaxation(node: BabNode, sp, add_mccormick: bool) -> RelaxationSolveResult:
    pp, _ = evaluate_node(node, sp)
    L_reduced = reconstruct_graph_laplacian_from_pp(pp)
    _, C_data = convert_laplacian_to_adj(L_reduced)
    A_data, b_data = build_diagonal_constraints(pp.n)

    mccormick_rows = mccormick_cols = mccormick_vals = mccormick_b = None
    if add_mccormick:
        _, mccormick_b, mccormick_rows, mccormick_cols, mccormick_vals = build_mccormick_constraints(pp.n)

    X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek(
        pp.n,
        C_data,
        mccormick_rows=mccormick_rows,
        mccormick_cols=mccormick_cols,
        mccormick_vals=mccormick_vals,
        mccormick_b=mccormick_b,
        problem="primal",
    )
    return RelaxationSolveResult(
        C=C_data,
        A=A_data,
        b=b_data,
        X_opt=X_opt,
        S_opt=S_opt,
        y_opt=y_opt,
        u_opt=u_opt,
        v_opt=None,
        pobj=float(pobj_val),
        dobj=float(dobj_val),
        sol_status=sol_status,
        mccormick_rows=mccormick_rows,
        mccormick_cols=mccormick_cols,
        mccormick_vals=mccormick_vals,
        mccormick_b=mccormick_b,
    )


def solve_node_relaxation(node: BabNode, sp, bb_data_type: str, add_mccormick: bool) -> RelaxationSolveResult:
    if bb_data_type == "bound":
        return solve_bound_relaxation(node, sp, add_mccormick=add_mccormick)
    if bb_data_type == "contract":
        return solve_contract_relaxation(node, sp, add_mccormick=add_mccormick)
    raise ValueError(f"Unsupported bb_data_type: {bb_data_type}")


def save_batch(processed_dir: Path, graphs: List[HeteroData], batch_idx: int) -> int:
    batch_path = processed_dir / f"batch{batch_idx}.pt"
    torch.save(Batch.from_data_list(graphs), batch_path)
    return batch_idx + 1


def save_split(path: Path, split_data: List[HeteroData]):
    if split_data:
        torch.save(InMemoryDataset().collate(split_data), path)
    else:
        torch.save((None, None), path)


def build_splits(
    processed_dir: Path,
    train_ratio: float,
    valid_ratio: float,
    seed: int,
    shuffle: bool,
):
    batch_files = sorted(
        processed_dir.glob("batch*.pt"),
        key=lambda p: int(p.stem.replace("batch", "")),
    )
    if not batch_files:
        raise RuntimeError("No batch*.pt files found; cannot build train/valid/test splits.")

    data_list = []
    for batch_file in batch_files:
        batch_data = torch.load(batch_file, weights_only=False)
        data_list.extend(Batch.to_data_list(batch_data))

    if not data_list:
        raise RuntimeError("Batch files contained no data; cannot build train/valid/test splits.")

    if shuffle:
        split_rng = np.random.RandomState(seed)
        split_rng.shuffle(data_list)

    if len(data_list) < 10:
        train_data = data_list
        valid_data = []
        test_data = []
    else:
        n = len(data_list)
        train_end = int(train_ratio * n)
        valid_end = int((train_ratio + valid_ratio) * n)
        train_data = data_list[:train_end]
        valid_data = data_list[train_end:valid_end]
        test_data = data_list[valid_end:]

    save_split(processed_dir / "train.pt", train_data)
    save_split(processed_dir / "valid.pt", valid_data)
    save_split(processed_dir / "test.pt", test_data)
    return len(data_list), len(train_data), len(valid_data), len(test_data)


def validate_args(args: argparse.Namespace):
    if args.problem not in {"max_cut_sdp", "max_cut_regular_sdp"}:
        raise ValueError("--problem must be one of: max_cut_sdp, max_cut_regular_sdp.")
    if args.nnodes <= 1:
        raise ValueError("--nnodes must be > 1.")
    if args.num_instances <= 0:
        raise ValueError("--num-instances must be > 0.")
    if args.samples_per_batch <= 0:
        raise ValueError("--samples-per-batch must be > 0.")
    if args.max_attempts is not None and args.max_attempts <= 0:
        raise ValueError("--max-attempts must be > 0 when provided.")
    if args.num_branches < 0:
        raise ValueError("--num-branches must be >= 0.")
    if args.num_branches > args.nnodes - 1:
        raise ValueError("--num-branches must be <= --nnodes - 1.")
    if not (0 < args.train_ratio < 1):
        raise ValueError("--train-ratio must be in (0, 1).")
    if not (0 <= args.valid_ratio < 1):
        raise ValueError("--valid-ratio must be in [0, 1).")
    if args.train_ratio + args.valid_ratio >= 1:
        raise ValueError("--train-ratio + --valid-ratio must be < 1.")
    if args.problem == "max_cut_regular_sdp":
        if args.deg <= 0:
            raise ValueError("--deg must be > 0 for max_cut_regular_sdp.")
        if args.deg >= args.nnodes:
            raise ValueError("--deg must be smaller than --nnodes.")
        if (args.nnodes * args.deg) % 2 != 0:
            raise ValueError("--nnodes * --deg must be even for random regular graphs.")


def resolve_output_root(args: argparse.Namespace) -> Path:
    if args.problem == "max_cut_sdp":
        density_prob = density_to_probability(args.density)
        name = f"{args.problem}_{args.nnodes}_{density_tag(density_prob)}_nb{args.num_branches}"
    elif args.problem == "max_cut_regular_sdp":
        name = f"{args.problem}_{args.nnodes}_{args.deg}_nb{args.num_branches}"
    else:
        raise ValueError(f"args.problem = {args.problem}")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        script_dir = Path(__file__).resolve().parent
        out_dir = script_dir / out_dir
        mccormick_tag = "mccormick" if args.add_mccormick else "no_mccormick"
        out_dir = out_dir / Path(args.bb_data_type) / mccormick_tag
    return out_dir / name


def prepare_output_dir(processed_dir: Path, overwrite: bool):
    processed_dir.mkdir(parents=True, exist_ok=True)
    existing_pt = list(processed_dir.glob("*.pt"))
    if existing_pt and not overwrite:
        raise FileExistsError(
            f"Found existing .pt files in {processed_dir}. Use --overwrite or choose a different --out-dir."
        )
    if overwrite:
        for pt_file in existing_pt:
            pt_file.unlink()


def main():
    global rng
    args = parse_args()
    validate_args(args)
    rng = np.random.RandomState(args.seed)

    root = resolve_output_root(args)
    processed_dir = root / "processed"
    prepare_output_dir(processed_dir, args.overwrite)

    if args.problem == "max_cut_sdp":
        density_prob = density_to_probability(args.density)
        print(f"[config] problem={args.problem} nnodes={args.nnodes} density_prob={density_prob}")
    elif args.problem == "max_cut_regular_sdp":
        print(f"[config] problem={args.problem} nnodes={args.nnodes} deg={args.deg}")
    else:
        raise ValueError(f"Unsupported problem: {args.problem}")
    samples_per_instance = args.num_branches + 1
    target_samples = args.num_instances * samples_per_instance
    print(
        "[config] num_instances={} num_branches={} total_samples={} samples_per_batch={} max_attempts={} seed={} add_mccormick={}".format(
            args.num_instances,
            args.num_branches,
            target_samples,
            args.samples_per_batch,
            args.max_attempts if args.max_attempts is not None else 2 * args.num_instances,
            args.seed,
            args.add_mccormick,
        )
    )
    print(f"[output] root={root}")

    max_attempts = args.max_attempts if args.max_attempts is not None else 2 * args.num_instances
    graphs = []
    batch_idx = 0
    success_cnt = 0
    success_instances = 0
    attempt_cnt = 0

    pbar = tqdm(total=target_samples, desc="Solved samples")
    while success_instances < args.num_instances and attempt_cnt < max_attempts:
        attempt_cnt += 1
        try:
            adjacency, _, _ = generate_instance(args)
            sp = build_sp_from_adjacency(adjacency)
        except AssertionError:
            continue

        branch_order = rng.permutation(sp.bab_pb_size)[: args.num_branches]
        branch_values = rng.randint(0, 2, size=args.num_branches).astype(np.int8, copy=False)
        xfixed = np.zeros(sp.bab_pb_size, dtype=bool)
        sol = np.zeros(sp.bab_pb_size, dtype=np.int8)
        instance_graphs = []
        instance_ok = True

        for branch_depth in range(args.num_branches + 1):
            node = BabNode(xfixed=xfixed.copy(), sol=sol.copy(), level=branch_depth)
            try:
                result = solve_node_relaxation(
                    node,
                    sp,
                    bb_data_type=args.bb_data_type,
                    add_mccormick=args.add_mccormick,
                )
                if result.sol_status != SolutionStatus.Optimal:
                    raise AssertionError
                data = build_hetero_data_from_result(result)
            except AssertionError:
                instance_ok = False

            if branch_depth < args.num_branches:
                next_idx = branch_order[branch_depth]
                xfixed[next_idx] = True
                sol[next_idx] = branch_values[branch_depth]

            if not instance_ok:
                break

            instance_graphs.append(data)

        if not instance_ok or len(instance_graphs) != samples_per_instance:
            continue

        graphs.extend(instance_graphs)
        success_cnt += len(instance_graphs)
        success_instances += 1
        pbar.update(len(instance_graphs))
        pbar.set_postfix({"attempts": attempt_cnt, "instances": success_instances, "saved": success_cnt})

        if len(graphs) >= args.samples_per_batch:
            batch_idx = save_batch(processed_dir, graphs, batch_idx)
            graphs = []

    pbar.close()

    if graphs:
        batch_idx = save_batch(processed_dir, graphs, batch_idx)
        graphs = []

    if success_instances < args.num_instances:
        raise RuntimeError(
            f"Only generated {success_instances}/{args.num_instances} complete instances "
            f"({success_cnt}/{target_samples} samples) after {attempt_cnt} attempts. "
            "Increase --max-attempts or relax solver acceptance."
        )

    total, n_train, n_valid, n_test = build_splits(
        processed_dir=processed_dir,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
        shuffle=not args.no_shuffle_split,
    )

    print(f"[done] attempts={attempt_cnt} solved={success_cnt} batch_files={batch_idx}")
    print(f"[done] split sizes train={n_train} valid={n_valid} test={n_test} total={total}")


if __name__ == "__main__":
    main()
