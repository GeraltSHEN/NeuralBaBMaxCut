import argparse
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import List

import generate_graph
import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData, InMemoryDataset
from tqdm import tqdm

from generate_graph import (
    convert_laplacian_to_adj,
    generate_max_cut_regular_sdp,
    generate_max_cut_sdp,
    generate_max_cut_sdp_pm1,
    generate_max_cut_sdp_pw,
    generate_max_cut_sdp_w,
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
    # A: np.ndarray
    # b: np.ndarray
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
        choices=[
            "max_cut_sdp",
            "max_cut_sdp_pm1",
            "max_cut_sdp_pw",
            "max_cut_sdp_w",
            "max_cut_regular_sdp",
        ],
        help="Graph family used to generate max-cut SDP instances.",
    )
    parser.add_argument("--nnodes", type=int, default=50, help="Number of nodes in each graph.")
    parser.add_argument(
        "--density",
        type=float,
        default=60.0,
        help="ER edge density as percent (0,100] or probability (0,1]. Used for ER max_cut_sdp variants.",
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
        "--num-decisions",
        type=int,
        default=1,
        help="Number of full branching-decision lines to sample per generated instance.",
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
        "--skip-solve-basic",
        "--skip_solve_basic",
        action="store_true",
        help="Skip solving the basic SDP relaxation.",
    )
    parser.add_argument(
        "--skip-solve-mccormick",
        "--skip_solve_mccormick",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip solving the McCormick SDP relaxation.",
    )
    parser.add_argument(
        "--no-shuffle-split",
        action="store_true",
        help="Disable shuffling before splitting train/valid/test.",
    )
    parser.add_argument(
        "--train-only",
        "--train_only",
        action="store_true",
        help="Generate only the train split.",
    )
    parser.add_argument(
        "--valid-only",
        "--valid_only",
        action="store_true",
        help="Generate only the valid split.",
    )
    parser.add_argument(
        "--test-only",
        "--test_only",
        action="store_true",
        help="Generate only the test split.",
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
    if args.problem in {"max_cut_sdp", "max_cut_sdp_pm1", "max_cut_sdp_pw", "max_cut_sdp_w"}:
        density_prob = density_to_probability(args.density)
        if args.problem == "max_cut_sdp":
            return generate_max_cut_sdp(nnodes=args.nnodes, density=density_prob)
        if args.problem == "max_cut_sdp_pm1":
            return generate_max_cut_sdp_pm1(nnodes=args.nnodes, density=density_prob)
        if args.problem == "max_cut_sdp_pw":
            return generate_max_cut_sdp_pw(nnodes=args.nnodes, density=density_prob)
        return generate_max_cut_sdp_w(nnodes=args.nnodes, density=density_prob)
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
    # A: np.ndarray,
    # b: np.ndarray,
    X: np.ndarray | None,
    y: np.ndarray | None,
    dual: np.ndarray | None,
    pobj: float | None,
    fixing_rows: np.ndarray | None = None,
    fixing_cols: np.ndarray | None = None,
    fixing_vals: np.ndarray | None = None,
    fixing_b: np.ndarray | None = None,
    mccormick_rows: np.ndarray | None = None,
    mccormick_cols: np.ndarray | None = None,
    mccormick_vals: np.ndarray | None = None,
    mccormick_b: np.ndarray | None = None,
):
    # m = b.shape[0]
    n = C.shape[0]

    # c2v_idx, c2v_value = dense_constraint_matrix_to_edges(A)
    o2v_idx, o2v_value = dense_objective_matrix_to_edges(C)

    data_kwargs = dict(
        cons={"num_nodes": n, "x": torch.empty(n, 0)},
        vals={"num_nodes": n ** 2, "x": torch.empty(n ** 2, 0)},
        obj={"num_nodes": 1, "x": torch.ones(1).float()},
        # cons__to__vals={"edge_index": c2v_idx, "edge_attr": c2v_value},
        obj__to__vals={"edge_index": o2v_idx, "edge_attr": o2v_value},
        # b=torch.from_numpy(b).float(),
    )
    if X is not None and y is not None and dual is not None and pobj is not None:
        data_kwargs["x_solution"] = torch.from_numpy(X).float().reshape(-1)
        data_kwargs["y_solution"] = torch.from_numpy(y).float()
        data_kwargs["dual_solution"] = torch.from_numpy(dual).float().reshape(-1)
        data_kwargs["obj_solution"] = torch.tensor([float(pobj)], dtype=torch.float32)

    add_sparse_constraint(
        data_kwargs,
        "fixing",
        n,
        fixing_rows,
        fixing_cols,
        fixing_vals,
        fixing_b,
    )
    # NOTE don't store mccormick as they won't change 
    # add_sparse_constraint(
    #     data_kwargs,
    #     "mccormick",
    #     n,
    #     mccormick_rows,
    #     mccormick_cols,
    #     mccormick_vals,
    #     mccormick_b,
    # )
    return HeteroData(**data_kwargs)


def build_hetero_data_from_result(result: RelaxationSolveResult) -> HeteroData:
    return build_hetero_data(
        result.C,
        # result.A,
        # result.b,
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
_MCCORMICK_CONSTRAINT_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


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


def build_mccormick_constraints(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cached = _MCCORMICK_CONSTRAINT_CACHE.get(n)
    if cached is not None:
        return cached

    b, rows, cols, vals = generate_mccormick(n)
    _MCCORMICK_CONSTRAINT_CACHE[n] = (b, rows, cols, vals)
    return b, rows, cols, vals


def build_bound_problem_data(node: BabNode, sp, add_mccormick: bool):
    # A_data, b_data = build_diagonal_constraints(sp.n)
    _, C_data = convert_laplacian_to_adj(sp.L)
    _, _, fixing_rows, fixing_cols, fixing_vals, fixing_b = build_x_bounds(node, sp.n)

    mccormick_rows = mccormick_cols = mccormick_vals = mccormick_b = None
    if add_mccormick:
        mccormick_b, mccormick_rows, mccormick_cols, mccormick_vals = build_mccormick_constraints(sp.n)

    return (
        C_data,
        # A_data,
        # b_data,
        fixing_rows,
        fixing_cols,
        fixing_vals,
        fixing_b,
        mccormick_rows,
        mccormick_cols,
        mccormick_vals,
        mccormick_b,
    )


def solve_bound_relaxation(node: BabNode, sp, add_mccormick: bool) -> RelaxationSolveResult:
    (
        C_data,
        # A_data,
        # b_data,
        fixing_rows,
        fixing_cols,
        fixing_vals,
        fixing_b,
        mccormick_rows,
        mccormick_cols,
        mccormick_vals,
        mccormick_b,
    ) = build_bound_problem_data(node, sp, add_mccormick)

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
        # A=A_data,
        # b=b_data,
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


def build_contract_problem_data(node: BabNode, sp, add_mccormick: bool):
    pp, _ = evaluate_node(node, sp)
    L_reduced = reconstruct_graph_laplacian_from_pp(pp)
    _, C_data = convert_laplacian_to_adj(L_reduced)
    # A_data, b_data = build_diagonal_constraints(pp.n)

    mccormick_rows = mccormick_cols = mccormick_vals = mccormick_b = None
    if add_mccormick:
        mccormick_b, mccormick_rows, mccormick_cols, mccormick_vals = build_mccormick_constraints(pp.n)

    return (
        C_data,
        # A_data,
        # b_data,
        mccormick_rows,
        mccormick_cols,
        mccormick_vals,
        mccormick_b,
    )


def solve_contract_relaxation(node: BabNode, sp, add_mccormick: bool) -> RelaxationSolveResult:
    (
        C_data,
        # A_data,
        # b_data,
        mccormick_rows,
        mccormick_cols,
        mccormick_vals,
        mccormick_b,
    ) = build_contract_problem_data(node, sp, add_mccormick)

    X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek(
        C_data.shape[0],
        C_data,
        mccormick_rows=mccormick_rows,
        mccormick_cols=mccormick_cols,
        mccormick_vals=mccormick_vals,
        mccormick_b=mccormick_b,
        problem="primal",
    )
    return RelaxationSolveResult(
        C=C_data,
        # A=A_data,
        # b=b_data,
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


def build_hetero_data_with_solution(
    node: BabNode,
    sp,
    bb_data_type: str,
    add_mccormick: bool,
    solution: RelaxationSolveResult,
) -> HeteroData:
    if bb_data_type == "bound":
        (
            C_data,
            # A_data,
            # b_data,
            fixing_rows,
            fixing_cols,
            fixing_vals,
            fixing_b,
            mccormick_rows,
            mccormick_cols,
            mccormick_vals,
            mccormick_b,
        ) = build_bound_problem_data(node, sp, add_mccormick)
        return build_hetero_data(
            C_data,
            # A_data,
            # b_data,
            solution.X_opt,
            solution.y_opt,
            solution.S_opt,
            solution.pobj,
            fixing_rows=fixing_rows,
            fixing_cols=fixing_cols,
            fixing_vals=fixing_vals,
            fixing_b=fixing_b,
            mccormick_rows=mccormick_rows,
            mccormick_cols=mccormick_cols,
            mccormick_vals=mccormick_vals,
            mccormick_b=mccormick_b,
        )
    if bb_data_type == "contract":
        (
            C_data,
            # A_data,
            # b_data,
            mccormick_rows,
            mccormick_cols,
            mccormick_vals,
            mccormick_b,
        ) = build_contract_problem_data(node, sp, add_mccormick)
        return build_hetero_data(
            C_data,
            # A_data,
            # b_data,
            solution.X_opt,
            solution.y_opt,
            solution.S_opt,
            solution.pobj,
            mccormick_rows=mccormick_rows,
            mccormick_cols=mccormick_cols,
            mccormick_vals=mccormick_vals,
            mccormick_b=mccormick_b,
        )
    raise ValueError(f"Unsupported bb_data_type: {bb_data_type}")


def build_hetero_data_without_solution(node: BabNode, sp, bb_data_type: str, add_mccormick: bool) -> HeteroData:
    if bb_data_type == "bound":
        (
            C_data,
            # A_data,
            # b_data,
            fixing_rows,
            fixing_cols,
            fixing_vals,
            fixing_b,
            mccormick_rows,
            mccormick_cols,
            mccormick_vals,
            mccormick_b,
        ) = build_bound_problem_data(node, sp, add_mccormick)
        return build_hetero_data(
            C_data,
            # A_data,
            # b_data,
            None,
            None,
            None,
            None,
            fixing_rows=fixing_rows,
            fixing_cols=fixing_cols,
            fixing_vals=fixing_vals,
            fixing_b=fixing_b,
            mccormick_rows=mccormick_rows,
            mccormick_cols=mccormick_cols,
            mccormick_vals=mccormick_vals,
            mccormick_b=mccormick_b,
        )
    if bb_data_type == "contract":
        (
            C_data,
            # A_data,
            # b_data,
            mccormick_rows,
            mccormick_cols,
            mccormick_vals,
            mccormick_b,
        ) = build_contract_problem_data(node, sp, add_mccormick)
        return build_hetero_data(
            C_data,
            # A_data,
            # b_data,
            None,
            None,
            None,
            None,
            mccormick_rows=mccormick_rows,
            mccormick_cols=mccormick_cols,
            mccormick_vals=mccormick_vals,
            mccormick_b=mccormick_b,
        )
    raise ValueError(f"Unsupported bb_data_type: {bb_data_type}")


def list_batch_files(processed_dir: Path, prefix: str = "batch") -> list[Path]:
    return sorted(
        processed_dir.glob(f"{prefix}*.pt"),
        key=lambda p: int(p.stem.replace(prefix, "")),
    )


def save_batch(processed_dir: Path, graphs: List[HeteroData], batch_idx: int, prefix: str = "batch") -> int:
    batch_path = processed_dir / f"{prefix}{batch_idx}.pt"
    torch.save(Batch.from_data_list(graphs), batch_path)
    return batch_idx + 1


def save_split(path: Path, split_data: List[HeteroData]):
    if split_data:
        torch.save(InMemoryDataset().collate(split_data), path)
    else:
        torch.save((None, None), path)


def load_data_list_from_batches(processed_dir: Path, prefix: str = "batch") -> list[HeteroData]:
    batch_files = list_batch_files(processed_dir, prefix=prefix)
    if not batch_files:
        raise RuntimeError(f"No {prefix}*.pt files found; cannot build dataset.")

    data_list = []
    for batch_file in batch_files:
        batch_data = torch.load(batch_file, weights_only=False)
        data_list.extend(Batch.to_data_list(batch_data))

    if not data_list:
        raise RuntimeError(f"{prefix}*.pt files contained no data; cannot build dataset.")
    return data_list


def finalize_split_from_batches(processed_dir: Path, split_name: str) -> int:
    prefix = f"{split_name}_batch"
    batch_files = list_batch_files(processed_dir, prefix=prefix)
    if not batch_files:
        save_split(processed_dir / f"{split_name}.pt", [])
        return 0

    data_list = load_data_list_from_batches(processed_dir, prefix=prefix)
    save_split(processed_dir / f"{split_name}.pt", data_list)
    total = len(data_list)
    del data_list
    gc.collect()

    for batch_file in batch_files:
        batch_file.unlink()
    return total


def build_splits(
    processed_dir: Path,
    train_ratio: float,
    valid_ratio: float,
    seed: int,
    shuffle: bool,
):
    data_list = load_data_list_from_batches(processed_dir)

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


def build_instance_split_labels(
    num_instances: int,
    train_ratio: float,
    valid_ratio: float,
    seed: int,
    shuffle: bool,
) -> np.ndarray:
    train_count = int(train_ratio * num_instances)
    valid_count = int(valid_ratio * num_instances)
    test_count = num_instances - train_count - valid_count
    labels = np.array(
        ["train"] * train_count + ["valid"] * valid_count + ["test"] * test_count,
        dtype=object,
    )
    if shuffle and labels.size:
        split_rng = np.random.RandomState(seed)
        split_rng.shuffle(labels)
    return labels


def get_requested_split(args: argparse.Namespace) -> str | None:
    if args.train_only:
        return "train"
    if args.valid_only:
        return "valid"
    if args.test_only:
        return "test"
    return None


def validate_args(args: argparse.Namespace):
    er_problem_types = {"max_cut_sdp", "max_cut_sdp_pm1", "max_cut_sdp_pw", "max_cut_sdp_w"}
    all_problem_types = er_problem_types | {"max_cut_regular_sdp"}
    if args.problem not in all_problem_types:
        raise ValueError(
            "--problem must be one of: max_cut_sdp, max_cut_sdp_pm1, max_cut_sdp_pw, "
            "max_cut_sdp_w, max_cut_regular_sdp."
        )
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
    if args.num_decisions <= 0:
        raise ValueError("--num-decisions must be > 0.")
    if args.num_branches == 0 and args.num_decisions > 1:
        raise ValueError("--num-decisions must be 1 when --num-branches is 0.")
    if not (0 < args.train_ratio < 1):
        raise ValueError("--train-ratio must be in (0, 1).")
    if not (0 <= args.valid_ratio < 1):
        raise ValueError("--valid-ratio must be in [0, 1).")
    if args.train_ratio + args.valid_ratio >= 1:
        raise ValueError("--train-ratio + --valid-ratio must be < 1.")
    requested_splits = int(args.train_only) + int(args.valid_only) + int(args.test_only)
    if requested_splits > 1:
        raise ValueError("At most one of --train-only, --valid-only, --test-only can be set.")
    if args.problem == "max_cut_regular_sdp":
        if args.deg <= 0:
            raise ValueError("--deg must be > 0 for max_cut_regular_sdp.")
        if args.deg >= args.nnodes:
            raise ValueError("--deg must be smaller than --nnodes.")
        if (args.nnodes * args.deg) % 2 != 0:
            raise ValueError("--nnodes * --deg must be even for random regular graphs.")


def resolve_output_root(args: argparse.Namespace) -> Path:
    if args.problem in {"max_cut_sdp", "max_cut_sdp_pm1", "max_cut_sdp_pw", "max_cut_sdp_w"}:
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


def prepare_output_dir(processed_dir: Path, overwrite: bool, requested_split: str | None):
    processed_dir.mkdir(parents=True, exist_ok=True)
    if requested_split is not None:
        split_path = processed_dir / f"{requested_split}.pt"
        split_batch_files = list(processed_dir.glob(f"{requested_split}_batch*.pt"))
        if (split_path.exists() or split_batch_files) and not overwrite:
            raise FileExistsError(
                f"Found existing split artifacts for {requested_split} in {processed_dir}. "
                "Use --overwrite or choose a different --out-dir."
            )
        if overwrite:
            if split_path.exists():
                split_path.unlink()
            for batch_file in split_batch_files:
                batch_file.unlink()
        return

    existing_pt = list(processed_dir.glob("*.pt"))
    if existing_pt and not overwrite:
        raise FileExistsError(
            f"Found existing .pt files in {processed_dir}. Use --overwrite or choose a different --out-dir."
        )
    if overwrite:
        for pt_file in existing_pt:
            pt_file.unlink()


def determine_solve_mode(args: argparse.Namespace) -> str:
    if args.skip_solve_basic:
        return "skip"
    if args.add_mccormick and args.skip_solve_mccormick:
        return "basic"
    return "full"


def main():
    global rng
    args = parse_args()
    validate_args(args)
    rng = np.random.RandomState(args.seed)
    generate_graph.rng = np.random.RandomState(args.seed)
    branch_rng = np.random.default_rng()
    requested_split = get_requested_split(args)

    root = resolve_output_root(args)
    processed_dir = root / "processed"
    prepare_output_dir(processed_dir, args.overwrite, requested_split)

    if args.problem in {"max_cut_sdp", "max_cut_sdp_pm1", "max_cut_sdp_pw", "max_cut_sdp_w"}:
        density_prob = density_to_probability(args.density)
        print(f"[config] problem={args.problem} nnodes={args.nnodes} density_prob={density_prob}")
    elif args.problem == "max_cut_regular_sdp":
        print(f"[config] problem={args.problem} nnodes={args.nnodes} deg={args.deg}")
    else:
        raise ValueError(f"Unsupported problem: {args.problem}")
    samples_per_instance = (args.num_branches + 1) * args.num_decisions
    target_samples = args.num_instances * samples_per_instance
    print(
        "[config] num_instances={} num_branches={} num_decisions={} total_samples={} samples_per_batch={} max_attempts={} seed={} add_mccormick={} skip_solve_basic={} skip_solve_mccormick={} requested_split={}".format(
            args.num_instances,
            args.num_branches,
            args.num_decisions,
            target_samples,
            args.samples_per_batch,
            args.max_attempts if args.max_attempts is not None else 2 * args.num_instances,
            args.seed,
            args.add_mccormick,
            args.skip_solve_basic,
            args.skip_solve_mccormick,
            requested_split if requested_split is not None else "all",
        )
    )
    print(f"[output] root={root}")

    max_attempts = args.max_attempts if args.max_attempts is not None else 2 * args.num_instances
    graphs = []
    batch_idx = 0
    split_batch_idx = None
    success_cnt = 0
    success_instances = 0
    attempt_cnt = 0
    split_labels = None
    split_graphs = None
    use_split_specific_outputs = requested_split is not None
    if use_split_specific_outputs:
        if requested_split is None:
            split_labels = build_instance_split_labels(
                num_instances=args.num_instances,
                train_ratio=args.train_ratio,
                valid_ratio=args.valid_ratio,
                seed=args.seed,
                shuffle=not args.no_shuffle_split,
            )
        split_graphs = {"train": [], "valid": [], "test": []}
        split_batch_idx = {"train": 0, "valid": 0, "test": 0}

    pbar = tqdm(total=target_samples, desc="Generated samples", disable=True)
    while success_instances < args.num_instances and attempt_cnt < max_attempts:
        attempt_cnt += 1
        try:
            adjacency, _, _ = generate_instance(args)
            sp = build_sp_from_adjacency(adjacency)
        except AssertionError:
            continue

        instance_graphs = []
        instance_ok = True
        split_name = requested_split if requested_split is not None else (
            None if split_labels is None else str(split_labels[success_instances])
        )
        solve_mode = determine_solve_mode(args)
        used_decisions = set()

        for _ in range(args.num_decisions):
            while True:
                branch_order = branch_rng.permutation(sp.bab_pb_size)[: args.num_branches]
                branch_values = branch_rng.integers(0, 2, size=args.num_branches, dtype=np.int8)
                decision_key = (branch_order.tobytes(), branch_values.tobytes())
                if decision_key not in used_decisions:
                    used_decisions.add(decision_key)
                    break

            xfixed = np.zeros(sp.bab_pb_size, dtype=bool)
            sol = np.zeros(sp.bab_pb_size, dtype=np.int8)

            for branch_depth in range(args.num_branches + 1):
                node = BabNode(xfixed=xfixed.copy(), sol=sol.copy(), level=branch_depth)
                try:
                    if solve_mode == "full":
                        result = solve_node_relaxation(
                            node,
                            sp,
                            bb_data_type=args.bb_data_type,
                            add_mccormick=args.add_mccormick,
                        )
                        if result.sol_status != SolutionStatus.Optimal:
                            raise AssertionError
                        data = build_hetero_data_from_result(result)
                    elif solve_mode == "basic":
                        result = solve_node_relaxation(
                            node,
                            sp,
                            bb_data_type=args.bb_data_type,
                            add_mccormick=False,
                        )
                        if result.sol_status != SolutionStatus.Optimal:
                            raise AssertionError
                        data = build_hetero_data_with_solution(
                            node,
                            sp,
                            bb_data_type=args.bb_data_type,
                            add_mccormick=args.add_mccormick,
                            solution=result,
                        )
                    else:
                        data = build_hetero_data_without_solution(
                            node,
                            sp,
                            bb_data_type=args.bb_data_type,
                            add_mccormick=args.add_mccormick,
                        )
                except AssertionError:
                    instance_ok = False

                if branch_depth < args.num_branches:
                    next_idx = branch_order[branch_depth]
                    xfixed[next_idx] = True
                    sol[next_idx] = branch_values[branch_depth]

                if not instance_ok:
                    break

                instance_graphs.append(data)

            if not instance_ok:
                break

        if not instance_ok or len(instance_graphs) != samples_per_instance:
            continue

        if split_graphs is None:
            graphs.extend(instance_graphs)
        else:
            split_graphs[split_name].extend(instance_graphs)
        success_cnt += len(instance_graphs)
        success_instances += 1
        pbar.update(len(instance_graphs))
        pbar.set_postfix({"attempts": attempt_cnt, "instances": success_instances, "saved": success_cnt})

        if split_graphs is None and len(graphs) >= args.samples_per_batch:
            batch_idx = save_batch(processed_dir, graphs, batch_idx)
            graphs = []
        if split_graphs is not None and len(split_graphs[split_name]) >= args.samples_per_batch:
            split_prefix = f"{split_name}_batch"
            split_batch_idx[split_name] = save_batch(
                processed_dir,
                split_graphs[split_name],
                split_batch_idx[split_name],
                prefix=split_prefix,
            )
            split_graphs[split_name] = []

    pbar.close()

    if split_graphs is None:
        if graphs:
            batch_idx = save_batch(processed_dir, graphs, batch_idx)
            graphs = []

    if success_instances < args.num_instances:
        raise RuntimeError(
            f"Only generated {success_instances}/{args.num_instances} complete instances "
            f"({success_cnt}/{target_samples} samples) after {attempt_cnt} attempts. "
            "Increase --max-attempts or relax solver acceptance."
        )

    if split_graphs is not None:
        for split_name, pending_graphs in split_graphs.items():
            if pending_graphs:
                split_prefix = f"{split_name}_batch"
                split_batch_idx[split_name] = save_batch(
                    processed_dir,
                    pending_graphs,
                    split_batch_idx[split_name],
                    prefix=split_prefix,
                )
                split_graphs[split_name] = []

        if requested_split is None:
            n_train = finalize_split_from_batches(processed_dir, "train")
            n_valid = finalize_split_from_batches(processed_dir, "valid")
            n_test = finalize_split_from_batches(processed_dir, "test")
        else:
            requested_total = finalize_split_from_batches(processed_dir, requested_split)
            n_train = requested_total if requested_split == "train" else 0
            n_valid = requested_total if requested_split == "valid" else 0
            n_test = requested_total if requested_split == "test" else 0
        total = n_train + n_valid + n_test
    else:
        total, n_train, n_valid, n_test = build_splits(
            processed_dir=processed_dir,
            train_ratio=args.train_ratio,
            valid_ratio=args.valid_ratio,
            seed=args.seed,
            shuffle=not args.no_shuffle_split,
        )

    print(f"[done] attempts={attempt_cnt} generated={success_cnt} batch_files={batch_idx}")
    print(f"[done] split sizes train={n_train} valid={n_valid} test={n_test} total={total}")


if __name__ == "__main__":
    main()
