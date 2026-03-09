import argparse
from pathlib import Path
from typing import List
import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData, InMemoryDataset
from tqdm import tqdm

from generate_graph import (generate_max_cut_sdp, generate_max_cut_regular_sdp, convert_laplacian_to_adj, 
                            generate_mccormick, lift_matrix)
from max_cut_pp import BabNode, build_x_bounds, evaluate_node, reconstruct_graph_laplacian_from_pp
from max_cut_sp import build_sp_from_adjacency
from mosek_solve import solve_max_cut_sdp_mosek, solve_max_cut_sdp_mosek_pp

from mosek.fusion import SolutionStatus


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
    elif args.problem == "max_cut_regular_sdp":
        return generate_max_cut_regular_sdp(nnodes=args.nnodes, deg=args.deg)
    else:
        raise ValueError(f"Unsupported problem: {args.problem}")


def build_hetero_data(C: np.ndarray, A: np.ndarray, b: np.ndarray, X, y, dual, pobj: float,
                      degree: np.ndarray | None = None,
                      lb: np.ndarray | None = None, ub: np.ndarray | None = None):
    m = b.shape[0]
    n = C.shape[0]

    A_t = torch.from_numpy(A).float().reshape(-1, A.shape[-1]).T
    A_where = torch.where(A_t)
    c2v_idx = torch.vstack(A_where)
    c2v_value = A_t[A_where][:, None]

    C_t = torch.from_numpy(C).float().reshape(-1)[None]
    C_where = torch.where(C_t)
    o2v_idx = torch.vstack(C_where)
    o2v_value = C_t[C_where][:, None]

    def psd_sqrt(Z: np.ndarray) -> np.ndarray:
        eigvals, eigvecs = np.linalg.eigh(Z)
        np.maximum(eigvals, 0.0, out=eigvals)
        return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T

    x_solution = torch.from_numpy(X).float().reshape(-1)
    x_sqrt_solution = torch.from_numpy(psd_sqrt(X)).float().reshape(-1)
    # x_sqrt_np = x_sqrt_solution.reshape(n, n).numpy()
    # x_recon_err = np.linalg.norm(x_sqrt_np @ x_sqrt_np.T - X)
    # print(f"[check] ||X_sqrt @ X_sqrt.T - X||_F = {x_recon_err:.6e}")
    y_solution = torch.from_numpy(y).float()
    dual_solution = torch.from_numpy(dual).float().reshape(-1)
    dual_sqrt_solution = torch.from_numpy(psd_sqrt(dual)).float().reshape(-1)
    # dual_sqrt_np = dual_sqrt_solution.reshape(n, n).numpy()
    # dual_recon_err = np.linalg.norm(dual_sqrt_np @ dual_sqrt_np.T - dual)
    # print(f"[check] ||dual_sqrt @ dual_sqrt.T - dual||_F = {dual_recon_err:.6e}")

    if (lb is None) != (ub is None):
        raise ValueError("lb and ub must either both be provided or both be omitted.")

    data_kwargs = dict(
        cons={"num_nodes": m, "x": torch.empty(m, 0)},
        vals={"num_nodes": n ** 2, "x": torch.empty(n ** 2, 0)},
        obj={"num_nodes": 1, "x": torch.ones(1).float()},
        cons__to__vals={"edge_index": c2v_idx, "edge_attr": c2v_value},
        obj__to__vals={"edge_index": o2v_idx, "edge_attr": o2v_value},
        x_solution=x_solution,
        x_sqrt_solution=x_sqrt_solution,
        y_solution=y_solution,
        dual_solution=dual_solution,
        dual_sqrt_solution=dual_sqrt_solution,
        obj_solution=torch.tensor([float(pobj)], dtype=torch.float32),
        b=torch.from_numpy(b).float(),
    )
    if degree is not None:
        data_kwargs["degree"] = torch.from_numpy(degree).float().reshape(-1)
    if lb is not None and ub is not None:
        lb_t = torch.from_numpy(lb).float().reshape(-1)[None]
        lb_where = torch.where(lb_t)
        ub_t = torch.from_numpy(ub).float().reshape(-1)[None]
        ub_where = torch.where(ub_t)
        data_kwargs["lb"] = {"num_nodes": 1, "x": torch.ones(1).float()}
        data_kwargs["ub"] = {"num_nodes": 1, "x": torch.ones(1).float()}
        data_kwargs["lb__to__vals"] = {
            "edge_index": torch.vstack(lb_where),
            "edge_attr": lb_t[lb_where][:, None],
        }
        data_kwargs["ub__to__vals"] = {
            "edge_index": torch.vstack(ub_where),
            "edge_attr": ub_t[ub_where][:, None],
        }
    return HeteroData(**data_kwargs)


_DIAG_CONSTRAINT_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_MCCORMICK_CONSTRAINT_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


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


def build_mccormick_constraints(n: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _MCCORMICK_CONSTRAINT_CACHE.get(n)
    if cached is not None:
        return cached
    
    A, b, rows, cols, vals = generate_mccormick(nnodes=n)
    _MCCORMICK_CONSTRAINT_CACHE[n] = (A, b, rows, cols, vals)
    return A, b, rows, cols, vals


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
        out_dir = out_dir / Path(args.bb_data_type)
    return out_dir / name


def prepare_output_dir(processed_dir: Path, overwrite: bool):
    processed_dir.mkdir(parents=True, exist_ok=True)
    existing_pt = list(processed_dir.glob("*.pt"))
    if existing_pt and not overwrite:
        raise FileExistsError(
            f"Found existing .pt files in {processed_dir}. Use --overwrite or choose --dataset-name."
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
        "[config] num_instances={} num_branches={} total_samples={} samples_per_batch={} max_attempts={} seed={}".format(
            args.num_instances,
            args.num_branches,
            target_samples,
            args.samples_per_batch,
            args.max_attempts if args.max_attempts is not None else 2 * args.num_instances,
            args.seed,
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
            C, A, b = generate_instance(args)
            if args.add_mccormick:
                C = lift_matrix(C)
            sp = build_sp_from_adjacency(C)
        except (AssertionError):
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
                if args.bb_data_type == "bound":
                    # raise NotImplementedError("disabled for now. need to produce duals for additional constraints")
                    lb, ub, fixing_rows, fixing_cols, fixing_vals, fixing_b = build_x_bounds(node, sp.n)
                    _, C_source = convert_laplacian_to_adj(sp.L)
                    mccormick_A, mccormick_b, \
                            mccormick_rows, mccormick_cols, mccormick_vals = generate_mccormick(sp.n)
                    def get_pobj_with_mccormick(C_source, fixing_rows, fixing_cols, fixing_vals, fixing_b):
                        X_opt, S_opt, y_opt, u_opt, v_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek_pp(
                            sp.n,
                            C_source,
                            fixing_rows=fixing_rows,
                            fixing_cols=fixing_cols,
                            fixing_vals=fixing_vals,
                            fixing_b=fixing_b,
                            mccormick_rows=mccormick_rows,
                            mccormick_cols=mccormick_cols,
                            mccormick_vals=mccormick_vals,
                            mccormick_b=mccormick_b,
                            problem="primal")
                        print(f"=== bound. branch {branch_depth} with mccormick ===")
                        print(f"pobj: {pobj_val}, dobj: {dobj_val}, status: {sol_status}")
                        print(f"1/4 <L,X>: {0.25 * np.trace(sp.L @ X_opt)}, <C,X>: {np.trace(C_source @ X_opt)}")
                        out1 = np.dot(b, y_opt) + np.dot(mccormick_b, u_opt) + np.dot(fixing_b, v_opt)
                        fixing_A = np.zeros((fixing_b.shape[0], sp.n, sp.n), dtype=np.float64)
                        fixing_A[fixing_rows, fixing_cols // sp.n, fixing_cols % sp.n] = fixing_vals
                        sym_mccormick_A = 0.5 * (mccormick_A + np.transpose(mccormick_A, (0, 2, 1)))
                        sym_fixing_A = 0.5 * (fixing_A + np.transpose(fixing_A, (0, 2, 1)))       
                        out2 = np.linalg.norm(S_opt - \
                                    (np.diag(y_opt) - C_source + \
                                     np.einsum('i,ijk->jk', u_opt, sym_mccormick_A) + \
                                     np.einsum('i,ijk->jk', v_opt, sym_fixing_A)))
                        print(f"<b, y> + <b, u>: {out1}")
                        print(f"S = Diag(y) - C_reduced + A*(u)?: {out2}")
                        print(f"is S PSD or NSD? its min eigenval: {np.linalg.eigvalsh(S_opt)[0]}; "
                          f"its max eigenval: {np.linalg.eigvalsh(S_opt)[-1]}")
                        return X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status
                    def get_pobj_without_mccormick(C_source, fixing_rows, fixing_cols, fixing_vals, fixing_b):
                        X_opt, S_opt, y_opt, u_opt, v_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek_pp(
                            sp.n,
                            C_source,
                            fixing_rows=fixing_rows,
                            fixing_cols=fixing_cols,
                            fixing_vals=fixing_vals,
                            fixing_b=fixing_b,
                            problem="primal")
                        print(f"=== bound. branch {branch_depth} without mccormick ===")
                        print(f"pobj: {pobj_val}, dobj: {dobj_val}, status: {sol_status}")
                        print(f"1/4 <L,X>: {0.25 * np.trace(sp.L @ X_opt)}, <C,X>: {np.trace(C_source @ X_opt)}")
                        out1 = np.dot(b, y_opt) + np.dot(fixing_b, v_opt)
                        fixing_A = np.zeros((fixing_b.shape[0], sp.n, sp.n), dtype=np.float64)
                        fixing_A[fixing_rows, fixing_cols // sp.n, fixing_cols % sp.n] = fixing_vals
                        sym_fixing_A = 0.5 * (fixing_A + np.transpose(fixing_A, (0, 2, 1)))      
                        print(f"fixing A shape {fixing_A.shape}, vopt shape: {v_opt.shape}")
                        out2 = np.linalg.norm(S_opt - (np.diag(y_opt) - C_source))
                        out2 = np.linalg.norm(S_opt - \
                                    (np.diag(y_opt) - C_source + \
                                     np.einsum('i,ijk->jk', v_opt, sym_fixing_A)))
                        print(f"<b, y> + <b, u>: {out1}")
                        print(f"S = Diag(y) - C_reduced + A*(u)?: {out2}")
                        print(f"is S PSD or NSD? its min eigenval: {np.linalg.eigvalsh(S_opt)[0]}; "
                          f"its max eigenval: {np.linalg.eigvalsh(S_opt)[-1]}")
                        return X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status
                    
                    X_opt, S_opt, y_opt, u_opt, tight_pobj, dobj_val, sol_status = \
                        get_pobj_with_mccormick(C_source, fixing_rows, fixing_cols, fixing_vals, fixing_b)
                    X_opt, S_opt, y_opt, u_opt, basic_pobj, dobj_val, sol_status = \
                        get_pobj_without_mccormick(C_source, fixing_rows, fixing_cols, fixing_vals, fixing_b)
                    print(f"tight_obj: {tight_pobj}; basic_obj: {basic_pobj}")
                    print(f"tight_pobj - basic_pobj: {tight_pobj - basic_pobj}")
                    if branch_depth == 6:
                        raise ValueError("stop here")
                    data = build_hetero_data(C, A, b, X_opt, y_opt, S_opt, tight_pobj, lb=lb, ub=ub)
                elif args.bb_data_type == "contract":
                    pp, _ = evaluate_node(node, sp)
                    L_reduced = reconstruct_graph_laplacian_from_pp(pp)
                    _, C_reduced = convert_laplacian_to_adj(L_reduced)

                    def get_pobj_with_mccormick(L_source, C_source):
                        n = pp.n
                        A_solver, b_solver = build_diagonal_constraints(n)
                        mccormick_A, mccormick_b, \
                            mccormick_rows, mccormick_cols, mccormick_vals = generate_mccormick(pp.n)
                        X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek(
                            n,
                            C_source,
                            mccormick_rows,
                            mccormick_cols,
                            mccormick_vals,
                            mccormick_b,
                            problem="primal",
                        )
                        print(f"=== contract. branch {branch_depth} with mccormick ===")
                        print(f"pobj: {pobj_val}, dobj: {dobj_val}, status: {sol_status}")
                        print(f"1/4 <L,X>: {0.25 * np.trace(L_source @ X_opt)}, <C,X>: {np.trace(C_source @ X_opt)}")
                        out1 = np.dot(b_solver, y_opt) + np.dot(mccormick_b, u_opt)
                        sym_mccormick_A = 0.5 * (mccormick_A + np.transpose(mccormick_A, (0, 2, 1)))
                        out2 = np.linalg.norm(
                            S_opt - (np.diag(y_opt) - C_source + np.einsum('i,ijk->jk', u_opt, sym_mccormick_A))
                        )
                        print(f"<b, y> + <b, u>: {out1}")
                        print(f"S = Diag(y) - C_reduced + A*(u)?: {out2}")
                        print(f"is S PSD or NSD? its min eigenval: {np.linalg.eigvalsh(S_opt)[0]}; "
                              f"its max eigenval: {np.linalg.eigvalsh(S_opt)[-1]}")
                        return A_solver, b_solver, C_source, X_opt, S_opt, y_opt, pobj_val, dobj_val, sol_status

                    def get_pobj_without_mccormick(L_source, C_source):
                        n = pp.n
                        A_solver, b_solver = build_diagonal_constraints(n)
                        X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek(
                            n,
                            C_source,
                            problem="primal",
                        )
                        print(f"=== contract. branch {branch_depth} without mccormick ===")
                        print(f"pobj: {pobj_val}, dobj: {dobj_val}, status: {sol_status}")
                        print(f"1/4 <L,X>: {0.25 * np.trace(L_source @ X_opt)}, <C,X>: {np.trace(C_source @ X_opt)}")
                        out1 = np.dot(b_solver, y_opt)
                        out2 = np.linalg.norm(S_opt - (np.diag(y_opt) - C_source))
                        print(f"<b, y> + <b, u>: {out1}")
                        print(f"S = Diag(y) - C_reduced + A*(u)?: {out2}")
                        print(f"is S PSD or NSD? its min eigenval: {np.linalg.eigvalsh(S_opt)[0]}; "
                              f"its max eigenval: {np.linalg.eigvalsh(S_opt)[-1]}")
                        return A_solver, b_solver, C_source, X_opt, S_opt, y_opt, pobj_val, dobj_val, sol_status

                    A_reduced, b_reduced, C_data, X_opt, S_opt, y_opt, tight_pobj, tight_dobj, tight_status = \
                        get_pobj_with_mccormick(L_reduced, C_reduced)
                    _, _, _, _, _, _, basic_pobj, basic_dobj, basic_status = \
                        get_pobj_without_mccormick(L_reduced, C_reduced)
                    print(f"tight_obj: {tight_pobj}; basic_obj: {basic_pobj}")
                    print(f"tight_dobj: {tight_dobj}; basic_dobj: {basic_dobj}")
                    print(f"tight_pobj - basic_pobj: {tight_pobj - basic_pobj}")
                    if tight_status != SolutionStatus.Optimal or basic_status != SolutionStatus.Optimal:
                        raise AssertionError
                    sol_status = tight_status
                    if branch_depth == 10:
                        raise ValueError("stop here")
                    data = build_hetero_data(C_data, A_reduced, b_reduced, X_opt, y_opt, S_opt, tight_pobj)
                else:
                    raise ValueError(f"Unsupported bb_data_type: {args.bb_data_type}")
                assert sol_status == SolutionStatus.Optimal
            except (AssertionError):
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
