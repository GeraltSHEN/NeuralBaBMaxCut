import argparse
import csv
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from tqdm import tqdm

from torch_geometric.data import Batch, HeteroData

from bab.convert_biqmac_lib import mac_to_bab_adjacency
from bab.mosek_solve import solve_max_cut_sdp_mosek
from models import get_model


FIELDS = ["instance", "mosek_obj", "mosek_time", "gnn_obj", "gnn_time"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="bab_outputs/test_lib")
    parser.add_argument("--instance-dir", type=str, required=True)
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--finetune-epochs", type=int, default=0)
    return parser.parse_args()


def load_instances(instance_dir):
    files = sorted(p for p in Path(instance_dir).iterdir() if p.is_file())
    return [(p.name, mac_to_bab_adjacency(p)) for p in files]


def result_path(args):
    ckpt = Path(args.checkpoint_dir).name
    inst = Path(args.instance_dir).name
    return Path(args.out_dir) / ckpt / inst / "result.csv"


def load_rows(path):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["instance"]: row for row in csv.DictReader(f)}


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def missing(row, *cols):
    return any(str(row.get(col, "")).strip() == "" for col in cols)


def mosek_solve(adjacency, solve_max_cut_sdp_mosek):
    tic = time.perf_counter()
    _, _, _, _, pobj_val, _, _ = solve_max_cut_sdp_mosek(adjacency.shape[0], adjacency, problem="primal")
    elapsed = time.perf_counter() - tic
    return pobj_val, elapsed


def load_gnn(checkpoint_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = Path(checkpoint_dir)
    with open(ckpt / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = get_model(SimpleNamespace(**cfg["gnn"]))
    state = torch.load(ckpt / "best_model0.pt", map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, device


def gnn_batch(adjacency):
    n = adjacency.shape[0]

    C_t = torch.from_numpy(adjacency.astype(np.float32, copy=False)).reshape(-1)[None]
    o_where = torch.where(C_t != 0)
    o2v_idx = torch.vstack(o_where)
    o2v_val = C_t[o_where][:, None]

    graph = HeteroData(
        cons={"num_nodes": n, "x": torch.empty(n, 0)},
        vals={"num_nodes": n * n, "x": torch.empty(n * n, 0)},
        obj={"num_nodes": 1, "x": torch.ones(1).float()},
        obj__to__vals={"edge_index": o2v_idx, "edge_attr": o2v_val},
    )

    batch = Batch.from_data_list([graph], exclude_keys=["x", "nulls", "c_eigval", "c_eigvec"])
    return batch


def gnn_solve(adjacency, model, device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))
    tic = time.perf_counter()
    with torch.no_grad():
        _, _, pred_y, _, _, b = model(gnn_batch(adjacency).to(device))
    if pred_y is not None:
        pred_obj = (pred_y * b).sum(1).item()
    else:
        raise ValueError("GNN doesn't predict dual")
    elapsed = time.perf_counter() - tic
    return pred_obj, elapsed


def test_time_training(epochs, adjacency, model, device):
    batch = gnn_batch(adjacency).to(device)

    model = model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters())
    pbar = tqdm(range(epochs))
    for _ in pbar:
        pred_X, pred_V, pred_y, pred_S, C, b = model(batch)

        loss = -(pred_y * b).sum(1)

        optimizer.zero_grad()
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()

        pbar.set_postfix({'loss': loss.detach().item()})

    model.eval()


def main():
    args = parse_args()

    instances = load_instances(args.instance_dir)
    csv_path = result_path(args)

    old_rows = load_rows(csv_path)
    rows = []
    for name, _ in instances:
        row = {field: "" for field in FIELDS}
        row.update(old_rows.get(name, {}))
        row["instance"] = name
        rows.append(row)

    gnn = load_gnn(args.checkpoint_dir)
    if instances:
        mosek_solve(instances[0][1], solve_max_cut_sdp_mosek)
        gnn_solve(instances[0][1], *gnn)

    save_rows(csv_path, rows)
    for row, (_, adjacency) in zip(rows, instances):
        if missing(row, "mosek_obj", "mosek_time"):
            row["mosek_obj"], row["mosek_time"] = mosek_solve(adjacency, solve_max_cut_sdp_mosek)
            save_rows(csv_path, rows)

        if args.finetune_epochs:
            # refresh weights
            gnn = load_gnn(args.checkpoint_dir)
            test_time_training(args.finetune_epochs, adjacency, *gnn)

        row["gnn_obj"], row["gnn_time"] = gnn_solve(adjacency, *gnn)
        save_rows(csv_path, rows)

    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
