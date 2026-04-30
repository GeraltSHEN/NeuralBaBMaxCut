from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import sys
from convert_biqmac_lib import mac_to_bab_adjacency
from generate_data import build_hetero_data_without_solution
from max_cut_pp import BabNode
from max_cut_sp import build_sp_from_adjacency
from loguru import logger
import copy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import get_model


def generate_specific(adjacency, repeats, rng=None):
    if rng is None:
        rng = np.random.RandomState(1)

    N = adjacency.shape[0]
    num_branches = N - 3

    graphs = []
    success_cnt = 0

    pbar = tqdm(total=(num_branches + 1) * repeats, desc="Generated samples", disable=True)

    # adjacency given
    sp = build_sp_from_adjacency(adjacency)
    used_decisions = set()

    for _ in range(repeats):
        instance_graphs = []
        while True:
            branch_order = rng.choice(sp.bab_pb_size, size=num_branches, replace=False)
            branch_values = rng.randint(0, 2, size=num_branches, dtype=np.int8)
            decision_key = (branch_order.tobytes(), branch_values.tobytes())
            if decision_key not in used_decisions:
                used_decisions.add(decision_key)
                break

        xfixed = np.zeros(sp.bab_pb_size, dtype=bool)
        sol = np.zeros(sp.bab_pb_size, dtype=np.int8)

        for branch_depth in range(num_branches + 1):
            node = BabNode(xfixed=xfixed.copy(), sol=sol.copy(), level=branch_depth)
            data = build_hetero_data_without_solution(
                node,
                sp,
                bb_data_type='contract',
                add_mccormick=False,
            )

            if branch_depth < num_branches:
                next_idx = branch_order[branch_depth]
                xfixed[next_idx] = True
                sol[next_idx] = branch_values[branch_depth]

            instance_graphs.append(data)

        graphs.extend(instance_graphs)
        success_cnt += len(instance_graphs)
        pbar.update(len(instance_graphs))
        pbar.set_postfix({"instances": success_cnt})

    pbar.close()

    return graphs


def training(dual_itr, prim_itr, batchsize, adjacency, model, device):
    model = model.to(device)

    eval_data = generate_specific(adjacency, 10, np.random.RandomState(999999998))
    val_loader = DataLoader(eval_data, batch_size=batchsize, shuffle=False)

    best_model = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters())
    best_loss = 1.e10
    for epoch in range(dual_itr):
        dataset = generate_specific(adjacency, 1, np.random.RandomState(epoch))
        dataloader = DataLoader(dataset, batch_size=batchsize, shuffle=True)
        total_loss = 0.
        val_loss = 0.

        model.train()
        for batch in dataloader:
            batch = batch.to(device)
            pred_X, pred_V, pred_y, pred_S, C, b = model(batch)

            # finetune the backbone + dual head
            loss = -(pred_y * b).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

            total_loss += loss.detach().item() * batch.num_graphs

        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred_X, pred_V, pred_y, pred_S, C, b = model(batch)
                loss = -(pred_y * b).sum()
                val_loss += loss.detach().item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())

        logger.info(f'epoch: {epoch}, dual loss: {total_loss / len(dataset):.3f}, val {val_loss / len(eval_data)}')

    primal_params = list(model.predictor.primal_predictor.parameters())
    opt_primal = torch.optim.Adam(primal_params)
    best_loss = 1.e10
    for epoch in range(prim_itr):
        dataset = generate_specific(adjacency, 1, np.random.RandomState(epoch + 999999999))
        dataloader = DataLoader(dataset, batch_size=batchsize, shuffle=True)
        total_loss = 0.
        val_loss = 0.

        model.train()
        for batch in dataloader:
            batch = batch.to(device)
            pred_X, pred_V, pred_y, pred_S, C, b = model(batch)

            # finetune the primal head
            loss = (pred_X * C).sum((1, 2)).mean()
            opt_primal.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(primal_params, max_norm=1.0, error_if_nonfinite=True)
            opt_primal.step()

            total_loss += loss.detach().item() * batch.num_graphs

        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred_X, pred_V, pred_y, pred_S, C, b = model(batch)
                loss = (pred_X * C).sum()
                val_loss += loss.detach().item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())

        logger.info(f'epoch: {epoch}, primal loss: {total_loss / len(dataset)}, val {val_loss / len(eval_data)}')

    model.load_state_dict(best_model)
    model.eval()


if __name__ == "__main__":
    def mac_to_bab_adjacency(mac_file) -> np.ndarray:
        lines = Path(mac_file).read_text().strip().splitlines()
        n, _ = map(int, lines[0].split())
        adj = np.zeros((n, n), dtype=np.float64)
        for line in lines[1:]:
            i, j, w = line.split()
            i = int(i) - 1
            j = int(j) - 1
            w = float(w)
            adj[i, j] += w
            adj[j, i] += w
        return adj

    def load_instances_from_folder(instance_dir: str, num_instances: int) -> tuple[list[np.ndarray], list[str]]:
        files = sorted(p for p in Path(instance_dir).iterdir() if p.is_file())
        if num_instances > 0:
            files = files[:num_instances]
        instances = [mac_to_bab_adjacency(path) for path in files]
        return instances, [path.name for path in files]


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

    adj = load_instances_from_folder('mac_all/g05_80', 1)[0][0]
    batch = generate_specific(adj, 1)

    gnn_model, gnn_device = load_gnn_model('logs/pd_layernorm_dense', device='cuda')
    training(10, 500, 32, adj, gnn_model, gnn_device)
