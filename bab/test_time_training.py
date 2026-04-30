import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from max_cut_pp import BabNode
from max_cut_sp import build_sp_from_adjacency
from generate_data import build_hetero_data_without_solution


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


def training(samples, batchsize, adjacency, model, device):
    model = model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters())
    dataset = generate_specific(adjacency, samples)
    loader = DataLoader(dataset,
                        batch_size=batchsize,
                        shuffle=True,
                        pin_memory=True)
    pbar = tqdm(loader)
    for batch in pbar:
        batch = batch.to(device)
        pred_X, pred_V, pred_y, pred_S, C, b = model(batch)

        # finetune the backbone + dual head
        loss = -(pred_y * b).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()

        pbar.set_postfix({'dual loss': loss.detach().item()})

    primal_params = model.predictor.primal_predictor.parameters()
    opt_primal = torch.optim.Adam(primal_params)
    pbar = tqdm(loader)
    for batch in pbar:
        batch = batch.to(device)
        pred_X, pred_V, pred_y, pred_S, C, b = model(batch)

        # finetune the primal head
        loss = (pred_X * C).sum((1, 2)).mean()
        opt_primal.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(primal_params, max_norm=1.0, error_if_nonfinite=True)
        opt_primal.step()

        pbar.set_postfix({'primal loss': loss.detach().item()})

    model.eval()


if __name__ == "__main__":
    adj = np.array([[0., 0., 1., 1., 1., 1., 1., 1., 1., 0., 1., 0., 1., 0., 1., 0.,
        1., 0., 1., 1.],
       [0., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 0., 1., 1., 0., 0.,
        0., 1., 0., 0.],
       [1., 0., 0., 1., 0., 0., 0., 1., 0., 1., 1., 0., 1., 1., 1., 1.,
        0., 1., 1., 1.],
       [1., 0., 1., 0., 1., 0., 1., 0., 0., 1., 1., 0., 1., 1., 0., 0.,
        0., 0., 0., 0.],
       [1., 1., 0., 1., 0., 1., 1., 0., 1., 1., 0., 1., 0., 0., 0., 0.,
        0., 1., 1., 0.],
       [1., 0., 0., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1., 1.,
        0., 0., 1., 0.],
       [1., 0., 0., 1., 1., 1., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0.,
        0., 1., 1., 0.],
       [1., 0., 1., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 1., 1.,
        1., 1., 1., 0.],
       [1., 1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 1., 1., 0., 0.,
        0., 1., 0., 1.],
       [0., 1., 1., 1., 1., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.,
        1., 1., 1., 1.],
       [1., 1., 1., 1., 0., 1., 1., 0., 0., 0., 0., 1., 0., 0., 1., 1.,
        0., 0., 1., 1.],
       [0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 1., 0., 0., 1., 0., 0.,
        0., 1., 1., 0.],
       [1., 1., 1., 1., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0., 1., 1.,
        1., 1., 0., 0.],
       [0., 1., 1., 1., 0., 0., 1., 0., 1., 0., 0., 1., 0., 0., 1., 0.,
        0., 1., 0., 0.],
       [1., 0., 1., 0., 0., 1., 0., 1., 0., 0., 1., 0., 1., 1., 0., 0.,
        1., 1., 1., 0.],
       [0., 0., 1., 0., 0., 1., 0., 1., 0., 1., 1., 0., 1., 0., 0., 0.,
        1., 0., 1., 1.],
       [1., 0., 0., 0., 0., 0., 0., 1., 0., 1., 0., 0., 1., 0., 1., 1.,
        0., 0., 1., 0.],
       [0., 1., 1., 0., 1., 0., 1., 1., 1., 1., 0., 1., 1., 1., 1., 0.,
        0., 0., 0., 0.],
       [1., 0., 1., 0., 1., 1., 1., 1., 0., 1., 1., 1., 0., 0., 1., 1.,
        1., 0., 0., 1.],
       [1., 0., 1., 0., 0., 0., 0., 0., 1., 1., 1., 0., 0., 0., 0., 1.,
        0., 0., 1., 0.]], dtype=np.float32)
    batch = generate_specific(adj, 100)
