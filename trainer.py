import torch


def edge_weight_abs_sum(C: torch.Tensor) -> torch.Tensor:
    # Per-graph normalization factor for objective-like losses.
    return C.abs().sum((1, 2)).clamp_min(1.0)


class SSLDualTrainer:
    def __init__(self):
        self.best_obj = -1.e8
        self.patience = 0

    def train(self, dataloader, model, optimizer, device):
        model.train()

        train_losses = 0.
        num_graphs = 0
        for i, data in enumerate(dataloader):
            data = data.to(device)

            pred_X, pred_V, pred_y, pred_S, C, b = model(data)

            norm = edge_weight_abs_sum(C)
            loss = -(pred_y * b).sum(1) / norm

            train_losses += loss.detach().sum()
            num_graphs += data.num_graphs

            optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

        return train_losses / num_graphs

    @torch.no_grad()
    def eval(self, dataloader, model, device):
        model.eval()

        val_objs = 0.
        num_graphs = 0
        objgaps = 0.
        max_obj_gap = torch.tensor(0.0, device=device)
        for i, data in enumerate(dataloader):
            data = data.to(device)

            pred_X, pred_V, pred_y, pred_S, C, b = model(data)
            obj_pred = (pred_y * b).sum(1)
            num_graphs += data.num_graphs

            obj_gt = data.obj_solution
            obj_scale = obj_gt.abs().clamp_min(1.0)
            obj_gap = (obj_pred - obj_gt).abs() / obj_scale
            objgaps += obj_gap.sum()
            max_obj_gap = torch.maximum(max_obj_gap, obj_gap.max())
            val_objs += obj_pred.sum()

        return val_objs / num_graphs, objgaps / num_graphs, max_obj_gap

    def step(self, val_obj):
        # maximizing the dual obj
        if self.best_obj < val_obj:
            self.patience = 0
            self.best_obj = val_obj
        else:
            self.patience += 1


class SSLPrimalTrainer:
    def __init__(self):
        self.best_obj = 1.e8
        self.patience = 0

    def train(self, dataloader, model, optimizer, device):
        model.train()

        train_losses = 0.
        num_graphs = 0
        for i, data in enumerate(dataloader):
            data = data.to(device)

            pred_X, pred_V, pred_y, pred_S, C, b = model(data)
            # the padding of C are 0s, so it is find if pred_X has some nonzero paddings
            norm = edge_weight_abs_sum(C)
            loss = ((pred_X * C).sum((1, 2)) / norm).mean()
            train_losses += loss.detach() * data.num_graphs
            num_graphs += data.num_graphs

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

        return train_losses / num_graphs

    @torch.no_grad()
    def eval(self, dataloader, model, device):
        model.eval()

        val_objs = 0.
        num_graphs = 0
        objgaps = 0.
        max_obj_gap = torch.tensor(0.0, device=device)
        for i, data in enumerate(dataloader):
            data = data.to(device)

            pred_X, pred_V, pred_y, pred_S, C, b = model(data)
            num_graphs += data.num_graphs

            # quick evaluation
            obj_pred = (pred_X * C).sum((1, 2))
            obj_gt = data.obj_solution
            obj_scale = obj_gt.abs().clamp_min(1.0)
            obj_gap = (obj_pred - obj_gt).abs() / obj_scale
            objgaps += obj_gap.sum()
            max_obj_gap = torch.maximum(max_obj_gap, obj_gap.max())
            val_objs += obj_pred.sum()

        return val_objs / num_graphs, objgaps / num_graphs, max_obj_gap

    def step(self, val_obj):
        # minimizing the dual obj
        if self.best_obj > val_obj:
            self.patience = 0
            self.best_obj = val_obj
        else:
            self.patience += 1


class SSLPrimalDualTrainer(SSLDualTrainer):
    # can evaluate on either primal or dual, we choose dual
    def train(self, dataloader, model, optimizer, device):
        model.train()

        train_losses = 0.
        num_graphs = 0
        for i, data in enumerate(dataloader):
            data = data.to(device)

            pred_X, pred_V, pred_y, pred_S, C, b = model(data)

            norm = edge_weight_abs_sum(C)
            loss = (pred_X * pred_S).sum((1, 2)) / norm

            train_losses += loss.detach().sum()
            num_graphs += data.num_graphs

            optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

        return train_losses / num_graphs


class SSLPrimalDualPretrainTrainer(SSLPrimalTrainer):
    # can evaluate on either primal or dual, we choose primal because dual is not trained
    def train(self, dataloader, model, optimizer, device):
        model.train()

        train_losses = 0.
        num_graphs = 0
        for i, data in enumerate(dataloader):
            data = data.to(device)

            pred_X, pred_V, pred_y, pred_S, C, b = model(data)

            norm = edge_weight_abs_sum(C)
            loss = (pred_X * pred_S).sum((1, 2)) / norm

            train_losses += loss.detach().sum()
            num_graphs += data.num_graphs

            optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

        return train_losses / num_graphs
