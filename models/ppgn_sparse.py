import torch
from torch_geometric.nn import MLP

from models.hetero_higher_order import HigherOrder


# https://github.com/hadarser/ProvablyPowerfulGraphNetworks_torch/blob/master/layers/modules.py
class PPGNBlock(torch.nn.Module):
    def __init__(self, in_features, out_features, mlp_layers, layernorm, act):
        super().__init__()

        self.mlp1 = MLP([in_features] + [out_features] * mlp_layers, act=act, norm=None, plain_last=False)
        self.mlp2 = MLP([1] + [out_features] * mlp_layers, act=act, norm=None, plain_last=False)
        self.skip = MLP([out_features] * (mlp_layers + 1), act=act, norm=None, plain_last=False)
        if layernorm:
            self.ln = torch.nn.LayerNorm(out_features)
        else:
            self.ln = torch.nn.Identity()

    def forward(self, inputs, mask, idx, vals):
        x1 = self.mlp1(inputs)
        vals = self.mlp2(vals[:, None])

        if mask is not None:
            x1 = x1.masked_fill(~mask.unsqueeze(3), 0.)

        # dense matmul
        # x2 = torch.zeros_like(x1)
        # x2[idx[0], idx[1], idx[2], :] = vals
        # mult = torch.einsum('bmnf,bnlf->bmlf', x1, x2)

        b_idx, n_idx, l_idx = idx
        B, N, _, F = x1.shape

        # (nnz, N, F)
        x1_gathered = x1[b_idx, :, n_idx, :]

        # shape (nnz, N, F) * (nnz, 1, F)
        msg = x1_gathered * vals.unsqueeze(1)

        out_flat = torch.zeros(B * N, N, F, dtype=x1.dtype, device=x1.device)
        flat_idx = b_idx * N + l_idx

        out_flat.index_add_(dim=0, index=flat_idx, source=msg)

        mult = out_flat.view(B, N, N, F).transpose(1, 2)
        mult = self.ln(mult)
        mult = mult + mult.transpose(1, 2)

        if mask is not None:
            mult = mult.masked_fill(~mask.unsqueeze(3), 0.)

        out = self.skip(inputs + mult)
        return out


class PPGNSP(HigherOrder):
    def __init__(self,
                 no_mp,
                 no_wl,
                 no_dual,
                 target,
                 hid_dim,
                 num_encode_layers,
                 num_conv_layers,
                 gnn_mlp_layers,
                 num_pred_layers,
                 block_mlp_layers,
                 layernorm,
                 norm,
                 act):
        super().__init__(no_mp,
                         no_wl,
                         no_dual,
                         target,
                         hid_dim,
                         num_encode_layers,
                         num_conv_layers,
                         gnn_mlp_layers,
                         num_pred_layers,
                         norm,
                         act)

        if not no_wl:
            self.init_higher_order_layers(num_conv_layers, hid_dim, block_mlp_layers, layernorm, act)

    def init_higher_order_layers(self, num_conv_layers, hid_dim, block_mlp_layers, layernorm, act):
        self.higher_orders = torch.nn.ModuleList()
        for layer in range(num_conv_layers):
            self.higher_orders.append(PPGNBlock(hid_dim, hid_dim, block_mlp_layers, layernorm, act))
