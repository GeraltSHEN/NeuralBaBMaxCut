import torch
from torch_geometric.nn import MLP
from torch_scatter import scatter_sum


class SPPPGNBlock(torch.nn.Module):
    def __init__(self, in_features, out_features, mlp_layers, layernorm, act):
        super().__init__()

        self.mlp1 = MLP([in_features] + [out_features] * mlp_layers, act=act, norm=None, plain_last=False)
        self.mlp2 = MLP([1] + [out_features] * mlp_layers, act=act, norm=None, plain_last=False)
        self.skip = MLP([out_features] * (mlp_layers + 1), act=act, norm=None, plain_last=False)
        if layernorm:
            self.ln = torch.nn.LayerNorm(out_features)
        else:
            self.ln = torch.nn.Identity()

    def forward(self, inputs, mask, C, idx, vals):
        x1 = self.mlp1(inputs)
        vals = self.mlp2(vals[:, None])

        if mask is not None:
            x1 = x1.masked_fill(~mask.unsqueeze(-1), 0.)

        b_idx, n_idx, l_idx = idx
        B, N, _, F = x1.shape

        # 1. Flatten the spatial grid for contiguous 1D memory lookup
        x1_flat = x1.view(B * N, N, F)
        flat_gather_idx = b_idx * N + n_idx

        # 1D gather (Much faster than advanced 3D indexing)
        x1_gathered = x1_flat[flat_gather_idx]

        # Element-wise message construction
        msg = x1_gathered * vals.unsqueeze(1)

        # 2. Optimized segment-reduction scatter
        flat_scatter_idx = b_idx * N + l_idx
        out_flat = scatter_sum(msg, flat_scatter_idx, dim=0, dim_size=B * N)

        # Reshape back to the 4D grid and symmetrize
        mult = out_flat.view(B, N, N, F).transpose(1, 2)
        mult = self.ln(mult)
        mult = mult + mult.transpose(1, 2)

        if mask is not None:
            mult = mult.masked_fill(~mask.unsqueeze(3), 0.)

        out = self.skip(inputs + mult)
        return out
