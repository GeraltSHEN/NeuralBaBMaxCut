import torch
from torch_geometric.nn import MLP


class DeltaPPGNBlock(torch.nn.Module):
    def __init__(self, in_features, out_features, mlp_layers, layernorm, act):
        super().__init__()

        self.mlp1 = MLP([in_features] + [out_features] * mlp_layers, act=act, norm=None, plain_last=False)
        self.mlp2 = MLP([1] + [out_features] * mlp_layers, act=act, norm=None, plain_last=False)
        self.skip = MLP([out_features] * (mlp_layers + 1), act=act, norm=None, plain_last=False)
        if layernorm:
            self.ln = torch.nn.LayerNorm(out_features)
        else:
            self.ln = torch.nn.Identity()

    # @torch.compile(dynamic=True)
    def forward(self, inputs, mask, C, *args):
        x1 = self.mlp1(inputs)
        vals = self.mlp2(C[..., None])

        # use dense C @ X multiplication
        if mask is not None:
            x1 = x1.masked_fill(~mask.unsqueeze(3), 0.)
            vals = vals.masked_fill(~mask.unsqueeze(3), 0.)

        mult = torch.einsum('bmnf,bnlf->bmlf', x1, vals)
        mult = self.ln(mult)
        mult = mult + mult.transpose(1, 2)

        out = self.skip(inputs + mult)
        return out
