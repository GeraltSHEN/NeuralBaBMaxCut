import pdb
from typing import Dict

import torch
from torch_geometric.nn import MLP, GraphNorm, LayerNorm as PyGLayerNorm
from torch.nn import LayerNorm
from torch_geometric.typing import EdgeType, NodeType
from torch_geometric.utils import to_dense_batch

from models.modules import SpatialLayerNorm, Layer2to1, LayerReduction
from models.ppgn_sparse import SPPPGNBlock
from models.ppgn import PPGNBlock
from models.deltappgn import DeltaPPGNBlock
from models.util import need_padding


class PrimalPredict(torch.nn.Module):
    def __init__(self, hid_dim, out_dim, num_pred_layers, act):
        super().__init__()
        # self.primal_predictor = Layer2to1(hid_dim, out_dim, num_pred_layers, act)
        self.primal_predictor = LayerReduction(hid_dim, out_dim, num_pred_layers, act)

    def forward(self, vals, real_x_x_mask, real_y_mask, C):
        # B * N * N * F
        pred_V = self.primal_predictor(vals, real_x_x_mask)
        pred_V = torch.nn.functional.normalize(pred_V, p=2, dim=2)
        pred_X = torch.einsum('bnf,bmf->bnm', pred_V, pred_V)
        if real_x_x_mask is not None:
            pred_X = pred_X.masked_fill(~real_x_x_mask, 0.)

        pred_y, pred_S = None, None
        return pred_X, pred_V, pred_y, pred_S


class DualPredict(torch.nn.Module):
    def __init__(self, hid_dim, num_pred_layers, act):
        super().__init__()
        self.dual_predictor = Layer2to1(hid_dim, 1, num_pred_layers, act)

    def forward(self, vals, real_x_x_mask, real_y_mask, C):
        pred_y = self.dual_predictor(vals, real_x_x_mask).squeeze(-1)
        if real_y_mask is not None:
            # we need to mask out some paddings!
            pred_y = pred_y.masked_fill(~real_y_mask, 0.)
        pred_S = C - torch.diag_embed(pred_y, dim1=1, dim2=2)
        eigvals = torch.linalg.eigvalsh(pred_S)
        delta = torch.min(eigvals, dim=1).values
        delta = torch.clamp(-delta, min=0.)
        # corrected pred y, that satisfies the PSD of S
        pred_y = pred_y - delta[:, None]
        if real_y_mask is not None:
            # we need to mask out some paddings!
            pred_y = pred_y.masked_fill(~real_y_mask, 0.)
        # pred_S is already masked for new paddings
        pred_S = C - torch.diag_embed(pred_y, dim1=1, dim2=2)

        pred_X, pred_V = None, None
        return pred_X, pred_V, pred_y, pred_S


class PrimalDualPredict(torch.nn.Module):
    def __init__(self, hid_dim, out_dim, num_pred_layers, act):
        super().__init__()
        self.dual_predictor = DualPredict(hid_dim, num_pred_layers, act)
        self.primal_predictor = PrimalPredict(hid_dim, out_dim, num_pred_layers, act)

    def forward(self, vals, real_x_x_mask, real_y_mask, C):
        pred_X, pred_V, _, _ = self.primal_predictor(vals, real_x_x_mask, real_y_mask, C)
        _, _, pred_y, pred_S = self.dual_predictor(vals, real_x_x_mask, real_y_mask, C)
        return pred_X, pred_V, pred_y, pred_S


class HigherOrder(torch.nn.Module):
    def __init__(self,
                 sparse,
                 target,
                 hid_dim,
                 out_dim,
                 num_encode_layers,
                 num_conv_layers,
                 num_pred_layers,
                 block_mlp_layers,
                 layernorm,
                 norm,
                 act):
        super().__init__()
        self.vals_encoder = MLP([2] + [hid_dim] * num_encode_layers, act=act, norm=None)
        self.num_conv_layers = num_conv_layers

        self.higher_orders = torch.nn.ModuleList()
        if sparse == 'dense':
            LAYER = PPGNBlock
        elif sparse == 'sparse':
            LAYER = SPPPGNBlock
        elif sparse == 'delta':
            LAYER = DeltaPPGNBlock
        else:
            raise ValueError
        for layer in range(num_conv_layers):
            self.higher_orders.append(LAYER(hid_dim, hid_dim, block_mlp_layers, layernorm, act))

        self.norms = torch.nn.ModuleList()
        self.norm_type = norm
        for layer in range(num_conv_layers):
            if norm == 'layernorm':
                self.norms.append(LayerNorm(hid_dim))
            elif norm == 'pyglayernorm':
                self.norms.append(PyGLayerNorm(hid_dim, mode='graph'))  # mode=node falls back to torch.LayerNorm
            elif norm == 'spatialnorm':
                self.norms.append(SpatialLayerNorm(hid_dim))
            elif norm == 'graphnorm':
                self.norms.append(GraphNorm(hid_dim))
            else:
                raise ValueError

        if target == 'dual':
            self.predictor = DualPredict(hid_dim, num_pred_layers, act)
        elif target == 'primal':
            self.predictor = PrimalPredict(hid_dim, out_dim, num_pred_layers, act)
        elif 'primal' in target and 'dual' in target:
            self.predictor = PrimalDualPredict(hid_dim, out_dim, num_pred_layers, act)
        else:
            raise ValueError

    def load_pretrained_dual_state_dict(self, state_dict):
        # Allow loading checkpoints saved either as raw state_dict or wrapped in {"state_dict": ...}.
        if 'state_dict' in state_dict and isinstance(state_dict['state_dict'], dict):
            state_dict = state_dict['state_dict']

        remapped_state_dict = {}
        for key, val in state_dict.items():
            # Handle DDP checkpoints that keep the "module." prefix.
            if key.startswith('module.'):
                key = key[len('module.'):]

            # Map dual-only predictor keys into the primal+dual predictor layout.
            if key.startswith('predictor.dual_predictor.') and \
                    not key.startswith('predictor.dual_predictor.dual_predictor.'):
                key = key.replace('predictor.dual_predictor.',
                                  'predictor.dual_predictor.dual_predictor.',
                                  1)

            remapped_state_dict[key] = val

        incompatible = self.load_state_dict(remapped_state_dict, strict=False)
        non_primal_missing = [
            key for key in incompatible.missing_keys
            if not key.startswith('predictor.primal_predictor.')
        ]
        if incompatible.unexpected_keys or non_primal_missing:
            raise ValueError(
                "Dual checkpoint is incompatible with current model. "
                f"unexpected_keys={incompatible.unexpected_keys}, "
                f"non_primal_missing={non_primal_missing}"
            )
        return incompatible

    def freeze_all_but_primal_head(self):
        if not hasattr(self.predictor, 'primal_predictor'):
            raise ValueError("Primal predictor is required to freeze all but primal head.")

        for param in self.parameters():
            param.requires_grad = False
        for param in self.predictor.primal_predictor.parameters():
            param.requires_grad = True

    def init_embedding(self, data):
        batch_dict: Dict[NodeType, torch.LongTensor] = data.batch_dict
        edge_index_dict: Dict[EdgeType, torch.LongTensor] = data.edge_index_dict
        edge_attr_dict: Dict[EdgeType, torch.FloatTensor] = data.edge_attr_dict

        device = batch_dict['vals'].device

        # reshape encoded SDP into batch of square features
        if need_padding(batch_dict['cons']):
            _, real_x_mask = to_dense_batch(torch.empty(batch_dict['cons'].shape[0], device=device),
                                            batch_dict['cons'])  # B x Nmax x F
            real_x_x_mask = torch.einsum('bn,bm->bnm', real_x_mask, real_x_mask)  # B x Nmax x Nmax
            B = real_x_x_mask.shape[0]
            N = real_x_x_mask.shape[1]
        else:
            real_x_x_mask = None
            B = batch_dict['cons'].max() + 1
            N = batch_dict['cons'].shape[0] // B

        flat_C = torch.zeros(data['vals'].num_nodes, 1, device=device, dtype=torch.float)
        flat_C[edge_index_dict[('obj', 'to', 'vals')][1]] = edge_attr_dict[('obj', 'to', 'vals')]

        if real_x_x_mask is not None:
            C = torch.zeros(real_x_x_mask.shape + (1,), device=device, dtype=torch.float)
            C[real_x_x_mask] = flat_C
        else:
            C = flat_C.reshape(B, N, N, 1)

        # encode the diagonal entries
        vals_embedding = torch.cat(
            [C,
             torch.eye(C.shape[1], dtype=torch.float, device=C.device)[None, :, :, None].expand(B, -1, -1, -1)],
            dim=3)

        vals_embedding = self.vals_encoder(vals_embedding)

        return batch_dict, vals_embedding, real_x_x_mask, C.squeeze(-1)

    def forward(self, data):
        # embedding
        batch_dict, vals, real_x_x_mask, C = self.init_embedding(data)
        B, N, _, _ = vals.shape

        idx = torch.where(C)
        c_vals = C[idx]

        # WL message passing
        for i in range(self.num_conv_layers):
            vals = self.higher_orders[i](vals, real_x_x_mask, C, idx, c_vals)

            if self.norm_type == 'spatialnorm' or self.norm_type == 'layernorm':
                vals = self.norms[i](vals)
                if real_x_x_mask is not None:
                    vals = vals.masked_fill(~real_x_x_mask.unsqueeze(-1), 0.)
            else:
                # flatten
                if real_x_x_mask is None:
                    flat_vals = vals.reshape(-1, vals.shape[-1])
                else:
                    flat_vals = vals[real_x_x_mask]
                # use graph norm instead of batched instance norm, as there might be paddings
                flat_vals = self.norms[i](flat_vals, batch_dict['vals'])
                # unflatten
                if real_x_x_mask is None:
                    new_vals = flat_vals.reshape(B, N, N, vals.shape[-1])
                else:
                    new_vals = torch.zeros_like(vals)
                    new_vals[real_x_x_mask] = flat_vals

                vals = new_vals

        if need_padding(batch_dict['cons']):
            batch_b, real_y_mask = to_dense_batch(torch.ones_like(batch_dict['cons']), batch_dict['cons'])
        else:
            real_y_mask = None
            batch_b = torch.ones_like(batch_dict['cons']).reshape(B, -1)

        # predict
        pred_X, pred_V, pred_y, pred_S = self.predictor(vals, real_x_x_mask, real_y_mask, C)
        return pred_X, pred_V, pred_y, pred_S, C, batch_b
