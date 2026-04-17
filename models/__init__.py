from .hetero_higher_order import HigherOrder


def get_model(args):
    model = HigherOrder(sparse=args.sparse,
                        target=args.target,
                        hid_dim=args.hidden,
                        out_dim=args.out_dim,
                        num_encode_layers=args.num_encode_layers,
                        num_conv_layers=args.num_conv_layers,
                        num_pred_layers=args.num_pred_layers,
                        block_mlp_layers=args.block_mlp_layers,
                        layernorm=args.layernorm,
                        norm=args.norm,
                        act=args.act)
    return model
