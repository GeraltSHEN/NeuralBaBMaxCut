import os

from loguru import logger
import hydra
import numpy as np
import torch
import wandb
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from data.collate_func import collate_fn_lp_base
from data.dataset import LPDataset
from models import get_model
from utils.experiment import setup_wandb

torch.set_float32_matmul_precision('high')


@hydra.main(version_base=None, config_path='./config', config_name="ppgn")
def main(args: DictConfig):
    setup_wandb(args)

    test_set = LPDataset(args.train.datapath, 'test', transform=None)[:100]

    test_loader = DataLoader(test_set,
                             batch_size=1,
                             shuffle=False,
                             collate_fn=collate_fn_lp_base,
                             pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    test_obj_gaps = []
    nnodes = []
    max_values = []
    gt_objs = []
    gt_abs = []

    model_dicts = os.listdir(args.train.modelpath)
    model_dicts = [m for m in model_dicts if m.startswith('best') and m.endswith('.pt')]

    for run, model_dict in enumerate(model_dicts):
        model = get_model(args.gnn).to(device)
        state_dict = torch.load(os.path.join(args.train.modelpath, model_dict), map_location=device, weights_only=False)
        model.load_state_dict(state_dict)


        for i, data in enumerate(test_loader):
            data = data.to(device)

            pred_X, pred_V, pred_y, pred_S, C, b = model(data)
            obj_pred = (pred_y * b).sum(1)

            obj_gt = data.obj_solution
            obj_gap = (obj_pred - obj_gt).abs() / obj_gt.abs()

            test_obj_gaps.append(obj_gap.item())
            nnodes.append(data.b.shape[0])
            max_values.append(data[('obj', 'to', 'vals')].edge_attr.max().item())
            gt_objs.append(data.obj_solution[0].item())
            gt_abs.append((obj_pred - obj_gt).abs().item())


    stats = {
        'test_obj_gap_mean': np.mean(test_obj_gaps),
        'test_obj_gap_std': np.std(test_obj_gaps),
    }

    import matplotlib.pyplot as plt
    plt.scatter(nnodes, gt_abs)
    plt.xlabel('num nodes')
    plt.ylabel('abs gap')
    plt.show()

    plt.scatter(nnodes, test_obj_gaps)
    plt.xlabel('num nodes')
    plt.ylabel('rel gap')
    plt.show()

    logger.info(', '.join([k + f':{v:.5f}' for k, v in stats.items()]))
    wandb.log(stats)


if __name__ == '__main__':
    main()
