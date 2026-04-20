import copy
import os
import subprocess

import hydra
import numpy as np
import torch
import wandb
from hydra.utils import get_original_cwd
from omegaconf import DictConfig
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.collate_func import collate_fn_lp_base
from data.dataset import LPDataset
from models import get_model
from trainer import SSLDualTrainer, SSLPrimalTrainer, SSLPrimalDualTrainer, SSLPrimalDualPretrainTrainer
from utils.experiment import save_run_config, setup_wandb, count_parameters

torch.set_float32_matmul_precision('high')


def refresh_train_split(args: DictConfig, refresh_step: int):
    if not args.train.train_generate_cmd:
        raise ValueError("train.train_generate_cmd must be set when train.on_the_fly_train=True")
    seed = int(args.train.train_seed_base) + int(refresh_step)
    cmd = f"{args.train.train_generate_cmd} --seed {seed}"
    subprocess.run(cmd, shell=True, check=True, cwd=get_original_cwd())


def build_train_loader(args: DictConfig):
    train_set = LPDataset(args.train.datapath, 'train', transform=None)
    if args.train.debug:
        train_set = train_set[:20]
    return DataLoader(train_set,
                      batch_size=args.train.batchsize,
                      shuffle=True,
                      collate_fn=collate_fn_lp_base,
                      pin_memory=True)


def resolve_ckpt_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(get_original_cwd(), path)


@hydra.main(version_base=None, config_path='./config', config_name="ppgn")
def main(args: DictConfig):
    log_folder_name = save_run_config(args)
    setup_wandb(args)

    valid_set = LPDataset(args.train.datapath, 'valid', transform=None)
    test_set = LPDataset(args.train.datapath, 'test', transform=None)

    if args.train.debug:
        valid_set = valid_set[:20]
        test_set = test_set[:20]

    train_loader = None
    if not args.train.on_the_fly_train:
        train_loader = build_train_loader(args)
    val_loader = DataLoader(valid_set,
                            batch_size=args.train.batchsize * 2,
                            shuffle=False,
                            collate_fn=collate_fn_lp_base,
                            pin_memory=True)
    test_loader = DataLoader(test_set,
                             batch_size=1,
                             shuffle=False,
                             collate_fn=collate_fn_lp_base,
                             pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    best_val_objs = []
    test_objs = []
    test_objgaps = []

    for run in range(args.train.runs):
        model = get_model(args.gnn).to(device)

        if args.gnn.target == 'primal+dual+pretrain':
            if not args.gnn.pretrained_dual_ckpt:
                raise ValueError("gnn.pretrained_dual_ckpt must be set for target=primal+dual+pretrain.")
            dual_ckpt = torch.load(resolve_ckpt_path(args.gnn.pretrained_dual_ckpt),
                                   map_location=device,
                                   weights_only=False)
            model.load_pretrained_dual_state_dict(dual_ckpt)
            model.freeze_all_but_primal_head()

        if args.train.resume_from:
            ckpt = torch.load(resolve_ckpt_path(args.train.resume_from),
                              map_location=device,
                              weights_only=False)
            model.load_state_dict(ckpt)

        best_model = copy.deepcopy(model.state_dict())

        optimizer = optim.Adam((p for p in model.parameters() if p.requires_grad),
                               lr=args.train.lr,
                               weight_decay=args.train.weight_decay)
        scheduler_mode = 'max'
        if args.gnn.target == 'primal' or args.gnn.target == 'primal+dual+pretrain':
            scheduler_mode = 'min'
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                         mode=scheduler_mode,
                                                         factor=0.5,
                                                         patience=int(args.train.patience * 0.6),
                                                         min_lr=1.e-5)
        if args.gnn.target == 'dual':
            trainer = SSLDualTrainer()
        elif args.gnn.target == 'primal':
            trainer = SSLPrimalTrainer()
        elif args.gnn.target == 'primal+dual':
            trainer = SSLPrimalDualTrainer()
        elif args.gnn.target == 'primal+dual+pretrain':
            trainer = SSLPrimalDualPretrainTrainer()
        else:
            raise ValueError

        pbar = tqdm(range(args.train.epoch))
        for epoch in pbar:
            if args.train.on_the_fly_train:
                refresh_step = run * args.train.epoch + epoch
                refresh_train_split(args, refresh_step)
                train_loader = build_train_loader(args)

            train_loss = trainer.train(train_loader, model, optimizer, device).item()
            val_obj, val_obj_gap, max_val_obj_gap = trainer.eval(val_loader, model, device)
            val_obj = val_obj.item()
            val_obj_gap = val_obj_gap.item()
            max_val_obj_gap = max_val_obj_gap.item()

            if scheduler is not None:
                scheduler.step(val_obj)

            # we must evaluate on obj value, because for SSL we have no access to obj gap, it's just for screening
            trainer.step(val_obj)
            if trainer.patience == 0:
                # best model updated
                best_model = copy.deepcopy(model.state_dict())
                if args.train.ckpt:
                    torch.save(model.state_dict(), os.path.join(log_folder_name, f'best_model{run}.pt'))

            if trainer.patience > args.train.patience:
                break

            stats_dict = {'train_loss': train_loss,
                          'val_obj': val_obj,
                          'val_obj_gap': val_obj_gap,
                          'max_val_obj_gap': max_val_obj_gap,
                          'lr': scheduler.optimizer.param_groups[0]["lr"]}

            pbar.set_postfix(stats_dict)
            wandb.log(stats_dict)

        model.load_state_dict(best_model)
        test_obj, test_obj_gap, _ = trainer.eval(test_loader, model, device)

        best_val_objs.append(trainer.best_obj)
        test_objs.append(test_obj.item())
        test_objgaps.append(test_obj_gap.item())

    wandb.log({
        'num_params': count_parameters(model),
        'best_val_obj': np.mean(best_val_objs),
        'test_obj_mean': np.mean(test_objs),
        'test_obj_std': np.std(test_objs),

        'test_obj_gap_mean': np.mean(test_objgaps),
        'test_obj_gap_std': np.std(test_objgaps),
    })


if __name__ == '__main__':
    main()
