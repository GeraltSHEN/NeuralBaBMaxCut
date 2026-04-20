import copy
import os
import subprocess
from datetime import timedelta

import hydra
import numpy as np
import torch
import torch.distributed as dist
import wandb
from hydra.utils import get_original_cwd
from loguru import logger
from omegaconf import DictConfig
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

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


def build_distributed_train_loader(args: DictConfig, train_set, world_size: int, rank: int):
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set,
                              batch_size=args.train.batchsize // world_size,
                              collate_fn=collate_fn_lp_base,
                              pin_memory=True,
                              sampler=train_sampler)
    return train_loader, train_sampler


def resolve_ckpt_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(get_original_cwd(), path)


@hydra.main(version_base=None, config_path='./config', config_name="ppgn")
def main(args: DictConfig):
    world_size = int(os.environ['WORLD_SIZE'])  # Total number of processes
    rank = int(os.environ['RANK'])  # Rank of the current process
    local_rank = int(os.environ["LOCAL_RANK"])
    assert world_size > 1, "This running file for multi gpu usage only!!!!"

    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(minutes=30),
        device_id=torch.device(f"cuda:{local_rank}"),
    )

    valid_set = LPDataset(args.train.datapath, 'valid', transform=None)
    test_set = LPDataset(args.train.datapath, 'test', transform=None)

    if args.train.debug:
        valid_set = valid_set[:20]
        test_set = test_set[:20]

    train_loader = None
    train_sampler = None
    if not args.train.on_the_fly_train:
        train_set = LPDataset(args.train.datapath, 'train', transform=None)
        if args.train.debug:
            train_set = train_set[:20]
        train_loader, train_sampler = build_distributed_train_loader(args, train_set, world_size, rank)

    val_sampler = DistributedSampler(valid_set, num_replicas=world_size, rank=rank)
    test_sampler = DistributedSampler(test_set, num_replicas=world_size, rank=rank)

    val_loader = DataLoader(valid_set,
                            batch_size=args.train.batchsize * 2 // world_size,
                            collate_fn=collate_fn_lp_base,
                            pin_memory=True,
                            sampler=val_sampler)
    test_loader = DataLoader(test_set,
                             batch_size=1,
                             collate_fn=collate_fn_lp_base,
                             pin_memory=True,
                             sampler=test_sampler)
    if rank == 0:
        log_folder_name = save_run_config(args)
        setup_wandb(args)
        best_val_objs = []
        test_objs = []
        test_objgaps = []

    for run in range(args.train.runs):
        torch.cuda.empty_cache()
        dist.barrier(device_ids=[local_rank])

        model = get_model(args.gnn).to(local_rank)
        
        if args.gnn.target == 'primal+dual+pretrain':
            if not args.gnn.pretrained_dual_ckpt:
                raise ValueError("gnn.pretrained_dual_ckpt must be set for target=primal+dual+pretrain.")
            dual_ckpt = torch.load(resolve_ckpt_path(args.gnn.pretrained_dual_ckpt),
                                   map_location=f'cuda:{local_rank}',
                                   weights_only=False)
            model.load_pretrained_dual_state_dict(dual_ckpt)
            model.freeze_all_but_primal_head()

        if args.train.resume_from:
            ckpt = torch.load(resolve_ckpt_path(args.train.resume_from),
                              map_location=f'cuda:{local_rank}',
                              weights_only=False)
            model.load_state_dict(ckpt)

        model = DistributedDataParallel(model, device_ids=[local_rank])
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

        for epoch in range(args.train.epoch):
            if args.train.on_the_fly_train:
                refresh_step = run * args.train.epoch + epoch
                if rank == 0:
                    refresh_train_split(args, refresh_step)
                dist.barrier(device_ids=[local_rank])
                train_set = LPDataset(args.train.datapath, 'train', transform=None)
                if args.train.debug:
                    train_set = train_set[:20]
                train_loader, train_sampler = build_distributed_train_loader(args, train_set, world_size, rank)

            train_sampler.set_epoch(epoch)
            train_loss = trainer.train(train_loader, model, optimizer, local_rank)
            val_obj, val_obj_gap, max_val_obj_gap = trainer.eval(val_loader, model, local_rank)

            dist.all_reduce(train_loss, op=dist.ReduceOp.AVG)
            dist.all_reduce(val_obj, op=dist.ReduceOp.AVG)
            dist.all_reduce(val_obj_gap, op=dist.ReduceOp.AVG)
            dist.all_reduce(max_val_obj_gap, op=dist.ReduceOp.MAX)

            val_obj = val_obj.item()
            val_obj_gap = val_obj_gap.item()
            max_val_obj_gap = max_val_obj_gap.item()
            if scheduler is not None:
                scheduler.step(val_obj)

            trainer.step(val_obj)
            if trainer.patience == 0:
                # best model updated
                best_model = copy.deepcopy(model.state_dict())
                if args.train.ckpt and rank == 0:
                    torch.save(model.module.state_dict(), os.path.join(log_folder_name, f'best_model{run}.pt'))

            if trainer.patience > args.train.patience:
                break

            if rank == 0:
                stats_dict = {'train_loss': train_loss,
                              'val_obj': val_obj,
                              'val_obj_gap': val_obj_gap,
                              'max_val_obj_gap': max_val_obj_gap,
                              'lr': scheduler.optimizer.param_groups[0]["lr"]}
                wandb.log(stats_dict)
                logger.info(', '.join([k + f':{v:.5f}' for k, v in stats_dict.items()]))

        dist.barrier(device_ids=[local_rank])
        model.load_state_dict(best_model)
        test_obj, test_obj_gap, _ = trainer.eval(test_loader, model, local_rank)

        dist.all_reduce(test_obj, op=dist.ReduceOp.AVG)
        dist.all_reduce(test_obj_gap, op=dist.ReduceOp.AVG)
        dist.barrier(device_ids=[local_rank])
        test_obj_gap = test_obj_gap.item()
        test_obj = test_obj.item()

        if rank == 0:
            best_val_objs.append(trainer.best_obj)
            test_objgaps.append(test_obj_gap)
            test_objs.append(test_obj)

    if rank == 0:
        wandb.log({
            'num_params': count_parameters(model),
            'best_val_obj_gap': np.mean(best_val_objs),
            'test_gap_mean': np.mean(test_objs),
            'test_gap_std': np.std(test_objs),
            'test_obj_gap_mean': np.mean(test_objgaps),
            'test_obj_gap_std': np.std(test_objgaps),
        })

    dist.barrier(device_ids=[local_rank])
    # at the very end
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
