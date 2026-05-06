# MPNN for MaxCut SDPs

## Environment setup

```angular2html
conda create -y -n gnnsdp python=3.11
conda activate gnnsdp

pip3 install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install torch_geometric
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.8.0+cu126.html

pip install wandb hydra-core loguru
```

### (Optional) Solvers

For CVXPY with MOSEK solver, `pip install "cvxpy[MOSEK]"`. Note that you may need a license for the MOSEK solver.

For SCS solver with CPU usage only, `pip install scs`. For GPU acceleration, see the official documentation [SCS install](https://www.cvxgrp.org/scs/install/python.html#python-install), and a building example on [Colab](https://colab.research.google.com/drive/1POCgDNFg8fycHMI9T9N6V3iHFhXRthjn?usp=sharing).

For Mosek solver, `pip install mosek`. Apply for a academic license [Mosek install](https://www.mosek.com/products/academic-licenses/).

For BiqCrunch solver second release, download from [BiqCrunch install](https://biqcrunch.lipn.univ-paris13.fr/BiqCrunch/download). 

### B&B Test Instances
Download from [Biq Mac Library](https://biqmac.aau.at/biqmaclib.html)
Download from [Biq Bin Library](https://biqbin.eu/Home/BenchmarkInstances)

## Experiments

### Primal SSL training

Run `python run.py train.datapath=PATH gnn.target=primal`

### Dual SSL training

Run `python run.py train.datapath=PATH gnn.target=dual`

### Primal head SSL training (after Dual SSL training completed)

Run `python run.py train.datapath=PATH gnn.target=primal+dual+pretrain gnn.pretrained_dual_ckpt=PATH`

### Train on-the-fly
`TRAIN_GENERATE_CMD="python bab/generate_data.py --problem max_cut_sdp --nnodes 100 --density 50 --bb-data-type contract --num-instances 20 --num-branches 97 --num-decisions 20 --samples-per-batch 5000 --train-only --skip_solve_basic --overwrite"`

Run `python run.py train.datapath=PATH train.on_the_fly_train=true train.train_generate_cmd=$TRAIN_GENERATE_CMD" `

### B&B dataset generation

`python bab/generate_data.py --problem max_cut_sdp --nnodes 100 --density 50 --bb-data-type contract --num-instances 20 --num-branches 97 --num-decisions 5 --samples-per-batch 5000 --overwrite --valid_only --seed 8888 --out-dir=./SDP`

`python bab/generate_data.py --problem max_cut_sdp --nnodes 100 --density 50 --bb-data-type contract --num-instances 20 --num-branches 97 --num-decisions 5 --samples-per-batch 5000 --overwrite --test_only --seed 9999 --out-dir=./SDP`

### Run B&B Neural

`python bab/test.py --problem max_cut_sdp --instance-dir mac_all/... --num-instances 10 --out-dir bab_outputs/... --checkpoint-dir logs/... --choice gnn --topk 32`

### Run B&B Hybrid

`python bab/test.py --problem max_cut_sdp --instance-dir mac_all/... --num-instances 10 --out-dir bab_outputs/... --checkpoint-dir logs/... --choice gnn_augmented_mosek`

### Run B&B Vanilla

`python bab/test.py --problem max_cut_sdp --instance-dir mac_all/... --num-instances 10 --out-dir bab_outputs/...  --choice mosek`