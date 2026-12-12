<h1 align="center">Solving Max-Cut to Global Optimality via Feasibility-Preserving Graph Neural Networks</h1>

<p align="center"><strong><a href="https://neurips.cc/virtual/2026/loc/atlanta/poster/154770">NeurIPS 2026 · Poster</a></strong></p>

<p align="center">Hao Chen · Chendi Qian · Christopher Morris · Andrea Lodi · Can Li</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.07113"><strong>arXiv:2605.07113</strong></a> ·
  <a href="https://arxiv.org/pdf/2605.07113">Paper PDF</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#training">Training</a> ·
  <a href="#branch-and-bound">Branch and bound</a> ·
  <a href="#citation">BibTeX</a>
</p>

**MC-MPNN** learns to bound Max-Cut subproblems inside an exact branch-and-bound solver. Its dual prediction gives an upper bound for pruning the search tree. Goemans–Williamson rounding turns its primal prediction into a feasible cut. The model learns both from graph instances without solved semidefinite programs (SDPs) as training labels.

[![MC-MPNN learns from contracted graphs in a branch-and-bound tree. Radial projection enforces dual feasibility, and factorization gives a feasible primal matrix.](docs/mc-mpnn-overview.png)](https://arxiv.org/html/2605.07113v1#S1.F1)

*Figure 1 from the [paper](https://arxiv.org/html/2605.07113v1#S1.F1).*

## Installation

From the repository root, create a Python 3.11 environment. These wheels target CUDA 12.6.

```bash
conda create -y -n gnnsdp python=3.11
conda activate gnnsdp

pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install torch_geometric
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.8.0+cu126.html
pip install wandb hydra-core loguru mosek
```

The data generator and branch-and-bound driver import the MOSEK Python package. Solving SDPs with MOSEK also requires a license. [MOSEK academic licenses](https://www.mosek.com/products/academic-licenses/)

<details>
<summary>Additional solvers</summary>

- **CVXPY with MOSEK** — install with `pip install "cvxpy[MOSEK]"`.
- **SCS** — install the CPU solver with `pip install scs`. For a GPU build, see the [installation guide](https://www.cvxgrp.org/scs/install/python.html#python-install) or the [Colab example](https://colab.research.google.com/drive/1POCgDNFg8fycHMI9T9N6V3iHFhXRthjn?usp=sharing).
- **BiqCrunch** — download the [second release](https://biqcrunch.lipn.univ-paris13.fr/BiqCrunch/download).

</details>

## Training

Replace `train.datapath=PATH` with the dataset root containing the `processed/` directory. See the [model configuration](config/ppgn.yaml) and [training defaults](config/default_exp.yaml).

### Primal SSL training

```bash
python run.py train.datapath=PATH gnn.target=primal
```

### Dual SSL training

```bash
python run.py train.datapath=PATH gnn.target=dual
```

To save a dual checkpoint for the next step, append `train.ckpt=true` to the dual training command.

### Primal head SSL training

After dual training, point `gnn.pretrained_dual_ckpt` to the saved `best_model0.pt` file.

```bash
python run.py train.datapath=PATH gnn.target=primal+dual+pretrain gnn.pretrained_dual_ckpt=PATH
```

### Train on-the-fly

The [data generator](bab/generate_data.py) refreshes the training split each epoch. Set `train.datapath` to the generated dataset root, with validation and test splits already in place. To use the `./SDP` output location from the examples below, append `--out-dir=./SDP` to `TRAIN_GENERATE_CMD`.

```bash
TRAIN_GENERATE_CMD="python bab/generate_data.py --problem max_cut_sdp --nnodes 100 --density 50 --bb-data-type contract --num-instances 20 --num-branches 97 --num-decisions 20 --samples-per-batch 5000 --train-only --skip_solve_basic --overwrite"

python run.py train.datapath=PATH train.on_the_fly_train=true "train.train_generate_cmd='$TRAIN_GENERATE_CMD'"
```

### B&B dataset generation

Generate the validation and test splits with separate seeds. Each command overwrites its selected split.

```bash
python bab/generate_data.py --problem max_cut_sdp --nnodes 100 --density 50 \
  --bb-data-type contract --num-instances 20 --num-branches 97 --num-decisions 5 \
  --samples-per-batch 5000 --overwrite --valid_only --seed 8888 --out-dir=./SDP

python bab/generate_data.py --problem max_cut_sdp --nnodes 100 --density 50 \
  --bb-data-type contract --num-instances 20 --num-branches 97 --num-decisions 5 \
  --samples-per-batch 5000 --overwrite --test_only --seed 9999 --out-dir=./SDP
```

## Branch and bound

Download Max-Cut instances from the [Biq Mac Library](https://biqmac.aau.at/biqmaclib.html) or [BiqBin benchmarks](https://biqbin.eu/Home/BenchmarkInstances). Point `INSTANCES` to a folder of instance files. For neural and hybrid runs, set `CHECKPOINT` to a training run directory containing `config.yaml` and a dual-capable `best_model0.pt`.

```bash
INSTANCES=/path/to/instances
CHECKPOINT=/path/to/training/run

# Neural bounds on CUDA, evaluating up to 32 nodes per batch
python bab/test.py --instance-dir "$INSTANCES" --num-instances 10 \
  --choice gnn --checkpoint-dir "$CHECKPOINT" --topk 32 --out-dir bab_outputs/neural

# Screen nodes with the GNN before calling MOSEK
python bab/test.py --instance-dir "$INSTANCES" --num-instances 10 \
  --choice gnn_augmented_mosek --checkpoint-dir "$CHECKPOINT" --out-dir bab_outputs/hybrid

# MOSEK baseline
python bab/test.py --instance-dir "$INSTANCES" --num-instances 10 \
  --choice mosek --out-dir bab_outputs/mosek
```

## Citation

```bibtex
@misc{chen2026maxcut,
  title         = {Solving {Max-Cut} to Global Optimality via Feasibility-Preserving Graph Neural Networks},
  author        = {Hao Chen and Chendi Qian and Christopher Morris and Andrea Lodi and Can Li},
  year          = {2026},
  eprint        = {2605.07113},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2605.07113}
}
```

## License

The code in this repository is licensed under the [MIT License](LICENSE).