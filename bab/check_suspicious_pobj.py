from __future__ import annotations

import math
import random
from pathlib import Path

import torch
from torch_geometric.data import Batch


DATASET_PATHS = [
    # Path("bab/datasets/contract/no_mccormick/max_cut_sdp_100_50_nb80"),
    # Path("bab/datasets/contract/no_mccormick/max_cut_sdp_100_50_nb98"),
    Path("bab/datasets/contract/no_mccormick/max_cut_sdp_100_50_nb97"),
]
VERY_LARGE_ABS_POBJ = 1e6
RANDOM_PRINT_PROB = 1e-3
RNG = random.Random(0)


def infer_graph_size(graph) -> int | None:
    vals = getattr(graph, "vals", None)
    if vals is not None and hasattr(vals, "num_nodes"):
        n_sq = int(vals.num_nodes)
        n = math.isqrt(n_sq)
        if n * n == n_sq:
            return n

    b = getattr(graph, "b", None)
    if b is not None:
        return int(b.shape[0])

    return None


def classify_pobj(pobj: float) -> str | None:
    if math.isnan(pobj):
        return "nan"
    if math.isinf(pobj):
        return "inf"
    if pobj == 0.0:
        return "zero"
    if abs(pobj) > VERY_LARGE_ABS_POBJ:
        return f"|pobj|>{VERY_LARGE_ABS_POBJ:g}"
    return None


def scan_dataset(dataset_path: Path):
    processed_dir = dataset_path / "processed"
    batch_files = sorted(
        processed_dir.glob("batch*.pt"),
        key=lambda path: int(path.stem.removeprefix("batch")),
    )

    print(f"\n[dataset] {dataset_path}")
    if not batch_files:
        print("  no batch files found")
        return

    suspicious_count = 0
    for batch_file in batch_files:
        batch = torch.load(batch_file, weights_only=False)
        for graph_idx, graph in enumerate(Batch.to_data_list(batch)):
            obj_solution = getattr(graph, "obj_solution", None)
            if obj_solution is None or obj_solution.numel() == 0:
                continue

            pobj = float(obj_solution.reshape(-1)[0].item())
            reason = classify_pobj(pobj)
            if reason is None:
                if RNG.random() < RANDOM_PRINT_PROB:
                    graph_size = infer_graph_size(graph)
                    print(
                        f"  sampled pobj: pobj={pobj} "
                        f"graph_size={graph_size} file={batch_file.name} graph_idx={graph_idx}"
                    )
                continue

            suspicious_count += 1
            graph_size = infer_graph_size(graph)
            print(
                f"  suspicious pobj: reason={reason} pobj={pobj} "
                f"graph_size={graph_size} file={batch_file.name} graph_idx={graph_idx}"
            )

    if suspicious_count == 0:
        print("  no suspicious pobj found")


def main():
    for dataset_path in DATASET_PATHS:
        scan_dataset(dataset_path)


if __name__ == "__main__":
    main()
