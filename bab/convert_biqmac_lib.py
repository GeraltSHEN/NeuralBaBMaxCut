from pathlib import Path
from typing import Union

import numpy as np


def mac_to_bab_adjacency(mac_file: Union[str, Path]) -> np.ndarray:
    lines = Path(mac_file).read_text().strip().splitlines()
    n, _ = map(int, lines[0].split())
    adj = np.zeros((n, n), dtype=np.float64)
    for line in lines[1:]:
        i, j, w = line.split()
        i = int(i) - 1
        j = int(j) - 1
        w = float(w)
        adj[i, j] += w
        adj[j, i] += w
    return adj


def mac_to_biqcrunch_bc(mac_file: Union[str, Path]) -> str:
    adj = mac_to_bab_adjacency(mac_file)
    lap = np.diag(adj.sum(axis=1)) - adj
    n = lap.shape[0] - 1

    out = [
        "1 = max problem",
        "0 = number of constraints",
        "1 = number of blocks",
        str(n + 1),
    ]
    for i in range(n):
        for j in range(i, n):
            v = lap[i, j]
            if v != 0.0:
                out.append(f"0 1 {i + 1} {j + 1} {v:.6f}")
    return "\n".join(out) + "\n"
