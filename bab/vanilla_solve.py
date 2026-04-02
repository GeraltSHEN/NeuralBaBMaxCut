from pathlib import Path
from typing import Union

from bab_functions import MOST_FRACTIONAL, SimpleBabSolver
from bounding import make_relaxation_callback
from convert_biqmac_lib import mac_to_bab_adjacency
from max_cut_sp import build_sp_from_adjacency


def solve_mac_file(mac_file: Union[str, Path], time_limit_sec: float = 0.0):
    adjacency = mac_to_bab_adjacency(mac_file)
    problem = build_sp_from_adjacency(adjacency)
    relaxation = make_relaxation_callback(sdp_solver="mosek")
    solver = SimpleBabSolver(
        problem,
        relaxation,
        branching_strategy=MOST_FRACTIONAL,
        time_limit_sec=(None if time_limit_sec <= 0 else float(time_limit_sec)),
    )
    return solver.solve()
