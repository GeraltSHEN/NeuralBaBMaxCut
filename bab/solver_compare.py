import os
from test import load_instances_from_folder
import argparse
from mosek_solve import solve_max_cut_sdp_mosek
from scs_solve import solve_maxcut_sdp_scs
from pathlib import Path
import sys
import csv
import time
import numpy as np
# 3. Now it is safe to boot up the Julia runtime
from juliacall import Main as jl

try:
    jl.seval('using JuMP, SDPLR, LinearAlgebra')
except:
    jl.seval('''
        import Pkg
        Pkg.add("JuMP")
        Pkg.add("SDPLR")
    ''')
    jl.seval('using JuMP, SDPLR, LinearAlgebra')



PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def call_julia(C):
    # Pass the NumPy array pointer to Julia
    jl.C_julia = C
    jl.n = int(C.shape[0])  # Force standard Python int just to be safe

    jl.seval('''
        # CRITICAL FIX: Copy the wrapped Python array into a native Julia matrix.
        # This breaks the shared memory link so the solver can't crash Python.
        C_native = convert(Matrix{Float64}, C_julia)

        # Initialize the JuMP model with the SDPLR solver
        model = Model(SDPLR.Optimizer)
        set_silent(model)  # Optional: keeps the console clean for your loop

        # Define a symmetric PSD matrix variable X of size n x n
        @variable(model, X[1:n, 1:n], PSD)

        # Constraints: diagonals equal 1
        @constraint(model, [i=1:n], X[i,i] == 1.0)

        # Define the objective using the NATIVE Julia matrix
        @objective(model, Min, tr(C_native * X))

        # Solve it!
        optimize!(model)

        # Extract the solution matrix
        X_opt_julia = value.(X)
    ''')

    # Convert back to Python
    X_opt_py = np.array(jl.X_opt_julia)
    obj = (C * X_opt_py).sum()
    vio = np.abs(np.diagonal(X_opt_py) - 1.).mean()
    return X_opt_py, obj, vio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instance-dir",
        type=str,
        required=True,
        help="Folder of instance files. If set, random graph generation is skipped.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    adjacency_instances, instance_names = load_instances_from_folder(args.instance_dir, 10)

    mosek_time = []
    scs_time = []
    sdplr_time = []

    # warm up
    adj = adjacency_instances[0]
    _ = solve_max_cut_sdp_mosek(adj.shape[0], adj, )
    _ = solve_maxcut_sdp_scs(adj)
    _ = call_julia(adj)

    for adj in adjacency_instances:
        adj = adj.copy().astype(np.float64)

        t1 = time.time()
        _ = solve_max_cut_sdp_mosek(adj.shape[0], adj,)
        mosek_time.append(time.time() - t1)

        t2 = time.time()
        _ = solve_maxcut_sdp_scs(adj)
        scs_time.append(time.time() - t2)

        t3 = time.time()
        _ = call_julia(adj)
        sdplr_time.append(time.time() - t3)

    # Calculate means
    mean_mosek = np.mean(mosek_time)
    mean_scs = np.mean(scs_time)
    mean_sdplr = np.mean(sdplr_time)

    # Keep the console print for immediate feedback
    print(f'Instance: {args.instance_dir}, '
          f'Mosek: {mean_mosek}, '
          f'SCS: {mean_scs}, '
          f'SDPLR: {mean_sdplr}')

    # --- CSV Writing Logic ---
    csv_file = 'solver_results.csv'  # Name of your output file

    # Check if file exists before opening it
    file_exists = os.path.isfile(csv_file)

    # Open in 'a' (append) mode. newline='' prevents blank rows in Windows.
    with open(csv_file, mode='a', newline='') as f:
        # Define the column names
        fieldnames = ['Instance_Directory', 'Mosek_Mean_Time', 'SCS_Mean_Time', 'SDPLR_Mean_Time']
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        # If the file didn't exist, write the header first
        if not file_exists:
            writer.writeheader()

        # Append the new row of data
        writer.writerow({
            'Instance_Directory': args.instance_dir.split('/')[-1],
            'Mosek_Mean_Time': mean_mosek,
            'SCS_Mean_Time': mean_scs,
            'SDPLR_Mean_Time': mean_sdplr
        })

    os._exit(0)


if __name__ == '__main__':
    main()
