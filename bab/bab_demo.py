import numpy as np

from generate_graph import generate_max_cut_sdp
from bounding import make_mosek_relaxation
from max_cut_sp import build_sp_from_adjacency
from max_cut_pp import new_root_node
from bab_functions import (MOST_FRACTIONAL, SimpleBabSolver, evaluate_solution,
                           get_branching_variable, store_fractional_solution)


np.set_printoptions(precision=3, suppress=True)


def fixed_assignments(xfixed: np.ndarray, sol: np.ndarray) -> dict[int, int]:
    return {int(i): int(sol[i]) for i in np.where(xfixed)[0]}


def exact_max_cut(problem):
    best_solution = None
    best_value = -np.inf
    for mask in range(1 << problem.bab_pb_size):
        solution = np.array([(mask >> bit) & 1 for bit in range(problem.bab_pb_size)], dtype=np.int8)
        value = evaluate_solution(problem, solution)
        if value > best_value:
            best_value = value
            best_solution = solution
    return best_solution, float(best_value)


def main() -> None:
    adjacency, _, _ = generate_max_cut_sdp(nnodes=20, density=0.3)
    # adjacency = np.array(
    #     [
    #         [0, 1, 1, 1, 0, 0],
    #         [1, 0, 1, 0, 1, 0],
    #         [1, 1, 0, 0, 0, 1],
    #         [1, 0, 0, 0, 1, 1],
    #         [0, 1, 0, 1, 0, 1],
    #         [0, 0, 1, 1, 1, 0],
    #     ],
    #     dtype=np.float64,
    # )
    problem = build_sp_from_adjacency(adjacency)

    relaxation = make_mosek_relaxation()
    how_to_solve_sdp_relaxation = "mosek"

    root = new_root_node(problem)
    root_result = relaxation(root, problem)
    root.upper_bound = float(root_result.upper_bound)
    store_fractional_solution(root, root_result.fracsol)
    root_branch_idx = get_branching_variable(root, MOST_FRACTIONAL)

    print(f"How to solve SDP relaxation: {how_to_solve_sdp_relaxation}")
    print("Root fixed assignments:", fixed_assignments(root.xfixed, root.sol))
    print("Root upper bound:", root.upper_bound)
    print("Root fractional solution:", root.fracsol)
    print("Root branching suggestion (MOST_FRACTIONAL):", root_branch_idx)
    print()

    solver = SimpleBabSolver(problem, relaxation, branching_strategy=MOST_FRACTIONAL)
    result = solver.solve()

    print("B&B status:", result.status)
    print("Nodes evaluated:", result.evaluated_nodes)
    print("Nodes branched:", result.branched_nodes)
    print("Nodes pruned:", result.pruned_nodes)
    print("Root bound:", result.root_bound)
    print("Active queue bound:", result.active_bound)
    print("Best B&B value:", result.best_value)
    print("Best B&B solution:", result.best_solution)
    print()

    # validate on the small problem 
    best_exact_solution, best_exact_value = exact_max_cut(problem)
    print("Exact optimum value:", best_exact_value)
    print("Exact optimum solution:", best_exact_solution)


if __name__ == "__main__":
    main()
