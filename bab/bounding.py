from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from bab_functions import RelaxationResult, fractional_solution_from_pp_matrix
from heuristic import HeuristicResult, run_heuristic
from max_cut_pp import BabNode, evaluate_node, reconstruct_graph_laplacian_from_pp
from max_cut_sp import Problem
from mosek_solve import solve_max_cut_sdp_mosek


@dataclass(slots=True)
class RelaxedSdpSolution:
    X: np.ndarray
    objective_value: float
    payload: Any = None


@dataclass(slots=True)
class BoundResult:
    pp: Problem
    X: np.ndarray
    fixed_value: float
    relaxed_value: float
    upper_bound: float
    fracsol: np.ndarray
    heuristic_result: HeuristicResult | None
    payload: Any = None

    def to_relaxation_result(self) -> RelaxationResult:
        feasible_solution = None if self.heuristic_result is None else self.heuristic_result.solution
        feasible_value = None if self.heuristic_result is None else self.heuristic_result.value
        return RelaxationResult(
            upper_bound=self.upper_bound,
            fracsol=self.fracsol,
            feasible_solution=feasible_solution,
            feasible_value=feasible_value,
            payload=self.payload,
        )


BasicSdpSolver = Callable[[Problem], RelaxedSdpSolution]


def convert_laplacian_to_adjacency(laplacian: np.ndarray) -> np.ndarray:
    laplacian = np.asarray(laplacian, dtype=np.float64)
    degrees = laplacian.diagonal()
    return (np.diag(degrees) - laplacian).astype(np.float64, copy=False)


def solve_basic_sdp_mosek(pp: Problem) -> RelaxedSdpSolution:
    laplacian_pp = reconstruct_graph_laplacian_from_pp(pp)
    adjacency_pp = convert_laplacian_to_adjacency(laplacian_pp)
    X_opt, S_opt, y_opt, u_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek(
        pp.n,
        adjacency_pp,
        problem="primal",
    )
    relaxed_value = float(0.25 * np.trace(laplacian_pp @ X_opt))
    return RelaxedSdpSolution(
        X=X_opt,
        objective_value=relaxed_value,
        payload={
            "laplacian_pp": laplacian_pp,
            "adjacency_pp": adjacency_pp,
            "S_opt": S_opt,
            "y_opt": y_opt,
            "u_opt": u_opt,
            "pobj_val": pobj_val,
            "dobj_val": dobj_val,
            "sol_status": sol_status,
        },
    )


def evaluate_basic_sdp_bound(
    node: BabNode,
    problem: Problem,
    sdp_solver: BasicSdpSolver = solve_basic_sdp_mosek,
    *,
    use_heuristic: bool = True,
    heuristic_runner: Callable[..., HeuristicResult] = run_heuristic,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> BoundResult:
    """
    1. build the reduced subproblem `PP`,
    2. solve the basic SDP relaxation,
    3. extract the fractional solution back into `node.fracsol`,
    4. optionally run the GW heuristic + 1-opt once,
    5. return the bound and heuristic candidate.
    """
    pp, fixed_value = evaluate_node(node, problem)
    relaxed = sdp_solver(pp)
    fracsol = fractional_solution_from_pp_matrix(node, relaxed.X)

    heuristic_result = None
    if use_heuristic:
        heuristic_result = heuristic_runner(
            problem,
            pp,
            node,
            X=relaxed.X,
            xbest=heuristic_xbest,
            rng=heuristic_rng,
            improvement_tol=heuristic_improvement_tol,
        )

    upper_bound = float(relaxed.objective_value + fixed_value)
    payload = {
        "pp": pp,
        "X_opt": relaxed.X,
        "fixed_value": float(fixed_value),
        "relaxed_value": float(relaxed.objective_value),
        "solver_payload": relaxed.payload,
        "heuristic_lifted_spins": None if heuristic_result is None else heuristic_result.lifted_spins,
    }
    return BoundResult(
        pp=pp,
        X=relaxed.X,
        fixed_value=float(fixed_value),
        relaxed_value=float(relaxed.objective_value),
        upper_bound=upper_bound,
        fracsol=fracsol,
        heuristic_result=heuristic_result,
        payload=payload,
    )


def make_relaxation_callback(
    sdp_solver: BasicSdpSolver = solve_basic_sdp_mosek,
    *,
    use_heuristic: bool = True,
    heuristic_runner: Callable[..., HeuristicResult] = run_heuristic,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    def relaxation(node: BabNode, problem: Problem) -> RelaxationResult:
        bound = evaluate_basic_sdp_bound(
            node,
            problem,
            sdp_solver=sdp_solver,
            use_heuristic=use_heuristic,
            heuristic_runner=heuristic_runner,
            heuristic_xbest=heuristic_xbest,
            heuristic_rng=heuristic_rng,
            heuristic_improvement_tol=heuristic_improvement_tol,
        )
        return bound.to_relaxation_result()

    return relaxation


def make_mosek_relaxation(
    *,
    use_heuristic: bool = True,
    heuristic_xbest: np.ndarray | None = None,
    heuristic_rng: np.random.Generator | int | None = None,
    heuristic_improvement_tol: float = 1e-3,
) -> Callable[[BabNode, Problem], RelaxationResult]:
    return make_relaxation_callback(
        solve_basic_sdp_mosek,
        use_heuristic=use_heuristic,
        heuristic_xbest=heuristic_xbest,
        heuristic_rng=heuristic_rng,
        heuristic_improvement_tol=heuristic_improvement_tol,
    )
