from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import heapq
from itertools import count
import time
from typing import Any, Callable

import torch

from .max_cut_pp import BabNode, count_fixed_variables, new_child_node, new_root_node
from .max_cut_sp import Problem, extract_branch_quadratic


class BranchingStrategy(IntEnum):
    LEAST_FRACTIONAL = 0
    MOST_FRACTIONAL = 1


LEAST_FRACTIONAL = BranchingStrategy.LEAST_FRACTIONAL
MOST_FRACTIONAL = BranchingStrategy.MOST_FRACTIONAL

INTEGER_UB_LB_GAP = 1.0
TOPK: int = 8


@dataclass(slots=True)
class RelaxationResult:
    upper_bound: float
    fracsol: torch.Tensor
    feasible_solution: torch.Tensor | None = None
    feasible_value: float | None = None
    payload: Any = None


@dataclass(slots=True)
class BabSearchResult:
    best_value: float
    best_solution: torch.Tensor
    root_bound: float | None
    active_bound: float | None
    evaluated_nodes: int
    branched_nodes: int
    leaf_nodes_visited: int
    pruned_nodes: int
    gnn_pruned_nodes: int
    mosek_pruned_nodes: int
    accumulated_node_time_sec: float
    status: str


class BabPriorityQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[float, int, BabNode]] = []
        self._counter = count()

    def __len__(self) -> int:
        return len(self._heap)

    def push(self, node: BabNode) -> None:
        if node.upper_bound is None:
            raise ValueError("Cannot queue a node without an upper bound.")
        heapq.heappush(self._heap, (-float(node.upper_bound), next(self._counter), node))

    def pop(self) -> BabNode:
        return heapq.heappop(self._heap)[2]

    def peek_upper_bound(self) -> float | None:
        if not self._heap:
            return None
        return -self._heap[0][0]

    def pop_many(self, k: int) -> list[BabNode]:
        return [self.pop() for _ in range(min(k, len(self._heap)))]


RelaxationSolver = Callable[[BabNode, Problem], RelaxationResult]
FeasibleSolutionBuilder = Callable[[BabNode, Problem, RelaxationResult], tuple[torch.Tensor, float] | None]


def _to_int8_tensor(solution: torch.Tensor | list | tuple, *, device: torch.device) -> torch.Tensor:
    if isinstance(solution, torch.Tensor):
        return solution.to(dtype=torch.int8, device=device)
    return torch.as_tensor(solution, dtype=torch.int8, device=device)


def initialize_bab_solution(problem: Problem) -> torch.Tensor:
    return torch.zeros(problem.bab_pb_size, dtype=torch.int8, device=problem.L.device)


def evaluate_solution(problem: Problem, solution: torch.Tensor | list | tuple) -> float:
    x = _to_int8_tensor(solution, device=problem.L.device).to(dtype=torch.float64)
    if x.ndim != 1 or int(x.shape[0]) != problem.bab_pb_size:
        raise ValueError(f"solution must have shape {(problem.bab_pb_size,)}, got {tuple(x.shape)}.")
    if not bool(torch.all((x == 0.0) | (x == 1.0)).item()):
        raise ValueError("solution must contain only 0/1 values.")

    branch_block = extract_branch_quadratic(problem)
    return float((x @ branch_block @ x).item())


def _normalize_full_fracsol(node: BabNode, fracsol: torch.Tensor | list | tuple) -> torch.Tensor:
    values = torch.as_tensor(fracsol, dtype=torch.float64, device=node.sol.device)
    if values.ndim != 1:
        raise ValueError("fracsol must be a 1-D tensor.")

    num_vars = int(node.sol.shape[0])
    num_free = int((~node.xfixed).sum().item())
    if int(values.shape[0]) == num_vars:
        full = values.clone()
    elif int(values.shape[0]) == num_free:
        full = torch.empty(num_vars, dtype=torch.float64, device=node.sol.device)
        full[node.xfixed] = node.sol[node.xfixed].to(dtype=torch.float64)
        full[~node.xfixed] = values
    else:
        raise ValueError(f"fracsol must have length {num_vars} or {num_free}, got {int(values.shape[0])}.")

    full[node.xfixed] = node.sol[node.xfixed].to(dtype=torch.float64)
    return full


def store_fractional_solution(node: BabNode, fracsol: torch.Tensor | list | tuple) -> torch.Tensor:
    full = _normalize_full_fracsol(node, fracsol)
    node.fracsol = full
    return full


def fractional_solution_from_pp_matrix(node: BabNode, X: torch.Tensor) -> torch.Tensor:
    X_t = torch.as_tensor(X, dtype=torch.float64, device=node.sol.device)
    num_free = int((~node.xfixed).sum().item())
    expected_shape = (num_free + 1, num_free + 1)
    if tuple(X_t.shape) != expected_shape:
        raise ValueError(f"Expected PP matrix shape {expected_shape}, got {tuple(X_t.shape)}.")

    free_values = 0.5 * (X_t[1:, 0] + 1.0)
    return store_fractional_solution(node, free_values)


def round_fractional_solution(
    node: BabNode,
    fracsol: torch.Tensor | list | tuple | None = None,
    threshold: float = 0.5,
) -> torch.Tensor:
    if fracsol is None:
        if node.fracsol is None:
            raise ValueError("node.fracsol is not available.")
        full = node.fracsol
    else:
        full = store_fractional_solution(node, fracsol)

    rounded = torch.where(node.xfixed, node.sol, (full >= threshold).to(torch.int8))
    return rounded.to(dtype=torch.int8)


def is_integral_fractional_solution(
    node: BabNode,
    tol: float = 1e-8,
    fracsol: torch.Tensor | list | tuple | None = None,
) -> bool:
    if fracsol is None:
        if node.fracsol is None:
            raise ValueError("node.fracsol is not available.")
        full = node.fracsol
    else:
        full = _normalize_full_fracsol(node, fracsol)

    free_values = full[~node.xfixed]
    return bool(torch.all((free_values <= tol) | (free_values >= 1.0 - tol)).item())


def get_branching_variable(
    node: BabNode,
    branching_strategy: BranchingStrategy | int = MOST_FRACTIONAL,
) -> int:
    if node.fracsol is None:
        raise ValueError("Branching requires node.fracsol to be populated first.")

    strategy = BranchingStrategy(branching_strategy)
    fracsol = node.fracsol
    if fracsol.ndim != 1 or fracsol.shape != node.sol.shape:
        raise ValueError(f"node.fracsol must have shape {tuple(node.sol.shape)}, got {tuple(fracsol.shape)}.")

    free_mask = ~node.xfixed
    if not bool(torch.any(free_mask).item()):
        return -1

    # Vectorized on-device scoring avoids per-variable host syncs.
    scores = torch.abs(fracsol - 0.5)
    if strategy == LEAST_FRACTIONAL:
        masked_scores = scores.masked_fill(~free_mask, -float("inf"))
        best_index = int(torch.argmax(masked_scores).item())
    elif strategy == MOST_FRACTIONAL:
        masked_scores = scores.masked_fill(~free_mask, float("inf"))
        best_index = int(torch.argmin(masked_scores).item())
    else:  # pragma: no cover
        raise ValueError(f"Unsupported branching strategy: {branching_strategy}")

    return best_index


def branch_node(node: BabNode, branch_idx: int) -> tuple[BabNode, BabNode]:
    if branch_idx < 0 or branch_idx >= int(node.sol.shape[0]):
        raise IndexError(f"branch_idx={branch_idx} is out of range for {int(node.sol.shape[0])} variables.")
    if bool(node.xfixed[branch_idx].item()):
        raise ValueError(f"x[{branch_idx}] is already fixed in this node.")

    children = []
    for value in (0, 1):
        child = new_child_node(node)
        child.xfixed[branch_idx] = True
        child.sol[branch_idx] = value
        child.fracsol = None
        child.upper_bound = None
        children.append(child)
    return children[0], children[1]


class SimpleBabSolver:
    """
    Torch-native branch-and-bound driver for method='gnn'.
    """

    def __init__(
        self,
        problem: Problem,
        relaxation_solver: RelaxationSolver,
        branching_strategy: BranchingStrategy | int = MOST_FRACTIONAL,
        integral_tol: float = 1e-8,
        max_nodes: int | None = None,
        time_limit_sec: float | None = None,
        feasible_solution_builder: FeasibleSolutionBuilder | None = None,
        initial_solution: torch.Tensor | list | tuple | None = None,
        opt_lb: float | None = None,
    ) -> None:
        self.problem = problem
        self.relaxation_solver = relaxation_solver
        self.branching_strategy = BranchingStrategy(branching_strategy)
        self.integral_tol = float(integral_tol)
        self.max_nodes = max_nodes
        self.time_limit_sec = None if time_limit_sec is None else float(time_limit_sec)
        self.feasible_solution_builder = feasible_solution_builder
        self.opt_lb = None if opt_lb is None else float(opt_lb)

        if initial_solution is None:
            self.initial_solution = initialize_bab_solution(problem)
        else:
            self.initial_solution = _to_int8_tensor(initial_solution, device=problem.L.device).clone()
            evaluate_solution(problem, self.initial_solution)

        self.best_solution = self.initial_solution.clone()
        self.best_value = evaluate_solution(problem, self.best_solution)
        if self.opt_lb is not None:
            self.best_value = self.opt_lb
        self.evaluated_nodes = 0
        self.branched_nodes = 0
        self.leaf_nodes_visited = 0
        self.pruned_nodes = 0
        self.gnn_pruned_nodes = 0
        self.mosek_pruned_nodes = 0
        self.accumulated_node_time_sec = 0.0

    def _reset(self) -> None:
        self.best_solution = self.initial_solution.clone()
        self.best_value = evaluate_solution(self.problem, self.best_solution)
        if self.opt_lb is not None:
            self.best_value = self.opt_lb
        self.evaluated_nodes = 0
        self.branched_nodes = 0
        self.leaf_nodes_visited = 0
        self.pruned_nodes = 0
        self.gnn_pruned_nodes = 0
        self.mosek_pruned_nodes = 0
        self.accumulated_node_time_sec = 0.0

    def _update_incumbent(self, solution: torch.Tensor | list | tuple, value: float | None = None) -> bool:
        if self.opt_lb is not None:
            return False
        candidate = _to_int8_tensor(solution, device=self.problem.L.device)
        if value is None:
            value = evaluate_solution(self.problem, candidate)
        else:
            value = float(value)

        if value > self.best_value:
            self.best_solution = candidate.clone()
            self.best_value = value
            return True
        return False

    def _record_relaxation(self, node: BabNode, result: RelaxationResult) -> None:
        node.upper_bound = float(result.upper_bound)
        store_fractional_solution(node, result.fracsol)
        self.evaluated_nodes += 1
        if isinstance(result.payload, dict) and bool(result.payload.get("gnn_pruned_without_mosek", False)):
            self.gnn_pruned_nodes += 1
        if isinstance(result.payload, dict) and bool(result.payload.get("mosek_pruned_with_screening", False)):
            self.mosek_pruned_nodes += 1

        if result.feasible_solution is not None:
            self._update_incumbent(result.feasible_solution, result.feasible_value)
            return

        if self.feasible_solution_builder is not None:
            candidate = self.feasible_solution_builder(node, self.problem, result)
            if candidate is not None:
                sol, value = candidate
                self._update_incumbent(sol, value)
                return

        if is_integral_fractional_solution(node, tol=self.integral_tol):
            self._update_incumbent(round_fractional_solution(node))

    def _evaluate_node(self, node: BabNode) -> None:
        set_lower_bound = getattr(self.relaxation_solver, "_set_current_lower_bound", None)
        if set_lower_bound is not None:
            set_lower_bound(self.best_value)
        tic = time.perf_counter()
        result = self.relaxation_solver(node, self.problem)
        self.accumulated_node_time_sec += time.perf_counter() - tic
        self._record_relaxation(node, result)

    def _evaluate_nodes(self, nodes: list[BabNode]) -> None:
        batch_eval = getattr(self.relaxation_solver, "_evaluate_batch", None)
        if TOPK <= 1 or len(nodes) <= 1 or batch_eval is None:
            for node in nodes:
                self._evaluate_node(node)
            return

        set_lower_bound = getattr(self.relaxation_solver, "_set_current_lower_bound", None)
        if set_lower_bound is not None:
            set_lower_bound(self.best_value)
        tic = time.perf_counter()
        results = batch_eval(nodes, self.problem)
        self.accumulated_node_time_sec += time.perf_counter() - tic
        for node, result in zip(nodes, results):
            self._record_relaxation(node, result)

    def _time_limit_reached(self) -> bool:
        return self.time_limit_sec is not None and self.accumulated_node_time_sec > self.time_limit_sec

    def _should_prune(self, node: BabNode) -> bool:
        if node.upper_bound is None:
            raise ValueError("node.upper_bound is not available.")
        return bool(node.upper_bound < self.best_value + INTEGER_UB_LB_GAP)

    def solve(self, root: BabNode | None = None) -> BabSearchResult:
        self._reset()
        queue = BabPriorityQueue()
        status = "optimal"

        root_node = new_root_node(self.problem) if root is None else root
        self._evaluate_node(root_node)
        root_bound = root_node.upper_bound
        if self._time_limit_reached():
            status = "time_limit"
            return BabSearchResult(
                best_value=self.best_value,
                best_solution=self.best_solution.clone(),
                root_bound=root_bound,
                active_bound=queue.peek_upper_bound(),
                evaluated_nodes=self.evaluated_nodes,
                branched_nodes=self.branched_nodes,
                leaf_nodes_visited=self.leaf_nodes_visited,
                pruned_nodes=self.pruned_nodes,
                gnn_pruned_nodes=self.gnn_pruned_nodes,
                mosek_pruned_nodes=self.mosek_pruned_nodes,
                accumulated_node_time_sec=self.accumulated_node_time_sec,
                status=status,
            )

        if not self._should_prune(root_node) and not is_integral_fractional_solution(root_node, tol=self.integral_tol):
            queue.push(root_node)
        else:
            self.pruned_nodes += 1

        while len(queue):
            active_bound = queue.peek_upper_bound()
            if active_bound is not None and active_bound < self.best_value + INTEGER_UB_LB_GAP:
                break

            if TOPK <= 1:
                node = queue.pop()
                if self._should_prune(node):
                    self.pruned_nodes += 1
                    continue

                branch_idx = get_branching_variable(node, self.branching_strategy)
                if branch_idx < 0:
                    self._update_incumbent(node.sol)
                    self.pruned_nodes += 1
                    continue

                self.branched_nodes += 1
                for child in branch_node(node, branch_idx):
                    if count_fixed_variables(child) == self.problem.bab_pb_size:
                        self.leaf_nodes_visited += 1
                        self._update_incumbent(child.sol)
                        self.pruned_nodes += 1
                        continue

                    if self.max_nodes is not None and self.evaluated_nodes >= self.max_nodes:
                        status = "node_limit"
                        break

                    self._evaluate_node(child)
                    if self._time_limit_reached():
                        status = "time_limit"
                        break
                    if self._should_prune(child) or is_integral_fractional_solution(child, tol=self.integral_tol):
                        self.pruned_nodes += 1
                    else:
                        queue.push(child)

                if status != "optimal":
                    break
                continue

            expandable_nodes: list[tuple[BabNode, int]] = []
            while len(expandable_nodes) < TOPK and len(queue):
                active_bound = queue.peek_upper_bound()
                if active_bound is not None and active_bound < self.best_value + INTEGER_UB_LB_GAP:
                    break

                node = queue.pop()
                if self._should_prune(node):
                    self.pruned_nodes += 1
                    continue

                branch_idx = get_branching_variable(node, self.branching_strategy)
                if branch_idx < 0:
                    self._update_incumbent(node.sol)
                    self.pruned_nodes += 1
                    continue

                self.branched_nodes += 1
                expandable_nodes.append((node, branch_idx))

            if not expandable_nodes:
                continue

            child_batch: list[BabNode] = []
            node_limit_hit = False
            for node, branch_idx in expandable_nodes:
                for child in branch_node(node, branch_idx):
                    if count_fixed_variables(child) == self.problem.bab_pb_size:
                        self.leaf_nodes_visited += 1
                        self._update_incumbent(child.sol)
                        self.pruned_nodes += 1
                        continue

                    if self.max_nodes is not None and self.evaluated_nodes + len(child_batch) >= self.max_nodes:
                        node_limit_hit = True
                        break

                    child_batch.append(child)

                if node_limit_hit:
                    break

            if child_batch:
                self._evaluate_nodes(child_batch)
                if self._time_limit_reached():
                    status = "time_limit"
                    break
                for child in child_batch:
                    if self._should_prune(child) or is_integral_fractional_solution(child, tol=self.integral_tol):
                        self.pruned_nodes += 1
                    else:
                        queue.push(child)

            if node_limit_hit:
                status = "node_limit"
                break

        return BabSearchResult(
            best_value=self.best_value,
            best_solution=self.best_solution.clone(),
            root_bound=root_bound,
            active_bound=queue.peek_upper_bound(),
            evaluated_nodes=self.evaluated_nodes,
            branched_nodes=self.branched_nodes,
            leaf_nodes_visited=self.leaf_nodes_visited,
            pruned_nodes=self.pruned_nodes,
            gnn_pruned_nodes=self.gnn_pruned_nodes,
            mosek_pruned_nodes=self.mosek_pruned_nodes,
            accumulated_node_time_sec=self.accumulated_node_time_sec,
            status=status,
        )
