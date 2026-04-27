from dataclasses import dataclass
from enum import IntEnum
import heapq
from itertools import count
import time
from typing import Any, Callable
import numpy as np

from max_cut_pp import BabNode, count_fixed_variables, new_child_node, new_root_node
from max_cut_sp import Problem, extract_branch_quadratic


class BranchingStrategy(IntEnum):
    LEAST_FRACTIONAL = 0
    MOST_FRACTIONAL = 1


LEAST_FRACTIONAL = BranchingStrategy.LEAST_FRACTIONAL
MOST_FRACTIONAL = BranchingStrategy.MOST_FRACTIONAL

INTEGER_UB_LB_GAP = 1.0


@dataclass(slots=True)
class RelaxationResult:
    upper_bound: float
    fracsol: np.ndarray
    feasible_solution: np.ndarray | None = None
    feasible_value: float | None = None
    payload: Any = None


@dataclass(slots=True)
class BabSearchResult:
    best_value: float
    best_solution: np.ndarray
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


RelaxationSolver = Callable[[BabNode, Problem], RelaxationResult]
FeasibleSolutionBuilder = Callable[[BabNode, Problem, RelaxationResult], tuple[np.ndarray, float] | None]


def initialize_bab_solution(problem: Problem) -> np.ndarray:
    return np.zeros(problem.bab_pb_size, dtype=np.int8)


def evaluate_solution(problem: Problem, solution: np.ndarray) -> float:
    x = np.asarray(solution, dtype=np.float64)
    if x.ndim != 1 or x.shape[0] != problem.bab_pb_size:
        raise ValueError(f"solution must have shape {(problem.bab_pb_size,)}, got {x.shape}.")
    if not np.all(np.isin(x, [0, 1])):
        raise ValueError("solution must contain only 0/1 values.")

    branch_block = extract_branch_quadratic(problem)
    return float(x @ branch_block @ x)


def _normalize_full_fracsol(node: BabNode, fracsol: np.ndarray) -> np.ndarray:
    values = np.asarray(fracsol, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("fracsol must be a 1-D array.")

    num_vars = node.sol.shape[0]
    num_free = int(np.count_nonzero(~node.xfixed))
    if values.shape[0] == num_vars:
        full = values.copy()
    elif values.shape[0] == num_free:
        full = np.empty(num_vars, dtype=np.float64)
        full[node.xfixed] = node.sol[node.xfixed]
        full[~node.xfixed] = values
    else:
        raise ValueError(f"fracsol must have length {num_vars} or {num_free}, got {values.shape[0]}.")

    full[node.xfixed] = node.sol[node.xfixed]
    return full


def store_fractional_solution(node: BabNode, fracsol: np.ndarray) -> np.ndarray:
    full = _normalize_full_fracsol(node, fracsol)
    node.fracsol = full
    return full


def fractional_solution_from_pp_matrix(node: BabNode, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    num_free = int(np.count_nonzero(~node.xfixed))
    expected_shape = (num_free + 1, num_free + 1)
    if X.shape != expected_shape:
        raise ValueError(f"Expected PP matrix shape {expected_shape}, got {X.shape}.")

    free_values = 0.5 * (X[1:, 0] + 1.0)
    return store_fractional_solution(node, free_values)


def round_fractional_solution(
    node: BabNode,
    fracsol: np.ndarray | None = None,
    threshold: float = 0.5,
) -> np.ndarray:
    if fracsol is None:
        if node.fracsol is None:
            raise ValueError("node.fracsol is not available.")
        full = np.asarray(node.fracsol, dtype=np.float64)
    else:
        full = store_fractional_solution(node, fracsol)

    rounded = np.where(node.xfixed, node.sol, full >= threshold)
    return rounded.astype(np.int8, copy=False)


def is_integral_fractional_solution(
    node: BabNode,
    tol: float = 1e-8,
    fracsol: np.ndarray | None = None,
) -> bool:
    if fracsol is None:
        if node.fracsol is None:
            raise ValueError("node.fracsol is not available.")
        full = np.asarray(node.fracsol, dtype=np.float64)
    else:
        full = _normalize_full_fracsol(node, fracsol)

    free_values = full[~node.xfixed]
    return bool(np.all((free_values <= tol) | (free_values >= 1.0 - tol)))


def get_branching_variable(
    node: BabNode,
    branching_strategy: BranchingStrategy | int = MOST_FRACTIONAL,
) -> int:
    if node.fracsol is None:
        raise ValueError("Branching requires node.fracsol to be populated first.")

    strategy = BranchingStrategy(branching_strategy)
    fracsol = np.asarray(node.fracsol, dtype=np.float64)
    if fracsol.ndim != 1 or fracsol.shape != node.sol.shape:
        raise ValueError(f"node.fracsol must have shape {node.sol.shape}, got {fracsol.shape}.")

    best_index = -1
    if strategy == LEAST_FRACTIONAL:
        best_score = -np.inf
        for idx in range(node.sol.shape[0]):
            if node.xfixed[idx]:
                continue
            score = abs(0.5 - fracsol[idx])
            if score > best_score:
                best_index = idx
                best_score = score
    elif strategy == MOST_FRACTIONAL:
        best_score = np.inf
        for idx in range(node.sol.shape[0]):
            if node.xfixed[idx]:
                continue
            score = abs(0.5 - fracsol[idx])
            if score < best_score:
                best_index = idx
                best_score = score
    else:  # pragma: no cover
        raise ValueError(f"Unsupported branching strategy: {branching_strategy}")

    return best_index


def branch_node(node: BabNode, branch_idx: int) -> tuple[BabNode, BabNode]:
    if branch_idx < 0 or branch_idx >= node.sol.shape[0]:
        raise IndexError(f"branch_idx={branch_idx} is out of range for {node.sol.shape[0]} variables.")
    if node.xfixed[branch_idx]:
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
    Minimal single-process branch-and-bound driver.

    The only solver-specific part is `relaxation_solver`, which must evaluate the
    current node and return:
    - an upper bound for the node,
    - a fractional solution in either full-node form or free-variable form.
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
        initial_solution: np.ndarray | None = None,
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
            self.initial_solution = np.asarray(initial_solution, dtype=np.int8).copy()
            evaluate_solution(problem, self.initial_solution)

        self.best_solution = self.initial_solution.copy()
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
        self.best_solution = self.initial_solution.copy()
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

    def _update_incumbent(self, solution: np.ndarray, value: float | None = None) -> bool:
        if self.opt_lb is not None:
            return False
        candidate = np.asarray(solution, dtype=np.int8)
        if value is None:
            value = evaluate_solution(self.problem, candidate)
        else:
            value = float(value)

        if value > self.best_value:
            self.best_solution = candidate.copy()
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
                best_solution=self.best_solution.copy(),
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

        return BabSearchResult(
            best_value=self.best_value,
            best_solution=self.best_solution.copy(),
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
