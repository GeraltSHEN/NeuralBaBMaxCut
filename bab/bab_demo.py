import numpy as np

from generate_graph import convert_adj_to_laplacian, generate_max_cut_regular_sdp, convert_laplacian_to_adj
from max_cut_sp import build_sp_from_adjacency
from max_cut_pp import BabNode, new_root_node, new_child_node, evaluate_node, reduce_quadratic_form, reconstruct_graph_laplacian_from_pp, build_x_bounds, reconstruct_graph_laplacian_from_pp
from mosek_solve import solve_max_cut_sdp_mosek, solve_max_cut_sdp_mosek_pp

np.set_printoptions(precision=3, suppress=True)

# adj, _, _ = generate_max_cut_regular_sdp(nnodes=6, deg=3)
adj = np.array([
    [0, 1, 1, 1, 0, 0],
    [1, 0, 1, 0, 1, 0],
    [1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1, 1],
    [0, 1, 0, 1, 0, 1],
    [0, 0, 1, 1, 1, 0]
], dtype=int) # opt sol: x0=1, x1=1, x2=0, x3=0, x4=1, x5=0, cut val = 5
adj = np.asarray(adj, dtype=np.float64)
n, L = convert_adj_to_laplacian(adj)
X_opt, S_opt, y_opt, u_obj, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek(n, adj)
print(f"Original SDP obj (without fixing last element): {pobj_val}")

sp = build_sp_from_adjacency(adj)

print("Original adjacency:")
print(adj)
print()
print("Root lifted matrix SP->L:")
print(sp.L)
print()
print("Adjacency reconstructed back from SP (sanity check, should be different than original adj because sp.L is reduced-and-lifted L):")
print(convert_laplacian_to_adj(sp.L)[1])


def fixed_assignments(node: BabNode) -> dict[int, int]:
    return {int(i): int(node.sol[i]) for i in np.where(node.xfixed)[0]}


def solve_sp_with_node_bounds(node: BabNode, sp) -> float:
    lb, ub, fixing_rows, fixing_cols, fixing_vals, fixing_b = build_x_bounds(node, sp.n)
    _, C_reduced = convert_laplacian_to_adj(sp.L)
    X_opt, S_opt, y_opt, u_obj, v_opt, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek_pp(
        sp.n,
        C_reduced,
        fixing_rows=fixing_rows,
        fixing_cols=fixing_cols,
        fixing_vals=fixing_vals,
        fixing_b=fixing_b,
        problem="primal",
    )
    return float(0.25 * np.linalg.trace(sp.L @ X_opt))


def solve_bab_node(node: BabNode, sp, label: str):
    reduced = reduce_quadratic_form(node, sp)
    pp, fixed_value = evaluate_node(node, sp)

    _, C_reduced = convert_laplacian_to_adj(reconstruct_graph_laplacian_from_pp(pp))

    X_opt, S_opt, y_opt, u_obj, pobj_val, dobj_val, sol_status = solve_max_cut_sdp_mosek(
        pp.n,
        C_reduced, 
        problem="primal",
    )

    free_indices = np.where(~node.xfixed)[0]
    fracsol = np.full(sp.bab_pb_size, np.nan, dtype=np.float64)
    if free_indices.size:
        fracsol[free_indices] = 0.5 * (X_opt[:-1, -1] + 1.0)
    if np.any(node.xfixed):
        fracsol[node.xfixed] = node.sol[node.xfixed]

    most_fractional_idx = None
    most_fractional_val = None
    if free_indices.size:
        local_scores = np.abs(fracsol[free_indices] - 0.5)
        best_local = int(np.argmin(local_scores))
        most_fractional_idx = int(free_indices[best_local])
        most_fractional_val = float(fracsol[most_fractional_idx])

    result = {
        "label": label,
        "node": node,
        "pp": pp,
        "reduced": reduced,
        "fixed_value": float(fixed_value),
        "relaxed_value": float(0.25 * np.linalg.trace(reconstruct_graph_laplacian_from_pp(pp) @ X_opt)),
        "upper_bound": float(0.25 * np.linalg.trace(reconstruct_graph_laplacian_from_pp(pp) @ X_opt) + fixed_value),
        "X_opt": X_opt,
        "fracsol": fracsol,
        "most_fractional_idx": most_fractional_idx,
        "most_fractional_val": most_fractional_val,
    }

    print(f"=== {label} ===")
    print("fixed assignments:", fixed_assignments(node))
    print("subproblem size pp.n:", pp.n)
    print("fixed contribution:", result["fixed_value"])
    print("relaxed value on PP:", result["relaxed_value"])
    print("total upper bound:", result["upper_bound"])
    print("fractional solution (branch variables):", result["fracsol"])
    if most_fractional_idx is None:
        print("next branch suggestion: all branch variables are fixed")
    else:
        print(
            "next branch suggestion (most fractional):",
            f"x[{most_fractional_idx}] ~= {most_fractional_val:.4f}",
        )
    print()

    return result




root = new_root_node(sp)
root_result = solve_bab_node(root, sp, label="root")

# Branch on x0
branch_idx = 0

child_zero = new_child_node(root)
child_zero.xfixed[branch_idx] = True
child_zero.sol[branch_idx] = 0

child_one = new_child_node(root)
child_one.xfixed[branch_idx] = True
child_one.sol[branch_idx] = 1

child_zero_result = solve_bab_node(child_zero, sp, label=f"x[{branch_idx}] = 0")
child_one_result = solve_bab_node(child_one, sp, label=f"x[{branch_idx}] = 1")

children = [child_zero_result, child_one_result]
children_sorted = sorted(children, key=lambda item: item["upper_bound"], reverse=True)

for item in children_sorted:
    print(f"{item['label']}: upper bound = {item['upper_bound']:.6f}")
    print(f"{item['label']}: fixed value = {item['fixed_value']:.6f}")
    print(f"{item['label']}: relaxed value = {item['relaxed_value']:.6f}")

pobj_val = solve_sp_with_node_bounds(child_zero, sp)
print(f"Child node with x[{branch_idx}] = 0, primal SDP obj: {pobj_val}")
pobj_val = solve_sp_with_node_bounds(child_one, sp)
print(f"Child node with x[{branch_idx}] = 1, primal SDP obj: {pobj_val}")


# Branch on x in the child where x0=1
branch_idx = 2

grandchild_zero = new_child_node(child_one)
grandchild_zero.xfixed[branch_idx] = True
grandchild_zero.sol[branch_idx] = 0

grandchild_one = new_child_node(child_one)
grandchild_one.xfixed[branch_idx] = True
grandchild_one.sol[branch_idx] = 1

grandchild_zero_result = solve_bab_node(grandchild_zero, sp, label=f"x[0] = 1, x[{branch_idx}] = 0")
grandchild_one_result = solve_bab_node(grandchild_one, sp, label=f"x[0] = 1, x[{branch_idx}] = 1")

grandchildren = [grandchild_zero_result, grandchild_one_result]
grandchildren_sorted = sorted(grandchildren, key=lambda item: item["upper_bound"], reverse=True)

for item in grandchildren_sorted:
    print(f"{item['label']}: upper bound = {item['upper_bound']:.6f}")
    print(f"{item['label']}: fixed value = {item['fixed_value']:.6f}")
    print(f"{item['label']}: relaxed value = {item['relaxed_value']:.6f}")

pobj_val = solve_sp_with_node_bounds(grandchild_zero, sp)
print(f"Child node with x[0] = 1, x[{branch_idx}] = 0, primal SDP obj: {pobj_val}")
pobj_val = solve_sp_with_node_bounds(grandchild_one, sp)
print(f"Child node with x[0] = 1, x[{branch_idx}] = 1, primal SDP obj: {pobj_val}")


# Branch on x4 in the child where x0=1, x2=0
branch_idx = 4

grandgrandchild_zero = new_child_node(grandchild_zero)
grandgrandchild_zero.xfixed[branch_idx] = True
grandgrandchild_zero.sol[branch_idx] = 0

grandgrandchild_one = new_child_node(grandchild_zero)
grandgrandchild_one.xfixed[branch_idx] = True
grandgrandchild_one.sol[branch_idx] = 1

grandgrandchild_zero_result = solve_bab_node(grandgrandchild_zero, sp, label=f"x[0] = 1, x[2] = 0, x[{branch_idx}] = 0")
grandgrandchild_one_result = solve_bab_node(grandgrandchild_one, sp, label=f"x[0] = 1, x[2] = 0, x[{branch_idx}] = 1")

grandgrandchildren = [grandgrandchild_zero_result, grandgrandchild_one_result]
grandgrandchildren_sorted = sorted(grandgrandchildren, key=lambda item: item["upper_bound"], reverse=True)

for item in grandgrandchildren_sorted:
    print(f"{item['label']}: upper bound = {item['upper_bound']:.6f}")
    print(f"{item['label']}: fixed value = {item['fixed_value']:.6f}")
    print(f"{item['label']}: relaxed value = {item['relaxed_value']:.6f}")


pobj_val = solve_sp_with_node_bounds(grandgrandchild_zero, sp)
print(f"Child node with x[0] = 1, x[2] = 0, x[{branch_idx}] = 0, primal SDP obj: {pobj_val}")
pobj_val = solve_sp_with_node_bounds(grandgrandchild_one, sp)
print(f"Child node with x[0] = 1, x[2] = 0, x[{branch_idx}] = 1, primal SDP obj: {pobj_val}")
