import numpy as np
import networkx as nx
from torch_geometric.utils import to_dense_adj
from torch_geometric.utils.convert import from_networkx


rng = np.random.RandomState(1)


def erdos_renyi_generator(rng, n_min=100, n_max=100, p_min=0.15, p_max=0.15):
    n = rng.randint(n_min, n_max + 1)
    p = rng.uniform(p_min, p_max)
    G = nx.erdos_renyi_graph(n, p, rng)
    return from_networkx(G)


def regular_generator(rng, n_min=100, n_max=100, d_min=3, d_max=3):
    n = rng.randint(n_min, n_max + 1)
    d = rng.randint(d_min, d_max + 1)
    G = nx.random_regular_graph(d, n, rng)
    return from_networkx(G)


def generate_mccormick(n_lift: int):
    """
    Assuming n has been lifted: n = nnnodes + 1
    return A and b for (n+1)*(n+1) lifted formulation
    with the lifted/reference slot stored at matrix index 0.

    For branch variables i, j in {0, ..., n - 1}:
    X_{i+1,j+1} >= - X_{0,i+1} - X_{0,j+1} - 1 
    X_{i+1,j+1} >=   X_{0,i+1} + X_{0,j+1} - 1 
    X_{i+1,j+1} <=   X_{0,i+1} - X_{0,j+1} + 1
    X_{i+1,j+1} <= - X_{0,i+1} + X_{0,j+1} + 1

    =>
    - X_{i+1,j+1} - X_{0,i+1} - X_{0,j+1} <=  1
    - X_{i+1,j+1} + X_{0,i+1} + X_{0,j+1} <=  1
      X_{i+1,j+1} - X_{0,i+1} + X_{0,j+1} <=  1 
      X_{i+1,j+1} + X_{0,i+1} - X_{0,j+1} <=  1
    """
    n = n_lift - 1
    dim = n_lift

    ii, jj = np.triu_indices(n, k=1)          # all pairs i<j among 0..n-1
    lifted_ii = ii + 1
    lifted_jj = jj + 1
    m = ii.size                               # number of pairs
    b = np.ones((4 * m,), dtype=np.float32)

    r = np.arange(m)
    s0 = 0 * m + r
    s1 = 1 * m + r
    s2 = 2 * m + r
    s3 = 3 * m + r

    c_ij = lifted_ii * dim + lifted_jj
    c_ni = lifted_ii
    c_nj = lifted_jj

    rows = np.concatenate([
        s0, s0, s0,
        s1, s1, s1,
        s2, s2, s2,
        s3, s3, s3
    ])
    cols = np.concatenate([
        c_ij, c_ni, c_nj,
        c_ij, c_ni, c_nj,
        c_ij, c_ni, c_nj,
        c_ij, c_ni, c_nj
    ])
    vals = np.concatenate([
        -np.ones(m), -np.ones(m), -np.ones(m),
        -np.ones(m),  np.ones(m),  np.ones(m),
         np.ones(m), -np.ones(m),  np.ones(m),
         np.ones(m),  np.ones(m), -np.ones(m),
    ]).astype(np.float32, copy=False)

    return b, rows, cols, vals


def _assign_uniform_weights_to_existing_edges(adj: np.ndarray, choices: np.ndarray):
    weighted_adj = np.zeros_like(adj, dtype=np.float32)
    upper_rows, upper_cols = np.triu_indices(adj.shape[0], k=1)
    edge_mask = adj[upper_rows, upper_cols] != 0
    num_edges = int(edge_mask.sum())
    if num_edges == 0:
        return weighted_adj

    sampled_weights = rng.choice(choices, size=num_edges).astype(np.float32, copy=False)
    rows = upper_rows[edge_mask]
    cols = upper_cols[edge_mask]
    weighted_adj[rows, cols] = sampled_weights
    weighted_adj[cols, rows] = sampled_weights
    return weighted_adj


def generate_max_cut_sdp(nnodes, density):
    data = erdos_renyi_generator(rng, nnodes, nnodes, density, density)
    N = nnodes
    edge_index = data.edge_index
    adj = to_dense_adj(edge_index, max_num_nodes=N)[0].numpy()
    adj = _assign_uniform_weights_to_existing_edges(adj, np.array([1.0], dtype=np.float32))

    A = np.zeros((N, N, N), dtype=np.float32)
    idx = np.arange(N)
    A[idx, idx, idx] = 1.0
    b = np.ones(N, dtype=np.float32)
    return adj, A, b


def generate_max_cut_sdp_pm1(nnodes, density):
    data = erdos_renyi_generator(rng, nnodes, nnodes, density, density)
    N = nnodes
    edge_index = data.edge_index
    adj = to_dense_adj(edge_index, max_num_nodes=N)[0].numpy()
    adj = _assign_uniform_weights_to_existing_edges(adj, np.array([-1.0, 1.0], dtype=np.float32))

    A = np.zeros((N, N, N), dtype=np.float32)
    idx = np.arange(N)
    A[idx, idx, idx] = 1.0
    b = np.ones(N, dtype=np.float32)
    return adj, A, b


def generate_max_cut_sdp_pw(nnodes, density):
    data = erdos_renyi_generator(rng, nnodes, nnodes, density, density)
    N = nnodes
    edge_index = data.edge_index
    adj = to_dense_adj(edge_index, max_num_nodes=N)[0].numpy()
    adj = _assign_uniform_weights_to_existing_edges(adj, np.arange(1.0, 11.0, dtype=np.float32))

    A = np.zeros((N, N, N), dtype=np.float32)
    idx = np.arange(N)
    A[idx, idx, idx] = 1.0
    b = np.ones(N, dtype=np.float32)
    return adj, A, b


def generate_max_cut_sdp_w(nnodes, density):
    data = erdos_renyi_generator(rng, nnodes, nnodes, density, density)
    N = nnodes
    edge_index = data.edge_index
    adj = to_dense_adj(edge_index, max_num_nodes=N)[0].numpy()
    adj = _assign_uniform_weights_to_existing_edges(
        adj,
        np.concatenate([np.arange(-10.0, 0.0, dtype=np.float32), np.arange(1.0, 11.0, dtype=np.float32)]),
    )

    A = np.zeros((N, N, N), dtype=np.float32)
    idx = np.arange(N)
    A[idx, idx, idx] = 1.0
    b = np.ones(N, dtype=np.float32)
    return adj, A, b


def generate_max_cut_regular_sdp(nnodes, deg):
    data = regular_generator(rng, nnodes, nnodes, deg, deg)
    N = nnodes
    edge_index = data.edge_index
    adj = to_dense_adj(edge_index, max_num_nodes=N)[0].numpy()

    A = np.zeros((N, N, N), dtype=np.float32)
    idx = np.arange(N)
    A[idx, idx, idx] = 1.0
    b = np.ones(N, dtype=np.float32)
    return adj.astype(np.float32, copy=False), A, b


def convert_adj_to_laplacian(C: np.ndarray):
    """
    L = D - C
    return n, L
    where n is the number of nodes and L is the Laplacian matrix.
    """
    C = np.asarray(C, dtype=np.float64)
    adjacency = 0.5 * (C + C.T)
    degrees = adjacency.sum(axis=1)
    laplacian = np.diag(degrees) - adjacency
    return C.shape[0], laplacian.astype(np.float64, copy=False)


def convert_laplacian_to_adj(L: np.ndarray):
    """
    C = D - L
    return n, C
    where n is the number of nodes and C is the adjacency matrix.
    """
    L = np.asarray(L, dtype=np.float64)
    degrees = L.diagonal()
    adjacency = np.diag(degrees) - L
    return L.shape[0], adjacency.astype(np.float64, copy=False)


def lift_matrix(C: np.ndarray):
    """
    create lifted matrix 
        0   0
    C:=
        0   C
    """
    n = C.shape[0]
    C_lift = np.zeros((n + 1, n + 1))
    C_lift[1:, 1:] = C
    return C_lift
