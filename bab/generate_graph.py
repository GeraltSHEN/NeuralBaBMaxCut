import networkx as nx
import numpy as np
from torch_geometric.utils.convert import from_networkx
from torch_geometric.utils import to_dense_adj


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


def generate_mccormick(n_lift):
    """
    Assuming n has been lifted: n = nnnodes + 1
    return A and b for (n+1)*(n+1) lifted formulation
    X_{i,j} >= - X_{n+1,i} - X_{n+1,j} - 1 
    X_{i,j} >=   X_{n+1,i} + X_{n+1,j} - 1 
    X_{i,j} <=   X_{n+1,i} - X_{n+1,j} + 1
    X_{i,j} <= - X_{n+1,i} + X_{n+1,j} + 1

    =>
    - X_{i,j} - X_{n+1,i} - X_{n+1,j} <=  1
    - X_{i,j} + X_{n+1,i} + X_{n+1,j} <=  1
      X_{i,j} - X_{n+1,i} + X_{n+1,j} <=  1 
      X_{i,j} + X_{n+1,i} - X_{n+1,j} <=  1

    """
    n = n_lift - 1
    dim = n_lift
    A = []
    b = []
    for i in range(n):
        for j in range(i + 1, n):
            const_one = np.zeros((dim, dim))
            const_one[i, j] = -1
            const_one[n, i] = -1
            const_one[n, j] = -1
            const_two = np.zeros((dim, dim))
            const_two[i, j] = -1
            const_two[n, i] = 1
            const_two[n, j] = 1
            const_three = np.zeros((dim, dim))
            const_three[i, j] = 1
            const_three[n, i] = -1
            const_three[n, j] = 1
            const_four = np.zeros((dim, dim))
            const_four[i, j] = 1
            const_four[n, i] = 1
            const_four[n, j] = -1

            A.extend([const_one, const_two, const_three, const_four])
            b.extend([1, 1, 1, 1])
    return np.stack(A, axis=0).astype(np.float32), np.array(b, dtype=np.float32)


def generate_max_cut_sdp(nnodes, density):
    data = erdos_renyi_generator(rng, nnodes, nnodes, density, density)
    N = nnodes
    edge_index = data.edge_index
    E = edge_index.shape[1]
    adj = to_dense_adj(edge_index, max_num_nodes=N)[0].numpy()

    A = []
    b = []
    # diagonals being 1
    for i in range(N):
        const = np.zeros((N, N))
        const[i, i] = 1
        A.append(const)
        b.append(1)

    return adj, np.stack(A, axis=-1).astype(np.float32), np.array(b, dtype=np.float32)


def generate_max_cut_regular_sdp(nnodes, deg):
    data = regular_generator(rng, nnodes, nnodes, deg, deg)
    N = nnodes
    edge_index = data.edge_index
    E = edge_index.shape[1]
    adj = to_dense_adj(edge_index, max_num_nodes=N)[0].numpy()

    A = []
    b = []
    # diagonals being 1
    for i in range(N):
        const = np.zeros((N, N))
        const[i, i] = 1
        A.append(const)
        b.append(1)

    return adj, np.stack(A, axis=-1).astype(np.float32), np.array(b, dtype=np.float32)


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
        C   0
    C:=
        0   0
    """
    n = C.shape[0]
    C_lift = np.zeros((n + 1, n + 1))
    C_lift[:-1, :-1] = C
    return C_lift