import numpy as np
import scs
from scipy import sparse
from torch_sparse import SparseTensor


# The vec function as documented in api/cones
def vec(S):
    n = S.shape[0]
    S = np.copy(S)
    S *= np.sqrt(2)
    S[range(n), range(n)] /= np.sqrt(2)
    return S[np.triu_indices(n)]


def map_vec(S):
    n = S.shape[0]
    S = np.copy(S)
    S *= np.sqrt(2)
    S[range(n), range(n), :] /= np.sqrt(2)
    idx = np.triu_indices(n)
    return S[idx[0], idx[1], :].T


# The mat function as documented in api/cones
def mat(s):
    n = int((np.sqrt(8 * len(s) + 1) - 1) / 2)
    S = np.zeros((n, n))
    S[np.triu_indices(n)] = s / np.sqrt(2)
    S = S + S.T
    S[range(n), range(n)] /= np.sqrt(2)
    return S


def solve_sdp_scs(C, A, b, regularization=0., verbose=False, gpu=False, warm_start=False, x=None, y=None, s=None):
    r"""
    <C, X> = \sum_{ii} C_{ii} X_{ii} + 2 \sum_{i<j} C_{ij} X_{ij} = \sum_k c_k x_k 
    when c_k, x_k is off-diagonal, c_k = sqrt(2) C_{ij} and x_k = sqrt(2) X_{ij}

    <A^l, X> = b^l -> \sum_{ii} A^l_{ii} X_{ii} + \sum_{ij} A^l_{ij} X_{ij} = b^l -> \sum_k a^l_k x_k = b^l
    NOTE HERE ASSUMED A^l is SYMMETRIC -> \sum_{ii} A^l_{ii} X_{ii} + 2 \sum_{i<j} A^l_{ij} X_{ij}
    when a^l_k is off-diagonal, a^l_k = sqrt(2) A^l_{ij}

    reg/2 * || X ||^2 = reg/2 * (\sum_{ii} X_{ii}^2 + 2 \sum_{i<j} X_{ij}^2) = 1/2 * \sum_k reg * P_k x_k^2
    when P_k, x_k is diagonal, P_k = 0.5 and x_k = X_{ii}, 1/2 * \sum_k reg * P_k x_k^2 = reg/4 * X_{ii}^2 (wrong?)
    when P_k, x_k is off-diagonal, P_k = 1 and x_k = sqrt(2) X{ij}, 1/2 * reg * P_k x_k^2 = reg * X_{ij}^2
    NOTE when P_k is diagonal, should we still keep P_k = 1 as well?
    NOTE for problems that have the diagonal constraint, this should be fine. 

    y: dual solution such that <b, y> = - <C, X>
    dual: dual solution S such that S = C + A^*(y)
    """
    m = A.shape[-1]
    n = C.shape[0]
    nvec = (n + 1) * n // 2

    c = vec(C)
    A_eq = map_vec(A)
    # A_eq = np.stack([vec(A[..., i]) for i in range(m)], axis=0)

    A_sp = sparse.vstack(
        [
            # zero cone
            A_eq,
            # positive semidefinite cone
            -sparse.eye(nvec),
        ],
        format="csc",
    )
    b = np.hstack([b, np.zeros(nvec)])

    if regularization:
        vals = np.ones(n * (n + 1) // 2, dtype=np.float32)
        row_lengths = np.arange(n, 1, -1)
        diag_indices = np.concatenate(([0], np.cumsum(row_lengths)))
        vals[diag_indices] = 0.5  # NOTE
        P = sparse.diags(vals, format='csc')
        data = dict(P=P * regularization, A=A_sp, b=b, c=0.5*c)
    else:
        data = dict(A=A_sp, b=b, c=c)

    # zero cone: m equalities, spd cone: n times n
    cone = dict(z=m, s=n)
    # Setup workspace
    solver = scs.SCS(data, cone, verbose=verbose, gpu=gpu)
    sol = solver.solve(warm_start, x, y, s)
    if sol['info']['status'].startswith('solved'):  # allowed to be inaccurate
        X = mat(sol["x"])
        y = sol['y'][:m]
        dual = mat(sol['y'][m:])
    else:
        X = None
        y = None
        dual = None

    return X, y, dual, sol


def recover_sdp_from_data(data, dtype=np.float32):
    data = data.to('cpu')
    b = data.b.numpy().astype(dtype)
    # m * n^2
    A = SparseTensor(row=data['cons', 'to', 'vals'].edge_index[0],
                     col=data['cons', 'to', 'vals'].edge_index[1],
                     value=data['cons', 'to', 'vals'].edge_attr.squeeze(),
                     sparse_sizes=(data['cons'].num_nodes, data['vals'].num_nodes)).to_scipy('csr').toarray().astype(dtype)
    m = A.shape[0]
    n = int(A.shape[1] ** 0.5)
    A = A.T.reshape(n, n, m)

    C = SparseTensor(row=data['obj', 'to', 'vals'].edge_index[0],
                     col=data['obj', 'to', 'vals'].edge_index[1],
                     value=data['obj', 'to', 'vals'].edge_attr.squeeze(),
                     sparse_sizes=(1, data['vals'].num_nodes)).to_scipy('csr').toarray().astype(dtype)
    C = C.squeeze(0).reshape(n, n)

    return A, C, b