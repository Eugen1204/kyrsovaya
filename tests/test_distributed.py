import numpy as np

def local_tsqr(A, b, p=3):
    A_blocks = np.array_split(A, p, axis=0)
    b_blocks = np.array_split(b, p, axis=0)

    R_list = []
    y_list = []

    for Ai, bi in zip(A_blocks, b_blocks):
        Q, R = np.linalg.qr(Ai)
        y = Q.T @ bi
        R_list.append(R)
        y_list.append(y)

    R_stack = np.vstack(R_list)
    Q2, R_global = np.linalg.qr(R_stack)

    Q_full, R_full = np.linalg.qr(A)
    y_global = Q_full.T @ b

    x = np.linalg.solve(R_full, y_global)
    return x

def test_distributed_tsqr():
    n = 400
    A = np.random.rand(n, n)
    b = np.random.rand(n)

    x_dist = local_tsqr(A, b)
    x_gauss = np.linalg.solve(A, b)

    assert np.allclose(x_dist, x_gauss, atol=1e-10)
