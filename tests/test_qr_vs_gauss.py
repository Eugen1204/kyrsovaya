import numpy as np

def solve_qr(A, b):
    Q, R = np.linalg.qr(A)
    y = Q.T @ b
    return np.linalg.solve(R, y)

def test_qr_vs_gauss():
    n = 200
    A = np.random.rand(n, n)
    b = np.random.rand(n)

    x1 = solve_qr(A, b)
    x2 = np.linalg.solve(A, b)

    assert np.allclose(x1, x2, atol=1e-10)
