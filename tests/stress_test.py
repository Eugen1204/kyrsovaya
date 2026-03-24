import numpy as np
import time

def solve_qr(A, b):
    Q, R = np.linalg.qr(A)
    y = Q.T @ b
    return np.linalg.solve(R, y)

def tsqr(A, b, p=3):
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

    return np.linalg.solve(R_full, y_global)

sizes = [200, 500, 1000, 1500]

for n in sizes:
    print(f"\n=== n = {n} ===")
    A = np.random.rand(n, n)
    b = np.random.rand(n)

    t0 = time.time()
    np.linalg.solve(A, b)
    print("Гаусс:", time.time() - t0)

    t0 = time.time()
    solve_qr(A, b)
    print("QR:", time.time() - t0)

    t0 = time.time()
    tsqr(A, b)
    print("TSQR:", time.time() - t0)
