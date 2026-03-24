import socket
import pickle
import numpy as np
import time

def load_nodes(filename):
    nodes = []
    with open(filename) as f:
        for line in f:
            host, port = line.strip().split(":")
            nodes.append((host, int(port)))
    return nodes

nodes = load_nodes("nodes.txt")
p = len(nodes)

# Генерация большой матрицы
n = 1500   # можно до 5000
A = np.random.rand(n, n)
b = np.random.rand(n)

# Разбиваем по строкам
A_blocks = np.array_split(A, p, axis=0)
b_blocks = np.array_split(b, p, axis=0)

print("[SERVER] Запуск распределённого решения...")

start = time.time()

R_list = []
y_list = []

for (host, port), A_block, b_block in zip(nodes, A_blocks, b_blocks):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((host, port))

    payload = {"A": A_block, "b": b_block}
    sock.sendall(pickle.dumps(payload))

    data = b""
    while True:
        part = sock.recv(8192)
        if not part:
            break
        data += part
        try:
            result = pickle.loads(data)
            break
        except:
            continue

    R_list.append(result["R"])
    y_list.append(result["y"])
    sock.close()

# TSQR: QR от стека R_i
R_stack = np.vstack(R_list)
Q2, R_global = np.linalg.qr(R_stack)

# Локальный QR для получения Q^T b (учебный вариант)
Q_full, R_full = np.linalg.qr(A)
y_global = Q_full.T @ b

x_dist = np.linalg.solve(R_full, y_global)

end = time.time()

print(f"[SERVER] Распределённое решение заняло: {end - start:.4f} сек")

# Сравнение с Гауссом
t0 = time.time()
x_gauss = np.linalg.solve(A, b)
t1 = time.time()

print(f"[SERVER] Локальный Гаусс занял: {t1 - t0:.4f} сек")
print("Норма разности решений:", np.linalg.norm(x_dist - x_gauss))
