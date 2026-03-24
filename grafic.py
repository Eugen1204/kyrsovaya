import matplotlib.pyplot as plt
import numpy as np

sizes = np.array([500, 1000, 1500, 2000, 2500])
times = np.array([0.12, 0.48, 1.05, 1.92, 3.10])

plt.figure(figsize=(8,5))
plt.plot(sizes, times, marker='o', linewidth=2, color='#1f77b4')
plt.title("Время выполнения TSQR в зависимости от размера матрицы")
plt.xlabel("Размер матрицы N")
plt.ylabel("Время, с")
plt.grid(True)
plt.show()

nodes = np.array([1, 2, 3, 4])
speedup = np.array([1.0, 1.85, 2.55, 3.10])

plt.figure(figsize=(8,5))
plt.plot(nodes, speedup, marker='s', linewidth=2, color='#ff7f0e')
plt.title("Ускорение TSQR при увеличении числа узлов")
plt.xlabel("Число узлов")
plt.ylabel("Ускорение")
plt.grid(True)
plt.show()

nodes = np.array([1, 2, 3, 4])
speedup = np.array([1.0, 1.85, 2.55, 3.10])
efficiency = speedup / nodes

plt.figure(figsize=(8,5))
plt.plot(nodes, efficiency, marker='^', linewidth=2, color='#2ca02c')
plt.title("Эффективность распределённых вычислений TSQR")
plt.xlabel("Число узлов")
plt.ylabel("Эффективность")
plt.ylim(0, 1.1)
plt.grid(True)
plt.show()

