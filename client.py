import socket
import pickle
import numpy as np
import sys

host = sys.argv[1]
port = int(sys.argv[2])

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.bind((host, port))
sock.listen(1)

print(f"[CLIENT] Узел запущен на {host}:{port}")

while True:
    conn, addr = sock.accept()
    print(f"[CLIENT] Подключился сервер: {addr}")

    data = b""
    while True:
        part = conn.recv(8192)
        if not part:
            break
        data += part
        try:
            payload = pickle.loads(data)
            break
        except:
            continue

    A = np.array(payload["A"])
    b = np.array(payload["b"])

    # Локальный QR
    Q, R = np.linalg.qr(A)
    y = Q.T @ b

    result = {"R": R, "y": y}
    conn.sendall(pickle.dumps(result))
    conn.close()
