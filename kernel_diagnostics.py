"""
Kernel diagnostics for the Q//Horizon QSVC experiments.
Uses the SAME circuits as 03_quantum_models.ipynb.

Usage:
  python kernel_diagnostics.py            -> synthetic data (uniform in [0, pi]^8)
  python kernel_diagnostics.py real       -> your X_train_q.csv (8 features, scaled to [0, pi])

Reports, per kernel, the mean/std of OFF-DIAGONAL Gram-matrix entries.
A kernel whose off-diagonal mean is ~0 is "concentrated": every point looks
dissimilar to every other point, and an SVM on it falls back to the majority class.
"""
import sys
import numpy as np
import pennylane as qml

dev8 = qml.device("default.qubit", wires=8)

@qml.qnode(dev8)
def angle8(x):
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    return qml.state()

def make_zz8(layers):
    @qml.qnode(dev8)
    def zz8(x):
        for _ in range(layers):
            for i in range(8):
                qml.Hadamard(wires=i)
                qml.RZ(2 * x[i], wires=i)
            for i in range(7):
                qml.CNOT(wires=[i, i + 1])
                qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
                qml.CNOT(wires=[i, i + 1])
        return qml.state()
    return zz8

def gram(fn, X):
    S = np.array([fn(x) for x in X])
    return np.abs(S @ S.conj().T) ** 2

def offdiag(K):
    m = ~np.eye(len(K), dtype=bool)
    return K[m].mean(), K[m].std()

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "synthetic"
    if mode == "real":
        import pandas as pd
        X = pd.read_csv("X_train_q.csv").values[:200]
        src = "X_train_q.csv (first 200 rows)"
    else:
        X = np.random.default_rng(0).uniform(0, np.pi, size=(200, 8))
        src = "synthetic uniform [0, pi]^8 (200 points)"
    print("Data:", src)

    Ka = gram(angle8, X)
    # closed form: product of cos^2((x_i - x'_i)/2)
    D = X[:, None, :] - X[None, :, :]
    Kc = np.prod(np.cos(D / 2) ** 2, axis=2)
    print(f"angle embedding == prod cos^2(dx/2): max abs diff = {np.abs(Ka-Kc).max():.2e}")

    print(f"\n{'kernel':<36}{'mean off-diag':>14}{'std':>9}")
    print("-" * 60)
    for name, K in [
        ("Angle embedding, 8q", Ka),
        ("ZZ map, 8q, 2 layers (yours)", gram(make_zz8(2), X)),
        ("ZZ map, 8q, 1 layer", gram(make_zz8(1), X)),
        ("ZZ map, 8q, 2 layers, x * 0.25", gram(make_zz8(2), X * 0.25)),
        ("ZZ map, 8q, 1 layer,  x * 0.25", gram(make_zz8(1), X * 0.25)),
    ]:
        m, s = offdiag(K)
        print(f"{name:<36}{m:>14.4f}{s:>9.4f}")
