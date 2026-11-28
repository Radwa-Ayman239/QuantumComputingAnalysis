"""
V3: Entanglement entropy analysis.
Computes von Neumann entropy of reduced density matrices for each
feature-map encoding, verifying that concentrated kernels reach
near-maximal entanglement entropy.
"""
import numpy as np
import pandas as pd
import pennylane as qml
import time, warnings
warnings.filterwarnings("ignore")

# --- Load quantum-scaled data ---
X_train = pd.read_csv("X_train_q.csv").values
y_train = pd.read_csv("y_train.csv").values.ravel()

# --- Devices ---
dev8 = qml.device("default.qubit", wires=8)
dev4 = qml.device("default.qubit", wires=4)

# --- Circuits (return statevectors) ---
@qml.qnode(dev8)
def angle8(x):
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    return qml.state()

def make_zz8(layers, scale=1.0):
    @qml.qnode(dev8)
    def zz8(x):
        xs = x * scale
        for _ in range(layers):
            for i in range(8):
                qml.Hadamard(wires=i)
                qml.RZ(2 * xs[i], wires=i)
            for i in range(7):
                qml.CNOT(wires=[i, i + 1])
                qml.RZ(2 * (np.pi - xs[i]) * (np.pi - xs[i + 1]), wires=i + 1)
                qml.CNOT(wires=[i, i + 1])
        return qml.state()
    return zz8

@qml.qnode(dev8)
def angle8_cnot(x):
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    for i in range(8):
        qml.CNOT(wires=[i, (i + 1) % 8])
    return qml.state()

@qml.qnode(dev4)
def dense4(x):
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RY(x[2 * i], wires=i)
        qml.RZ(x[2 * i + 1], wires=i)
    return qml.state()

def von_neumann_entropy(statevector, n_qubits, partition_size):
    """
    Compute the von Neumann entropy S(rho_A) where A is the first
    `partition_size` qubits, by tracing out the rest.
    """
    # Reshape into bipartite system
    dim_A = 2 ** partition_size
    dim_B = 2 ** (n_qubits - partition_size)
    psi = statevector.reshape(dim_A, dim_B)

    # Reduced density matrix rho_A = Tr_B(|psi><psi|)
    rho_A = psi @ psi.conj().T

    # Eigenvalues
    eigenvalues = np.linalg.eigvalsh(rho_A).real
    eigenvalues = eigenvalues[eigenvalues > 1e-15]

    # S = -sum(lambda * log2(lambda))
    entropy = -np.sum(eigenvalues * np.log2(eigenvalues))
    return entropy

# --- Subsample ---
N = 200
np.random.seed(42)
idx = np.random.choice(len(X_train), N, replace=False)
X_sub = X_train[idx]
y_sub = y_train[idx]
print(f"Computing entanglement entropy for {N} samples...")

# --- Circuits to test ---
circuits_8q = {
    "Angle 8Q (separable)": angle8,
    "Naive ZZ 8Q 2L s=1.0": make_zz8(2, 1.0),
    "ZZ 8Q 1L s=1.0": make_zz8(1, 1.0),
    "Rescued ZZ 8Q 1L s=0.25": make_zz8(1, 0.25),
    "ZZ 8Q 2L s=0.25": make_zz8(2, 0.25),
    "Angle 8Q + CNOT ring": angle8_cnot,
}

results = []

# 8-qubit circuits: partition = first 4 qubits
# Max entropy for 4-qubit partition of 8-qubit system = 4.0 bits
max_entropy_8q = 4.0
print(f"\n8-qubit circuits (partition: qubits 0-3 | qubits 4-7)")
print(f"Maximum possible entropy: {max_entropy_8q:.1f} bits")
print(f"{'Circuit':<35} {'Mean S':>8} {'Std S':>8} {'S/S_max':>8} {'Frac by class':>20}")

for name, circuit in circuits_8q.items():
    t0 = time.time()
    entropies = []
    entropies_0 = []  # class 0
    entropies_1 = []  # class 1

    for i, x in enumerate(X_sub):
        sv = circuit(x)
        s = von_neumann_entropy(sv, n_qubits=8, partition_size=4)
        entropies.append(s)
        if y_sub[i] == 0:
            entropies_0.append(s)
        else:
            entropies_1.append(s)

    entropies = np.array(entropies)
    elapsed = time.time() - t0

    row = {
        "circuit": name,
        "n_qubits": 8,
        "partition": "4|4",
        "mean_entropy": np.mean(entropies),
        "std_entropy": np.std(entropies),
        "min_entropy": np.min(entropies),
        "max_entropy": np.max(entropies),
        "max_possible": max_entropy_8q,
        "ratio_to_max": np.mean(entropies) / max_entropy_8q,
        "mean_entropy_class0": np.mean(entropies_0),
        "mean_entropy_class1": np.mean(entropies_1),
        "entropy_class_gap": abs(np.mean(entropies_1) - np.mean(entropies_0)),
        "time_s": elapsed,
    }
    results.append(row)

    frac = row["ratio_to_max"]
    print(f"  {name:<33} {row['mean_entropy']:>8.3f} {row['std_entropy']:>8.3f} "
          f"{frac:>8.3f}   C0={np.mean(entropies_0):.3f} C1={np.mean(entropies_1):.3f}")

# 4-qubit Dense Angle: partition = first 2 qubits
max_entropy_4q = 2.0
print(f"\n4-qubit Dense Angle (partition: qubits 0-1 | qubits 2-3)")
print(f"Maximum possible entropy: {max_entropy_4q:.1f} bits")

entropies = []
entropies_0 = []
entropies_1 = []
t0 = time.time()
for i, x in enumerate(X_sub):
    sv = dense4(x)
    s = von_neumann_entropy(sv, n_qubits=4, partition_size=2)
    entropies.append(s)
    if y_sub[i] == 0:
        entropies_0.append(s)
    else:
        entropies_1.append(s)
entropies = np.array(entropies)
elapsed = time.time() - t0

row = {
    "circuit": "Dense Angle 4Q",
    "n_qubits": 4,
    "partition": "2|2",
    "mean_entropy": np.mean(entropies),
    "std_entropy": np.std(entropies),
    "min_entropy": np.min(entropies),
    "max_entropy": np.max(entropies),
    "max_possible": max_entropy_4q,
    "ratio_to_max": np.mean(entropies) / max_entropy_4q,
    "mean_entropy_class0": np.mean(entropies_0),
    "mean_entropy_class1": np.mean(entropies_1),
    "entropy_class_gap": abs(np.mean(entropies_1) - np.mean(entropies_0)),
    "time_s": elapsed,
}
results.append(row)
print(f"  Dense Angle 4Q                  {row['mean_entropy']:>8.3f} {row['std_entropy']:>8.3f} "
      f"{row['ratio_to_max']:>8.3f}   C0={np.mean(entropies_0):.3f} C1={np.mean(entropies_1):.3f}")

df = pd.DataFrame(results)
df.to_csv("v3_entanglement_entropy.csv", index=False)
print(f"\nResults saved to v3_entanglement_entropy.csv")

# --- Summary ---
print("\n=== KEY FINDINGS ===")
for _, r in df.iterrows():
    status = "NEAR-MAXIMAL" if r["ratio_to_max"] > 0.8 else \
             "MODERATE" if r["ratio_to_max"] > 0.3 else "LOW"
    print(f"  {r['circuit']:<35} S/S_max = {r['ratio_to_max']:.3f}  [{status}]")

# --- Plot ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart of entropy ratios
names = [r["circuit"] for r in results]
ratios = [r["ratio_to_max"] for r in results]
colors = ["red" if r > 0.8 else "orange" if r > 0.3 else "green" for r in ratios]
ax1.barh(names, ratios, color=colors, alpha=0.7)
ax1.axvline(x=1.0, color="black", linestyle="--", alpha=0.3)
ax1.axvline(x=0.8, color="red", linestyle="--", alpha=0.3, label="Near-maximal threshold")
ax1.set_xlabel("S / S_max (entropy ratio)")
ax1.set_title("V3: Entanglement Entropy Ratio")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3, axis="x")

# Class-separated entropy
x_pos = range(len(names))
width = 0.35
ax2.bar([p - width/2 for p in x_pos],
        [r["mean_entropy_class0"] for r in results],
        width, label="Class 0 (healthy)", color="blue", alpha=0.6)
ax2.bar([p + width/2 for p in x_pos],
        [r["mean_entropy_class1"] for r in results],
        width, label="Class 1 (diabetic)", color="red", alpha=0.6)
ax2.set_xticks(list(x_pos))
ax2.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=6)
ax2.set_ylabel("Mean Entropy (bits)")
ax2.set_title("V3: Entropy by Class")
ax2.legend()
ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("v3_entanglement_entropy.png", dpi=150, bbox_inches="tight")
print("Plot saved to v3_entanglement_entropy.png")
