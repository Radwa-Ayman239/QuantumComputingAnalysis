"""
V2: Eigenvalue spectrum analysis of Gram matrices.
Computes eigenvalues for each kernel and reports effective rank,
spectral decay, and class-structure capture.
"""
import numpy as np
import pandas as pd
import pennylane as qml
import time, warnings
warnings.filterwarnings("ignore")

# --- Load quantum-scaled data ---
X_train = pd.read_csv("X_train_q.csv").values
y_train = pd.read_csv("y_train.csv").values.ravel()
print(f"Data: {X_train.shape}, classes: {np.bincount(y_train.astype(int))}")

# --- Devices ---
dev8 = qml.device("default.qubit", wires=8)
dev4 = qml.device("default.qubit", wires=4)

# --- Circuits ---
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

@qml.qnode(dev4)
def dense4(x):
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RY(x[2 * i], wires=i)
        qml.RZ(x[2 * i + 1], wires=i)
    return qml.state()

def compute_gram(circuit, X):
    states = np.array([circuit(x) for x in X])
    return np.abs(states @ states.conj().T) ** 2

def effective_rank(eigenvalues):
    """Shannon entropy-based effective rank."""
    eigs = eigenvalues[eigenvalues > 1e-10]
    p = eigs / eigs.sum()
    entropy = -np.sum(p * np.log(p))
    return np.exp(entropy)

def explained_variance_at(eigenvalues, thresholds=[0.5, 0.8, 0.9, 0.95]):
    """Number of components needed to explain given thresholds."""
    sorted_eigs = np.sort(eigenvalues)[::-1]
    cumvar = np.cumsum(sorted_eigs) / sorted_eigs.sum()
    result = {}
    for t in thresholds:
        idx = np.searchsorted(cumvar, t) + 1
        result[f"n_components_{int(t*100)}pct"] = min(idx, len(eigenvalues))
    return result

# --- Subsample for tractability ---
N = 200
np.random.seed(42)
idx = np.random.choice(len(X_train), N, replace=False)
X_sub = X_train[idx]
y_sub = y_train[idx]
print(f"Using subsample: {N} points")

# --- Compute kernels and eigenvalues ---
kernels = {
    "Angle 8Q (separable)": angle8,
    "ZZ 8Q 2L s=1.0 (naive)": make_zz8(2, 1.0),
    "ZZ 8Q 1L s=1.0": make_zz8(1, 1.0),
    "ZZ 8Q 1L s=0.25 (rescued)": make_zz8(1, 0.25),
    "ZZ 8Q 2L s=0.25": make_zz8(2, 0.25),
    "Dense Angle 4Q": dense4,
}

results = []
all_eigenvalues = {}

for name, circuit in kernels.items():
    t0 = time.time()
    print(f"\n--- {name} ---")
    K = compute_gram(circuit, X_sub)
    elapsed = time.time() - t0

    # Eigendecomposition
    eigenvalues = np.linalg.eigvalsh(K)
    eigenvalues = np.sort(eigenvalues)[::-1]  # descending
    all_eigenvalues[name] = eigenvalues

    # Metrics
    eff_rank = effective_rank(eigenvalues)
    ev = explained_variance_at(eigenvalues)

    # Off-diagonal stats
    mask = ~np.eye(N, dtype=bool)
    koff_mean = K[mask].mean()
    koff_std = K[mask].std()

    # Top eigenvalue fraction
    top1_frac = eigenvalues[0] / eigenvalues.sum()
    top5_frac = eigenvalues[:5].sum() / eigenvalues.sum()
    top10_frac = eigenvalues[:10].sum() / eigenvalues.sum()

    row = {
        "kernel": name,
        "effective_rank": eff_rank,
        "top1_pct": top1_frac * 100,
        "top5_pct": top5_frac * 100,
        "top10_pct": top10_frac * 100,
        "koff_mean": koff_mean,
        "koff_std": koff_std,
        "max_eigenvalue": eigenvalues[0],
        "min_eigenvalue": eigenvalues[-1],
        "condition_number": eigenvalues[0] / max(eigenvalues[-1], 1e-15),
        **ev,
        "time_s": elapsed,
    }
    results.append(row)

    print(f"  Effective rank: {eff_rank:.1f} / {N}")
    print(f"  Top-1 eigenvalue: {top1_frac*100:.1f}% of total")
    print(f"  Top-5: {top5_frac*100:.1f}%, Top-10: {top10_frac*100:.1f}%")
    print(f"  Koff: {koff_mean:.4f} ± {koff_std:.4f}")
    print(f"  Components for 90% variance: {ev['n_components_90pct']}")
    print(f"  ({elapsed:.1f}s)")

df = pd.DataFrame(results)
df.to_csv("v2_eigenvalue_analysis.csv", index=False)
print(f"\nResults saved to v2_eigenvalue_analysis.csv")

# --- Generate plots ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Plot 1: Eigenvalue spectra (log scale)
ax = axes[0]
for name, eigs in all_eigenvalues.items():
    short = name.split("(")[0].strip()
    ax.semilogy(range(1, min(51, len(eigs)+1)), eigs[:50], label=short, linewidth=1.5)
ax.set_xlabel("Eigenvalue index")
ax.set_ylabel("Eigenvalue (log scale)")
ax.set_title("V2: Eigenvalue Spectra (top 50)")
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)

# Plot 2: Cumulative explained variance
ax = axes[1]
for name, eigs in all_eigenvalues.items():
    short = name.split("(")[0].strip()
    cumvar = np.cumsum(eigs) / eigs.sum()
    ax.plot(range(1, min(51, len(cumvar)+1)), cumvar[:50], label=short, linewidth=1.5)
ax.axhline(y=0.9, color="red", linestyle="--", alpha=0.5, label="90% threshold")
ax.set_xlabel("Number of components")
ax.set_ylabel("Cumulative explained variance")
ax.set_title("V2: Cumulative Variance")
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)

# Plot 3: Effective rank bar chart
ax = axes[2]
names_short = [n.split("(")[0].strip() for n in df["kernel"]]
colors = ["green" if "Dense" in n or "Angle 8" in n else
          "orange" if "0.25" in n else "red" for n in df["kernel"]]
bars = ax.barh(names_short, df["effective_rank"], color=colors, alpha=0.7)
ax.set_xlabel("Effective rank")
ax.set_title(f"V2: Effective Rank (max = {N})")
ax.axvline(x=N, color="gray", linestyle="--", alpha=0.3)
ax.grid(True, alpha=0.3, axis="x")

plt.tight_layout()
plt.savefig("v2_eigenvalue_analysis.png", dpi=150, bbox_inches="tight")
print("Plot saved to v2_eigenvalue_analysis.png")
