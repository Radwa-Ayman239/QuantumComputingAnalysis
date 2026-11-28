"""
V1: Cross-validated scale optimisation for the ZZ feature map.
5-fold stratified CV over 20 scale values in [0.05, 1.0].
Determines whether s=0.25 is robustly optimal or split-dependent.
"""
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
import time, warnings
warnings.filterwarnings("ignore")

# --- Load raw cleaned data (before quantum scaling) ---
X_train_raw = pd.read_csv("X_train_unscaled.csv").values
y_train = pd.read_csv("y_train.csv").values.ravel()

print(f"Data: X_train_raw {X_train_raw.shape}, y_train {y_train.shape}")
print(f"Class distribution: {np.bincount(y_train.astype(int))}")

# --- Quantum circuits ---
dev8 = qml.device("default.qubit", wires=8)

def make_zz_1L(scale):
    @qml.qnode(dev8)
    def circuit(x):
        xs = x * scale
        for i in range(8):
            qml.Hadamard(wires=i)
            qml.RZ(2 * xs[i], wires=i)
        for i in range(7):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(2 * (np.pi - xs[i]) * (np.pi - xs[i + 1]), wires=i + 1)
            qml.CNOT(wires=[i, i + 1])
        return qml.state()
    return circuit

def compute_gram(circuit, X):
    states = np.array([circuit(x) for x in X])
    K = np.abs(states @ states.conj().T) ** 2
    return K

def offdiag_stats(K):
    mask = ~np.eye(len(K), dtype=bool)
    return K[mask].mean(), K[mask].std()

# --- Scale grid ---
scales = np.linspace(0.05, 1.0, 20)
print(f"\nScale grid ({len(scales)} values): {np.round(scales, 3)}")

# --- 5-fold CV ---
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for si, s in enumerate(scales):
    t0 = time.time()
    fold_metrics = {"acc": [], "f1": [], "auc": [], "koff_mean": [], "koff_std": []}

    circuit = make_zz_1L(s)

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(X_train_raw, y_train)):
        # Scale to [0, pi] using only fold's training data
        scaler = MinMaxScaler(feature_range=(0, np.pi))
        X_tr = scaler.fit_transform(X_train_raw[train_idx])
        X_va = scaler.transform(X_train_raw[val_idx])
        y_tr = y_train[train_idx]
        y_va = y_train[val_idx]

        # Subsample for speed if needed (use all for accuracy)
        n_tr = len(X_tr)
        n_va = len(X_va)

        # Compute Gram matrices
        states_tr = np.array([circuit(x) for x in X_tr])
        states_va = np.array([circuit(x) for x in X_va])
        K_train = np.abs(states_tr @ states_tr.conj().T) ** 2
        K_val = np.abs(states_va @ states_tr.conj().T) ** 2

        # Kernel stats
        km, ks = offdiag_stats(K_train)
        fold_metrics["koff_mean"].append(km)
        fold_metrics["koff_std"].append(ks)

        # Train SVM
        svm = SVC(kernel="precomputed", C=1.0)
        svm.fit(K_train, y_tr)
        y_pred = svm.predict(K_val)
        y_dec = svm.decision_function(K_val)

        fold_metrics["acc"].append(accuracy_score(y_va, y_pred))
        fold_metrics["f1"].append(f1_score(y_va, y_pred))
        fold_metrics["auc"].append(roc_auc_score(y_va, y_dec))

    elapsed = time.time() - t0
    row = {
        "scale": s,
        "acc_mean": np.mean(fold_metrics["acc"]),
        "acc_std": np.std(fold_metrics["acc"]),
        "f1_mean": np.mean(fold_metrics["f1"]),
        "f1_std": np.std(fold_metrics["f1"]),
        "auc_mean": np.mean(fold_metrics["auc"]),
        "auc_std": np.std(fold_metrics["auc"]),
        "koff_mean": np.mean(fold_metrics["koff_mean"]),
        "koff_std_mean": np.mean(fold_metrics["koff_std"]),
        "time_s": elapsed,
    }
    results.append(row)
    print(f"  s={s:.3f}  F1={row['f1_mean']:.3f}±{row['f1_std']:.3f}  "
          f"Acc={row['acc_mean']:.3f}±{row['acc_std']:.3f}  "
          f"Koff={row['koff_mean']:.4f}  ({elapsed:.1f}s)")

df = pd.DataFrame(results)
df.to_csv("v1_cv_scale_sweep.csv", index=False)
print(f"\nResults saved to v1_cv_scale_sweep.csv")

# Best scale
best = df.loc[df["f1_mean"].idxmax()]
print(f"\n=== BEST SCALE: s={best['scale']:.3f} ===")
print(f"  F1 = {best['f1_mean']:.3f} ± {best['f1_std']:.3f}")
print(f"  Acc = {best['acc_mean']:.3f} ± {best['acc_std']:.3f}")
print(f"  AUC = {best['auc_mean']:.3f} ± {best['auc_std']:.3f}")
print(f"  Koff = {best['koff_mean']:.4f}")

# Generate plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# F1 vs scale
ax1.errorbar(df["scale"], df["f1_mean"], yerr=df["f1_std"],
             fmt="o-", capsize=4, color="blue", label="F1-Score")
ax1.axvline(x=0.25, color="red", linestyle="--", alpha=0.5, label="s=0.25")
ax1.axvline(x=best["scale"], color="green", linestyle="--", alpha=0.5,
            label=f"Best s={best['scale']:.3f}")
ax1.set_xlabel("Scale factor s")
ax1.set_ylabel("F1-Score (5-fold CV)")
ax1.set_title("V1: Cross-Validated Scale Optimisation")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Koff vs scale
ax2.plot(df["scale"], df["koff_mean"], "s-", color="purple")
ax2.set_xlabel("Scale factor s")
ax2.set_ylabel("Mean off-diagonal K")
ax2.set_title("Kernel Concentration vs Scale")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("v1_cv_scale_sweep.png", dpi=150, bbox_inches="tight")
print("Plot saved to v1_cv_scale_sweep.png")
