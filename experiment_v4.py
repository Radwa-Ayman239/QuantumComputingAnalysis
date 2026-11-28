"""
V4: Dataset generalisation.
Repeats the quantum kernel pipeline on:
  1. Breast Cancer Wisconsin (sklearn, 30 features -> PCA to 8)
  2. Heart Disease (statlog, from sklearn-compatible openml fallback or manual)

Tests whether optimal scale s*=0.25 is dataset-universal.
"""
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.impute import SimpleImputer
import time, warnings
warnings.filterwarnings("ignore")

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

def offdiag_stats(K):
    mask = ~np.eye(len(K), dtype=bool)
    return K[mask].mean(), K[mask].std()

def run_pipeline(dataset_name, X_raw, y, n_features=8):
    """
    Full pipeline: split, scale, run multiple quantum kernels + scale sweep.
    """
    print(f"\n{'='*60}")
    print(f"DATASET: {dataset_name}")
    print(f"Shape: {X_raw.shape}, Classes: {np.bincount(y.astype(int))}")
    print(f"{'='*60}")

    # If more than 8 features, PCA to 8
    if X_raw.shape[1] > n_features:
        scaler_pca = StandardScaler()
        X_std = scaler_pca.fit_transform(X_raw)
        pca = PCA(n_components=n_features)
        X_raw = pca.fit_transform(X_std)
        print(f"PCA: {X_raw.shape[1]} -> {n_features} features "
              f"(explained variance: {pca.explained_variance_ratio_.sum():.3f})")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, stratify=y, random_state=42
    )

    # Quantum scaling to [0, pi]
    q_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train_q = q_scaler.fit_transform(X_train)
    X_test_q = q_scaler.transform(X_test)

    # Classical scaling
    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(X_train)
    X_test_std = std_scaler.transform(X_test)

    print(f"Train: {X_train_q.shape}, Test: {X_test_q.shape}")

    results = []

    # --- Classical RBF-SVM baseline ---
    t0 = time.time()
    svm_rbf = SVC(kernel="rbf", C=1.0)
    svm_rbf.fit(X_train_std, y_train)
    y_pred = svm_rbf.predict(X_test_std)
    y_dec = svm_rbf.decision_function(X_test_std)
    results.append({
        "dataset": dataset_name,
        "model": "Classical RBF-SVM",
        "scale": "N/A",
        "acc": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_dec),
        "koff_mean": "N/A",
        "time_s": time.time() - t0,
    })
    print(f"\n  Classical RBF-SVM: Acc={results[-1]['acc']:.3f} F1={results[-1]['f1']:.3f} AUC={results[-1]['auc']:.3f}")

    # --- Classical Random Forest ---
    from sklearn.ensemble import RandomForestClassifier
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_std, y_train)
    y_pred = rf.predict(X_test_std)
    y_prob = rf.predict_proba(X_test_std)[:, 1]
    results.append({
        "dataset": dataset_name,
        "model": "Classical Random Forest",
        "scale": "N/A",
        "acc": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_prob),
        "koff_mean": "N/A",
        "time_s": time.time() - t0,
    })
    print(f"  Classical RF:      Acc={results[-1]['acc']:.3f} F1={results[-1]['f1']:.3f} AUC={results[-1]['auc']:.3f}")

    # --- Quantum: Angle 8Q ---
    t0 = time.time()
    states_tr = np.array([angle8(x) for x in X_train_q])
    states_te = np.array([angle8(x) for x in X_test_q])
    K_tr = np.abs(states_tr @ states_tr.conj().T) ** 2
    K_te = np.abs(states_te @ states_tr.conj().T) ** 2
    km, _ = offdiag_stats(K_tr)
    svm = SVC(kernel="precomputed", C=1.0)
    svm.fit(K_tr, y_train)
    y_pred = svm.predict(K_te)
    y_dec = svm.decision_function(K_te)
    results.append({
        "dataset": dataset_name,
        "model": "QSVC Angle 8Q",
        "scale": 1.0,
        "acc": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_dec),
        "koff_mean": km,
        "time_s": time.time() - t0,
    })
    print(f"  QSVC Angle 8Q:     Acc={results[-1]['acc']:.3f} F1={results[-1]['f1']:.3f} Koff={km:.4f}")

    # --- Quantum: ZZ 1L at multiple scales ---
    for s in [0.10, 0.25, 0.50, 1.00]:
        t0 = time.time()
        circuit = make_zz8(1, s)
        states_tr = np.array([circuit(x) for x in X_train_q])
        states_te = np.array([circuit(x) for x in X_test_q])
        K_tr = np.abs(states_tr @ states_tr.conj().T) ** 2
        K_te = np.abs(states_te @ states_tr.conj().T) ** 2
        km, _ = offdiag_stats(K_tr)
        svm = SVC(kernel="precomputed", C=1.0)
        svm.fit(K_tr, y_train)
        y_pred = svm.predict(K_te)
        y_dec = svm.decision_function(K_te)
        results.append({
            "dataset": dataset_name,
            "model": f"QSVC ZZ 1L s={s}",
            "scale": s,
            "acc": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "auc": roc_auc_score(y_test, y_dec),
            "koff_mean": km,
            "time_s": time.time() - t0,
        })
        print(f"  QSVC ZZ 1L s={s:<4}: Acc={results[-1]['acc']:.3f} F1={results[-1]['f1']:.3f} Koff={km:.4f}")

    # --- Quantum: Dense Angle 4Q ---
    t0 = time.time()
    states_tr = np.array([dense4(x) for x in X_train_q])
    states_te = np.array([dense4(x) for x in X_test_q])
    K_tr = np.abs(states_tr @ states_tr.conj().T) ** 2
    K_te = np.abs(states_te @ states_tr.conj().T) ** 2
    km, _ = offdiag_stats(K_tr)
    svm = SVC(kernel="precomputed", C=1.0)
    svm.fit(K_tr, y_train)
    y_pred = svm.predict(K_te)
    y_dec = svm.decision_function(K_te)
    results.append({
        "dataset": dataset_name,
        "model": "QSVC Dense Angle 4Q",
        "scale": 1.0,
        "acc": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_dec),
        "koff_mean": km,
        "time_s": time.time() - t0,
    })
    print(f"  QSVC Dense 4Q:     Acc={results[-1]['acc']:.3f} F1={results[-1]['f1']:.3f} Koff={km:.4f}")

    return results

# =====================================================
# DATASET 1: Breast Cancer Wisconsin (569 samples, 30 features -> PCA to 8)
# =====================================================
bc = load_breast_cancer()
bc_results = run_pipeline("Breast Cancer Wisconsin", bc.data, bc.target)

# =====================================================
# DATASET 2: Wine (178 samples, 13 features -> PCA to 8)
# Using Wine as an alternative since Heart Disease requires download
# =====================================================
from sklearn.datasets import load_wine
wine = load_wine()
# Make it binary: class 0 vs classes 1+2
y_wine = (wine.target > 0).astype(int)
wine_results = run_pipeline("Wine (binary)", wine.data, y_wine)

# =====================================================
# DATASET 3: Pima Diabetes (for comparison)
# =====================================================
X_train_pima = pd.read_csv("X_train_q.csv").values
X_test_pima = pd.read_csv("X_test_q.csv").values
y_train_pima = pd.read_csv("y_train.csv").values.ravel()
y_test_pima = pd.read_csv("y_test.csv").values.ravel()

# Quick re-run of key Pima models for direct comparison
print(f"\n{'='*60}")
print(f"DATASET: Pima Indians Diabetes (original)")
print(f"{'='*60}")

pima_results = []
for s in [0.25, 1.00]:
    circuit = make_zz8(1, s)
    states_tr = np.array([circuit(x) for x in X_train_pima])
    states_te = np.array([circuit(x) for x in X_test_pima])
    K_tr = np.abs(states_tr @ states_tr.conj().T) ** 2
    K_te = np.abs(states_te @ states_tr.conj().T) ** 2
    km, _ = offdiag_stats(K_tr)
    svm = SVC(kernel="precomputed", C=1.0)
    svm.fit(K_tr, y_train_pima)
    y_pred = svm.predict(K_te)
    y_dec = svm.decision_function(K_te)
    pima_results.append({
        "dataset": "Pima Diabetes",
        "model": f"QSVC ZZ 1L s={s}",
        "scale": s,
        "acc": accuracy_score(y_test_pima, y_pred),
        "f1": f1_score(y_test_pima, y_pred),
        "auc": roc_auc_score(y_test_pima, y_dec),
        "koff_mean": km,
        "time_s": 0,
    })
    print(f"  QSVC ZZ 1L s={s:<4}: Acc={pima_results[-1]['acc']:.3f} F1={pima_results[-1]['f1']:.3f} Koff={km:.4f}")

# --- Combine all results ---
all_results = bc_results + wine_results + pima_results
df = pd.DataFrame(all_results)
df.to_csv("v4_dataset_generalisation.csv", index=False)
print(f"\nAll results saved to v4_dataset_generalisation.csv")

# --- Cross-dataset optimal scale comparison ---
print("\n=== CROSS-DATASET SCALE COMPARISON ===")
print(f"{'Dataset':<30} {'s=0.10 F1':>10} {'s=0.25 F1':>10} {'s=0.50 F1':>10} {'s=1.00 F1':>10} {'Best s':>8}")

for ds_name in ["Breast Cancer Wisconsin", "Wine (binary)"]:
    ds_df = df[(df["dataset"] == ds_name) & (df["model"].str.contains("ZZ"))]
    if len(ds_df) > 0:
        f1s = {}
        for _, row in ds_df.iterrows():
            f1s[row["scale"]] = row["f1"]
        best_s = max(f1s, key=f1s.get)
        line = f"  {ds_name:<28}"
        for s in [0.10, 0.25, 0.50, 1.00]:
            line += f" {f1s.get(s, 'N/A'):>10.3f}" if s in f1s else f" {'N/A':>10}"
        line += f" {best_s:>8.2f}"
        print(line)

# --- Plot ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

datasets = ["Breast Cancer Wisconsin", "Wine (binary)"]
for idx, ds_name in enumerate(datasets):
    ax = axes[idx]
    ds_df = df[df["dataset"] == ds_name]

    models = ds_df["model"].values
    f1s = ds_df["f1"].values
    colors = ["green" if "Classical" in m else "blue" if "Dense" in m else
              "orange" if "0.25" in m else "purple" for m in models]
    ax.barh(models, f1s, color=colors, alpha=0.7)
    ax.set_xlabel("F1-Score")
    ax.set_title(f"{ds_name}")
    ax.grid(True, alpha=0.3, axis="x")

# Scale comparison across datasets
ax = axes[2]
scales_plot = [0.10, 0.25, 0.50, 1.00]
for ds_name in datasets:
    ds_df = df[(df["dataset"] == ds_name) & (df["model"].str.contains("ZZ"))]
    f1_by_scale = []
    for s in scales_plot:
        row = ds_df[ds_df["scale"] == s]
        f1_by_scale.append(row["f1"].values[0] if len(row) > 0 else 0)
    ax.plot(scales_plot, f1_by_scale, "o-", label=ds_name, linewidth=2)

ax.set_xlabel("Scale factor s")
ax.set_ylabel("F1-Score")
ax.set_title("V4: Optimal Scale Across Datasets")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("v4_dataset_generalisation.png", dpi=150, bbox_inches="tight")
print("Plot saved to v4_dataset_generalisation.png")
