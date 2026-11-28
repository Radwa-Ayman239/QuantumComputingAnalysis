import os
import time
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)

os.chdir(r"E:\QuantumComputing\QuantumComputingAnalysis")

# 1. Load data
X_tr = pd.read_csv("X_train_q.csv").values
X_te = pd.read_csv("X_test_q.csv").values
y_tr = pd.read_csv("y_train.csv").values.ravel()
y_te = pd.read_csv("y_test.csv").values.ravel()

dev8 = qml.device("default.qubit", wires=8)
dev4 = qml.device("default.qubit", wires=4)

def offdiag_stats(K):
    m = ~np.eye(len(K), dtype=bool)
    return float(K[m].mean()), float(K[m].std())

def evaluate_kernel(K_tr, K_te, name):
    clf = SVC(kernel="precomputed", random_state=42)
    clf.fit(K_tr, y_tr)
    preds = clf.predict(K_te)
    scores = clf.decision_function(K_te)
    m_off, s_off = offdiag_stats(K_tr)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_te, preds),
        "Balanced Acc": balanced_accuracy_score(y_te, preds),
        "Precision": precision_score(y_te, preds, zero_division=0),
        "Recall": recall_score(y_te, preds, zero_division=0),
        "F1-Score": f1_score(y_te, preds, zero_division=0),
        "ROC-AUC": roc_auc_score(y_te, scores),
        "Mean Off-Diag": m_off,
        "Std Off-Diag": s_off
    }

# ==========================================
# EXPERIMENT 1: ZZ-Map Feature Scaling Sweep
# ==========================================
print("--- Running Exp 1: ZZ Scaling Sweep ---")
scales = [0.05, 0.1, 0.25, 0.5, 1.0]

def make_zz8_circuit(scale, layers=1):
    @qml.qnode(dev8)
    def circuit(x):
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
    return circuit

exp1_results = []
for layers in [1, 2]:
    for s in scales:
        circ = make_zz8_circuit(s, layers=layers)
        S_tr = np.array([circ(x) for x in X_tr])
        S_te = np.array([circ(x) for x in X_te])
        K_tr = np.abs(S_tr @ S_tr.conj().T) ** 2
        K_te = np.abs(S_te @ S_tr.conj().T) ** 2
        name = f"ZZ 8Q ({layers}L, scale={s})"
        res = evaluate_kernel(K_tr, K_te, name)
        exp1_results.append(res)
        print(f"{name:<28} | Acc: {res['Accuracy']:.4f} | F1: {res['F1-Score']:.4f} | Recall: {res['Recall']:.4f} | Mean Off: {res['Mean Off-Diag']:.4f}")

# ==========================================
# EXPERIMENT 2: Angle Embedding + CNOT Layer
# ==========================================
print("\n--- Running Exp 2: Angle Embedding + CNOT ---")

@qml.qnode(dev8)
def circuit_angle_cnot_1(x):
    # Single layer: H -> RY(x) -> CNOT ring
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    for i in range(7):
        qml.CNOT(wires=[i, i + 1])
    qml.CNOT(wires=[7, 0])
    return qml.state()

@qml.qnode(dev8)
def circuit_angle_cnot_2(x):
    # Two layers: H -> RY(x) -> CNOT ring -> RY(x) -> CNOT ring
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    for i in range(7):
        qml.CNOT(wires=[i, i + 1])
    qml.CNOT(wires=[7, 0])
    for i in range(8):
        qml.RY(x[i], wires=i)
    for i in range(7):
        qml.CNOT(wires=[i, i + 1])
    qml.CNOT(wires=[7, 0])
    return qml.state()

exp2_results = []
for name, circ in [
    ("Angle 8Q + CNOT (1 Layer)", circuit_angle_cnot_1),
    ("Angle 8Q + CNOT (2 Layers)", circuit_angle_cnot_2)
]:
    S_tr = np.array([circ(x) for x in X_tr])
    S_te = np.array([circ(x) for x in X_te])
    K_tr = np.abs(S_tr @ S_tr.conj().T) ** 2
    K_te = np.abs(S_te @ S_tr.conj().T) ** 2
    res = evaluate_kernel(K_tr, K_te, name)
    exp2_results.append(res)
    print(f"{name:<28} | Acc: {res['Accuracy']:.4f} | F1: {res['F1-Score']:.4f} | Recall: {res['Recall']:.4f} | Mean Off: {res['Mean Off-Diag']:.4f}")

# ==========================================
# EXPERIMENT 3: Dense Angle Encoding on 4 Qubits
# ==========================================
print("\n--- Running Exp 3: Dense Angle on 4 Qubits ---")

@qml.qnode(dev4)
def circuit_dense_angle_4(x):
    # 2 features per qubit: RY(x_{2i}) then RZ(x_{2i+1})
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RY(x[2 * i], wires=i)
        qml.RZ(x[2 * i + 1], wires=i)
    return qml.state()

@qml.qnode(dev4)
def circuit_dense_angle_cnot_4(x):
    # 2 features per qubit + CNOT entangling ring
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RY(x[2 * i], wires=i)
        qml.RZ(x[2 * i + 1], wires=i)
    for i in range(3):
        qml.CNOT(wires=[i, i + 1])
    qml.CNOT(wires=[3, 0])
    return qml.state()

exp3_results = []
for name, circ in [
    ("Dense Angle 4Q (Separable)", circuit_dense_angle_4),
    ("Dense Angle 4Q + CNOT (Entangled)", circuit_dense_angle_cnot_4)
]:
    S_tr = np.array([circ(x) for x in X_tr])
    S_te = np.array([circ(x) for x in X_te])
    K_tr = np.abs(S_tr @ S_tr.conj().T) ** 2
    K_te = np.abs(S_te @ S_tr.conj().T) ** 2
    res = evaluate_kernel(K_tr, K_te, name)
    exp3_results.append(res)
    print(f"{name:<28} | Acc: {res['Accuracy']:.4f} | F1: {res['F1-Score']:.4f} | Recall: {res['Recall']:.4f} | Mean Off: {res['Mean Off-Diag']:.4f}")

print("\n--- Summary Tables Ready ---")
