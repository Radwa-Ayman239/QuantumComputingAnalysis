import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)
import time

os.chdir(r"E:\QuantumComputing\QuantumComputingAnalysis")

# 1. Load data
X_train_q = pd.read_csv('X_train_q.csv').values
X_test_q = pd.read_csv('X_test_q.csv').values
y_train = pd.read_csv('y_train.csv').values.ravel()
y_test = pd.read_csv('y_test.csv').values.ravel()

dev8 = qml.device('default.qubit', wires=8)
dev4 = qml.device('default.qubit', wires=4)

def offdiag_stats(K):
    m = ~np.eye(len(K), dtype=bool)
    return float(K[m].mean()), float(K[m].std())

def compute_gram_matrices(circuit_fn, X_tr, X_te):
    t0 = time.time()
    S_tr = np.array([circuit_fn(x) for x in X_tr])
    S_te = np.array([circuit_fn(x) for x in X_te])
    K_tr = np.abs(S_tr @ S_tr.conj().T) ** 2
    K_te = np.abs(S_te @ S_tr.conj().T) ** 2
    return K_tr, K_te, time.time() - t0

def evaluate_quantum_model(K_tr, K_te, name, el_time=0.0):
    clf = SVC(kernel='precomputed', random_state=42)
    clf.fit(K_tr, y_train)
    y_pred = clf.predict(K_te)
    y_score = clf.decision_function(K_te)
    m_off, s_off = offdiag_stats(K_tr)
    return {
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_score),
        'Mean Off-Diag': m_off,
        'Std Off-Diag': s_off,
        'Compute Time (s)': round(el_time, 2)
    }

# 1. Angle 8Q
@qml.qnode(dev8)
def circuit_angle_8(x):
    for i in range(8):
        qml.Hadamard(wires=i); qml.RY(x[i], wires=i)
    return qml.state()

# 2. Naive ZZ 8Q (2L)
@qml.qnode(dev8)
def circuit_naive_zz_8(x):
    for _ in range(2):
        for i in range(8):
            qml.Hadamard(wires=i); qml.RZ(2 * x[i], wires=i)
        for i in range(7):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
            qml.CNOT(wires=[i, i + 1])
    return qml.state()

# 3. Scaled ZZ 8Q (1L, scale=0.25)
@qml.qnode(dev8)
def circuit_scaled_zz_8(x):
    xs = x * 0.25
    for i in range(8):
        qml.Hadamard(wires=i); qml.RZ(2 * xs[i], wires=i)
    for i in range(7):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(2 * (np.pi - xs[i]) * (np.pi - xs[i + 1]), wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
    return qml.state()

# 4. Angle 8Q + CNOT (1L)
@qml.qnode(dev8)
def circuit_angle_cnot_1(x):
    for i in range(8):
        qml.Hadamard(wires=i); qml.RY(x[i], wires=i)
    for i in range(7):
        qml.CNOT(wires=[i, i + 1])
    qml.CNOT(wires=[7, 0])
    return qml.state()

# 5. 4Q ZZ + PCA
pca = PCA(n_components=4, random_state=42)
pca_tr = pca.fit_transform(X_train_q)
pca_te = pca.transform(X_test_q)
scaler_pca = MinMaxScaler(feature_range=(0, np.pi))
X_tr_pca = scaler_pca.fit_transform(pca_tr)
X_te_pca = scaler_pca.transform(pca_te)

@qml.qnode(dev4)
def circuit_zz_4_pca(x):
    for i in range(4):
        qml.Hadamard(wires=i); qml.RZ(2 * x[i], wires=i)
    for i in range(3):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
    return qml.state()

# 6. Dense Angle 4Q (All 8 Features on 4 Qubits)
@qml.qnode(dev4)
def circuit_dense_angle_4(x):
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RY(x[2 * i], wires=i)
        qml.RZ(x[2 * i + 1], wires=i)
    return qml.state()

print("Computing Gram matrices...")
K_tr_ang, K_te_ang, t_ang = compute_gram_matrices(circuit_angle_8, X_train_q, X_test_q)
K_tr_nzz, K_te_nzz, t_nzz = compute_gram_matrices(circuit_naive_zz_8, X_train_q, X_test_q)
K_tr_szz, K_te_szz, t_szz = compute_gram_matrices(circuit_scaled_zz_8, X_train_q, X_test_q)
K_tr_ac1, K_te_ac1, t_ac1 = compute_gram_matrices(circuit_angle_cnot_1, X_train_q, X_test_q)
K_tr_pca, K_te_pca, t_pca = compute_gram_matrices(circuit_zz_4_pca, X_tr_pca, X_te_pca)
K_tr_da, K_te_da, t_da = compute_gram_matrices(circuit_dense_angle_4, X_train_q, X_test_q)

q_models = [
    evaluate_quantum_model(K_tr_ang, K_te_ang, "QSVC: Angle 8Q (Separable)", t_ang),
    evaluate_quantum_model(K_tr_nzz, K_te_nzz, "QSVC: Naive ZZ 8Q (Concentrated)", t_nzz),
    evaluate_quantum_model(K_tr_szz, K_te_szz, "QSVC: Rescued ZZ 8Q (Scale=0.25)", t_szz),
    evaluate_quantum_model(K_tr_ac1, K_te_ac1, "QSVC: Angle 8Q + CNOT (Entangled)", t_ac1),
    evaluate_quantum_model(K_tr_pca, K_te_pca, "QSVC: 4Q ZZ + PCA (Compressed)", t_pca),
    evaluate_quantum_model(K_tr_da, K_te_da, "QSVC: 4Q Dense Angle (Best Quantum)", t_da)
]

q_df = pd.DataFrame(q_models)
q_df['Type'] = 'Quantum'
q_df = q_df[['Model', 'Accuracy', 'Balanced Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'Type']]

classic_df = pd.read_csv('classical_benchmark_results.csv')
classic_df['Type'] = 'Classical'

grand_comparison = pd.concat([classic_df, q_df], ignore_index=True).sort_values(by='F1-Score', ascending=False)
grand_comparison.to_csv('final_all_models_comparison.csv', index=False)
print("\n=== UPDATED FINAL COMPARISON: ALL MODELS RANKED BY F1-SCORE ===")
print(grand_comparison.round(4).to_string(index=False))

# Plot
plt.figure(figsize=(14, 7))
models_list = grand_comparison['Model']
f1_scores = grand_comparison['F1-Score']
accuracies = grand_comparison['Accuracy']
types = grand_comparison['Type']

x_pos = np.arange(len(models_list))
width = 0.38

plt.bar(x_pos - width/2, accuracies, width, label='Accuracy', color='#3498db', alpha=0.9)
plt.bar(x_pos + width/2, f1_scores, width, label='F1-Score', color='#e74c3c', alpha=0.9)

plt.ylabel('Score (0.0 - 1.0)', fontsize=12)
plt.title('Grand Comparison: Classical vs All Quantum Encodings (Pima Indians Diabetes)', fontsize=14, fontweight='bold')
plt.xticks(x_pos, models_list, rotation=35, ha='right', fontsize=10)
plt.legend(fontsize=11)
plt.ylim(0.0, 0.9)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('quantum_vs_classical_comparison.png', dpi=300)
print('Updated chart saved to quantum_vs_classical_comparison.png')
