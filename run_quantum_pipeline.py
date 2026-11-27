import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pennylane as qml
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
import time

# 1. Load data
X_train_q = pd.read_csv('X_train_q.csv').values
X_test_q = pd.read_csv('X_test_q.csv').values
y_train = pd.read_csv('y_train.csv').values.ravel()
y_test = pd.read_csv('y_test.csv').values.ravel()

# 2. Devices and circuits
dev_8 = qml.device('default.qubit', wires=8)

@qml.qnode(dev_8)
def circuit_angle_8(x):
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    return qml.state()

@qml.qnode(dev_8)
def circuit_zz_8(x):
    for layer in range(2):
        for i in range(8):
            qml.Hadamard(wires=i)
            qml.RZ(2 * x[i], wires=i)
        for i in range(7):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
            qml.CNOT(wires=[i, i + 1])
    return qml.state()

def compute_quantum_kernels(circuit_fn, X_tr, X_te):
    t0 = time.time()
    train_states = np.array([circuit_fn(x) for x in X_tr])
    test_states = np.array([circuit_fn(x) for x in X_te])
    K_train = np.abs(train_states @ train_states.conj().T) ** 2
    K_test = np.abs(test_states @ train_states.conj().T) ** 2
    return K_train, K_test, time.time() - t0

print('Computing 8-qubit Angle Kernel...')
K_tr_angle8, K_te_angle8, t_angle8 = compute_quantum_kernels(circuit_angle_8, X_train_q, X_test_q)
print(f'Angle 8 done in {t_angle8:.2f}s')

print('Computing 8-qubit ZZ Kernel...')
K_tr_zz8, K_te_zz8, t_zz8 = compute_quantum_kernels(circuit_zz_8, X_train_q, X_test_q)
print(f'ZZ 8 done in {t_zz8:.2f}s')

# PCA 4
pca = PCA(n_components=4, random_state=42)
pca_tr = pca.fit_transform(X_train_q)
pca_te = pca.transform(X_test_q)

scaler_pca = MinMaxScaler(feature_range=(0, np.pi))
X_tr_pca = scaler_pca.fit_transform(pca_tr)
X_te_pca = scaler_pca.transform(pca_te)

dev_4 = qml.device('default.qubit', wires=4)
@qml.qnode(dev_4)
def circuit_zz_4(x):
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RZ(2 * x[i], wires=i)
    for i in range(3):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
    return qml.state()

print('Computing 4-qubit ZZ Kernel...')
K_tr_zz4, K_te_zz4, t_zz4 = compute_quantum_kernels(circuit_zz_4, X_tr_pca, X_te_pca)
print(f'ZZ 4 done in {t_zz4:.2f}s')

experiments = {
    'QSVC (8 Qubits, Angle Embedding)': (K_tr_angle8, K_te_angle8, t_angle8),
    'QSVC (8 Qubits, Entangled ZZ-Map)': (K_tr_zz8, K_te_zz8, t_zz8),
    'QSVC (4 Qubits, Entangled ZZ + PCA)': (K_tr_zz4, K_te_zz4, t_zz4)
}

res = []
for name, (K_tr, K_te, el_time) in experiments.items():
    clf = SVC(kernel='precomputed', random_state=42)
    clf.fit(K_tr, y_train)
    y_pred = clf.predict(K_te)
    y_score = clf.decision_function(K_te)
    res.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_score),
        'Type': 'Quantum'
    })

df_res = pd.DataFrame(res)

# Merge with classical
classic = pd.read_csv('classical_benchmark_results.csv')
classic['Type'] = 'Classical'

all_df = pd.concat([classic, df_res], ignore_index=True).sort_values(by='F1-Score', ascending=False)
all_df.to_csv('final_all_models_comparison.csv', index=False)
print('\n=== ALL MODELS RANKED BY F1-SCORE ===')
print(all_df.round(4).to_string(index=False))

# Plot comparison
plt.figure(figsize=(12, 6))
models_list = all_df['Model']
f1_scores = all_df['F1-Score']
accuracies = all_df['Accuracy']
types = all_df['Type']

x_pos = np.arange(len(models_list))
width = 0.35

plt.bar(x_pos - width/2, accuracies, width, label='Accuracy', color='#3498db', alpha=0.9)
plt.bar(x_pos + width/2, f1_scores, width, label='F1-Score', color='#e74c3c', alpha=0.9)

plt.ylabel('Score (0.0 - 1.0)', fontsize=12)
plt.title('Performance Comparison: Classical vs. Quantum Classifiers (Pima Indians Diabetes)', fontsize=14, fontweight='bold')
plt.xticks(x_pos, models_list, rotation=30, ha='right', fontsize=10)
plt.legend(fontsize=11)
plt.ylim(0.4, 0.9)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('quantum_vs_classical_comparison.png', dpi=300)
print('Comparison figure saved as quantum_vs_classical_comparison.png')
