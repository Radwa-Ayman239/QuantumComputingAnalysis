import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

nb.cells = [
    nbf.v4.new_markdown_cell("""# 03. Quantum Machine Learning Classification & Encoding Exploration
**Competition:** Q//Horizon 2026 — Quantum Computing Competition (AUC / Afretec Network)  
**Dataset:** Pima Indians Diabetes Dataset (8 clinical features, 768 samples)  
**Framework:** PennyLane Simulator (keeping all circuits $\\le 10$ qubits)  
**Target Criteria:** Complete **Bronze** (working model), **Silver** (fair comparison), and **Gold** (deep encoding exploration, circuit variations, and scientific insights).

---

### Key Questions Addressed in this Notebook:
1. **Can a quantum model classify real-world medical data?**
2. **Why does the naive 8-qubit entangled ZZ feature map collapse (Quantum Kernel Concentration)?**
3. **Experiment 1 (Feature Scaling Sweep):** How does tuning the rotation scale ($s \\in [0.05, 0.1, 0.25, 0.5, 1.0]$) rescue the 8-qubit entangled model?
4. **Experiment 2 (Angle Embedding + CNOT):** Does adding entanglement help once the kernel is already well-scaled?
5. **Experiment 3 (Dense Angle Encoding on 4 Qubits):** How does packing 8 features into 4 qubits ($RY$ and $RZ$ rotations) compare to classical dimensionality reduction (PCA + 4-qubit ZZ)?
"""),
    nbf.v4.new_code_cell("""import pandas as pd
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

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline

print(f"PennyLane version: {qml.__version__}")
"""),
    nbf.v4.new_markdown_cell("""## Step 1: Load Preprocessed Partitions
We load `X_train_q.csv` and `X_test_q.csv`, which were pre-scaled to $[0, \\pi]$ during data cleaning.
The partition is identical to the classical notebook (ensuring the **Fair Comparison** rubric)."""),
    nbf.v4.new_code_cell("""X_train_q = pd.read_csv('X_train_q.csv').values
X_test_q = pd.read_csv('X_test_q.csv').values
y_train = pd.read_csv('y_train.csv').values.ravel()
y_test = pd.read_csv('y_test.csv').values.ravel()

print(f"Training samples: {X_train_q.shape[0]}, Testing samples: {X_test_q.shape[0]}")
print(f"Feature count: {X_train_q.shape[1]} clinical variables")
"""),
    nbf.v4.new_markdown_cell("""## Step 2: Evaluation & Diagnostic Helpers
We define helper functions to compute Gram matrices, calculate off-diagonal concentration metrics, and evaluate classifiers."""),
    nbf.v4.new_code_cell("""dev8 = qml.device('default.qubit', wires=8)
dev4 = qml.device('default.qubit', wires=4)

def offdiag_stats(K):
    \"\"\"Calculates mean and standard deviation of off-diagonal kernel entries.\"\"\"
    m = ~np.eye(len(K), dtype=bool)
    return float(K[m].mean()), float(K[m].std())

def compute_gram_matrices(circuit_fn, X_tr, X_te):
    \"\"\"Computes training and testing Gram matrices via state overlap.\"\"\"
    t0 = time.time()
    S_tr = np.array([circuit_fn(x) for x in X_tr])
    S_te = np.array([circuit_fn(x) for x in X_te])
    K_tr = np.abs(S_tr @ S_tr.conj().T) ** 2
    K_te = np.abs(S_te @ S_tr.conj().T) ** 2
    el_time = time.time() - t0
    return K_tr, K_te, el_time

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
"""),
    nbf.v4.new_markdown_cell("""## Step 3: Baseline Quantum Models (Angle vs Naive ZZ)
1. **Angle Embedding (8Q):** $H^{\\otimes 8} \\to RY(x_i)$ (Independent, separable).
2. **Naive ZZ-Feature Map (8Q, 2 Layers):** $H^{\\otimes 8} \\to RZ(2x_i) \\to \\text{CNOT} \\to RZ(2(\\pi - x_i)(\\pi - x_{i+1})) \\to \\text{CNOT}$ repeated twice.
"""),
    nbf.v4.new_code_cell("""@qml.qnode(dev8)
def circuit_angle_8(x):
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    return qml.state()

@qml.qnode(dev8)
def circuit_naive_zz_8(x):
    for layer in range(2):
        for i in range(8):
            qml.Hadamard(wires=i)
            qml.RZ(2 * x[i], wires=i)
        for i in range(7):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
            qml.CNOT(wires=[i, i + 1])
    return qml.state()

K_tr_ang, K_te_ang, t_ang = compute_gram_matrices(circuit_angle_8, X_train_q, X_test_q)
K_tr_nzz, K_te_nzz, t_nzz = compute_gram_matrices(circuit_naive_zz_8, X_train_q, X_test_q)

base_res = [
    evaluate_quantum_model(K_tr_ang, K_te_ang, "QSVC (Angle 8Q, Separable)", t_ang),
    evaluate_quantum_model(K_tr_nzz, K_te_nzz, "QSVC (Naive ZZ 8Q, 2L - Concentrated)", t_nzz)
]
pd.DataFrame(base_res)
"""),
    nbf.v4.new_markdown_cell("""## Step 4: EXPERIMENT 1 — ZZ Map Feature Scaling Sweep
We sweep the scale factor $s \\in [0.05, 0.10, 0.25, 0.50, 1.00]$ on 1-layer and 2-layer ZZ circuits.
This tests the hypothesis that **scaling down rotation angles cures quantum kernel concentration** by eliminating $2\\pi$ phase wrapping."""),
    nbf.v4.new_code_cell("""scales = [0.05, 0.10, 0.25, 0.50, 1.00]

def make_zz_sweep_circuit(scale, layers=1):
    @qml.qnode(dev8)
    def circ(x):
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
    return circ

sweep_results = []
for layers in [1, 2]:
    for s in scales:
        c_fn = make_zz_sweep_circuit(s, layers=layers)
        K_tr, K_te, el = compute_gram_matrices(c_fn, X_train_q, X_test_q)
        r = evaluate_quantum_model(K_tr, K_te, f"ZZ 8Q ({layers}L, scale={s})", el)
        r['Scale'] = s
        r['Layers'] = layers
        sweep_results.append(r)

sweep_df = pd.DataFrame(sweep_results)
print("=== ZZ Feature Scaling Sweep Results ===")
sweep_df[['Model', 'Accuracy', 'Recall', 'F1-Score', 'ROC-AUC', 'Mean Off-Diag']].round(4)
"""),
    nbf.v4.new_markdown_cell("""### Visualizing the Quantum Kernel Concentration Phase Transition
Notice how as scale increases toward 1.0, the mean off-diagonal similarity collapses toward 0, causing the F1-score to drop."""),
    nbf.v4.new_code_cell("""fig, ax1 = plt.subplots(figsize=(10, 5))

df1 = sweep_df[sweep_df['Layers'] == 1]

color = '#1f77b4'
ax1.set_xlabel('Feature Scaling Factor', fontsize=12)
ax1.set_ylabel('Mean Off-Diagonal Kernel Value', color=color, fontsize=12)
ax1.plot(df1['Scale'], df1['Mean Off-Diag'], marker='o', linewidth=2.5, color=color, label='Mean Off-Diagonal (Overlap)')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = '#e74c3c'
ax2.set_ylabel('Test F1-Score', color=color, fontsize=12)
ax2.plot(df1['Scale'], df1['F1-Score'], marker='s', linewidth=2.5, linestyle='--', color=color, label='F1-Score')
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Quantum Kernel Concentration & Performance vs. Feature Scale (1-Layer ZZ 8Q)', fontsize=13, fontweight='bold')
fig.tight_layout()
plt.savefig('zz_scaling_sweep_curve.png', dpi=300)
plt.show()
"""),
    nbf.v4.new_markdown_cell("""## Step 5: EXPERIMENT 2 — Angle Embedding + CNOT Layer
Does entanglement help once the kernel is already well-scaled?
We augment the stable Angle Embedding circuit with a CNOT entangling ladder."""),
    nbf.v4.new_code_cell("""@qml.qnode(dev8)
def circuit_angle_cnot_1(x):
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    for i in range(7):
        qml.CNOT(wires=[i, i + 1])
    qml.CNOT(wires=[7, 0])
    return qml.state()

@qml.qnode(dev8)
def circuit_angle_cnot_2(x):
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

K_tr_ac1, K_te_ac1, t_ac1 = compute_gram_matrices(circuit_angle_cnot_1, X_train_q, X_test_q)
K_tr_ac2, K_te_ac2, t_ac2 = compute_gram_matrices(circuit_angle_cnot_2, X_train_q, X_test_q)

exp2_res = [
    evaluate_quantum_model(K_tr_ang, K_te_ang, "Angle 8Q (No CNOT - Separable)", t_ang),
    evaluate_quantum_model(K_tr_ac1, K_te_ac1, "Angle 8Q + CNOT (1 Layer)", t_ac1),
    evaluate_quantum_model(K_tr_ac2, K_te_ac2, "Angle 8Q + CNOT (2 Layers)", t_ac2)
]
pd.DataFrame(exp2_res)[['Model', 'Accuracy', 'Recall', 'F1-Score', 'ROC-AUC', 'Mean Off-Diag']].round(4)
"""),
    nbf.v4.new_markdown_cell("""## Step 6: EXPERIMENT 3 — Dense Angle Encoding on 4 Qubits vs 4-Qubit ZZ + PCA
In standard angle encoding, 1 qubit stores 1 feature.
In **Dense Angle Encoding**, we pack **2 features per qubit** using non-commuting rotations ($RY(x_{2i})$ and $RZ(x_{2i+1})$).
This allows all 8 clinical features to fit onto **4 qubits without losing information via PCA**!"""),
    nbf.v4.new_code_cell("""# 1. Classical PCA -> 4-Qubit ZZ
pca = PCA(n_components=4, random_state=42)
pca_tr = pca.fit_transform(X_train_q)
pca_te = pca.transform(X_test_q)
scaler_pca = MinMaxScaler(feature_range=(0, np.pi))
X_tr_pca = scaler_pca.fit_transform(pca_tr)
X_te_pca = scaler_pca.transform(pca_te)

@qml.qnode(dev4)
def circuit_zz_4_pca(x):
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RZ(2 * x[i], wires=i)
    for i in range(3):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]), wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
    return qml.state()

# 2. Dense Angle Encoding (4 Qubits, All 8 Features Preserved)
@qml.qnode(dev4)
def circuit_dense_angle_4(x):
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RY(x[2 * i], wires=i)
        qml.RZ(x[2 * i + 1], wires=i)
    return qml.state()

@qml.qnode(dev4)
def circuit_dense_angle_cnot_4(x):
    for i in range(4):
        qml.Hadamard(wires=i)
        qml.RY(x[2 * i], wires=i)
        qml.RZ(x[2 * i + 1], wires=i)
    for i in range(3):
        qml.CNOT(wires=[i, i + 1])
    qml.CNOT(wires=[3, 0])
    return qml.state()

K_tr_pca, K_te_pca, t_pca = compute_gram_matrices(circuit_zz_4_pca, X_tr_pca, X_te_pca)
K_tr_da, K_te_da, t_da = compute_gram_matrices(circuit_dense_angle_4, X_train_q, X_test_q)
K_tr_dac, K_te_dac, t_dac = compute_gram_matrices(circuit_dense_angle_cnot_4, X_train_q, X_test_q)

exp3_res = [
    evaluate_quantum_model(K_tr_pca, K_te_pca, "4Q ZZ-Map + PCA (Compressed Data)", t_pca),
    evaluate_quantum_model(K_tr_da, K_te_da, "4Q Dense Angle (Separable - All 8 Features)", t_da),
    evaluate_quantum_model(K_tr_dac, K_te_dac, "4Q Dense Angle + CNOT (Entangled - All 8 Features)", t_dac)
]
pd.DataFrame(exp3_res)[['Model', 'Accuracy', 'Recall', 'F1-Score', 'ROC-AUC', 'Mean Off-Diag']].round(4)
"""),
    nbf.v4.new_markdown_cell("""## Step 7: Grand Comparison — Classical vs All Quantum Encodings
We compile the best representative from every quantum encoding and compare them against our classical baselines."""),
    nbf.v4.new_code_cell("""classical_df = pd.read_csv('classical_benchmark_results.csv')
classical_df['Type'] = 'Classical'

best_quantum_models = [
    evaluate_quantum_model(K_tr_ang, K_te_ang, "QSVC: Angle 8Q (Separable)"),
    evaluate_quantum_model(K_tr_nzz, K_te_nzz, "QSVC: Naive ZZ 8Q (Concentrated)"),
    sweep_df[(sweep_df['Layers'] == 1) & (sweep_df['Scale'] == 0.25)].to_dict('records')[0],
    evaluate_quantum_model(K_tr_ac1, K_te_ac1, "QSVC: Angle 8Q + CNOT"),
    evaluate_quantum_model(K_tr_pca, K_te_pca, "QSVC: 4Q ZZ + PCA"),
    evaluate_quantum_model(K_tr_da, K_te_da, "QSVC: 4Q Dense Angle (Best Quantum)")
]

q_summary_df = pd.DataFrame(best_quantum_models)
q_summary_df['Type'] = 'Quantum'
q_summary_df = q_summary_df[['Model', 'Accuracy', 'Balanced Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'Type']]

grand_comparison = pd.concat([classical_df, q_summary_df], ignore_index=True).sort_values(by='F1-Score', ascending=False)
grand_comparison.to_csv('final_all_models_comparison.csv', index=False)

print("=== FINAL GRAND COMPARISON: ALL MODELS RANKED BY F1-SCORE ===")
grand_comparison.round(4)
"""),
    nbf.v4.new_markdown_cell("""## Step 8: Visualization for Hackathon Slides & Report"""),
    nbf.v4.new_code_cell("""plt.figure(figsize=(14, 7))

models_list = grand_comparison['Model']
f1_scores = grand_comparison['F1-Score']
accuracies = grand_comparison['Accuracy']
types = grand_comparison['Type']

colors = ['#2980b9' if t == 'Classical' else '#27ae60' for t in types]

x_pos = np.arange(len(models_list))
width = 0.38

plt.bar(x_pos - width/2, accuracies, width, label='Accuracy', color='#3498db', alpha=0.9)
plt.bar(x_pos + width/2, f1_scores, width, label='F1-Score', color='#e74c3c', alpha=0.9)

plt.ylabel('Score (0.0 - 1.0)', fontsize=12)
plt.title('Grand Comparison: Classical vs Quantum Classifiers (Pima Indians Diabetes)', fontsize=14, fontweight='bold')
plt.xticks(x_pos, models_list, rotation=35, ha='right', fontsize=10)
plt.legend(fontsize=11)
plt.ylim(0.0, 0.9)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('quantum_vs_classical_comparison.png', dpi=300)
plt.show()
print("Saved final visualization: quantum_vs_classical_comparison.png")
""")
]

with open('E:/QuantumComputing/QuantumComputingAnalysis/03_quantum_models.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("03_quantum_models.ipynb updated successfully!")
