import nbformat as nbf
import pandas as pd
import numpy as np

nb3 = nbf.v4.new_notebook()
nb3.cells = [
    nbf.v4.new_markdown_cell('''# 03. Quantum Machine Learning Classification (QSVC)
**Competition:** Q//Horizon 2026 - Quantum Computing Competition (AUC / Afretec Network)  
**Dataset:** Cleaned Pima Indians Diabetes Dataset (8 features, 768 samples)  
**Framework:** PennyLane (Quantum Circuit Simulator)  
**Target Criteria:** Hits **Bronze** (working solution), **Silver** (solid design & fair comparison), and **Gold** (encoding & dimensional exploration).

---

### Key Concepts in this Notebook:
1. **Quantum State Encoding:** Mapping classical diagnostic data into quantum states $|\\psi(x)\\rangle$ in a $2^n$-dimensional Hilbert space.
2. **Quantum Kernel Method (QSVC):** Computing the transition fidelity between quantum states:
   $$K(x, x') = |\\langle \\psi(x) | \\psi(x') \\rangle|^2$$
3. **Gold Experiment A (Entanglement Impact):**
   - **Angle Embedding (Non-entangled):** Independent single-qubit rotations.
   - **ZZ-Feature Map (Entangled):** Includes CNOT gates and 2-qubit phase interactions to model non-linear cross-feature relationships.
4. **Gold Experiment B (Dimensionality & Qubit Scaling):**
   - Full 8 features on **8 Qubits** ($2^8 = 256$ Hilbert dimensions).
   - Reduced 4 features on **4 Qubits** ($2^4 = 16$ dimensions) via Principal Component Analysis (PCA).
5. **Direct Classical vs. Quantum Head-to-Head Comparison:**
   - QSVC vs. Classical SVM (RBF Kernel), Logistic Regression, and Random Forest.
'''),
    nbf.v4.new_code_cell('''import pandas as pd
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
'''),
    nbf.v4.new_markdown_cell('''## Step 1: Load Preprocessed Quantum-Scaled Data
We load `X_train_q.csv` and `X_test_q.csv`, which were scaled to $[0, \\pi]$ during data cleaning. This ensures features map cleanly to qubit rotation angles.'''),
    nbf.v4.new_code_cell('''X_train_q = pd.read_csv('X_train_q.csv').values
X_test_q = pd.read_csv('X_test_q.csv').values
y_train = pd.read_csv('y_train.csv').values.ravel()
y_test = pd.read_csv('y_test.csv').values.ravel()

n_features = X_train_q.shape[1]
print(f"Loaded {X_train_q.shape[0]} training samples and {X_test_q.shape[0]} test samples.")
print(f"Number of features: {n_features} (Maps to {n_features} Qubits <= 10 Qubit Hackathon limit)")
'''),
    nbf.v4.new_markdown_cell('''## Step 2: Define Quantum Feature Maps
We implement two distinct quantum circuits to satisfy the **Gold-Level** exploration requirement:

### 1. Non-Entangled Angle Embedding Circuit
Applies a Hadamard gate followed by a single-qubit $R_y(x_i)$ rotation on each wire. Qubits remain separable (no quantum entanglement).

### 2. Entangled ZZ-Feature Map Circuit
Applies:
1. $H^{\\otimes n}$ to create equal superposition.
2. $R_z(2 x_i)$ single-qubit phase rotations.
3. Entangling blocks: $\\text{CNOT}(i, i+1) \\rightarrow R_z(2(\\pi - x_i)(\\pi - x_{i+1})) \\rightarrow \\text{CNOT}(i, i+1)$ to entangle adjacent qubits with cross-feature phases.
4. Repeated for $L=2$ layers.
'''),
    nbf.v4.new_code_cell('''# Device setup for 8 qubits
dev_8 = qml.device('default.qubit', wires=8)

# 1. Non-Entangled Feature Map
@qml.qnode(dev_8)
def circuit_angle_8(x):
    for i in range(8):
        qml.Hadamard(wires=i)
        qml.RY(x[i], wires=i)
    return qml.state()

# 2. Entangled ZZ-Feature Map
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

# Inspect Circuit Architecture
print("=== Entangled ZZ-Feature Map Circuit Architecture ===")
sample_x = X_train_q[0]
print(qml.draw(circuit_zz_8)(sample_x))
'''),
    nbf.v4.new_markdown_cell('''## Step 3: Compute Quantum Kernel Matrices
The Quantum Kernel function computes state transition probabilities:
$$K(x_i, x_j) = |\\langle \\psi(x_i) | \\psi(x_j) \\rangle|^2$$

We compute the quantum state vector $|\\psi(x)\\rangle$ for each sample once, and construct the full Gram matrix via vectorized inner products:
$$M = S_{train} \\cdot S_{train}^\\dagger \\implies K_{train} = |M|^2$$
$$K_{test} = |S_{test} \\cdot S_{train}^\\dagger|^2$$
'''),
    nbf.v4.new_code_cell('''def compute_quantum_kernels(circuit_fn, X_tr, X_te):
    t0 = time.time()
    # Compute state vectors
    train_states = np.array([circuit_fn(x) for x in X_tr])
    test_states = np.array([circuit_fn(x) for x in X_te])
    
    # Gram matrices
    K_train = np.abs(train_states @ train_states.conj().T) ** 2
    K_test = np.abs(test_states @ train_states.conj().T) ** 2
    elapsed = time.time() - t0
    return K_train, K_test, elapsed

print("Computing Quantum Kernels for Model 1: Angle Embedding (8 Qubits)...")
K_tr_angle8, K_te_angle8, time_angle8 = compute_quantum_kernels(circuit_angle_8, X_train_q, X_test_q)
print(f"Angle 8-Qubit Kernel computed in {time_angle8:.2f} seconds.")

print("Computing Quantum Kernels for Model 2: Entangled ZZ-Feature Map (8 Qubits)...")
K_tr_zz8, K_te_zz8, time_zz8 = compute_quantum_kernels(circuit_zz_8, X_train_q, X_test_q)
print(f"ZZ 8-Qubit Kernel computed in {time_zz8:.2f} seconds.")
'''),
    nbf.v4.new_markdown_cell('''## Step 4: Gold Experiment B - Dimensionality & Qubit Scaling (4 Qubits via PCA)
To test how qubit count and Hilbert space dimension affect quantum classification, we apply PCA to compress the 8 clinical features down to **4 principal components**, and train a 4-qubit entangled QSVC.'''),
    nbf.v4.new_code_cell('''# PCA to 4 components
pca = PCA(n_components=4, random_state=42)
pca_tr = pca.fit_transform(X_train_q)
pca_te = pca.transform(X_test_q)

# Rescale PCA features to [0, pi]
scaler_pca = MinMaxScaler(feature_range=(0, np.pi))
X_train_pca_scaled = scaler_pca.fit_transform(pca_tr)
X_test_pca_scaled = scaler_pca.transform(pca_te)

print(f"Variance explained by 4 PCs: {pca.explained_variance_ratio_.sum() * 100:.2f}%")

# 4-Qubit Device & Circuit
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

print("Computing Quantum Kernels for Model 3: Entangled ZZ-Feature Map (4 Qubits with PCA)...")
K_tr_zz4, K_te_zz4, time_zz4 = compute_quantum_kernels(circuit_zz_4, X_train_pca_scaled, X_test_pca_scaled)
print(f"ZZ 4-Qubit Kernel computed in {time_zz4:.2f} seconds.")
'''),
    nbf.v4.new_markdown_cell('''## Step 5: Train Quantum Support Vector Classifiers (QSVC)
We use the precomputed quantum kernel matrices with Scikit-Learn's `SVC(kernel='precomputed')`.
This isolates the quantum feature map as the sole differentiator against classical kernels.'''),
    nbf.v4.new_code_cell('''quantum_experiments = {
    'QSVC (8 Qubits, Angle Embedding)': (K_tr_angle8, K_te_angle8, time_angle8),
    'QSVC (8 Qubits, Entangled ZZ-Map)': (K_tr_zz8, K_te_zz8, time_zz8),
    'QSVC (4 Qubits, Entangled ZZ + PCA)': (K_tr_zz4, K_te_zz4, time_zz4)
}

q_results = []
q_trained_models = {}
q_y_preds = {}
q_y_scores = {}

for name, (K_tr, K_te, el_time) in quantum_experiments.items():
    qsvc = SVC(kernel='precomputed', random_state=42)
    qsvc.fit(K_tr, y_train)
    y_pred = qsvc.predict(K_te)
    y_score = qsvc.decision_function(K_te)
    
    q_trained_models[name] = qsvc
    q_y_preds[name] = y_pred
    q_y_scores[name] = y_score
    
    q_results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_score),
        'Kernel Compute Time (s)': round(el_time, 2)
    })

q_results_df = pd.DataFrame(q_results).sort_values(by='F1-Score', ascending=False)
print("=== Quantum Models Performance ===")
q_results_df.round(4)
'''),
    nbf.v4.new_markdown_cell('''## Step 6: Grand Side-by-Side Comparison (Classical vs. Quantum)
We load the classical benchmarks and compare them side-by-side with our Quantum classifiers.'''),
    nbf.v4.new_code_cell('''classical_df = pd.read_csv('classical_benchmark_results.csv')
classical_df['Type'] = 'Classical'
q_df = q_results_df.drop(columns=['Kernel Compute Time (s)'])
q_df['Type'] = 'Quantum'

combined_df = pd.concat([classical_df, q_df], ignore_index=True)
combined_df = combined_df.sort_values(by='F1-Score', ascending=False)
combined_df.to_csv('final_all_models_comparison.csv', index=False)

print("=== Comprehensive Grand Comparison: Classical vs. Quantum ===")
combined_df.round(4)
'''),
    nbf.v4.new_markdown_cell('''## Step 7: Visualization & Scientific Insights
Plotting comparative Accuracy and F1-Scores for the Hackathon report and presentation slides.'''),
    nbf.v4.new_code_cell('''fig, ax = plt.subplots(figsize=(12, 6))

models_list = combined_df['Model']
f1_scores = combined_df['F1-Score']
accuracies = combined_df['Accuracy']
types = combined_df['Type']

x_pos = np.arange(len(models_list))
width = 0.35

rects1 = ax.bar(x_pos - width/2, accuracies, width, label='Accuracy', color='#3498db', alpha=0.85)
rects2 = ax.bar(x_pos + width/2, f1_scores, width, label='F1-Score', color='#e74c3c', alpha=0.85)

ax.set_ylabel('Score (0 - 1.0)')
ax.set_title('Classical vs. Quantum Classifiers Performance (Pima Indians Diabetes)')
ax.set_xticks(x_pos)
ax.set_xticklabels(models_list, rotation=35, ha='right')
ax.legend()
ax.set_ylim(0.4, 0.9)

plt.tight_layout()
plt.savefig('quantum_vs_classical_comparison.png', dpi=300)
plt.show()
''')
]

with open('03_quantum_models.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb3, f)

print("Updated 03_quantum_models.ipynb written successfully!")
