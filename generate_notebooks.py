import nbformat as nbf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# 1. Clean and split data
feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
target_name = 'Outcome'
cols = feature_names + [target_name]
df_raw = pd.read_csv('pima-indians-diabetes.csv', names=cols)

invalid_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_clean = df_raw.copy()
df_clean[invalid_zeros] = df_clean[invalid_zeros].replace(0, np.nan)

X = df_clean[feature_names]
y = df_clean[target_name]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

imputer = SimpleImputer(strategy='median')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=feature_names)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=feature_names)

scaler_std = StandardScaler()
X_train_std = pd.DataFrame(scaler_std.fit_transform(X_train_imp), columns=feature_names)
X_test_std = pd.DataFrame(scaler_std.transform(X_test_imp), columns=feature_names)

scaler_q = MinMaxScaler(feature_range=(0, np.pi))
X_train_q = pd.DataFrame(scaler_q.fit_transform(X_train_imp), columns=feature_names)
X_test_q = pd.DataFrame(scaler_q.transform(X_test_imp), columns=feature_names)

# Save preprocessed partitions
X_train_imp.to_csv('X_train_unscaled.csv', index=False)
X_test_imp.to_csv('X_test_unscaled.csv', index=False)
X_train_std.to_csv('X_train_std.csv', index=False)
X_test_std.to_csv('X_test_std.csv', index=False)
X_train_q.to_csv('X_train_q.csv', index=False)
X_test_q.to_csv('X_test_q.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

# 2. Build Notebook 1: 01_data_cleaning_and_eda.ipynb
nb1 = nbf.v4.new_notebook()
nb1.cells = [
    nbf.v4.new_markdown_cell('# 01. Data Cleaning & Exploratory Data Analysis (EDA)\n'
                            '**Competition:** Q//Horizon 2026 - Quantum Computing Competition (AUC / Afretec Network)\n'
                            '**Dataset:** Pima Indians Diabetes Database (NIDDK)\n'
                            '**Goal:** Clean hidden missing values, examine distributions, and prepare leak-free train/test splits for both Classical and Quantum models.'),
    nbf.v4.new_code_cell('''import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline
'''),
    nbf.v4.new_markdown_cell('## Step 1: Load Raw Dataset & Define Feature Names\nThe raw dataset lacks header rows. We map the 8 clinical diagnostic features and the binary target outcome.'),
    nbf.v4.new_code_cell('''feature_names = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
]
target_name = 'Outcome'
cols = feature_names + [target_name]

df_raw = pd.read_csv('pima-indians-diabetes.csv', names=cols)
print(f"Raw dataset shape: {df_raw.shape}")
df_raw.head()
'''),
    nbf.v4.new_markdown_cell('## Step 2: Uncover Hidden Missing Values (Impossible Zeros)\nIn physiological measurements, a living person cannot have `0` blood pressure, `0` glucose, or `0` BMI. Notice how zeros were used as placeholders for unrecorded lab values:'),
    nbf.v4.new_code_cell('''zero_summary = pd.DataFrame({
    'Zero Count': (df_raw == 0).sum(),
    'Zero Percentage (%)': ((df_raw == 0).sum() / len(df_raw) * 100).round(2)
})
print("=== Zero Values Analysis ===")
print(zero_summary)
'''),
    nbf.v4.new_markdown_cell('## Step 3: Clean Impossible Zeros & Stratified Train/Test Split\n- `Pregnancies = 0` is medically valid and preserved.\n- The 5 impossible zero features (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) are converted to `np.nan`.\n- We perform a **Stratified 80/20 train/test split** BEFORE imputation to prevent data leakage.'),
    nbf.v4.new_code_cell('''invalid_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_clean = df_raw.copy()
df_clean[invalid_zeros] = df_clean[invalid_zeros].replace(0, np.nan)

X = df_clean[feature_names]
y = df_clean[target_name]

# Stratified Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")
'''),
    nbf.v4.new_markdown_cell('## Step 4: Robust Median Imputation & Dual Scaling\n- **Median Imputation**: Robust to extreme outliers in skewed features (e.g. Insulin).\n- **StandardScaler**: Scaled to zero mean, unit variance for Classical Models (Logistic Regression, SVC, KNN).\n- **MinMaxScaler [0, pi]**: Scaled to rotational angles for Quantum Feature Maps (ZZFeatureMap / AngleEmbedding).'),
    nbf.v4.new_code_cell('''# Imputation
imputer = SimpleImputer(strategy='median')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=feature_names)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=feature_names)

# Classical Scaling
scaler_std = StandardScaler()
X_train_std = pd.DataFrame(scaler_std.fit_transform(X_train_imp), columns=feature_names)
X_test_std = pd.DataFrame(scaler_std.transform(X_test_imp), columns=feature_names)

# Quantum Scaling [0, pi]
scaler_q = MinMaxScaler(feature_range=(0, np.pi))
X_train_q = pd.DataFrame(scaler_q.fit_transform(X_train_imp), columns=feature_names)
X_test_q = pd.DataFrame(scaler_q.transform(X_test_imp), columns=feature_names)

print("Cleaned Train Summary (Imputed):")
X_train_imp.describe().round(2)
'''),
    nbf.v4.new_markdown_cell('## Step 5: Save Clean Splits\nBoth classical and quantum notebooks will load these exact files to guarantee fair comparison.'),
    nbf.v4.new_code_cell('''X_train_std.to_csv('X_train_std.csv', index=False)
X_test_std.to_csv('X_test_std.csv', index=False)
X_train_q.to_csv('X_train_q.csv', index=False)
X_test_q.to_csv('X_test_q.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)
print("All preprocessed files saved successfully!")
''')
]

with open('01_data_cleaning_and_eda.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb1, f)

# 3. Build Notebook 2: 02_classical_models.ipynb
nb2 = nbf.v4.new_notebook()
nb2.cells = [
    nbf.v4.new_markdown_cell('# 02. Classical Classification Models & Benchmarking\n'
                            '**Competition:** Q//Horizon 2026 - Quantum Computing Competition (AUC / Afretec Network)\n'
                            '**Dataset:** Preprocessed Pima Indians Diabetes Dataset\n'
                            '**Goal:** Train and evaluate multiple classical classification baselines, specifically highlighting Support Vector Classifier (RBF) as the direct classical analogue to Quantum SVC.'),
    nbf.v4.new_code_cell('''import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline
'''),
    nbf.v4.new_markdown_cell('## Step 1: Load Preprocessed Standardized Splits'),
    nbf.v4.new_code_cell('''X_train = pd.read_csv('X_train_std.csv')
X_test = pd.read_csv('X_test_std.csv')
y_train = pd.read_csv('y_train.csv').values.ravel()
y_test = pd.read_csv('y_test.csv').values.ravel()

print(f"X_train shape: {X_train.shape}, y_train samples: {len(y_train)}")
print(f"X_test shape:  {X_test.shape}, y_test samples:  {len(y_test)}")
'''),
    nbf.v4.new_markdown_cell('## Step 2: Initialize Classical Classification Models\n'
                            'We train a diverse collection of classifiers:\n'
                            '1. **Logistic Regression**: Interpretable linear classifier.\n'
                            '2. **Support Vector Classifier (RBF)**: **Primary Baseline** — classical kernel method projecting data to high dimensions.\n'
                            '3. **Support Vector Classifier (Linear)**: Linear hyperplane margin maximizer.\n'
                            '4. **Random Forest Classifier**: Non-linear ensemble of decision trees.\n'
                            '5. **Gradient Boosting Classifier**: Sequential boosting ensemble.\n'
                            '6. **K-Nearest Neighbors**: Instance-based distance metric classifier.'),
    nbf.v4.new_code_cell('''models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'SVC (RBF Kernel)': SVC(kernel='rbf', probability=True, random_state=42),
    'SVC (Linear Kernel)': SVC(kernel='linear', probability=True, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
}
'''),
    nbf.v4.new_markdown_cell('## Step 3: Train Models & Compute Comprehensive Metrics\n'
                            'Because the dataset has class imbalance (~65% healthy, ~35% diabetic), evaluating **Accuracy alone is insufficient**. We record:\n'
                            '- **Accuracy**\n'
                            '- **Balanced Accuracy**\n'
                            '- **Precision**\n'
                            '- **Recall** (Sensitivity: critical in medical diagnosis to avoid false negatives)\n'
                            '- **F1-Score** (harmonic mean of precision & recall)\n'
                            '- **ROC-AUC** (discriminative ability across all thresholds)'),
    nbf.v4.new_code_cell('''results = []
trained_models = {}
y_preds = {}
y_probas = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    trained_models[name] = model
    y_preds[name] = y_pred
    y_probas[name] = y_proba
    
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_proba)
    })

results_df = pd.DataFrame(results).sort_values(by='F1-Score', ascending=False)
results_df.to_csv('classical_benchmark_results.csv', index=False)
print("=== Classical Models Performance Benchmark ===")
results_df.round(4)
'''),
    nbf.v4.new_markdown_cell('## Step 4: Visual Comparison of ROC Curves'),
    nbf.v4.new_code_cell('''plt.figure(figsize=(10, 7))
for name in models.keys():
    fpr, tpr, _ = roc_curve(y_test, y_probas[name])
    auc = roc_auc_score(y_test, y_probas[name])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], 'k--', label='Random Chance (AUC = 0.500)')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Recall / Sensitivity)')
plt.title('ROC Curves - Classical Classification Models')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('classical_roc_curves.png', dpi=300)
plt.show()
'''),
    nbf.v4.new_markdown_cell('## Step 5: Confusion Matrices\nExamine how each model trades off false positives versus false negatives.'),
    nbf.v4.new_code_cell('''fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for idx, (name, y_pred) in enumerate(y_preds.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
    axes[idx].set_title(f"{name}")
    axes[idx].set_xlabel('Predicted Label')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xticklabels(['Healthy (0)', 'Diabetic (1)'])
    axes[idx].set_yticklabels(['Healthy (0)', 'Diabetic (1)'])

plt.tight_layout()
plt.savefig('classical_confusion_matrices.png', dpi=300)
plt.show()
''')
]

with open('02_classical_models.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb2, f)

print("SUCCESS: Both notebooks and clean data files created successfully!")
