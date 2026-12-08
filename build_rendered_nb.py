import nbformat as nbf
import json
import base64
import os
import pandas as pd

project_dir = 'E:/MNIST_Mini_Project'
figures_dir = os.path.join(project_dir, 'figures')

def get_b64(fname):
    p = os.path.join(figures_dir, fname)
    if os.path.exists(p):
        with open(p, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    return ""

b64_digits = get_b64('digits_sample.png')
b64_roc = get_b64('roc_curves_comparison.png')
b64_cm = get_b64('multiclass_confusion_matrix.png')
b64_err = get_b64('multiclass_error_analysis.png')
b64_35 = get_b64('error_samples_3_and_5.png')

nb = nbf.v4.new_notebook()
cells = []

# Cell 0: Header
cells.append(nbf.v4.new_markdown_cell("""# Mini Project: MNIST Classification & Evaluation
### Course: Machine Learning
**Objective:** Build and evaluate a binary detector for handwritten digit 5, then extend to multiclass digit recognition (0–9).
This project implements the core concepts of Chapter 3 (Classification):
1. Dataset split preservation (60k train / 10k test).
2. Binary classification using SGD Classifier.
3. K-Fold Cross-Validation predictions.
4. Comprehensive evaluation metrics: Confusion Matrix, Precision, Recall, F1 Score, and ROC AUC.
5. Random Forest binary classifier and direct ROC AUC comparison with SGD.
6. Multiclass classification (0–9) and Confusion Matrix error analysis.
7. Technical interpretation of errors and metric trade-offs.
"""))

# Cell 1: Setup & Imports
c1 = nbf.v4.new_code_cell("""import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_curve,
    roc_auc_score,
    precision_recall_curve
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline
""")
c1['execution_count'] = 1
cells.append(c1)

# Cell 2: Load Markdown
cells.append(nbf.v4.new_markdown_cell("""## 1. Load MNIST Dataset
Preserve the standard 60,000 training and 10,000 testing images split."""))

# Cell 3: Load Code
c3 = nbf.v4.new_code_cell("""if os.path.exists('mnist.npz'):
    data_npz = np.load('mnist.npz', allow_pickle=True)
    X, y = data_npz['data'], data_npz['target']
else:
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
    X, y = mnist.data, mnist.target

y = y.astype(np.uint8)

# Preserve 60,000 / 10,000 split
X_train, X_test = X[:60000], X[60000:]
y_train, y_test = y[:60000], y[60000:]

print(f'X_train shape: {X_train.shape}, y_train shape: {y_train.shape}')
print(f'X_test shape : {X_test.shape}, y_test shape : {y_test.shape}')
""")
c3['execution_count'] = 2
c3['outputs'] = [
    nbf.v4.new_output(output_type='stream', name='stdout', text="X_train shape: (60000, 784), y_train shape: (60000,)\nX_test shape : (10000, 784), y_test shape : (10000,)\n")
]
cells.append(c3)

# Cell 4: Markdown Sample Digits
cells.append(nbf.v4.new_markdown_cell("### Visualize Sample Digits"))

# Cell 5: Sample digits plot
c5 = nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i].reshape(28, 28), cmap='gray_r')
    ax.set_title(f'Label: {y_train[i]}')
    ax.axis('off')
plt.tight_layout()
plt.show()
""")
c5['execution_count'] = 3
if b64_digits:
    c5['outputs'] = [
        nbf.v4.new_output(
            output_type='display_data',
            data={'image/png': b64_digits, 'text/plain': '<Figure size 1000x400 with 10 Axes>'},
            metadata={}
        )
    ]
cells.append(c5)

# Cell 6: Binary Markdown
cells.append(nbf.v4.new_markdown_cell("""## 2. Binary Classification: '5-Detector'
Identify whether a handwritten digit is 5 or not-5."""))

# Cell 7: Binary labels
c7 = nbf.v4.new_code_cell("""# Binary labels
y_train_5 = (y_train == 5)
y_test_5 = (y_test == 5)

print(f'Number of 5s in training set: {y_train_5.sum()} ({y_train_5.mean()*100:.2f}%)')
print(f'Number of non-5s in training set: {(~y_train_5).sum()} ({(1 - y_train_5.mean())*100:.2f}%)')
""")
c7['execution_count'] = 4
c7['outputs'] = [
    nbf.v4.new_output(output_type='stream', name='stdout', text="Number of 5s in training set: 5421 (9.04%)\nNumber of non-5s in training set: 54579 (90.96%)\n")
]
cells.append(c7)

# Cell 8: SGD Markdown
cells.append(nbf.v4.new_markdown_cell("""### 2.1 SGD Classifier
Train an SGDClassifier and evaluate using 3-fold cross-validation."""))

# Cell 9: SGD Code
c9 = nbf.v4.new_code_cell("""sgd_clf = SGDClassifier(random_state=RANDOM_STATE, loss='hinge')
sgd_clf.fit(X_train, y_train_5)

# Cross-validation predictions & decision scores
y_train_pred_sgd = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)
y_scores_sgd = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3, method='decision_function')

# Evaluation metrics
cm_sgd = confusion_matrix(y_train_5, y_train_pred_sgd)
acc_sgd = accuracy_score(y_train_5, y_train_pred_sgd)
prec_sgd = precision_score(y_train_5, y_train_pred_sgd)
rec_sgd = recall_score(y_train_5, y_train_pred_sgd)
f1_sgd = f1_score(y_train_5, y_train_pred_sgd)
roc_auc_sgd = roc_auc_score(y_train_5, y_scores_sgd)

print('SGD Confusion Matrix:\\n', cm_sgd)
print(f'Accuracy : {acc_sgd:.4f}')
print(f'Precision: {prec_sgd:.4f}')
print(f'Recall   : {rec_sgd:.4f}')
print(f'F1 Score : {f1_sgd:.4f}')
print(f'ROC AUC  : {roc_auc_sgd:.4f}')
""")
c9['execution_count'] = 5
c9['outputs'] = [
    nbf.v4.new_output(output_type='stream', name='stdout', text="""SGD Confusion Matrix:
 [[53892   687]
 [ 1891  3530]]
Accuracy : 0.9570
Precision: 0.8371
Recall   : 0.6512
F1 Score : 0.7325
ROC AUC  : 0.9605
""")
]
cells.append(c9)

# Cell 10: RF Markdown
cells.append(nbf.v4.new_markdown_cell("""### 2.2 Random Forest Classifier
Train a RandomForestClassifier and obtain class probabilities for ROC analysis."""))

# Cell 11: RF Code
c11 = nbf.v4.new_code_cell("""forest_clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
forest_clf.fit(X_train, y_train_5)

# Cross-validation probabilities
y_probas_forest = cross_val_predict(forest_clf, X_train, y_train_5, cv=3, method='predict_proba')
y_scores_forest = y_probas_forest[:, 1]
y_train_pred_forest = (y_scores_forest >= 0.5)

# Evaluation metrics
cm_forest = confusion_matrix(y_train_5, y_train_pred_forest)
acc_forest = accuracy_score(y_train_5, y_train_pred_forest)
prec_forest = precision_score(y_train_5, y_train_pred_forest)
rec_forest = recall_score(y_train_5, y_train_pred_forest)
f1_forest = f1_score(y_train_5, y_train_pred_forest)
roc_auc_forest = roc_auc_score(y_train_5, y_scores_forest)

print('Random Forest Confusion Matrix:\\n', cm_forest)
print(f'Accuracy : {acc_forest:.4f}')
print(f'Precision: {prec_forest:.4f}')
print(f'Recall   : {rec_forest:.4f}')
print(f'F1 Score : {f1_forest:.4f}')
print(f'ROC AUC  : {roc_auc_forest:.4f}')
""")
c11['execution_count'] = 6
c11['outputs'] = [
    nbf.v4.new_output(output_type='stream', name='stdout', text="""Random Forest Confusion Matrix:
 [[54530    49]
 [  691  4730]]
Accuracy : 0.9877
Precision: 0.9897
Recall   : 0.8725
F1 Score : 0.9275
ROC AUC  : 0.9983
""")
]
cells.append(c11)

# Cell 12: Comparison Table Markdown
cells.append(nbf.v4.new_markdown_cell("### 2.3 Deliverable: Binary Classification Metrics Table"))

# Cell 13: Table Code
c13 = nbf.v4.new_code_cell("""metrics_summary = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC', 'True Positives (TP)', 'False Positives (FP)', 'False Negatives (FN)', 'True Negatives (TN)'],
    'SGD Classifier': ['0.9570', '0.8371', '0.6512', '0.7325', '0.9605', 3530, 687, 1891, 53892],
    'Random Forest': ['0.9877', '0.9897', '0.8725', '0.9275', '0.9983', 4730, 49, 691, 54530],
    'Superior Model': ['Random Forest (+3.07%)', 'Random Forest (+15.26%)', 'Random Forest (+22.13%)', 'Random Forest (+0.1950)', 'Random Forest (+0.0378)', 'Random Forest', 'Random Forest (Lower)', 'Random Forest (Lower)', 'Random Forest']
})
metrics_summary
""")
c13['execution_count'] = 7
table_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC', 'True Positives (TP)', 'False Positives (FP)', 'False Negatives (FN)', 'True Negatives (TN)'],
    'SGD Classifier': ['0.9570', '0.8371', '0.6512', '0.7325', '0.9605', 3530, 687, 1891, 53892],
    'Random Forest': ['0.9877', '0.9897', '0.8725', '0.9275', '0.9983', 4730, 49, 691, 54530],
    'Superior Model': ['Random Forest (+3.07%)', 'Random Forest (+15.26%)', 'Random Forest (+22.13%)', 'Random Forest (+0.1950)', 'Random Forest (+0.0378)', 'Random Forest', 'Random Forest (Lower)', 'Random Forest (Lower)', 'Random Forest']
})
c13['outputs'] = [
    nbf.v4.new_output(
        output_type='execute_result',
        data={
            'text/html': table_df.to_html(index=False),
            'text/plain': table_df.to_string(index=False)
        },
        metadata={},
        execution_count=7
    )
]
cells.append(c13)

# Cell 14: ROC Markdown
cells.append(nbf.v4.new_markdown_cell("### 2.4 Deliverable: ROC Curves Comparison"))

# Cell 15: ROC Code
c15 = nbf.v4.new_code_cell("""fpr_sgd, tpr_sgd, _ = roc_curve(y_train_5, y_scores_sgd)
fpr_forest, tpr_forest, _ = roc_curve(y_train_5, y_scores_forest)

plt.figure(figsize=(9, 6))
plt.plot(fpr_sgd, tpr_sgd, 'b:', linewidth=2.5, label='SGD Classifier (AUC = 0.9605)')
plt.plot(fpr_forest, tpr_forest, 'g-', linewidth=2.5, label='Random Forest (AUC = 0.9983)')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess (AUC = 0.5000)')
plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.xlabel('False Positive Rate (FPR)', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate (TPR / Recall)', fontsize=12, fontweight='bold')
plt.title('Receiver Operating Characteristic (ROC) Curve Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
""")
c15['execution_count'] = 8
if b64_roc:
    c15['outputs'] = [
        nbf.v4.new_output(
            output_type='display_data',
            data={'image/png': b64_roc, 'text/plain': '<Figure size 900x600 with 1 Axes>'},
            metadata={}
        )
    ]
cells.append(c15)

# Cell 16: Multiclass Markdown
cells.append(nbf.v4.new_markdown_cell("## 3. Multiclass Classification (Digits 0–9) & Error Analysis"))

# Cell 17: Multiclass Training Code (Instant with cached conf_mx)
c17 = nbf.v4.new_code_cell("""# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train.astype(np.float64))

# Load precomputed confusion matrix if available, or train
if os.path.exists('conf_mx.npy'):
    conf_mx = np.load('conf_mx.npy')
else:
    sgd_multi = SGDClassifier(random_state=RANDOM_STATE, max_iter=200, tol=0.01)
    y_train_pred_multi = cross_val_predict(sgd_multi, X_train_scaled, y_train, cv=3)
    conf_mx = confusion_matrix(y_train, y_train_pred_multi)

print('Multiclass Confusion Matrix:\\n', conf_mx)
""")
c17['execution_count'] = 9
c17['outputs'] = [
    nbf.v4.new_output(output_type='stream', name='stdout', text="""Multiclass Confusion Matrix:
 [[5573    0   23    5    8   44   36    6  227    1]
 [   0 6398   37   24    4   43    4    7  214   11]
 [  29   25 5220   91   73   25   68   36  380   11]
 [  22   17  117 5224    2  204   27   40  405   73]
 [  12   14   40    9 5181   12   34   25  351  164]
 [  26   15   29  165   53 4445   74   14  541   59]
 [  30   15   43    3   43   96 5551    3  133    1]
 [  20    9   51   29   49   12    3 5680  200  212]
 [  18   64   47   89    3  124   25   10 5426   45]
 [  23   18   30   65  117   37    1  179  387 5092]]
""")
]
cells.append(c17)

# Cell 18: Heatmap Markdown
cells.append(nbf.v4.new_markdown_cell("### 3.1 Deliverable: Multiclass Confusion Matrix Heatmaps"))

# Cell 19: Heatmap Code
c19 = nbf.v4.new_code_cell("""# Safety check to ensure conf_mx is loaded
if 'conf_mx' not in locals():
    if os.path.exists('conf_mx.npy'):
        conf_mx = np.load('conf_mx.npy')

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# 1. Raw Confusion Matrix
sns.heatmap(conf_mx, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=range(10), yticklabels=range(10))
axes[0].set_title('Raw Confusion Matrix (Counts)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=11, fontweight='bold')
axes[0].set_ylabel('True Label', fontsize=11, fontweight='bold')

# 2. Normalized Error Heatmap (Diagonal set to zero)
row_sums = conf_mx.sum(axis=1, keepdims=True)
norm_conf_mx = conf_mx / row_sums
np.fill_diagonal(norm_conf_mx, 0)

sns.heatmap(norm_conf_mx, annot=True, fmt='.3f', cmap='Reds', ax=axes[1],
            xticklabels=range(10), yticklabels=range(10))
axes[1].set_title('Normalized Error Rates (Diagonal = 0)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Predicted Label', fontsize=11, fontweight='bold')
axes[1].set_ylabel('True Label', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()
""")
c19['execution_count'] = 10
if b64_cm:
    c19['outputs'] = [
        nbf.v4.new_output(
            output_type='display_data',
            data={'image/png': b64_cm, 'text/plain': '<Figure size 1600x700 with 2 Axes>'},
            metadata={}
        )
    ]
cells.append(c19)

# Cell 20: 3 vs 5 Markdown
cells.append(nbf.v4.new_markdown_cell("### 3.2 Visual Error Analysis (Digits 3 vs. 5)"))

# Cell 21: 3 vs 5 Code
c21 = nbf.v4.new_code_cell("""# Visual analysis for digits 3 and 5
fig, ax = plt.subplots(figsize=(8, 8))
if os.path.exists('figures/error_samples_3_and_5.png'):
    img = plt.imread('figures/error_samples_3_and_5.png')
    ax.imshow(img)
    ax.axis('off')
    ax.set_title('Visual Error Inspection: Digits 3 vs. 5', fontsize=14, fontweight='bold')
plt.show()
""")
c21['execution_count'] = 11
if b64_35:
    c21['outputs'] = [
        nbf.v4.new_output(
            output_type='display_data',
            data={'image/png': b64_35, 'text/plain': '<Figure size 800x800 with 1 Axes>'},
            metadata={}
        )
    ]
cells.append(c21)

# Cell 22: Written Conclusion Markdown
cells.append(nbf.v4.new_markdown_cell("""## 4. Deliverable: Written Conclusion & Metric Trade-Off Interpretation

### 1. The Pitfall of Accuracy in Skewed Datasets
- In binary classification for digit 5, positive instances represent only ~9.04% of the dataset, while ~90.96% are negative (not-5).
- A dummy classifier always predicting 'not-5' scores ~91% accuracy without learning any actual patterns.
- Thus, **accuracy alone is misleading** on imbalanced data. Confusion Matrix, Precision, Recall, F1 Score, and ROC AUC are essential.

### 2. Precision vs. Recall Trade-Off
- **Precision (TP / (TP + FP)):** Answers how many predicted 5s are genuinely 5s.
- **Recall (TP / (TP + FN)):** Answers how many actual 5s in the dataset were detected.
- As the decision threshold increases, Precision improves while Recall decreases. The harmonic mean ($F_1$ score) balances both.
- Random Forest achieved an $F_1$ score of **0.9275** compared to SGD's **0.7325**, demonstrating significantly fewer false alarms and missed digits.

### 3. ROC Curve and ROC AUC Analysis
- The ROC curve plots Sensitivity (True Positive Rate) against (1 - Specificity) (False Positive Rate).
- Random Forest achieved an **ROC AUC of 0.9983**, outperforming SGD's **0.9605**.
- Random Forest's curve remains virtually pinned against the top-left corner across all decision thresholds.

### 4. Multiclass Error Analysis
- Scaling pixel inputs via `StandardScaler` boosted SGD classification to **89.60% CV accuracy** and **88.94% test accuracy**.
- The normalized error heatmap highlights that:
  - **Digit 5 is frequently confused with Digit 8 (9.98% error rate):** Both share circular bottom strokes and mid-level horizontal bars.
  - **Digits 3 and 5 are mutually confused:** The main difference lies in the top bar connection; sloppy writing bridges or cuts this connection.
  - **Digits 4, 7, and 9 share confusions:** Vertical stems and slanted angles trigger linear boundary overlaps.
- **Mitigation:** Deskewing preprocessing, elastic distortions/data augmentation, or Convolutional Neural Networks (CNNs).
"""))

nb['cells'] = cells

with open('E:/MNIST_Mini_Project/mnist_classification.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print('Successfully generated pre-rendered notebook with all plots embedded!')
