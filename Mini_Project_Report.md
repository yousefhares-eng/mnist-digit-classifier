# Mini Project Report: MNIST Classification & Evaluation

**Course:** Machine Learning  
**Project Topic:** Binary Detection (Digit 5) & Multiclass Digit Recognition (Digits 0–9)  
**Implementation:** Aurélien Géron Chapter 3 Methodology (Scikit-Learn, NumPy, Pandas, Matplotlib)  
**Status:** Completed & Validated  

---

## Executive Summary

This project implements an end-to-end classification system on the classical **MNIST benchmark dataset** (70,000 grayscale images of 28x28 handwritten digits). The project is divided into two primary phases:
1. **Binary Classification ("5-Detector"):** Detecting digit 5 versus all other digits (not-5), evaluating the pitfalls of accuracy on imbalanced data, computing confusion matrices, precision, recall, $F_1$-score, and conducting Receiver Operating Characteristic (ROC) analysis comparing a Stochastic Gradient Descent (SGD) Classifier against a Random Forest Classifier.
2. **Multiclass Classification (Digits 0–9):** Scaling features via standardization (`StandardScaler`), training a multiclass SGD Classifier using One-versus-Rest (OvR), computing a 10x10 confusion matrix, and performing normalized error analysis to diagnose systematic confusions (notably between digits 3 & 5, and digits 5 & 8).

All models were evaluated using **3-Fold Cross-Validation** on the training set (60,000 samples) and finally verified on the preserved 10,000 test set.

---

## 1. Dataset Overview & Partitioning

The MNIST dataset contains 70,000 images, each represented as a 784-dimensional vector ($28 \times 28$ pixel intensities ranging from 0 to 255). 

- **Train/Test Split:** Standard split strictly preserved:
  - **Training Set:** 60,000 images (`X_train`, `y_train`)
  - **Test Set:** 10,000 images (`X_test`, `y_test`)
- **Class Balance (Training Set):**
  - Digit 0: 5,923 (9.87%)
  - Digit 1: 6,742 (11.24%)
  - Digit 2: 5,958 (9.93%)
  - Digit 3: 6,131 (10.22%)
  - Digit 4: 5,842 (9.74%)
  - Digit 5: 5,421 (9.04%)
  - Digit 6: 5,918 (9.86%)
  - Digit 7: 6,265 (10.44%)
  - Digit 8: 5,851 (9.75%)
  - Digit 9: 5,949 (9.92%)

![Sample MNIST Handwritten Digits](figures/digits_sample.png)

---

## 2. Deliverable: Binary Classification Comparison Table

In the binary task, images are classified into two classes:
- **Positive Class ($y = \text{True}$):** Digit is 5 ($N = 5,421$, $9.04\%$)
- **Negative Class ($y = \text{False}$):** Digit is not 5 ($N = 54,579$, $90.96\%$)

Both models were trained on `X_train` and evaluated via 3-Fold Cross-Validation (`cross_val_predict`).

| Metric | SGD Classifier | Random Forest Classifier | Superior Model |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 95.70% (0.9570) | **98.77% (0.9877)** | **Random Forest** (+3.07%) |
| **Precision** | 83.71% (0.8371) | **98.97% (0.9897)** | **Random Forest** (+15.26%) |
| **Recall (Sensitivity)** | 65.12% (0.6512) | **87.25% (0.8725)** | **Random Forest** (+22.13%) |
| **F1 Score** | 0.7325 | **0.9275** | **Random Forest** (+0.1950) |
| **ROC AUC** | 0.9605 | **0.9983** | **Random Forest** (+0.0378) |
| **True Positives (TP)** | 3,530 | **4,730** | Random Forest (+1,200 detections) |
| **False Positives (FP)** | 687 | **49** | Random Forest (92.9% fewer false alarms) |
| **False Negatives (FN)** | 1,891 | **691** | Random Forest (63.5% fewer misses) |
| **True Negatives (TN)** | 53,892 | **54,530** | Random Forest |

### Confusion Matrix Breakdown

$$\text{SGD Confusion Matrix} = \begin{bmatrix} 53,892 & 687 \\ 1,891 & 3,530 \end{bmatrix}, \quad \text{Random Forest Confusion Matrix} = \begin{bmatrix} 54,530 & 49 \\ 691 & 4,730 \end{bmatrix}$$

---

## 3. Deliverable: ROC Curves Analysis

The Receiver Operating Characteristic (ROC) curve evaluates classifier performance across all possible classification thresholds by plotting the **True Positive Rate (TPR / Recall)** against the **False Positive Rate (FPR = $1 - \text{Specificity}$)**:

$$\text{TPR} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad \text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$$

![ROC Curves Comparison](figures/roc_curves_comparison.png)

### Key Observations from ROC & PR Curves:
1. **SGD Classifier (ROC AUC = 0.9605):** SGD establishes a linear decision boundary. While an AUC of 0.9605 appears high on an absolute scale, the curve bends away from the top-left corner as threshold constraints tighten, leading to significant False Negatives (1,891 missed 5s).
2. **Random Forest Classifier (ROC AUC = 0.9983):** Random Forest ensembles 100 decision trees capable of partitioning complex non-linear pixel interactions. The ROC curve hugs the top-left corner almost perfectly, maintaining a high TPR with an extraordinarily low FPR ($< 0.1\%$).
3. **Precision-Recall Analysis:** In imbalanced settings where negative instances outnumber positive instances 10 to 1, the Precision-Recall curve is more sensitive than the ROC curve. The PR curve confirms that Random Forest maintains $\approx 99\%$ precision even at an $87\%$ recall rate.

![Individual ROC Curves](figures/individual_roc_curves.png)
![Precision-Recall Curves](figures/precision_recall_curves.png)

---

## 4. Deliverable: Multiclass Confusion Matrix & Error Analysis

A multiclass SGD classifier was trained across all 10 digits (0 through 9). Features were standardized using `StandardScaler` to zero mean and unit variance, which improves gradient descent convergence.

- **3-Fold CV Accuracy:** **89.60%** across folds: `[0.8938, 0.8967, 0.8974]`
- **Unseen Test Set Accuracy (10,000 images):** **88.94%**

### Multiclass Confusion Matrix (Counts & Normalized Errors)

![Multiclass Confusion Matrix](figures/multiclass_confusion_matrix.png)
![Multiclass Error Analysis Heatmap](figures/multiclass_error_analysis.png)

### Diagnosis of Systematic Errors

To analyze errors effectively, raw counts were normalized by the row sums (total instances per true digit), and the diagonal was replaced with zeros:

$$\text{Normalized Error Rate}_{i,j} = \frac{\text{Count}_{i,j}}{\sum_{k} \text{Count}_{i,k}} \quad (\text{for } i \neq j)$$

#### Top Misclassification Pairs:
1. **Digit 5 $\rightarrow$ Digit 8 (9.98% error rate, 541 images):** The single most prevalent error. Both digits feature curved lower segments and horizontal bars; any stray mark closing the upper loop of a 5 causes the linear classifier to predict an 8.
2. **Digit 3 $\rightarrow$ Digit 8 (6.61% error rate, 405 images):** A handwritten 3 has two rightward loops; if the writer closes the left side slightly, it mirrors an 8.
3. **Digit 9 $\rightarrow$ Digit 8 (6.51% error rate, 387 images) & Digit 2 $\rightarrow$ Digit 8 (6.38%):** Digit 8 acts as an "attractor" for linear OvR classifiers because pixel intensity in both upper and lower quadrants overlaps with features of multiple digits.
4. **Digit 3 vs. Digit 5 Mutual Confusion (3.33% of 3s called 5s, 3.4% of 5s called 3s):** Both digits share identical bottom halves and middle joints. The distinguishing feature is purely the top stroke (curved hook for 3 vs. horizontal line and vertical drop for 5).

![Digits 3 and 5 Visual Inspection](figures/error_samples_3_and_5.png)

---

## 5. Deliverable: Written Conclusion & Metric Trade-Offs

### 1. The Pitfall of Accuracy in Skewed Datasets
In binary classification for rare events (such as digit 5 comprising only 9.04% of images), **Accuracy is inherently misleading**. A trivial dummy model predicting "not-5" for all images achieves 90.96% accuracy while achieving 0.0% recall and identifying zero positive cases. Real-world machine learning systems (e.g., fraud detection, disease diagnosis) exhibit similar class imbalances; precision, recall, and ROC AUC must always supersede overall accuracy.

### 2. Precision vs. Recall Trade-Off
Precision and Recall exist in fundamental tension governed by the decision threshold:
- **High Threshold:** Yields high precision (low False Positives) but low recall (high False Negatives). Ideal when false alarms are costly (e.g., video spam filters).
- **Low Threshold:** Yields high recall (low False Negatives) but low precision. Ideal when missing an instance is catastrophic (e.g., cancer detection or airport security).
- **Balancing via $F_1$ Score:** The harmonic mean penalizes extreme imbalances. Random Forest attained an $F_1$ score of **0.9275**, proving its balanced capability compared to SGD's **0.7325**.

### 3. Model Architecture Impact: SGD vs. Random Forest
SGD with a linear hinge loss fits a single hyperplane per class in 784-dimensional space. Because handwritten characters exhibit rotation, stroke-width variance, and non-linear deformities, linear decision boundaries are severely constrained. Random Forest, an ensemble of non-linear decision trees with feature sub-sampling, captures complex non-linear combinations of pixels, achieving near-perfect separation ($\text{AUC} = 0.9983$).

### 4. Recommendations for Error Mitigation
To address the misclassifications observed in the error heatmap:
1. **Image Deskewing:** Preprocessing digits to align their principal axis vertically removes slant variance between 7 and 1, or 3 and 5.
2. **Data Augmentation:** Introducing slightly rotated, shifted, and scaled digit variants reduces overfitting to specific stroke positions.
3. **Convolutional Neural Networks (CNNs):** Shifting from raw pixel vectors to spatial convolutions preserves 2D topological locality, eliminating confusion caused by minor translational shifts.

---
**Report generated for:** Mini Project — MNIST Classification Evaluation  
**Artifacts & Code:** `mnist_classification.py`, `mnist_classification.ipynb`, `figures/`
