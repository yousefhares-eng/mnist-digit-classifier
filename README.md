# MNIST Digit Classification & Evaluation

An end-to-end Machine Learning project implementing **Binary Classification ("5-Detector")** and **Multiclass Digit Recognition (Digits 0–9)** on the classical **MNIST** dataset (70,000 handwritten digit images) using **Scikit-Learn**, **NumPy**, **Pandas**, and **Matplotlib**.

## Highlights
- **Binary Classification (5 vs. Not-5):** Confusion matrix analysis, Precision, Recall, F1-score, Precision–Recall trade-off, and ROC/AUC comparison between **SGDClassifier** and **RandomForestClassifier**.
- **Multiclass Classification (0–9):** Feature standardization (`StandardScaler`), One-vs-Rest (`SGDClassifier`), 10×10 confusion matrix, and normalized error analysis.
- **3-Fold Cross-Validation** on the 60,000 training samples and final verification on the held-out 10,000 test set.
- **Interactive Web App & Full Report:** Includes `build_interactive_app_v2.py` (`interactive_app.html`) and detailed evaluation reports (`Mini_Project_Report.md`, `Mini_Project_Report.pdf`).

## Key Files
- `mnist_classification.ipynb` / `mnist_classification.py` — Core model training and evaluation pipeline.
- `build_interactive_app_v2.py` — Generates the interactive classification explorer (`interactive_app.html`).
- `Mini_Project_Report.md` — Full quantitative report, metrics tables, and error analysis.
- `figures/` — Exported evaluation charts, ROC curves, and confusion matrices.

## Run Locally
```bash
pip install numpy pandas scikit-learn matplotlib jupyter
python mnist_classification.py
```
*(Note: The `mnist.npz` dataset file is excluded from the repository via `.gitignore` to keep the repository lightweight; the script loads or fetches MNIST automatically.)*
