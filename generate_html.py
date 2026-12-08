import os
import base64

report_md_path = 'E:/MNIST_Mini_Project/Mini_Project_Report.md'
figures_dir = 'E:/MNIST_Mini_Project/figures'

def img_to_b64(path):
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return 'data:image/png;base64,' + base64.b64encode(f.read()).decode('utf-8')
    return ''

img_roc = img_to_b64(os.path.join(figures_dir, 'roc_curves_comparison.png'))
img_cm = img_to_b64(os.path.join(figures_dir, 'multiclass_confusion_matrix.png'))
img_err = img_to_b64(os.path.join(figures_dir, 'multiclass_error_analysis.png'))
img_samples = img_to_b64(os.path.join(figures_dir, 'digits_sample.png'))
img_err_35 = img_to_b64(os.path.join(figures_dir, 'error_samples_3_and_5.png'))
img_pr = img_to_b64(os.path.join(figures_dir, 'precision_recall_curves.png'))

html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Mini Project Report — MNIST Classification Evaluation</title>
<style>
    body {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        line-height: 1.6;
        color: #24292e;
        max-width: 950px;
        margin: 0 auto;
        padding: 40px 20px;
        background-color: #f8fafc;
    }}
    .container {{
        background: white;
        padding: 45px 55px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.06);
        border: 1px solid #e2e8f0;
    }}
    h1 {{ color: #1e293b; border-bottom: 2px solid #3b82f6; padding-bottom: 12px; font-size: 28px; }}
    h2 {{ color: #1e3a8a; margin-top: 32px; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; font-size: 22px; }}
    h3 {{ color: #2563eb; font-size: 18px; }}
    .badge {{
        display: inline-block;
        background-color: #eff6ff;
        color: #1d4ed8;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 13px;
        font-weight: 600;
        margin-right: 8px;
        border: 1px solid #bfdbfe;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
        font-size: 14px;
    }}
    th, td {{
        padding: 12px 14px;
        border: 1px solid #cbd5e1;
        text-align: left;
    }}
    th {{
        background-color: #f1f5f9;
        color: #334155;
        font-weight: 600;
    }}
    tr:nth-child(even) {{ background-color: #f8fafc; }}
    .highlight {{ background-color: #dcfce7; font-weight: bold; color: #166534; }}
    .img-box {{
        text-align: center;
        margin: 25px 0;
    }}
    .img-box img {{
        max-width: 100%;
        border-radius: 8px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        border: 1px solid #e2e8f0;
    }}
    .caption {{
        font-size: 13px;
        color: #64748b;
        margin-top: 6px;
        font-style: italic;
    }}
    .callout {{
        background-color: #f0fdf4;
        border-left: 4px solid #22c55e;
        padding: 16px 20px;
        border-radius: 4px;
        margin: 20px 0;
    }}
    .callout-title {{
        font-weight: bold;
        color: #15803d;
        margin-bottom: 6px;
    }}
    .print-btn {{
        background: #2563eb;
        color: white;
        border: none;
        padding: 10px 18px;
        border-radius: 6px;
        cursor: pointer;
        font-weight: 600;
        float: right;
    }}
    @media print {{
        .print-btn {{ display: none; }}
        body {{ background: white; padding: 0; }}
        .container {{ box-shadow: none; border: none; padding: 0; }}
    }}
</style>
</head>
<body>
<div class="container">
    <button class="print-btn" onclick="window.print()">Print / Save as PDF</button>
    <h1>Mini Project: MNIST Classification Evaluation</h1>
    <div style="margin-bottom: 24px;">
        <span class="badge">Machine Learning</span>
        <span class="badge">Scikit-Learn</span>
        <span class="badge">Aurélien Géron Ch. 3</span>
        <span class="badge">Status: Completed</span>
    </div>

    <h2>1. Project Objectives & Dataset Partitioning</h2>
    <p>This project implements binary detection (digit 5 vs not-5) and multiclass digit recognition (0 through 9) using the classical MNIST dataset of 70,000 handwritten digits. The standard 60,000 training and 10,000 test partition is strictly preserved.</p>
    
    <div class="img-box">
        <img src="{img_samples}" alt="MNIST Samples">
        <div class="caption">Figure 1: Representative sample digits from the MNIST training set (28x28 grayscale).</div>
    </div>

    <h2>2. Deliverable: Binary Classification Metrics Table</h2>
    <p>Binary target distribution in 60,000 training instances: <strong>5,421 positive instances ('5')</strong> vs. <strong>54,579 negative instances ('not-5')</strong>. Evaluated using 3-Fold Cross-Validation.</p>

    <table>
        <thead>
            <tr>
                <th>Metric</th>
                <th>SGD Classifier</th>
                <th>Random Forest</th>
                <th>Superior Model</th>
            </tr>
        </thead>
        <tbody>
            <tr><td><strong>Accuracy</strong></td><td>95.70% (0.9570)</td><td class="highlight">98.77% (0.9877)</td><td>Random Forest (+3.07%)</td></tr>
            <tr><td><strong>Precision</strong></td><td>83.71% (0.8371)</td><td class="highlight">98.97% (0.9897)</td><td>Random Forest (+15.26%)</td></tr>
            <tr><td><strong>Recall (Sensitivity)</strong></td><td>65.12% (0.6512)</td><td class="highlight">87.25% (0.8725)</td><td>Random Forest (+22.13%)</td></tr>
            <tr><td><strong>F1 Score</strong></td><td>0.7325</td><td class="highlight">0.9275</td><td>Random Forest (+0.1950)</td></tr>
            <tr><td><strong>ROC AUC</strong></td><td>0.9605</td><td class="highlight">0.9983</td><td>Random Forest (+0.0378)</td></tr>
            <tr><td><strong>True Positives (TP)</strong></td><td>3,530</td><td class="highlight">4,730</td><td>Random Forest (+1,200 correctly identified)</td></tr>
            <tr><td><strong>False Positives (FP)</strong></td><td>687</td><td class="highlight">49</td><td>Random Forest (92.9% fewer false alarms)</td></tr>
            <tr><td><strong>False Negatives (FN)</strong></td><td>1,891</td><td class="highlight">691</td><td>Random Forest (63.5% fewer missed 5s)</td></tr>
            <tr><td><strong>True Negatives (TN)</strong></td><td>53,892</td><td class="highlight">54,530</td><td>Random Forest</td></tr>
        </tbody>
    </table>

    <h2>3. Deliverable: ROC Curves Analysis</h2>
    <div class="img-box">
        <img src="{img_roc}" alt="ROC Curves Comparison">
        <div class="caption">Figure 2: Receiver Operating Characteristic (ROC) curve comparison between SGD (AUC = 0.9605) and Random Forest (AUC = 0.9983).</div>
    </div>
    
    <div class="callout">
        <div class="callout-title">Key Metric Trade-Off Insight</div>
        Random Forest significantly outperforms SGD across all operational thresholds. Because negative instances outnumber positive instances 10:1, Precision-Recall (PR) analysis confirms that Random Forest sustains near-perfect precision (98.97%) even at high recall levels.
    </div>

    <h2>4. Deliverable: Multiclass Confusion Matrix & Error Analysis</h2>
    <p>A multiclass SGD Classifier with feature standardization (<code>StandardScaler</code>) achieved <strong>89.60% 3-Fold CV Accuracy</strong> and <strong>88.94% Test Accuracy</strong> on the 10,000 test set.</p>

    <div class="img-box">
        <img src="{img_cm}" alt="Multiclass Confusion Matrix">
        <div class="caption">Figure 3: 10x10 Multiclass Confusion Matrix showing prediction counts for digits 0–9.</div>
    </div>

    <div class="img-box">
        <img src="{img_err}" alt="Normalized Error Heatmap">
        <div class="caption">Figure 4: Normalized Error Heatmap (diagonal filled with zeros to accentuate classification errors).</div>
    </div>

    <h3>Top Systematic Error Patterns</h3>
    <ul>
        <li><strong>Digit 5 &rarr; Digit 8 (9.98% error rate, 541 instances):</strong> The most common misclassification. Lower curved loops and center lines cause linear hyperplanes to confuse 5s with closed 8s.</li>
        <li><strong>Digit 3 vs. Digit 5 Mutual Confusion:</strong> Both share identical bottom hooks. Subtle variations in the top line cause reciprocal errors.</li>
        <li><strong>Digit 9 &rarr; Digit 8 (6.51%) and Digit 2 &rarr; Digit 8 (6.38%):</strong> Digit 8 overlaps pixel intensities with both upper and lower features of several numerals.</li>
    </ul>

    <div class="img-box">
        <img src="{img_err_35}" alt="Error Samples 3 and 5">
        <div class="caption">Figure 5: Visual diagnosis of correct vs. misclassified examples for Digits 3 and 5.</div>
    </div>

    <h2>5. Deliverable: Written Conclusion & Evaluation Summary</h2>
    <ol>
        <li><strong>Pitfall of Accuracy in Skewed Data:</strong> In imbalanced datasets (~9% positive class), a naive model predicting 100% negative achieves 91% accuracy without learning anything. Precision, Recall, and ROC AUC are the true objective metrics.</li>
        <li><strong>Precision vs. Recall Trade-Off:</strong> Setting higher thresholds eliminates false positives (high precision) but increases missed cases (low recall). Random Forest demonstrates superior Pareto efficiency, achieving high precision and high recall simultaneously (F1 = 0.9275).</li>
        <li><strong>Linear vs. Ensemble Models:</strong> The linear SGD classifier is limited by planar boundaries in pixel space, whereas Random Forest ensembles 100 non-linear trees to resolve intricate pixel combinations.</li>
        <li><strong>Remediation:</strong> Applying image deskewing, data augmentation (rotation/shifts), and Convolutional Neural Networks (CNNs) provides the natural next evolutionary step.</li>
    </ol>
</div>
</body>
</html>'''

with open('E:/MNIST_Mini_Project/Mini_Project_Report.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print('Generated standalone HTML report: E:/MNIST_Mini_Project/Mini_Project_Report.html')
