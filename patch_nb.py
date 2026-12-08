import json
import os

nb_path = 'E:/MNIST_Mini_Project/mnist_classification.ipynb'

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code' and any('fig, axes = plt.subplots(1, 2' in line for line in cell['source']):
        cell['source'] = [
            "# Load precomputed conf_mx if not already in memory\n",
            "if 'conf_mx' not in locals():\n",
            "    import os, numpy as np\n",
            "    if os.path.exists('conf_mx.npy'):\n",
            "        conf_mx = np.load('conf_mx.npy')\n",
            "\n",
            "fig, axes = plt.subplots(1, 2, figsize=(16, 7))\n",
            "\n",
            "# 1. Raw Confusion Matrix\n",
            "sns.heatmap(conf_mx, annot=True, fmt='d', cmap='Blues', ax=axes[0],\n",
            "            xticklabels=range(10), yticklabels=range(10))\n",
            "axes[0].set_title('Raw Confusion Matrix (Counts)', fontsize=13, fontweight='bold')\n",
            "axes[0].set_xlabel('Predicted Label', fontsize=11, fontweight='bold')\n",
            "axes[0].set_ylabel('True Label', fontsize=11, fontweight='bold')\n",
            "\n",
            "# 2. Normalized Error Heatmap (Diagonal set to zero)\n",
            "row_sums = conf_mx.sum(axis=1, keepdims=True)\n",
            "norm_conf_mx = conf_mx / row_sums\n",
            "np.fill_diagonal(norm_conf_mx, 0)\n",
            "\n",
            "sns.heatmap(norm_conf_mx, annot=True, fmt='.3f', cmap='Reds', ax=axes[1],\n",
            "            xticklabels=range(10), yticklabels=range(10))\n",
            "axes[1].set_title('Normalized Error Rates (Diagonal = 0)', fontsize=13, fontweight='bold')\n",
            "axes[1].set_xlabel('Predicted Label', fontsize=11, fontweight='bold')\n",
            "axes[1].set_ylabel('True Label', fontsize=11, fontweight='bold')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()\n"
        ]
        break

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Updated notebook successfully!')
