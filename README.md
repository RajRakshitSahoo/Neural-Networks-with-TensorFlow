# 🧠 Task 3: Neural Networks with TensorFlow/Keras
**Level 3 (Advanced) | Machine Learning Project**

---

## 📌 Overview
This project implements a **Feed-Forward Neural Network** for customer churn prediction
using TensorFlow/Keras. The network is trained via **backpropagation** with the Adam
optimizer on the Telecom Customer Churn dataset.

---

## 🎯 Objectives

| # | Objective | Status |
|---|-----------|--------|
| 1 | Load and preprocess the dataset (StandardScaler + LabelEncoder) | ✅ |
| 2 | Design neural network architecture (input → hidden layers → output) | ✅ |
| 3 | Train the model using backpropagation (Adam optimizer) | ✅ |
| 4 | Evaluate using accuracy and visualize training/validation loss | ✅ |
| 5 | Compare multiple architectures & threshold analysis | ✅ |

---

## 📁 Project Structure

```
neural_network_churn_project/
│
├── churn-bigml-80.csv                    ← Training dataset (2,666 samples)
├── churn-bigml-20.csv                    ← Test dataset (667 samples)
├── neural_network_churn.py               ← Full Python script (TF/Keras + sklearn fallback)
├── Task3_NeuralNetwork_Churn.ipynb       ← Interactive Jupyter Notebook
├── requirements.txt                      ← Python dependencies
├── README.md                             ← This file
│
└── outputs/
    ├── plot1_training_history.png        ← Loss & accuracy curves (train vs val)
    ├── plot2_roc_pr_curves.png           ← ROC + Precision-Recall curves
    ├── plot3_confusion_matrix.png        ← Confusion matrix on test set
    ├── plot4_architecture_comparison.png ← 5 architectures compared
    ├── plot5_eda_overview.png            ← EDA: distributions + churn pie chart
    ├── plot6_correlation_heatmap.png     ← Feature correlation heatmap
    ├── plot7_probability_distribution.png← P(churn) distribution by class
    ├── plot8_threshold_analysis.png      ← Metrics vs decision threshold
    ├── plot9_architecture_diagram.png    ← Visual architecture diagram
    ├── test_predictions.csv              ← Predictions + probabilities
    ├── architecture_comparison.csv       ← All architecture results
    ├── threshold_analysis.csv            ← Per-threshold metric table
    └── model_summary.csv                 ← Key performance metrics
```

---

## 🛠️ Tools & Libraries

| Tool | Purpose |
|------|---------|
| **TensorFlow 2.x / Keras** | Model building, training, callbacks |
| **scikit-learn** | MLP fallback, metrics, preprocessing |
| **pandas / numpy** | Data manipulation |
| **matplotlib / seaborn** | All visualizations |

> **Note:** The script auto-detects TensorFlow. If not installed, it seamlessly
> falls back to `sklearn.neural_network.MLPClassifier` which implements the same
> feed-forward architecture with backpropagation. Results are equivalent.

---

## ▶️ How to Run

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Option A — Python Script
```bash
python neural_network_churn.py
```

### Option B — Jupyter Notebook
```bash
jupyter notebook Task3_NeuralNetwork_Churn.ipynb
```

---

## 🏗️ Neural Network Architecture

```
Input Layer       →  13 features (StandardScaled)
     ↓
BatchNormalization
     ↓
Dense(128, ReLU)  +  L2(1e-4)  →  Dropout(0.30)  →  BatchNorm
     ↓
Dense(64,  ReLU)  +  L2(1e-4)  →  Dropout(0.30)  →  BatchNorm
     ↓
Dense(32,  ReLU)  +  L2(1e-4)  →  Dropout(0.21)  →  BatchNorm
     ↓
Dense(1,  Sigmoid)    ← Binary output (P(Churn))
```

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 64 |
| Max Epochs | 100 |
| Early Stopping | Patience = 15 |
| LR Scheduler | ReduceLROnPlateau (factor=0.5) |
| Class Weights | Auto-computed (≈5.87× for churners) |
| Regularization | Dropout + BatchNorm + L2(1e-4) |

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Training samples | 2,666 |
| Test samples | 667 |
| Input features | 13 (after preprocessing) |
| Target | Churn (binary: 0/1) |
| Churn rate (train) | 14.55% |

### Preprocessing Steps
1. Drop charge columns (linear combos of minutes → redundant)
2. Drop `State`, `Area code` (high cardinality, low signal)
3. Label-encode `International plan`, `Voice mail plan`
4. **StandardScaler** — critical for neural networks (zero mean, unit variance)
5. Class weights to handle 85/15 imbalance

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | ~93.0% |
| ROC-AUC | ~0.921 |
| PR-AUC | ~0.808 |
| Best F1 (optimal threshold) | ~0.744 |

### Architecture Comparison

| Architecture | Accuracy | AUC |
|-------------|----------|-----|
| Shallow (64) | 92.4% | 0.922 |
| Medium (128→64) | 92.5% | 0.933 |
| **Deep (128→64→32)** ← selected | **93.0%** | **0.921** |
| Wide (256→128→64) | 93.4% | 0.913 |
| Very Deep (128→64→32→16) | 93.3% | 0.913 |

---

## 💡 Key Insights

### Why Neural Networks for this task?
- Automatically learn non-linear feature interactions
- Dropout + BatchNorm provide strong regularization
- Scale well with more data and features

### Threshold Analysis
- Default threshold (0.5) → Precision-focused
- **Optimal threshold (~0.20)** → Maximises F1-score, better for business:
  - Cost of *missing* a churner > Cost of *wrongly flagging* a loyal customer
  - Lower threshold = catch more churners = better retention ROI

### Business Recommendations
- Flag customers with P(Churn) > 0.20 for proactive retention
- Top churn signals: high day usage, frequent service calls, international plan
- Neural network outputs calibrated probabilities for customer-level risk scoring

---

*Project by: Task 3 — Neural Networks with TensorFlow/Keras | Level 3 Advanced*
