# 🤖 Task 2 – Building Supervised Learning Models
### ML Internship Project | Titanic Dataset | Binary Classification

---

## 📌 Project Overview

Task 2 implements and compares **6 supervised machine learning algorithms** to predict
Titanic passenger survival. Models are trained on the cleaned dataset from Task 1 and
evaluated using multiple metrics.

---

## 📂 Project Structure

```text
Task2_Supervised_Models/
│
├── data/
│   ├── titanic_raw.csv         ← Real Titanic dataset
│   ├── cleaned_dataset.csv     ← Preprocessed from Task 1
│   ├── model_results.csv       ← Test-set metric table
│   └── cv_results.csv          ← Cross-validation results
│
├── notebooks/
│   └── Supervised_Models.ipynb ← Complete 14-section notebook
│
├── src/
│   ├── model_training.py       ← Train + evaluate all 6 models
│   ├── model_evaluation.py     ← Confusion matrix, ROC, PR analysis
│   └── visualization.py        ← All 10 visualization functions
│
├── reports/
│   ├── Task2_Report.md         ← 11-page internship report
│   └── figures/                ← 10 generated charts
│       ├── model_comparison.png
│       ├── confusion_matrices.png
│       ├── roc_curves.png
│       ├── precision_recall_curves.png
│       ├── feature_importance.png
│       ├── learning_curves.png
│       ├── cv_comparison.png
│       ├── decision_tree.png
│       ├── prediction_distributions.png
│       └── metrics_heatmap.png
│
├── requirements.txt
└── README.md
```

---

## 🤖 Algorithms Implemented

| # | Algorithm | Type | Best For |
|---|-----------|------|---------|
| 1 | Logistic Regression | Linear | Baseline, interpretable |
| 2 | Decision Tree | Tree | Explainable rules |
| 3 | Random Forest | Ensemble | Feature importance |
| 4 | **SVM (RBF)** | Kernel | **Best overall** |
| 5 | KNN (k=5) | Instance-based | Simple baseline |
| 6 | Naive Bayes | Probabilistic | Fast, small data |

---

## 📊 Model Results

| Model | Accuracy | F1-Score | ROC-AUC | CV Accuracy |
|-------|----------|----------|---------|-------------|
| Logistic Regression | 0.8045 | 0.7287 | **0.8510** | 0.8014 |
| Decision Tree | 0.7765 | 0.6774 | 0.8053 | 0.8193 |
| Random Forest | 0.8101 | 0.7344 | 0.8357 | 0.8193 |
| **SVM** | **0.8156** | **0.7442** | 0.8254 | **0.8205** |
| KNN | 0.7709 | 0.6822 | 0.8254 | 0.7890 |
| Naive Bayes | 0.7709 | 0.6720 | 0.8096 | 0.7710 |

🏆 **Winner: SVM** — Best Accuracy (81.56%), F1 (0.7442), CV Accuracy (82.05%)

---

## 🛠 Tools Used

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| scikit-learn | All ML algorithms + metrics |
| pandas / numpy | Data handling |
| matplotlib / seaborn | Visualizations |
| scipy | Statistics |
| jupyter | Interactive notebook |

---

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Option A: Jupyter Notebook (Recommended)
jupyter notebook notebooks/Supervised_Models.ipynb

# Option B: Python scripts
python src/model_training.py
```

---

## 👤 Author
ML Internship – Task 2 | B.Tech Computer Science (AI & ML)
