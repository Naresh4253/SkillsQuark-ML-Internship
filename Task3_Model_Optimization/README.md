# ⚙️ Task 3 – Model Optimization
### ML Internship | Hyperparameter Tuning & Regularization | Titanic Dataset

---

## 📌 Project Overview

Task 3 optimizes the 5 supervised learning models from Task 2 using:
- **GridSearchCV** — exhaustive parameter grid search
- **RandomizedSearchCV** — continuous distribution sampling
- **L1 / L2 Regularization** — penalty-based overfitting control
- **RF Regularization** — tree complexity analysis

---

## 📂 Project Structure

```text
Task3_Model_Optimization/
│
├── data/
│   ├── cleaned_dataset.csv        ← From Task 1
│   ├── l2_sweep_results.csv       ← L2 regularization sweep data
│   ├── l1_sweep_results.csv       ← L1 sparsity sweep data
│   ├── rf_regularization_results.csv
│   ├── comparison_results.csv     ← Before vs After table
│   └── tuned_model_results.csv    ← Final tuned metrics
│
├── notebooks/
│   └── Model_Optimization.ipynb  ← Complete 11-section notebook
│
├── src/
│   ├── hyperparameter_tuning.py  ← GridSearch + RandomSearch pipeline
│   ├── regularization.py         ← L1/L2/RF regularization analysis
│   └── visualization.py          ← All 10 visualization functions
│
├── reports/
│   ├── Task3_Report.md           ← 14-section internship report
│   └── figures/                  ← 10 generated charts
│       ├── before_after_comparison.png
│       ├── svm_gridsearch_heatmap.png
│       ├── l1_regularization_path.png
│       ├── l2_regularization_sweep.png
│       ├── l1_sparsity_chart.png
│       ├── rf_regularization_tradeoff.png
│       ├── improvement_delta.png
│       ├── tuned_confusion_matrices.png
│       ├── tuned_roc_curves.png
│       └── tuned_metrics_heatmap.png
│
├── requirements.txt
└── README.md
```

---

## 📊 Optimization Results

### Before vs After (Key Metrics)

| Model | F1 Before | F1 After | Δ F1 | Method |
|-------|-----------|----------|------|--------|
| Logistic Regression | 0.7287 | 0.7287 | 0.0000 | GridSearch |
| Decision Tree | 0.6720 | 0.6774 | +0.0054 | GridSearch |
| Random Forest | 0.7244 | 0.7344 | +0.0100 | **RandomSearch** |
| **SVM** | **0.7442** | **0.7692** | **+0.0250** | **RandomSearch** |
| KNN | 0.6822 | 0.6917 | +0.0095 | GridSearch |

🏆 **Winner**: Tuned **SVM** — F1=0.7692, Accuracy=83.24%

### Best Tuned Hyperparameters

| Model | Best Parameters |
|-------|----------------|
| Logistic Regression | C=1.0, solver=lbfgs |
| Decision Tree | criterion=gini, max_depth=5, min_samples_split=10 |
| Random Forest | criterion=entropy, max_depth=14, n_estimators=237, min_samples_split=11 |
| **SVM** | **C=12.13, gamma=0.0303, kernel=rbf** |
| KNN | metric=manhattan, n_neighbors=5, weights=uniform |

### L1 Regularization Finding

L1 Lasso automatically zeroed out **FamilySize** (redundant with SibSp + Parch + IsAlone).

---

## 🛠 Tools Used

| Tool | Purpose |
|------|---------|
| scikit-learn | GridSearchCV, RandomizedSearchCV, all models |
| scipy.stats | loguniform, randint distributions |
| pandas / numpy | Data handling |
| matplotlib / seaborn | All visualizations |

---

## 🚀 How to Run

```bash
pip install -r requirements.txt

# Option A: Notebook (recommended)
jupyter notebook notebooks/Model_Optimization.ipynb

# Option B: Scripts
python src/hyperparameter_tuning.py
python src/regularization.py
```

---

## 📈 Internship Progress

| Task | Status | Best Model | Best F1 |
|------|--------|------------|---------|
| Task 1: EDA & Preprocessing | ✅ Done | — | — |
| Task 2: Supervised Models | ✅ Done | SVM | 0.7442 |
| **Task 3: Optimization** | ✅ **Done** | **SVM (Tuned)** | **0.7692** |

---

## 👤 Author
ML Internship – Task 3 | B.Tech Computer Science (AI & ML)
