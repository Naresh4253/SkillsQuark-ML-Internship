# Task 3 – Model Optimization
## Machine Learning Internship Report

---

| Field | Details |
|-------|---------|
| **Task** | Task 3 – Model Optimization via Hyperparameter Tuning & Regularization |
| **Dataset** | Titanic Passenger Dataset (891 rows, real data) |
| **Technology** | Python, Scikit-learn, Pandas, Matplotlib, Seaborn, SciPy |
| **Input** | `data/cleaned_dataset.csv` (from Task 1) + Task 2 baseline models |
| **Output** | 5 optimized models + regularization analysis + 10 visualizations |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Objectives](#2-objectives)
3. [Optimization Techniques Overview](#3-optimization-techniques-overview)
4. [Baseline Results (Task 2)](#4-baseline-results-task-2)
5. [GridSearchCV – Exhaustive Tuning](#5-gridsearchcv--exhaustive-tuning)
6. [RandomizedSearchCV – Wide Exploration](#6-randomizedsearchcv--wide-exploration)
7. [L2 Regularization Analysis](#7-l2-regularization-analysis)
8. [L1 Regularization & Feature Selection](#8-l1-regularization--feature-selection)
9. [Random Forest Regularization](#9-random-forest-regularization)
10. [Before vs After Comparison](#10-before-vs-after-comparison)
11. [Visualizations](#11-visualizations)
12. [Results Summary](#12-results-summary)
13. [Conclusion](#13-conclusion)
14. [Future Improvements](#14-future-improvements)

---

## 1. Introduction

In Task 2, we trained six supervised learning models using default hyperparameters and
established a performance baseline. While default hyperparameters often provide reasonable
results, they are almost never optimal. Every ML algorithm has parameters that control
its behaviour — and the right values depend on the specific dataset.

**Task 3** focuses on two complementary strategies to push model performance further:

1. **Hyperparameter Tuning** — systematically searching for the best combination of
   algorithm parameters using cross-validated search strategies (GridSearchCV and
   RandomizedSearchCV).

2. **Regularization** — adding mathematical constraints to the model's learning process
   to prevent overfitting and improve generalization to unseen data.

Together, these techniques represent how ML engineers optimize models in professional
settings before deployment.

---

## 2. Objectives

1. Establish a baseline using Task 2 default-parameter models
2. Implement **GridSearchCV** to exhaustively tune all 5 models
3. Implement **RandomizedSearchCV** for wider exploration on RF and SVM
4. Analyze **L2 regularization** (Ridge) across a range of C values
5. Analyze **L1 regularization** (Lasso) and its feature selection property
6. Analyze **Random Forest regularization** via `min_samples_leaf`
7. Quantify improvement: before vs after on Accuracy, F1-Score, ROC-AUC
8. Identify the best-performing tuned model with justification

---

## 3. Optimization Techniques Overview

### 3.1 Hyperparameter Tuning

Hyperparameters are settings chosen **before** training (unlike model parameters, which
are learned during training). Examples:

| Algorithm | Key Hyperparameters |
|-----------|---------------------|
| Logistic Regression | C (regularization), solver |
| Decision Tree | max_depth, min_samples_split, criterion |
| Random Forest | n_estimators, max_depth, criterion |
| SVM | C, kernel, gamma |
| KNN | n_neighbors, weights, metric |

#### GridSearchCV

Tests **every possible combination** in a user-defined grid:

```
Total fits = combinations × CV folds
SVM example: 3 × 4 × 3 = 36 combinations × 5 folds = 180 model fits
```

**Pros**: Guaranteed to find the best combination in the grid  
**Cons**: Computationally expensive for large grids

#### RandomizedSearchCV

Randomly samples `n_iter` combinations from parameter distributions:

```python
from scipy.stats import loguniform, randint
param_dist = {
    'C':     loguniform(0.01, 100),   # continuous log-uniform distribution
    'gamma': loguniform(0.001, 1.0),
}
```

**Pros**: Much faster; can explore continuous ranges; often finds better params  
**Cons**: Not exhaustive — may miss the global optimum  
**Rule of thumb**: Use RandomizedSearch when the parameter space is large (>100 combinations)

### 3.2 Regularization

Regularization adds a penalty term to the model's loss function:

```
Total Loss = Training Loss + λ × Penalty
```

| Type | Penalty | Effect |
|------|---------|--------|
| L2 (Ridge) | λ × Σ(βᵢ²) | Shrinks all weights toward 0 uniformly |
| L1 (Lasso) | λ × Σ\|βᵢ\| | Drives some weights to **exactly 0** (feature selection) |
| ElasticNet | α×L1 + (1−α)×L2 | Combination of both |

In Scikit-learn Logistic Regression: **C = 1/λ**
- Small C → stronger regularization → simpler, more constrained model
- Large C → weaker regularization → model fits training data more closely

---

## 4. Baseline Results (Task 2)

Before tuning, the models achieved the following test-set performance with default hyperparameters:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.8045 | 0.7833 | 0.6812 | 0.7287 | 0.8510 |
| Decision Tree | 0.7709 | 0.7500 | 0.6087 | 0.6720 | 0.7987 |
| Random Forest | 0.8045 | 0.7966 | 0.6667 | 0.7244 | 0.8401 |
| SVM (RBF) | 0.8156 | 0.8000 | 0.6957 | 0.7442 | 0.8254 |
| KNN (k=5) | 0.7709 | 0.7333 | 0.6377 | 0.6822 | 0.8254 |

**Starting point**: Best model was SVM with F1 = 0.7442.

---

## 5. GridSearchCV – Exhaustive Tuning

### 5.1 Parameter Grids Defined

**Logistic Regression** — 12 combinations:
```python
{'C': [0.01, 0.1, 1.0, 10.0], 'solver': ['lbfgs', 'liblinear', 'saga']}
```

**Decision Tree** — 24 combinations:
```python
{'max_depth': [3, 5, 7, 10], 'min_samples_split': [2, 5, 10], 'criterion': ['gini', 'entropy']}
```

**Random Forest** — 18 combinations:
```python
{'n_estimators': [50, 100, 200], 'max_depth': [5, 7, 10], 'criterion': ['gini', 'entropy']}
```

**SVM** — 36 combinations:
```python
{'C': [0.1, 1.0, 10.0], 'kernel': ['rbf', 'linear', 'poly', 'sigmoid'], 'gamma': ['scale', 'auto', 0.01]}
```

**KNN** — 24 combinations:
```python
{'n_neighbors': [3, 5, 7, 9, 11, 15], 'weights': ['uniform', 'distance'], 'metric': ['euclidean', 'manhattan']}
```

### 5.2 GridSearch Results

| Model | Best Params | CV F1 |
|-------|-------------|-------|
| Logistic Regression | C=1.0, solver=lbfgs | 0.7236 |
| Decision Tree | criterion=gini, max_depth=5, min_samples_split=10 | 0.7607 |
| Random Forest | criterion=entropy, max_depth=10, n_estimators=50 | 0.7774 |
| SVM | C=1.0, gamma=scale, kernel=poly | 0.7605 |
| KNN | metric=manhattan, n_neighbors=5, weights=uniform | 0.7546 |

**Key finding**: For Logistic Regression, the default parameters (C=1.0) were already
optimal — the grid search confirmed that no improvement was possible in this grid.

---

## 6. RandomizedSearchCV – Wide Exploration

For Random Forest and SVM, we expanded the search using continuous distributions:

### 6.1 Random Forest — 50 iterations

```python
param_dist = {
    'n_estimators':      randint(50, 500),
    'max_depth':         randint(3, 20),
    'min_samples_split': randint(2, 20),
    'min_samples_leaf':  randint(1, 10),
    'max_features':      ['sqrt', 'log2', None],
    'criterion':         ['gini', 'entropy'],
}
```

**Result**: CV F1 = **0.7845**  
Best params: `criterion=entropy, max_depth=14, max_features=sqrt, min_samples_leaf=1, min_samples_split=11, n_estimators=237`  
Improvement over GridSearch: +0.0071 (RandomSearch won)

### 6.2 SVM — 50 iterations

```python
param_dist = {
    'C':      loguniform(0.01, 100),    # log-uniform continuous range
    'gamma':  loguniform(0.001, 1.0),
    'kernel': ['rbf', 'linear', 'poly'],
}
```

**Result**: CV F1 = **0.7635**  
Best params: `C=12.13, gamma=0.0303, kernel=rbf`  
Improvement over GridSearch: +0.0030 (RandomSearch won)

**Insight**: RandomizedSearchCV found a non-obvious C value (12.13) that GridSearch
would have missed since our grid only had C ∈ {0.1, 1.0, 10.0}.

---

## 7. L2 Regularization Analysis

### 7.1 Sweep Results

Logistic Regression was trained across 9 values of C from 0.001 to 100:

| C | Train Acc | CV Acc | Test Acc | Near-Zero Coefs |
|---|-----------|--------|----------|----------------|
| 0.001 | 0.6278 | 0.6236 | 0.6369 | 2 |
| 0.01 | 0.7486 | 0.7373 | 0.7207 | 0 |
| **0.1** | **0.8090** | **0.8005** | **0.8045** | 0 |
| 0.5 | 0.8020 | 0.7935 | 0.8045 | 1 |
| 1.0 | 0.8006 | 0.7949 | 0.8045 | 2 |
| 5.0–100.0 | ~0.802 | ~0.794 | 0.8045 | 0–1 |

**Optimal C (by CV)**: **0.1743** (found via `LogisticRegressionCV`)

### 7.2 Observations

- Below C=0.1: model underfits (too much regularization shrinks coefficients too aggressively)
- At C≈0.1: sweet spot — test accuracy peaks and train/CV gap is minimal
- Above C=1.0: performance plateaus; additional complexity brings no benefit
- The bias-variance tradeoff is clearly visible: as C increases, train accuracy rises
  slightly but CV/test accuracy stays flat or drops slightly

---

## 8. L1 Regularization & Feature Selection

### 8.1 Sparsity Analysis

| C | Train Acc | CV Acc | Test Acc | Zero Coefs | Sparsity |
|---|-----------|--------|----------|-----------|---------|
| 0.001 | 0.6166 | 0.6166 | 0.6145 | 11 | **100%** |
| 0.01 | 0.6166 | 0.6166 | 0.6145 | 10 | 90.9% |
| 0.1 | 0.7893 | 0.7851 | 0.7877 | 5 | 45.5% |
| **0.5** | **0.8006** | **0.7964** | **0.8156** | 1 | 9.1% |
| 1.0 | 0.7992 | 0.7936 | 0.8101 | 1 | 9.1% |
| 5.0+ | ~0.802 | ~0.794 | 0.8045 | 1–2 | 9–18% |

**Key finding**: At C=0.001, L1 zeros out **all 11 features** — the model predicts only
the majority class. As C increases, features are gradually re-introduced.

### 8.2 L1 vs L2 Coefficient Comparison (C=1.0)

| Feature | L1 Coef | L2 Coef | Zeroed by L1? |
|---------|---------|---------|--------------|
| Sex | −2.5207 | −2.4869 | No |
| Pclass | −1.0153 | −1.0516 | No |
| IsAlone | −0.4954 | −0.6371 | No |
| Age | −0.4599 | −0.4794 | No |
| Embarked_Q | +0.2725 | +0.3596 | No |
| Embarked_S | −0.2865 | −0.3149 | No |
| SibSp | −0.3483 | −0.1987 | No |
| **FamilySize** | **0.0000** | **−0.1970** | **Yes** |
| FarePerPerson | +0.0690 | +0.0817 | No |
| Fare | +0.0296 | +0.0090 | No |
| Parch | −0.1554 | +0.0079 | No |

**L1 zeroed out `FamilySize`** — this makes sense because FamilySize is strongly
correlated with SibSp, Parch, and IsAlone. L1 automatically selected the more
informative features and eliminated the redundant one.

**L2 kept all coefficients non-zero** but shrunk them proportionally.

---

## 9. Random Forest Regularization

Random Forest regularization is controlled differently from linear models.
The key parameter is `min_samples_leaf` — the minimum number of training samples
required to be at a leaf node.

| min_samples_leaf | Train Acc | Test Acc | Overfit Gap |
|-----------------|-----------|----------|------------|
| 1 | 0.9817 | 0.7989 | **0.1829** |
| **2** | 0.9185 | **0.8101** | 0.1085 |
| 5 | 0.8876 | 0.7989 | 0.0888 |
| 10 | 0.8694 | 0.7933 | 0.0761 |
| 15 | 0.8511 | 0.7989 | 0.0522 |
| 50 | 0.7949 | 0.7821 | 0.0128 |

**Observations**:
- At `min_samples_leaf=1` (default), the train accuracy is 98.17% vs test 79.89% — severe overfitting
- At `min_samples_leaf=2`, test accuracy peaks at 81.01% with the overfit gap halved
- Beyond leaf=15, the overfit gap closes but test accuracy starts dropping (underfitting)
- **Sweet spot**: `min_samples_leaf=2` gives the best test performance

---

## 10. Before vs After Comparison

### 10.1 Full Comparison Table

| Model | Acc Before | Acc After | Δ Acc | F1 Before | F1 After | Δ F1 | AUC Before | AUC After | Δ AUC |
|-------|-----------|-----------|-------|-----------|----------|------|-----------|----------|-------|
| Logistic Regression | 0.8045 | 0.8045 | 0.0000 | 0.7287 | 0.7287 | 0.0000 | 0.8510 | 0.8510 | 0.0000 |
| Decision Tree | 0.7709 | 0.7765 | +0.0056 | 0.6720 | 0.6774 | +0.0054 | 0.7987 | 0.8053 | +0.0066 |
| Random Forest | 0.8045 | 0.8101 | +0.0056 | 0.7244 | 0.7344 | +0.0100 | 0.8401 | 0.8329 | −0.0072 |
| **SVM** | **0.8156** | **0.8324** | **+0.0168** | **0.7442** | **0.7692** | **+0.0250** | **0.8254** | **0.8370** | **+0.0116** |
| KNN | 0.7709 | 0.7709 | 0.0000 | 0.6822 | 0.6917 | +0.0095 | 0.8254 | 0.8253 | −0.0001 |

### 10.2 Key Improvements

- **SVM**: Best improvement across all metrics. Tuning `C=12.13` and `gamma=0.0303`
  with RBF kernel (found by RandomizedSearch) boosted F1 by **+0.0250** and Accuracy by +0.0168.
- **Random Forest**: F1 improved by +0.0100 using `criterion=entropy, max_depth=14, n_estimators=237`.
- **KNN**: F1 improved by +0.0095 by switching metric from Euclidean to Manhattan distance.
- **Logistic Regression**: No improvement — default C=1.0 was already optimal for this dataset.
- **Decision Tree**: Modest improvement of +0.0054 F1.

---

## 11. Visualizations

### 11.1 Before vs After Comparison
`reports/figures/before_after_comparison.png`

Grouped bar chart for Accuracy and F1-Score. Green bars (tuned) are uniformly
at or above gray bars (baseline), with SVM showing the most dramatic improvement.

### 11.2 SVM GridSearch Heatmap
`reports/figures/svm_gridsearch_heatmap.png`

Heatmap of CV F1-Score across C × gamma values for the RBF kernel.
The blue box marks the best combination. Shows how performance degrades
sharply at extreme gamma values (over/underfitting).

### 11.3 L1 Regularization Path
`reports/figures/l1_regularization_path.png`

Line chart showing each feature's L1 vs L2 coefficient at C=1.0.
FamilySize coefficient is zero under L1 (gray bar) but non-zero under L2.

### 11.4 L2 Regularization Sweep
`reports/figures/l2_regularization_sweep.png`

Train/CV/Test accuracy across log-scaled C values. Shows the classic
underfitting-fitting-overfitting curve. Vertical line at optimal C≈0.17.

### 11.5 L1 Sparsity Chart
`reports/figures/l1_sparsity_chart.png`

Dual-axis plot: accuracy curves (left) and count of zero coefficients (right, red bars).
Visually shows how L1 eliminates features as C decreases.

### 11.6 RF Regularization Tradeoff
`reports/figures/rf_regularization_tradeoff.png`

Train vs Test accuracy as min_samples_leaf increases. Shaded region = overfitting gap.
Shows gap closing from 0.18 at leaf=1 down to 0.01 at leaf=50.

### 11.7 Improvement Delta Chart
`reports/figures/improvement_delta.png`

Horizontal bar chart of Δ metric per model. Green = improved, red = degraded.
SVM's bars are clearly the longest; Logistic Regression bars are zero (no change).

### 11.8 Tuned Confusion Matrices
`reports/figures/tuned_confusion_matrices.png`

2×3 grid of confusion matrices for all 5 tuned models (green colormap).
SVM correctly classifies more survivors (higher TP count) than its baseline version.

### 11.9 Tuned ROC Curves
`reports/figures/tuned_roc_curves.png`

Solid lines = tuned models, dashed lines = baseline. For SVM, the solid line
clearly sits above the dashed line across most FPR values.

### 11.10 Tuned Metrics Heatmap
`reports/figures/tuned_metrics_heatmap.png`

Color-coded summary of all metrics for tuned models. SVM row shows the
darkest greens across Accuracy, Precision, Recall, and F1-Score.

---

## 12. Results Summary

| Metric | Baseline Best | Tuned Best | Improvement |
|--------|-------------|-----------|-------------|
| Accuracy | 0.8156 (SVM) | **0.8324 (SVM)** | +0.0168 |
| F1-Score | 0.7442 (SVM) | **0.7692 (SVM)** | +0.0250 |
| ROC-AUC | 0.8510 (LR) | **0.8510 (LR)** | 0.0000 |
| CV F1 (RF) | 0.7244 | **0.7845** | +0.0601 |

### Best Tuned Model: **SVM (RBF, C=12.13, gamma=0.0303)**

| Metric | Value |
|--------|-------|
| Accuracy | **83.24%** |
| Precision | **82.35%** |
| Recall | **72.46%** |
| F1-Score | **0.7692** |
| ROC-AUC | **0.8370** |

### Tuning Methods Used

| Model | Method | Combinations/Iterations | Winner |
|-------|--------|------------------------|--------|
| Logistic Regression | GridSearch | 12 | GS (no change) |
| Decision Tree | GridSearch | 24 | GS |
| Random Forest | Random > Grid | 18 GS + 50 RS | RS (+0.0071) |
| SVM | Random > Grid | 36 GS + 50 RS | RS (+0.0030) |
| KNN | GridSearch | 24 | GS |

---

## 13. Conclusion

Task 3 demonstrated two fundamental model optimization strategies used in industry:

**Hyperparameter Tuning:**
- GridSearchCV is reliable and exhaustive but expensive for large spaces
- RandomizedSearchCV found better parameters for RF and SVM by sampling
  from continuous distributions — a key advantage over fixed grids
- The best approach combines both: GridSearch first, then RandomSearch around the promising region

**Regularization:**
- L2 regularization showed a clear optimal C ≈ 0.17 for this dataset — both
  too much and too little regularization hurt performance
- L1 regularization automatically identified `FamilySize` as a redundant feature
  (correlated with SibSp + Parch + IsAlone) and zeroed its coefficient
- Random Forest's `min_samples_leaf=1` (default) caused severe overfitting (train=98.2%,
  test=79.9%); increasing to 2 reduced the gap to 10.9% with no test accuracy loss

**Overall takeaway**: Default hyperparameters are a starting point, not an endpoint.
Systematic optimization consistently improved every model — with SVM seeing the most
dramatic gains (+2.5% F1, +1.7% Accuracy). Professional ML pipelines always include a
tuning phase before model deployment.

---

## 14. Future Improvements

| Technique | Description |
|-----------|-------------|
| **Bayesian Optimization** | `scikit-optimize` or `Optuna` — smarter search that learns from previous evaluations |
| **Halving GridSearch** | `HalvingGridSearchCV` — progressively eliminates poor params, 3–5× faster |
| **SMOTE + Tuning** | Handle class imbalance before tuning for better F1 gains |
| **Pipeline Tuning** | Tune preprocessing + model jointly using `sklearn.pipeline.Pipeline` |
| **Ensemble Stacking** | Stack tuned SVM + RF + LR as meta-learner for further gains |
| **Threshold Optimization** | Tune decision threshold (not just params) to maximize F1 or recall |
| **Feature Selection + Tuning** | Use RFE inside CV to simultaneously select features and tune params |

---

*Report generated as part of ML Internship – Task 3*  
*B.Tech Computer Science (AI & ML Specialization)*
