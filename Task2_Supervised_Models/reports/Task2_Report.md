# Task 2 – Building Supervised Learning Models
## Machine Learning Internship Report

---

| Field | Details |
|-------|---------|
| **Task** | Task 2 – Supervised Learning Model Implementation & Comparison |
| **Dataset** | Titanic Passenger Dataset (real, 891 rows) |
| **Technology** | Python, Scikit-learn, Pandas, Matplotlib, Seaborn |
| **Input** | `data/cleaned_dataset.csv` (from Task 1) |
| **Output** | 6 trained models + evaluation report + 10 visualizations |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Objectives](#2-objectives)
3. [Dataset Description](#3-dataset-description)
4. [Algorithms Implemented](#4-algorithms-implemented)
5. [Methodology](#5-methodology)
6. [Model Results](#6-model-results)
7. [Visualizations](#7-visualizations)
8. [Model Comparison & Analysis](#8-model-comparison--analysis)
9. [Results Summary](#9-results-summary)
10. [Conclusion](#10-conclusion)
11. [Future Improvements](#11-future-improvements)

---

## 1. Introduction

Building upon the cleaned Titanic dataset from Task 1, this project implements and compares
**six supervised machine learning classification algorithms** to predict passenger survival.

Supervised learning is the most widely used form of machine learning in industry. A model
learns a mapping from input features (X) to a target label (y) using labeled training
examples, then generalizes to make predictions on unseen data.

The Titanic survival prediction problem is a **binary classification** task:
- Class 0 → Passenger did **not** survive
- Class 1 → Passenger **survived**

---

## 2. Objectives

1. Implement 6 supervised learning algorithms using Scikit-learn
2. Train each model on 80% of the data (712 samples)
3. Evaluate each model on the remaining 20% (179 samples)
4. Validate with 5-fold cross-validation to detect overfitting
5. Compare models using Accuracy, Precision, Recall, F1-Score, ROC-AUC
6. Identify the best-performing model with justification
7. Visualize model behavior: confusion matrices, ROC curves, learning curves

---

## 3. Dataset Description

The dataset used is the **real Titanic dataset** (891 rows × 11 features) preprocessed in Task 1.

| Feature | Type | Description |
|---------|------|-------------|
| Pclass | int | Passenger class (1=Upper, 2=Mid, 3=Lower) |
| Sex | int | Gender (0=female, 1=male) |
| Age | float | Age (Standard Scaled) |
| SibSp | int | Siblings/spouses aboard |
| Parch | int | Parents/children aboard |
| Fare | float | Ticket fare (Standard Scaled) |
| Embarked_Q | int | Embarked at Queenstown (OHE) |
| Embarked_S | int | Embarked at Southampton (OHE) |
| FamilySize | int | Total family members (SibSp+Parch+1) |
| IsAlone | int | 1 if traveling alone |
| FarePerPerson | float | Fare ÷ FamilySize (Standard Scaled) |

**Target**: `Survived` (0 or 1)  
**Class balance**: 61.8% did not survive, 38.2% survived

---

## 4. Algorithms Implemented

### 4.1 Logistic Regression

A linear model that computes the probability of class membership using the **sigmoid function**:

```
P(y=1|X) = 1 / (1 + e^(−(β₀ + β₁X₁ + ... + βₙXₙ)))
```

**Strengths**: Fast, interpretable, works well when classes are linearly separable  
**Weaknesses**: Cannot model non-linear decision boundaries  
**Parameters used**: `C=1.0` (regularization), `max_iter=1000`

### 4.2 Decision Tree

A tree-structured model that partitions the feature space with binary splits based on
feature thresholds. Each leaf node stores a class prediction.

```
Split criterion: Gini Impurity = 1 − Σ(pᵢ²)
```

**Strengths**: Highly interpretable, handles non-linearity  
**Weaknesses**: Prone to overfitting without depth limits  
**Parameters used**: `max_depth=5`, `min_samples_split=10`

### 4.3 Random Forest

An **ensemble** of 100 decision trees trained on random bootstrap samples with
random feature subsets (bagging). Final prediction is by majority vote.

```
Final Vote = mode({Tree₁(X), Tree₂(X), ..., Tree₁₀₀(X)})
```

**Strengths**: Reduces overfitting, handles missing features, feature importance  
**Weaknesses**: Less interpretable than single tree  
**Parameters used**: `n_estimators=100`, `max_depth=7`

### 4.4 Support Vector Machine (SVM)

Finds the **maximum-margin hyperplane** separating classes. Uses the RBF kernel
to project data into higher-dimensional space where it becomes linearly separable.

```
Kernel: K(x, x') = exp(−γ ‖x − x'‖²)
```

**Strengths**: Excellent for small-medium datasets, handles high-dimensional spaces  
**Weaknesses**: Slow on large datasets, kernel choice matters  
**Parameters used**: `kernel='rbf'`, `C=1.0`, `gamma='scale'`, `probability=True`

### 4.5 K-Nearest Neighbors (KNN)

Predicts the class of a new point based on the **majority vote** of its k=5 nearest
neighbors in the training set (Euclidean distance).

```
d(p, q) = √(Σ(pᵢ − qᵢ)²)
```

**Strengths**: Simple, no training phase, naturally multi-class  
**Weaknesses**: Slow at prediction time, sensitive to feature scaling  
**Parameters used**: `n_neighbors=5`, `metric='minkowski'` (Euclidean)

### 4.6 Naive Bayes (Gaussian)

Applies Bayes' theorem assuming **feature independence** (the "naive" assumption).
Uses Gaussian distribution to model continuous features.

```
P(y|X) ∝ P(y) × Π P(xᵢ|y)
```

**Strengths**: Extremely fast, works well with small data, probabilistic output  
**Weaknesses**: Independence assumption rarely holds in practice  
**Parameters used**: `var_smoothing=1e-9`

---

## 5. Methodology

### 5.1 Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
```

- **Train**: 712 samples (80%)
- **Test**: 179 samples (20%)
- `stratify=y` ensures both splits have the same class proportions (~62/38%)

### 5.2 Evaluation Metrics

| Metric | Formula | When to Use |
|--------|---------|-------------|
| Accuracy | (TP+TN)/Total | Balanced classes |
| Precision | TP/(TP+FP) | When false positives are costly |
| Recall | TP/(TP+FN) | When false negatives are costly |
| F1-Score | 2×P×R/(P+R) | Imbalanced classes |
| ROC-AUC | Area under ROC | Ranking quality / threshold-independent |

For Titanic (imbalanced), **F1-Score and ROC-AUC** are the primary metrics.

### 5.3 Cross-Validation

5-fold cross-validation was performed on the full dataset (891 samples) to get
unbiased performance estimates. The CV mean accuracy ± std is reported.

---

## 6. Model Results

### 6.1 Test Set Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.8045 | 0.7833 | 0.6812 | 0.7287 | 0.8510 |
| Decision Tree | 0.7765 | 0.7636 | 0.6087 | 0.6774 | 0.8053 |
| **Random Forest** | **0.8101** | **0.7966** | 0.6812 | 0.7344 | 0.8357 |
| **SVM** | 0.8156 | 0.8000 | **0.6957** | **0.7442** | 0.8254 |
| KNN | 0.7709 | 0.7333 | 0.6377 | 0.6822 | 0.8254 |
| Naive Bayes | 0.7709 | 0.7500 | 0.6087 | 0.6720 | 0.8096 |

### 6.2 Cross-Validation Results

| Model | CV Mean Accuracy | CV Std |
|-------|-----------------|--------|
| Logistic Regression | 0.8014 | ±0.0177 |
| Decision Tree | 0.8193 | ±0.0265 |
| Random Forest | 0.8193 | ±0.0322 |
| SVM | **0.8205** | **±0.0124** |
| KNN | 0.7890 | ±0.0251 |
| Naive Bayes | 0.7710 | ±0.0183 |

**SVM has the best CV accuracy (0.8205) with the lowest std (±0.0124)** — meaning it
is the most consistent and generalizable model across different data splits.

---

## 7. Visualizations

### 7.1 Model Comparison Bar Chart
`reports/figures/model_comparison.png`

Grouped bar chart comparing Accuracy, Precision, Recall, F1-Score for all 6 models.
SVM and Random Forest show the highest bars consistently.

### 7.2 Confusion Matrices
`reports/figures/confusion_matrices.png`

2×3 grid of confusion matrices. Key observations:
- Logistic Regression and SVM classify more survivors correctly (higher TP)
- All models tend to be conservative — they miss some survivors (FN > FP)

### 7.3 ROC Curves
`reports/figures/roc_curves.png`

All models are plotted against the random baseline (AUC=0.5).
Logistic Regression achieves the highest AUC (0.851), meaning it ranks
survival probability the best even if its decision threshold isn't optimal.

### 7.4 Precision-Recall Curves
`reports/figures/precision_recall_curves.png`

PR curves for all models against a baseline equal to the class prevalence (38%).
SVM and Random Forest maintain high precision at moderate recall values.

### 7.5 Feature Importance
`reports/figures/feature_importance.png`

Top features for Random Forest:
1. Sex (~25%) — gender was the strongest survival predictor
2. Fare (~20%) — higher fare correlated with higher class and survival
3. Age (~18%) — younger passengers (children) had better survival rates
4. FarePerPerson (~12%)
5. Pclass (~10%)

### 7.6 Learning Curves
`reports/figures/learning_curves.png`

Learning curves for Random Forest, Logistic Regression, and SVM:
- Random Forest: train score high, CV score converges → slight overfitting
- Logistic Regression: train ≈ CV (both ~0.80) → well-fitted, low variance
- SVM: consistent convergence → best generalization behavior

### 7.7 Cross-Validation Comparison
`reports/figures/cv_comparison.png`

Bar chart with error bars (±1 std). SVM has the smallest error bar,
indicating it is the most stable model across different data folds.

### 7.8 Decision Tree Structure
`reports/figures/decision_tree.png`

The first split is on **Sex** (feature 2, threshold = 0.5):
- `Sex ≤ 0.5` (female) → higher survival probability
- `Sex > 0.5` (male) → lower survival probability
This confirms gender as the primary predictor, matching historical accounts.

### 7.9 Prediction Probability Distributions
`reports/figures/prediction_distributions.png`

Histograms of predicted P(Survived) split by actual class.
Well-calibrated models show two distinct peaks: one near 0 (for non-survivors)
and one near 1 (for survivors). SVM shows the cleanest separation.

### 7.10 Metrics Heatmap
`reports/figures/metrics_heatmap.png`

Color-coded heatmap of all metrics per model. Darker green = better score.
SVM and Random Forest show the consistently darkest greens across all metrics.

---

## 8. Model Comparison & Analysis

### 8.1 Best Models by Metric

| Metric | Best Model | Score |
|--------|-----------|-------|
| Accuracy | SVM | 0.8156 |
| Precision | SVM | 0.8000 |
| Recall | SVM | 0.6957 |
| F1-Score | SVM | 0.7442 |
| ROC-AUC | Logistic Regression | 0.8510 |
| CV Accuracy | SVM | 0.8205 ± 0.0124 |

### 8.2 Detailed Model Analysis

**SVM (Recommended)**
- Best overall: highest Accuracy, Precision, Recall, F1-Score
- Lowest CV std (±0.0124) → most consistent
- RBF kernel handles the non-linear boundary between classes well

**Logistic Regression (Runner-up)**
- Highest ROC-AUC (0.851) → best at ranking survival probability
- Fast to train, interpretable coefficients
- Ideal baseline model for production

**Random Forest (Close second)**
- Accuracy only 0.005 below SVM
- Provides feature importance — valuable for explainability
- Slightly higher variance in CV (±0.032)

**Decision Tree (Moderate)**
- Lowest test accuracy (0.7765) but good CV score (0.8193)
- Shows potential overfitting (test < CV)
- Most interpretable (literal if-else rules)

**KNN and Naive Bayes (Below average)**
- Both at 0.7709 accuracy
- KNN: slow at prediction time, sensitive to scaling
- Naive Bayes: feature independence assumption violated here

### 8.3 Bias-Variance Analysis

From learning curves:
- **Logistic Regression**: Low bias, low variance → ideal
- **Random Forest**: Low bias, moderate variance → slight overfitting
- **SVM**: Low bias, lowest variance → best generalization

---

## 9. Results Summary

| Metric | Value |
|--------|-------|
| Dataset rows | 891 |
| Train samples | 712 (80%) |
| Test samples | 179 (20%) |
| Features used | 11 |
| Models trained | 6 |
| Best model | **SVM (RBF kernel)** |
| Best Test Accuracy | **81.56%** |
| Best F1-Score | **0.7442** |
| Best ROC-AUC | **0.8510** (Logistic Regression) |
| Best CV Accuracy | **82.05% ± 1.24%** (SVM) |

---

## 10. Conclusion

This project successfully implemented and compared **6 supervised learning algorithms**
for the Titanic survival classification problem.

**Key findings:**

1. **SVM with RBF kernel** is the best overall model, achieving the highest Accuracy
   (81.56%), F1-Score (0.7442), and the most consistent CV accuracy (0.8205 ± 0.0124).

2. **Logistic Regression** achieves the highest ROC-AUC (0.851), making it the best
   model for ranking survival probability across all decision thresholds.

3. **Gender (Sex)** remains the single most important feature, consistent with the
   historical "women and children first" evacuation policy.

4. All models generalize well (CV accuracy 77–82%), with test accuracy matching
   CV accuracy closely — no serious overfitting observed.

5. **F1-Score** is a more appropriate primary metric than Accuracy for this dataset
   due to class imbalance (62% vs 38%).

---

## 11. Future Improvements

| Improvement | Description |
|-------------|-------------|
| **Hyperparameter tuning** | Grid Search / Random Search / Bayesian Optimization on C, gamma, n_estimators |
| **Ensemble voting** | Combine SVM + Random Forest + Logistic Regression via VotingClassifier |
| **Class imbalance handling** | Apply SMOTE oversampling or `class_weight='balanced'` parameter |
| **Advanced models** | Try XGBoost, LightGBM, CatBoost for potential performance gains |
| **Feature engineering** | Extract title (Mr/Mrs/Miss) from Name for additional signal |
| **Threshold optimization** | Use Youden's J statistic to find optimal decision threshold per model |
| **SHAP values** | Use SHAP for model-agnostic feature importance explanation |

---

*Report generated as part of ML Internship – Task 2*  
*B.Tech Computer Science (AI & ML Specialization)*
