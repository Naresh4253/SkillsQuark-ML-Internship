"""
model_evaluation.py
===================
Detailed evaluation utilities for Task 2 supervised learning models.

Covers
------
- Confusion matrix analysis
- ROC curve data
- Precision-Recall curve data
- Learning curve analysis
- Model comparison report

Author  : ML Internship – Task 2
Version : 1.0.0
PEP8    : Compliant
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import learning_curve


# ──────────────────────────────────────────────────────────────
# 1. DETAILED CONFUSION MATRIX ANALYSIS
# ──────────────────────────────────────────────────────────────

def analyze_confusion_matrix(y_true, y_pred,
                              model_name: str = "") -> dict:
    """
    Compute and interpret the confusion matrix.

    Terminology
    -----------
    TN (True Negative)  : Correctly predicted "Did not survive"
    FP (False Positive) : Predicted "Survived" but actually didn't (Type I error)
    FN (False Negative) : Predicted "Did not survive" but actually survived (Type II error)
    TP (True Positive)  : Correctly predicted "Survived"

    In medical/survival contexts, FN (missing actual survivors) is
    often considered more costly than FP.

    Parameters
    ----------
    y_true     : array-like – actual labels
    y_pred     : array-like – predicted labels
    model_name : str

    Returns
    -------
    dict : {TN, FP, FN, TP, specificity, sensitivity}

    Example
    -------
    >>> result = analyze_confusion_matrix(y_test, y_pred, "Random Forest")
    TN: 108  FP: 14
    FN: 20   TP: 37
    Sensitivity (Recall): 0.649
    Specificity:          0.885
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    result = {
        'TN': int(tn), 'FP': int(fp),
        'FN': int(fn), 'TP': int(tp),
        'Sensitivity': round(sensitivity, 4),
        'Specificity':  round(specificity, 4),
    }

    print(f"\n  Confusion Matrix – {model_name}")
    print(f"  ┌─────────────────────────────┐")
    print(f"  │          Predicted          │")
    print(f"  │   Not Survived │  Survived  │")
    print(f"  ├────────────────┼────────────┤")
    print(f"  │ TN = {tn:5d}     │ FP = {fp:5d} │  ← Actual: Not Survived")
    print(f"  │ FN = {fn:5d}     │ TP = {tp:5d} │  ← Actual: Survived")
    print(f"  └─────────────────────────────┘")
    print(f"  Sensitivity (Recall): {sensitivity:.4f}")
    print(f"  Specificity         : {specificity:.4f}")

    return result


# ──────────────────────────────────────────────────────────────
# 2. ROC CURVE DATA
# ──────────────────────────────────────────────────────────────

def get_roc_data(models: dict, X_test, y_test) -> dict:
    """
    Compute ROC curve (FPR, TPR) and AUC for each model.

    ROC Curve Explanation
    ---------------------
    - X-axis: False Positive Rate = FP / (FP + TN)
    - Y-axis: True Positive Rate  = TP / (TP + FN) = Recall
    - AUC: Area Under Curve (1.0 = perfect, 0.5 = random guess)
    - A good model has AUC > 0.75 (closer to top-left corner)

    Parameters
    ----------
    models : dict – {name: trained_model}
    X_test : test features
    y_test : true labels

    Returns
    -------
    dict : {model_name: {'fpr', 'tpr', 'auc'}}
    """
    roc_data = {}
    print("\nROC-AUC Scores:")
    print("-" * 35)
    for name, model in models.items():
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            roc_data[name] = {'fpr': fpr, 'tpr': tpr, 'auc': round(roc_auc, 4)}
            print(f"  {name:22s}: AUC = {roc_auc:.4f}")

    return roc_data


# ──────────────────────────────────────────────────────────────
# 3. PRECISION-RECALL CURVE DATA
# ──────────────────────────────────────────────────────────────

def get_precision_recall_data(models: dict, X_test, y_test) -> dict:
    """
    Compute Precision-Recall curve for each model.

    Why Precision-Recall?
    ---------------------
    When classes are imbalanced (our dataset: 62% vs 38%),
    ROC can be overly optimistic. PR curves show performance
    specifically on the positive class (Survived=1).

    Average Precision (AP) summarizes the PR curve as a
    weighted mean of precisions at each threshold.

    Parameters
    ----------
    models : dict
    X_test : test features
    y_test : true labels

    Returns
    -------
    dict : {model_name: {'precision', 'recall', 'ap'}}
    """
    pr_data = {}
    print("\nAverage Precision (PR) Scores:")
    print("-" * 35)
    for name, model in models.items():
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
            precision, recall, _ = precision_recall_curve(y_test, y_prob)
            ap = average_precision_score(y_test, y_prob)
            pr_data[name] = {
                'precision': precision,
                'recall': recall,
                'ap': round(ap, 4)
            }
            print(f"  {name:22s}: AP = {ap:.4f}")

    return pr_data


# ──────────────────────────────────────────────────────────────
# 4. LEARNING CURVE DATA
# ──────────────────────────────────────────────────────────────

def get_learning_curve_data(model, X, y,
                             model_name: str = "",
                             cv: int = 5) -> dict:
    """
    Compute learning curve to diagnose bias vs variance.

    Learning Curve Interpretation
    -----------------------------
    - High train score, low test score  → OVERFITTING (high variance)
    - Low train AND test score           → UNDERFITTING (high bias)
    - Train ≈ test score (both high)     → Good fit (well-generalizing)

    The curve shows how performance changes as training size grows.
    If adding more data still improves test score, more data would help.

    Parameters
    ----------
    model      : sklearn estimator
    X          : full feature matrix
    y          : full target vector
    model_name : str
    cv         : int – number of folds

    Returns
    -------
    dict : {train_sizes, train_scores_mean, test_scores_mean}
    """
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y,
        cv=cv, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy'
    )

    return {
        'model_name': model_name,
        'train_sizes': train_sizes,
        'train_mean':  train_scores.mean(axis=1),
        'train_std':   train_scores.std(axis=1),
        'test_mean':   test_scores.mean(axis=1),
        'test_std':    test_scores.std(axis=1),
    }


# ──────────────────────────────────────────────────────────────
# 5. FULL COMPARISON REPORT
# ──────────────────────────────────────────────────────────────

def print_comparison_report(results_df: pd.DataFrame,
                              cv_df: pd.DataFrame) -> None:
    """
    Print a formatted comparison report of all models.

    Parameters
    ----------
    results_df : DataFrame – test-set evaluation metrics
    cv_df      : DataFrame – cross-validation results
    """
    print("\n" + "=" * 70)
    print("  SUPERVISED LEARNING – COMPLETE MODEL COMPARISON REPORT")
    print("=" * 70)

    combined = results_df.join(cv_df)

    print("\n📊 All Metrics:")
    print(combined.to_string())

    # Rankings
    print("\n\n🏆 Model Rankings:")
    print("─" * 45)

    metrics_to_rank = ['Accuracy', 'F1-Score', 'ROC-AUC']
    for metric in metrics_to_rank:
        if metric in combined.columns:
            ranked = combined[metric].sort_values(ascending=False)
            print(f"\n  By {metric}:")
            for i, (model, val) in enumerate(ranked.items(), 1):
                medal = ['🥇', '🥈', '🥉', '  4.', '  5.', '  6.'][i - 1]
                print(f"    {medal} {model:22s}: {val:.4f}")

    # Recommendation
    best_f1 = combined['F1-Score'].idxmax()
    best_auc = combined['ROC-AUC'].idxmax() if 'ROC-AUC' in combined else None

    print("\n\n💡 Recommendation:")
    print(f"  Best overall model (F1-Score): {best_f1}")
    if best_auc:
        print(f"  Best ranking model (ROC-AUC):  {best_auc}")
    print()
    print("  For Titanic survival prediction (imbalanced classes),")
    print("  F1-Score and ROC-AUC are more reliable than Accuracy alone.")
