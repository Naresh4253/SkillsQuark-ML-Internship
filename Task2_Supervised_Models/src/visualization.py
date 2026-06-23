"""
visualization.py
================
All visualizations for Task 2: Supervised Learning Models.

Charts Generated
----------------
1.  Model comparison bar chart (all metrics)
2.  Confusion matrix grid (all 6 models)
3.  ROC curves (all models on one plot)
4.  Precision-Recall curves
5.  Feature importance (Random Forest + Decision Tree)
6.  Learning curves (best 2 models)
7.  Cross-validation score comparison
8.  Decision Tree visualization
9.  Prediction probability distributions
10. Metric radar chart

Author  : ML Internship – Task 2
Version : 1.0.0
PEP8    : Compliant
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import plot_tree
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import learning_curve

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F9F9F9",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})

FIGURES_DIR = "reports/figures"
COLORS = ["#2ECC71", "#3498DB", "#E74C3C", "#F39C12", "#9B59B6", "#1ABC9C"]


def _save(fig, filename):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved: {path}")


# ──────────────────────────────────────────────────────────────
# 1. MODEL COMPARISON BAR CHART
# ──────────────────────────────────────────────────────────────

def plot_model_comparison(results_df: pd.DataFrame) -> None:
    """
    Grouped bar chart comparing all models across 4 metrics:
    Accuracy, Precision, Recall, F1-Score.
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    df = results_df[metrics].copy()

    x = np.arange(len(df.index))
    width = 0.2
    fig, ax = plt.subplots(figsize=(14, 6))

    for i, metric in enumerate(metrics):
        bars = ax.bar(x + i * width, df[metric],
                      width=width, label=metric,
                      color=COLORS[i], edgecolor='white', linewidth=0.8)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f'{bar.get_height():.3f}',
                    ha='center', va='bottom', fontsize=7, rotation=45)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df.index, rotation=15, ha='right')
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison – All Metrics")
    ax.legend(loc='upper right')
    ax.axhline(0.8, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(len(df) - 0.3, 0.802, '0.80 threshold', fontsize=8, color='gray')
    plt.tight_layout()
    _save(fig, "model_comparison.png")


# ──────────────────────────────────────────────────────────────
# 2. CONFUSION MATRIX GRID
# ──────────────────────────────────────────────────────────────

def plot_confusion_matrices(models: dict, X_test, y_test) -> None:
    """
    2×3 grid of confusion matrices for all 6 models.
    """
    model_names = list(models.keys())
    n = len(model_names)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(14, 9))
    axes = axes.flatten()

    for i, name in enumerate(model_names):
        model = models[name]
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        sns.heatmap(cm, annot=True, fmt='d', ax=axes[i],
                    cmap='Blues', linewidths=1,
                    xticklabels=['Not Survived', 'Survived'],
                    yticklabels=['Not Survived', 'Survived'],
                    annot_kws={'size': 13, 'weight': 'bold'})

        acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
        axes[i].set_title(f"{name}\nAccuracy: {acc:.3f}")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Confusion Matrices – All Models", fontsize=15,
                 fontweight='bold', y=1.01)
    plt.tight_layout()
    _save(fig, "confusion_matrices.png")


# ──────────────────────────────────────────────────────────────
# 3. ROC CURVES
# ──────────────────────────────────────────────────────────────

def plot_roc_curves(models: dict, X_test, y_test) -> None:
    """
    All ROC curves on a single plot with AUC in legend.
    Diagonal = random classifier baseline.
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    for i, (name, model) in enumerate(models.items()):
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=COLORS[i], linewidth=2,
                    label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2,
            label='Random Classifier (AUC = 0.500)')
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color='gray')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.set_title("ROC Curves – All Models")
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.4)
    _save(fig, "roc_curves.png")


# ──────────────────────────────────────────────────────────────
# 4. PRECISION-RECALL CURVES
# ──────────────────────────────────────────────────────────────

def plot_precision_recall_curves(models: dict, X_test, y_test) -> None:
    """
    Precision-Recall curves for all models.
    More informative than ROC for imbalanced datasets.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    baseline = y_test.mean()

    for i, (name, model) in enumerate(models.items()):
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
            precision, recall, _ = precision_recall_curve(y_test, y_prob)
            ax.plot(recall, precision, color=COLORS[i], linewidth=2, label=name)

    ax.axhline(baseline, color='gray', linestyle='--', linewidth=1.2,
               label=f'Baseline (prevalence = {baseline:.2f})')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves – All Models")
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.4)
    _save(fig, "precision_recall_curves.png")


# ──────────────────────────────────────────────────────────────
# 5. FEATURE IMPORTANCE
# ──────────────────────────────────────────────────────────────

def plot_feature_importance(models: dict, feature_names: list) -> None:
    """
    Side-by-side feature importance bar charts for
    Random Forest and Decision Tree.
    """
    tree_models = {k: v for k, v in models.items()
                   if hasattr(v, 'feature_importances_')}
    if not tree_models:
        print("[SKIP] No tree-based models found.")
        return

    n = len(tree_models)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, tree_models.items()):
        imp = pd.Series(model.feature_importances_,
                        index=feature_names).sort_values(ascending=True)
        colors_bar = [COLORS[i % len(COLORS)] for i in range(len(imp))]
        imp.plot(kind='barh', ax=ax, color=colors_bar, edgecolor='white')

        for patch in ax.patches:
            ax.text(patch.get_width() + 0.003,
                    patch.get_y() + patch.get_height() / 2,
                    f'{patch.get_width():.3f}',
                    va='center', fontsize=9)

        ax.set_title(f"Feature Importance – {name}")
        ax.set_xlabel("Importance Score")
        ax.set_xlim(0, imp.max() * 1.18)

    fig.suptitle("Feature Importances (Tree-Based Models)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    _save(fig, "feature_importance.png")


# ──────────────────────────────────────────────────────────────
# 6. LEARNING CURVES
# ──────────────────────────────────────────────────────────────

def plot_learning_curves(models: dict, X_train, y_train) -> None:
    """
    Learning curves for top 3 models showing train vs. CV score
    as training size increases. Helps diagnose over/underfitting.
    """
    priority = ['Random Forest', 'Logistic Regression', 'SVM']
    selected = {k: models[k] for k in priority if k in models}

    fig, axes = plt.subplots(1, len(selected), figsize=(6 * len(selected), 5))
    if len(selected) == 1:
        axes = [axes]

    X = X_train
    y = y_train

    for ax, (name, model) in zip(axes, selected.items()):
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=5, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 8),
            scoring='accuracy')

        t_mean = train_scores.mean(axis=1)
        t_std  = train_scores.std(axis=1)
        v_mean = val_scores.mean(axis=1)
        v_std  = val_scores.std(axis=1)

        ax.plot(train_sizes, t_mean, 'o-', color='#E74C3C',
                linewidth=2, label='Train Score')
        ax.fill_between(train_sizes, t_mean - t_std, t_mean + t_std,
                        alpha=0.15, color='#E74C3C')

        ax.plot(train_sizes, v_mean, 'o-', color='#2ECC71',
                linewidth=2, label='CV Score')
        ax.fill_between(train_sizes, v_mean - v_std, v_mean + v_std,
                        alpha=0.15, color='#2ECC71')

        ax.set_title(f"Learning Curve – {name}")
        ax.set_xlabel("Training Size")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.5, 1.05)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.4)

    fig.suptitle("Learning Curves – Bias vs. Variance Diagnosis",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    _save(fig, "learning_curves.png")


# ──────────────────────────────────────────────────────────────
# 7. CROSS-VALIDATION COMPARISON
# ──────────────────────────────────────────────────────────────

def plot_cv_comparison(cv_results: list) -> None:
    """
    Box-style bar chart of CV mean ± std for each model.
    """
    names   = [r['Model'] for r in cv_results]
    means   = [r['CV_Mean'] for r in cv_results]
    stds    = [r['CV_Std'] for r in cv_results]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=6,
                  color=COLORS[:len(names)], edgecolor='white',
                  linewidth=0.8, error_kw={'linewidth': 2, 'ecolor': 'black'})

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std + 0.008,
                f'{mean:.3f}±{std:.3f}',
                ha='center', fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("5-Fold CV Accuracy")
    ax.set_title("5-Fold Cross-Validation Accuracy – All Models\n(error bars = ±1 std)")
    ax.axhline(0.8, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
    plt.tight_layout()
    _save(fig, "cv_comparison.png")


# ──────────────────────────────────────────────────────────────
# 8. DECISION TREE VISUALIZATION
# ──────────────────────────────────────────────────────────────

def plot_decision_tree(models: dict, feature_names: list) -> None:
    """
    Visualize the Decision Tree structure (limited to depth 3
    for readability).
    """
    if 'Decision Tree' not in models:
        return

    dt = models['Decision Tree']
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(dt, feature_names=feature_names,
              class_names=['Not Survived', 'Survived'],
              filled=True, rounded=True, max_depth=3,
              fontsize=9, ax=ax,
              impurity=False, proportion=True)
    ax.set_title("Decision Tree Structure (max_depth=3 shown)",
                 fontsize=14, fontweight='bold', pad=15)
    _save(fig, "decision_tree.png")


# ──────────────────────────────────────────────────────────────
# 9. PREDICTION PROBABILITY DISTRIBUTIONS
# ──────────────────────────────────────────────────────────────

def plot_prediction_distributions(models: dict, X_test, y_test) -> None:
    """
    KDE plot of predicted survival probability, split by actual outcome.
    Well-calibrated models show clear separation between 0 and 1 classes.
    """
    priority = ['Random Forest', 'Logistic Regression', 'SVM']
    selected = {k: models[k] for k in priority if k in models}

    fig, axes = plt.subplots(1, len(selected), figsize=(6 * len(selected), 4))
    if len(selected) == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, selected.items()):
        if not hasattr(model, 'predict_proba'):
            ax.set_visible(False)
            continue
        y_prob = model.predict_proba(X_test)[:, 1]
        y_arr = np.array(y_test)

        for label, color, lname in [(0, '#E74C3C', 'Not Survived'),
                                     (1, '#2ECC71', 'Survived')]:
            probs = y_prob[y_arr == label]
            if len(probs) > 1:
                ax.hist(probs, bins=20, alpha=0.55, color=color,
                        density=True, label=lname, edgecolor='white')

        ax.set_title(f"Predicted Probabilities\n{name}")
        ax.set_xlabel("P(Survived)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)

    fig.suptitle("Prediction Probability Distributions (by Actual Class)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save(fig, "prediction_distributions.png")


# ──────────────────────────────────────────────────────────────
# 10. METRICS HEATMAP
# ──────────────────────────────────────────────────────────────

def plot_metrics_heatmap(results_df: pd.DataFrame) -> None:
    """
    Heatmap of all metric values per model — good for quick
    side-by-side comparison.
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    df = results_df[[m for m in metrics if m in results_df.columns]].copy()
    df = df.apply(pd.to_numeric, errors='coerce')

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(df, annot=True, fmt='.3f', cmap='YlGn',
                linewidths=0.5, ax=ax, vmin=0.5, vmax=1.0,
                annot_kws={'size': 11},
                cbar_kws={'shrink': 0.8, 'label': 'Score'})
    ax.set_title("Model Performance Heatmap", fontsize=14, fontweight='bold', pad=12)
    ax.set_ylabel("Model")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()
    _save(fig, "metrics_heatmap.png")


# ──────────────────────────────────────────────────────────────
# MASTER: GENERATE ALL VISUALIZATIONS
# ──────────────────────────────────────────────────────────────

def generate_all_visualizations(models: dict, results_df,
                                 cv_results: list,
                                 X_train, X_test,
                                 y_train, y_test,
                                 feature_names: list) -> None:
    print("\n" + "=" * 55)
    print("  GENERATING ALL VISUALIZATIONS – TASK 2")
    print("=" * 55)

    plot_model_comparison(results_df)
    plot_confusion_matrices(models, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)
    plot_precision_recall_curves(models, X_test, y_test)
    plot_feature_importance(models, feature_names)
    plot_learning_curves(models, X_train, y_train)
    plot_cv_comparison(cv_results)
    plot_decision_tree(models, feature_names)
    plot_prediction_distributions(models, X_test, y_test)
    plot_metrics_heatmap(results_df)

    print("\n[DONE] All 10 visualizations saved to reports/figures/")
