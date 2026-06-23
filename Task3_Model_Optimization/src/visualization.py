"""
visualization.py
================
All visualizations for Task 3: Model Optimization.

Charts Generated
----------------
1.  Before vs After comparison bar chart
2.  GridSearch CV score heatmap (SVM: C vs gamma)
3.  Regularization path (L1 coefficients vs C)
4.  L2 sweep: train vs CV vs test accuracy
5.  L1 sparsity chart (zero coefficients vs C)
6.  RF min_samples_leaf bias-variance tradeoff
7.  Best params per model summary table
8.  Tuned model confusion matrices
9.  Tuned ROC curves comparison
10. Improvement delta chart

Author  : ML Internship – Task 3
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
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F9F9F9",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})

FIGURES_DIR = "reports/figures"
COLORS = ["#E74C3C", "#2ECC71", "#3498DB", "#F39C12", "#9B59B6", "#1ABC9C"]


def _save(fig, filename):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved: {path}")


# ──────────────────────────────────────────────────────────────
# 1. BEFORE vs AFTER COMPARISON BAR CHART
# ──────────────────────────────────────────────────────────────

def plot_before_after(baseline_metrics: list, tuned_metrics: list) -> None:
    """
    Grouped bar chart: baseline vs tuned for each model.
    Shows improvement in Accuracy and F1-Score side by side.
    """
    metrics_to_plot = ['Accuracy', 'F1-Score']
    base_df = pd.DataFrame(baseline_metrics).set_index('Model')
    tune_df = pd.DataFrame(tuned_metrics).set_index('Model')
    models  = list(tune_df.index)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, metric in zip(axes, metrics_to_plot):
        x = np.arange(len(models))
        w = 0.35
        b_vals = [base_df.loc[m, metric] if m in base_df.index else 0 for m in models]
        t_vals = [tune_df.loc[m, metric] for m in models]

        bars1 = ax.bar(x - w/2, b_vals, w, label='Baseline (Task 2)',
                       color='#BDC3C7', edgecolor='white')
        bars2 = ax.bar(x + w/2, t_vals, w, label='Tuned (Task 3)',
                       color='#2ECC71', edgecolor='white')

        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f'{bar.get_height():.3f}',
                    ha='center', fontsize=8)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f'{bar.get_height():.3f}',
                    ha='center', fontsize=8, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha='right')
        ax.set_ylim(0, 1.1)
        ax.set_title(f'{metric} – Baseline vs Tuned')
        ax.set_ylabel(metric)
        ax.legend()

    fig.suptitle('Model Optimization: Before vs After Hyperparameter Tuning',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    _save(fig, "before_after_comparison.png")


# ──────────────────────────────────────────────────────────────
# 2. SVM GRID SEARCH HEATMAP (C vs gamma)
# ──────────────────────────────────────────────────────────────

def plot_gridsearch_heatmap(X_train, y_train) -> None:
    """
    Heatmap of SVM CV scores across a grid of C and gamma values.
    Shows which (C, gamma) combination yields the highest F1.
    """
    from sklearn.model_selection import cross_val_score

    C_values     = [0.1, 1.0, 10.0, 50.0, 100.0]
    gamma_values = [0.001, 0.01, 0.1, 'scale']
    cv_strategy  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = np.zeros((len(C_values), len(gamma_values)))
    for i, C in enumerate(C_values):
        for j, gamma in enumerate(gamma_values):
            model = SVC(C=C, gamma=gamma, kernel='rbf',
                        probability=False, random_state=42)
            s = cross_val_score(model, X_train, y_train,
                                cv=cv_strategy, scoring='f1', n_jobs=-1)
            scores[i, j] = s.mean()

    fig, ax = plt.subplots(figsize=(8, 6))
    gamma_labels = [str(g) for g in gamma_values]
    sns.heatmap(scores,
                xticklabels=gamma_labels,
                yticklabels=[str(c) for c in C_values],
                annot=True, fmt='.3f', cmap='YlOrRd',
                ax=ax, linewidths=0.5,
                annot_kws={'size': 10},
                cbar_kws={'label': 'CV F1-Score'})

    best_i, best_j = np.unravel_index(scores.argmax(), scores.shape)
    ax.add_patch(plt.Rectangle((best_j, best_i), 1, 1,
                                fill=False, edgecolor='blue', lw=3))

    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.set_title("SVM GridSearch – CV F1-Score\n(C × gamma, RBF kernel)\n"
                 "Blue box = best combination")
    plt.tight_layout()
    _save(fig, "svm_gridsearch_heatmap.png")


# ──────────────────────────────────────────────────────────────
# 3. L1 REGULARIZATION PATH
# ──────────────────────────────────────────────────────────────

def plot_l1_regularization_path(X_train, y_train,
                                  feature_names: list) -> None:
    """
    Line chart showing how each feature's coefficient changes
    as C decreases (stronger L1 regularization).
    Features that hit zero are removed (feature selection).
    """
    C_values = np.logspace(-3, 2, 30)
    coefs = []
    for C in C_values:
        model = LogisticRegression(C=C, penalty='l1', solver='liblinear',
                                   max_iter=2000, random_state=42)
        model.fit(X_train, y_train)
        coefs.append(model.coef_[0])

    coefs = np.array(coefs)

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, feat in enumerate(feature_names):
        ax.plot(C_values, coefs[:, i], linewidth=2, label=feat)

    ax.set_xscale('log')
    ax.axvline(1.0, color='gray', linestyle='--', linewidth=1,
               label='C=1.0 (default)')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel("C (log scale)  →  smaller C = stronger regularization")
    ax.set_ylabel("Coefficient Value")
    ax.set_title("L1 Regularization Path\n"
                 "(Coefficients approaching 0 = features being removed)")
    ax.legend(loc='upper left', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "l1_regularization_path.png")


# ──────────────────────────────────────────────────────────────
# 4. L2 SWEEP: TRAIN vs CV vs TEST
# ──────────────────────────────────────────────────────────────

def plot_l2_sweep(l2_df: pd.DataFrame) -> None:
    """
    Line chart of Train, CV, Test accuracy across C values for L2.
    Shows the bias-variance tradeoff: where train >> test = overfit.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(l2_df['C'], l2_df['Train_Accuracy'], 'o-',
            color='#E74C3C', linewidth=2, label='Train Accuracy')
    ax.plot(l2_df['C'], l2_df['CV_Accuracy'], 's--',
            color='#3498DB', linewidth=2, label='CV Accuracy')
    ax.plot(l2_df['C'], l2_df['Test_Accuracy'], '^-',
            color='#2ECC71', linewidth=2, label='Test Accuracy')

    # Highlight best C by CV
    best_idx = l2_df['CV_Accuracy'].idxmax()
    best_C   = l2_df.loc[best_idx, 'C']
    best_cv  = l2_df.loc[best_idx, 'CV_Accuracy']
    ax.axvline(best_C, color='#F39C12', linestyle='--', linewidth=1.5,
               label=f'Best C = {best_C}')
    ax.scatter([best_C], [best_cv], s=150, color='#F39C12', zorder=5)

    ax.set_xscale('log')
    ax.set_xlabel("C (log scale)  ←  stronger L2  |  weaker L2  →")
    ax.set_ylabel("Accuracy")
    ax.set_title("L2 Regularization Sweep\nBias-Variance Tradeoff")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "l2_regularization_sweep.png")


# ──────────────────────────────────────────────────────────────
# 5. L1 SPARSITY CHART
# ──────────────────────────────────────────────────────────────

def plot_l1_sparsity(l1_df: pd.DataFrame) -> None:
    """
    Dual-axis chart: accuracy (line) + number of zero coefficients (bars).
    Shows how L1 removes features as regularization increases.
    """
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    ax1.plot(l1_df['C'], l1_df['Test_Accuracy'], 'o-',
             color='#2ECC71', linewidth=2.5, label='Test Accuracy')
    ax1.plot(l1_df['C'], l1_df['CV_Accuracy'], 's--',
             color='#3498DB', linewidth=2, label='CV Accuracy')

    ax2.bar(range(len(l1_df)), l1_df['Zero_Coefs'],
            color='#E74C3C', alpha=0.4, label='Zero Coefs')
    ax2.set_ylabel("Number of Zero Coefficients (L1 sparsity)", color='#E74C3C')
    ax2.tick_params(axis='y', labelcolor='#E74C3C')

    ax1.set_xticks(range(len(l1_df)))
    ax1.set_xticklabels([str(c) for c in l1_df['C']], rotation=45)
    ax1.set_xlabel("C value  ←  stronger L1 | weaker L1  →")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("L1 Regularization – Sparsity vs Accuracy\n"
                  "More zero coefs = more aggressive feature selection")
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.tight_layout()
    _save(fig, "l1_sparsity_chart.png")


# ──────────────────────────────────────────────────────────────
# 6. RF BIAS-VARIANCE TRADEOFF
# ──────────────────────────────────────────────────────────────

def plot_rf_regularization(rf_df: pd.DataFrame) -> None:
    """
    Line chart showing Train vs Test accuracy as min_samples_leaf
    increases (more regularization → less overfitting, but may underfit).
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(rf_df['min_samples_leaf'], rf_df['Train_Accuracy'], 'o-',
            color='#E74C3C', linewidth=2.5, label='Train Accuracy')
    ax.plot(rf_df['min_samples_leaf'], rf_df['Test_Accuracy'], 's-',
            color='#2ECC71', linewidth=2.5, label='Test Accuracy')
    ax.fill_between(rf_df['min_samples_leaf'],
                    rf_df['Test_Accuracy'], rf_df['Train_Accuracy'],
                    alpha=0.15, color='#E74C3C', label='Overfit gap')

    best_idx = rf_df['Test_Accuracy'].idxmax()
    best_leaf = rf_df.loc[best_idx, 'min_samples_leaf']
    ax.axvline(best_leaf, color='#F39C12', linestyle='--', linewidth=1.5,
               label=f'Best min_leaf = {best_leaf}')

    ax.set_xlabel("min_samples_leaf  →  more regularization")
    ax.set_ylabel("Accuracy")
    ax.set_title("Random Forest – Regularization via min_samples_leaf\n"
                 "Shaded area = overfitting gap")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "rf_regularization_tradeoff.png")


# ──────────────────────────────────────────────────────────────
# 7. IMPROVEMENT DELTA CHART
# ──────────────────────────────────────────────────────────────

def plot_improvement_delta(comparison_df: pd.DataFrame) -> None:
    """
    Horizontal bar chart showing the delta (improvement) in
    Accuracy and F1-Score for each model after tuning.
    Green = improved, Red = degraded.
    """
    models = comparison_df.index.tolist()
    metrics = ['Accuracy', 'F1-Score']
    available = [m for m in metrics
                 if f'{m}_Delta' in comparison_df.columns]

    fig, axes = plt.subplots(1, len(available), figsize=(7 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    for ax, metric in zip(axes, available):
        deltas = comparison_df[f'{metric}_Delta'].values
        colors = ['#2ECC71' if d >= 0 else '#E74C3C' for d in deltas]

        bars = ax.barh(models, deltas, color=colors, edgecolor='white', height=0.5)
        for bar, val in zip(bars, deltas):
            ax.text(val + (0.001 if val >= 0 else -0.001),
                    bar.get_y() + bar.get_height()/2,
                    f'{val:+.4f}',
                    ha='left' if val >= 0 else 'right',
                    va='center', fontsize=10, fontweight='bold')

        ax.axvline(0, color='black', linewidth=1.2)
        ax.set_title(f'{metric} Improvement\n(After − Before)')
        ax.set_xlabel(f'Δ {metric}')

    fig.suptitle('Hyperparameter Tuning Improvement (Δ = Tuned − Baseline)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save(fig, "improvement_delta.png")


# ──────────────────────────────────────────────────────────────
# 8. TUNED CONFUSION MATRICES
# ──────────────────────────────────────────────────────────────

def plot_tuned_confusion_matrices(tuned_models: dict,
                                   X_test, y_test) -> None:
    """
    Confusion matrices for all tuned models on the test set.
    """
    model_names = list(tuned_models.keys())
    n = len(model_names)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten()

    for i, name in enumerate(model_names):
        model = tuned_models[name]
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        acc = (cm[0, 0] + cm[1, 1]) / cm.sum()

        sns.heatmap(cm, annot=True, fmt='d', ax=axes[i],
                    cmap='Greens', linewidths=1,
                    xticklabels=['Not Survived', 'Survived'],
                    yticklabels=['Not Survived', 'Survived'],
                    annot_kws={'size': 13, 'weight': 'bold'})
        axes[i].set_title(f"{name} (Tuned)\nAcc: {acc:.3f}")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Confusion Matrices – Tuned Models", fontsize=14,
                 fontweight='bold', y=1.01)
    plt.tight_layout()
    _save(fig, "tuned_confusion_matrices.png")


# ──────────────────────────────────────────────────────────────
# 9. TUNED ROC CURVES
# ──────────────────────────────────────────────────────────────

def plot_tuned_roc_curves(baseline_models: dict, tuned_models: dict,
                           X_test, y_test) -> None:
    """
    ROC curves comparing baseline vs tuned for each model.
    Solid = tuned, dashed = baseline.
    """
    fig, ax = plt.subplots(figsize=(9, 7))

    for i, name in enumerate(tuned_models.keys()):
        color = COLORS[i % len(COLORS)]

        # tuned
        t_model = tuned_models[name]
        if hasattr(t_model, 'predict_proba'):
            yp = t_model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, yp)
            t_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linewidth=2.5,
                    label=f'{name} Tuned (AUC={t_auc:.3f})')

        # baseline
        b_model = baseline_models.get(name)
        if b_model and hasattr(b_model, 'predict_proba'):
            yp_b = b_model.predict_proba(X_test)[:, 1]
            fpr_b, tpr_b, _ = roc_curve(y_test, yp_b)
            b_auc = auc(fpr_b, tpr_b)
            ax.plot(fpr_b, tpr_b, color=color, linewidth=1.2,
                    linestyle='--', alpha=0.6,
                    label=f'{name} Baseline (AUC={b_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC=0.500)')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves – Tuned vs Baseline Models\n(Solid = Tuned, Dashed = Baseline)")
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "tuned_roc_curves.png")


# ──────────────────────────────────────────────────────────────
# 10. METRICS COMPARISON HEATMAP
# ──────────────────────────────────────────────────────────────

def plot_tuned_metrics_heatmap(tuned_metrics: list) -> None:
    """
    Heatmap of all metrics for tuned models.
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    df = pd.DataFrame(tuned_metrics).set_index('Model')
    df = df[[m for m in metrics if m in df.columns]].apply(pd.to_numeric, errors='coerce')

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.heatmap(df, annot=True, fmt='.3f', cmap='YlGn',
                linewidths=0.5, ax=ax, vmin=0.6, vmax=1.0,
                annot_kws={'size': 11},
                cbar_kws={'label': 'Score', 'shrink': 0.8})
    ax.set_title("Tuned Model Performance Heatmap", fontsize=13, fontweight='bold')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()
    _save(fig, "tuned_metrics_heatmap.png")


# ──────────────────────────────────────────────────────────────
# MASTER: GENERATE ALL
# ──────────────────────────────────────────────────────────────

def generate_all_visualizations(pipeline_result: dict,
                                  l2_df: pd.DataFrame,
                                  l1_df: pd.DataFrame,
                                  rf_reg_df: pd.DataFrame,
                                  feature_names: list) -> None:
    print("\n" + "=" * 55)
    print("  GENERATING ALL VISUALIZATIONS – TASK 3")
    print("=" * 55)

    X_train = pipeline_result['X_train']
    X_test  = pipeline_result['X_test']
    y_train = pipeline_result['y_train']
    y_test  = pipeline_result['y_test']

    plot_before_after(pipeline_result['baseline_metrics'],
                      pipeline_result['tuned_metrics'])
    plot_gridsearch_heatmap(X_train, y_train)
    plot_l1_regularization_path(X_train, y_train, feature_names)
    plot_l2_sweep(l2_df)
    plot_l1_sparsity(l1_df)
    plot_rf_regularization(rf_reg_df)
    plot_improvement_delta(pipeline_result['comparison_df'])
    plot_tuned_confusion_matrices(pipeline_result['tuned_models'], X_test, y_test)
    plot_tuned_roc_curves(pipeline_result['baseline_models'],
                           pipeline_result['tuned_models'], X_test, y_test)
    plot_tuned_metrics_heatmap(pipeline_result['tuned_metrics'])

    print("\n[DONE] All 10 visualizations saved to reports/figures/")
