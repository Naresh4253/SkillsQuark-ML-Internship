"""
visualization.py
================
Module for generating all EDA visualizations for the Titanic dataset.

Author  : ML Internship – Task 1
Version : 1.0.0
PEP8    : Compliant
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')           # non-interactive backend for script use
import matplotlib.pyplot as plt
import seaborn as sns

# Global style settings
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F9F9F9",
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

FIGURES_DIR = "reports/figures"


def _save(fig: plt.Figure, filename: str) -> None:
    """Save figure to reports/figures/ with tight layout."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved: {path}")


# ──────────────────────────────────────────────────────────────
# 1. MISSING VALUES BAR CHART
# ──────────────────────────────────────────────────────────────

def plot_missing_values(df: pd.DataFrame) -> None:
    """
    Bar chart showing count and percentage of missing values per column.

    Helps identify which columns need imputation or dropping.

    Parameters
    ----------
    df : pd.DataFrame – raw dataset

    Expected Output
    ---------------
    Horizontal bar chart with % labels.
    Saved to: reports/figures/missing_values.png
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    pct = (missing / len(df) * 100).round(2)

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.barh(missing.index, pct.values,
                   color=sns.color_palette("Reds_r", len(missing)))

    for bar, val in zip(bars, pct.values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f'{val}%', va='center', fontsize=10)

    ax.set_xlabel("Missing %")
    ax.set_title("Missing Values by Column (% of Total Rows)")
    ax.set_xlim(0, 105)
    ax.invert_yaxis()
    _save(fig, "missing_values.png")


# ──────────────────────────────────────────────────────────────
# 2. SURVIVAL COUNT PLOT
# ──────────────────────────────────────────────────────────────

def plot_survival_count(df: pd.DataFrame) -> None:
    """
    Countplot of survival (0=Did Not Survive, 1=Survived).

    Visualises class imbalance in the target variable.

    Parameters
    ----------
    df : pd.DataFrame

    Expected Output
    ---------------
    Bar chart with counts labelled on each bar.
    Saved to: reports/figures/survival_count.png
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    palette = {0: "#E74C3C", 1: "#2ECC71"}
    labels = {0: "Did Not Survive", 1: "Survived"}

    counts = df['Survived'].value_counts().sort_index()
    bars = ax.bar([labels[k] for k in counts.index],
                  counts.values,
                  color=[palette[k] for k in counts.index],
                  edgecolor='white', linewidth=1.2, width=0.5)

    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                str(int(bar.get_height())),
                ha='center', fontsize=11, fontweight='bold')

    ax.set_title("Survival Count")
    ax.set_ylabel("Number of Passengers")
    ax.set_ylim(0, counts.max() * 1.15)
    _save(fig, "survival_count.png")


# ──────────────────────────────────────────────────────────────
# 3. AGE DISTRIBUTION (HISTOGRAM + KDE)
# ──────────────────────────────────────────────────────────────

def plot_age_distribution(df: pd.DataFrame) -> None:
    """
    Histogram with KDE curve for Age distribution.

    Helps understand age spread, skewness, and common age groups.

    Parameters
    ----------
    df : pd.DataFrame (Age must not have nulls)

    Expected Output
    ---------------
    Histogram with overlaid KDE curve.
    Saved to: reports/figures/age_distribution.png
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    age_data = df['Age'].dropna()
    ax.hist(age_data, bins=30, color='#3498DB', alpha=0.7,
            edgecolor='white', density=True, label='Histogram')

    # KDE overlay
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(age_data)
    x_range = np.linspace(age_data.min(), age_data.max(), 300)
    ax.plot(x_range, kde(x_range), color='#E74C3C',
            linewidth=2, label='KDE Curve')

    ax.axvline(age_data.median(), color='#F39C12',
               linestyle='--', linewidth=1.5,
               label=f'Median = {age_data.median():.1f}')

    ax.set_title("Age Distribution of Titanic Passengers")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Density")
    ax.legend()
    _save(fig, "age_distribution.png")


# ──────────────────────────────────────────────────────────────
# 4. FARE DISTRIBUTION (BOXPLOT)
# ──────────────────────────────────────────────────────────────

def plot_fare_boxplot(df: pd.DataFrame) -> None:
    """
    Boxplot of Fare by Passenger Class.

    Shows median fare, spread, and outliers per class.

    Parameters
    ----------
    df : pd.DataFrame

    Expected Output
    ---------------
    Side-by-side boxplots for Pclass 1, 2, 3.
    Saved to: reports/figures/fare_boxplot.png
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    palette = {1: "#F1C40F", 2: "#2980B9", 3: "#E74C3C"}

    for pclass in sorted(df['Pclass'].unique()):
        data = df[df['Pclass'] == pclass]['Fare'].dropna()
        pos = pclass
        bp = ax.boxplot(data, positions=[pos], widths=0.6,
                        patch_artist=True,
                        medianprops=dict(color='black', linewidth=2))
        for patch in bp['boxes']:
            patch.set_facecolor(palette.get(pclass, '#95A5A6'))

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['Class 1\n(Upper)', 'Class 2\n(Middle)', 'Class 3\n(Lower)'])
    ax.set_title("Fare Distribution by Passenger Class")
    ax.set_ylabel("Fare (£)")
    _save(fig, "fare_boxplot.png")


# ──────────────────────────────────────────────────────────────
# 5. SURVIVAL BY SEX (COUNTPLOT)
# ──────────────────────────────────────────────────────────────

def plot_survival_by_sex(df: pd.DataFrame) -> None:
    """
    Grouped countplot showing survival rate split by Sex.

    Reveals the 'women and children first' pattern.

    Parameters
    ----------
    df : pd.DataFrame

    Expected Output
    ---------------
    Grouped bar chart: survived vs not, split by male/female.
    Saved to: reports/figures/survival_by_sex.png
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x='Sex', hue='Survived',
                  palette={0: "#E74C3C", 1: "#2ECC71"},
                  edgecolor='white', ax=ax)

    ax.set_title("Survival Count by Gender")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Count")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ['Did Not Survive', 'Survived'], title='Outcome')
    _save(fig, "survival_by_sex.png")


# ──────────────────────────────────────────────────────────────
# 6. SURVIVAL BY PCLASS (COUNTPLOT)
# ──────────────────────────────────────────────────────────────

def plot_survival_by_pclass(df: pd.DataFrame) -> None:
    """
    Grouped countplot showing survival rate by passenger class.

    Parameters
    ----------
    df : pd.DataFrame

    Expected Output
    ---------------
    Grouped bar chart per passenger class.
    Saved to: reports/figures/survival_by_pclass.png
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x='Pclass', hue='Survived',
                  palette={0: "#E74C3C", 1: "#2ECC71"},
                  edgecolor='white', ax=ax)

    ax.set_title("Survival Count by Passenger Class")
    ax.set_xlabel("Passenger Class (1=Upper, 2=Middle, 3=Lower)")
    ax.set_ylabel("Count")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ['Did Not Survive', 'Survived'], title='Outcome')
    _save(fig, "survival_by_pclass.png")


# ──────────────────────────────────────────────────────────────
# 7. CORRELATION HEATMAP
# ──────────────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Heatmap of Pearson correlation between all numeric features.

    Values close to +1 → strong positive correlation.
    Values close to -1 → strong negative correlation.
    Values near 0      → little or no linear relationship.

    Parameters
    ----------
    df : pd.DataFrame (numeric columns only used)

    Expected Output
    ---------------
    Square heatmap with color scale.
    Saved to: reports/figures/correlation_heatmap.png
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))  # hide upper triangle

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdYlGn", center=0, linewidths=0.5,
                annot_kws={"size": 9}, ax=ax,
                cbar_kws={"shrink": 0.8})

    ax.set_title("Feature Correlation Heatmap (Pearson)", pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    _save(fig, "correlation_heatmap.png")


# ──────────────────────────────────────────────────────────────
# 8. OUTLIER DETECTION – BOXPLOT GRID
# ──────────────────────────────────────────────────────────────

def plot_outliers_boxplot(df: pd.DataFrame) -> None:
    """
    Grid of boxplots for numeric columns to visualize outliers.

    An outlier is defined as a value > 1.5 × IQR above Q3
    or below Q1 (Tukey's method). Shown as dots beyond whiskers.

    Parameters
    ----------
    df : pd.DataFrame

    Expected Output
    ---------------
    2×N grid of boxplots.
    Saved to: reports/figures/outliers_boxplot.png
    """
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if c not in ['Survived', 'PassengerId']]

    n = len(num_cols)
    cols_per_row = 3
    rows = (n + cols_per_row - 1) // cols_per_row

    fig, axes = plt.subplots(rows, cols_per_row,
                             figsize=(5 * cols_per_row, 4 * rows))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        axes[i].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                        boxprops=dict(facecolor='#AED6F1', color='#1A5276'),
                        medianprops=dict(color='#E74C3C', linewidth=2),
                        flierprops=dict(marker='o', color='#E74C3C',
                                        alpha=0.5, markersize=4))
        axes[i].set_title(col)
        axes[i].set_ylabel("Value")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Outlier Detection – Boxplots (Numeric Features)",
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    _save(fig, "outliers_boxplot.png")


# ──────────────────────────────────────────────────────────────
# 9. EMBARKED DISTRIBUTION
# ──────────────────────────────────────────────────────────────

def plot_embarked_distribution(df: pd.DataFrame) -> None:
    """
    Pie chart of embarkation port distribution.

    S = Southampton  |  C = Cherbourg  |  Q = Queenstown

    Parameters
    ----------
    df : pd.DataFrame

    Expected Output
    ---------------
    Pie chart with percentage labels.
    Saved to: reports/figures/embarked_distribution.png
    """
    if 'Embarked' not in df.columns:
        print("[SKIP] Embarked column not found.")
        return

    counts = df['Embarked'].value_counts()
    labels = {'S': 'Southampton (S)', 'C': 'Cherbourg (C)', 'Q': 'Queenstown (Q)'}
    display_labels = [labels.get(k, k) for k in counts.index]

    fig, ax = plt.subplots(figsize=(6, 6))
    colors = ["#3498DB", "#E74C3C", "#2ECC71"]
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=display_labels,
        autopct='%1.1f%%', startangle=140,
        colors=colors[:len(counts)],
        wedgeprops=dict(edgecolor='white', linewidth=2))

    for at in autotexts:
        at.set_fontsize(10)
        at.set_fontweight('bold')

    ax.set_title("Embarkation Port Distribution")
    _save(fig, "embarked_distribution.png")


# ──────────────────────────────────────────────────────────────
# 10. PAIRPLOT (quick overview)
# ──────────────────────────────────────────────────────────────

def plot_pairplot(df: pd.DataFrame) -> None:
    """
    Seaborn pairplot of selected numeric features colored by Survived.

    Helps spot linear separability between features.

    Parameters
    ----------
    df : pd.DataFrame (must contain 'Survived')

    Expected Output
    ---------------
    Grid of scatter + KDE plots.
    Saved to: reports/figures/pairplot.png
    """
    cols = [c for c in ['Age', 'Fare', 'Pclass', 'SibSp', 'Survived']
            if c in df.columns]
    subset = df[cols].dropna().copy()
    subset['Survived'] = subset['Survived'].astype(str)

    g = sns.pairplot(subset, hue='Survived',
                     palette={'0': '#E74C3C', '1': '#2ECC71'},
                     plot_kws={'alpha': 0.5, 's': 20},
                     diag_kind='kde')
    g.fig.suptitle("Pairplot – Selected Features (colored by Survival)",
                   y=1.02, fontsize=14, fontweight='bold')

    path = os.path.join(FIGURES_DIR, "pairplot.png")
    os.makedirs(FIGURES_DIR, exist_ok=True)
    g.fig.savefig(path, bbox_inches='tight', dpi=120)
    plt.close(g.fig)
    print(f"[INFO] Saved: {path}")


# ──────────────────────────────────────────────────────────────
# MASTER FUNCTION – run all plots
# ──────────────────────────────────────────────────────────────

def generate_all_visualizations(df_raw: pd.DataFrame,
                                 df_clean: pd.DataFrame) -> None:
    """
    Generate every visualization using raw and cleaned datasets.

    Parameters
    ----------
    df_raw   : pd.DataFrame – original data (for missing value plot)
    df_clean : pd.DataFrame – cleaned data (for all other plots)
    """
    print("\n" + "=" * 55)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 55)

    plot_missing_values(df_raw)
    plot_survival_count(df_clean)
    plot_age_distribution(df_clean)
    plot_fare_boxplot(df_clean)
    plot_survival_by_sex(df_clean)
    plot_survival_by_pclass(df_clean)
    plot_correlation_heatmap(df_clean)
    plot_outliers_boxplot(df_clean)
    plot_embarked_distribution(df_clean)
    plot_pairplot(df_clean)

    print("\n[DONE] All visualizations saved to reports/figures/")


# ──────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df_raw = pd.read_csv("data/raw/titanic.csv")

    import sys
    sys.path.insert(0, '.')
    from src.data_cleaning import run_cleaning_pipeline
    df_clean = run_cleaning_pipeline(
        raw_path="data/raw/titanic.csv",
        out_path="data/processed/titanic_cleaned.csv"
    )
    generate_all_visualizations(df_raw, df_clean)
