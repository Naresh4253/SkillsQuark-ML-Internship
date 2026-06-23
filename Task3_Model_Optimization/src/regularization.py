"""
regularization.py
=================
Regularization techniques for Task 3: Model Optimization.

Regularization adds a penalty term to the loss function to
prevent overfitting by discouraging overly complex models.

Techniques Covered
------------------
1. L2 Regularization (Ridge)   – penalizes sum of squared weights
2. L1 Regularization (Lasso)   – penalizes sum of absolute weights
3. ElasticNet                  – combination of L1 + L2
4. Regularization path analysis
5. Optimal C / alpha selection

Author  : ML Internship – Task 3
Version : 1.0.0
PEP8    : Compliant
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import (
    LogisticRegression, LogisticRegressionCV,
    Ridge, Lasso, ElasticNet
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────
# 1. REGULARIZATION THEORY OVERVIEW
# ──────────────────────────────────────────────────────────────

def print_regularization_overview() -> None:
    """Print a theory overview of regularization techniques."""
    print("=" * 65)
    print("  REGULARIZATION – THEORY OVERVIEW")
    print("=" * 65)
    print("""
  Regularization prevents overfitting by adding a penalty term
  to the model's cost function:

  ┌─────────────────────────────────────────────────────────┐
  │  Total Loss = Training Loss + λ × Penalty Term          │
  └─────────────────────────────────────────────────────────┘

  TYPE        │ PENALTY TERM     │ EFFECT
  ────────────┼──────────────────┼────────────────────────────
  L2 (Ridge)  │ λ × Σ(wᵢ²)      │ Shrinks all weights toward 0
  L1 (Lasso)  │ λ × Σ|wᵢ|       │ Forces some weights EXACTLY 0
              │                  │   → automatic feature selection
  ElasticNet  │ α×L1 + (1-α)×L2 │ Best of both worlds
  ────────────┼──────────────────┼────────────────────────────
  In sklearn Logistic Regression:
    C = 1/λ  (inverse of regularization strength)
    Small C → stronger regularization → simpler model
    Large C → weaker regularization  → more complex model
""")


# ──────────────────────────────────────────────────────────────
# 2. L2 REGULARIZATION SWEEP
# ──────────────────────────────────────────────────────────────

def l2_regularization_sweep(X_train, y_train,
                              X_test, y_test,
                              cv: int = 5) -> pd.DataFrame:
    """
    Train Logistic Regression with L2 penalty across a range of
    C values and record train/CV/test scores.

    L2 (Ridge) penalizes: λ × Σ(βᵢ²)
    Sklearn equivalent: C = 1/λ

    Parameters
    ----------
    X_train, y_train : training data
    X_test, y_test   : test data
    cv               : int – CV folds

    Returns
    -------
    pd.DataFrame : C → train_acc, cv_acc, test_acc, n_zero_coefs

    Example
    -------
    >>> df = l2_regularization_sweep(X_train, y_train, X_test, y_test)
    C=0.001 → Train: 0.621, CV: 0.620, Test: 0.615
    C=1.0   → Train: 0.831, CV: 0.802, Test: 0.804
    C=100   → Train: 0.856, CV: 0.801, Test: 0.810
    """
    C_values = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    results = []
    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    print("\nL2 Regularization Sweep (Logistic Regression):")
    print("-" * 65)
    print(f"{'C':>8} | {'Train Acc':>10} | {'CV Acc':>10} | {'Test Acc':>10} | {'Near-Zero Coefs':>15}")
    print("-" * 65)

    for C in C_values:
        model = LogisticRegression(C=C, penalty='l2', solver='lbfgs',
                                   max_iter=2000, random_state=42)
        model.fit(X_train, y_train)

        train_acc = model.score(X_train, y_train)
        cv_acc    = cross_val_score(model, X_train, y_train,
                                    cv=cv_strategy, scoring='accuracy').mean()
        test_acc  = model.score(X_test, y_test)
        n_small   = int(np.sum(np.abs(model.coef_[0]) < 0.01))

        results.append({
            'C': C,
            'Train_Accuracy': round(train_acc, 4),
            'CV_Accuracy':    round(cv_acc, 4),
            'Test_Accuracy':  round(test_acc, 4),
            'NearZero_Coefs': n_small,
        })
        print(f"{C:>8.3f} | {train_acc:>10.4f} | {cv_acc:>10.4f} | "
              f"{test_acc:>10.4f} | {n_small:>15}")

    return pd.DataFrame(results)


# ──────────────────────────────────────────────────────────────
# 3. L1 REGULARIZATION SWEEP
# ──────────────────────────────────────────────────────────────

def l1_regularization_sweep(X_train, y_train,
                              X_test, y_test,
                              cv: int = 5) -> pd.DataFrame:
    """
    Train Logistic Regression with L1 penalty (Lasso).
    L1 induces sparsity — some coefficients become exactly zero.

    L1 penalty: λ × Σ|βᵢ|

    Key insight: as C decreases (stronger regularization),
    more features get zeroed out → automatic feature selection.

    Parameters
    ----------
    Same as l2_regularization_sweep.

    Returns
    -------
    pd.DataFrame : C → scores + number of zero coefficients

    Example
    -------
    >>> df = l1_regularization_sweep(X_train, y_train, X_test, y_test)
    C=0.01  → Zero coefs: 8/11 (72.7%) – highly sparse
    C=1.0   → Zero coefs: 2/11 (18.2%)
    """
    C_values = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    results = []
    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    print("\nL1 Regularization Sweep (Logistic Regression – Lasso):")
    print("-" * 70)
    print(f"{'C':>8} | {'Train Acc':>10} | {'CV Acc':>10} | "
          f"{'Test Acc':>10} | {'Zero Coefs':>10} | {'Sparsity':>8}")
    print("-" * 70)

    for C in C_values:
        model = LogisticRegression(C=C, penalty='l1', solver='liblinear',
                                   max_iter=2000, random_state=42)
        model.fit(X_train, y_train)

        train_acc = model.score(X_train, y_train)
        cv_acc    = cross_val_score(model, X_train, y_train,
                                    cv=cv_strategy, scoring='accuracy').mean()
        test_acc  = model.score(X_test, y_test)
        n_zero    = int(np.sum(model.coef_[0] == 0))
        sparsity  = n_zero / len(model.coef_[0]) * 100

        results.append({
            'C': C,
            'Train_Accuracy': round(train_acc, 4),
            'CV_Accuracy':    round(cv_acc, 4),
            'Test_Accuracy':  round(test_acc, 4),
            'Zero_Coefs':     n_zero,
            'Sparsity_%':     round(sparsity, 1),
        })
        print(f"{C:>8.3f} | {train_acc:>10.4f} | {cv_acc:>10.4f} | "
              f"{test_acc:>10.4f} | {n_zero:>10} | {sparsity:>7.1f}%")

    return pd.DataFrame(results)


# ──────────────────────────────────────────────────────────────
# 4. OPTIMAL C USING LogisticRegressionCV
# ──────────────────────────────────────────────────────────────

def find_optimal_C(X_train, y_train, cv: int = 5) -> float:
    """
    Use LogisticRegressionCV to automatically find the optimal
    C value via cross-validation (built-in sklearn method).

    Parameters
    ----------
    X_train  : training features
    y_train  : training labels
    cv       : int – number of CV folds

    Returns
    -------
    float : optimal C value

    Example
    -------
    >>> C_opt = find_optimal_C(X_train, y_train)
    [INFO] Optimal C (L2, 5-fold CV): 0.2154
    """
    model = LogisticRegressionCV(
        Cs=np.logspace(-3, 2, 30),
        penalty='l2',
        cv=cv,
        scoring='f1',
        solver='lbfgs',
        max_iter=2000,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    C_opt = model.C_[0]
    print(f"[INFO] Optimal C (L2, {cv}-fold CV): {C_opt:.4f}")
    return C_opt


# ──────────────────────────────────────────────────────────────
# 5. RANDOM FOREST REGULARIZATION (max_features, min_samples_leaf)
# ──────────────────────────────────────────────────────────────

def rf_regularization_sweep(X_train, y_train,
                              X_test, y_test) -> pd.DataFrame:
    """
    For tree-based models, regularization is achieved through:
    - max_depth       : limits tree complexity
    - min_samples_leaf: minimum samples at leaf (smoothing)
    - max_features    : random subspace method (reduces correlation)

    This function sweeps min_samples_leaf to show the bias-variance tradeoff.

    Parameters
    ----------
    X_train, y_train, X_test, y_test

    Returns
    -------
    pd.DataFrame : min_samples_leaf → train/test accuracy
    """
    leaf_values = [1, 2, 5, 10, 15, 20, 30, 50]
    results = []

    print("\nRandom Forest – min_samples_leaf Regularization Sweep:")
    print("-" * 55)
    print(f"{'min_leaf':>8} | {'Train Acc':>10} | {'Test Acc':>10} | {'Gap':>8}")
    print("-" * 55)

    for leaf in leaf_values:
        model = RandomForestClassifier(
            n_estimators=100, min_samples_leaf=leaf,
            random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        train_acc = model.score(X_train, y_train)
        test_acc  = model.score(X_test, y_test)
        gap = train_acc - test_acc

        results.append({
            'min_samples_leaf': leaf,
            'Train_Accuracy': round(train_acc, 4),
            'Test_Accuracy':  round(test_acc, 4),
            'Gap_(Overfit)':  round(gap, 4),
        })
        print(f"{leaf:>8} | {train_acc:>10.4f} | {test_acc:>10.4f} | {gap:>8.4f}")

    return pd.DataFrame(results)


# ──────────────────────────────────────────────────────────────
# 6. COEFFICIENT ANALYSIS (L1 vs L2)
# ──────────────────────────────────────────────────────────────

def compare_l1_l2_coefficients(X_train, y_train,
                                 feature_names: list) -> pd.DataFrame:
    """
    Fit L1 and L2 Logistic Regression and compare learned
    coefficients side-by-side.

    Shows how L1 zeros out less important features (sparse)
    while L2 shrinks all coefficients uniformly.

    Parameters
    ----------
    X_train      : training features
    y_train      : training labels
    feature_names: list of feature column names

    Returns
    -------
    pd.DataFrame : feature → L1_coef, L2_coef
    """
    # L1 (Lasso)
    l1 = LogisticRegression(C=1.0, penalty='l1', solver='liblinear',
                             max_iter=2000, random_state=42)
    l1.fit(X_train, y_train)

    # L2 (Ridge)
    l2 = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs',
                             max_iter=2000, random_state=42)
    l2.fit(X_train, y_train)

    coef_df = pd.DataFrame({
        'Feature':  feature_names,
        'L1_Coef':  l1.coef_[0].round(4),
        'L2_Coef':  l2.coef_[0].round(4),
        'L1_Zero':  l1.coef_[0] == 0,
    }).sort_values('L2_Coef', key=abs, ascending=False)

    print("\nL1 vs L2 Coefficient Comparison (C=1.0):")
    print("-" * 50)
    print(coef_df[['Feature', 'L1_Coef', 'L2_Coef', 'L1_Zero']].to_string(index=False))
    print(f"\nL1 zero coefficients: {coef_df['L1_Zero'].sum()}/{len(feature_names)}")
    print("→ L1 performed automatic feature selection!")

    return coef_df


# ──────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv("data/cleaned_dataset.csv")
    X = df.drop(columns=['Survived'])
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print_regularization_overview()
    l2_regularization_sweep(X_train, y_train, X_test, y_test)
    l1_regularization_sweep(X_train, y_train, X_test, y_test)
    find_optimal_C(X_train, y_train)
    rf_regularization_sweep(X_train, y_train, X_test, y_test)
    compare_l1_l2_coefficients(X_train, y_train, list(X.columns))
