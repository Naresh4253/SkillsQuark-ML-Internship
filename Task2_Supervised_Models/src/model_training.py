"""
model_training.py
=================
Train and evaluate multiple Supervised Learning algorithms on the Titanic dataset.

Algorithms Implemented
----------------------
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Support Vector Machine (SVM)
5. K-Nearest Neighbors (KNN)
6. Naive Bayes (GaussianNB)

Author  : ML Internship – Task 2
Version : 1.0.0
PEP8    : Compliant
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)


# ──────────────────────────────────────────────────────────────
# 1. LOAD & SPLIT DATA
# ──────────────────────────────────────────────────────────────

def load_and_split(filepath: str,
                   target: str = 'Survived',
                   test_size: float = 0.2,
                   random_state: int = 42):
    """
    Load cleaned dataset and split into train/test sets.

    Parameters
    ----------
    filepath     : str   – path to cleaned_dataset.csv
    target       : str   – name of target column
    test_size    : float – proportion of data for testing (default 0.2 = 20%)
    random_state : int   – seed for reproducibility

    Returns
    -------
    X_train, X_test, y_train, y_test : split feature/target arrays

    Example
    -------
    >>> X_train, X_test, y_train, y_test = load_and_split(
    ...     "data/cleaned_dataset.csv")
    [INFO] Dataset loaded: 891 rows × 11 features
    [INFO] Train size: 712  |  Test size: 179
    """
    df = pd.read_csv(filepath)

    # Fix boolean columns that may be stored as strings
    for col in df.columns:
        if df[col].dtype == object:
            unique_vals = df[col].unique()
            if set(str(v).lower() for v in unique_vals) <= {'true', 'false'}:
                df[col] = df[col].astype(str).str.lower().map(
                    {'true': 1, 'false': 0})

    X = df.drop(columns=[target])
    y = df[target]

    # Ensure all numeric
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    print(f"[INFO] Dataset loaded: {df.shape[0]} rows × {X.shape[1]} features")
    print(f"[INFO] Train size: {len(X_train)}  |  Test size: {len(X_test)}")
    print(f"[INFO] Class balance (train):")
    print(f"       0 (Not Survived) = {sum(y_train == 0)}  "
          f"({sum(y_train == 0)/len(y_train)*100:.1f}%)")
    print(f"       1 (Survived)     = {sum(y_train == 1)}  "
          f"({sum(y_train == 1)/len(y_train)*100:.1f}%)")

    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────────────────────
# 2. DEFINE MODELS
# ──────────────────────────────────────────────────────────────

def get_models() -> dict:
    """
    Return a dictionary of all supervised learning models with
    their default hyperparameters.

    Models
    ------
    1. Logistic Regression  – Linear probabilistic classifier
    2. Decision Tree        – Rule-based tree classifier
    3. Random Forest        – Ensemble of decision trees
    4. SVM (RBF kernel)    – Maximum margin classifier
    5. KNN (k=5)           – Distance-based instance classifier
    6. Naive Bayes          – Probabilistic Bayesian classifier

    Returns
    -------
    dict : {model_name: sklearn_estimator}

    Example
    -------
    >>> models = get_models()
    >>> print(list(models.keys()))
    ['Logistic Regression', 'Decision Tree', ...]
    """
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=1.0                  # inverse regularization strength
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=5,           # prevent overfitting
            min_samples_split=10,
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,      # 100 trees in the forest
            max_depth=7,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1              # use all CPU cores
        ),
        'SVM': SVC(
            kernel='rbf',          # radial basis function kernel
            C=1.0,
            gamma='scale',
            probability=True,      # needed for ROC-AUC
            random_state=42
        ),
        'KNN': KNeighborsClassifier(
            n_neighbors=5,         # consider 5 nearest neighbors
            metric='minkowski',
            p=2                    # Euclidean distance
        ),
        'Naive Bayes': GaussianNB(
            var_smoothing=1e-9     # Laplace smoothing
        ),
    }
    print(f"[INFO] {len(models)} models initialized.")
    return models


# ──────────────────────────────────────────────────────────────
# 3. TRAIN A SINGLE MODEL
# ──────────────────────────────────────────────────────────────

def train_model(model, X_train, y_train, model_name: str = "Model"):
    """
    Fit a single sklearn model on the training data.

    Parameters
    ----------
    model      : sklearn estimator
    X_train    : training features
    y_train    : training labels
    model_name : str – display name for logging

    Returns
    -------
    Trained model object

    Example
    -------
    >>> trained = train_model(LogisticRegression(), X_train, y_train, "LR")
    [INFO] Training: Logistic Regression ... Done!
    """
    print(f"[INFO] Training: {model_name:22s} ...", end=" ")
    model.fit(X_train, y_train)
    print("Done!")
    return model


# ──────────────────────────────────────────────────────────────
# 4. EVALUATE A SINGLE MODEL
# ──────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test,
                   model_name: str = "Model") -> dict:
    """
    Evaluate a trained model using multiple metrics.

    Metrics Computed
    ----------------
    Accuracy  : (TP+TN) / total
    Precision : TP / (TP+FP) – how many predicted positives are correct
    Recall    : TP / (TP+FN) – how many actual positives are found
    F1-Score  : Harmonic mean of Precision and Recall
    ROC-AUC   : Area under ROC curve (1.0 = perfect)

    Parameters
    ----------
    model      : trained sklearn estimator
    X_test     : test features
    y_test     : true labels
    model_name : str

    Returns
    -------
    dict : metric name → value

    Example
    -------
    >>> metrics = evaluate_model(model, X_test, y_test, "RF")
    [INFO] Evaluating: Random Forest
    Accuracy  : 0.8436
    Precision : 0.8250
    Recall    : 0.7600
    F1-Score  : 0.7912
    ROC-AUC   : 0.8891
    """
    y_pred = model.predict(X_test)
    y_prob = (model.predict_proba(X_test)[:, 1]
              if hasattr(model, 'predict_proba') else None)

    metrics = {
        'Model': model_name,
        'Accuracy':  round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
        'Recall':    round(recall_score(y_test, y_pred, zero_division=0), 4),
        'F1-Score':  round(f1_score(y_test, y_pred, zero_division=0), 4),
        'ROC-AUC':   round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
    }

    print(f"\n{'=' * 45}")
    print(f"  Results: {model_name}")
    print(f"{'=' * 45}")
    for k, v in metrics.items():
        if k != 'Model':
            print(f"  {k:12s}: {v}")

    return metrics


# ──────────────────────────────────────────────────────────────
# 5. CROSS-VALIDATION
# ──────────────────────────────────────────────────────────────

def cross_validate_model(model, X, y,
                          model_name: str = "Model",
                          cv: int = 5) -> dict:
    """
    Perform k-fold cross-validation to get a more reliable
    estimate of model performance (avoids over-optimistic test results).

    In k-fold CV:
    - Data is split into k equal folds
    - The model trains on k-1 folds and tests on the remaining fold
    - This repeats k times, and results are averaged

    Parameters
    ----------
    model      : sklearn estimator (unfitted)
    X          : full feature matrix
    y          : full target vector
    model_name : str
    cv         : int – number of folds (default 5)

    Returns
    -------
    dict : {mean_accuracy, std_accuracy, cv_scores}

    Example
    -------
    >>> cv_res = cross_validate_model(RandomForestClassifier(), X, y, "RF")
    [INFO] 5-Fold CV | Random Forest: 0.8215 ± 0.0183
    """
    scores = cross_val_score(model, X, y, cv=cv,
                             scoring='accuracy', n_jobs=-1)
    result = {
        'Model': model_name,
        'CV_Mean': round(scores.mean(), 4),
        'CV_Std':  round(scores.std(), 4),
        'CV_Scores': scores.tolist()
    }
    print(f"[INFO] {cv}-Fold CV | {model_name:22s}: "
          f"{result['CV_Mean']:.4f} ± {result['CV_Std']:.4f}")
    return result


# ──────────────────────────────────────────────────────────────
# 6. CONFUSION MATRIX DATA
# ──────────────────────────────────────────────────────────────

def get_confusion_matrix(model, X_test, y_test) -> np.ndarray:
    """
    Return the confusion matrix for a trained model.

    Confusion Matrix Structure:
    ┌──────────────────┬───────────────────┐
    │  True Negative   │  False Positive   │  (predicted 0s)
    ├──────────────────┼───────────────────┤
    │  False Negative  │  True Positive    │  (predicted 1s)
    └──────────────────┴───────────────────┘

    Parameters
    ----------
    model  : trained sklearn estimator
    X_test : test features
    y_test : true labels

    Returns
    -------
    np.ndarray : 2×2 confusion matrix
    """
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred)


# ──────────────────────────────────────────────────────────────
# 7. PRINT CLASSIFICATION REPORT
# ──────────────────────────────────────────────────────────────

def print_classification_report(model, X_test, y_test,
                                  model_name: str = "") -> None:
    """
    Print a full sklearn classification report with per-class metrics.

    Parameters
    ----------
    model      : trained estimator
    X_test     : test features
    y_test     : true labels
    model_name : display name
    """
    y_pred = model.predict(X_test)
    print(f"\nClassification Report – {model_name}")
    print("-" * 50)
    print(classification_report(
        y_test, y_pred,
        target_names=['Not Survived', 'Survived']
    ))


# ──────────────────────────────────────────────────────────────
# 8. FEATURE IMPORTANCE (for tree-based models)
# ──────────────────────────────────────────────────────────────

def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """
    Extract feature importances from tree-based models
    (Decision Tree, Random Forest).

    Parameters
    ----------
    model         : trained tree-based model
    feature_names : list of column names

    Returns
    -------
    pd.DataFrame : sorted feature importance table

    Example
    -------
    >>> imp_df = get_feature_importance(rf_model, X_train.columns)
    Feature      Importance
    Sex          0.2843
    Fare         0.2214
    Age          0.1987
    ...
    """
    if not hasattr(model, 'feature_importances_'):
        print("[WARN] Model does not support feature importances.")
        return pd.DataFrame()

    imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).reset_index(drop=True)

    print("\nFeature Importances:")
    print(imp_df.to_string(index=False))
    return imp_df


# ──────────────────────────────────────────────────────────────
# 9. FULL PIPELINE
# ──────────────────────────────────────────────────────────────

def run_all_models(filepath: str) -> tuple:
    """
    Execute the complete Task 2 pipeline:
    1. Load & split data
    2. Train all 6 models
    3. Evaluate with train/test split
    4. Run 5-fold cross-validation
    5. Print comparison table

    Parameters
    ----------
    filepath : str – path to cleaned_dataset.csv

    Returns
    -------
    tuple : (trained_models, results_df, cv_results_df, X_train, X_test,
              y_train, y_test)
    """
    print("=" * 55)
    print("  TASK 2 – SUPERVISED LEARNING MODELS")
    print("=" * 55)

    # Load data
    X_train, X_test, y_train, y_test = load_and_split(filepath)
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])

    # Get models
    models = get_models()

    # Train & evaluate
    print("\n" + "─" * 55)
    print("  TRAINING & EVALUATION")
    print("─" * 55)

    trained_models = {}
    all_metrics = []
    all_cv = []

    for name, model in models.items():
        # Train
        trained = train_model(model, X_train, y_train, name)
        trained_models[name] = trained

        # Evaluate on test set
        metrics = evaluate_model(trained, X_test, y_test, name)
        all_metrics.append(metrics)

        # Cross-validation
        cv_res = cross_validate_model(model, X_full, y_full, name)
        all_cv.append(cv_res)

    # Comparison table
    results_df = pd.DataFrame(all_metrics).set_index('Model')
    cv_df = pd.DataFrame([
        {'Model': r['Model'],
         'CV Mean Accuracy': r['CV_Mean'],
         'CV Std': r['CV_Std']}
        for r in all_cv
    ]).set_index('Model')

    print("\n" + "=" * 60)
    print("  FINAL COMPARISON TABLE")
    print("=" * 60)
    print(results_df.to_string())

    print("\n" + "=" * 60)
    print("  5-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 60)
    print(cv_df.to_string())

    # Best model
    best = results_df['F1-Score'].idxmax()
    print(f"\n🏆 Best Model (by F1-Score): {best} "
          f"→ F1 = {results_df.loc[best, 'F1-Score']}")

    return trained_models, results_df, cv_df, X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_all_models("data/cleaned_dataset.csv")
