"""
hyperparameter_tuning.py
========================
Hyperparameter Tuning for Task 3: Model Optimization.

Techniques Implemented
----------------------
1. GridSearchCV    – Exhaustive search over every combination
2. RandomizedSearchCV – Random sampling from parameter distributions
3. Cross-validated scoring for each candidate

Models Tuned
------------
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. SVM (RBF kernel)
5. KNN

Author  : ML Internship – Task 3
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
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV,
    train_test_split, StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score
)
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────
# 1. LOAD & SPLIT
# ──────────────────────────────────────────────────────────────

def load_data(filepath: str):
    """
    Load cleaned dataset and return X, y, train/test splits.

    Returns
    -------
    X_train, X_test, y_train, y_test, X, y
    """
    df = pd.read_csv(filepath)
    X = df.drop(columns=['Survived'])
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"[INFO] Data loaded: {df.shape[0]} rows × {X.shape[1]} features")
    print(f"[INFO] Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test, X, y


# ──────────────────────────────────────────────────────────────
# 2. BASELINE MODELS (default hyperparameters from Task 2)
# ──────────────────────────────────────────────────────────────

def get_baseline_models() -> dict:
    """
    Return baseline models with Task 2 default hyperparameters.
    These are the 'before' results for comparison.

    Returns
    -------
    dict : {name: estimator}
    """
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=7, random_state=42, n_jobs=-1),
        'SVM': SVC(
            kernel='rbf', probability=True, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
    }


# ──────────────────────────────────────────────────────────────
# 3. PARAMETER GRIDS FOR GRID SEARCH
# ──────────────────────────────────────────────────────────────

def get_param_grids() -> dict:
    """
    Define hyperparameter grids for GridSearchCV.

    Each key is the model name; value is a dict of
    parameter_name → [list of values to try].

    Total combinations per model:
    - Logistic Regression : 4 × 3 = 12
    - Decision Tree       : 4 × 3 × 2 = 24
    - Random Forest       : 3 × 3 × 2 = 18
    - SVM                 : 3 × 4 × 3 = 36
    - KNN                 : 6 × 2 × 2 = 24

    Returns
    -------
    dict : {model_name: param_grid_dict}
    """
    return {
        'Logistic Regression': {
            'C':        [0.01, 0.1, 1.0, 10.0],   # inverse regularization
            'solver':   ['lbfgs', 'liblinear', 'saga'],
        },
        'Decision Tree': {
            'max_depth':        [3, 5, 7, 10],
            'min_samples_split': [2, 5, 10],
            'criterion':        ['gini', 'entropy'],
        },
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth':    [5, 7, 10],
            'criterion':    ['gini', 'entropy'],
        },
        'SVM': {
            'C':      [0.1, 1.0, 10.0],
            'kernel': ['rbf', 'linear', 'poly', 'sigmoid'],
            'gamma':  ['scale', 'auto', 0.01],
        },
        'KNN': {
            'n_neighbors': [3, 5, 7, 9, 11, 15],
            'weights':     ['uniform', 'distance'],
            'metric':      ['euclidean', 'manhattan'],
        },
    }


# ──────────────────────────────────────────────────────────────
# 4. GRID SEARCH CV
# ──────────────────────────────────────────────────────────────

def run_grid_search(model, param_grid: dict,
                    X_train, y_train,
                    model_name: str = "",
                    cv: int = 5,
                    scoring: str = 'f1') -> dict:
    """
    Run exhaustive Grid Search with cross-validation.

    GridSearchCV tests every possible combination of the
    given parameter grid and selects the combination with
    the best cross-validated score.

    Parameters
    ----------
    model      : sklearn estimator (unfitted)
    param_grid : dict – parameter grid
    X_train    : training features
    y_train    : training labels
    model_name : str
    cv         : int – number of CV folds (default 5)
    scoring    : str – metric to optimize (default 'f1')

    Returns
    -------
    dict : {best_params, best_score, best_estimator, cv_results}

    Example
    -------
    >>> result = run_grid_search(SVC(), svm_grid, X_train, y_train, "SVM")
    [INFO] GridSearchCV: SVM  |  Combinations: 36  |  Total fits: 180
    [INFO] Best Params: {'C': 10.0, 'gamma': 'scale', 'kernel': 'rbf'}
    [INFO] Best CV F1 : 0.7812
    """
    n_combinations = 1
    for v in param_grid.values():
        n_combinations *= len(v)

    print(f"\n[INFO] GridSearchCV: {model_name:22s} | "
          f"Combinations: {n_combinations:3d} | "
          f"Total fits: {n_combinations * cv}")

    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    gs = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv_strategy,
        n_jobs=-1,
        verbose=0,
        return_train_score=True
    )
    gs.fit(X_train, y_train)

    print(f"[INFO] Best Params : {gs.best_params_}")
    print(f"[INFO] Best CV {scoring.upper():3s}: {gs.best_score_:.4f}")

    return {
        'model_name':    model_name,
        'best_params':   gs.best_params_,
        'best_score':    round(gs.best_score_, 4),
        'best_estimator': gs.best_estimator_,
        'cv_results':    pd.DataFrame(gs.cv_results_),
    }


# ──────────────────────────────────────────────────────────────
# 5. RANDOMIZED SEARCH CV
# ──────────────────────────────────────────────────────────────

def get_random_param_distributions() -> dict:
    """
    Define parameter distributions for RandomizedSearchCV.

    Distributions allow sampling from continuous ranges —
    more efficient than grid search for large hyperparameter spaces.

    Returns
    -------
    dict : {model_name: param_distributions}
    """
    from scipy.stats import uniform, randint, loguniform

    return {
        'Random Forest': {
            'n_estimators':      randint(50, 500),       # 50 to 500
            'max_depth':         randint(3, 20),          # 3 to 20
            'min_samples_split': randint(2, 20),
            'min_samples_leaf':  randint(1, 10),
            'max_features':      ['sqrt', 'log2', None],
            'criterion':         ['gini', 'entropy'],
        },
        'SVM': {
            'C':      loguniform(0.01, 100),   # log-uniform between 0.01 and 100
            'gamma':  loguniform(0.001, 1.0),
            'kernel': ['rbf', 'linear', 'poly'],
        },
    }


def run_random_search(model, param_dist: dict,
                      X_train, y_train,
                      model_name: str = "",
                      n_iter: int = 50,
                      cv: int = 5,
                      scoring: str = 'f1') -> dict:
    """
    Run Randomized Search with cross-validation.

    Instead of testing all combinations, randomly samples
    n_iter parameter sets. Much faster for large grids while
    still finding near-optimal hyperparameters.

    Parameters
    ----------
    model      : sklearn estimator
    param_dist : dict – parameter distributions
    X_train    : training features
    y_train    : training labels
    model_name : str
    n_iter     : int – number of random combinations to try
    cv         : int – CV folds
    scoring    : str – metric to optimize

    Returns
    -------
    dict : {best_params, best_score, best_estimator}

    Example
    -------
    >>> result = run_random_search(RandomForestClassifier(),
    ...     rf_dist, X_train, y_train, "RF", n_iter=50)
    [INFO] RandomizedSearchCV: Random Forest | Iterations: 50 | Total fits: 250
    """
    print(f"\n[INFO] RandomizedSearchCV: {model_name:22s} | "
          f"Iterations: {n_iter} | Total fits: {n_iter * cv}")

    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    rs = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv_strategy,
        n_jobs=-1,
        verbose=0,
        random_state=42,
        return_train_score=True
    )
    rs.fit(X_train, y_train)

    print(f"[INFO] Best Params : {rs.best_params_}")
    print(f"[INFO] Best CV {scoring.upper():3s}: {rs.best_score_:.4f}")

    return {
        'model_name':     model_name,
        'best_params':    rs.best_params_,
        'best_score':     round(rs.best_score_, 4),
        'best_estimator': rs.best_estimator_,
        'cv_results':     pd.DataFrame(rs.cv_results_),
    }


# ──────────────────────────────────────────────────────────────
# 6. EVALUATE TUNED MODEL
# ──────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name: str = "") -> dict:
    """
    Evaluate a trained model on the held-out test set.

    Parameters
    ----------
    model      : trained estimator
    X_test     : test features
    y_test     : true labels
    model_name : str

    Returns
    -------
    dict : all metrics
    """
    y_pred = model.predict(X_test)
    y_prob = (model.predict_proba(X_test)[:, 1]
              if hasattr(model, 'predict_proba') else None)

    metrics = {
        'Model':     model_name,
        'Accuracy':  round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
        'Recall':    round(recall_score(y_test, y_pred, zero_division=0), 4),
        'F1-Score':  round(f1_score(y_test, y_pred, zero_division=0), 4),
        'ROC-AUC':   round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
    }
    return metrics


# ──────────────────────────────────────────────────────────────
# 7. COMPARE BASELINE vs TUNED
# ──────────────────────────────────────────────────────────────

def compare_before_after(baseline_metrics: list,
                          tuned_metrics: list) -> pd.DataFrame:
    """
    Build a comparison DataFrame showing improvement
    from default → tuned hyperparameters.

    Parameters
    ----------
    baseline_metrics : list of metric dicts (Task 2 defaults)
    tuned_metrics    : list of metric dicts (after tuning)

    Returns
    -------
    pd.DataFrame : comparison table with delta columns
    """
    base_df = pd.DataFrame(baseline_metrics).set_index('Model')
    tune_df = pd.DataFrame(tuned_metrics).set_index('Model')

    comparison = pd.DataFrame()
    for metric in ['Accuracy', 'F1-Score', 'ROC-AUC']:
        if metric in base_df.columns and metric in tune_df.columns:
            comparison[f'{metric}_Before'] = base_df[metric]
            comparison[f'{metric}_After']  = tune_df[metric]
            comparison[f'{metric}_Delta']  = (
                tune_df[metric] - base_df[metric]).round(4)

    return comparison


# ──────────────────────────────────────────────────────────────
# 8. FULL TUNING PIPELINE
# ──────────────────────────────────────────────────────────────

def run_tuning_pipeline(filepath: str) -> dict:
    """
    Full Task 3 hyperparameter tuning pipeline:

    1. Load data
    2. Train baseline models (Task 2 defaults)
    3. Run GridSearchCV on all 5 models
    4. Run RandomizedSearchCV on RF and SVM
    5. Compare before vs after
    6. Return all results

    Parameters
    ----------
    filepath : str – path to cleaned_dataset.csv

    Returns
    -------
    dict with keys:
        X_train, X_test, y_train, y_test,
        baseline_models, tuned_models,
        gs_results, rs_results,
        baseline_metrics, tuned_metrics,
        comparison_df
    """
    print("=" * 60)
    print("  TASK 3 – MODEL OPTIMIZATION & HYPERPARAMETER TUNING")
    print("=" * 60)

    # --- Load ---
    X_train, X_test, y_train, y_test, X, y = load_data(filepath)

    # --- Baseline ---
    print("\n" + "─" * 60)
    print("  STEP 1: BASELINE MODELS (Default Hyperparameters)")
    print("─" * 60)
    baseline_models = get_baseline_models()
    baseline_metrics = []
    for name, model in baseline_models.items():
        model.fit(X_train, y_train)
        m = evaluate_model(model, X_test, y_test, name)
        baseline_metrics.append(m)
        print(f"  {name:22s} → Acc={m['Accuracy']:.4f}  "
              f"F1={m['F1-Score']:.4f}  AUC={m['ROC-AUC']:.4f}")

    # --- Grid Search ---
    print("\n" + "─" * 60)
    print("  STEP 2: GRID SEARCH CV (Exhaustive)")
    print("─" * 60)
    param_grids = get_param_grids()
    fresh_models = get_baseline_models()

    gs_results = {}
    tuned_models_gs = {}
    for name, model in fresh_models.items():
        if name in param_grids:
            res = run_grid_search(
                model, param_grids[name],
                X_train, y_train, name,
                cv=5, scoring='f1')
            gs_results[name] = res
            tuned_models_gs[name] = res['best_estimator']

    # --- Randomized Search (RF + SVM extra) ---
    print("\n" + "─" * 60)
    print("  STEP 3: RANDOMIZED SEARCH CV (Wider Exploration)")
    print("─" * 60)
    rand_dists = get_random_param_distributions()
    rs_results = {}
    for name, dist in rand_dists.items():
        model_map = {
            'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
            'SVM': SVC(probability=True, random_state=42),
        }
        res = run_random_search(
            model_map[name], dist,
            X_train, y_train, name,
            n_iter=50, cv=5, scoring='f1')
        rs_results[name] = res

        # Use RandomSearch result if better than GridSearch
        if name in gs_results:
            if res['best_score'] > gs_results[name]['best_score']:
                tuned_models_gs[name] = res['best_estimator']
                print(f"  [UPDATE] RandomSearch beat GridSearch for {name}: "
                      f"{res['best_score']:.4f} > {gs_results[name]['best_score']:.4f}")

    # --- Evaluate tuned models ---
    print("\n" + "─" * 60)
    print("  STEP 4: EVALUATE TUNED MODELS ON TEST SET")
    print("─" * 60)
    tuned_metrics = []
    for name, model in tuned_models_gs.items():
        m = evaluate_model(model, X_test, y_test, name)
        tuned_metrics.append(m)
        print(f"  {name:22s} → Acc={m['Accuracy']:.4f}  "
              f"F1={m['F1-Score']:.4f}  AUC={m['ROC-AUC']:.4f}")

    # --- Compare ---
    print("\n" + "─" * 60)
    print("  STEP 5: BEFORE vs AFTER COMPARISON")
    print("─" * 60)
    comparison_df = compare_before_after(baseline_metrics, tuned_metrics)
    print(comparison_df.to_string())

    # Best tuned model
    tuned_df = pd.DataFrame(tuned_metrics).set_index('Model')
    best = tuned_df['F1-Score'].idxmax()
    print(f"\n🏆 Best Tuned Model: {best} → F1={tuned_df.loc[best,'F1-Score']:.4f}")

    return {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'baseline_models': baseline_models,
        'tuned_models': tuned_models_gs,
        'gs_results': gs_results,
        'rs_results': rs_results,
        'baseline_metrics': baseline_metrics,
        'tuned_metrics': tuned_metrics,
        'comparison_df': comparison_df,
        'feature_names': list(X_train.columns),
    }


# ──────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_tuning_pipeline("data/cleaned_dataset.csv")
