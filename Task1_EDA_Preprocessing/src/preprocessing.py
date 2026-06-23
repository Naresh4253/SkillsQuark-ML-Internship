"""
preprocessing.py
================
Module for encoding and scaling features in the Titanic dataset.

Author  : ML Internship – Task 1
Version : 1.0.0
PEP8    : Compliant
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler


# ──────────────────────────────────────────────────────────────
# 1. LABEL ENCODING
# ──────────────────────────────────────────────────────────────

def label_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode binary categorical columns using Label Encoding.

    Label Encoding converts each category to an integer:
        male   → 0
        female → 1

    Used for binary categories (only 2 unique values) because
    it doesn't inflate dimensionality like One-Hot Encoding.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after cleaning.

    Returns
    -------
    pd.DataFrame
        DataFrame with 'Sex' column label-encoded.

    Example
    -------
    >>> df = label_encoding(df)
    [INFO] Label Encoded: Sex  →  male=0, female=1
    Before: ['male', 'female', 'male']
    After : [0, 1, 0]
    """
    le = LabelEncoder()

    if 'Sex' in df.columns:
        df['Sex'] = le.fit_transform(df['Sex'])
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        print(f"[INFO] Label Encoded: Sex  →  {mapping}")

    return df


# ──────────────────────────────────────────────────────────────
# 2. ONE-HOT ENCODING
# ──────────────────────────────────────────────────────────────

def one_hot_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply One-Hot Encoding to nominal multi-class columns.

    One-Hot Encoding converts each category into a separate
    binary column (0 or 1). Used for 'Embarked' which has 3
    values (S, C, Q) with no natural ordinal relationship.

    drop_first=True avoids the "dummy variable trap" (multicollinearity).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with 'Embarked' one-hot encoded.

    Example
    -------
    >>> df = one_hot_encoding(df)
    [INFO] One-Hot Encoded: Embarked → ['Embarked_C', 'Embarked_Q']
    """
    if 'Embarked' in df.columns:
        ohe_df = pd.get_dummies(df['Embarked'], prefix='Embarked', drop_first=True)
        df = pd.concat([df.drop(columns=['Embarked']), ohe_df], axis=1)
        new_cols = [c for c in df.columns if c.startswith('Embarked_')]
        print(f"[INFO] One-Hot Encoded: Embarked → {new_cols}")

    return df


# ──────────────────────────────────────────────────────────────
# 3. FEATURE SCALING – STANDARD SCALER
# ──────────────────────────────────────────────────────────────

def standard_scaling(df: pd.DataFrame,
                     columns: list = None) -> pd.DataFrame:
    """
    Apply Standard Scaling (Z-score normalization) to numeric columns.

    Formula: z = (x - mean) / std
    Result : mean=0, std=1 for each column.

    Used for: Age, Fare
    Why     : These columns have very different ranges;
              scaling puts them on the same scale for ML models
              like Logistic Regression, SVM, KNN.

    Parameters
    ----------
    df      : pd.DataFrame
    columns : list of column names to scale (default: Age, Fare)

    Returns
    -------
    pd.DataFrame
        DataFrame with scaled columns.

    Example
    -------
    >>> df = standard_scaling(df, columns=['Age', 'Fare'])
    [INFO] Standard Scaled: Age   → mean≈0, std≈1
    [INFO] Standard Scaled: Fare  → mean≈0, std≈1
    """
    if columns is None:
        columns = [c for c in ['Age', 'Fare'] if c in df.columns]

    scaler = StandardScaler()
    df[columns] = scaler.fit_transform(df[columns])

    for col in columns:
        print(f"[INFO] Standard Scaled: {col:10s} → "
              f"mean={df[col].mean():.4f}, std={df[col].std():.4f}")

    return df


# ──────────────────────────────────────────────────────────────
# 4. FEATURE SCALING – MIN-MAX SCALER
# ──────────────────────────────────────────────────────────────

def minmax_scaling(df: pd.DataFrame,
                   columns: list = None) -> pd.DataFrame:
    """
    Apply Min-Max Scaling to compress values into [0, 1].

    Formula: x_scaled = (x - x_min) / (x_max - x_min)

    Used when tree-based models or neural networks are preferred,
    or when you want to preserve 0 as a meaningful minimum.

    Parameters
    ----------
    df      : pd.DataFrame
    columns : list of column names to scale

    Returns
    -------
    pd.DataFrame
        DataFrame with min-max scaled columns.

    Example
    -------
    >>> df = minmax_scaling(df, columns=['Age', 'Fare'])
    [INFO] MinMax Scaled: Age   → min=0.0, max=1.0
    """
    if columns is None:
        columns = [c for c in ['Age', 'Fare'] if c in df.columns]

    scaler = MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])

    for col in columns:
        print(f"[INFO] MinMax Scaled: {col:10s} → "
              f"min={df[col].min():.4f}, max={df[col].max():.4f}")

    return df


# ──────────────────────────────────────────────────────────────
# 5. FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features from existing ones to improve model performance.

    New Features Created
    --------------------
    FamilySize   : SibSp + Parch + 1  (total family on board)
    IsAlone      : 1 if FamilySize == 1, else 0
    FarePerPerson: Fare / FamilySize  (rough cost share per person)

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with new engineered features.

    Example
    -------
    >>> df = feature_engineering(df)
    [INFO] Feature created: FamilySize
    [INFO] Feature created: IsAlone
    [INFO] Feature created: FarePerPerson
    """
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    print("[INFO] Feature created: FamilySize (SibSp + Parch + 1)")

    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    print("[INFO] Feature created: IsAlone (1=alone, 0=with family)")

    if 'Fare' in df.columns:
        df['FarePerPerson'] = df['Fare'] / df['FamilySize']
        print("[INFO] Feature created: FarePerPerson (Fare / FamilySize)")

    return df


# ──────────────────────────────────────────────────────────────
# 6. FEATURE SELECTION
# ──────────────────────────────────────────────────────────────

def feature_selection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select the most relevant features for survival prediction.

    Strategy used: Manual domain knowledge selection.
    Final features kept:
        Pclass, Sex, Age, SibSp, Parch, Fare,
        FamilySize, IsAlone, FarePerPerson,
        Embarked_C, Embarked_Q   (if present)

    Target column: Survived

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with only selected features + target.

    Example
    -------
    >>> df = feature_selection(df)
    [INFO] Features selected: 11 columns
    """
    base_features = [
        'Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch',
        'Fare', 'FamilySize', 'IsAlone', 'FarePerPerson'
    ]
    ohe_features = [c for c in df.columns if c.startswith('Embarked_')]
    final_cols = [c for c in base_features + ohe_features if c in df.columns]

    df = df[final_cols]
    print(f"[INFO] Features selected: {len(final_cols)} columns")
    print(f"       Columns: {final_cols}")
    return df


# ──────────────────────────────────────────────────────────────
# PIPELINE RUNNER
# ──────────────────────────────────────────────────────────────

def run_preprocessing_pipeline(df: pd.DataFrame,
                                out_path: str) -> pd.DataFrame:
    """
    Execute the full preprocessing pipeline.

    Steps
    -----
    1. Label Encoding    (Sex)
    2. One-Hot Encoding  (Embarked)
    3. Feature Engineering
    4. Standard Scaling  (Age, Fare, FarePerPerson)
    5. Feature Selection

    Parameters
    ----------
    df       : pd.DataFrame – cleaned data
    out_path : str          – final output CSV path

    Returns
    -------
    pd.DataFrame – fully preprocessed DataFrame
    """
    print("=" * 55)
    print("  PREPROCESSING PIPELINE  –  Task 1 (EDA & Preprocessing)")
    print("=" * 55)

    df = label_encoding(df)
    df = one_hot_encoding(df)
    df = feature_engineering(df)
    df = standard_scaling(df, columns=['Age', 'Fare', 'FarePerPerson'])
    df = feature_selection(df)

    df.to_csv(out_path, index=False)
    print(f"\n[DONE] Final dataset saved: {out_path}")
    print(f"       Final shape: {df.shape}")
    return df


# ──────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from src.data_cleaning import run_cleaning_pipeline

    df = run_cleaning_pipeline(
        raw_path="data/raw/titanic.csv",
        out_path="data/processed/titanic_cleaned_temp.csv"
    )
    run_preprocessing_pipeline(
        df,
        out_path="data/processed/cleaned_dataset.csv"
    )
