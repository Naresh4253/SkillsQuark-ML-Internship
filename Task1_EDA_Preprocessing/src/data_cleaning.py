"""
data_cleaning.py
================
Module for cleaning raw Titanic dataset.

Author  : ML Internship – Task 1
Version : 1.0.0
PEP8    : Compliant
"""

import pandas as pd
import numpy as np


# ──────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load CSV dataset from the given filepath.

    Parameters
    ----------
    filepath : str
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.

    Example
    -------
    >>> df = load_data("data/raw/titanic.csv")
    >>> print(df.shape)
    (893, 12)
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Data loaded successfully. Shape: {df.shape}")
    return df


# ──────────────────────────────────────────────────────────────
# 2. REMOVE DUPLICATES
# ──────────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove exact duplicate rows from the DataFrame.

    Duplicate rows are identical across ALL columns. Keeping them
    would skew statistics and model training.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (possibly containing duplicates).

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicates removed.

    Example
    -------
    >>> df = remove_duplicates(df)
    [INFO] Duplicates found : 2
    [INFO] Duplicates removed. New shape: (891, 12)
    """
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    removed = before - after
    print(f"[INFO] Duplicates found : {removed}")
    print(f"[INFO] Duplicates removed. New shape: {df.shape}")
    return df.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────
# 3. HANDLE MISSING VALUES
# ──────────────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values with domain-appropriate strategies:

    | Column    | Strategy           | Reason                          |
    |-----------|--------------------|----------------------------------|
    | Age       | Median imputation  | Skewed; robust to outliers       |
    | Fare      | Median imputation  | Skewed; outliers present         |
    | Embarked  | Mode imputation    | Categorical; most-frequent fill  |
    | Cabin     | Drop column        | >70% missing; not recoverable    |

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after duplicate removal.

    Returns
    -------
    pd.DataFrame
        DataFrame with missing values handled.

    Example
    -------
    >>> df = handle_missing_values(df)
    [INFO] Age    → filled with median: 28.0
    [INFO] Fare   → filled with median: 14.45
    [INFO] Embarked → filled with mode: S
    [INFO] Cabin  → column dropped (too many nulls)
    """
    print("\n[INFO] Missing value summary BEFORE:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # --- Age: fill with median ---
    age_median = df['Age'].median()
    df['Age'] = df['Age'].fillna(age_median)
    print(f"\n[INFO] Age    → filled with median: {age_median:.1f}")

    # --- Fare: fill with median ---
    fare_median = df['Fare'].median()
    df['Fare'] = df['Fare'].fillna(fare_median)
    print(f"[INFO] Fare   → filled with median: {fare_median:.2f}")

    # --- Embarked: fill with mode ---
    emb_mode = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(emb_mode)
    print(f"[INFO] Embarked → filled with mode: {emb_mode}")

    # --- Cabin: drop (>70% missing) ---
    if 'Cabin' in df.columns:
        df.drop(columns=['Cabin'], inplace=True)
        print("[INFO] Cabin  → column dropped (too many nulls)")

    print("\n[INFO] Missing value summary AFTER:")
    remaining = df.isnull().sum().sum()
    print(f"       Total remaining nulls: {remaining}")
    return df


# ──────────────────────────────────────────────────────────────
# 4. DROP UNNECESSARY COLUMNS
# ──────────────────────────────────────────────────────────────

def drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop columns that carry no predictive value for survival:
    - PassengerId : unique row identifier only
    - Name        : free text; not used without feature engineering
    - Ticket      : arbitrary alphanumeric; high cardinality

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with irrelevant columns removed.

    Example
    -------
    >>> df = drop_unnecessary_columns(df)
    [INFO] Dropped columns: ['PassengerId', 'Name', 'Ticket']
    """
    cols_to_drop = [c for c in ['PassengerId', 'Name', 'Ticket'] if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"[INFO] Dropped columns: {cols_to_drop}")
    return df


# ──────────────────────────────────────────────────────────────
# 5. SAVE INTERMEDIATE CLEANED DATA
# ──────────────────────────────────────────────────────────────

def save_cleaned_data(df: pd.DataFrame, filepath: str) -> None:
    """
    Save cleaned DataFrame to CSV.

    Parameters
    ----------
    df       : pd.DataFrame – cleaned data
    filepath : str          – output path

    Example
    -------
    >>> save_cleaned_data(df, "data/processed/titanic_cleaned.csv")
    [INFO] Cleaned data saved to: data/processed/titanic_cleaned.csv
    """
    df.to_csv(filepath, index=False)
    print(f"[INFO] Cleaned data saved to: {filepath}")


# ──────────────────────────────────────────────────────────────
# PIPELINE RUNNER
# ──────────────────────────────────────────────────────────────

def run_cleaning_pipeline(raw_path: str, out_path: str) -> pd.DataFrame:
    """
    Execute the full data cleaning pipeline end-to-end.

    Steps
    -----
    1. Load raw data
    2. Remove duplicates
    3. Handle missing values
    4. Drop unnecessary columns
    5. Save cleaned data

    Parameters
    ----------
    raw_path : str – path to raw CSV
    out_path : str – path to save cleaned CSV

    Returns
    -------
    pd.DataFrame – cleaned DataFrame
    """
    print("=" * 55)
    print("  DATA CLEANING PIPELINE  –  Task 1 (EDA & Preprocessing)")
    print("=" * 55)

    df = load_data(raw_path)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = drop_unnecessary_columns(df)
    save_cleaned_data(df, out_path)

    print("\n[DONE] Cleaning pipeline complete.")
    print(f"       Final shape: {df.shape}")
    return df


# ──────────────────────────────────────────────────────────────
# ENTRY POINT (run as script)
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_cleaning_pipeline(
        raw_path="data/raw/titanic.csv",
        out_path="data/processed/titanic_cleaned.csv"
    )
