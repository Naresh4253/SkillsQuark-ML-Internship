# Task 1 – EDA & Data Preprocessing
## Machine Learning Internship Report

---

| Field | Details |
|-------|---------|
| **Task** | Task 1 – Exploratory Data Analysis & Data Preprocessing |
| **Dataset** | Titanic Passenger Dataset |
| **Technology** | Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn |
| **Deliverable** | Cleaned dataset + Jupyter Notebook + Visualizations |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Objectives](#2-objectives)
3. [Dataset Description](#3-dataset-description)
4. [EDA Findings](#4-eda-findings)
5. [Data Cleaning Process](#5-data-cleaning-process)
6. [Encoding & Feature Engineering](#6-encoding--feature-engineering)
7. [Feature Scaling](#7-feature-scaling)
8. [Visualizations](#8-visualizations)
9. [Results & Metrics](#9-results--metrics)
10. [Conclusion](#10-conclusion)
11. [Future Improvements](#11-future-improvements)
12. [References](#12-references)

---

## 1. Introduction

Data is the foundation of every Machine Learning system. Before any model can learn patterns,
the raw data must be explored, understood, cleaned, and transformed. This process is broadly
called **EDA (Exploratory Data Analysis)** and **Data Preprocessing**.

This internship project (Task 1) demonstrates these two foundational skills using the
**Titanic Passenger Dataset** — one of the most studied datasets in data science. The dataset
records information about 891 passengers who were aboard the RMS Titanic when it sank on
April 15, 1912, and whether each passenger survived.

Through this project, we:
- Systematically explore the raw dataset
- Identify and resolve data quality issues
- Transform raw data into a format suitable for ML model training
- Produce professional visualizations that communicate data insights

The entire pipeline is implemented in Python using industry-standard libraries and follows
**PEP8 coding standards** throughout.

---

## 2. Objectives

The primary objectives of this task are:

1. **Load and inspect** the raw Titanic dataset
2. **Perform EDA** to understand data structure, distributions, and relationships
3. **Identify data quality issues**: missing values, duplicates, outliers
4. **Clean the data**: impute or drop missing values; remove duplicates
5. **Encode categorical features** for compatibility with ML algorithms
6. **Engineer new features** to improve predictive power
7. **Scale numeric features** to normalize ranges
8. **Select the most relevant features** for the prediction task
9. **Save the final cleaned dataset** as `cleaned_dataset.csv`
10. **Document all findings** with visualizations and commentary

---

## 3. Dataset Description

### 3.1 Source

The Titanic dataset is publicly available from the
[Kaggle Titanic competition](https://www.kaggle.com/c/titanic).
It is a standard benchmark dataset for binary classification tasks in machine learning.

### 3.2 Schema

| Column | Data Type | Role | Description |
|--------|-----------|------|-------------|
| PassengerId | int64 | ID | Unique row identifier |
| **Survived** | int64 | **Target** | 0 = Did not survive, 1 = Survived |
| Pclass | int64 | Feature | Ticket class (1 = Upper, 2 = Middle, 3 = Lower) |
| Name | object | Drop | Passenger full name (free text) |
| Sex | object | Feature | Gender (male / female) |
| Age | float64 | Feature | Age in years (has missing values) |
| SibSp | int64 | Feature | Number of siblings + spouses aboard |
| Parch | int64 | Feature | Number of parents + children aboard |
| Ticket | object | Drop | Ticket number (high cardinality, no pattern) |
| Fare | float64 | Feature | Ticket fare paid in British pounds |
| Cabin | object | Drop | Cabin number (77% missing) |
| Embarked | object | Feature | Port of embarkation (S / C / Q) |

### 3.3 Dataset Statistics

- **Total rows**: 893 (including 2 duplicate rows)
- **Total columns**: 12
- **Numeric columns**: 7
- **Categorical columns**: 5
- **Target variable**: `Survived` (binary: 0 or 1)
- **Class distribution**: ~61.8% did not survive, ~38.2% survived (imbalanced)

### 3.4 Missing Value Overview

| Column | Missing Count | Missing % | Strategy |
|--------|---------------|-----------|----------|
| Cabin | ~701 | ~78.6% | **Drop column** |
| Age | ~187 | ~20.9% | **Median imputation** |
| Fare | ~8 | ~0.9% | **Median imputation** |
| Embarked | ~2 | ~0.2% | **Mode imputation** |

---

## 4. EDA Findings

### 4.1 Data Types and Structure

Upon loading, we confirmed:
- **Numeric**: PassengerId, Survived, Pclass, Age, SibSp, Parch, Fare
- **Categorical**: Name, Sex, Ticket, Cabin, Embarked
- Age and Fare are `float64` (contain decimal values and NaN)
- All other numeric columns are `int64`

### 4.2 Summary Statistics

**Age:**
- Range: 0.42 – 80.0 years
- Mean: ~29.7 years (slightly right-skewed)
- Median: ~28.0 years
- Std Dev: ~14.5 years
- Notable: Young children (age < 5) had slightly higher survival rates

**Fare:**
- Range: 0.0 – ~512.0 pounds
- Mean: ~32.2 pounds
- Median: ~14.45 pounds (major right skew due to Class 1 outliers)
- Class 1 passengers paid significantly higher fares

**SibSp & Parch:**
- Most passengers were traveling alone (SibSp=0, Parch=0)
- Very few had large families (SibSp > 4 or Parch > 3)

### 4.3 Survival Analysis

| Group | Survival Rate |
|-------|--------------|
| Overall | 38.2% |
| Female | ~74% |
| Male | ~18% |
| Class 1 | ~62% |
| Class 2 | ~47% |
| Class 3 | ~24% |
| Children (Age < 16) | ~58% |
| Elderly (Age > 60) | ~22% |

**Key insight**: Gender (Sex) is the strongest predictor of survival. Passenger class (Pclass)
is the second most influential feature. This aligns with the historical "women and children
first" evacuation protocol.

### 4.4 Correlation Analysis

Top correlations with `Survived` (Pearson):

| Feature | Correlation |
|---------|-------------|
| Sex | -0.54 (males = 1, so negative = women survived more) |
| Pclass | -0.34 (higher class = lower class number = more survived) |
| Fare | +0.26 (higher fare → higher chance of survival) |
| Age | -0.07 (weak negative) |
| SibSp | -0.04 (negligible) |
| Parch | +0.08 (slight positive) |

Notable multicollinearity:
- `Fare` and `Pclass` are negatively correlated (−0.55): higher classes paid more
- `SibSp` and `Parch` are mildly correlated (+0.41): larger families travel together

### 4.5 Outlier Detection (IQR Method)

| Column | Q1 | Q3 | IQR | Upper Bound | Outlier Count |
|--------|----|----|-----|-------------|---------------|
| Age | 20.0 | 38.0 | 18.0 | 65.0 | ~11 |
| Fare | 7.9 | 31.0 | 23.1 | 65.65 | ~116 |
| SibSp | 0 | 1 | 1 | 2.5 | ~46 |
| Parch | 0 | 0 | 0 | 0 | ~213 |

**Observation**: Fare has the most extreme outliers (passengers paying £500+), all belonging
to first-class ticket holders. These are legitimate values, not errors, so we retain them but
apply Standard Scaling to reduce their impact on distance-based algorithms.

### 4.6 Embarkation Port Distribution

| Port | Code | Count | % |
|------|------|-------|---|
| Southampton | S | ~645 | 72.4% |
| Cherbourg | C | ~168 | 18.8% |
| Queenstown | Q | ~77 | 8.6% |

The overwhelming majority (72.4%) of passengers boarded at Southampton — the Titanic's
home port of departure.

---

## 5. Data Cleaning Process

### 5.1 Removing Duplicates

Two exact duplicate rows were detected and removed using `df.drop_duplicates()`.

```
Before: 893 rows
After : 891 rows
Removed: 2 rows
```

### 5.2 Handling Missing Values

#### Age (20.9% missing)

**Strategy**: Median imputation

**Rationale**: Age has a right-skewed distribution. The median is more robust to skewness
and outliers than the mean. Median value used: **28.0 years**.

An alternative approach (not used here but noted) is to impute Age by grouping on
Title extracted from Name (e.g., "Mr." → adult male median, "Miss." → young female median).
This yields more accurate imputation at the cost of complexity.

#### Fare (0.9% missing)

**Strategy**: Median imputation

**Rationale**: Only 8 values missing. Fare is heavily right-skewed due to first-class
passengers; median (£14.45) is a more representative central value than mean (£32.2).

#### Embarked (0.2% missing)

**Strategy**: Mode imputation

**Rationale**: Only 2 values missing in a 3-category column. Filling with the most
frequent category ('S' = Southampton) introduces minimal bias.

#### Cabin (78.6% missing)

**Strategy**: Drop the column entirely

**Rationale**: When more than 70% of values are missing, imputation would introduce
more noise than signal. No reliable pattern exists to recover cabin assignments.
The column is dropped entirely.

### 5.3 Dropping Irrelevant Columns

| Column | Reason for Dropping |
|--------|---------------------|
| PassengerId | Unique row ID; carries no predictive information |
| Name | Free text; requires NLP feature extraction for usefulness |
| Ticket | High-cardinality alphanumeric; no consistent pattern |

**After cleaning**: 891 rows × 8 columns, **0 missing values**.

---

## 6. Encoding & Feature Engineering

### 6.1 Label Encoding – Sex

The `Sex` column contains two values: `male` and `female`.

**Method**: `sklearn.preprocessing.LabelEncoder`

| Original | Encoded |
|----------|---------|
| female | 0 |
| male | 1 |

Label encoding is appropriate here because there are only two categories (binary).
For multi-class nominal columns, Label Encoding would incorrectly imply ordinal order.

### 6.2 One-Hot Encoding – Embarked

The `Embarked` column contains three values: `S`, `C`, `Q`.

**Method**: `pandas.get_dummies(drop_first=True)` (avoids dummy variable trap)

| Original | Embarked_C | Embarked_Q |
|----------|-----------|-----------|
| S | 0 | 0 |
| C | 1 | 0 |
| Q | 0 | 1 |

Setting `drop_first=True` drops the `Embarked_S` column since its value is fully
implied by the other two (multicollinearity prevention).

### 6.3 Feature Engineering

Three new features were engineered from existing columns:

#### FamilySize
```python
FamilySize = SibSp + Parch + 1
```
Captures total family members aboard (self + siblings/spouses + parents/children).
Ranges from 1 (traveling alone) to 11 (large family).

#### IsAlone
```python
IsAlone = (FamilySize == 1).astype(int)
```
Binary indicator: 1 if the passenger was traveling alone, 0 otherwise.
Passengers traveling alone had lower survival rates in this dataset.

#### FarePerPerson
```python
FarePerPerson = Fare / FamilySize
```
Normalizes fare by family size to better represent per-person cost rather than
group ticket total cost.

---

## 7. Feature Scaling

### 7.1 Why Scaling Is Needed

ML algorithms such as Logistic Regression, SVM, KNN, and Neural Networks compute distances
or gradients that are sensitive to feature magnitude. Without scaling:
- `Fare` (range: 0–512) would dominate `Age` (range: 0.4–80)
- Gradient-based optimizers converge slowly

### 7.2 Standard Scaling (Z-Score Normalization)

**Formula:**
```
z = (x - mean) / std
```

Applied to: `Age`, `Fare`, `FarePerPerson`

**Result**: Each column has mean ≈ 0 and std ≈ 1 after scaling.

| Column | Before (range) | After (range) |
|--------|----------------|---------------|
| Age | 0.4 – 80.0 | −2.0 to +3.5 |
| Fare | 0 – 512.0 | −0.9 to +15.2 |
| FarePerPerson | 0 – 512.0 | −0.9 to +15.2 |

### 7.3 What Was NOT Scaled

- `Pclass`, `SibSp`, `Parch`, `FamilySize`, `IsAlone`: Already small integer ranges (0–8)
- `Sex`, `Embarked_*`: Binary columns (0/1); scaling binary features is not meaningful

---

## 8. Visualizations

All visualizations were generated using **Matplotlib** and **Seaborn** and saved to
`reports/figures/` at 150 DPI.

### 8.1 Missing Values Bar Chart
`figures/missing_values.png`

A horizontal bar chart displaying the percentage of missing values per column.
**Insight**: Cabin (78.6%) dominates; Age (20.9%) requires careful imputation.

### 8.2 Survival Count Plot
`figures/survival_count.png`

Side-by-side bar chart of survived (green) vs. not survived (red) passengers.
**Insight**: Dataset is imbalanced — ~62% did not survive.

### 8.3 Age Distribution (Histogram + KDE)
`figures/age_distribution.png`

Histogram overlaid with a Kernel Density Estimate (KDE) curve.
Vertical lines mark the mean (purple) and median (orange).
**Insight**: Slight right skew; most passengers were between 20–40 years old.

### 8.4 Fare Boxplot by Class
`figures/fare_boxplot.png`

Side-by-side boxplots comparing Fare distributions across Pclass 1, 2, 3.
**Insight**: Class 1 fares have extreme outliers (£500+); Class 3 fares cluster near £8.

### 8.5 Survival by Gender
`figures/survival_by_sex.png`

Grouped countplot: Gender vs. Survival.
**Insight**: Women survived at ~74% rate; men at only ~18%.

### 8.6 Survival by Passenger Class
`figures/survival_by_pclass.png`

Grouped countplot: Pclass vs. Survival.
**Insight**: Clear class hierarchy — Class 1 passengers had highest survival probability.

### 8.7 Correlation Heatmap
`figures/correlation_heatmap.png`

Lower-triangle Pearson correlation heatmap with color scale (red → green).
**Insight**: Sex and Pclass are most correlated with survival; Fare correlates with Pclass.

### 8.8 Outlier Detection Boxplots
`figures/outliers_boxplot.png`

2×2 grid of boxplots for Age, Fare, SibSp, Parch.
**Insight**: Fare has the most extreme outliers; SibSp and Parch have many "outliers"
that are actually valid (large families).

### 8.9 Embarkation Pie Chart
`figures/embarked_distribution.png`

Pie chart of embarkation port distribution.
**Insight**: 72.4% from Southampton; Cherbourg second at 18.8%.

### 8.10 Pairplot
`figures/pairplot.png`

Seaborn pairplot of Age, Fare, Pclass, SibSp colored by Survival.
**Insight**: Age vs. Fare shows some separation; Pclass vs. Fare shows strongest cluster separation.

---

## 9. Results & Metrics

### 9.1 Data Quality Improvement

| Metric | Raw Dataset | Cleaned Dataset | Change |
|--------|-------------|-----------------|--------|
| Rows | 893 | 891 | −2 (duplicates) |
| Columns | 12 | 12 | same count, different cols |
| Missing values | 900+ | **0** | ✅ Eliminated |
| Duplicate rows | 2 | **0** | ✅ Removed |
| Categorical columns | 3 (object) | 0 | ✅ All encoded |
| Engineered features | 0 | **3** | ✅ Added |
| Scaled features | 0 | **3** | ✅ Normalized |

### 9.2 Final Dataset Columns

| Column | Type | Range | Notes |
|--------|------|-------|-------|
| Survived | int | 0, 1 | Target variable |
| Pclass | int | 1–3 | Not scaled (small range) |
| Sex | int | 0, 1 | Label encoded |
| Age | float | ~−2 to +3.5 | Standard scaled |
| SibSp | int | 0–8 | Not scaled |
| Parch | int | 0–6 | Not scaled |
| Fare | float | ~−0.9 to +15 | Standard scaled |
| FamilySize | int | 1–11 | Engineered |
| IsAlone | int | 0, 1 | Engineered |
| FarePerPerson | float | ~−0.9 to +15 | Engineered + scaled |
| Embarked_Q | int | 0, 1 | One-hot encoded |
| Embarked_S | int | 0, 1 | One-hot encoded |

**Final shape**: 891 rows × 12 columns  
**Null values**: 0  
**File saved**: `data/processed/cleaned_dataset.csv`

---

## 10. Conclusion

This task successfully demonstrated a complete **EDA and Data Preprocessing pipeline**
for the Titanic dataset using Python.

**Key takeaways:**

1. **EDA is essential before preprocessing** — only by exploring distributions, correlations,
   and missingness patterns can we make informed decisions about how to transform data.

2. **Missing value strategy matters** — using median for skewed numeric columns (Age, Fare)
   is more robust than the mean. Dropping Cabin (78% missing) was the only sensible choice.

3. **Encoding choice depends on cardinality** — Label Encoding for binary (Sex), One-Hot
   Encoding for multi-class nominal (Embarked). Using Label Encoding for Embarked would
   incorrectly imply S < C < Q ordering.

4. **Feature engineering can add signal** — FamilySize and IsAlone capture family-related
   survival dynamics more directly than raw SibSp/Parch values.

5. **Scaling is critical for ML algorithms** — StandardScaler ensures no single feature
   dominates due to scale differences.

The final dataset is **clean, fully numeric, free of nulls, and ready for model training**
in any supervised classification algorithm (Logistic Regression, Random Forest, XGBoost, etc.).

---

## 11. Future Improvements

| Improvement | Description |
|-------------|-------------|
| **Title-based age imputation** | Extract titles (Mr., Mrs., Miss., Master.) from Name and impute Age using per-title medians — more accurate than global median |
| **Cabin deck feature** | Extract deck letter (A–G) from Cabin for the ~22% non-missing values; convert to ordinal feature |
| **Fare normalization** | Apply log-transform to Fare before scaling to reduce extreme skewness |
| **Advanced encoding** | Use Target Encoding (mean survival rate per category) for Embarked |
| **Outlier treatment** | Cap Fare outliers at the 99th percentile using Winsorization |
| **Automated EDA** | Use `ydata-profiling` (formerly pandas-profiling) for automated EDA reports |
| **Cross-validation baseline** | Train a simple Logistic Regression baseline on the cleaned data to validate preprocessing effectiveness |
| **Feature importance** | Use a Random Forest to rank features by importance, then iteratively remove low-importance ones |

---

## 12. References

1. Titanic Dataset — Kaggle Competition: https://www.kaggle.com/c/titanic
2. Pandas Documentation: https://pandas.pydata.org/docs/
3. Scikit-learn Preprocessing: https://scikit-learn.org/stable/modules/preprocessing.html
4. Seaborn Tutorial: https://seaborn.pydata.org/tutorial.html
5. Python PEP8 Style Guide: https://peps.python.org/pep-0008/
6. Tukey's Method for Outlier Detection: Tukey, J.W. (1977). *Exploratory Data Analysis*

---

*Report generated as part of ML Internship – Task 1*  
*B.Tech Computer Science (AI & ML Specialization)*
