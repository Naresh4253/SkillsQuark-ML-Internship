# 🚢 Task 1 – EDA & Data Preprocessing
### ML Internship Project | Titanic Dataset

---

## 📌 Project Overview

This project performs **Exploratory Data Analysis (EDA)** and **Data Preprocessing** on the
classic Titanic passenger dataset as part of a Machine Learning Internship (Task 1).

The goal is to transform raw, messy data into a clean, analysis-ready dataset that can be
fed directly into a classification model to predict passenger survival.

---

## 📂 Project Structure

```text
Task1_EDA_Preprocessing/
│
├── data/
│   ├── raw/
│   │   └── titanic.csv              ← Original dataset (DO NOT MODIFY)
│   └── processed/
│       ├── titanic_cleaned.csv      ← After cleaning (pre-encoding)
│       └── cleaned_dataset.csv      ← Final model-ready dataset
│
├── notebooks/
│   └── EDA_Preprocessing.ipynb     ← Main Jupyter Notebook (all steps)
│
├── src/
│   ├── data_cleaning.py            ← Cleaning pipeline
│   ├── preprocessing.py            ← Encoding + Scaling pipeline
│   └── visualization.py            ← All visualization functions
│
├── reports/
│   ├── Task1_Report.md             ← Internship report (Markdown)
│   └── figures/
│       ├── missing_values.png
│       ├── survival_count.png
│       ├── age_distribution.png
│       ├── fare_boxplot.png
│       ├── survival_by_sex.png
│       ├── survival_by_pclass.png
│       ├── correlation_heatmap.png
│       ├── outliers_boxplot.png
│       ├── embarked_distribution.png
│       └── pairplot.png
│
├── screenshots/
│   └── (add terminal/notebook screenshots here)
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset Description

| Property | Value |
|----------|-------|
| **Name** | Titanic Passenger Dataset |
| **Source** | [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic) |
| **Rows** | 893 (including 2 duplicates) |
| **Columns** | 12 |
| **Target** | `Survived` (0 = No, 1 = Yes) |
| **Task Type** | Binary Classification |

### Column Reference

| Column | Type | Description | Missing? |
|--------|------|-------------|----------|
| PassengerId | int | Unique row ID | No |
| Survived | int | **TARGET**: 0/1 | No |
| Pclass | int | Ticket class: 1=Upper, 2=Mid, 3=Lower | No |
| Name | object | Passenger name | No |
| Sex | object | Gender: male/female | No |
| Age | float | Age in years | ~20% |
| SibSp | int | Siblings + spouses aboard | No |
| Parch | int | Parents + children aboard | No |
| Ticket | object | Ticket number | No |
| Fare | float | Fare paid (£) | <1% |
| Cabin | object | Cabin number | **77%** |
| Embarked | object | Port: S / C / Q | <1% |

---

## 🛠 Tools & Libraries

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.10+ | Core language |
| Pandas | ≥1.5 | Data manipulation |
| NumPy | ≥1.23 | Numerical computation |
| Matplotlib | ≥3.5 | Base plotting |
| Seaborn | ≥0.12 | Statistical visualization |
| Scikit-learn | ≥1.1 | Preprocessing (Label/StandardScaler) |
| SciPy | ≥1.9 | KDE for distributions |
| Jupyter | ≥1.0 | Interactive notebook |

---

## 🔄 Workflow / Steps Performed

```
Raw Data (893 × 12)
        │
        ▼
1. Dataset Loading & Overview
        │
        ▼
2. EDA
   ├── Data types & dtypes
   ├── Summary statistics (describe)
   ├── Missing value analysis
   ├── Duplicate detection
   ├── Feature distributions (histograms, countplots)
   ├── Outlier detection (IQR boxplots)
   └── Correlation analysis (heatmap)
        │
        ▼
3. Data Cleaning
   ├── Remove 2 duplicate rows
   ├── Age      → Median fill (28.0)
   ├── Fare     → Median fill (14.45)
   ├── Embarked → Mode fill (S)
   ├── Cabin    → Drop column (>70% null)
   └── PassengerId, Name, Ticket → Drop (irrelevant)
        │
        ▼
4. Encoding
   ├── Sex      → Label Encoding  (male=1, female=0)
   └── Embarked → One-Hot Encoding (Embarked_C, Embarked_Q)
        │
        ▼
5. Feature Engineering
   ├── FamilySize    = SibSp + Parch + 1
   ├── IsAlone       = (FamilySize == 1)
   └── FarePerPerson = Fare / FamilySize
        │
        ▼
6. Feature Scaling
   └── StandardScaler → Age, Fare, FarePerPerson
        │
        ▼
7. Feature Selection
   └── 12 final features selected
        │
        ▼
Cleaned Dataset (891 × 12)
data/processed/cleaned_dataset.csv
```

---

## 📈 Key EDA Findings

| Finding | Detail |
|---------|--------|
| Overall survival rate | ~38.2% survived |
| Women survival rate | ~74% survived |
| Men survival rate | ~18% survived |
| Class 1 survival | ~62% survived |
| Class 3 survival | ~24% survived |
| Median age | ~29.9 years |
| Age range | 0.4 – 80 years |
| Most common port | Southampton (72.4%) |
| Fare outliers | Extreme values in Class 1 |

---

## ✅ Results

| Metric | Before | After |
|--------|--------|-------|
| Rows | 893 | 891 |
| Columns | 12 | 12 |
| Missing values | 900+ | **0** |
| Duplicates | 2 | **0** |
| Categorical columns | 3 | **0** (all encoded) |
| New features added | — | **3** |
| Numeric features scaled | — | **3** |

---

## 🚀 How to Run the Project

### 1. Clone / Download
```bash
git clone <your-repo-url>
cd Task1_EDA_Preprocessing
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Option A – Run via Jupyter Notebook (Recommended)
```bash
jupyter notebook notebooks/EDA_Preprocessing.ipynb
```
Run all cells top-to-bottom (Kernel → Restart & Run All).

### 4. Option B – Run scripts directly
```bash
# Step 1: Clean the data
python src/data_cleaning.py

# Step 2: Encode, engineer & scale
python src/preprocessing.py

# Step 3: Generate all visualizations
python src/visualization.py
```

### 5. Verify outputs
```bash
ls data/processed/          # cleaned_dataset.csv
ls reports/figures/         # 10 PNG charts
```

---

## 📝 Notes

- The `data/raw/titanic.csv` file should **never be modified**.
- All outputs go to `data/processed/` and `reports/figures/`.
- The notebook is self-contained — it reproduces every result from scratch.
- Code follows **PEP8** style conventions throughout.

---

## 👤 Author

ML Internship – Task 1  
B.Tech Computer Science (AI & ML)
