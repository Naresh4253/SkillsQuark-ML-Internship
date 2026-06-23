# 🤖 SkillsQuark Machine Learning Internship
### Naresh4253 | B.Tech Computer Science (AI & ML) | Titanic Dataset

---

## 📋 Internship Overview

This repository contains all completed tasks for the **SkillsQuark Machine Learning Internship**.
Each task builds on the previous one, forming a complete ML workflow from raw data to optimized models.

---

## ✅ Tasks Completed

| Task | Title | Difficulty | Status | Key Result |
|------|-------|-----------|--------|-----------|
| **Task 1** | EDA & Data Preprocessing | 🟢 Easy | ✅ Done | Clean dataset, 10 visualizations |
| **Task 2** | Building Supervised Models | 🟡 Medium | ✅ Done | SVM best model (F1=0.7442) |
| **Task 3** | Model Optimization | 🟡 Medium | ✅ Done | Tuned SVM (F1=0.7692, +2.5%) |

---

## 📂 Repository Structure

```
SkillsQuark-ML-Internship/
│
├── Task1_EDA_Preprocessing/
│   ├── data/raw/titanic.csv
│   ├── data/processed/cleaned_dataset.csv
│   ├── notebooks/EDA_Preprocessing.ipynb
│   ├── src/{data_cleaning, preprocessing, visualization}.py
│   ├── reports/figures/          ← 10 charts
│   └── README.md
│
├── Task2_Supervised_Models/
│   ├── data/cleaned_dataset.csv
│   ├── notebooks/Supervised_Models.ipynb
│   ├── src/{model_training, model_evaluation, visualization}.py
│   ├── reports/figures/          ← 10 charts
│   └── README.md
│
├── Task3_Model_Optimization/
│   ├── data/cleaned_dataset.csv
│   ├── notebooks/Model_Optimization.ipynb
│   ├── src/{hyperparameter_tuning, regularization, visualization}.py
│   ├── reports/figures/          ← 10 charts
│   └── README.md
│
└── README.md  ← (this file)
```

---

## 🗃️ Dataset

**Titanic Passenger Dataset** (Real data, 891 rows)
- Source: [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- Task: Binary Classification — predict passenger survival (0/1)

---

## 🛠️ Tech Stack

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.10+ | Core language |
| Pandas | ≥1.5 | Data manipulation |
| NumPy | ≥1.23 | Numerical computation |
| Scikit-learn | ≥1.1 | ML models & preprocessing |
| Matplotlib / Seaborn | ≥3.5 / ≥0.12 | Visualizations |
| SciPy | ≥1.9 | Stats & distributions |
| Jupyter | ≥1.0 | Interactive notebooks |

---

## 📊 Results Summary

### Task 1 – EDA & Preprocessing
- Removed 2 duplicate rows, imputed Age/Fare/Embarked, dropped Cabin (78% missing)
- Engineered 3 new features: FamilySize, IsAlone, FarePerPerson
- Applied StandardScaler to continuous features
- Generated 10 professional visualizations

### Task 2 – Supervised Learning Models

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | 80.45% | 0.7287 | 0.851 |
| Decision Tree | 77.65% | 0.6774 | 0.805 |
| Random Forest | 81.01% | 0.7344 | 0.836 |
| **SVM (Winner)** | **81.56%** | **0.7442** | 0.825 |
| KNN | 77.09% | 0.6822 | 0.825 |
| Naive Bayes | 77.09% | 0.6720 | 0.810 |

### Task 3 – Model Optimization

| Model | F1 Before | F1 After | Improvement |
|-------|-----------|----------|-------------|
| **SVM** | 0.7442 | **0.7692** | **+0.0250** ▲ |
| Random Forest | 0.7244 | 0.7344 | +0.0100 ▲ |
| KNN | 0.6822 | 0.6917 | +0.0095 ▲ |

Best tuned params (SVM): `C=12.13, gamma=0.0303, kernel=rbf`

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/Naresh4253/SkillsQuark-ML-Internship.git
cd SkillsQuark-ML-Internship

# Install dependencies (any task folder)
pip install -r Task1_EDA_Preprocessing/requirements.txt

# Run notebooks
jupyter notebook Task1_EDA_Preprocessing/notebooks/EDA_Preprocessing.ipynb
jupyter notebook Task2_Supervised_Models/notebooks/Supervised_Models.ipynb
jupyter notebook Task3_Model_Optimization/notebooks/Model_Optimization.ipynb
```

---

## 📌 Submission Info

- **Internship Provider**: [SkillsQuark](https://skillsquark.com)
- **Intern**: Desanagari Naresh (Naresh4253)
- **College**: Lakireddy Bali Reddy College of Engineering
- **Program**: B.Tech Computer Science – AI & ML Specialization

---

*⭐ If you found this helpful, consider starring the repository!*
