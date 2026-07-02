# 💳 Credit Scoring Model

> An end-to-end Machine Learning pipeline to predict loan applicant creditworthiness — featuring explainable AI with SHAP, GPU-accelerated training, and an interactive Streamlit dashboard.

---

## 📌 Problem Statement

Financial institutions lose billions annually from loan defaults. Traditional rule-based systems are slow, biased, and inaccurate. This project builds an intelligent credit risk classifier that:

- Predicts whether an applicant is a **Good** or **Bad** credit risk
- Explains **why** a decision was made using SHAP values
- Provides a **live prediction dashboard** for loan officers

---

## 📊 Dataset

**UCI German Credit Dataset**
- 1,000 applicants | 20 features | Binary target (Good/Bad)
- Features include: credit history, loan purpose, savings, employment duration, age, housing status
- Class imbalance handled using **SMOTE** (70% Good / 30% Bad)

---

## 🏗️ Project Structure

```text
credit-scoring-model/
├── app.py                        # Streamlit dashboard (live predictions + SHAP)
├── requirements.txt              # All dependencies
├── data/
│   ├── train.csv                 # Raw train split
│   ├── test.csv                  # Raw test split
│   ├── train_engineered.csv      # Feature-engineered train set
│   └── test_engineered.csv       # Feature-engineered test set
├── models/
│   ├── random_forest.pkl         # Baseline Random Forest
│   ├── random_forest_tuned.pkl   # Tuned Random Forest (best model)
│   ├── xgboost.pkl               # Baseline XGBoost (GPU)
│   ├── xgboost_tuned.pkl         # Tuned XGBoost (GPU)
│   ├── logistic.pkl              # Logistic Regression baseline
│   ├── decision_tree.pkl         # Decision Tree baseline
│   └── preprocessor.pkl          # Fitted ColumnTransformer
├── reports/
│   ├── roc_curves.png            # ROC curves for all models
│   ├── confusion_matrices.png    # Confusion matrices grid
│   └── feature_importance.png    # Random Forest feature importances
├── notebooks/
│   └── exploration.ipynb         # EDA and prototyping
└── src/
    ├── data_preprocessing.py     # Download, clean, train/test split
    ├── feature_engineering.py    # Encoding, scaling, feature creation
    ├── train.py                  # Train all 4 models + SMOTE + CV
    ├── tune.py                   # RandomizedSearchCV hyperparameter tuning
    ├── evaluate.py               # Metrics, ROC curves, confusion matrices
    └── predict.py                # Single applicant prediction script
```

---

## 🤖 Models & Results

All models trained with **5-fold Stratified Cross Validation**. SMOTE applied to training data only.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|:------|:--------:|:---------:|:------:|:--------:|:-------:|
| Logistic Regression | 0.715 | 0.849 | 0.721 | 0.780 | 0.762 |
| Decision Tree | 0.690 | 0.831 | 0.700 | 0.760 | 0.705 |
| XGBoost (GPU) | 0.745 | 0.791 | 0.840 | 0.822 | 0.775 |
| **Random Forest ⭐** | **0.760** | **0.811** | **0.857** | **0.833** | **0.798** |

**Winner: Random Forest** — highest F1 and ROC-AUC. Recall of 85.7% means it catches 6 out of 7 bad borrowers.

---

## ✨ Key Features

- **SHAP Explainability** — every prediction shows exactly which factors helped or hurt the applicant
- **GPU Training** — XGBoost trained on CUDA for faster hyperparameter search
- **SMOTE** — synthetic oversampling to handle class imbalance
- **Hyperparameter Tuning** — RandomizedSearchCV with 30 iterations per model
- **Human-friendly Dashboard** — plain English inputs with ₹ amounts, no raw codes

---

## 🚀 How to Run

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/credit-scoring-model.git
cd credit-scoring-model
pip install -r requirements.txt
```

### 2. Run the ML Pipeline
```bash
# Step 1 — Download and split data
python src/data_preprocessing.py

# Step 2 — Feature engineering
python src/feature_engineering.py

# Step 3 — Train all models
python src/train.py

# Step 4 — Evaluate on test set
python src/evaluate.py

# Step 5 (optional) — Hyperparameter tuning
python src/tune.py
```

### 3. Launch Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### 4. Single Prediction via Script
```bash
python src/predict.py
```

---

## 🖥️ Dashboard Preview

**Tab 1 — Model Performance:** Metrics table, ROC curves, confusion matrices, feature importance

**Tab 2 — Live Prediction:** Enter applicant details → instant APPROVED ✅ / REJECTED ❌ with SHAP explanation showing exactly why

**Tab 3 — About:** Dataset info, class distribution, tech stack

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.x |
| ML Models | scikit-learn, XGBoost (CUDA GPU) |
| Explainability | SHAP |
| Imbalanced Data | imbalanced-learn (SMOTE) |
| Dashboard | Streamlit, Plotly |
| Data | Pandas, NumPy |

---

## 📈 Future Improvements

- Add PyTorch neural network model
- Deploy on Streamlit Cloud for public access
- Integrate real-time data via banking API
- Add PDF report generation per applicant
