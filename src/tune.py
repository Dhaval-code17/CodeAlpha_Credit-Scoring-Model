import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = DATA_DIR / "train_engineered.csv"
TEST_CSV = DATA_DIR / "test_engineered.csv"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"

def load_and_preprocess():
    print("Loading engineered CSVs...")
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    
    X_train_raw = train_df.drop(columns=["credit_risk"])
    y_train = train_df["credit_risk"].values
    
    X_test_raw = test_df.drop(columns=["credit_risk"])
    y_test = test_df["credit_risk"].values
    
    print("Applying preprocessor...")
    # Load existing preprocessor to ensure exact same encoding
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    
    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    return X_train_res, y_train_res, X_test, y_test

def tune_pipeline():
    X_train_res, y_train_res, X_test, y_test = load_and_preprocess()
    
    print(f"\nResampled Training Data: X={X_train_res.shape}, y={y_train_res.shape}")
    print(f"Test Data: X={X_test.shape}, y={y_test.shape}")
    
    # -----------------------------------------------------------------------
    # 1. Tune Random Forest
    # -----------------------------------------------------------------------
    print("\n" + "-" * 50)
    print("Tuning Random Forest...")
    rf_params = {
        'n_estimators': [200, 300, 500],
        'max_depth': [6, 8, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }
    rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
    rf_search = RandomizedSearchCV(
        rf_base, param_distributions=rf_params,
        n_iter=30, cv=5, scoring='roc_auc', n_jobs=-1, random_state=42, verbose=1
    )
    rf_search.fit(X_train_res, y_train_res)
    
    print(f"\nBest RF Params: {rf_search.best_params_}")
    print(f"Best RF CV AUC: {rf_search.best_score_:.4f}")
    
    # Retrain on full train resampled set
    rf_best = rf_search.best_estimator_
    rf_out_path = MODELS_DIR / "random_forest_tuned.pkl"
    joblib.dump(rf_best, rf_out_path)
    print(f"Saved tuned Random Forest to {rf_out_path}")
    
    # Evaluate
    y_pred_rf = rf_best.predict(X_test)
    y_prob_rf = rf_best.predict_proba(X_test)[:, 1]
    print(f"\nRF Test Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print(f"RF Test F1:       {f1_score(y_test, y_pred_rf):.4f}")
    print(f"RF Test ROC-AUC:  {roc_auc_score(y_test, y_prob_rf):.4f}")
    
    # -----------------------------------------------------------------------
    # 2. Tune XGBoost
    # -----------------------------------------------------------------------
    print("\n" + "-" * 50)
    print("Tuning XGBoost...")
    xgb_params = {
        'n_estimators': [300, 500, 700],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0]
    }
    xgb_base = XGBClassifier(device='cuda', eval_metric='auc', random_state=42)
    xgb_search = RandomizedSearchCV(
        xgb_base, param_distributions=xgb_params,
        n_iter=30, cv=5, scoring='roc_auc', random_state=42, verbose=1
    )
    xgb_search.fit(X_train_res, y_train_res)
    
    print(f"\nBest XGB Params: {xgb_search.best_params_}")
    print(f"Best XGB CV AUC: {xgb_search.best_score_:.4f}")
    
    # Retrain on full train resampled set
    xgb_best = xgb_search.best_estimator_
    xgb_out_path = MODELS_DIR / "xgboost_tuned.pkl"
    joblib.dump(xgb_best, xgb_out_path)
    print(f"Saved tuned XGBoost to {xgb_out_path}")
    
    # Evaluate
    y_pred_xgb = xgb_best.predict(X_test)
    y_prob_xgb = xgb_best.predict_proba(X_test)[:, 1]
    print(f"\nXGB Test Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
    print(f"XGB Test F1:       {f1_score(y_test, y_pred_xgb):.4f}")
    print(f"XGB Test ROC-AUC:  {roc_auc_score(y_test, y_prob_xgb):.4f}")

if __name__ == '__main__':
    tune_pipeline()
