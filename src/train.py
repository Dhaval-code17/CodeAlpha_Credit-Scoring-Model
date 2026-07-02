import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

NPY_X = DATA_DIR / "X_train_processed.npy"
NPY_Y = DATA_DIR / "y_train.npy"
TRAIN_CSV = DATA_DIR / "train_engineered.csv"

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def load_data():
    if NPY_X.exists() and NPY_Y.exists():
        print("Loading numpy arrays...")
        X_train = np.load(NPY_X)
        y_train = np.load(NPY_Y)
    else:
        print("Loading engineered CSV...")
        df = pd.read_csv(TRAIN_CSV)
        
        X_train = df.drop(columns=["credit_risk"])
        y_train = df["credit_risk"].values
        
        print("Applying ColumnTransformer to encode/scale features...")
        cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
        num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), num_cols),
                ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), cat_cols)
            ]
        )
        
        X_train = preprocessor.fit_transform(X_train)
        
        # Save the preprocessor and arrays for future use
        joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")
        np.save(NPY_X, X_train)
        np.save(NPY_Y, y_train)
        print(f"Saved preprocessor to models/ and arrays to data/")
        
    return X_train, y_train

def train_pipeline():
    X, y = load_data()
    print(f"Original shape: X={X.shape}, y={y.shape}")
    
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"Resampled shape: X={X_res.shape}, y={y_res.shape}")
    
    models = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000), 
            "logistic.pkl"
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=6, random_state=42), 
            "decision_tree.pkl"
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1), 
            "random_forest.pkl"
        ),
        "XGBoost": (
            XGBClassifier(device='cuda', n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42, eval_metric='auc'), 
            "xgboost.pkl"
        )
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    
    for name, (model, filename) in models.items():
        print(f"\nEvaluating {name}...")
        
        scores = cross_val_score(model, X_res, y_res, cv=cv, scoring='roc_auc', n_jobs=-1)
        mean_auc = scores.mean()
        print(f"{name} CV AUC: {mean_auc:.4f}")
        results[name] = mean_auc
        
        print(f"Training {name} on full resampled data...")
        model.fit(X_res, y_res)
        
        out_path = MODELS_DIR / filename
        joblib.dump(model, out_path)
        print(f"Saved {name} to {out_path}")
        
    print("\n" + "=" * 40)
    print("MODEL SUMMARY TABLE")
    print("=" * 40)
    print(f"{'Model Name':<25} | {'CV AUC':<10}")
    print("-" * 40)
    for name, auc in results.items():
        print(f"{name:<25} | {auc:.4f}")
    print("=" * 40)

if __name__ == '__main__':
    train_pipeline()
