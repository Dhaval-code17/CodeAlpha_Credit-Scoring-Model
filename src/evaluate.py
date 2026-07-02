import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TEST_CSV = DATA_DIR / "test_engineered.csv"

def evaluate_pipeline():
    print("Loading test data...")
    df_test = pd.read_csv(TEST_CSV)
    
    X_test_raw = df_test.drop(columns=["credit_risk"])
    y_test = df_test["credit_risk"].values
    
    print("Loading preprocessor and encoding test data...")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    X_test = preprocessor.transform(X_test_raw)
    
    models = {
        "Logistic Regression": "logistic.pkl",
        "Decision Tree": "decision_tree.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl"
    }
    
    results = []
    roc_data = {}
    cm_data = {}
    rf_model = None
    
    for name, filename in models.items():
        print(f"\nEvaluating {name}...")
        model = joblib.load(MODELS_DIR / filename)
        
        # Predictions
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = y_pred # fallback if predict_proba not available
            
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {auc:.4f}")
        print("Confusion Matrix:")
        print(cm)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
            "ROC-AUC": auc
        })
        
        # For ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        
        # For CM plot
        cm_data[name] = cm
        
        # Feature Importance (Random Forest only)
        if name == "Random Forest":
            rf_model = model

    print("\nGenerating and saving plots...")
    
    # Plot 1: ROC Curves
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label="Random (AUC = 0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(REPORTS_DIR / "roc_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Confusion Matrices (2x2 Grid)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()
    for i, (name, cm) in enumerate(cm_data.items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[i])
        axes[i].set_title(f"{name}")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Feature Importances (Top 20 from Random Forest)
    if rf_model is not None:
        try:
            # sklearn 1.0+ supports get_feature_names_out on ColumnTransformer
            feature_names = preprocessor.get_feature_names_out()
        except Exception:
            feature_names = [f"Feature {i}" for i in range(X_test.shape[1])]
            
        importances = rf_model.feature_importances_
        
        # Sort and get top 20
        indices = np.argsort(importances)[::-1][:20]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        plt.figure(figsize=(10, 6))
        # Reverse to show largest at the top of the horizontal bar chart
        plt.barh(top_features[::-1], top_importances[::-1], color='skyblue')
        plt.xlabel("Importance")
        plt.title("Top 20 Feature Importances (Random Forest)")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    print("Saved plots to reports/ directory: roc_curves.png, confusion_matrices.png, feature_importance.png")
    
    # Print clean summary table
    print("\n" + "=" * 80)
    print("FINAL MODEL EVALUATION SUMMARY")
    print("=" * 80)
    print(f"{'Model':<20} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1':<10} | {'ROC-AUC':<10}")
    print("-" * 80)
    for res in results:
        print(f"{res['Model']:<20} | {res['Accuracy']:<10.4f} | {res['Precision']:<10.4f} | {res['Recall']:<10.4f} | {res['F1']:<10.4f} | {res['ROC-AUC']:<10.4f}")
    print("=" * 80)

if __name__ == '__main__':
    evaluate_pipeline()
