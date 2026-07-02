import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Import feature engineering logic to apply the same transformations to live data
from feature_engineering import engineer_features

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

# Map the input dictionary keys to the raw column names expected by the pipeline
KEY_MAP = {
    "status": "checking_account",
    "duration": "duration",
    "credit_history": "credit_history",
    "purpose": "purpose",
    "amount": "credit_amount",
    "savings": "savings_account",
    "employment": "employment",
    "installment_rate": "installment_rate",
    "personal_status": "personal_status",
    "debtors": "other_debtors",
    "residence": "residence_since",
    "property": "property",
    "age": "age",
    "other_installments": "other_installments",
    "housing": "housing",
    "existing_credits": "existing_credits",
    "job": "job",
    "dependents": "liable_people",
    "telephone": "telephone",
    "foreign_worker": "foreign_worker"
}

# The specific skewed columns that were log-transformed during training
LOG_COLS = ["duration", "credit_amount", "age", "existing_credits", "liable_people"]

# The exact column order expected by the preprocessor
EXPECTED_COLS = [
    "checking_account", "duration", "credit_history", "purpose", "credit_amount",
    "savings_account", "employment", "installment_rate", "personal_status",
    "other_debtors", "residence_since", "property", "age", "other_installments",
    "housing", "existing_credits", "job", "liable_people", "telephone",
    "foreign_worker", "credit_x_duration", "age_x_installment", "monthly_instalment",
    "duration_log", "credit_amount_log", "age_log", "existing_credits_log",
    "liable_people_log", "age_bucket"
]

# Load models globally so they are only loaded once when running a server/app
try:
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    model = joblib.load(MODELS_DIR / "random_forest.pkl")
except Exception as e:
    print(f"Failed to load model or preprocessor: {e}")
    preprocessor = None
    model = None

def predict_single(applicant: dict) -> dict:
    """Predict credit risk for a single applicant."""
    if preprocessor is None or model is None:
        raise RuntimeError("Models are not loaded.")

    # 1. Rename keys to match the original dataset
    mapped_data = {KEY_MAP[k]: [v] for k, v in applicant.items()}
    df = pd.DataFrame(mapped_data)
    
    # 2. Apply feature engineering to create interaction terms, logs, etc.
    df_eng = engineer_features(df, log_cols=LOG_COLS)
    
    # Reorder columns to match the exact training set order
    df_eng = df_eng[EXPECTED_COLS]
    
    # 3. Transform via the saved ColumnTransformer
    X_processed = preprocessor.transform(df_eng)
    
    # 4. Predict probabilities
    prob = model.predict_proba(X_processed)[0]
    
    # Class 1 = Good Credit (Safe), Class 0 = Bad Credit (Riskier)
    class_0_idx = np.where(model.classes_ == 0)[0][0]
    class_1_idx = np.where(model.classes_ == 1)[0][0]
    
    prob_bad = prob[class_0_idx]
    prob_good = prob[class_1_idx]
    
    # 5. Format results
    decision = "APPROVED" if prob_good > 0.5 else "REJECTED"
    confidence = max(prob_good, prob_bad) * 100.0
    risk_score = prob_bad * 100.0
    
    return {
        "decision": decision,
        "confidence": round(confidence, 2),
        "risk_score": round(risk_score, 2)
    }

if __name__ == '__main__':
    # Demo Block
    applicant1 = {
        "status": "A11", "duration": 12, "credit_history": "A34", "purpose": "A43",
        "amount": 3000, "savings": "A61", "employment": "A73", "installment_rate": 2,
        "personal_status": "A93", "debtors": "A101", "residence": 3, "property": "A121",
        "age": 35, "other_installments": "A143", "housing": "A152", "existing_credits": 1,
        "job": "A173", "dependents": 1, "telephone": "A192", "foreign_worker": "A201"
    }

    applicant2 = {
        "status": "A14", "duration": 48, "credit_history": "A30", "purpose": "A410",
        "amount": 15000, "savings": "A65", "employment": "A71", "installment_rate": 4,
        "personal_status": "A91", "debtors": "A101", "residence": 1, "property": "A124",
        "age": 22, "other_installments": "A141", "housing": "A151", "existing_credits": 3,
        "job": "A174", "dependents": 2, "telephone": "A191", "foreign_worker": "A201"
    }

    print("--- Applicant 1 (Likely Good) ---")
    res1 = predict_single(applicant1)
    print(f"Decision:   {res1['decision']}")
    print(f"Confidence: {res1['confidence']}%")
    print(f"Risk Score: {res1['risk_score']} / 100")

    print("\n--- Applicant 2 (Likely Bad) ---")
    res2 = predict_single(applicant2)
    print(f"Decision:   {res2['decision']}")
    print(f"Confidence: {res2['confidence']}%")
    print(f"Risk Score: {res2['risk_score']} / 100")
