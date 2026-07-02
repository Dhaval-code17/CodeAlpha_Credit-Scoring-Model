import os
import urllib.request
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# URLs and Paths
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_FILE = DATA_DIR / "german.data"
TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"

# Column names (20 features + 1 target)
COLUMN_NAMES = [
    "checking_account", "duration", "credit_history", "purpose", "credit_amount",
    "savings_account", "employment", "installment_rate", "personal_status",
    "other_debtors", "residence_since", "property", "age", "other_installments",
    "housing", "existing_credits", "job", "liable_people", "telephone",
    "foreign_worker", "credit_risk"
]

def download_data():
    if not RAW_FILE.exists():
        print(f"Downloading data from {DATA_URL}...")
        urllib.request.urlretrieve(DATA_URL, RAW_FILE)
        print("Download complete.")
    else:
        print("Data already downloaded.")

def process_and_split():
    print("Loading raw data...")
    # Read space-separated data
    df = pd.read_csv(RAW_FILE, sep=" ", header=None, names=COLUMN_NAMES)
    
    # Recode target: 1 = Good, 2 = Bad -> 1 = Good, 0 = Bad
    df["credit_risk"] = df["credit_risk"].map({1: 1, 2: 0})
    
    # Split
    X = df.drop(columns=["credit_risk"])
    y = df["credit_risk"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    # Save to CSV
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)
    
    # Print shapes and class distributions
    print("-" * 40)
    print(f"Train set shape: {train_df.shape}")
    print("Train class distribution:")
    print(train_df['credit_risk'].value_counts())
    print("-" * 40)
    print(f"Test set shape: {test_df.shape}")
    print("Test class distribution:")
    print(test_df['credit_risk'].value_counts())
    print("-" * 40)
    print("Train and test sets saved to data/ directory.")

if __name__ == "__main__":
    download_data()
    process_and_split()
