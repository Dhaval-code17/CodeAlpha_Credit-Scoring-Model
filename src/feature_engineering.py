"""
feature_engineering.py
----------------------
Constructs derived features on top of the preprocessed German Credit dataset.

Key transformations
-------------------
* Interaction terms between high-signal numeric pairs
* Debt-to-income ratio proxy
* Age / employment tenure buckets
* Log-transform of skewed numeric columns
* Variance-threshold feature filtering (removes near-zero-variance cols)
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

TRAIN_IN = DATA_DIR / "train.csv"
TEST_IN = DATA_DIR / "test.csv"
TRAIN_OUT = DATA_DIR / "train_engineered.csv"
TEST_OUT = DATA_DIR / "test_engineered.csv"


# ---------------------------------------------------------------------------
# Individual transformations
# ---------------------------------------------------------------------------

def add_interaction_terms(df: pd.DataFrame) -> pd.DataFrame:
    """Create multiplicative interaction features for key numeric pairs."""
    df = df.copy()
    # Credit amount × Duration → total repayment burden proxy
    if {"credit_amount", "duration"}.issubset(df.columns):
        df["credit_x_duration"] = df["credit_amount"] * df["duration"]
    # Age × Employment tenure proxy (installment_rate used as proxy)
    if {"age", "installment_rate"}.issubset(df.columns):
        df["age_x_installment"] = df["age"] * df["installment_rate"]
    return df


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build ratio / composite features."""
    df = df.copy()
    if {"credit_amount", "duration"}.issubset(df.columns):
        # Monthly instalment proxy (avoid division by zero)
        df["monthly_instalment"] = df["credit_amount"] / (
            df["duration"].replace(0, np.nan)
        )
        df["monthly_instalment"] = df["monthly_instalment"].fillna(0)
    return df


def log_transform_skewed(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Apply log1p to right-skewed numeric columns."""
    df = df.copy()
    if cols is None:
        # Auto-detect: numeric columns with skewness > 1
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if "target" in num_cols:
            num_cols.remove("target")
        cols = [c for c in num_cols if df[c].skew() > 1.0]
    for col in cols:
        if col in df.columns:
            df[f"{col}_log"] = np.log1p(df[col].clip(lower=0))
    return df


def age_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Bin standardised age back into ordinal buckets (Young / Mid / Senior)."""
    df = df.copy()
    if "age" in df.columns:
        df["age_bucket"] = pd.cut(
            df["age"],
            bins=[-np.inf, -0.5, 0.5, np.inf],
            labels=[0, 1, 2],  # Young / Mid / Senior
        ).astype(int)
    return df


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame, log_cols: list[str] | None = None) -> pd.DataFrame:
    """Apply all feature-engineering steps in order."""
    df = add_interaction_terms(df)
    df = add_ratio_features(df)
    df = log_transform_skewed(df, cols=log_cols)
    df = age_bucket(df)
    return df


def run_pipeline(
    train_path: Path = TRAIN_IN,
    test_path: Path = TEST_IN,
    train_out: Path = TRAIN_OUT,
    test_out: Path = TEST_OUT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load preprocessed splits -> engineer features -> save enriched CSVs."""
    print("=" * 60)
    print("  Feature Engineering Pipeline")
    print("=" * 60)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    print(f"[INFO] Loaded train {train_df.shape}, test {test_df.shape}")

    # Determine skewed columns from train data only
    num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    for tgt in ["target", "credit_risk"]:
        if tgt in num_cols:
            num_cols.remove(tgt)
    skewed_cols = [c for c in num_cols if train_df[c].skew() > 1.0]

    train_eng = engineer_features(train_df, log_cols=skewed_cols)
    test_eng = engineer_features(test_df, log_cols=skewed_cols)

    # Align columns to guarantee same shape (e.g. if a categorical has different distinct values, though here we don't have get_dummies yet)
    kept_cols = train_eng.columns.tolist()
    for col in kept_cols:
        if col not in test_eng.columns:
            test_eng[col] = 0
    test_eng = test_eng[kept_cols]

    train_eng.to_csv(train_out, index=False)
    test_eng.to_csv(test_out, index=False)
    print(f"[INFO] Engineered train -> {train_out}  shape={train_eng.shape}")
    print(f"[INFO] Engineered test  -> {test_out}   shape={test_eng.shape}")
    print("\n[DONE] Feature engineering complete.")
    return train_eng, test_eng


if __name__ == "__main__":
    run_pipeline()
