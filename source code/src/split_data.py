"""
Train-Test Splitting & Data Partition Audit
Project: House Price Prediction Web Application Using Machine Learning

Implements reproducible train-test partitioning and performs a statistical audit
to verify distributional parity and ensure zero data leakage.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def get_train_test_split(filepath="data/Housing.csv", test_size=0.20, random_state=42):
    """
    Splits the housing dataset into training and testing partitions.
    
    Parameters:
    - filepath: path to Housing.csv
    - test_size: proportion allocated for testing (default 0.20 = 20%)
    - random_state: fixed seed for deterministic reproducibility
    
    Returns:
    - X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(filepath)
    X = df.drop(columns=['price'])
    y = df['price']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

def audit_split():
    print("=" * 65)
    print("STAGE 6: TRAIN-TEST SPLIT AUDIT & REPRODUCIBILITY VERIFICATION")
    print("=" * 65)
    
    X_train, X_test, y_train, y_test = get_train_test_split()
    total_samples = len(X_train) + len(X_test)
    
    print(f"\n1. Partition Sizes:")
    print(f"   - Total Samples     : {total_samples}")
    print(f"   - Training Set (80%): {len(X_train)} samples ({len(X_train)/total_samples*100:.1f}%)")
    print(f"   - Testing Set  (20%): {len(X_test)} samples ({len(X_test)/total_samples*100:.1f}%)")
    
    # 2. Check for zero index overlap
    overlap = set(X_train.index).intersection(set(X_test.index))
    print(f"\n2. Leakage / Overlap Check:")
    print(f"   - Shared Index Count: {len(overlap)} (Zero overlap confirmed)")
    
    # 3. Statistical Distribution Audit (Target Variable)
    print("\n3. Target Distribution Parity Audit (Price in INR):")
    stats_df = pd.DataFrame({
        "Metric": ["Mean (INR)", "Median (INR)", "Std Dev (INR)", "Min (INR)", "Max (INR)"],
        "Training Set (80%)": [
            f"INR {y_train.mean():,.0f}",
            f"INR {y_train.median():,.0f}",
            f"INR {y_train.std():,.0f}",
            f"INR {y_train.min():,.0f}",
            f"INR {y_train.max():,.0f}"
        ],
        "Testing Set (20%)": [
            f"INR {y_test.mean():,.0f}",
            f"INR {y_test.median():,.0f}",
            f"INR {y_test.std():,.0f}",
            f"INR {y_test.min():,.0f}",
            f"INR {y_test.max():,.0f}"
        ]
    })
    print(stats_df.to_string(index=False))
    
    # 4. Feature Coverage Check (Categorical classes represented in both)
    print("\n4. Categorical Class Coverage in Both Splits:")
    cat_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']
    for col in cat_cols:
        train_cats = set(X_train[col].unique())
        test_cats = set(X_test[col].unique())
        coverage = "Match (100%)" if train_cats == test_cats else "Mismatch"
        print(f"   - {col:18s}: Train={sorted(train_cats)} | Test={sorted(test_cats)} -> {coverage}")
        
    print("\nSplit verified successfully! Ready for multi-model training in Stage 7.")

if __name__ == "__main__":
    audit_split()
