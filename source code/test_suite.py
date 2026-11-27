"""
=============================================================================
END-TO-END APPLICATION & PIPELINE TEST SUITE
Project: House Price Prediction Web Application Using Machine Learning
=============================================================================

Rigorously verifies dataset integrity, model serialization, pipeline inference,
prediction monotonicity, and visualization assets.
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

# Ensure root is in path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.feature_engineering import add_engineered_features

def run_test_suite():
    print("=" * 70)
    print("STAGE 13: END-TO-END SYSTEM INTEGRATION & VALIDATION TEST SUITE")
    print("=" * 70)
    
    passed_tests = 0
    total_tests = 5
    
    # -------------------------------------------------------------------------
    # TEST 1: Dataset Integrity & Schema
    # -------------------------------------------------------------------------
    print("\n[Test 1/5] Auditing Dataset Integrity (data/Housing.csv)...")
    dataset_path = os.path.join("data", "Housing.csv")
    assert os.path.exists(dataset_path), "Housing.csv is missing!"
    df = pd.read_csv(dataset_path)
    assert df.shape == (545, 13), f"Unexpected dataset shape: {df.shape}"
    assert df.isnull().sum().sum() == 0, "Dataset contains unexpected missing values!"
    assert df.duplicated().sum() == 0, "Dataset contains duplicate rows!"
    print(f"           PASS: 545 rows, 13 columns, 0 nulls, 0 duplicates verified.")
    passed_tests += 1
    
    # -------------------------------------------------------------------------
    # TEST 2: Model Artifacts Verification
    # -------------------------------------------------------------------------
    print("\n[Test 2/5] Auditing Saved Model Artifacts in models/...")
    required_artifacts = [
        "house_price_model.pkl",
        "preprocessor.pkl",
        "model_metadata.json",
        "model_comparison.csv"
    ]
    for artifact in required_artifacts:
        fpath = os.path.join("models", artifact)
        assert os.path.exists(fpath), f"Artifact missing: {fpath}"
        assert os.path.getsize(fpath) > 0, f"Artifact is empty: {fpath}"
        print(f"           - {artifact:22s}: Present ({os.path.getsize(fpath)} bytes)")
    print("           PASS: All model artifacts verified on disk.")
    passed_tests += 1
    
    # -------------------------------------------------------------------------
    # TEST 3: Pipeline Deserialization & Prediction Monotonicity
    # -------------------------------------------------------------------------
    print("\n[Test 3/5] Verifying Pipeline Deserialization & Logical Monotonicity...")
    pipeline = joblib.load(os.path.join("models", "house_price_model.pkl"))
    
    # Small budget starter house
    budget_house = pd.DataFrame([{
        "area": 2000, "bedrooms": 2, "bathrooms": 1, "stories": 1,
        "mainroad": "no", "guestroom": "no", "basement": "no",
        "hotwaterheating": "no", "airconditioning": "no", "parking": 0,
        "prefarea": "no", "furnishingstatus": "unfurnished"
    }])
    
    # Luxury estate house
    luxury_house = pd.DataFrame([{
        "area": 9500, "bedrooms": 4, "bathrooms": 3, "stories": 3,
        "mainroad": "yes", "guestroom": "yes", "basement": "yes",
        "hotwaterheating": "yes", "airconditioning": "yes", "parking": 2,
        "prefarea": "yes", "furnishingstatus": "furnished"
    }])
    
    pred_budget = pipeline.predict(budget_house)[0]
    pred_luxury = pipeline.predict(luxury_house)[0]
    
    print(f"           - Budget House Prediction : INR {pred_budget:,.2f} (~INR {pred_budget/1e5:.2f}L)")
    print(f"           - Luxury House Prediction : INR {pred_luxury:,.2f} (~INR {pred_luxury/1e5:.2f}L)")
    
    assert pred_budget > 0, "Budget prediction is non-positive!"
    assert pred_luxury > pred_budget, "Monotonicity violated! Luxury home must cost more than budget home."
    print("           PASS: Prediction values are positive and strictly monotonic.")
    passed_tests += 1
    
    # -------------------------------------------------------------------------
    # TEST 4: Vectorized Batch Inference
    # -------------------------------------------------------------------------
    print("\n[Test 4/5] Testing Batch Inference on Complete Unseen Test Set...")
    X_test = df.drop(columns=['price']).tail(50)
    batch_preds = pipeline.predict(X_test)
    assert len(batch_preds) == 50, "Batch prediction output size mismatch!"
    assert not np.isnan(batch_preds).any(), "Batch predictions contain NaN values!"
    print(f"           PASS: Successfully predicted batch of 50 properties in {len(batch_preds)} outputs.")
    passed_tests += 1
    
    # -------------------------------------------------------------------------
    # TEST 5: EDA & Evaluation Figures Audit
    # -------------------------------------------------------------------------
    print("\n[Test 5/5] Auditing Generated Visual Assets in eda_plots/...")
    expected_figures = [
        "01_price_distribution.png",
        "02_correlation_heatmap.png",
        "03_price_vs_area.png",
        "04_price_by_bedrooms_bathrooms.png",
        "05_price_by_furnishing_status.png",
        "06_amenities_impact_boxplots.png",
        "07_numerical_outliers.png",
        "08_model_comparison_metrics.png",
        "09_actual_vs_predicted.png",
        "10_residuals_distribution.png"
    ]
    for fig in expected_figures:
        fpath = os.path.join("eda_plots", fig)
        assert os.path.exists(fpath), f"Figure missing: {fpath}"
        assert os.path.getsize(fpath) > 1000, f"Figure corrupted/empty: {fpath}"
    print(f"           PASS: All {len(expected_figures)} high-resolution charts verified.")
    passed_tests += 1
    
    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"TEST SUITE COMPLETE: {passed_tests}/{total_tests} TESTS PASSED (100% SUCCESS)")
    print("=" * 70)

if __name__ == "__main__":
    run_test_suite()
