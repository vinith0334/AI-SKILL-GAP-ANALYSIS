"""
=============================================================================
BACKEND TRAINING & SERIALIZATION PIPELINE
Project: House Price Prediction Web Application Using Machine Learning
=============================================================================

This script trains the champion regression pipeline on the Housing dataset,
evaluates out-of-sample metrics, and serializes the complete self-contained
pipeline and metadata to disk using Joblib.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.feature_engineering import add_engineered_features
from src.preprocessing import build_preprocessor, DEFAULT_CATEGORICAL_FEATURES
from src.split_data import get_train_test_split

# Ensure output directories exist
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "house_price_model.pkl")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

def train_and_save():
    print("=" * 70)
    print("STAGE 10: BACKEND MODEL TRAINING, SERIALIZATION & PERSISTENCE")
    print("=" * 70)
    
    # 1. Load clean train-test partitions
    print("\n[Step 1] Loading dataset & partitioning (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = get_train_test_split()
    print(f"         Training set size: {len(X_train)} samples")
    print(f"         Testing set size : {len(X_test)} samples")
    
    # 2. Configure features
    eng_num_features = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking', 
                        'total_rooms', 'area_per_bedroom', 'amenities_score']
    eng_cat_features = DEFAULT_CATEGORICAL_FEATURES
    
    # 3. Construct the complete end-to-end pipeline
    print("\n[Step 2] Constructing unified Scikit-learn Pipeline...")
    preprocessor = build_preprocessor(
        numerical_features=eng_num_features,
        categorical_features=eng_cat_features
    )
    
    pipeline = Pipeline(steps=[
        ('feature_engineer', FunctionTransformer(add_engineered_features, validate=False)),
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    
    # 4. Train pipeline strictly on training data
    print("\n[Step 3] Training pipeline on X_train, y_train...")
    pipeline.fit(X_train, y_train)
    print("         Training complete!")
    
    # 5. Evaluate on held-out test data
    print("\n[Step 4] Evaluating out-of-sample generalization on X_test...")
    y_pred = pipeline.predict(X_test)
    test_r2 = r2_score(y_test, y_pred)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"         Test R2 Score : {test_r2:.4f}")
    print(f"         Test MAE      : INR {test_mae:,.2f}")
    print(f"         Test RMSE     : INR {test_rmse:,.2f}")
    
    # 6. Save serialized artifacts
    print("\n[Step 5] Serializing model and pipeline artifacts to disk...")
    # A. Complete unified pipeline (feature engineering + preprocessing + model)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"         [Saved] Full Pipeline  -> {MODEL_PATH}")
    
    # B. Standalone fitted preprocessor
    # Fit preprocessor on engineered training data for standalone saving
    X_train_eng = add_engineered_features(X_train)
    preprocessor.fit(X_train_eng)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"         [Saved] Preprocessor   -> {PREPROCESSOR_PATH}")
    
    # C. Model metadata JSON
    metadata = {
        "model_name": "Multiple Linear Regression Pipeline",
        "algorithm": "LinearRegression",
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "test_r2_score": round(float(test_r2), 4),
        "test_mae": round(float(test_mae), 2),
        "test_rmse": round(float(test_rmse), 2),
        "input_features": list(X_train.columns),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"         [Saved] Model Metadata -> {METADATA_PATH}")
    
    # 7. Verification: Roundtrip loading and inference test
    print("\n[Step 6] Verifying roundtrip model deserialization and prediction...")
    loaded_pipe = joblib.load(MODEL_PATH)
    
    sample_house = pd.DataFrame([{
        "area": 7420,
        "bedrooms": 4,
        "bathrooms": 2,
        "stories": 3,
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "no",
        "hotwaterheating": "no",
        "airconditioning": "yes",
        "parking": 2,
        "prefarea": "yes",
        "furnishingstatus": "furnished"
    }])
    
    predicted_val = loaded_pipe.predict(sample_house)[0]
    print(f"         Sample Property Input:")
    for k, v in sample_house.iloc[0].items():
        print(f"           - {k:18s}: {v}")
    print(f"         Predicted Selling Price: INR {predicted_val:,.2f} (~INR {predicted_val/1e5:.2f} Lakhs)")
    print("\nPipeline serialization verified successfully!")
    return pipeline

if __name__ == "__main__":
    train_and_save()
