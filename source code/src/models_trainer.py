"""
Multi-Model Regression Training Engine
Project: House Price Prediction Web Application Using Machine Learning

Trains, evaluates, and compares multiple regression algorithms within
unified Scikit-learn pipelines with zero data leakage.
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.feature_engineering import add_engineered_features
from src.preprocessing import build_preprocessor
from src.split_data import get_train_test_split

# Define all numerical and categorical features (including engineered ones)
NUMERICAL_FEATURES = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking', 'total_rooms', 'area_per_bedroom', 'amenities_score']
CATEGORICAL_FEATURES = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']

def get_candidate_models():
    """
    Returns a dictionary of candidate regression algorithms.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=5),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, max_depth=8),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42)
    }

def build_full_pipeline(regressor):
    """
    Constructs an end-to-end Pipeline:
    Raw Input -> Feature Engineering -> Preprocessing (Scaling + OneHot) -> ML Regressor
    """
    preprocessor = build_preprocessor(NUMERICAL_FEATURES, CATEGORICAL_FEATURES)
    
    pipeline = Pipeline(steps=[
        ('feature_engineer', FunctionTransformer(add_engineered_features, validate=False)),
        ('preprocessor', preprocessor),
        ('regressor', regressor)
    ])
    return pipeline

def train_and_evaluate_all():
    print("=" * 70)
    print("STAGE 7: TRAINING MULTIPLE REGRESSION ALGORITHMS")
    print("=" * 70)
    
    # 1. Fetch clean train/test partitions
    X_train, X_test, y_train, y_test = get_train_test_split()
    
    models = get_candidate_models()
    trained_pipelines = {}
    performance_records = []
    
    print(f"\nTraining {len(models)} algorithms on {len(X_train)} training instances...\n")
    
    for name, model_inst in models.items():
        print(f"--> Training [{name}]...")
        pipe = build_full_pipeline(model_inst)
        
        # Fit strictly on X_train, y_train
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe
        
        # Evaluate on Train set (to detect potential overfitting)
        y_train_pred = pipe.predict(X_train)
        train_r2 = r2_score(y_train, y_train_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        
        # Evaluate on Unseen Test set
        y_test_pred = pipe.predict(X_test)
        test_r2 = r2_score(y_test, y_test_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        
        performance_records.append({
            "Model": name,
            "Train R2": train_r2,
            "Test R2": test_r2,
            "Test MAE (INR)": test_mae,
            "Test RMSE (INR)": test_rmse,
            "R2 Gap (Overfit)": train_r2 - test_r2
        })
        
    print("\nAll models successfully trained!\n")
    
    # Display performance table
    perf_df = pd.DataFrame(performance_records)
    display_df = perf_df.copy()
    display_df["Train R2"] = display_df["Train R2"].apply(lambda x: f"{x:.4f}")
    display_df["Test R2"] = display_df["Test R2"].apply(lambda x: f"{x:.4f}")
    display_df["Test MAE (INR)"] = display_df["Test MAE (INR)"].apply(lambda x: f"INR {x:,.0f}")
    display_df["Test RMSE (INR)"] = display_df["Test RMSE (INR)"].apply(lambda x: f"INR {x:,.0f}")
    display_df["R2 Gap (Overfit)"] = display_df["R2 Gap (Overfit)"].apply(lambda x: f"{x:+.4f}")
    
    print(display_df.to_string(index=False))
    
    return trained_pipelines, perf_df, X_train, X_test, y_train, y_test

if __name__ == "__main__":
    train_and_evaluate_all()
